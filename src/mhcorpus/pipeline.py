"""Run the whole corpus build: inventory -> stable IDs -> metadata/tiers -> extraction -> cleaning -> QC ->
duplicates -> outputs. Safe to re-run: extraction is cached, IDs are stable, outputs are overwritten per version."""
import json
import hashlib
import re
from dataclasses import asdict
from datetime import datetime, timezone
import pandas as pd

from . import PIPELINE_VERSION
from .registry import scan_raw, assign_ids, verify_against_seed
from .metadata import attach_metadata, apply_tiers_and_decisions
from .extract import extract
from .clean import build_context, clean_document
from .quality import qc_flags, find_duplicates


def run(cfg, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    t0 = datetime.now(timezone.utc)
    out = cfg.out_dir
    (out / "reports").mkdir(parents=True, exist_ok=True)

    inv = scan_raw(cfg)
    unsupported = inv[~inv.supported]
    inv = inv[inv.supported].reset_index(drop=True)
    inv, reg_changes = assign_ids(cfg, inv)
    say(f"Files: {len(inv)} supported, {len(unsupported)} unsupported | registry changes: {len(reg_changes)}")
    seed_check = verify_against_seed(cfg, inv)

    df = apply_tiers_and_decisions(cfg, attach_metadata(cfg, inv))
    say(f"Metadata matched: {(df.metadata_match != 'unmatched').sum()}/{len(df)}")

    docs = []
    for r in df.itertuples():
        ex = extract(__import__("pathlib").Path(r.abs_path), r.sha256, cfg.cache_dir)
        docs.append({"canonical_doc_id": r.canonical_doc_id, "extension": r.extension,
                     "group": r.source_domain or r.collection, "pages": [p["text"] for p in ex["pages"]],
                     "page_numbers": [p["page"] for p in ex["pages"]], "method": ex["method"],
                     "warnings": ex["warnings"], "blocks": ex["blocks"]})
    ctx = build_context(cfg, docs)
    say(f"Extracted {len(docs)} | template lines detected: {len(ctx['templates'])}")

    rows, logs = [], []
    for d in docs:
        c = clean_document(cfg, d, ctx)
        raw = "\n\n".join(d["pages"])
        rows.append({"canonical_doc_id": d["canonical_doc_id"], "extraction_method": d["method"],
                     "page_count": sum(p is not None for p in d["page_numbers"]) or None,
                     "raw_text": raw, "canonical_text": c["text"], "page_spans_json": json.dumps(c["page_spans"]),
                     "html_blocks_json": json.dumps(d["blocks"], ensure_ascii=False) if d["blocks"] else "",
                     "removed_references_text": c["references_text"],
                     "raw_words": len(raw.split()), **qc_flags(cfg, c["text"], d["warnings"])})
        logs += [{"canonical_doc_id": d["canonical_doc_id"], **l} for l in c["log"]]
    df = df.merge(pd.DataFrame(rows), on="canonical_doc_id")

    pairs, dup_of = find_duplicates(cfg, df)
    df["duplicate_of"] = df.canonical_doc_id.map(dup_of).fillna("")
    overridden = df.decision.isin(["include_primary", "include_secondary"])
    df.loc[(df.duplicate_of != "") & ~overridden, "evidence_role"] = "excluded_duplicate"
    df.loc[df.qc_blocking & ~overridden, "evidence_role"] = "excluded_qc"

    # ---------------- outputs ----------------
    cfg_dict = {k: (str(v) if not isinstance(v, (int, float, list, dict, tuple, bool)) else v) for k, v in asdict(cfg).items()}
    config_hash = hashlib.sha256(json.dumps(cfg_dict, sort_keys=True, default=str).encode()).hexdigest()[:12]
    df["pipeline_version"], df["config_hash"], df["run_utc"] = PIPELINE_VERSION, config_hash, t0.isoformat(timespec="seconds")
    keep = ["canonical_doc_id", "collection", "relative_path", "raw_filename", "extension", "sha256", "file_size_bytes",
            "metadata_source", "metadata_match", "title", "organization", "source_url", "source_domain", "topic",
            "document_type", "publication_date", "tier_rule", "source_tier", "decision", "decision_reason",
            "evidence_role", "duplicate_of", "qc_flags", "qc_blocking", "extraction_method", "page_count",
            "raw_words", "words", "top_content_word", "canonical_text", "page_spans_json", "html_blocks_json", "removed_references_text",
            "raw_text", "pipeline_version", "config_hash", "run_utc"]
    df = df[keep].sort_values("canonical_doc_id")
    df.to_csv(out / "corpus_all_documents.csv", index=False)
    ev = df[df.evidence_role.isin(["primary", "secondary"])]
    ev.drop(columns=["raw_text", "removed_references_text"]).to_csv(out / "evidence_corpus.csv", index=False)
    try:
        df.to_parquet(out / "corpus_all_documents.parquet", index=False)
    except Exception as e:
        say("Parquet not written:", e)

    log_df = pd.DataFrame(logs, columns=["canonical_doc_id", "rule", "page", "words", "text"])
    log_df["words"] = pd.to_numeric(log_df["words"], errors="coerce").fillna(0).astype(int)
    # Document statistics: where every removed word went, per document (answers "why so few words per document?")
    removed = log_df.pivot_table(index="canonical_doc_id", columns="rule", values="words", aggfunc="sum", fill_value=0)
    removed = removed[[c for c in removed.columns if (removed[c] > 0).any()]].add_prefix("words_removed_")
    stats = df[["canonical_doc_id", "collection", "title", "extension", "page_count", "source_tier", "evidence_role",
                "raw_words", "words", "top_content_word"]].rename(columns={"words": "clean_words"}).set_index("canonical_doc_id")
    stats = stats.join(removed).fillna(0)
    stats["percent_kept"] = (100 * stats.clean_words / stats.raw_words.where(stats.raw_words > 0)).round(1)
    stats["clean_sentences_approx"] = df.set_index("canonical_doc_id").canonical_text.map(
        lambda t: sum(1 for l in t.split("\n") for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", l) if len(s.split()) >= 3))
    stats["clean_vocabulary_lower"] = df.set_index("canonical_doc_id").canonical_text.map(lambda t: len(set(t.lower().split())))
    stats.reset_index().to_csv(out / "reports" / "document_statistics.csv", index=False)
    log_df.to_csv(out / "reports" / "removed_lines_log.csv", index=False)
    summary = log_df.pivot_table(index="canonical_doc_id", columns="rule", aggfunc="size", fill_value=0) if len(log_df) else pd.DataFrame()
    summary.to_csv(out / "reports" / "cleaning_summary_by_doc.csv")
    pairs.to_csv(out / "reports" / "duplicate_and_overlap_pairs.csv", index=False)
    reg_changes.to_csv(out / "reports" / "registry_changes.csv", index=False)
    seed_check.to_csv(out / "reports" / "id_continuity_check.csv", index=False)
    unsupported.to_csv(out / "reports" / "unsupported_files.csv", index=False)
    df[["canonical_doc_id", "collection", "title", "source_domain", "tier_rule", "source_tier", "decision",
        "evidence_role", "duplicate_of", "qc_flags"]].to_csv(out / "reports" / "source_tiers_and_roles.csv", index=False)

    manifest = {"pipeline_version": PIPELINE_VERSION, "config_hash": config_hash, "run_utc": t0.isoformat(timespec="seconds"),
                "documents": len(df), "evidence_documents": int(len(ev)),
                "evidence_role_counts": df.evidence_role.value_counts().to_dict(),
                "tier_counts": df.source_tier.value_counts().to_dict(),
                "removals_by_rule": log_df.rule.value_counts().to_dict(),
                "qc_blocking_documents": df.loc[df.qc_blocking, "canonical_doc_id"].tolist(),
                "duplicates": dup_of, "id_continuity": seed_check.status.value_counts().to_dict() if "status" in seed_check else {},
                "evidence_words": int(ev.words.sum()),
                "evidence_words_per_document": {"mean": round(float(ev.words.mean()), 1) if len(ev) else 0,
                                                "median": float(ev.words.median()) if len(ev) else 0,
                                                "min": int(ev.words.min()) if len(ev) else 0, "max": int(ev.words.max()) if len(ev) else 0},
                "config": cfg_dict}
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    say(json.dumps({k: v for k, v in manifest.items() if k != "config"}, indent=2, default=str))
    return df, manifest
