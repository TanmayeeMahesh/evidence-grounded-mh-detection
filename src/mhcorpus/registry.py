"""Inventory of raw files and STABLE canonical IDs.

IDs are stored in metadata/doc_id_registry.csv and never change once assigned:
- an existing (collection, relative_path) keeps its ID even if more files are added;
- a renamed file with identical content (same SHA-256) keeps its ID;
- new files get the next free number; IDs of removed files are never reused.
On the very first run the order (collection, relative_path) reproduces the earlier pipeline's MH-00001... numbering.
"""
import hashlib
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

COLS = ["canonical_doc_id", "collection", "relative_path", "sha256", "first_seen_utc", "last_seen_utc", "status"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def scan_raw(cfg) -> pd.DataFrame:
    rows = []
    if not cfg.raw_dir.exists():
        raise FileNotFoundError(f"Raw folder not found: {cfg.raw_dir}")
    for coll_dir in sorted(p for p in cfg.raw_dir.iterdir() if p.is_dir()):
        for path in sorted(p for p in coll_dir.rglob("*") if p.is_file()):
            rel = path.relative_to(coll_dir).as_posix()
            rows.append({"collection": coll_dir.name, "relative_path": rel, "raw_filename": path.name,
                         "extension": path.suffix.lower(), "file_size_bytes": path.stat().st_size,
                         "sha256": sha256_file(path), "abs_path": str(path),
                         "supported": path.suffix.lower() in cfg.supported_ext})
    return pd.DataFrame(rows)


def assign_ids(cfg, inv: pd.DataFrame):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    reg = pd.read_csv(cfg.registry_csv, dtype=str, keep_default_na=False) if cfg.registry_csv.exists() \
        else pd.DataFrame(columns=COLS)
    changes = []
    key = lambda c, p: f"{c}|{p}"
    by_key = {key(r.collection, r.relative_path): i for i, r in reg.iterrows()}
    by_sha = {r.sha256: i for i, r in reg.iterrows()}
    next_n = max([int(x.split("-")[1]) for x in reg.canonical_doc_id] or [0]) + 1
    seen = set()
    ids = []
    for r in inv.sort_values(["collection", "relative_path"]).itertuples():
        k = key(r.collection, r.relative_path)
        if k in by_key:
            i = by_key[k]
            if reg.at[i, "sha256"] != r.sha256:
                changes.append({"canonical_doc_id": reg.at[i, "canonical_doc_id"], "change": "content_changed", "path": k})
                reg.at[i, "sha256"] = r.sha256
        elif r.sha256 in by_sha and reg.at[by_sha[r.sha256], "status"] == "missing":
            i = by_sha[r.sha256]
            changes.append({"canonical_doc_id": reg.at[i, "canonical_doc_id"], "change": f"renamed_from {reg.at[i, 'relative_path']}", "path": k})
            reg.at[i, "collection"], reg.at[i, "relative_path"] = r.collection, r.relative_path
        else:
            new = {"canonical_doc_id": f"MH-{next_n:05d}", "collection": r.collection, "relative_path": r.relative_path,
                   "sha256": r.sha256, "first_seen_utc": now, "last_seen_utc": now, "status": "active"}
            next_n += 1
            reg = pd.concat([reg, pd.DataFrame([new])], ignore_index=True)
            i = len(reg) - 1
            by_key[k] = i
            changes.append({"canonical_doc_id": new["canonical_doc_id"], "change": "new", "path": k})
        reg.at[i, "last_seen_utc"], reg.at[i, "status"] = now, "active"
        seen.add(i)
        ids.append((r.collection, r.relative_path, reg.at[i, "canonical_doc_id"]))
    for i in set(reg.index) - seen:
        if reg.at[i, "status"] != "missing":
            reg.at[i, "status"] = "missing"
            changes.append({"canonical_doc_id": reg.at[i, "canonical_doc_id"], "change": "file_missing", "path": key(reg.at[i, "collection"], reg.at[i, "relative_path"])})
    cfg.registry_csv.parent.mkdir(parents=True, exist_ok=True)
    reg[COLS].to_csv(cfg.registry_csv, index=False)
    idmap = pd.DataFrame(ids, columns=["collection", "relative_path", "canonical_doc_id"])
    return inv.merge(idmap, on=["collection", "relative_path"]), pd.DataFrame(changes)


def verify_against_seed(cfg, inv: pd.DataFrame) -> pd.DataFrame:
    """Compare IDs with the earlier corpus CSV (if present). Mismatches are reported, never 'fixed' silently."""
    p = cfg.base_dir / cfg.seed_corpus_csv
    if not p.exists():
        return pd.DataFrame([{"status": "seed CSV not found; ID continuity not verified", "path": str(p)}])
    seed = pd.read_csv(p, dtype=str, keep_default_na=False, usecols=["canonical_doc_id", "collection_origin", "relative_path"])
    m = seed.merge(inv[["collection", "relative_path", "canonical_doc_id"]], left_on=["collection_origin", "relative_path"],
                   right_on=["collection", "relative_path"], how="left", suffixes=("_seed", "_now"))
    m["status"] = m.apply(lambda r: "match" if r.canonical_doc_id_seed == r.canonical_doc_id_now
                          else ("file_not_found_now" if pd.isna(r.canonical_doc_id_now) else "ID_MISMATCH"), axis=1)
    return m[["canonical_doc_id_seed", "canonical_doc_id_now", "collection_origin", "relative_path", "status"]]
