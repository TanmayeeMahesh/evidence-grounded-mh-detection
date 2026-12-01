"""Attach source metadata to each raw file, assign a provisional source tier, apply human decisions."""
import re
from pathlib import Path
from urllib.parse import urlparse
import pandas as pd


def _stem(name: str) -> str:
    return re.sub(r"\.[A-Za-z0-9]+$", "", Path(str(name)).name)


def _first_col(df, names):
    return next((c for c in names if c in df.columns), None)


def _load_tables(cfg, collection):
    spec = cfg.metadata_sources.get(collection)
    paths = [cfg.base_dir / p for p in spec["paths"]] if spec else sorted((cfg.metadata_dir / collection).glob("*.csv"))
    joins = spec["join"] if spec else ["filename", "stem", "doc_id_eq_stem"]
    tables = [(p, pd.read_csv(p, dtype=str, keep_default_na=False, encoding_errors="replace")) for p in paths if p.exists()]
    return tables, joins


def _match(df, raw_filename, joins):
    fcol = _first_col(df, ["raw_filename", "filename", "file_name", "local_filename", "saved_as", "path", "local_path"])
    idcol = _first_col(df, ["doc_id", "id"])
    for j in joins:
        if j == "filename" and fcol:
            hit = df[df[fcol].map(lambda v: Path(v).name.casefold()) == raw_filename.casefold()]
        elif j == "stem" and fcol:
            hit = df[df[fcol].map(_stem).str.casefold() == _stem(raw_filename).casefold()]
        elif j == "doc_id_eq_stem" and idcol:
            hit = df[df[idcol].str.casefold() == _stem(raw_filename).casefold()]
        elif j == "doc_id_prefix" and idcol:
            hit = df[df[idcol].map(lambda d: d != "" and raw_filename.startswith(d + "__"))]
        else:
            continue
        if len(hit) == 1:
            return hit.iloc[0].to_dict(), j
        if len(hit) > 1:
            return {"_ambiguous_rows": len(hit)}, f"{j}:ambiguous"
    return {}, None


def attach_metadata(cfg, inv: pd.DataFrame) -> pd.DataFrame:
    cache, out = {}, []
    for r in inv.itertuples():
        if r.collection not in cache:
            cache[r.collection] = _load_tables(cfg, r.collection)
        tables, joins = cache[r.collection]
        meta, how, src = {}, None, ""
        for p, df in tables:
            meta, how = _match(df, r.raw_filename, joins)
            if how:
                src = p.name
                break
        row = {"canonical_doc_id": r.canonical_doc_id, "metadata_source": src, "metadata_match": how or "unmatched"}
        for field, cands in cfg.meta_columns.items():
            col = next((c for c in cands if c in meta and str(meta[c]).strip()), None)
            row[field] = str(meta[col]).strip() if col else ""
        out.append(row)
    return inv.merge(pd.DataFrame(out), on="canonical_doc_id")


def domain_of(url: str) -> str:
    try:
        return urlparse(url).netloc.lower().removeprefix("www.")
    except Exception:
        return ""


def provisional_tier(cfg, domain: str, organization: str) -> str:
    org = organization.upper()
    for tier, domains in cfg.tier_domains.items():
        if any(domain == d or domain.endswith("." + d) for d in domains):
            if tier == "B1_national_public_info" and domain.endswith(cfg.local_nhs_suffix) and domain != "nhs.uk":
                return "B2_local_nhs_leaflet"
            return tier
    if domain.endswith(cfg.local_nhs_suffix):
        return "B2_local_nhs_leaflet"
    if not domain:
        if org in {"NICE"}: return "A_guideline"
        if org in {"WHO", "NIMH", "NHS"}: return "B1_national_public_info"
        return "U_unknown_source"
    return cfg.default_tier


def apply_tiers_and_decisions(cfg, df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["source_domain"] = df.source_url.map(domain_of)
    df["tier_rule"] = [provisional_tier(cfg, d, o) for d, o in zip(df.source_domain, df.organization)]
    df["source_tier"], df["decision"], df["decision_reason"] = df.tier_rule, "", ""
    if cfg.decisions_csv.exists():
        dec = pd.read_csv(cfg.decisions_csv, dtype=str, keep_default_na=False)
        for d in dec.itertuples():
            m = df.canonical_doc_id == d.canonical_doc_id
            if getattr(d, "tier_override", ""):
                df.loc[m, "source_tier"] = d.tier_override
            if getattr(d, "decision", ""):
                df.loc[m, "decision"] = d.decision
            df.loc[m, "decision_reason"] = getattr(d, "reason", "")
    df["evidence_role"] = df.source_tier.map(cfg.evidence_role_by_tier).fillna("needs_review")
    df.loc[df.decision == "exclude", "evidence_role"] = "excluded"
    df.loc[df.decision == "include_primary", "evidence_role"] = "primary"
    df.loc[df.decision == "include_secondary", "evidence_role"] = "secondary"
    return df
