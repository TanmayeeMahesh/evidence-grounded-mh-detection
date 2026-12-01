"""Quality checks on cleaned text and near-duplicate detection. Nothing is deleted here: documents get flags,
and duplicates get `duplicate_of`, which the evidence corpus respects unless a human decision overrides it."""
import hashlib
import re
from collections import Counter
from itertools import combinations
import pandas as pd

EXPECTED = {"e": 12.7, "t": 9.1, "a": 8.2, "o": 7.5, "i": 7.0, "n": 6.7}       # English letter frequency (%)
TIER_RANK = ["A_guideline", "B1_national_public_info", "B2_local_nhs_leaflet", "C_nongov_professional_academic",
             "U_unknown_source", "D_commercial_private", "R_research_article"]


def qc_flags(cfg, text: str, warnings: list) -> dict:
    letters = Counter(ch for ch in text.lower() if "a" <= ch <= "z")
    n = sum(letters.values()) or 1
    dropout = [ch for ch, exp in EXPECTED.items() if 100 * letters[ch] / n < exp * cfg.letter_dropout_ratio]
    words = len(text.split())
    alpha = sum(ch.isalpha() for ch in text) / max(1, len(text))
    flags = list(warnings)
    if dropout: flags.append("LETTER_DROPOUT:" + "".join(dropout))      # e.g. the old 't' bug
    if words < cfg.min_words: flags.append("too_short")
    if "\\n" in text: flags.append("literal_backslash_n")
    if text.count("\ufffd"): flags.append("replacement_chars")
    if alpha < 0.6: flags.append("low_alpha_ratio")
    if re.search(r"(\.\s?){8,}", text): flags.append("residual_dot_leaders")
    STOP = {"the","and","of","to","a","in","or","for","is","you","your","with","be","are","that","it","as","on","can",
            "this","if","may","not","by","have","at","an","from","they","their","what","who","more","about","some","these"}
    content = Counter(w for w in re.findall(r"[a-z]+", text.lower()) if w not in STOP and len(w) > 2)
    top = content.most_common(1)[0][0] if content else ""
    if top in cfg.suspicious_top_words: flags.append(f"suspicious_top_word:{top}")
    media = len(re.findall(r"\b\d(?:\.\d+)?x\b|\b\d{3,4}p\b|(?<!\d)-\d{1,2}:\d{2}\b", text))
    if media >= 3: flags.append(f"media_player_artifacts:{media}")
    blocking = any(f.startswith(("LETTER_DROPOUT", "extraction_error", "unsupported")) or f in ("literal_backslash_n",)
                   for f in flags) or words == 0
    return {"qc_flags": ";".join(flags), "qc_blocking": blocking, "words": words, "top_content_word": top}


def _shingles(text, n):
    w = re.findall(r"[a-z0-9]+", text.lower())
    return {hashlib.md5(" ".join(w[i:i + n]).encode()).hexdigest()[:12] for i in range(max(0, len(w) - n + 1))}


def find_duplicates(cfg, df: pd.DataFrame):
    sh = {r.canonical_doc_id: _shingles(r.canonical_text, cfg.dup_shingle) for r in df.itertuples()}
    pairs = []
    for a, b in combinations(sh, 2):
        if not sh[a] or not sh[b]:
            continue
        c = len(sh[a] & sh[b]) / min(len(sh[a]), len(sh[b]))
        if c >= cfg.overlap_report:
            pairs.append({"doc_a": a, "doc_b": b, "containment": round(c, 3),
                          "action": "duplicate" if c >= cfg.dup_containment else "overlap_review_only"})
    parent = {d: d for d in sh}
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for p in pairs:
        if p["action"] == "duplicate":
            parent[find(p["doc_a"])] = find(p["doc_b"])
    groups = {}
    for d in sh:
        groups.setdefault(find(d), []).append(d)
    info = df.set_index("canonical_doc_id")
    dup_of = {}
    for members in groups.values():
        if len(members) < 2:
            continue
        rank = lambda d: (TIER_RANK.index(info.at[d, "source_tier"]) if info.at[d, "source_tier"] in TIER_RANK else 99,
                          -info.at[d, "words"])
        keeper = sorted(members, key=rank)[0]
        for d in members:
            if d != keeper:
                dup_of[d] = keeper
    return pd.DataFrame(pairs), dup_of
