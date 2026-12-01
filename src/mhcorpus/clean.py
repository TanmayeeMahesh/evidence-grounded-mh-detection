"""Conservative, auditable cleaning (cleaning v3). Every removal is logged with the rule that caused it.

Rules, in order (per document):
  C1 normalise   Unicode NFKC, line endings, control characters
  C2 pdf_edges   running headers/footers repeated at the top/bottom of many PDF pages
  C3 boilerplate configured patterns (NICE copyright footer, standalone page numbers)
  C4 toc_leaders table-of-contents lines with dot leaders and a page number
  C5 template    website template lines repeated near the start/end of >=3 documents from the same domain
  C6 sections    non-evidence sections by heading (NICE research recommendations, update info, acknowledgements)
  C6 references  reference list at the end of a document (removed; archived only in the all-documents file)
  C7 hyphen_join words split across a line break; the corpus vocabulary decides whether to keep the hyphen
  C8 whitespace  collapse spaces/tabs, strip lines, at most one blank line between paragraphs
Deliberately NOT done: lowercasing, stop words, stemming/lemmatisation, removing numbers, doses, phone numbers,
recommendation IDs, citations inside the text, or bullets. Those are preprocessing choices for BM25 only.
"""
import re
import unicodedata
from collections import Counter, defaultdict

CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
TOC = re.compile(r"(?:\.\s?){5,}\s*\d{1,4}\s*$")
REF_HEAD = re.compile(r"^(references|reference list|bibliography|works cited|sources|citations|endnotes)\s*:?\s*$", re.I)
CITATION = re.compile(r"\b(19|20)\d{2}\b|et al\.?|doi|https?://|\bpp?\.\s*\d|\bvol\.", re.I)
HYPHEN_BREAK = re.compile(r"\b([A-Za-z]+)-[ \t]*\n[ \t]*([a-z][A-Za-z]*)")
WORD = re.compile(r"[a-z]+(?:-[a-z]+)*")


def normalise(text: str) -> str:                                   # C1
    text = unicodedata.normalize("NFKC", text or "")
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return CONTROL.sub("", text)


def line_key(line: str) -> str:
    return re.sub(r"\d+", "#", re.sub(r"\s+", " ", line.strip().lower()))


def edge_lines(lines, k):
    idx = [i for i, l in enumerate(lines) if l.strip()]
    return set(idx[:k] + idx[-k:])


# ---------------- corpus-level context (needs all documents) ----------------
def build_context(cfg, docs):
    """docs: list of dicts with canonical_doc_id, group (domain or collection), pages (list of page texts)."""
    vocab = Counter()
    template_docs = defaultdict(set)
    for d in docs:
        text = normalise("\n".join(d["pages"]))
        vocab.update(WORD.findall(text.lower()))
        lines = [l for l in text.split("\n") if l.strip()]
        n = len(lines)
        edge = int(n * cfg.template_edge_share) + 1
        for i, l in enumerate(lines):
            if (i < edge or i >= n - edge) and len(l.split()) <= cfg.template_max_words:
                template_docs[(d["group"], line_key(l))].add(d["canonical_doc_id"])
    templates = {k for k, ids in template_docs.items() if len(ids) >= cfg.template_min_docs}
    return {"vocab": vocab, "templates": templates}


# ---------------- per-document cleaning ----------------
def _pdf_edge_keys(cfg, pages_lines):
    n = len(pages_lines)
    if n < 3:
        return set()
    counts = Counter()
    for lines in pages_lines:
        counts.update({line_key(lines[i]) for i in edge_lines(lines, cfg.pdf_edge_lines)})
    need = max(3, cfg.pdf_edge_min_share * n)
    return {k for k, c in counts.items() if c >= need and k}


def clean_document(cfg, doc, ctx):
    """Returns cleaned text, page spans, removed references text and a log of every change."""
    log = []
    patterns = [re.compile(p, re.I) for p in cfg.boilerplate_patterns]
    pages = [normalise(p) for p in doc["pages"]]
    pages_lines = [p.split("\n") for p in pages]
    pdf_keys = _pdf_edge_keys(cfg, pages_lines) if doc["extension"] == ".pdf" else set()

    # C6 sections (runs first, so headings are still present): remove non-evidence sections between a start
    # heading and an end heading (or to the end of the document)
    flat = [(pi, li, line) for pi, lines in enumerate(pages_lines) for li, line in enumerate(lines)]
    for start_re, end_re, min_pos in cfg.drop_sections:
        start_p, end_p = re.compile(start_re, re.I), (re.compile(end_re, re.I) if end_re else None)
        nonempty = [i for i, x in enumerate(flat) if x[2].strip()]
        for j, i in enumerate(nonempty):
            if j / max(1, len(nonempty)) < min_pos or not start_p.match(flat[i][2].strip()):
                continue
            stop = len(flat) if end_p is None else next((x for x in nonempty[j + 1:] if end_p.match(flat[x][2].strip())), None)
            if stop is None:
                log.append({"rule": "C6_section_kept", "page": doc["page_numbers"][flat[i][0]], "words": 0,
                            "text": f"'{flat[i][2].strip()}': end heading not found, kept"})
                break
            removed = flat[i:stop]
            log.append({"rule": "C6_sections", "page": doc["page_numbers"][flat[i][0]],
                        "words": sum(len(x[2].split()) for x in removed),
                        "text": f"removed section '{flat[i][2].strip()}' ({sum(1 for x in removed if x[2].strip())} lines)"})
            flat = flat[:i] + flat[stop:]
            break
    section_heads = [re.compile(p, re.I) for st, en, _ in cfg.drop_sections for p in (st, en) if p]

    all_lines = []                                                 # (page_index, line)
    total = len(flat)
    edges_by_page = {pi: edge_lines(lines, cfg.pdf_edge_lines) for pi, lines in enumerate(pages_lines)}
    for pos, (pi, li, line) in enumerate(flat, 1):
        s = line.strip()
        rule = None
        if s:
            k = line_key(s)
            rel = pos / max(1, total)
            is_section_head = any(p.match(s) for p in section_heads)
            if pdf_keys and li in edges_by_page[pi] and k in pdf_keys and not (pi == 0 and li < len(pages_lines[0]) / 2):
                rule = "C2_pdf_edges"
            elif any(p.match(s) for p in patterns):
                rule = "C3_boilerplate"
            elif TOC.search(s):
                rule = "C4_toc_leaders"
            elif (not is_section_head and (doc["group"], k) in ctx["templates"]
                  and (rel <= cfg.template_edge_share + 0.05 or rel >= 1 - cfg.template_edge_share - 0.05)):
                rule = "C5_template"
        if rule:
            log.append({"rule": rule, "page": doc["page_numbers"][pi], "words": len(s.split()), "text": s[:300]})
        else:
            all_lines.append((pi, line))

    # C6 references: heading in the second half followed mostly by citation-like lines
    refs_text = ""
    nonempty = [i for i, (_, l) in enumerate(all_lines) if l.strip()]
    for j, i in enumerate(nonempty):
        if j / max(1, len(nonempty)) < cfg.references_min_position or not REF_HEAD.match(all_lines[i][1].strip()):
            continue
        following = [all_lines[x][1] for x in nonempty[j + 1: j + 31]]
        share = sum(bool(CITATION.search(l)) for l in following) / max(1, len(following))
        if following and share >= cfg.references_min_citation_share:
            removed = all_lines[i:]
            refs_text = "\n".join(l for _, l in removed).strip()
            log.append({"rule": "C6_references", "page": doc["page_numbers"][removed[0][0]],
                        "words": sum(len(l.split()) for _, l in removed),
                        "text": f"removed {sum(1 for _, l in removed if l.strip())} lines from heading '{all_lines[i][1].strip()}' (citation share {share:.2f})"})
            all_lines = all_lines[:i]
        else:
            log.append({"rule": "C6_references_kept", "page": doc["page_numbers"][all_lines[i][0]], "words": 0,
                        "text": f"heading '{all_lines[i][1].strip()}' kept: citation share {share:.2f}"})
        break

    # Re-assemble per page, then C7 hyphen join and C8 whitespace
    per_page = defaultdict(list)
    for pi, l in all_lines:
        per_page[pi].append(l)
    vocab = ctx["vocab"]

    def join(m):
        a, b = m.group(1), m.group(2)
        joined, hy = (a + b).lower(), (a + "-" + b).lower()
        # keep the hyphen if the corpus prefers it, or if the joined form never occurs and either the prefix is a
        # known compound prefix or both halves are real words on their own (e.g. "health-drug", "self-harm")
        both_words = vocab[a.lower()] > 0 and vocab[b.lower()] > 0
        keep = vocab[hy] > vocab[joined] or (vocab[joined] == 0 and (a.lower() in cfg.hyphen_prefixes or both_words))
        out = f"{a}-{b}" if keep else f"{a}{b}"
        log.append({"rule": "C7_hyphen_join", "page": None, "words": 0, "text": f"{a}-|{b} -> {out}"})
        return out

    texts, spans, cursor = [], [], 0
    for pi in sorted(per_page):
        t = HYPHEN_BREAK.sub(join, "\n".join(per_page[pi]))
        t = "\n".join(re.sub(r"[ \t]+", " ", l).strip() for l in t.split("\n"))   # C8
        t = re.sub(r"\n{3,}", "\n\n", t).strip()
        if not t:
            continue
        if texts:
            cursor += 2                                            # the "\n\n" page separator
        spans.append({"page": doc["page_numbers"][pi], "start": cursor, "end": cursor + len(t)})
        texts.append(t)
        cursor += len(t)
    return {"text": "\n\n".join(texts), "page_spans": spans, "references_text": refs_text, "log": log}
