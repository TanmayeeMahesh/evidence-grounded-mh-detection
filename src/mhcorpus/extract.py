"""Text-only extraction (no OCR). Results are cached by SHA-256, so unchanged files are never re-extracted.

Fixes relative to the earlier script: real newline characters (the old export inserted literal backslash-n),
and HTML is extracted block by block so sentences inside links are not split across lines.
"""
import json
import re
from pathlib import Path

BLOCK_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6", "p", "li", "dt", "dd", "blockquote", "pre", "caption",
              "figcaption", "th", "td", "summary"]
CHROME_TAGS = ["script", "style", "noscript", "template", "svg", "nav", "footer", "form", "button", "iframe",
               "video", "audio", "picture", "object", "embed"]   # media players leak "1.25x", "270p" (Assignment 1)
CHROME_ATTR = re.compile(r"(^|[-_ ])(nav|navbar|menu|breadcrumb|cookie|skip|share|social|banner|usa-banner|"
                         r"site-header|site-footer|footer|sidebar|related|newsletter|subscribe|player|video|media-controls|photo-credit|image-credit)([-_ ]|$)", re.I)


def extract_pdf(path: Path) -> dict:
    import fitz  # PyMuPDF
    pages = []
    with fitz.open(path) as doc:
        for n, page in enumerate(doc, 1):
            pages.append({"page": n, "text": page.get_text("text", sort=True) or ""})
    return {"pages": pages, "blocks": [], "method": "pymupdf_text_sort", "warnings": []}


def extract_html(path: Path) -> dict:
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(path.read_bytes(), "lxml")
    for t in soup(CHROME_TAGS):
        t.decompose()
    for t in soup.find_all(attrs={"role": ["navigation", "banner", "contentinfo", "search"]}):
        t.decompose()
    for t in soup.find_all(True):
        if t.attrs is None:
            continue
        attrs = " ".join([t.get("id", "")] + list(t.get("class", []) or []))
        if attrs and CHROME_ATTR.search(attrs):
            t.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    blocks = []
    for el in root.find_all(BLOCK_TAGS):
        if el.find(BLOCK_TAGS):          # only innermost blocks, so text is not duplicated
            continue
        text = re.sub(r"\s+", " ", el.get_text(" ", strip=True)).strip()
        if text:
            kind = "heading" if el.name[0] == "h" and el.name[1:].isdigit() else ("list_item" if el.name == "li" else "text")
            blocks.append({"type": kind, "level": int(el.name[1]) if kind == "heading" else None, "text": text})
    warnings = []
    full = re.sub(r"\s+", " ", root.get_text(" ", strip=True))
    if len(" ".join(b["text"] for b in blocks)) < 0.5 * len(full):     # unusual markup: fall back, but say so
        blocks = [{"type": "text", "level": None, "text": l.strip()} for l in root.get_text("\n").split("\n") if l.strip()]
        warnings.append("html_block_fallback")
    return {"pages": [{"page": None, "text": "\n".join(b["text"] for b in blocks)}], "blocks": blocks,
            "method": "bs4_blocks", "warnings": warnings}


def extract_txt(path: Path) -> dict:
    raw = path.read_bytes()
    try:
        text, method = raw.decode("utf-8-sig"), "utf8"
    except UnicodeDecodeError:
        text, method = raw.decode("utf-8", errors="replace"), "utf8_with_replacement"
    return {"pages": [{"page": None, "text": text}], "blocks": [], "method": method,
            "warnings": ["replacement_characters"] if "\ufffd" in text else []}


def extract(path: Path, sha: str, cache_dir: Path) -> dict:
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = cache_dir / f"{sha}.json"
    if cached.exists():
        return json.loads(cached.read_text(encoding="utf-8"))
    ext = path.suffix.lower()
    try:
        out = extract_pdf(path) if ext == ".pdf" else extract_html(path) if ext in (".html", ".htm") \
            else extract_txt(path) if ext == ".txt" else {"pages": [], "blocks": [], "method": "unsupported", "warnings": ["unsupported_extension"]}
    except Exception as e:                       # one bad file must not stop the corpus build
        out = {"pages": [], "blocks": [], "method": "failed", "warnings": [f"extraction_error: {e!r}"]}
    cached.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")
    return out
