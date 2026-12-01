"""All paths, rules and thresholds in one place. Edit here, not inside the modules.

Folder layout expected on Drive (matches the existing project):
  <BASE>/raw/<collection>/<files>        one sub-folder per collection; new collections are picked up automatically
  <BASE>/metadata/...                    source metadata CSVs (per collection), registry and human decisions
  <BASE>/outputs/corpus_v3/              everything this pipeline writes
"""
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    base_dir: Path = Path("/content/drive/MyDrive/P3_NLP/mental_health_corpus")
    output_name: str = "corpus_v3"
    supported_ext: tuple = (".pdf", ".html", ".htm", ".txt")

    # Optional: the earlier 81-document CSV, used ONLY to verify that canonical IDs are reproduced.
    seed_corpus_csv: str = "outputs/21_final_screened_corpus_81.csv"

    # Metadata sources per collection. `join` says how a metadata row is matched to a raw file:
    #   "filename": metadata column equals the raw filename; "stem": equal without extension;
    #   "doc_id_eq_stem": metadata doc_id equals the raw filename stem;
    #   "doc_id_prefix": raw filename starts with "<doc_id>__" (assignment1 style).
    # A new collection without an entry here falls back to any CSV in metadata/<collection>/.
    metadata_sources: dict = field(default_factory=lambda: {
        "assignment1": {"paths": ["metadata/assignment1_source_manifest.csv", "metadata/assignment1/source_manifest.csv",
                                  "metadata/source_manifest.csv"], "join": ["filename", "doc_id_prefix"]},
        "ahmed":       {"paths": ["metadata/ahmed/corpus_metadata.csv", "metadata/corpus_metadata.csv"], "join": ["stem"]},
        "jeromi":      {"paths": ["metadata/jeromi/sources.csv", "metadata/sources.csv"], "join": ["doc_id_eq_stem"]},
    })
    # Column name candidates for the normalised metadata fields (first existing column wins).
    meta_columns: dict = field(default_factory=lambda: {
        "title": ["title"], "organization": ["organization", "organisation", "publisher"],
        "source_url": ["source_url", "url", "landing_page_url"], "topic": ["topics", "topic"],
        "document_type": ["document_type"], "publication_date": ["publication_date", "last_updated_date"],
    })

    # ---------------- provisional source tiers (by publisher domain); human decisions override ----------------
    tier_domains: dict = field(default_factory=lambda: {
        "A_guideline": ["nice.org.uk", "uspreventiveservicestaskforce.org", "healthquality.va.gov"],
        "B1_national_public_info": ["nimh.nih.gov", "who.int", "nhs.uk", "ptsd.va.gov", "medlineplus.gov",
                                    "samhsa.gov", "omh.ny.gov", "cdc.gov", "nih.gov", "gov.uk"],
        "D_commercial_private": ["foundationsfamilycounseling.com", "firstpsychology.co.uk", "nyp.aetna.com",
                                 "getselfhelp.co.uk"],
    })
    local_nhs_suffix: str = ".nhs.uk"          # trust sub-domains -> B2_local_nhs_leaflet
    default_tier: str = "C_nongov_professional_academic"   # anything unknown: reviewed by a human
    evidence_role_by_tier: dict = field(default_factory=lambda: {
        "A_guideline": "primary", "B1_national_public_info": "primary", "B2_local_nhs_leaflet": "primary",
        "C_nongov_professional_academic": "secondary", "D_commercial_private": "excluded",
        "R_research_article": "excluded", "U_unknown_source": "needs_review",
    })

    # ---------------- cleaning thresholds ----------------
    pdf_edge_lines: int = 5                  # NICE footers span up to 5 lines (lesson from Assignment 1)
    pdf_edge_min_share: float = 0.4          # a line must repeat on >= 40% of pages (and >= 3 pages)
    template_min_docs: int = 3               # cross-document template line: repeated in >= 3 docs of one domain
    template_max_words: int = 15
    template_edge_share: float = 0.2         # ... and found in the first or last 20% of those documents
    references_min_position: float = 0.5     # a references heading must be in the second half of the document
    references_min_citation_share: float = 0.5
    boilerplate_patterns: list = field(default_factory=lambda: [
        r"^©\s*NICE\s+\d{4}\..*$",                                   # NICE copyright footer (line 1)
        r"^conditions#notice-of-rights\)\.?.*$",                     # NICE copyright footer (line 2)
        r"^(page\s+)?\d{1,4}(\s*(of|/)\s*\d{1,4})?\s*$",             # standalone page numbers
        r"^page\s+\d{1,4}\s+of\s*$",
        r"^of\s+\d{1,4}\s*$",
    ])
    # Non-evidence sections removed by heading: (start heading regex, end heading regex or None = to end of document,
    # minimum relative position of the start heading). Only removed when the end heading is found (or end is None).
    drop_sections: list = field(default_factory=lambda: [
        (r"^your responsibility$", r"^(contents|overview)$", 0.0),                                   # NICE front matter
        (r"^recommendations for research$", r"^(rationale and impact|context|appendix.*|finding more information.*|update information)$", 0.3),
        (r"^finding more information and committee( details)?$", None, 0.7),                         # NICE back matter
        (r"^update information$", None, 0.7),
        (r"^acknowledge?ments?$", r"^(abbreviations|glossary|executive summary|contents|introduction|\d+\.\s+introduction)$", 0.0),
    ])
    # QC: words that should never be a document's most frequent content word (Assignment 1 caught a footer this way)
    suspicious_top_words: tuple = ("rights", "reserved", "cookies", "cookie", "accept", "menu", "subscribe", "javascript",
                                   "copyright", "share", "click", "browser", "page")
    hyphen_prefixes: tuple = ("self", "post", "non", "anti", "well", "co", "cross", "long", "short", "high", "low",
                              "pre", "multi", "semi", "over", "under", "ex", "follow", "one", "two", "three")

    # ---------------- quality control ----------------
    letter_dropout_ratio: float = 0.25       # flag if e/t/a/o/i/n frequency < 25% of normal English
    min_words: int = 150
    dup_shingle: int = 8
    dup_containment: float = 0.8             # >= 0.8 of the smaller document's shingles inside the larger one
    overlap_report: float = 0.4              # reported for review, not acted on

    # ---------------- derived paths ----------------
    @property
    def raw_dir(self): return self.base_dir / "raw"
    @property
    def metadata_dir(self): return self.base_dir / "metadata"
    @property
    def out_dir(self): return self.base_dir / "outputs" / self.output_name
    @property
    def cache_dir(self): return self.out_dir / "cache" / "extracted"
    @property
    def registry_csv(self): return self.metadata_dir / "doc_id_registry.csv"
    @property
    def decisions_csv(self): return self.metadata_dir / "document_decisions.csv"
