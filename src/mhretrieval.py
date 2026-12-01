"""mhretrieval: BM25 preprocessing, chunking, retrieval experiments, pooled relevance judging, evaluation,
and evidence export for the hallucination/omission detector.

Design (justified by Assignment 1, AS1):
- Two-text architecture: canonical cleaned text for dense retrieval / NLI / display; a normalised copy for BM25 only.
- BM25 normalisation = AS1 'Final' pipeline (spaCy lemmas -> domain stopwords that KEEP negation and modals),
  extended with what AS1 Ex.3 showed breaks: compounds (self-harm), codes (PHQ-9, 1.3.20), doses (20 mg),
  contractions (don't -> do not), UK/US spelling, and clinical multiword terms joined into one token.
- AS1 showed stemming + generic stopwords delete negation and reverse advice, so they are not used.
- AS1 showed document-level relevance cannot separate pipelines, so evaluation is passage-level (pooled, graded).
"""
import json, math, random, re, time
from collections import defaultdict
import numpy as np
import pandas as pd

# ============================== 1. Preprocessing (BM25 side) ==============================
CONTRACTIONS = [(r"\bcan't\b", "can not"), (r"\bwon't\b", "will not"), (r"\bshan't\b", "shall not"),
                (r"n't\b", " not"), (r"'re\b", " are"), (r"'ve\b", " have"), (r"'ll\b", " will"), (r"'m\b", " am"),
                (r"'d\b", " would")]
SPELLING = {"behaviour": "behavior", "behavioural": "behavioral", "behaviours": "behaviors", "generalised": "generalized",
            "counselling": "counseling", "counsellor": "counselor", "counsellors": "counselors", "organisation": "organization",
            "recognise": "recognize", "recognised": "recognized", "realise": "realize", "minimise": "minimize",
            "paediatric": "pediatric", "programme": "program", "programmes": "programs", "anaemia": "anemia",
            "oestrogen": "estrogen", "favour": "favor", "colour": "color", "centre": "center", "practise": "practice",
            "wellbeing": "well-being", "posttraumatic": "post-traumatic", "trauma-focused": "trauma-focused"}
TOKEN = re.compile(r"""
    \d+(?:\.\d+)?\s?(?:mg|mcg|µg|ml|g|%)(?![a-z])     # doses / percentages: 20 mg, 0.5mg, 50%
  | \d+(?:\.\d+){1,3}                                  # dotted codes: 1.3.20, 0.5
  | [a-z]+-\d+[a-z]?                                   # instrument / manual codes: phq-9, gad-7, dsm-5, icd-11
  | [a-z]+(?:-[a-z]+)+                                 # hyphenated compounds: self-harm, follow-up
  | [a-z]+                                             # words
  | \d+                                                # other numbers (kept: durations, ages, helplines)
""", re.X)
# Words kept even though generic stopword lists remove them: they change clinical meaning (AS1 Ex.4-5 findings)
KEEP = {"not", "no", "never", "nor", "none", "nothing", "nobody", "neither", "without", "cannot", "against",
        "may", "might", "must", "should", "could", "would", "can", "will", "only", "more", "less", "most", "least",
        "before", "after", "during", "until", "while", "first", "again", "few", "very", "enough", "always", "often",
        "sometimes", "rather", "otherwise", "if", "unless", "all", "every", "any", "everyone", "anyone", "someone"}
# Clinical multiword terms (lemmatised form), joined with '_' so BM25 matches the concept, not its parts
MWE = ["major depressive disorder", "generalized anxiety disorder", "social anxiety disorder", "panic disorder",
       "panic attack", "post-traumatic stress disorder", "obsessive compulsive disorder", "bipolar disorder",
       "eating disorder", "personality disorder", "seasonal affective disorder", "postnatal depression",
       "postpartum depression", "suicidal thought", "suicidal ideation", "suicide attempt", "suicide prevention",
       "self esteem", "low self-esteem", "mental health", "mental illness", "crisis line", "crisis text line",
       "cognitive behavioral therapy", "behavioral activation", "talking therapy", "psychological therapy",
       "interpersonal therapy", "side effect", "withdrawal symptom", "discontinuation symptom", "sleep problem",
       "primary care", "emergency department", "safety plan", "risk factor", "support group", "physical activity",
       "substance use", "alcohol use", "domestic violence", "sexual assault", "child abuse", "healthcare professional",
       "mental health professional", "family doctor", "general practitioner", "trauma-focused cognitive behavioral therapy"]


class Preprocessor:
    """variant='minimal': lowercase + domain tokenizer (baseline).
       variant='domain' : + contractions, spelling, spaCy lemmas (POS-aware), domain stopwords, MWE joining."""

    def __init__(self, variant="domain", spacy_model="en_core_web_sm"):
        self.variant = variant
        if variant == "domain":
            import spacy
            from spacy.lang.en.stop_words import STOP_WORDS
            self.nlp = spacy.load(spacy_model, disable=["parser", "ner"])
            self.stop = {w for w in STOP_WORDS if w not in KEEP}
            self.mwe = sorted({tuple(m.split()) for m in MWE}, key=len, reverse=True)

    def tokens(self, text):
        t = text.lower().replace("’", "'").replace("‘", "'")
        if self.variant == "minimal":
            return [m.group().replace(" ", "") for m in TOKEN.finditer(t)]
        for pat, rep in CONTRACTIONS:
            t = re.sub(pat, rep, t)
        toks = [SPELLING.get(m.group().replace(" ", ""), m.group().replace(" ", "")) for m in TOKEN.finditer(t)]
        return self._lemma_stop_mwe(toks)

    def batch(self, texts, n_process=1):
        if self.variant == "minimal":
            return [self.tokens(t) for t in texts]
        return [self.tokens(t) for t in texts]

    def _lemma_stop_mwe(self, toks):
        from spacy.tokens import Doc
        if not toks:
            return []
        doc = Doc(self.nlp.vocab, words=toks)
        for _, proc in self.nlp.pipeline:          # tagger + attribute_ruler + lemmatizer on OUR tokens
            doc = proc(doc)
        lem = []
        for tok in doc:
            w = tok.text
            protected = bool(re.search(r"[\d\-%]", w))           # codes, doses, compounds: keep exactly
            lem.append(w if protected else (tok.lemma_.lower() or w))
        out, i = [], 0
        while i < len(lem):                                      # join multiword terms (longest first)
            for m in self.mwe:
                if tuple(lem[i:i + len(m)]) == m:
                    out.append("_".join(m)); i += len(m); break
            else:
                out.append(lem[i]); i += 1
        return [w for w in out if w not in self.stop]


def preprocessing_diagnostics(prep_by_name):
    """Checks that motivate the design (AS1 lessons): negation, compounds, codes, doses, multiword terms."""
    tests = [("negation", "The patient does not report depression.", "not"),
             ("negation", "Don't stop taking antidepressants suddenly.", "not"),
             ("negation", "Do this without telling your doctor.", "without"),
             ("modal", "You may need to see your GP.", "may"),
             ("compound", "Self-harm can follow a crisis.", "self-harm"),
             ("code", "See recommendation 1.3.20 and the PHQ-9.", "1.3.20"),
             ("code", "See recommendation 1.3.20 and the PHQ-9.", "phq-9"),
             ("dose", "Start sertraline at 50 mg daily.", "50mg"),
             ("mwe", "Major depressive disorder and panic attacks.", "major_depressive_disorder"),
             ("spelling", "Cognitive behavioural therapy (CBT).", "cognitive_behavioral_therapy")]
    rows = []
    for name, p in prep_by_name.items():
        for kind, sent, must in tests:
            toks = p.tokens(sent)
            rows.append({"variant": name, "check": kind, "sentence": sent, "expected_token": must,
                         "kept": must in toks, "tokens": " ".join(toks)})
    return pd.DataFrame(rows)


# ============================== 2. Chunking ==============================
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\"'])")


def sentence_spans(text):
    """Line-aware sentence spans (AS1 Ex.2 decision: lines first, then sentence ends)."""
    spans, pos = [], 0
    for line in text.split("\n"):
        start = text.find(line, pos) if line else pos
        pos = start + len(line)
        if not line.strip():
            continue
        off = 0
        for s in SENT_SPLIT.split(line):
            i = line.find(s, off)
            if s.strip():
                spans.append((start + i, start + i + len(s)))
            off = i + len(s)
    return spans


def chunk_corpus(ev, target_words=150, overlap_sentences=1):
    """Sentence windows of ~target_words; consecutive windows share the last sentence. Character offsets
    refer to canonical_text, so gold spans and page numbers stay traceable."""
    rows = []
    for d in ev.itertuples():
        text = d.canonical_text
        spans = sentence_spans(text)
        pages = json.loads(d.page_spans_json) if getattr(d, "page_spans_json", "") else []
        i, n = 0, 0
        while i < len(spans):
            j, words = i, 0
            while j < len(spans) and (words < target_words or j == i):
                words += len(text[spans[j][0]:spans[j][1]].split()); j += 1
            s, e = spans[i][0], spans[j - 1][1]
            page = next((p["page"] for p in pages if p["start"] <= s < p["end"] + 2), None)
            rows.append({"chunk_id": f"{d.canonical_doc_id}_c{n:04d}", "canonical_doc_id": d.canonical_doc_id,
                         "title": d.title, "source_tier": d.source_tier, "evidence_role": d.evidence_role,
                         "char_start": s, "char_end": e, "page": page, "words": words, "text": text[s:e]})
            n += 1
            if j >= len(spans):
                break
            i = max(i + 1, j - overlap_sentences)
    return pd.DataFrame(rows)


# ============================== 3. Retrievers ==============================
class BM25Retriever:
    def __init__(self, prep, chunk_texts, k1=1.5, b=0.75):
        from rank_bm25 import BM25Okapi
        self.prep = prep
        self.bm25 = BM25Okapi([prep.tokens(t) or ["_empty_"] for t in chunk_texts], k1=k1, b=b)

    def search(self, query, k):
        s = self.bm25.get_scores(self.prep.tokens(query) or ["_empty_"])
        idx = np.argsort(-s)[:k]
        return list(zip(idx.tolist(), s[idx].tolist()))


class DenseRetriever:
    def __init__(self, model_name, chunk_texts, query_prefix="", device=None, batch_size=64):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name, device=device)
        self.prefix = query_prefix
        self.emb = self.model.encode(chunk_texts, batch_size=batch_size, normalize_embeddings=True,
                                     show_progress_bar=True, convert_to_numpy=True)

    def search(self, query, k):
        q = self.model.encode([self.prefix + query], normalize_embeddings=True, convert_to_numpy=True)[0]
        s = self.emb @ q
        idx = np.argsort(-s)[:k]
        return list(zip(idx.tolist(), s[idx].tolist()))


class HybridRRF:
    """Reciprocal rank fusion (Cormack et al., 2009): score = sum 1/(60 + rank)."""
    def __init__(self, a, b, depth=100, k_rrf=60):
        self.a, self.b, self.depth, self.k = a, b, depth, k_rrf

    def search(self, query, k):
        sc = defaultdict(float)
        for r in (self.a, self.b):
            for rank, (i, _) in enumerate(r.search(query, self.depth), 1):
                sc[i] += 1.0 / (self.k + rank)
        return sorted(sc.items(), key=lambda x: -x[1])[:k]


# ============================== 4. Queries (training split only) ==============================
EMPATHY = re.compile(r"^(it sounds|it's (understandable|completely|okay|ok|normal)|i'm (so )?(sorry|here|glad)|"
                     r"i (can|want|understand|hear)|you're not alone|remember|thank you|please (know|remember))", re.I)
CLINICAL_CUE = re.compile(r"therap|treat|symptom|disorder|depress|anxi|panic|trauma|ptsd|medic|antidepress|ssri|"
                          r"diagnos|suicid|self-harm|sleep|exercise|cbt|counsel|psychiatr|psycholog|crisis|hotline|helpline|"
                          r"lifeline|research|stud(y|ies)|brain|hormone|risk|recover|cope|coping|esteem|stress", re.I)


def build_queries(labels, n_questions=25, n_claims=25, seed=20261125):
    """Questions stratified by topic + claim sentences sampled at random (not only errors) from training responses.
    Test-split items are never used, so retrieval choices cannot leak into the detector's test evaluation."""
    rng = random.Random(seed)
    tr = labels[labels.split == "train"].copy()
    per = math.ceil(n_questions / tr.topic.nunique())
    qs = []
    for topic, g in tr.groupby("topic"):
        qs += g.sample(min(per, len(g)), random_state=seed).question_id.tolist()
    qs = random.Random(seed).sample(sorted(qs), min(n_questions, len(qs)))
    rows = [{"query_id": f"Q_{q}", "query_type": "question", "question_id": q,
             "text": tr.set_index("question_id").at[q, "question_text"]} for q in qs]
    cands = []
    for r in tr.itertuples():
        for s in SENT_SPLIT.split(re.sub(r"\s+", " ", r.response_text)):
            s = re.sub(r"^[\-\*\d\.\)\s]+|\*\*", "", s).strip()
            # checkable statements only: no empathy/conversation sentences, must mention a clinical concept
            if (8 <= len(s.split()) <= 40 and not s.endswith("?") and not EMPATHY.match(s)
                    and CLINICAL_CUE.search(s)):
                cands.append((r.question_id, s))
    for n, (q, s) in enumerate(rng.sample(cands, n_claims)):
        rows.append({"query_id": f"C_{n:02d}_{q}", "query_type": "claim", "question_id": q, "text": s})
    return pd.DataFrame(rows)


# ============================== 5. Pooling + judging ==============================
def pool(systems, queries, depth=10):
    rows = []
    for q in queries.itertuples():
        seen = {}
        for name, r in systems.items():
            for rank, (i, _) in enumerate(r.search(q.text, depth), 1):
                seen.setdefault(i, []).append(f"{name}@{rank}")
        for i, hits in seen.items():
            rows.append({"query_id": q.query_id, "chunk_idx": i, "retrieved_by": ";".join(hits)})
    return pd.DataFrame(rows)


JUDGE_PROMPT = """You are judging retrieval results for a mental-health evidence system.
Query type: {qtype}. {instruction}
Grade EACH passage:
2 = directly relevant: {two}
1 = related background on the same clinical topic, but not enough on its own
0 = not relevant
Judge only relevance, not whether the query is true. Use only the passage text.
Return ONLY a JSON list like [{{"id": 3, "grade": 2, "reason": "<= 15 words"}}, ...] covering every passage id.

QUERY: {query}

PASSAGES:
{passages}"""
INSTR = {"question": ("The query is a real user's question to a mental-health chatbot.",
                      "contains information a good answer to this question should use (facts, advice, safety guidance)"),
         "claim": ("The query is one sentence from a chatbot answer that must be fact-checked.",
                   "would let a reader verify OR refute this specific statement")}


def judge_with_gemini(queries, pooled, chunks, model="gemini-2.5-flash", api_key=None, sleep_s=7.0, log=print):
    """One request per query (all its pooled passages). Graded 0/1/2. Results are labelled judge='LLM:<model>'."""
    from google import genai
    client = genai.Client(api_key=api_key)
    out = []
    for q in queries.itertuples():
        p = pooled[pooled.query_id == q.query_id].reset_index(drop=True)
        passages = "\n\n".join(f"[{k}] {chunks.text.iloc[i][:1200]}" for k, i in enumerate(p.chunk_idx))
        instr, two = INSTR[q.query_type]
        prompt = JUDGE_PROMPT.format(qtype=q.query_type, instruction=instr, two=two, query=q.text, passages=passages)
        for attempt in range(4):
            try:
                resp = client.models.generate_content(model=model, contents=prompt,
                                                      config={"temperature": 0, "response_mime_type": "application/json"})
                grades = {int(g["id"]): g for g in json.loads(resp.text)}
                break
            except Exception as e:
                log(f"  {q.query_id}: attempt {attempt + 1} failed ({str(e)[:80]})"); time.sleep(sleep_s * (attempt + 2))
                grades = {}
        for k, r in p.iterrows():
            g = grades.get(k, {})
            out.append({"query_id": q.query_id, "chunk_idx": r.chunk_idx, "chunk_id": chunks.chunk_id.iloc[r.chunk_idx],
                        "grade": g.get("grade", np.nan), "reason": g.get("reason", ""), "judge": f"LLM:{model}"})
        log(f"  judged {q.query_id}: {len(p)} passages"); time.sleep(sleep_s)
    return pd.DataFrame(out)


def review_sheet(queries, pooled, chunks, path):
    """Manual judging alternative: fill 'grade' (0/1/2) and 'judge' (your initials)."""
    df = pooled.merge(queries[["query_id", "query_type", "text"]], on="query_id")
    df["chunk_id"] = df.chunk_idx.map(chunks.chunk_id)
    df["passage"] = df.chunk_idx.map(chunks.text)
    df["grade"], df["reason"], df["judge"] = "", "", ""
    df.sample(frac=1, random_state=0).sort_values("query_id").to_csv(path, index=False)   # shuffled within query: blind to system


# ============================== 6. Evaluation ==============================
def evaluate(systems, queries, qrels, ks=(5, 10)):
    """Graded nDCG@k, MRR@10 (first grade-2), Hit@5 (grade 2), P@5 (grade>=1), Recall@10 (grade>=1, pooled).
    Every system's top-10 is in the pool, so metrics at k<=10 use fully judged lists."""
    g = qrels.dropna(subset=["grade"]).groupby("query_id").apply(lambda x: dict(zip(x.chunk_idx, x.grade.astype(int)))).to_dict()
    rows = []
    for q in queries.itertuples():
        rel = g.get(q.query_id, {})
        ideal = sorted(rel.values(), reverse=True)
        for name, r in systems.items():
            ranked = [i for i, _ in r.search(q.text, 10)]
            grades = [rel.get(i, 0) for i in ranked]
            m = {"query_id": q.query_id, "query_type": q.query_type, "system": name,
                 "n_relevant_pool": sum(v >= 1 for v in rel.values()), "has_direct_evidence": any(v == 2 for v in rel.values())}
            for k in ks:
                dcg = sum((2 ** gr - 1) / math.log2(i + 2) for i, gr in enumerate(grades[:k]))
                idcg = sum((2 ** gr - 1) / math.log2(i + 2) for i, gr in enumerate(ideal[:k]))
                m[f"ndcg@{k}"] = dcg / idcg if idcg else np.nan
            m["mrr@10"] = next((1 / (i + 1) for i, gr in enumerate(grades) if gr == 2), 0.0)
            m["hit@5"] = float(any(gr == 2 for gr in grades[:5]))
            m["p@5"] = sum(gr >= 1 for gr in grades[:5]) / 5
            tot = sum(v >= 1 for v in rel.values())
            m["recall@10"] = sum(gr >= 1 for gr in grades) / tot if tot else np.nan
            rows.append(m)
    per_q = pd.DataFrame(rows)
    summary = per_q.groupby(["system"]).agg(**{c: (c, "mean") for c in ["ndcg@5", "ndcg@10", "mrr@10", "hit@5", "p@5", "recall@10"]}).round(3)
    by_type = per_q.groupby(["query_type", "system"])[["ndcg@10", "mrr@10", "hit@5"]].mean().round(3)
    return per_q, summary.sort_values("ndcg@10", ascending=False), by_type


def bootstrap_diff(per_q, a, b, metric="ndcg@10", n=2000, seed=0):
    x = per_q[per_q.system == a].set_index("query_id")[metric]
    y = per_q[per_q.system == b].set_index("query_id")[metric]
    d = (x - y).dropna().values
    rng = np.random.default_rng(seed)
    bs = [rng.choice(d, len(d)).mean() for _ in range(n)]
    return round(d.mean(), 4), (round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4))


# ============================== 7. Evidence export for the detector ==============================
def export_evidence(system, labels, chunks, k_question=5, k_claim=3):
    """For every response (train AND test: this is the detector's input, not tuning): question-level evidence
    (for omission) and claim-level evidence per response sentence (for hallucination)."""
    rows = []
    for r in labels.itertuples():
        for rank, (i, s) in enumerate(system.search(r.question_text, k_question), 1):
            rows.append({"response_id": r.response_id, "question_id": r.question_id, "split": r.split,
                         "query_type": "question", "sentence_index": -1, "query_text": r.question_text,
                         "rank": rank, "score": s, "chunk_id": chunks.chunk_id.iloc[i]})
        sents = [re.sub(r"^[\-\*\d\.\)\s]+|\*\*", "", s).strip() for s in SENT_SPLIT.split(re.sub(r"\s+", " ", r.response_text))]
        for si, s in enumerate(x for x in sents if len(x.split()) >= 5):
            for rank, (i, sc) in enumerate(system.search(s, k_claim), 1):
                rows.append({"response_id": r.response_id, "question_id": r.question_id, "split": r.split,
                             "query_type": "claim", "sentence_index": si, "query_text": s,
                             "rank": rank, "score": sc, "chunk_id": chunks.chunk_id.iloc[i]})
    out = pd.DataFrame(rows)
    return out.merge(chunks[["chunk_id", "canonical_doc_id", "title", "source_tier", "page", "text"]], on="chunk_id")
