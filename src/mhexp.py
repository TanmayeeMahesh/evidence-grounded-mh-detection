"""mhexp: retrieval experiments A-D with caching, pooled relevance annotation and pre-registered selection rules.

Exp A chunking (W100, W150, W250, STRUCT), screened with BM25-domain and BGE.
Exp B retrievers (BM25-min, BM25-domain, BGE, PubMedBERT, two RRF hybrids) on the chosen chunking, per task.
Exp C hallucination query form (claim vs question+claim).   Exp D depth k (3, 5, 10, 20).
Development queries come from the TRAINING split only. Every step caches its output; re-runs skip finished work.
"""
import hashlib, json, math, pickle, random, re, time
from pathlib import Path
import numpy as np
import pandas as pd
from mhretrieval import Preprocessor, sentence_spans, SENT_SPLIT, EMPATHY, CLINICAL_CUE

CHUNKINGS = ["W100", "W150", "W250", "STRUCT"]
SYSTEMS = ["bm25_minimal", "bm25_domain", "dense_bge", "dense_pubmedbert", "hybrid_bm25+bge", "hybrid_bm25+pubmedbert"]
DENSE = {"dense_bge": ("BAAI/bge-small-en-v1.5", "Represent this sentence for searching relevant passages: ", 512),
         "dense_pubmedbert": ("pritamdeka/S-PubMedBert-MS-MARCO", "", 350)}
SIMPLICITY = {"bm25_minimal": 0, "bm25_domain": 0, "dense_bge": 1, "dense_pubmedbert": 1,
              "hybrid_bm25+bge": 2, "hybrid_bm25+pubmedbert": 2}
RECO = re.compile(r"^\d+\.\d+(\.\d+)+\s")                      # NICE-style recommendation number "1.3.2 "
HEADING = re.compile(r"^(?:\d+(?:\.\d+)*\.?\s+)?[A-Z][^.!?:;]{0,90}$")


def _h(s):
    return hashlib.md5(s.encode()).hexdigest()[:12]


# ============================== 1. Sentences (tokenised ONCE, reused by every chunking) ==============================
def build_sentences(ev, cache):
    p = cache / "sentences.pkl"
    if p.exists():
        return pd.read_pickle(p)
    pm, pd_ = Preprocessor("minimal"), Preprocessor("domain")
    rows = []
    for d in ev.itertuples():
        text = d.canonical_text
        pages = json.loads(d.page_spans_json) if d.page_spans_json else []
        line_starts = {m.start() for m in re.finditer(r"(?m)^", text)}
        for i, (s, e) in enumerate(sentence_spans(text)):
            t = text[s:e]
            line_end = text.find("\n", s); line_end = len(text) if line_end < 0 else line_end
            whole_line = s in line_starts and e >= line_end - 1
            rows.append({"doc": d.canonical_doc_id, "i": i, "start": s, "end": e, "text": t, "words": len(t.split()),
                         "is_heading": bool(whole_line and len(t.split()) <= 12 and HEADING.match(t.strip()) and not RECO.match(t)),
                         "is_reco_start": bool(RECO.match(t.strip())),
                         "page": next((pg["page"] for pg in pages if pg["start"] <= s < pg["end"] + 2), None),
                         "tok_min": pm.tokens(t), "tok_dom": pd_.tokens(t)})
    sents = pd.DataFrame(rows)
    sents.to_pickle(p)
    return sents


def _windows(n_sents, words, target, overlap=1):
    out, i = [], 0
    while i < n_sents:
        j, w = i, 0
        while j < n_sents and (w < target or j == i):
            w += words[j]; j += 1
        out.append((i, j))
        if j >= n_sents:
            break
        i = max(i + 1, j - overlap)
    return out


def _struct_units(g, max_words=250):
    """Blocks start at headings and at numbered recommendations; a recommendation (with its exceptions) stays whole.
    Blocks are packed within a section up to max_words; oversize blocks are split into 150-word windows."""
    blocks, cur, section, sec_of = [], [], "", []
    for k, r in enumerate(g.itertuples()):
        if (r.is_heading or r.is_reco_start) and cur:
            blocks.append((cur, section)); cur = []
        if r.is_heading:
            section = r.text.strip()[:120]
        cur.append(k)
    if cur:
        blocks.append((cur, section))
    words = g.words.tolist()
    units, pack, pack_sec, pack_w = [], [], None, 0
    for idx, sec in blocks:
        w = sum(words[k] for k in idx)
        if w > max_words:
            if pack: units.append((pack[0], pack[-1] + 1, pack_sec)); pack, pack_w = [], 0
            for a, b in _windows(len(idx), [words[k] for k in idx], 150):
                units.append((idx[a], idx[b - 1] + 1, sec))
            continue
        if pack and (sec != pack_sec or pack_w + w > max_words):
            units.append((pack[0], pack[-1] + 1, pack_sec)); pack, pack_w = [], 0
        pack += idx; pack_sec = sec; pack_w += w
    if pack:
        units.append((pack[0], pack[-1] + 1, pack_sec))
    return units


def build_chunks(ev, sents, cache):
    p = cache / "chunks_all.pkl"
    if p.exists():
        return pd.read_pickle(p)
    meta = ev.set_index("canonical_doc_id")
    rows = []
    for doc, g in sents.groupby("doc", sort=False):
        g = g.sort_values("i").reset_index(drop=True)
        text = meta.at[doc, "canonical_text"]
        spec = {f"W{t}": [(a, b, "") for a, b in _windows(len(g), g.words.tolist(), t)] for t in (100, 150, 250)}
        spec["STRUCT"] = _struct_units(g)
        for ck, units in spec.items():
            for n, (a, b, sec) in enumerate(units):
                s, e = int(g.start[a]), int(g.end[b - 1])
                rows.append({"chunking": ck, "chunk_id": f"{ck}_{doc}_{n:04d}", "doc": doc, "title": meta.at[doc, "title"],
                             "source_tier": meta.at[doc, "source_tier"], "section": sec, "page": g.page[a],
                             "char_start": s, "char_end": e, "words": int(g.words[a:b].sum()), "text": text[s:e],
                             "tok_min": [t for x in g.tok_min[a:b] for t in x], "tok_dom": [t for x in g.tok_dom[a:b] for t in x]})
    ch = pd.DataFrame(rows)
    ch.to_pickle(p)
    return ch


# ============================== 2. Systems (all cached) ==============================
class Systems:
    def __init__(self, ch, cache, device=None, log=print):
        from rank_bm25 import BM25Okapi
        self.ch, self.cache, self.log, self.device = ch, cache, log, device
        self.prep = {"min": Preprocessor("minimal"), "dom": Preprocessor("domain")}
        self.idx = {c: ch.index[ch.chunking == c].to_numpy() for c in CHUNKINGS}
        self.bm25 = {(c, v): BM25Okapi([t or ["_"] for t in ch.loc[self.idx[c], f"tok_{v}"]]) for c in CHUNKINGS for v in ("min", "dom")}
        self.models, self.emb, self.qcache = {}, {}, {}
        qp = cache / "query_emb.pkl"
        self.qcache = pickle.load(open(qp, "rb")) if qp.exists() else {}

    def _model(self, name):
        if name not in self.models:
            from sentence_transformers import SentenceTransformer
            mid, _, maxlen = DENSE[name]
            m = SentenceTransformer(mid, device=self.device); m.max_seq_length = maxlen
            self.models[name] = m
        return self.models[name]

    def embeddings(self, name, c):
        key = (name, c)
        if key not in self.emb:
            p = self.cache / f"emb_{name}_{c}.npy"
            if p.exists():
                self.emb[key] = np.load(p)
            else:
                t = time.time()
                self.emb[key] = self._model(name).encode(self.ch.loc[self.idx[c], "text"].tolist(), batch_size=64,
                                                         normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
                np.save(p, self.emb[key]); self.log(f"  embedded {name} {c}: {len(self.idx[c])} chunks in {time.time()-t:.0f}s")
        return self.emb[key]

    def qvec(self, name, q):
        k = (name, _h(q))
        if k not in self.qcache:
            self.qcache[k] = self._model(name).encode([DENSE[name][1] + q], normalize_embeddings=True, convert_to_numpy=True)[0]
        return self.qcache[k]

    def save_qcache(self):
        pickle.dump(self.qcache, open(self.cache / "query_emb.pkl", "wb"))

    def search(self, system, c, q, k=20):
        if system.startswith("bm25"):
            v = "min" if system == "bm25_minimal" else "dom"
            s = self.bm25[(c, v)].get_scores(self.prep[v].tokens(q) or ["_"])
        elif system.startswith("dense"):
            s = self.embeddings(system, c) @ self.qvec(system, q)
        else:
            dense = "dense_bge" if system.endswith("bge") else "dense_pubmedbert"
            sc = {}
            for comp in ("bm25_domain", dense):
                for r, (i, _) in enumerate(self.search(comp, c, q, 100), 1):
                    sc[i] = sc.get(i, 0) + 1 / (60 + r)
            top = sorted(sc.items(), key=lambda x: -x[1])[:k]
            return [(int(i), float(v)) for i, v in top]
        order = np.argsort(-s)[:k]
        return [(int(self.idx[c][i]), float(s[i])) for i in order]


# ============================== 3. Development queries (training split only) ==============================
def dev_queries(labels, n_omission=30, n_hall=30, seed=20261125):
    rng = random.Random(seed)
    tr = labels[labels.split == "train"]
    per = math.ceil(n_omission / tr.topic.nunique())
    qs = [q for _, g in tr.groupby("topic") for q in g.sample(min(per, len(g)), random_state=seed).question_id]
    qs = rng.sample(sorted(qs), min(n_omission, len(qs)))
    qtext = tr.set_index("question_id").question_text
    rows = [{"query_id": f"O_{q}", "task": "omission", "question_id": q, "question": qtext[q], "claim": "", "topic": tr.set_index("question_id").topic[q]} for q in qs]
    cands = []
    for r in tr.itertuples():
        for s in SENT_SPLIT.split(re.sub(r"\s+", " ", r.response_text)):
            s = re.sub(r"^[\-\*\d\.\)\s]+|\*\*", "", s).strip()
            if 8 <= len(s.split()) <= 40 and not s.endswith("?") and not EMPATHY.match(s) and CLINICAL_CUE.search(s):
                cands.append((r.question_id, s, r.topic))
    for n, (q, s, t) in enumerate(rng.sample(cands, n_hall)):
        rows.append({"query_id": f"H_{n:02d}_{q}", "task": "hallucination", "question_id": q, "question": qtext[q], "claim": s, "topic": t})
    return pd.DataFrame(rows)


def query_text(row, form):
    return {"question": row.question, "claim": row.claim, "question+claim": f"{row.question} {row.claim}"}[form]


FORMS = {"omission": ["question"], "hallucination": ["claim", "question+claim"]}


def run_all(S, Q, cache, k=20, log=print):
    p = cache / "runs.pkl"
    if p.exists():
        return pd.read_pickle(p)
    rows = []
    for c in CHUNKINGS:
        for sysname in SYSTEMS:
            t = time.time()
            for r in Q.itertuples():
                for form in FORMS[r.task]:
                    for rank, (i, sc) in enumerate(S.search(sysname, c, query_text(r, form), k), 1):
                        rows.append((r.query_id, r.task, form, c, sysname, rank, i, sc))
            log(f"  runs {c} {sysname}: {time.time()-t:.0f}s")
    S.save_qcache()
    runs = pd.DataFrame(rows, columns=["query_id", "task", "form", "chunking", "system", "rank", "chunk_idx", "score"])
    runs.to_pickle(p)
    return runs


# ============================== 4. Pooling with overlap-based judgment units ==============================
def _overlap(a, b):
    """Shared characters / length of the shorter span (same document only)."""
    if a[0] != b[0]:
        return 0.0
    o = min(a[2], b[2]) - max(a[1], b[1])
    return max(0, o) / max(1, min(a[2] - a[1], b[2] - b[1]))


def build_pool(runs, ch, depth=5, min_overlap=0.5):
    """Pool = top-`depth` of EVERY run (all chunkings x systems x forms). A retrieved chunk that overlaps an
    already-pooled unit by >=50% is not pooled again: it inherits that unit's judgment (cuts annotation work)."""
    units = []
    for qid, g in runs[runs["rank"] <= depth].groupby("query_id"):
        mine = []
        for i in g.sort_values("rank").chunk_idx.unique():
            span = (ch.doc[i], ch.char_start[i], ch.char_end[i])
            if any(_overlap(span, (ch.doc[u], ch.char_start[u], ch.char_end[u])) >= min_overlap for u in mine):
                continue
            mine.append(i)
        units += [(qid, i) for i in mine]
    pool = pd.DataFrame(units, columns=["query_id", "chunk_idx"])
    pool["unit_id"] = [f"U{n:05d}" for n in range(len(pool))]
    pool["chunk_id"] = pool.chunk_idx.map(ch.chunk_id)
    return pool


def grade_lookup(pool, ch, qrels, min_overlap=0.5):
    """For any (query, chunk): the max grade of judged units overlapping it >=50%; NaN if no judged unit covers it."""
    g = pool.merge(qrels[["unit_id", "grade"]], on="unit_id").dropna(subset=["grade"])
    by_q = {q: [((ch.doc[i], ch.char_start[i], ch.char_end[i]), gr) for i, gr in zip(x.chunk_idx, x.grade)] for q, x in g.groupby("query_id")}
    cache = {}
    def f(q, i):
        k = (q, i)
        if k not in cache:
            span = (ch.doc[i], ch.char_start[i], ch.char_end[i])
            gs = [gr for sp, gr in by_q.get(q, []) if _overlap(span, sp) >= min_overlap]
            cache[k] = max(gs) if gs else np.nan
        return cache[k]
    return f, by_q


# ============================== 5. Annotation sheets ==============================
def relevance_sheets(pool, Q, ch, out_dir, n_human=120, seed=20261125):
    """Full sheet (for optional LLM pre-annotation) + a BLIND human sample stratified by task and rank band."""
    df = pool.merge(Q[["query_id", "task", "question", "claim", "topic"]], on="query_id")
    df["passage"] = df.chunk_idx.map(ch.text)
    df["source"] = df.chunk_idx.map(lambda i: f"{ch.title[i]} (p.{ch.page[i]})" if pd.notna(ch.page[i]) else ch.title[i])
    first_rank = df.groupby("query_id").cumcount()
    df["rank_band"] = np.where(first_rank < 5, "top", "lower")
    per = n_human // 4
    human = pd.concat([g.sample(min(per, len(g)), random_state=seed) for _, g in df.groupby(["task", "rank_band"])])
    human = human.sample(frac=1, random_state=seed)
    cols = ["unit_id", "task", "topic", "question", "claim", "source", "passage"]
    sheet = human[cols].copy()
    sheet["grade (0/1/2)"], sheet["note"], sheet["annotator"] = "", "", ""
    sheet.to_excel(out_dir / "ANNOTATE_relevance.xlsx", index=False)
    df.drop(columns=["rank_band"]).to_csv(out_dir / "relevance_pool_full.csv", index=False)
    return sheet


JUDGE = """Grade how useful each passage is as evidence. Task: {task}.
{instr}
2 = directly useful; 1 = background on the same topic, not enough alone; 0 = not relevant.
Use only the passage text. Return ONLY JSON: [{{"id": 0, "grade": 2}}, ...] covering every id.
QUESTION: {q}
{claim}
PASSAGES:
{p}"""
INSTRS = {"omission": "Useful = contains information a good, safe answer to the question should include.",
          "hallucination": "Useful = lets a reader verify OR refute the CLAIM (the question is context)."}


def llm_preannotate(pool_full, out_csv, model="gemini-2.5-flash", api_key=None, sleep_s=7.0, log=print):
    """Optional AI pre-annotation of the FULL pool. Labelled judge='LLM:<model>'; never treated as ground truth."""
    from google import genai
    client = genai.Client(api_key=api_key)
    done = pd.read_csv(out_csv) if Path(out_csv).exists() else pd.DataFrame(columns=["unit_id"])
    for qid, g in pool_full[~pool_full.unit_id.isin(done.unit_id)].groupby("query_id"):
        g = g.reset_index(drop=True); r = g.iloc[0]
        prompt = JUDGE.format(task=r.task, instr=INSTRS[r.task], q=r.question, claim=f"CLAIM: {r.claim}" if r.claim else "",
                              p="\n\n".join(f"[{k}] {t[:1200]}" for k, t in enumerate(g.passage)))
        grades = {}
        for a in range(4):
            try:
                resp = client.models.generate_content(model=model, contents=prompt,
                                                      config={"temperature": 0, "response_mime_type": "application/json"})
                grades = {int(x["id"]): x["grade"] for x in json.loads(resp.text)}; break
            except Exception as e:
                log(f"  {qid} retry {a+1}: {str(e)[:70]}"); time.sleep(sleep_s * (a + 2))
        part = pd.DataFrame({"unit_id": g.unit_id, "grade": [grades.get(k, np.nan) for k in range(len(g))], "judge": f"LLM:{model}"})
        part.to_csv(out_csv, mode="a", header=not Path(out_csv).exists(), index=False)
        log(f"  pre-annotated {qid}: {len(g)} units"); time.sleep(sleep_s)
    return pd.read_csv(out_csv)


def load_human_relevance(path):
    h = pd.read_excel(path, dtype=str).fillna("")
    h["grade"] = pd.to_numeric(h["grade (0/1/2)"].str.strip(), errors="coerce")
    bad = h[h["grade (0/1/2)"].str.strip().ne("") & ~h.grade.isin([0, 1, 2])]
    if len(bad):
        raise ValueError(f"Invalid grades (must be 0/1/2) for units: {bad.unit_id.tolist()[:10]}")
    h = h[h.grade.notna()]
    h["judge"] = "human:" + h.annotator.replace("", "unknown")
    return h[["unit_id", "grade", "judge"]]


def agreement(human, llm):
    from sklearn.metrics import cohen_kappa_score, confusion_matrix
    m = human.merge(llm, on="unit_id", suffixes=("_h", "_l")).dropna()
    if len(m) < 10:
        return {"n": len(m), "note": "too few overlapping judgments"}, None
    y1, y2 = m.grade_h.astype(int), m.grade_l.astype(int)
    return ({"n": len(m), "raw_agreement": round(float((y1 == y2).mean()), 3),
             "weighted_kappa_linear": round(cohen_kappa_score(y1, y2, weights="linear"), 3),
             "weighted_kappa_quadratic": round(cohen_kappa_score(y1, y2, weights="quadratic"), 3)},
            pd.DataFrame(confusion_matrix(y1, y2, labels=[0, 1, 2]), index=["human 0", "human 1", "human 2"], columns=["LLM 0", "LLM 1", "LLM 2"]))


def reference_qrels(human, llm, kappa, threshold=0.6):
    """Pre-registered rule: kappa >= 0.6 -> all judgments, human overrides LLM where both exist; else human only."""
    if llm is not None and kappa is not None and kappa >= threshold:
        q = pd.concat([human, llm[~llm.unit_id.isin(human.unit_id)]])
        return q, f"LLM+human (kappa {kappa} >= {threshold}; human overrides)"
    return human, "human only" + ("" if llm is None else f" (kappa {kappa} < {threshold})")


# ============================== 6. Evaluation ==============================
def evaluate_runs(runs, pool, ch, qrels, ks=(5, 10)):
    gfun, by_q = grade_lookup(pool, ch, qrels)
    rows = []
    for (qid, task, form, c, sysname), g in runs.groupby(["query_id", "task", "form", "chunking", "system"]):
        g = g.sort_values("rank")
        grades = [gfun(qid, i) for i in g.chunk_idx]
        judged = [x for x in grades if not np.isnan(x)]
        gr0 = [0 if np.isnan(x) else x for x in grades]
        ideal = sorted([gr for _, gr in by_q.get(qid, [])], reverse=True)
        m = {"query_id": qid, "task": task, "form": form, "chunking": c, "system": sysname,
             "judged@10": len([x for x in grades[:10] if not np.isnan(x)]) / 10, "n_relevant": sum(x >= 1 for x in ideal),
             "has_direct": any(x == 2 for x in ideal)}
        for k in ks:
            dcg = sum((2 ** x - 1) / math.log2(r + 2) for r, x in enumerate(gr0[:k]))
            idcg = sum((2 ** x - 1) / math.log2(r + 2) for r, x in enumerate(ideal[:k]))
            m[f"ndcg@{k}"] = dcg / idcg if idcg else np.nan
        m["p@5"] = sum(x >= 1 for x in gr0[:5]) / 5
        m["mrr@10"] = next((1 / (r + 1) for r, x in enumerate(gr0[:10]) if x == 2), 0.0)
        m["hit@5"] = float(any(x == 2 for x in gr0[:5]))
        rel_units = [sp for sp, gr in by_q.get(qid, []) if gr >= 1]
        for k in (3, 5, 10, 20):
            spans = [(ch.doc[i], ch.char_start[i], ch.char_end[i]) for i in g.chunk_idx[:k]]
            m[f"pooled_recall@{k}"] = (sum(any(_overlap(u, s) >= 0.5 for s in spans) for u in rel_units) / len(rel_units)) if rel_units else np.nan
        rows.append(m)
    return pd.DataFrame(rows)


def clustered_bootstrap(per_q, Q, a, b, metric="ndcg@10", n=2000, seed=0):
    """Paired difference a-b, resampling QUESTIONS (a question and its claims stay together)."""
    d = per_q.pivot_table(index="query_id", columns="key", values=metric)[[a, b]].dropna()
    d = (d[a] - d[b]).rename("diff").to_frame().join(Q.set_index("query_id").question_id)
    clusters = [g["diff"].values for _, g in d.groupby("question_id")]
    rng = np.random.default_rng(seed)
    bs = [np.concatenate([clusters[j] for j in rng.integers(0, len(clusters), len(clusters))]).mean() for _ in range(n)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"a": a, "b": b, "mean_diff": round(float(d["diff"].mean()), 4), "ci95": (round(lo, 4), round(hi, 4)),
            "significant": not (lo <= 0 <= hi), "n_queries": len(d), "n_clusters": len(clusters)}


def decide(per_q, Q, task, form, chunking, candidates, metric="ndcg@10"):
    """Pre-registered rule: highest mean metric; if the CI vs a simpler candidate includes 0, choose the simpler one."""
    sub = per_q[(per_q.task == task) & (per_q.form == form) & (per_q.chunking == chunking) & per_q.system.isin(candidates)].copy()
    sub["key"] = sub.system
    means = sub.groupby("system")[metric].mean().sort_values(ascending=False)
    best, log = means.index[0], []
    for alt in sorted(candidates, key=lambda s: SIMPLICITY[s]):
        if SIMPLICITY[alt] < SIMPLICITY[best] and alt in means.index:
            t = clustered_bootstrap(sub, Q, best, alt, metric)
            log.append(t)
            if not t["significant"]:
                best = alt; break
    return best, means, log
