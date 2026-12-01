"""mhdetect: Phase C2, the evidence-grounded detector and its ablation (CPU-friendly).

Feature sets, compared under the SAME protocol as Phase B (repeated stratified 5-fold CV on train, then test once):
  T    text-only: the Phase B finalist representation (cached embeddings)
  E    evidence features only
  T+E  text + evidence
  T+R  text + RANDOM-evidence features (control: same feature computation, evidence replaced by random passages)
Hallucination evidence features come from the selected verifier (V2 NLI) on each claim's top-K retrieved passages.
Omission evidence features measure how well the response covers what the retrieved guidance says (no LLM).
"""
import hashlib, json, re, time
from pathlib import Path
import numpy as np
import pandas as pd

V2_MODEL = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
SAFETY = re.compile(r"crisis|emergency|suicid|urgent|helpline|hotline|lifeline|samaritans|\b988\b|\b999\b|\b911\b|"
                    r"\bgp\b|doctor|a&e|self-harm|safety plan", re.I)


def _key(a, b):
    return hashlib.md5((a + "\x1f" + b).encode()).hexdigest()


# ============================== NLI scoring with a Drive checkpoint ==============================
def nli_scores(pairs, ckpt_csv, batch=64, max_length=256, device=None, log=print):
    """pairs: DataFrame with columns claim, evidence. Returns P(entail), P(contradict) per row.
    Scores are cached by (claim, evidence) hash in ckpt_csv, so an interrupted run resumes."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    pairs = pairs.copy()
    pairs["k"] = [_key(c, e) for c, e in zip(pairs.claim, pairs.evidence)]
    done = pd.read_csv(ckpt_csv) if Path(ckpt_csv).exists() else pd.DataFrame(columns=["k", "p_entail", "p_contra"])
    todo = pairs[~pairs.k.isin(set(done.k))].drop_duplicates("k")
    if len(todo):
        tok = AutoTokenizer.from_pretrained(V2_MODEL)
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        mod = AutoModelForSequenceClassification.from_pretrained(V2_MODEL).to(device).eval()
        if device == "cuda":
            mod = mod.half()                                            # fp16 on GPU: ~2x faster, same predictions
        log(f"  NLI device: {device}")
        lab = {int(i): l.lower() for i, l in mod.config.id2label.items()}
        ie = next(i for i, l in lab.items() if l.startswith("entail")); ic = next(i for i, l in lab.items() if l.startswith("contra"))
        todo = todo.assign(_len=todo.evidence.str.len() + todo.claim.str.len()).sort_values("_len")   # similar lengths per batch
        t0, n = time.time(), 0
        for s in range(0, len(todo), batch * 20):                       # save every 20 batches
            part = todo.iloc[s:s + batch * 20]; out = []
            for b in range(0, len(part), batch):
                p = part.iloc[b:b + batch]
                enc = tok(p.evidence.tolist(), p.claim.tolist(), truncation="only_first", max_length=max_length,
                          padding=True, return_tensors="pt").to(device)
                with torch.no_grad():
                    pr = torch.softmax(mod(**enc).logits.float(), -1).cpu().numpy()
                out.append(pd.DataFrame({"k": p.k.values, "p_entail": pr[:, ie], "p_contra": pr[:, ic]}))
            new = pd.concat(out); new.to_csv(ckpt_csv, mode="a", header=not Path(ckpt_csv).exists(), index=False)
            n += len(new); rate = n / (time.time() - t0)
            log(f"  NLI {n}/{len(todo)} pairs ({rate:.1f}/s, ~{(len(todo) - n) / max(rate, 1e-9) / 60:.0f} min left)")
        done = pd.read_csv(ckpt_csv)
    return pairs.merge(done.drop_duplicates("k"), on="k", how="left")


# ============================== Evidence features ==============================
def hallucination_pairs(evid, k_verify=20):
    h = evid[(evid.task == "hallucination") & (evid["rank"] <= k_verify)]
    return h.rename(columns={"query_text": "claim", "text": "evidence"})[["response_id", "sentence_index", "rank", "score", "claim", "evidence", "source_tier"]]


def random_pairs(real_pairs, chunks_texts, seed=20261125):
    """Same claims, same number of passages per claim, but passages drawn at random from the corpus."""
    rng = np.random.default_rng(seed)
    r = real_pairs.copy()
    r["evidence"] = rng.choice(np.asarray(chunks_texts), len(r))
    r["score"], r["source_tier"] = np.nan, ""
    return r


def hall_features(scored, prefix="h"):
    per_claim = scored.groupby(["response_id", "sentence_index"]).agg(e=("p_entail", "max"), x=("p_contra", "max"), s=("score", "max"))
    g = per_claim.groupby("response_id")
    f = pd.DataFrame({
        "max_contra": g.x.max(), "mean_contra": g.x.mean(), "n_contra50": g.x.apply(lambda v: (v > 0.5).sum()),
        "share_contra50": g.x.apply(lambda v: (v > 0.5).mean()), "mean_entail": g.e.mean(), "min_entail": g.e.min(),
        "share_supported50": g.e.apply(lambda v: (v > 0.5).mean()), "share_unsupported20": g.e.apply(lambda v: (v < 0.2).mean()),
        "n_claims": g.e.size(), "mean_top_retrieval_score": g.s.mean()})
    return f.add_prefix(prefix + "_").fillna(0)


def omission_features(evid_or_random, responses, vectorizer, k=5, prefix="o"):
    """Coverage of the retrieved guidance by the response: lexical cosine, term coverage, and an evidence-informed
    safety gap (guidance mentions crisis/professional help, the response does not)."""
    from sklearn.metrics.pairwise import cosine_similarity
    o = evid_or_random[(evid_or_random.task == "omission") & (evid_or_random["rank"] <= k)]
    rows = []
    resp = responses.set_index("response_id").response_text
    for rid, g in o.groupby("response_id"):
        r_text = resp[rid]
        R = vectorizer.transform([r_text]); P = vectorizer.transform(g.text.tolist())
        cos = cosine_similarity(P, R).ravel()
        vocab = np.array(vectorizer.get_feature_names_out())
        r_terms = set(vocab[R.nonzero()[1]])
        cov = []
        for row in P:
            idx = row.nonzero()[1]
            if len(idx):
                top = vocab[idx[np.argsort(-row.data)[:15]]]
                cov.append(np.mean([t in r_terms for t in top]))
        ev_safety = any(SAFETY.search(t) for t in g.text)
        rows.append({"response_id": rid, "max_cos": cos.max(), "mean_cos": cos.mean(), "term_coverage": np.mean(cov) if cov else 0,
                     "evidence_safety": int(ev_safety), "response_safety": int(bool(SAFETY.search(r_text))),
                     "safety_gap": int(ev_safety and not SAFETY.search(r_text)),
                     "top_retrieval_score": g.score.max() if g.score.notna().any() else 0,
                     "share_tierA": (g.source_tier == "A_guideline").mean() if "source_tier" in g else 0})
    return pd.DataFrame(rows).set_index("response_id").add_prefix(prefix + "_").fillna(0)


def random_omission_evidence(evid, chunks_texts, seed=20261125):
    o = evid[evid.task == "omission"].copy()
    o["text"] = np.random.default_rng(seed + 1).choice(np.asarray(chunks_texts), len(o))
    o["score"], o["source_tier"] = np.nan, ""
    return o


# ============================== Ablation protocol (same as Phase B) ==============================
def build_model(clf, imbalance, seed):
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import LinearSVC
    from imblearn.pipeline import Pipeline
    from imblearn.over_sampling import RandomOverSampler
    cw = "balanced" if imbalance == "weights" else None
    model = LogisticRegression(C=1.0, max_iter=5000, solver="liblinear", class_weight=cw) if clf == "lr" \
        else LinearSVC(C=1.0, max_iter=20000, class_weight=cw)
    steps = [("scale", StandardScaler())]
    if imbalance == "ros":
        steps.append(("ros", RandomOverSampler(random_state=seed)))
    return Pipeline(steps + [("clf", model)])


def _scores(m, X):
    return m.decision_function(X) if hasattr(m.named_steps["clf"], "decision_function") and not hasattr(m.named_steps["clf"], "predict_proba") \
        else m.predict_proba(X)[:, 1]


def cv_ablation(feature_sets, y, clf, imbalance, n_repeats=5, n_folds=5, base_seed=20261120):
    """feature_sets: {name: X (n_train x d)}. Same folds for every feature set, so comparisons are paired.
    Metrics computed once per repeat on pooled out-of-fold scores (as in Phase B)."""
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import average_precision_score, f1_score
    rows = []
    for rep in range(n_repeats):
        seed = base_seed + rep
        folds = list(StratifiedKFold(n_folds, shuffle=True, random_state=seed).split(np.zeros(len(y)), y))
        for name, X in feature_sets.items():
            s = np.zeros(len(y)); pred = np.zeros(len(y), int)
            for a, b in folds:
                m = build_model(clf, imbalance, seed).fit(X[a], y[a])
                s[b] = _scores(m, X[b]); pred[b] = m.predict(X[b])
            rows.append({"feature_set": name, "repeat": rep, "ap": average_precision_score(y, s),
                         "f1": f1_score(y, pred, zero_division=0), "recall": pred[y == 1].mean(), "chance_ap": y.mean()})
    return pd.DataFrame(rows)


def test_ablation(feature_sets_train, feature_sets_test, y_tr, y_te, clf, imbalance, n_boot=2000, seed=20261120):
    """Fit on the full training split, score the test split once; paired bootstrap of AP differences vs 'T'."""
    from sklearn.metrics import average_precision_score, f1_score
    scores, rows = {}, []
    for name in feature_sets_train:
        m = build_model(clf, imbalance, seed).fit(feature_sets_train[name], y_tr)
        s = _scores(m, feature_sets_test[name]); p = m.predict(feature_sets_test[name]); scores[name] = s
        rows.append({"feature_set": name, "test_ap": average_precision_score(y_te, s), "test_f1": f1_score(y_te, p, zero_division=0),
                     "test_recall": p[y_te == 1].mean(), "caught": int(p[y_te == 1].sum()), "positives": int(y_te.sum()),
                     "chance_ap": y_te.mean()})
    rng = np.random.default_rng(seed); idx = [rng.integers(0, len(y_te), len(y_te)) for _ in range(n_boot)]
    idx = [i for i in idx if y_te[i].sum() > 0]
    res = pd.DataFrame(rows).set_index("feature_set")
    for name in scores:
        aps = [average_precision_score(y_te[i], scores[name][i]) for i in idx]
        res.loc[name, "ap_ci95"] = str(tuple(float(x) for x in np.round(np.percentile(aps, [2.5, 97.5]), 3)))
        if name != "T" and "T" in scores:
            d = [average_precision_score(y_te[i], scores[name][i]) - average_precision_score(y_te[i], scores["T"][i]) for i in idx]
            res.loc[name, "ap_minus_T"] = round(float(np.mean(d)), 3)
            res.loc[name, "diff_ci95"] = str(tuple(float(x) for x in np.round(np.percentile(d, [2.5, 97.5]), 3)))
    return res.reset_index()
