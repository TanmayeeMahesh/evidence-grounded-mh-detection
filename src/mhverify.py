"""mhverify: Experiment E, claim-evidence verification with pretrained models (no fine-tuning).

V0 cosine similarity (bge-small)                    baseline only: cannot tell support from contradiction
V1 cross-encoder/nli-deberta-v3-base                NLI (SNLI+MNLI): entailment / contradiction / neutral
V2 MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli     NLI incl. FEVER fact-checking data
V3 MiniCheck (Flan-T5-Large)                        factual-consistency checker: supported / not supported only
V4 google/flan-t5-large, prompted                   instruction model, constrained choice among 3 answers
Labels used everywhere: supported / contradicted / insufficient (human sheet also allows partially_supported).
"""
import time
import numpy as np
import pandas as pd

LABELS = ["supported", "contradicted", "insufficient"]


def _nli_map(id2label):
    m = {}
    for i, l in id2label.items():
        l = l.lower()
        m[int(i)] = "supported" if l.startswith("entail") else "contradicted" if l.startswith("contra") else "insufficient"
    return m


def v0_cosine(pairs, device=None):
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer("BAAI/bge-small-en-v1.5", device=device)
    a = m.encode(pairs.claim.tolist(), normalize_embeddings=True, batch_size=64)
    b = m.encode(pairs.evidence.tolist(), normalize_embeddings=True, batch_size=64)
    s = (a * b).sum(1)
    return pd.DataFrame({"V0_score_support": s, "V0_label": np.nan})        # no label: similarity is not a verdict


def _hf_nli(pairs, model_id, tag, device, batch=16):
    import torch
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tok = AutoTokenizer.from_pretrained(model_id)
    mod = AutoModelForSequenceClassification.from_pretrained(model_id).to(device).eval()
    lab = _nli_map(mod.config.id2label)
    probs = []
    for i in range(0, len(pairs), batch):
        p = pairs.iloc[i:i + batch]
        enc = tok(p.evidence.tolist(), p.claim.tolist(), truncation="only_first", max_length=512, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            probs.append(torch.softmax(mod(**enc).logits, -1).cpu().numpy())
    P = np.vstack(probs)
    out = pd.DataFrame({f"{tag}_p_{lab[j]}": P[:, j] for j in range(P.shape[1])})
    out[f"{tag}_label"] = [lab[j] for j in P.argmax(1)]
    out[f"{tag}_score_support"] = out[f"{tag}_p_supported"]
    return out


def v1_nli(pairs, device="cuda"):
    return _hf_nli(pairs, "cross-encoder/nli-deberta-v3-base", "V1", device)


def v2_nli_fever(pairs, device="cuda"):
    return _hf_nli(pairs, "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli", "V2", device)


def v3_minicheck(pairs, cache_dir="/content/minicheck_ckpts"):
    from minicheck.minicheck import MiniCheck
    scorer = MiniCheck(model_name="flan-t5-large", cache_dir=cache_dir)
    pred, prob, _, _ = scorer.score(docs=pairs.evidence.tolist(), claims=pairs.claim.tolist())
    return pd.DataFrame({"V3_score_support": prob, "V3_label": ["supported" if x == 1 else "not_supported" for x in pred]})


V4_PROMPT = ("Premise: {e}\n\nHypothesis: {c}\n\nDoes the premise entail the hypothesis?\n"
             "OPTIONS:\n- yes\n- it is not possible to tell\n- no")
V4_OPTIONS = {"supported": "yes", "insufficient": "it is not possible to tell", "contradicted": "no"}


def v4_flan_prompted(pairs, device="cuda"):
    """FLAN's own NLI instruction template; the answer is chosen by comparing the model's log-likelihood of the three
    option strings (constrained scoring), so the output is always one of the three labels."""
    import torch
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    tok = AutoTokenizer.from_pretrained("google/flan-t5-large")
    mod = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-large").to(device).eval()
    opt_ids = {k: tok(v, return_tensors="pt").input_ids.to(device) for k, v in V4_OPTIONS.items()}
    rows = []
    for r in pairs.itertuples():
        enc = tok(V4_PROMPT.format(e=r.evidence[:2500], c=r.claim), return_tensors="pt", truncation=True, max_length=512).to(device)
        ll = {}
        with torch.no_grad():
            for k, ids in opt_ids.items():
                out = mod(**enc, labels=ids)
                ll[k] = -out.loss.item() * ids.shape[1]          # total log-likelihood of the option
        z = np.array(list(ll.values())); p = np.exp(z - z.max()); p /= p.sum()
        d = dict(zip(ll.keys(), p))
        rows.append({"V4_p_supported": d["supported"], "V4_p_contradicted": d["contradicted"], "V4_p_insufficient": d["insufficient"],
                     "V4_label": max(d, key=d.get), "V4_score_support": d["supported"]})
    return pd.DataFrame(rows)


VERIFIERS = {"V0": v0_cosine, "V1": v1_nli, "V2": v2_nli_fever, "V3": v3_minicheck, "V4": v4_flan_prompted}


def run_verifiers(pairs, which=("V0", "V1", "V2", "V3", "V4"), device="cuda", log=print):
    out, status = pairs.copy(), {}
    for v in which:
        t = time.time()
        try:
            res = VERIFIERS[v](pairs, device=device) if v != "V3" else VERIFIERS[v](pairs)
            for c in res.columns:
                out[c] = res[c].values
            status[v] = f"ok ({time.time()-t:.0f}s for {len(pairs)} pairs)"
        except Exception as e:
            status[v] = f"FAILED: {e!r}"[:300]
        log(f"  {v}: {status[v]}")
    return out, status


def candidate_pairs(Q_hall, S, ch, chunking="W150", per_claim=3, seed=20261125):
    """Realistic pairs: each development claim with its top passages from two contrasting retrievers, plus one RANDOM
    passage per claim (guarantees 'insufficient' cases). Provisional retrieval is fine here: Exp E evaluates the
    VERIFIER on fixed pairs, independent of which retriever is finally selected."""
    rng = np.random.default_rng(seed)
    pool_idx = ch.index[ch.chunking == chunking].to_numpy()
    rows = []
    for r in Q_hall.itertuples():
        got = []
        for sysname in ("bm25_domain", "dense_bge"):
            for i, _ in S.search(sysname, chunking, r.claim, per_claim):
                if i not in got:
                    got.append(i)
        for i in got:
            rows.append({"pair_source": "retrieved", "chunk_idx": int(i)})
            rows[-1].update({"query_id": r.query_id, "question_id": r.question_id, "topic": r.topic, "question": r.question, "claim": r.claim})
        j = int(rng.choice(pool_idx))
        rows.append({"pair_source": "random_passage", "chunk_idx": j, "query_id": r.query_id, "question_id": r.question_id,
                     "topic": r.topic, "question": r.question, "claim": r.claim})
    p = pd.DataFrame(rows)
    p["evidence"] = p.chunk_idx.map(ch.text)
    p["source"] = p.chunk_idx.map(lambda i: f"{ch.title[i]} (p.{ch.page[i]})" if pd.notna(ch.page[i]) else ch.title[i])
    p.insert(0, "pair_id", [f"P{n:04d}" for n in range(len(p))])
    return p


def verification_sheet(preds, out_path, n=100, seed=20261125):
    """Blind human sample: 50% where V1/V2/V4 disagree most (so contradictions are represented without favouring one
    verifier), 40% random retrieved pairs, 10% random-passage pairs. No model output is shown."""
    df = preds.copy()
    labs = [c for c in ("V1_label", "V2_label", "V4_label") if c in df]
    df["disagreement"] = df[labs].nunique(axis=1) if labs else 0
    ret, rnd = df[df.pair_source == "retrieved"], df[df.pair_source == "random_passage"]
    n_dis, n_rnd = n // 2, n // 10
    dis = ret.sort_values("disagreement", ascending=False, kind="stable").head(n_dis)
    rest = ret.drop(dis.index).sample(min(n - n_dis - n_rnd, len(ret) - len(dis)), random_state=seed)
    sel = pd.concat([dis, rest, rnd.sample(min(n_rnd, len(rnd)), random_state=seed)]).sample(frac=1, random_state=seed)
    sel["sampling_stratum"] = np.where(sel.index.isin(dis.index), "disagreement", np.where(sel.pair_source == "random_passage", "random_passage", "random_retrieved"))
    sheet = sel[["pair_id", "topic", "question", "claim", "source", "evidence"]].copy()
    sheet["label (supported/contradicted/partially_supported/insufficient)"] = ""
    sheet["note"], sheet["annotator"] = "", ""
    sheet.to_excel(out_path, index=False)
    sel[["pair_id", "sampling_stratum"]].to_csv(str(out_path).replace(".xlsx", "_strata.csv"), index=False)
    return sheet


def load_human_verification(path):
    h = pd.read_excel(path, dtype=str).fillna("")
    col = [c for c in h.columns if c.startswith("label")][0]
    h["human"] = h[col].str.strip().str.lower().str.replace(" ", "_")
    ok = {"supported", "contradicted", "partially_supported", "insufficient"}
    bad = h[(h.human != "") & ~h.human.isin(ok)]
    if len(bad):
        raise ValueError(f"Invalid labels for pairs {bad.pair_id.tolist()[:10]}: use {sorted(ok)}")
    return h[h.human != ""][["pair_id", "human"]]


def evaluate_verifiers(preds, human, n_boot=2000, seed=0):
    """3-class macro F1 (partially_supported counted as supported) for verifiers that can output contradiction;
    binary support detection (AUC; F1 at the model's own decision) for all, including V0 (AUC only) and V3."""
    from sklearn.metrics import f1_score, balanced_accuracy_score, roc_auc_score, confusion_matrix
    d = preds.merge(human, on="pair_id")
    y3 = d.human.replace({"partially_supported": "supported"})
    ysup = (y3 == "supported").astype(int)
    rng = np.random.default_rng(seed)
    rows, cms = [], {}
    for v in ("V0", "V1", "V2", "V3", "V4"):
        if f"{v}_score_support" not in d:
            rows.append({"verifier": v, "status": "not run"}); continue
        r = {"verifier": v, "n": len(d)}
        s = d[f"{v}_score_support"].astype(float)
        r["support_AUC"] = round(roc_auc_score(ysup, s), 3) if ysup.nunique() == 2 else np.nan
        lab = d.get(f"{v}_label")
        if v in ("V1", "V2", "V4"):
            pred = lab
            r["macro_F1_3class"] = round(f1_score(y3, pred, labels=LABELS, average="macro", zero_division=0), 3)
            idx = [rng.integers(0, len(d), len(d)) for _ in range(n_boot)]
            bs = [f1_score(y3.iloc[i], pred.iloc[i], labels=LABELS, average="macro", zero_division=0) for i in idx]
            r["macro_F1_ci95"] = tuple(np.round(np.percentile(bs, [2.5, 97.5]), 3))
            r["balanced_acc_3class"] = round(balanced_accuracy_score(y3, pred), 3)
            for L in LABELS:
                r[f"F1_{L}"] = round(f1_score(y3, pred, labels=[L], average="macro", zero_division=0), 3)
            r["support_F1"] = round(f1_score(ysup, (pred == "supported").astype(int), zero_division=0), 3)
            cms[v] = pd.DataFrame(confusion_matrix(y3, pred, labels=LABELS), index=[f"human {x}" for x in LABELS], columns=[f"{v} {x}" for x in LABELS])
        elif v == "V3":
            r["support_F1"] = round(f1_score(ysup, (lab == "supported").astype(int), zero_division=0), 3)
            r["note"] = "MiniCheck outputs supported / not supported only"
        else:
            r["note"] = "similarity baseline: AUC only, no verdict"
        rows.append(r)
    return pd.DataFrame(rows), cms, y3.value_counts().to_dict()
