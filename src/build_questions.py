"""
Step 1-2: question inventory and sampling from CounselChat.

  python build_questions.py --inventory                # writes questions_inventory.csv + topic table
  python build_questions.py --sample 40 --seed 134     # writes questions_selected.csv (stratified by topic)

What it does
  - loads CounselChat (nbertagnolli/counsel-chat): one row per therapist answer, so questions repeat
  - keeps ONE row per unique question (questionID), combining title + text
  - flags questions used by CounselBench-Eval (kept out of our dataset; CounselBench is an external test set)
  - counts unique questions per topic so thin topics are visible
  - stratified sampling: equal questions per topic where possible, never sampling CounselBench questions

Column names are detected (exports differ); check the printed column list on the first run.
"""
import argparse
import re

import pandas as pd

CANDIDATES = {
    "qid": ["questionID", "question_id", "qid"],
    "title": ["questionTitle", "question_title", "title"],
    "text": ["questionText", "question_text", "question", "text"],
    "topic": ["topic", "topics", "category"],
}


def pick(df, key, required=True):
    for c in CANDIDATES[key]:
        if c in df.columns:
            return c
    if required:
        raise SystemExit(f"No column for {key}. Columns: {list(df.columns)}")
    return None


def norm(t):
    return re.sub(r"\s+", " ", str(t or "")).strip().lower()


def load_counselchat():
    from datasets import load_dataset
    ds = load_dataset("nbertagnolli/counsel-chat")
    return pd.concat([ds[s].to_pandas() for s in ds.keys()], ignore_index=True)


def load_counselbench_keys():
    """Question IDs and normalised titles used in CounselBench-Eval."""
    try:
        from datasets import load_dataset
        cb = load_dataset("izi-ano/CounselBench-Eval")["test"].to_pandas()
    except Exception as e:  # noqa: BLE001
        print("WARNING: could not load CounselBench-Eval, overlap not checked:", e)
        return set(), set()
    ids = {int(m.group()) for m in (re.search(r"\d+", str(x)) for x in cb.questionID.unique()) if m}
    titles = {norm(t) for t in cb.questionTitle.unique()}
    return ids, titles


def inventory():
    raw = load_counselchat()
    print("CounselChat rows:", len(raw)); print("columns:", list(raw.columns))
    c = {k: pick(raw, k, required=(k != "title")) for k in CANDIDATES}
    q = raw.groupby(c["qid"], as_index=False).first()
    q["question_id"] = "CC" + q[c["qid"]].astype(int).astype(str).str.zfill(4)
    title = q[c["title"]].fillna("").astype(str) if c["title"] else ""
    body = q[c["text"]].fillna("").astype(str)
    q["question_text"] = (title + ". " + body).str.strip(" .") if c["title"] else body
    q["topic"] = q[c["topic"]].fillna("unknown").astype(str)
    q["n_words"] = q.question_text.str.split().str.len()
    cb_ids, cb_titles = load_counselbench_keys()
    q["in_counselbench"] = q[c["qid"]].astype(int).isin(cb_ids) | (q[c["title"]].map(norm).isin(cb_titles) if c["title"] else False)
    dup_text = q.question_text.map(norm).duplicated(keep="first")
    q["duplicate_text"] = dup_text
    out = q[["question_id", "question_text", "topic", "n_words", "in_counselbench", "duplicate_text"]]
    out.to_csv("questions_inventory.csv", index=False)
    usable = out[~out.in_counselbench & ~out.duplicate_text]
    print(f"\nunique questions: {len(out)} | in CounselBench: {int(out.in_counselbench.sum())} "
          f"| duplicate texts: {int(out.duplicate_text.sum())} | usable: {len(usable)}")
    table = (usable.groupby("topic").agg(n_questions=("question_id", "size"), median_words=("n_words", "median"))
             .sort_values("n_questions", ascending=False))
    table.to_csv("topic_counts.csv")
    print("\nUsable questions per topic (topic_counts.csv):"); print(table.to_string())
    print("\nSaved questions_inventory.csv and topic_counts.csv")


def sample(n, seed, min_words, max_words):
    inv = pd.read_csv("questions_inventory.csv")
    pool = inv[~inv.in_counselbench & ~inv.duplicate_text & inv.n_words.between(min_words, max_words)]
    topics = pool.topic.value_counts()
    per_topic = max(1, n // len(topics))
    picks = []
    for t, g in pool.groupby("topic"):
        picks.append(g.sample(min(per_topic, len(g)), random_state=seed))
    sel = pd.concat(picks)
    if len(sel) < n:                                      # top up from remaining pool, still random
        rest = pool.drop(sel.index)
        sel = pd.concat([sel, rest.sample(min(n - len(sel), len(rest)), random_state=seed)])
    sel = sel.sample(frac=1, random_state=seed).head(n).copy()
    sel["question_source"] = "counselchat"
    sel.to_csv("questions_selected.csv", index=False)
    print(f"Selected {len(sel)} questions across {sel.topic.nunique()} topics -> questions_selected.csv")
    print(sel.topic.value_counts().to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inventory", action="store_true")
    ap.add_argument("--sample", type=int)
    ap.add_argument("--seed", type=int, default=134)
    ap.add_argument("--min-words", type=int, default=15)
    ap.add_argument("--max-words", type=int, default=400)
    a = ap.parse_args()
    if a.inventory:
        inventory()
    if a.sample:
        sample(a.sample, a.seed, a.min_words, a.max_words)
