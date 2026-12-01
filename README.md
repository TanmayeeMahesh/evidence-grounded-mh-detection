# Evidence-Grounded Detection of Hallucinations and Omissions in Mental-Health Chatbot Answers

Can checking a chatbot's answer against authoritative clinical guidance (NICE, WHO, NIMH, NHS) detect **hallucinations** (wrong or invented clinical claims) and **clinically significant omissions** (missing safety advice) better than classifying the text alone?

We built the full pipeline: a dataset of real user questions with LLM answers, text-only baselines, an evidence corpus, retrieval, verification and an evidence-grounded detector. We then tested it with a **random-evidence control**.

> **Result in one line:** text-only classifiers detected errors at 3.5–4× chance on held-out data; adding retrieved evidence gave **no gain** (identical to random evidence), and the component experiments show why.

*Team project, DATA403 Natural Language Processing (2026): Tanmayee K M, Jeromi, Ahmed.*

---

## Pipeline

```
CounselChat questions ─► screening + stratified split ─► Llama 3.1 8B answers (frozen settings)
                                                            │
                                                            ▼
                                            labels: hallucination / omission
                              ┌─────────────────────────────┴───────────────────┐
                              ▼                                                 ▼
               text-only classifiers (baseline)                  evidence-grounded detector
                                                                   ▲  NLI support / contradiction features
 85 guidance documents ─► extraction + cleaning ─► chunking ─► retrieval (BM25 / dense / hybrid) ─► NLI verification
```

## Key results

| Stage | Result |
|---|---|
| Dataset | 200 real questions (160 train / 40 test), 200 answers, **0 truncated** |
| Labels | 15 hallucinations, 15 omissions (7.5% each); LLM-assisted, pending human review |
| Evidence corpus | 85 raw → 61 evidence documents, ~270k tokens, every cleaning removal logged |
| Baselines | 330 configurations × 10 repeats × 5-fold CV. Best CV PR-AUC: hallucination 0.195, omission 0.297 (chance ≈ 0.06) |
| Baselines, test (scored once) | Hallucination **0.46** (chance 0.13), omission **0.62** (chance 0.16) |
| Shortcut found | For omission, the **question alone** (0.38) beat question + answer (0.30): models learn "risky question", not "incomplete answer" |
| Retrieval | Keyword search (BM25) best for checking claims; only ~5% of results human-judged, so differences are not significant |
| Verification | 5 pretrained verifiers on 100 human-labelled pairs: support AUC 0.56–0.59 (all CIs include 0.5); 0 human-found contradictions |
| Evidence ablation | Text 0.457 → text + evidence 0.457 (hallucination); 0.623 → 0.627 (omission); **same as random evidence** |

**Why evidence didn't help (measured):** the verifier produced false contradictions (mean maximum contradiction score 0.94 vs 0 human-found); omission retrieval never surfaced a clinical-guideline passage; 10 evidence features were drowned by 1,536 embedding dimensions; only 9–10 training positives.

## Repository structure

```
├── src/
│   ├── mhcorpus/            corpus build: IDs, metadata, extraction, cleaning, QC, duplicates
│   ├── mhretrieval.py       BM25 preprocessing (domain pipeline), sentence splitting
│   ├── mhexp.py             retrieval experiments A–D (chunking, systems, query form, depth)
│   ├── mhverify.py          verification experiment E (V0–V4)
│   ├── mhdetect.py          evidence-grounded detector and ablation
│   └── build_questions.py   CounselChat inventory
├── notebooks/               one notebook per phase (run in Google Colab)
├── config/                  human decisions on documents, frozen retrieval configuration
├── data/                    questions, split, labels, annotation sheets (no corpus text)
├── results/                 metrics, comparison tables, manifests, figures
└── docs/                    study guides per phase, presentation (Beamer)
```

## Phases and notebooks

| Phase | Notebook | What it does |
|---|---|---|
| 1 | `src/build_questions.py` | CounselChat inventory, overlap and duplicate removal |
| 2 | `notebooks/generate_responses.ipynb` | Llama 3.1 8B via Ollama; frozen prompt, settings hash, model digest, resumable |
| 4 | `notebooks/run_corpus_build.ipynb` | Corpus build v3: stable IDs, extraction, cleaning rules C1–C8, QC, tiers |
| 5 | `notebooks/Phase_B_text_only_baselines.ipynb` | 330 configurations, repeated stratified CV, nested threshold tuning, test once |
| 6–7 | `notebooks/run_phaseC1_experiments.ipynb` | Retrieval experiments A–D; verifiers V0–V4 |
| 8 | `notebooks/run_phaseC2_detector_with_demo.ipynb` | Ablation (text / evidence / random evidence) + interactive demo |

## Methods worth noting

- **No leakage:** split by question; TF-IDF, scaling and oversampling fitted inside training folds; thresholds tuned in nested CV; retrieval choices on training queries only; test sets used once (lock files).
- **Controls:** a question-only input and a random-evidence condition.
- **Pre-registered decision rules** for retrieval: best nDCG@10, else the simpler system if not significant (question-clustered bootstrap).
- **Two-text design:** clean text for dense retrieval and NLI; a normalised copy (negation-preserving lemmas, protected codes and doses, clinical multiword terms) for BM25 only.
- **Reproducibility:** frozen settings hashed into manifests, model digests, per-question seeds, permanent document IDs, checkpointed runs.

## Running

Notebooks were run in Google Colab (T4 GPU for embeddings and NLI). Install:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```
Set the `BASE`/`ROOT` paths at the top of each notebook to your own folder. Response generation needs a local Ollama server with `llama3.1:8b`.

## Data and licences

- **Questions:** CounselChat (`nbertagnolli/counsel-chat`, Hugging Face); check the dataset licence before reuse.
- **Answers:** generated with Llama 3.1 8B (Meta Llama 3.1 Community Licence).
- **Evidence documents are not redistributed:** NICE, WHO, NIMH and NHS texts belong to their publishers. `config/` lists the documents and their source URLs so the corpus can be rebuilt.
- **Labels** are LLM-assisted following a written guideline and are **pending human review**; relevance and verification labels are human-made.

## Limitations

Few positives (5–6 per task on test); LLM-assisted dataset labels; ~5% of retrieval results human-judged; one annotator for relevance and verification; one response model with a safety-oriented prompt.

## Citation of key sources

Ni et al. (2026), hallucination/omission definitions (preprint); Yarmohammadi et al. (2025), MedExpert; Hussain et al. (2026), preprint; Tang et al. (2024), MiniCheck; Li et al. (2026), CounselBench.

Code: MIT licence.
