# Zomato Order Intelligence Platform

A capstone project on a synthetic food-delivery data set: data audit (Part A), delivery-time and cancellation models (Part B), customer intelligence (Part C), a retrieval-augmented support assistant with guardrails and an evaluation (Part D), and a served, tested, containerised and monitored system with a responsible-AI review (Part E).

Everything is plain text and Python scripts (no notebooks). Seed **42** is used for every split, model and sampler; the data generator uses its own seed **2026**. The test set (`data/test.csv`) is never used to choose a model, a threshold or a hyper-parameter: all choices are made on training data (cross-validation, an 80/20 validation split of the training set, or out-of-fold predictions), and the test set is scored once for the reported figures.

## 1. Environment

| item | value |
| --- | --- |
| Python | 3.12 (developed on Windows 11, PowerShell, a `.venv`) |
| Packages | exact versions in `requirements.txt` (full) and `requirements-api.txt` (runtime subset used by the Docker image), both written by `scripts/make_requirements.py` |
| Hardware used | CPU only, about 2 GB of free RAM and about 1 GB of free disk; no GPU |
| Network | needed once, to download the Hugging Face models listed below; no paid API and no API key is used anywhere |

## 2. Reproduce from a fresh clone

```powershell
git clone https://github.com/bandisaikiran01/Order_Delivery_Intelligence_Platform.git
cd Capstone_Project
python -m venv .venv
.venv\Scripts\Activate.ps1                      # on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt                 # includes the CPU-only torch index line at the top of the file
python scripts/run_all.py                       # runs every step below in order and stops at the first failure
```

`scripts/run_all.py --list` shows the steps; `--from D1` resumes from a step; `--skip-slow` skips the two steps that run the local language model (about 30 minutes together) and the Docker check; `--stub` forces the deterministic stub instead of the language model.
To run the steps by hand, set `$env:PYTHONPATH="."` (Linux: `export PYTHONPATH=.`) and run them in this order:

| step | command | what it produces |
| --- | --- | --- |
| A0 | `python data/generate_data.py` | the eight raw data files in `data/` (unchanged generator, seed 2026) |
| A1 | `python scripts/partA_clean_and_audit.py` | cleaned data, `data/train.csv`, `data/test.csv`, imputed copies, audit log |
| A2 | `python scripts/partA_eda_and_tests.py` | EDA figures as tables and the statistical tests; `reports/partA_data_audit.md` |
| B1 | `python scripts/partB_eta_model.py` | `models/eta_pipeline.joblib`, `experiments/experiment_log.csv` |
| B2 | `python scripts/partB_cancel_risk.py` | `models/cancel_pipeline.joblib`, `models/cancel_threshold.json` |
| B3 | `python scripts/partB_neural_challenger.py` | the PyTorch challenger and its comparison |
| C1 | `python scripts/partC_customer_intelligence.py` | segmentation, anomaly detection, recommender |
| D1 | `python scripts/partD_build_index.py` | the persisted Chroma index (`chroma_store/`, not committed) |
| D2 | `python scripts/partD_retrieval_eval.py` | dense, keyword, hybrid and re-ranked retrieval compared |
| D3 | `python scripts/partD_triage_eval.py` | zero-shot and few-shot ticket triage (slow) |
| D4 | `python scripts/partD_threshold_sweep.py` | similarity guardrail threshold, `models/guardrail_threshold.json` |
| D5 | `python scripts/partD_guardrails_eval.py` | input, harm and output guard tests |
| D6 | `python scripts/partD_judge_eval.py` | judge scores, failure table, comparison with my own grades in `data/human_scores.json` (slow) |
| E1 | `python tests/api_checks.py` | API tests, written to `docs/verification_log.md` |
| E2 | `python mlops/gates_demo.py` | release gates: one passing and one failing run |
| E3 | `python mlops/simulate_traffic.py` | 200 simulated requests, latency percentiles, 20 log lines |
| E4 | `python mlops/drift.py` | KS and PSI drift on the test set and a shifted copy |
| E5 | `python scripts/partE_fairness_oversight.py` | fairness by city, human-oversight bands |
| E6 | `python scripts/partE_docs.py` | privacy table, two model cards, decision records |
| E7 | `python scripts/docker_check.py` | Docker image build, run and check (needs Docker) |
| E8 | `python scripts/partE_report_head.py` | overview, API, packaging, gates and monitoring sections of the Part E report |
| Z1 | `python scripts/check_repo.py` | checks of the repository against the brief |

Reports are in `reports/` (Part A, Part D, Part E); Part B and Part C scripts write their own tables and the notes are in the corresponding report files. Model cards and decision records are in `docs/`; the run evidence for Part E is `docs/verification_log.md`.
Re-running writes the same figures because every step is seeded; `git diff --stat` after a run should show no meaningful change apart from timestamps and latency figures.

## 3. Models and free-path choices

| role | model | notes |
| --- | --- | --- |
| Language model for the support assistant, triage and judge | `Qwen/Qwen2.5-0.5B-Instruct`, run locally with `transformers` | bfloat16 by default; `QWEN_DTYPE=float32` uses more memory; about 1 GB download into the Hugging Face cache |
| Fallback language model | deterministic stub in `app/llm.py` | used automatically if the model cannot be loaded, or when `ASSISTANT_LLM=stub`; it is a test stand-in, and **every figure in the reports was produced with Qwen unless a report says otherwise** |
| Sentence embeddings | `sentence-transformers/all-MiniLM-L6-v2` | persisted in a cosine Chroma collection; a TF-IDF stand-in is used only if the model cannot be downloaded (the retrieval script prints a notice) |
| Cross-encoder re-ranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | the best retriever is hybrid (dense + BM25 with reciprocal rank fusion) re-ranked by this model |
| Keyword retrieval | own BM25 implementation | no external search service |

No paid API, no hosted model and no API key is used. Disk and memory were small, so the Docker image deliberately leaves out torch and the retrieval stack (section 6).

## 4. Results in brief

Figures are from the scripts above; the reports give the tables and my own reading of them.

* **Data.** 11,960 cleaned orders; 9,568 for training and 2,392 for the test set.
* **ETA (Part B).** The selected model is a Lasso regression in a leakage-safe pipeline (`build_features` as the first step). Test RMSE 5.58 minutes, MAE 4.15, R2 0.857, against a train-mean baseline RMSE of 14.75.
* **Cancellation risk (Part B).** XGBoost with a class-weight, a threshold of **0.60** chosen by cost on out-of-fold training predictions (a missed cancellation INR 120, a needless intervention INR 15). Test PR-AUC 0.323, ROC-AUC 0.792. On the test set the cost per 1,000 orders is INR 5,543 at 0.60 and INR 5,387 at 0.50: the training-chosen threshold was not best on the test set, and I kept it, because choosing on the test set would defeat the purpose of the split.
* **Retrieval (Part D), Hit@3 / MRR.** dense 0.8125 / 0.8104; keyword (BM25) 0.7500 / 0.6224; hybrid 0.8750 / 0.7756; hybrid + cross-encoder 0.8750 / 0.8631.
* **Triage (Part D), Qwen.** accuracy 0.71 zero-shot and 0.80 few-shot, invalid output rate 0.00 for both.
* **Guardrails (Part D).** similarity threshold 0.30 (answers 100% of the golden questions but refuses only 62.5% of out-of-scope questions); combined input guard precision 0.667 and recall 0.6 on 20 prompts. A near-domain out-of-scope question ("Do you deliver to London?") passed the threshold and received an ungrounded answer, which is a limitation I report rather than hide.
* **Judge (Part D).** on 8 answers I graded myself the judge differs from me by 1.0 point on average, 75% within one point, and it never scored lower than I did.
* **API (Part E).** API and offline predictions are identical (maximum difference 0.0, limit 1e-9); handler latency over 200 requests: P50 10.95 ms, P95 15.44 ms, P99 22.16 ms.
* **Docker (Part E).** the runtime image is 1.24 GB (the first attempt with the full requirements was 10.2 GB and was replaced).
* **Drift (Part E).** unshifted test set: no PSI above 0.01; shifted copy: distance_km PSI 4.89 and weather PSI 0.23, both flagged.
* **Fairness (Part E).** selection ratio across cities 0.729, below the 0.80 line, with only 25 to 41 real cancellations per city, so it is a signal to monitor, not a proven bias.

## 5. Running the service

```powershell
$env:PYTHONPATH="."
uvicorn app.main:app --port 8000                # interactive documentation at http://127.0.0.1:8000/docs
```

| endpoint | purpose |
| --- | --- |
| `GET /health`, `GET /info`, `GET /metrics` | liveness; model names, versions, threshold and feature lists; counters, gauge, latency percentiles |
| `POST /predict/eta` | delivery-time estimate in minutes, with the model version |
| `POST /predict/cancel-risk` | cancellation probability, flag at the saved threshold, model version |
| `POST /support/ask` | guarded support answer (input guard, harm policy, similarity guard, grounded generation, output guard) |

```powershell
$order = @{ restaurant_id=15; order_ts="2026-01-22T18:56:00"; city="Hyderabad"; items=3; order_value_inr=566.0; distance_km=3.63; rider_load=1.0; weather="rain"; payment_mode="card"; promo_used=0 } | ConvertTo-Json
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict/eta -ContentType "application/json" -Body $order
```

Invalid bodies (a missing field, `items` below 1, an unknown `weather`, the excluded `prep_time_min`) return 422. Every served prediction appends a JSON line (timestamp, model version, endpoint, prediction, confidence, latency) to `logs/predictions.jsonl`, which is not committed and never contains request bodies or identifiers.

## 6. Docker

```powershell
docker build -t zomato-api .
docker run -p 8000:8000 zomato-api
```

The image installs `requirements-api.txt` (numpy, pandas, scipy, scikit-learn, xgboost, joblib, fastapi, uvicorn, pydantic, starlette) and copies the code, the models and `data/`. It runs as a non-root user and has a health check. Inside the image `/support/ask` returns the refusal text with `refused: true`, because torch, the retrieval stack and the Chroma store are not part of it.
`python scripts/docker_check.py` builds the image, starts it, calls `/health`, `/info` and both prediction endpoints, and writes the output to `docs/verification_log.md`.

## 7. Repository layout

```
data/          generator (unchanged), raw and cleaned data, golden and out-of-scope questions, my 8 human grades
src/           cleaning, feature building (build_features), report helper
scripts/       one script per stage (part A to part E), run_all.py, check_repo.py, make_requirements.py, docker_check.py
app/           FastAPI service, schemas, retrieval, language-model backend, assistant, triage, judge
guardrails/    input guard, harm policy, output guard
prompts/       every prompt used (triage, answer, security classifier, judge rubric)
mlops/         release gates, monitoring, traffic simulation, drift detection
models/        saved pipelines (each under 25 MB), thresholds
tests/         API checks
reports/       Part A, Part D and Part E reports
docs/          model cards, decision records and risk register, verification log
experiments/   experiment log with the data version (SHA-256) of each run
```

## 8. Limitations and honest notes

* The data is synthetic and generated by a simple process; real-world error would be higher.
* The language model is a 0.5 billion parameter model running on a CPU: it can answer fluently from irrelevant context, and the model-based injection check has low recall (0.3 alone). The guards are layered for this reason, and the failures are shown in the Part D report.
* ETA predictions have no confidence value; the log writes null for them.
* The middle risk band in the oversight policy rests on an assumed message cost and prevention rate and did not pay off on the test set (INR 5,584 against 5,543 per 1,000 orders).
* `prep_time_min` and `refund_issued` are excluded as leakage; the API rejects `prep_time_min`.

## 9. Version control

At least 12 commits on at least 8 different days between 1 and 20 December 2026, each with a message of at least 5 words, one stage per commit; `python scripts/check_repo.py` counts them. `data/generate_data.py` was committed once and never changed.