# Zomato-style Order Intelligence Platform (capstone)

One reproducible repository for a fictional food-delivery Order Intelligence team: a cleaned and audited order
dataset (Part A), a delivery-time (ETA) regression model, a cancellation-risk classifier with a business-cost
threshold and a PyTorch challenger (Part B), customer segments, abnormal-basket detection and a restaurant
recommender (Part C), a support assistant with ticket triage, retrieval, guardrails and evaluation (Part D), and a
FastAPI service with release gates, monitoring, drift checks and responsible-AI documentation (Part E).

All data is synthetic and produced by `data/generate_data.py` (seed 2026). No real Zomato data, policy or system is
involved.

## Stack and free-path choices

| item | choice |
|---|---|
| Python | CPython 3.12.13, Linux x86_64, CPU only; exact versions pinned in `requirements.txt` (NumPy 2.5, pandas 3.1, scikit-learn 1.10, XGBoost 3.4, SHAP 0.54, PyTorch 2.16, FastAPI 0.168, ChromaDB 1.5) |
| Language model (Part D triage, answers, security classifier, judge) | **Deterministic stub** (`app/llm.py`), as the brief allows: the Hugging Face hub was not reachable from the build machine. Triage = a keyword model built from the label descriptions and examples *inside the prompt it receives*; answers = the top retrieved policy text verbatim; judge = overlap-based scorer. `LLM_BACKEND=hf` switches to a local Qwen2.5-0.5B-Instruct with greedy decoding (same function signatures; needs `pip install transformers` and a one-time download; not exercised in the committed reports). |
| Embedding model (Part D dense retrieval) | **TF-IDF fallback** (character 3-5-grams, L2-normalised, cosine), labelled "dense (TF-IDF)" in the report. `EMBEDDER=minilm` uses all-MiniLM-L6-v2 through sentence-transformers. |
| Cross-encoder re-ranker | **None could be downloaded**, so re-ranked row (d) is reported identical to hybrid row (c). `RERANKER=<model name>` enables one. |
| Vector store | ChromaDB in-process, persisted in `chroma_store/` (gitignored, rebuilt by `scripts/partD_build_index.py`), cosine space. |
| Docker | Dockerfile committed; image built and run, see `docs/verification_log.md` section 2. |

## Repository layout

```
README.md requirements.txt Dockerfile .dockerignore .gitignore
data/         generate_data.py + the 8 generated files; train.csv, test.csv, train_imputed.csv, test_imputed.csv (Part A);
              oos_questions.json and human_grades.json (Part D, written by hand)
src/          cleaning.py (Part A), features.py (build_features + preprocessing), experiments.py, nn_model.py,
              recommender.py, reporting.py
scripts/      partA_clean_and_audit.py, partB_eta.py, partB_cancel.py, partB_neural.py,
              partC_customer_intelligence.py, partD_build_index.py, partD_support_assistant.py,
              partE_serving_and_responsible_ai.py, run_all.sh
reports/      partA_data_audit.md partB_eta_model.md partB_cancel_risk.md partB_neural_challenger.md
              partC_customer_intelligence.md partD_support_assistant.md partE_serving_and_responsible_ai.md
experiments/  experiment_log.csv
models/       eta_pipeline.joblib cancel_pipeline.joblib cancel_threshold.json cancel_mlp.pt
              (+ eta_uncertainty.json, rag_config.json used by the API)
prompts/      triage_zero_shot.txt triage_few_shot.txt rag_answer.txt judge_rubric.txt security_classifier.txt
app/          main.py (FastAPI), assistant.py, retrieval.py, llm.py
guardrails/   input_guard.py output_guard.py
mlops/        pipeline_gates.py monitoring.py drift.py
tests/        api_checks.py
demo/         index.html + serve.py: optional browser demo of the API (not part of the graded pipeline)
docs/         verification_log.md model_card_eta.md model_card_cancel_risk.md decisions.md
logs/         predictions.jsonl (written by the API; gitignored)
chroma_store/ persisted Chroma collection (gitignored; rebuilt by scripts/partD_build_index.py)
```

## Reproduce everything from a fresh clone

Run from the repository root. Every script writes its report and prints a one-line result; all randomness is seeded,
so the numbers match the committed reports.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # optionally add PyTorch's CPU wheel index with --extra-index-url, as the Dockerfile does

python data/generate_data.py
#   orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400  (+ cancel rate 0.0653, interactions 19694, ...)
PYTHONPATH=. python scripts/partA_clean_and_audit.py
#   Cleaned row count: 11960   (all cleaning assertions passed; NumPy vs pandas max abs diff ~1e-14)
PYTHONPATH=. python scripts/partB_eta.py
#   FINAL test RMSE 5.5820 vs baseline 14.7496 -> reduction 62.2%   (about 35 s)
PYTHONPATH=. python scripts/partB_cancel.py
#   Cost-optimal threshold (train OOF): 0.12; test cost 5267.6 vs 7029.7 at 0.5
PYTHONPATH=. python scripts/partB_neural.py
#   Parameter count: formula 4289 == sum(p.numel()) 4289; checkpoint reload max |logit diff| 0.00e+00
PYTHONPATH=. python scripts/partD_build_index.py
#   Collection 'help_center' at chroma_store/ with space=cosine: count = 18
PYTHONPATH=. python scripts/partD_support_assistant.py
#   Triage zero-shot: accuracy 0.96 / few-shot 0.89; similarity threshold chosen: 0.25; retriever: dense
PYTHONPATH=. python scripts/partC_customer_intelligence.py
#   chosen K=3; Recommender RMSE: global mean 1.1751, item-based 1.0055; user 1: [71, 58, 56, 46, 6]
PYTHONPATH=. python scripts/partE_serving_and_responsible_ai.py
#   tests/api_checks.py exit status 0; gates: pass run exit 0 | failing run exit 1; P50/P95/P99 latency
PYTHONPATH=. python tests/api_checks.py
#   ALL API CHECKS PASSED
PYTHONPATH=. python mlops/pipeline_gates.py
#   RESULT: all gates passed
```

`bash scripts/run_all.sh` runs the same sequence. Part D must run after Part B only for the shared environment; Part C
reads the Part A files; Part E reads the Part B models and the Part D index. Library versions other than the pinned ones
can change figures in the last decimals.

## Running the API (for a new engineer)

```bash
PYTHONPATH=. python scripts/partD_build_index.py          # once: builds chroma_store/ for /support/ask
PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
curl -s localhost:8000/health                             # {"status":"ok"}
curl -s -X POST localhost:8000/predict/eta -H 'Content-Type: application/json' -d '{"restaurant_id": 12,
  "order_ts": "2026-03-14 20:15", "city": "Pune", "items": 3, "order_value_inr": 820, "distance_km": 4.2,
  "rider_load": 2, "weather": "rain", "payment_mode": "upi", "promo_used": 0}'
```

Endpoints: `GET /`, `GET /health`, `GET /info`, `POST /predict/eta`, `POST /predict/cancel-risk` (same body), and
`POST /support/ask` with `{"message": "..."}`. Interactive docs are served at `/docs`. With Docker:

```bash
docker build -t order-intelligence-api .
docker run --rm -p 8000:8000 order-intelligence-api
```

### Browser demo (optional)

```bash
python demo/serve.py        # then open http://127.0.0.1:8000/ui
```

`demo/serve.py` imports the unchanged API from `app/main.py` and adds a page at `/ui`. The page has two tabs:
an order form that calls `/predict/eta` and `/predict/cancel-risk` on every change and shows the oversight band
(no action below 0.12, automatic message up to 0.35, human call above), and a chat that calls `/support/ask` and
shows the cited policy, the similarity score and which guardrail refused or blocked a question. Run
`scripts/partD_build_index.py` first so the chat has its index.

Prediction logs go to `logs/predictions.jsonl` (no request bodies or identifiers). Model files are pickles: load them
only from this repository and check the SHA-256 recorded in the Part B reports.

## Data dictionary

`orders.csv` (raw, deliberately dirty; 12,400 rows):

| column | meaning |
|---|---|
| order_id | order identifier (400 rows are exact duplicates) |
| customer_id | joins to `customers.csv` |
| restaurant_id | joins to `restaurants.csv` |
| order_ts | order time, stored as text in two formats (`YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`) |
| city | customer city, with inconsistent case, stray spaces and the spelling "Bangalore" |
| items | number of items (25 rows have the impossible value 0) |
| order_value_inr | basket value in Indian rupees; some rows stored as text such as `INR 1,240` |
| distance_km | restaurant-to-customer distance (some missing; 15 rows are -1) |
| prep_time_min | kitchen preparation time (some missing) |
| rider_load | orders already assigned to the rider (some missing) |
| weather | `clear`, `rain`, `heavy_rain`, or the text `NA` |
| payment_mode | `upi`, `card`, `cod`, `wallet` |
| promo_used | 0/1 |
| delivery_time_min | target of Part B Stage 1 (ETA) |
| cancelled | 0/1, target of Part B Stage 2 (cancellation risk) |
| refund_issued | 0/1, recorded after the order outcome (leaky by construction) |

Other generated files:

| file | contents |
|---|---|
| restaurants.csv | 240 restaurants: restaurant_id, cuisine, rating, avg_prep_min, price_tier (1-3) |
| customers.csv | 1,800 customers: customer_id, city, monthly_orders, avg_order_value_inr, promo_share, late_night_share (three hidden behavioural segments; Part C) |
| interactions.csv | separate rating panel, 19,694 rows: user_id, restaurant_id, rating (1-5); user_id is not customers.csv's customer_id |
| tickets.csv | 600 support tickets: ticket_id, text, category (delivery_delay, refund, wrong_item, payment_failure, food_quality, account) |
| help_center.json | 18 policy documents: doc_id, text |
| golden_set.json | 16 questions with the expected_doc_id that answers each |
| anomaly_truth.csv | order_id of the 120 orders with an injected abnormal basket (25-39 items, INR 14,000-40,000); used only to score Part C detectors |
| train.csv / test.csv | Part A cleaned split (9,568 / 2,392 rows, stratified on cancelled, seed 42) with `is_value_outlier`; missing values kept |
| train_imputed.csv / test_imputed.csv | the same with training medians / weather mode imputed |
| oos_questions.json | 8 out-of-scope questions written for Part D (4 near-domain, 4 far-domain) |

## Key results

| part | headline |
|---|---|
| A | 12,400 -> 11,960 rows; missing cells 1,245 -> 1,200 -> 1,440 -> 1,440 -> 1,437; rain slows delivery (Mann-Whitney p < 1e-14); no city difference (Kruskal-Wallis p = 0.56) |
| B1 | Lasso ETA model: test RMSE 5.58 min vs 14.75 baseline (-62%), MAE 4.1 min |
| B2 | Logistic regression: CV PR-AUC 0.284 (near-tie with class-weighted LR); cost threshold 0.12 cuts test cost from INR 7,030 to 5,268 per 1,000 orders |
| B3 | MLP challenger: test PR-AUC 0.318 vs 0.347 and higher cost, so logistic regression is served |
| C | K = 3 segments; z-score anomaly rule F1 1.00, isolation forest 0.975; item-based CF RMSE 1.006 vs 1.175 |
| D | Triage 96% zero-shot / 89% few-shot (stub); dense Hit Rate@3 0.81, MRR 0.80; threshold 0.25 |
| E | API equals offline predictions exactly; gates pass and a constant-feature copy fails; P99 latency about 10 ms; city selection ratio 0.60 flagged |

## Notes on authorship

An AI coding assistant was used to help write this code, as the brief permits. Every number in the reports is
produced by the scripts above. The human accuracy grades for Part D are in `data/human_grades.json`.
