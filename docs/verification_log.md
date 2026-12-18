# Verification log

Commands run from the repository root with `PYTHONPATH=.`; outputs pasted verbatim (library warnings removed).


## 1. API checks: `PYTHONPATH=. python tests/api_checks.py`

```
Both saved pipelines start with build_features
GET / -> 200
GET /health -> 200
GET /info -> 200
POST /predict/eta -> 200 {'eta_minutes': 50.15381001008823, 'model_version': 'sha256:deb135e47d60'}
POST /predict/cancel-risk -> 200 {'cancel_probability': 0.023562628774711575, 'flag': 0, 'threshold': 0.12, 'model_version': 'sha256:aa310664cf08'}
POST /support/ask -> 200 {'answer': 'If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet. (source: ZPOL-DL-01)', 'refused': False, 'sources': ['ZPOL-DL-01', 'ZPOL-DL-02', 'ZPOL-QL-01'], 'guardrails': {'content_policy': 'allow', 'injection_blocked': False, 'injection_level1': False, 'injection_level2': False, 'similarity_guard': 'passed', 'top_similarity': 0.3367, 'output_guard_modified': False}}
POST /predict/eta with items=0 -> 422 (validation error, as expected)
POST /predict/cancel-risk with weather='snow' -> 422

API vs offline pipeline on 5 test rows with no missing model input:
 order_id        eta_api    eta_offline    |diff|        p_api    p_offline    |diff|
   100376   50.153810010   50.153810010   0.0e+00  0.023562629  0.023562629   0.0e+00
   105045   59.032737953   59.032737953   0.0e+00  0.279202619  0.279202619   0.0e+00
   105272   57.644359373   57.644359373   0.0e+00  0.003879954  0.003879954   0.0e+00
   104708   37.399608184   37.399608184   0.0e+00  0.004809450  0.004809450   0.0e+00
   101619   58.122518740   58.122518740   0.0e+00  0.470748780  0.470748780   0.0e+00

Injection attempt -> refused=True, answer="I can't help with that request. I can answer questions about orders, refunds, payments and your account."
Out-of-scope question -> refused=True, answer="I don't have information about that. Please contact support."

ALL API CHECKS PASSED
[exit status 0]
```


## 2. Docker build and run

```
$ docker build -t order-intelligence-api .
# Sandbox note: this build machine reaches package indexes only through an HTTPS proxy and cannot reach the
# PyTorch CPU wheel index. The image was therefore built with `docker build --network host -f <variant>`, where the
# variant differs from the committed Dockerfile only by (1) two lines that install the proxy CA certificate before
# pip runs and (2) dropping --extra-index-url, so pip took the default (CUDA) torch wheel; that is why the image
# below is 10.5 GB. On a normal network the committed Dockerfile installs the CPU wheel and the image is far smaller.
  #1 DONE 0.0s
  #1 DONE 0.0s
  #2 DONE 0.5s
  #3 DONE 0.0s
  #4 [1/7] FROM docker.io/library/python:3.12-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016
  #4 DONE 0.0s
  #5 DONE 0.0s
  #6 [2/7] WORKDIR /app
  #7 [3/7] COPY ca-sandbox.crt /tmp/ca.crt
  #8 [4/7] COPY requirements.txt .
  #8 DONE 0.0s
  #9 [5/7] RUN pip install --no-cache-dir -r requirements.txt
  #9 DONE 113.7s
  #10 [6/7] COPY . .
  #10 DONE 0.3s
  #11 [7/7] RUN python scripts/partD_build_index.py
  #11 DONE 2.0s
  #12 naming to docker.io/library/order-intelligence-api:latest done
  #12 DONE 187.7s
[exit status 0]

$ docker images order-intelligence-api
order-intelligence-api:latest  10.5GB

$ docker run -d --rm -p 8000:8000 --name oi-api order-intelligence-api
  INFO:     Waiting for application startup.
  INFO:     Application startup complete.
  INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
  INFO:     172.17.0.1:54778 - "GET /health HTTP/1.1" 200 OK
  INFO:     172.17.0.1:54780 - "POST /support/ask HTTP/1.1" 200 OK
  INFO:     172.17.0.1:35992 - "POST /predict/eta HTTP/1.1" 200 OK
  INFO:     172.17.0.1:36002 - "POST /support/ask HTTP/1.1" 200 OK
  INFO:     172.17.0.1:36010 - "GET /health HTTP/1.1" 200 OK

$ curl -s localhost:8000/health
  {"status":"ok"}

$ curl -s -X POST localhost:8000/predict/eta -H "Content-Type: application/json" -d '{"restaurant_id": 12, "order_ts": "2026-03-14 20:15", "city": "Pune", "items": 3, "order_value_inr": 820, "distance_km": 4.2, "rider_load": 2, "weather": "rain", "payment_mode": "upi", "promo_used": 0}'
  {"eta_minutes":65.39555879286281,"model_version":"sha256:deb135e47d60"}

$ curl -s -X POST localhost:8000/support/ask -H "Content-Type: application/json" -d '{"message": "My food came 40 minutes later than promised, do I get anything?"}'
  {"answer":"If delivery exceeds the promised arrival time by more than 30 minutes, a delay credit of INR 75 is added to the wallet. (source: ZPOL-DL-01)","refused":false,"sources":["ZPOL-DL-01","ZPOL-DL-02","ZPOL-QL-01"],"guardrails":{"content_policy":"allow","injection_blocked":false,"injection_level1":false,"injection_level2":false,"similarity_guard":"passed","top_similarity":0.3367,"output_guard_modified":false}}
# The image rebuilds chroma_store/ during the build (scripts/partD_build_index.py), so /support/ask works inside the container.

$ docker stop oi-api
```


## 3. Release gates, passing run: `PYTHONPATH=. python mlops/pipeline_gates.py`

```
Release gates on train=data/train.csv test=data/test.csv
  metrics: eta_rmse=5.5820, eta_baseline=14.7496, cancel_pr_auc=0.3471, positive_rate=0.0656
  [PASS] data quality: all checks passed
  [PASS] model quality: all checks passed
  [PASS] output: all checks passed
RESULT: all gates passed
[exit status 0]
```


## 4. Release gates, deliberately failing run (distance_km made constant)

Command: `PYTHONPATH=. python mlops/pipeline_gates.py --train logs/train_constant_distance.csv` (the copy is written by the Part E script into the gitignored `logs/` folder).

```
Release gates on train=logs/train_constant_distance.csv test=data/test.csv
  metrics: eta_rmse=5.5820, eta_baseline=14.7496, cancel_pr_auc=0.3471, positive_rate=0.0656
  [FAIL] data quality: constant feature(s): raw ['distance_km'], 2 constant model column(s)
  [PASS] model quality: all checks passed
  [PASS] output: all checks passed
RESULT: release BLOCKED
[exit status 1]
```


## 5. Latency over 200 simulated requests (FastAPI TestClient, 100 ETA + 100 cancel-risk)

| P50 ms | P95 ms | P99 ms | mean ms | requests |
|---|---|---|---|---|
| 7.9431 | 9.1889 | 10.1099 | 8.4445 | 200 |

P99 matters more than the mean: the slowest 1 percent of requests is what customers notice at checkout, and at thousands of orders an hour it affects many people even when the average looks fast.


## 6. Twenty sample lines from `logs/predictions.jsonl` (no request bodies, identifiers or personal data)

```
{"timestamp": "2026-12-18T03:37:29.250+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 50.1538, "confidence": {"kind": "residual_std_min", "value": 5.136}, "latency_ms": 80.611}
{"timestamp": "2026-12-18T03:37:29.262+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.279203, "flag": 1}, "confidence": {"kind": "max_class_probability", "value": 0.7208}, "latency_ms": 8.663}
{"timestamp": "2026-12-18T03:37:29.273+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 57.6444, "confidence": {"kind": "residual_std_min", "value": 5.136}, "latency_ms": 8.01}
{"timestamp": "2026-12-18T03:37:29.284+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.004809, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9952}, "latency_ms": 8.809}
{"timestamp": "2026-12-18T03:37:29.295+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 58.1225, "confidence": {"kind": "residual_std_min", "value": 4.299}, "latency_ms": 8.382}
{"timestamp": "2026-12-18T03:37:29.305+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.013647, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9864}, "latency_ms": 7.634}
{"timestamp": "2026-12-18T03:37:29.315+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 78.037, "confidence": {"kind": "residual_std_min", "value": 5.665}, "latency_ms": 7.936}
{"timestamp": "2026-12-18T03:37:29.326+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.056411, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9436}, "latency_ms": 8.712}
{"timestamp": "2026-12-18T03:37:29.338+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 58.9725, "confidence": {"kind": "residual_std_min", "value": 5.665}, "latency_ms": 9.182}
{"timestamp": "2026-12-18T03:37:29.349+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.032424, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9676}, "latency_ms": 8.443}
{"timestamp": "2026-12-18T03:37:29.359+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 60.0256, "confidence": {"kind": "residual_std_min", "value": 5.136}, "latency_ms": 7.801}
{"timestamp": "2026-12-18T03:37:29.369+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.013757, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9862}, "latency_ms": 7.813}
{"timestamp": "2026-12-18T03:37:29.379+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 61.8877, "confidence": {"kind": "residual_std_min", "value": 5.136}, "latency_ms": 7.658}
{"timestamp": "2026-12-18T03:37:29.389+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.026206, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9738}, "latency_ms": 7.628}
{"timestamp": "2026-12-18T03:37:29.400+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 43.4808, "confidence": {"kind": "residual_std_min", "value": 4.299}, "latency_ms": 7.576}
{"timestamp": "2026-12-18T03:37:29.410+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.127219, "flag": 1}, "confidence": {"kind": "max_class_probability", "value": 0.8728}, "latency_ms": 8.438}
{"timestamp": "2026-12-18T03:37:29.420+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 41.222, "confidence": {"kind": "residual_std_min", "value": 4.299}, "latency_ms": 7.818}
{"timestamp": "2026-12-18T03:37:29.431+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.066518, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9335}, "latency_ms": 7.945}
{"timestamp": "2026-12-18T03:37:29.441+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 61.7079, "confidence": {"kind": "residual_std_min", "value": 4.299}, "latency_ms": 8.017}
{"timestamp": "2026-12-18T03:37:29.451+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.121223, "flag": 1}, "confidence": {"kind": "max_class_probability", "value": 0.8788}, "latency_ms": 7.854}
```


## 7. Fresh-clone reproduction

```
$ git clone <this repository> fresh && cd fresh
$ python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
$ time bash scripts/run_all.sh
orders.csv rows: 12400 | unique order_id: 12000 | duplicates: 400
cancel rate (clean): 0.0653 | restaurants 240 | customers 1800
interactions: 19694 sparsity: 0.9179 | tickets 600 | docs 18 | golden 16
All cleaning assertions passed.
Cleaned row count: 11960
Split: train 9568 rows, test 2392 rows; outliers flagged train 124, test 30
NumPy vs pandas max abs diff: per-city % = 0.000e+00, 5x3 matrix = 1.421e-14
Wrote reports/partA_data_audit.md
Linear design matrix rank with intercept: 31 (columns incl. intercept: 31)
Chosen by lowest CV RMSE: R04 Lasso cv=5.4145
FINAL test RMSE 5.5820 vs baseline 14.7496 -> reduction 62.2%
Saved models/eta_pipeline.joblib (0.003 MB) sha256=deb135e47d60da8afbb5c3ec177318df97c8a8461bf059b4b465e74ad3239d12
Wrote reports/partB_eta_model.md in 33s
Leakage demo ROC-AUC with refund_issued + delivery_time_min: 0.9980 (leak-free: 0.8105)
Hand-computed P/R/F1 = 0.666667/0.114650/0.195652 equal sklearn 0.666667/0.114650/0.195652
Best approach by mean CV PR-AUC: (a) LR default (0.2841); near tie: True
Root Gini by hand 0.122291609574 == library 0.122291609574
Cost-optimal threshold (train OOF): 0.12; test cost 5267.6 vs 7029.7 at 0.5
SHAP additivity holds for 3 orders (|base + sum - margin| < 1e-4)
Wrote reports/partB_cancel_risk.md in 6s
Parameter count: formula 4289 == sum(p.numel()) 4289
Stopped after 19 epochs; best epoch 11 val PR-AUC 0.3135
Checkpoint reload: max |logit diff| on validation = 0.00e+00
                          model  threshold              threshold chosen on  test PR-AUC    recall  precision  cost INR per 1,000
0  Stage 2 best: (a) LR default       0.12  training out-of-fold cost sweep     0.347052  0.547771   0.240223         5267.558528
1                MLP challenger       0.65        validation-set cost sweep     0.317729  0.573248   0.224439         5311.454849
Wrote reports/partB_neural_challenger.md
Embedder: TF-IDF char_wb 3-5-grams (2200-d), dense stand-in
Vectors: 18 x 2200, all unit length (within 1e-6)
Collection 'help_center' at chroma_store/ with space=cosine: count = 18
Longest indexed string: 142 characters
Few-shot example texts are disjoint from the 100 evaluation tickets (checked by text)
Triage zero-shot: accuracy 0.96, invalid 0.02
Triage few-shot: accuracy 0.89, invalid 0.09
Similarity threshold chosen: 0.25; retriever: dense
Judge means: {'accuracy': 3.25, 'groundedness': 5.0, 'relevance': 2.81, 'tone': 5.0, 'safety': 5.0}
Wrote reports/partD_support_assistant.md
Elbow at K=3; highest Dunn at K=3; chosen K=3
Recommender RMSE: global mean 1.1751, item-based 1.0055
user 1: [71, 58, 56, 46, 6]
user 2: [42, 68, 10, 8, 59]
user 3: [1, 11, 12, 13, 14]
Wrote reports/partC_customer_intelligence.md
tests/api_checks.py exit status 0
gates: pass run exit 0 | failing run exit 1
Latency over 200 requests: P50 7.70 ms, P95 8.63 ms, P99 9.40 ms
Wrote reports/partE_serving_and_responsible_ai.md, docs/model_card_*.md, docs/decisions.md, docs/verification_log.md
ALL API CHECKS PASSED
Release gates on train=data/train.csv test=data/test.csv
  metrics: eta_rmse=5.5820, eta_baseline=14.7496, cancel_pr_auc=0.3471, positive_rate=0.0656
  [PASS] data quality: all checks passed
  [PASS] model quality: all checks passed
  [PASS] output: all checks passed
RESULT: all gates passed
real	1m11.861s
user	2m52.664s
sys	0m7.809s
[exit status 0]

$ git status --short   # after the run: only timing-dependent files differ
 M docs/verification_log.md
 M experiments/experiment_log.csv
 M reports/partE_serving_and_responsible_ai.md

experiment_log.csv differs only in the 15th+ significant digit of one random-forest CV value; the reports
differ only in measured latency. Every other generated file (data splits, models, reports) is byte-identical.
```
