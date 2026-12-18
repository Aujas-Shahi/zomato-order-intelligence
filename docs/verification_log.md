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
Docker was not available on this machine; the Dockerfile is committed and graded by reading it. The same API was run locally with Uvicorn.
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
| 7.4196 | 8.8556 | 10.1242 | 7.8838 | 200 |

P99 matters more than the mean: the slowest 1 percent of requests is what customers notice at checkout, and at thousands of orders an hour it affects many people even when the average looks fast.


## 6. Twenty sample lines from `logs/predictions.jsonl` (no request bodies, identifiers or personal data)

```
{"timestamp": "2026-12-18T03:18:47.272+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 50.1538, "confidence": {"kind": "residual_std_min", "value": 5.136}, "latency_ms": 77.938}
{"timestamp": "2026-12-18T03:18:47.283+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.279203, "flag": 1}, "confidence": {"kind": "max_class_probability", "value": 0.7208}, "latency_ms": 7.767}
{"timestamp": "2026-12-18T03:18:47.293+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 57.6444, "confidence": {"kind": "residual_std_min", "value": 5.136}, "latency_ms": 7.588}
{"timestamp": "2026-12-18T03:18:47.302+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.004809, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9952}, "latency_ms": 7.337}
{"timestamp": "2026-12-18T03:18:47.312+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 58.1225, "confidence": {"kind": "residual_std_min", "value": 4.299}, "latency_ms": 7.072}
{"timestamp": "2026-12-18T03:18:47.321+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.013647, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9864}, "latency_ms": 7.274}
{"timestamp": "2026-12-18T03:18:47.331+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 78.037, "confidence": {"kind": "residual_std_min", "value": 5.665}, "latency_ms": 7.538}
{"timestamp": "2026-12-18T03:18:47.342+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.056411, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9436}, "latency_ms": 9.152}
{"timestamp": "2026-12-18T03:18:47.352+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 58.9725, "confidence": {"kind": "residual_std_min", "value": 5.665}, "latency_ms": 7.042}
{"timestamp": "2026-12-18T03:18:47.361+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.032424, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9676}, "latency_ms": 7.231}
{"timestamp": "2026-12-18T03:18:47.371+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 60.0256, "confidence": {"kind": "residual_std_min", "value": 5.136}, "latency_ms": 7.296}
{"timestamp": "2026-12-18T03:18:47.380+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.013757, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9862}, "latency_ms": 6.901}
{"timestamp": "2026-12-18T03:18:47.389+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 61.8877, "confidence": {"kind": "residual_std_min", "value": 5.136}, "latency_ms": 6.961}
{"timestamp": "2026-12-18T03:18:47.399+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.026206, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9738}, "latency_ms": 7.743}
{"timestamp": "2026-12-18T03:18:47.409+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 43.4808, "confidence": {"kind": "residual_std_min", "value": 4.299}, "latency_ms": 7.595}
{"timestamp": "2026-12-18T03:18:47.419+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.127219, "flag": 1}, "confidence": {"kind": "max_class_probability", "value": 0.8728}, "latency_ms": 6.888}
{"timestamp": "2026-12-18T03:18:47.429+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 41.222, "confidence": {"kind": "residual_std_min", "value": 4.299}, "latency_ms": 6.905}
{"timestamp": "2026-12-18T03:18:47.439+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.066518, "flag": 0}, "confidence": {"kind": "max_class_probability", "value": 0.9335}, "latency_ms": 6.88}
{"timestamp": "2026-12-18T03:18:47.448+00:00", "model_version": "sha256:deb135e47d60", "endpoint": "/predict/eta", "prediction": 61.7079, "confidence": {"kind": "residual_std_min", "value": 4.299}, "latency_ms": 6.875}
{"timestamp": "2026-12-18T03:18:47.457+00:00", "model_version": "sha256:aa310664cf08", "endpoint": "/predict/cancel-risk", "prediction": {"probability": 0.121223, "flag": 1}, "confidence": {"kind": "max_class_probability", "value": 0.8788}, "latency_ms": 7.668}
```


## 7. Fresh-clone reproduction

```
(not yet recorded)
```
