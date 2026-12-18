# Model card: cancellation-risk model

**Model:** `models/cancel_pipeline.joblib`, `build_features` -> preprocessing -> logistic regression
((a) LR default), chosen by stratified 5-fold CV PR-AUC among five approaches; decision threshold
0.12 chosen by business cost (FN INR 120, FP INR 15) on training out-of-fold probabilities
(`models/cancel_threshold.json`). A PyTorch MLP challenger was evaluated and not adopted
(`reports/partB_neural_challenger.md`).

## Intended use
Flag orders at placement time for a proactive confirmation message or, at high risk, a human call. Not for refusing
service, changing prices or rating customers.

## Training data
9,568 synthetic training orders, 626 cancelled (6.54%). Leak-free
features only: `refund_issued` and `delivery_time_min` are excluded (recorded after the outcome).

## Metrics (test set, threshold 0.12)
| metric | value |
|---|---|
| PR-AUC | 0.347 (no-skill 0.066) |
| recall | 0.548 |
| precision | 0.240 |
| cost INR per 1,000 orders | 5267.6 |

By city: | city | orders | positives | selection rate | TPR (recall) | FPR | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.1525 | 0.4242 | 0.1340 | 0.1772 |
| Delhi | 450 | 25 | 0.1156 | 0.5200 | 0.0918 | 0.2500 |
| Hyderabad | 426 | 29 | 0.1526 | 0.6552 | 0.1159 | 0.2923 |
| Mumbai | 525 | 29 | 0.1924 | 0.6552 | 0.1653 | 0.1881 |
| Pune | 473 | 41 | 0.1290 | 0.5122 | 0.0926 | 0.3443 |

## Limitations
PR-AUC is modest (about four times the base rate): most flagged orders complete normally, so actions must be cheap
and friendly. Few positives per city make per-city metrics noisy. Synthetic data; real cancellations have reasons
(restaurant closures, stock-outs) that no feature here captures.

## Ethical considerations
Cash on delivery is a strong risk factor and correlates with income; the model must not be used to deny COD or
deprioritise customers. Keep a human in the loop for anything beyond a confirmation message, monitor the selection
ratio by city (currently 0.60), and log no identifiers.
