# Decision records and risk register

## DR-1: Exclude `prep_time_min` from both models
- **Context:** `prep_time_min` is the realised kitchen time; it correlates with delivery time but is only known once
  the food is ready, after the ETA is shown and after the cancel-risk score is needed.
- **Decision:** exclude it; use the restaurant's historical `avg_prep_min` instead. Keep `rider_load` (known to the
  dispatcher at order time).
- **Consequence:** ETA RMSE is a little higher than a leaky model would show, but the offline number is honest and the
  API needs no field it cannot have. Drift monitoring still watches `prep_time_min` as a data input.

## DR-2: Serve logistic regression for cancellation risk, not XGBoost or the MLP
- **Context:** five approaches were within about one fold standard deviation of PR-AUC; the MLP challenger was
  worse on test PR-AUC and cost.
- **Decision:** serve the default logistic regression (best mean CV PR-AUC) with the cost-optimal threshold 0.12.
- **Consequence:** an interpretable, 3 KB model with near-zero latency; the near-tie is documented, and the
  challenger is re-tested when new features arrive.

## DR-3: Deterministic stub LLM and TF-IDF retrieval for the support assistant
- **Context:** the Hugging Face hub was unreachable from the build environment; the brief allows a stub with the same
  function signatures and a TF-IDF dense stand-in.
- **Decision:** use the stub and TF-IDF by default (`LLM_BACKEND`, `EMBEDDER`, `RERANKER` switch to real models), and a
  similarity threshold of 0.25 chosen by the sweep.
- **Consequence:** fully reproducible results; answers are verbatim policy text (safe, grounded) but several golden
  questions are refused because TF-IDF similarities are low; a semantic embedder is the first upgrade.

## DR-4: Store no identifiers in prediction logs
- **Context:** logs exist for monitoring latency, drift and flag rates, none of which needs identity.
- **Decision:** log only timestamp, model version, endpoint, prediction, confidence and latency.
- **Consequence:** lower privacy risk and simpler retention; joining predictions to outcomes later would need a
  pseudonymous token (see the Part E report).

## Risk register
| risk | likelihood | impact | mitigation | owner |
|---|---|---|---|---|
| Data drift (new city, monsoon) degrades ETA | medium | high | weekly PSI/KS, retraining rule, release gates | ML engineer |
| Cancel model flags fall unevenly across cities | medium | medium | monthly fairness report, selection-ratio alert < 0.80 | ML + ops |
| Prompt injection extracts internal text or approves refunds | medium | high | two-level input guard, assistant cannot act on accounts, red-team set | ML engineer |
| Assistant leaks personal data in an answer | low | high | output guard masks email/phone/card, link allow-list | ML engineer |
| Loading a tampered model file | low | high | SHA-256 recorded in reports and served as version; load only from the repo | platform |
| Training-serving skew | low | high | single `build_features` inside the pickled pipelines; API = offline asserted in tests | ML engineer |
