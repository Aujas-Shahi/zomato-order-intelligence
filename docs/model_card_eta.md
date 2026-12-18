# Model card: delivery-time (ETA) model

**Model:** `models/eta_pipeline.joblib`, scikit-learn pipeline `build_features` -> imputation/scaling/one-hot
(drop-first) -> `Lasso` (alpha 0.01),
chosen by 5-fold CV RMSE (see `reports/partB_eta_model.md`, `experiments/experiment_log.csv`).

## Intended use
Estimate the delivery time shown to a customer at checkout, as a range around the point estimate. Not for rider
performance evaluation, pay or penalties.

## Training data
Synthetic orders (seed 2026) cleaned in Part A: 9,568 training orders (Jan-Apr 2026, five cities); test set
2,392 orders. Features: restaurant_id, order_ts, city, items, order_value_inr, distance_km, rider_load, weather, payment_mode, promo_used plus engineered hour, peak flag, restaurant attributes and
frequency, distance x rain and distance band. `prep_time_min` is excluded (not known when the estimate is shown).

## Metrics (test set)
| metric | value |
|---|---|
| RMSE (min) | 5.582 |
| MAE (min) | 4.150 |
| R-squared | 0.857 |
| baseline RMSE (training mean) | 14.750 |

RMSE by city: | city | rmse |
|---|---|
| Bengaluru | 5.2822 |
| Delhi | 5.4769 |
| Hyderabad | 5.4404 |
| Mumbai | 5.4280 |
| Pune | 6.2547 |

By distance band see `reports/partB_eta_model.md` section 7 (errors widen with distance; orders with missing
distance are much worse).

## Limitations
No live traffic, rider location or realised kitchen time; least reliable for long trips and when distance is missing;
trained on four months of synthetic data, so seasonality (monsoon, festivals) is not represented.

## Ethical considerations
Systematically optimistic estimates in some areas would mislead customers and pressure riders; monitor RMSE and bias by
city and distance band, show ranges rather than single numbers, and never use the estimate to discipline riders.
