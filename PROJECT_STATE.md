# PROJECT STATE - REWE Demand Forecasting

## Goal
Interpretable SKU-level demand forecasting with explicit evaluation under
promotion-like price-drop regimes.

## Research Questions
- RQ1: Can a machine-learning model improve SKU-store demand forecasting
  relative to standard retail baselines, especially during promotion-like
  regimes?
- RQ2: What features drive the model overall, and how do those drivers differ
  between promo and non-promo regimes?

## Current Status
- [x] Project structure created
- [x] Raw M5 data loaded and reshaped to long format
- [x] Promo proxy created from rolling reference-price drops
- [x] Seasonal naive baseline implemented and evaluated
- [x] ETS baseline implemented and evaluated
- [x] Feature table built
- [x] LightGBM base model implemented
- [x] Promo-focused evaluation implemented
- [x] Item-aware LightGBM variant implemented
- [x] Promo-threshold sensitivity checks implemented
- [x] Multi-horizon ML runs implemented (`h=1`, `h=7`, `h=28`)
- [x] Explainability analysis implemented
- [x] Final project report written

## Core Data Artifacts
- `data/interim/sales_long.parquet`
- `data/interim/sales_with_promo.parquet`
- `data/features/ml_features.parquet`

## Core Model Artifacts
- Base model:
  - `artifacts/models/lgbm_stratified_20260304_140006.pkl`
  - `artifacts/metrics/lgbm_stratified_20260304_140006.json`
- Final item-aware `h=1` model:
  - `artifacts/models/lgbm_h1_itemid_final_20260315_150206.pkl`
  - `artifacts/metrics/lgbm_h1_itemid_final_20260315_150206.json`
- Horizon extension:
  - `artifacts/metrics/lgbm_h7_itemid_final_20260315_152702.json`
  - `artifacts/metrics/lgbm_h28_itemid_final_20260315_153456.json`

## Key Methodological Choices
- Unit of analysis: `(item_id, store_id, date)`
- Promo proxy: rolling 28-day reference-price drop at `5%`, `10%`, `15%`
- Default promo definition for main modeling: `promo_10`
- Main model class: LightGBM
- Main evaluation metrics: MAE and WMAPE
- Explainability method: exact Tree-SHAP contributions from LightGBM
- Promo-focused evaluation window: last 365 days, all promo rows plus a 3x
  matched non-promo sample

## Main Findings

### Baselines
- Seasonal naive degrades sharply during promotion-like periods.
- ETS is somewhat stronger on average than seasonal naive but still degrades in
  promo windows and shows numerical instability on sparse retail series.

### Base LightGBM
- On the 28-day holdout, LightGBM improves overall and non-promo accuracy versus
  naive.
- Promo conclusions on the 28-day holdout are weak because the promo slice is
  tiny (`n = 1,361`, `sum_y = 500`).

### Promo-Focused Evaluation (`promo_10`, 365 days)
Base LightGBM:
- Promo rows: `32,378`
- Promo `sum_y`: `35,589`
- Promo MAE: `0.9268` vs naive `1.4284`
- Promo WMAPE: `0.8432` vs naive `1.2995`
- Promo improvement: about `35.1%`

Item-aware LightGBM:
- Promo MAE: `0.9189`
- Promo WMAPE: `0.8360`
- Promo improvement vs naive: about `35.7%`
- Trade-off: small promo improvement, small overall/non-promo deterioration
  relative to the base LightGBM

### Promo Threshold Sensitivity (item-aware `h=1` model)
- `promo_05`: promo improvement about `28.6%`
- `promo_10`: promo improvement about `35.7%`
- `promo_15`: promo improvement about `39.1%`
- Conclusion: the promo advantage is directionally consistent across thresholds

### Horizon Extension (item-aware direct models)
Overall improvement vs naive:
- `h=1`: about `17.8%`
- `h=7`: about `12.4%`
- `h=28`: about `11.9%`

Interpretation:
- The ML advantage persists overall as horizon increases.
- Promo-specific horizon evidence remains weak on the short 28-day holdout.

### Explainability
Base model:
- Lag and rolling-history features dominate overall.
- `price_drop_ratio` becomes more important in promo rows.

Item-aware model:
- `item_id` becomes a major driver overall and inside promo rows.
- `price_drop_ratio` remains more important in promo than in non-promo rows.
- Demand history still dominates globally.

## Final Answers to the Research Questions

### RQ1
Yes. LightGBM materially improves demand forecasting relative to standard
baselines, especially under promotion-like regimes when evaluated on a stable
365-day promo-focused window. The strongest promo improvement is between about
`28.6%` and `39.1%`, depending on the promo threshold.

### RQ2
The model is driven primarily by recent demand history, but item identity and
price-drop information become more important inside promo rows. This gives a
useful and interpretable explanation for why the model performs better than
standard baselines during promotion-like periods.

## Final Report
- `reports/rewe_demand_forecasting_report.md`

## Last Working Commands
python -m src.models.train_lgbm --include-item-id --tag final
python -m src.models.promo_eval_window --metrics-path artifacts/metrics/lgbm_h1_itemid_final_20260315_150206.json --model-path artifacts/models/lgbm_h1_itemid_final_20260315_150206.pkl
python -m src.models.promo_threshold_sensitivity --metrics-path artifacts/metrics/lgbm_h1_itemid_final_20260315_150206.json --model-path artifacts/models/lgbm_h1_itemid_final_20260315_150206.pkl
python -m src.models.train_lgbm --horizon 7 --include-item-id --tag final
python -m src.models.train_lgbm --horizon 28 --include-item-id --tag final
python -m src.models.horizon_summary --metrics-paths artifacts/metrics/lgbm_h1_itemid_final_20260315_150206.json artifacts/metrics/lgbm_h7_itemid_final_20260315_152702.json artifacts/metrics/lgbm_h28_itemid_final_20260315_153456.json --save-json artifacts/metrics/horizon_summary_itemid_final.json --save-csv artifacts/metrics/horizon_summary_itemid_final.csv
python -m src.explain.run_shap --metrics-path artifacts/metrics/lgbm_h1_itemid_final_20260315_150206.json --model-path artifacts/models/lgbm_h1_itemid_final_20260315_150206.pkl --output-prefix lgbm_h1_itemid_final_20260315_150206

## Remaining Optional Future Work
- Test Poisson and Tweedie objectives on the item-aware model
- Add longer-context and promo-history features
- Build a promo-focused horizon evaluator for `h=7` and `h=28`
- Aggregate SHAP into feature families for cleaner reporting
