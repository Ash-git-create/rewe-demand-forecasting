# PROJECT STATE — REWE Demand Forecasting

## Goal
Interpretable SKU-level demand forecasting with explicit evaluation
under promotion-like price-drop regimes.

## Dataset
- Primary: M5 Forecasting Dataset (manual download, no Kaggle API)
- Promotion proxy: price drop vs rolling median (τ ∈ {5%, 10%, 15%})

## Current Status
- [x] Project structure created
- [x] M5 data downloaded manually
- [x] Raw data loader implemented
- [x] Long-format sales table created
- [x] Promo-like labeling implemented (price-drop proxy)
- [x] Seasonal naïve baseline implemented
- [x] Baseline evaluation completed for h = 1, 7, 28
- [x] ETS baseline implemented
- [ ] Gradient boosting model implemented
- [ ] Explainability analysis implemented


## Key Design Decisions 
- Unit of analysis: (item_id, store_id, date)
- Promo flags defined as False when price or reference price is missing
- Baselines: seasonal naïve, ETS
- Main ML model: LightGBM
- Metrics: MAE, WMAPE
- Explanation type: model-internal only (SHAP)

## Next Immediate Step
→ Implement ETS (Exponential Smoothing) baseline and compare against seasonal naïve

## Last Working Command
python src/data/load_m5.py
python -m src.data.clean_m5
python -m src.models.baselines
python -m src.models.baselines

## Key Results (Baseline – Phase 6)

Seasonal naïve baseline evaluated under normal-price vs promotion-like regimes
(using ≥10% price drop as promotion proxy).

Results show consistent degradation during promotion-like periods across all
forecast horizons.

### h = 1 day
- Non-promo MAE ≈ 0.98, WMAPE ≈ 0.87
- Promo MAE ≈ 2.15, WMAPE ≈ 1.17

### h = 7 days
- Non-promo MAE ≈ 1.03, WMAPE ≈ 0.92
- Promo MAE ≈ 2.27, WMAPE ≈ 1.23

### h = 28 days
- Non-promo MAE ≈ 1.08, WMAPE ≈ 0.95
- Promo MAE ≈ 2.39, WMAPE ≈ 1.30

## Key observation:
- Baseline error increases by ~2×–2.5× during promotion-like periods at all horizons,
- indicating a structural limitation of standard retail baselines.

## Key Results (ETS – Phase 7)

ETS shows marginal improvements in average accuracy compared to the seasonal naïve
baseline but remains fundamentally unable to adapt to promotion-driven demand
shifts.

When evaluated on promotion-like windows using pooled rolling-origin forecasts,
ETS exhibits substantially higher error relative to non-promotion regimes
(e.g., h=7: promo MAE ≈ 1.17 vs non-promo MAE ≈ 0.87) and produces frequent numerical
instabilities on sparse retail time series.
