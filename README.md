# Interpretable Demand Forecasting & Promotion Analytics in Grocery Retail (M5 / REWE-like)

**AI-driven SKU–store demand forecasting under promotion-like price-drop regimes**, with explicit regime-based evaluation and model-internal explainability (TreeSHAP).

This repository contains the full pipeline and artifacts for **Case Study 2**: building a promotion-aware forecasting framework using the **M5 forecasting dataset** as a REWE-like proxy, focusing on:
- forecasting accuracy **during promotion-like periods**
- evaluation designs that make promo evidence statistically credible
- model interpretability via **exact TreeSHAP** (model-internal explanations; no causal claims)

---

## Project Goals

1) **RQ1 — Promo-aware accuracy:**  
Can a machine-learning model improve demand forecasting relative to standard retail baselines, especially under **promotion-like price-drop regimes**?

2) **RQ2 — Drivers & interpretability:**  
Which features drive the model overall, and how do drivers shift between **promo vs non-promo** regimes?

> **Scope note:** Promotions are treated as **promotion-like regimes** derived from observed price drops. This is a proxy-based, observational setup (not causal inference).

---

## Dataset & Problem Setup

- **Dataset:** M5 Forecasting Dataset (Walmart-like grocery retail)
- **Unit of analysis:** `(item_id, store_id, date)`
- Long-format table saved locally as:
  - `data/interim/sales_long.parquet`
- Enriched promo-proxy table:
  - `data/interim/sales_with_promo.parquet`

### Promotion Proxy (price-drop regime)
M5 does not provide a suitable “promotion” flag for this study. We construct a proxy:

1. Forward-fill prices within `(item_id, store_id)`
2. Compute a **rolling 28-day median reference price**
3. Compute `price_drop_ratio = (ref_price - sell_price) / ref_price`
4. Define promotion-like flags:
   - `promo_05`, `promo_10`, `promo_15`

Default modeling uses `promo_10`, with robustness checks across all thresholds.

---

## Feature Table (ML-ready)
The ML feature table is built and stored locally as:

- `data/features/ml_features.parquet`
- Size: **57,473,650 rows × 26 columns**

Feature families:
- Lagged sales: `sales_lag_1, 7, 14, 28`
- Rolling features: `sales_roll_mean_7, 28`, `sales_roll_std_7, 28`
- Price/promo: `sell_price, ref_price, price_drop_ratio, promo_10`
- Calendar: `day_of_week, is_weekend, week_of_year`
- Hierarchy IDs: `store_id, dept_id, cat_id, state_id`
- Item-aware variant: includes `item_id` (categorical)

---

## Baseline Models (Phases 6–7)

### Seasonal Naïve (weekly)
A strong retail baseline: repeat the same weekday last week.

Representative results show **promo degradation ~2×–2.5×**:

| Horizon | Non-promo MAE | Promo MAE | Non-promo WMAPE | Promo WMAPE |
|--------:|--------------:|----------:|----------------:|------------:|
| h=1     | 0.98          | 2.15      | 0.87            | 1.17        |
| h=7     | 1.03          | 2.27      | 0.92            | 1.23        |
| h=28    | 1.08          | 2.39      | 0.95            | 1.30        |

### ETS (Holt-Winters)
Additive trend + additive seasonality (period=7), evaluated with pooled rolling-origin forecasts.
Example: at h=7, pooled ETS yields promo MAE ~1.17 vs non-promo MAE ~0.87, with numerical instability on sparse series.

---

## Key Methodological Contribution: Promo-Focused Evaluation Window

A standard 28-day holdout had a **promo-sparse** slice:
- `n_promo = 1,361`, `sum_y_promo = 500`  
This makes promo WMAPE unstable and promo conclusions fragile.

To obtain credible promo evidence, we evaluate using a **365-day promo-focused window**:
- score **all promo rows** in the final 365 days
- add a matched non-promo sample (3× promo count) for fair comparison
- report diagnostic denominators (`n`, `sum_y`) to interpret WMAPE safely

Implemented in:
- `src/models/promo_eval_window.py`

---

## Main Results (Promo-Focused, 365-day, promo_10)

Promo evidence is stable:
- promo rows: **32,378**
- promo sum_y: **35,589**
- total scored rows: **129,512** (promo + sampled non-promo)

### Base LightGBM vs Seasonal Naïve (promo_10)
| Segment | Model | MAE | WMAPE |
|--------|-------|-----|-------|
| Overall | LightGBM | 0.9425 | 0.7550 |
| Overall | Naïve | 1.2254 | 0.9816 |
| **Promo** | **LightGBM** | **0.9268** | **0.8432** |
| **Promo** | **Naïve** | **1.4284** | **1.2995** |
| Non-promo | LightGBM | 0.9477 | 0.7301 |
| Non-promo | Naïve | 1.1577 | 0.8918 |

**Promo improvement:** ~**35.1%** (MAE & WMAPE)

---

## Item-Aware LightGBM (includes item_id)
Motivation: promotional elasticity is often item-specific.

Artifacts:
- `artifacts/models/lgbm_h1_itemid_final_20260315_150206.pkl`
- `artifacts/metrics/lgbm_h1_itemid_final_20260315_150206.json`

365-day promo-focused evaluation (promo_10):

| Segment | Base LGBM | Item-aware LGBM | Difference |
|--------|-----------:|----------------:|-----------:|
| Overall MAE | 0.9425 | 0.9475 | +0.0051 |
| Promo MAE | 0.9268 | **0.9189** | -0.0080 |
| Non-promo MAE | 0.9477 | 0.9571 | +0.0094 |
| Overall WMAPE | 0.7550 | 0.7590 | +0.0040 |
| Promo WMAPE | 0.8432 | **0.8360** | -0.0073 |
| Non-promo WMAPE | 0.7301 | 0.7373 | +0.0072 |

Interpretation: **slightly better in promo**, slightly worse overall/non-promo — a targeted trade-off.

---

## Robustness: Promo Threshold Sensitivity
Implemented in:
- `src/models/promo_threshold_sensitivity.py`

Directionally stable improvement across thresholds:

| Threshold | Promo n | Promo sum_y | Promo MAE (LGBM) | Promo MAE (Naïve) | Promo WMAPE (LGBM) | Promo WMAPE (Naïve) | Promo Improvement |
|----------|--------:|------------:|------------------:|------------------:|-------------------:|--------------------:|------------------:|
| promo_05 | 50,750 | 56,011 | 0.9386 | 1.3139 | 0.8504 | 1.1905 | 28.6% |
| promo_10 | 32,378 | 35,589 | 0.9189 | 1.4284 | 0.8360 | 1.2995 | 35.7% |
| promo_15 | 17,837 | 20,253 | 0.9802 | 1.6091 | 0.8633 | 1.4171 | 39.1% |

---

## Horizon Extension (h=7, h=28)
The pipeline was generalized to predict future targets via shifted labels.

Artifacts:
- `artifacts/metrics/lgbm_h7_itemid_final_20260315_152702.json`
- `artifacts/metrics/lgbm_h28_itemid_final_20260315_153456.json`

Overall results show the ML advantage persists as horizon increases, while promo-specific evidence remains fragile under short holdout.

---

## Explainability (Exact TreeSHAP, model-internal)
Goal: answer RQ2 by explaining model behavior across regimes (not causality).

Sampling design:
- SHAP sample size: 10,000
- 4,000 promo + 6,000 non-promo (balanced to avoid dominance by non-promo rows)

Implementation:
- `src/explain/run_shap.py`
- Uses LightGBM `pred_contrib` (TreeSHAP) for exact contributions.

Findings:
- Demand-history features dominate globally (lags & rolling means).
- `price_drop_ratio` is more important within promo rows than non-promo rows.
- In the item-aware model, `item_id` becomes a major driver, highlighting heterogeneity.

SHAP artifacts:
- `artifacts/shap/shap_global.csv`
- `artifacts/shap/shap_promo.csv`
- `artifacts/shap/shap_nonpromo.csv`

Figures:
- `reports/figures/`

---

## How to Run (from repo root)

> Raw M5 data is not included. Place files under `data/raw/m5/` as documented.

Typical pipeline:

```bash
python -m src.data.load_m5
python -m src.data.clean_m5
python -m src.features.promo
python -m src.features.build_features

python -m src.models.baselines
python -m src.models.ets_baseline
python -m src.models.train_lgbm
python -m src.models.promo_eval_window
python -m src.models.promo_threshold_sensitivity

python -m src.explain.run_shap
