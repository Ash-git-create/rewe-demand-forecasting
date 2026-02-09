

---

# 📦 Interpretable Demand Forecasting for Grocery Retail

**Promotion-aware demand forecasting using interpretable machine learning**

*(Research project inspired by large-scale grocery retail systems such as REWE)*

---

## 📌 Project Motivation

Accurate demand forecasting is a core operational problem in grocery retail.
While standard forecasting methods perform reasonably well under stable pricing, they **fail systematically during promotions**, when sudden price drops cause nonlinear demand spikes.

This project investigates:

* **Where and why classical forecasting baselines fail**
* **How promotion-aware machine learning models improve accuracy**
* **How model explanations can support retail decision-making**

The focus is not just accuracy, but **interpretability and methodological rigor**.

---

## 🧠 Research Questions

1. **Accuracy under promotions**
   How does forecast accuracy differ between promotion-like and non-promotion periods relative to standard retail baselines?

2. **Model behavior and drivers**
   Which features drive forecasts during promotion-like periods, and how does model behavior differ across regimes?

3. **Explainability for retail decisions**
   Can model-internal explanations help understand forecast adjustments during promotions without making causal claims?

---

## 📊 Data Sources

This project uses **public datasets** as proxies for large grocery retailers:

* **M5 Forecasting Dataset (Walmart-like retail data)**

  * Daily unit sales per SKU per store
  * Weekly price data
  * Calendar information
* Promotions are **not explicitly labeled** and are inferred via transparent price-based rules.

> ⚠️ Raw data is intentionally **not included** in this repository.

---

## 🧩 Methodology Overview

### 1️⃣ Data Preparation

* Converted raw wide-format sales data into long time-series format
* Constructed `(SKU, store)`-level daily time series
* Carefully handled missing prices without artificial imputation

### 2️⃣ Promotion Proxy Design

Promotions are defined as **price drops relative to a rolling reference price**:

* Rolling median price (28-day window)
* Promotion flags:

  * `promo_05` (≥5% price drop)
  * `promo_10` (≥10% price drop)
  * `promo_15` (≥15% price drop)

This approach is:

* transparent
* reproducible
* non-causal by design

---

## 📉 Baseline Models (Phases 6–7)

### Seasonal Naïve Baseline

> “Sales today ≈ sales on the same weekday last week”

* Strong performance on non-promotion days
* Severe degradation during promotion-like periods
* Error increases by **2×–2.5×** under promotions across horizons

### ETS (Exponential Smoothing)

* Classical statistical baseline widely used in retail
* Evaluated using pooled rolling-origin forecasts
* Exhibits:

  * marginal overall improvement
  * persistent failure under promotions
  * numerical instability on sparse retail series

📌 **Conclusion:**
Classical baselines are structurally incapable of adapting to promotion-driven demand shifts.

---

## 🏗️ Feature Engineering (Phase 8.1)

A large-scale supervised learning table was constructed with:

* **Lagged demand features**

  * 1, 7, 14, 28-day lags
* **Rolling statistics**

  * rolling means and standard deviations
* **Price & promotion features**

  * price drop ratio
  * promotion flags
  * reference price
* **Calendar features**

  * weekday
  * weekend indicator
  * week of year

Final feature table:

* **~57 million rows**
* **26 features**
* Stored as Parquet (excluded from Git)

---

## 📁 Repository Structure

```text
rewe-demand-forecasting/
│
├── src/
│   ├── features/
│   │   ├── promo.py              # Promotion proxy construction
│   │   └── build_features.py     # ML feature engineering
│   │
│   ├── models/
│   │   ├── baselines.py          # Seasonal naïve baseline
│   │   ├── ets_baseline.py       # ETS baseline (pooled evaluation)
│   │   └── train_gbm.py          # Gradient Boosting model (Phase 8.2)
│   │
│   └── utils/
│       └── paths.py              # Centralized path management
│
├── data/                         # Local only (ignored by Git)
│   ├── raw/
│   ├── interim/
│   └── features/
│
├── artifacts/
│   └── metrics/                  # Saved evaluation results
│
├── PROJECT_STATE.md              # Project progress & decisions
├── README.md                     # This file
└── .gitignore
```

---

## 📈 Key Results So Far

* Seasonal naïve baseline:

  * Performs well on non-promotion days
  * Error more than doubles during promotions
* ETS baseline:

  * Slightly better overall accuracy
  * Still fails under promotions
  * Numerically unstable on sparse retail series

These results **quantitatively justify** the need for feature-aware ML models.

---

## 🔍 Explainability (Upcoming)

Next steps include:

* Training gradient boosting models with explicit promotion features
* Applying **SHAP (SHapley Additive exPlanations)** to:

  * compare feature importance in promo vs non-promo regimes
  * analyze model behavior without causal claims
  * support interpretable retail decision-making

---

## 🚀 Project Status

* ✅ Data preparation
* ✅ Promotion proxy design
* ✅ Seasonal naïve baseline
* ✅ ETS baseline (pooled evaluation)
* ✅ Feature engineering
* ⏳ Gradient boosting model training
* ⏳ Explainability analysis (SHAP)

---

## ⚠️ Notes on Reproducibility

* Raw and intermediate datasets are excluded due to size
* All data processing steps are fully reproducible via code
* Results may vary slightly depending on sampling and hardware

---

## 📜 Disclaimer

This project focuses on **model-internal explanations**, not causal inference.
All promotion effects are descriptive and observational.

---

## 👤 Author

**Ashwin Jayan**

MSc Data Science & Machine Learning

Germany

---

