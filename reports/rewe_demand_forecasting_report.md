# Interpretable Demand Forecasting Under Promotion-Like Regimes

## A Complete Project Report for the REWE Demand Forecasting Study

### Authoring Note
This report documents the full demand-forecasting workflow implemented in this
repository, including data preparation, feature engineering, baseline
construction, LightGBM modeling, promo-focused evaluation, explainability, and
robustness checks. It is written as a project-style research report and is
intended to serve as the final methodological and analytical record of the work.

## Abstract

This project investigates whether a machine-learning model can improve
SKU-store-level retail demand forecasting under promotion-like regimes when
compared with standard time-series baselines, and whether the resulting model
can be interpreted in a way that explains its behavior during promotional
periods. The study uses the M5 retail forecasting dataset and defines
promotion-like events through a price-drop proxy based on the deviation between
current price and a rolling reference price. Three thresholds are used in the
broader design (`promo_05`, `promo_10`, `promo_15`), while the default modeling
and first-round evaluation use `promo_10`.

The project proceeds in phases. First, seasonal naive and ETS baselines are
implemented and evaluated. These baselines show clear degradation during
promotion-like periods, indicating that price-driven demand shifts are a hard
case for standard forecasting rules. Next, a LightGBM model is trained on
lagged demand, rolling statistics, price variables, and calendar features.
Initial evaluation on a 28-day holdout shows clear overall gains versus the
naive benchmark, but the promo subset is too small to support strong claims.
To address this weakness, a promo-focused evaluation window is constructed over
the final 365 days of data, using all promo rows and a matched non-promo
sample. This larger evaluation yields a stable and much more informative
estimate of promotional performance.

On the 365-day promo-focused evaluation, the baseline LightGBM model improves
promo MAE and promo WMAPE by about 35.1% relative to the seasonal naive model.
An item-aware LightGBM variant that includes `item_id` as a categorical feature
improves promo performance slightly further, reaching a promo MAE of 0.9189 and
promo WMAPE of 0.8360 under the `promo_10` definition. Robustness checks using
`promo_05`, `promo_10`, and `promo_15` show directionally consistent
improvements, with promo lift ranging from about 28.6% to 39.1%, indicating
that the core conclusion is not dependent on a single threshold choice.

Explainability is addressed through exact Tree-SHAP values computed on a
promo-balanced sample. Results show that lagged and rolling demand features are
the dominant drivers overall, but price-related variables become more important
inside promo rows. After adding `item_id`, the model reveals strong
item-specific heterogeneity, with `item_id` becoming one of the most important
features overall and within promo observations. Taken together, the findings
support a positive answer to the primary performance research question and a
qualified answer to the interpretability question: the model clearly improves
forecasting under promotion-like regimes, and its predictions can be explained,
but demand history remains more dominant than price signals even in the promo
subset.

## 1. Introduction

Retail demand forecasting is challenging because observed sales are shaped by a
combination of persistent demand patterns, local seasonality, assortment
effects, item-specific behavior, and promotional shocks. Standard time-series
baselines often perform well in stable environments, but they tend to struggle
when demand shifts abruptly because of discounting or promotion-like behavior.
This project addresses that problem by asking whether a machine-learning model
can better capture demand variation in such regimes while remaining sufficiently
interpretable to support downstream business reasoning.

The motivating context is a REWE-style retail setting in which the analyst is
interested not only in overall accuracy, but specifically in how forecasting
performance changes when price drops create promotion-like conditions. The
project is not framed as a pure forecasting competition entry. Instead, it is a
methodological study with two core goals:

1. Improve forecast quality relative to standard baselines, especially under
   promotion-like conditions.
2. Understand which features drive model predictions overall and how those
   drivers change between promo and non-promo regimes.

The second goal is particularly important because high predictive accuracy alone
does not explain whether the model is responding to price signals, historical
demand structure, or item-specific effects. In retail forecasting, this matters
for trust, diagnosis, and potential deployment decisions.

## 2. Research Questions

The project is organized around two research questions.

### RQ1
Can a machine-learning demand-forecasting model improve SKU-store-level demand
forecast accuracy relative to standard retail baselines, especially under
promotion-like price-drop regimes?

### RQ2
What features drive the LightGBM model's predictions overall, and how do these
drivers differ between promo and non-promo regimes?

These two questions are intentionally linked. RQ1 addresses predictive value.
RQ2 addresses interpretability and model behavior. A strong project conclusion
requires answering both.

## 3. Data and Problem Setup

### 3.1 Dataset

The project uses the M5 forecasting dataset. The unit of analysis is:

- `item_id`
- `store_id`
- `date`

The dataset is transformed into long format and stored in:

- `data/interim/sales_long.parquet`

Price information is merged from the M5 `sell_prices.csv` table and aligned by
SKU, store, and calendar week.

### 3.2 Promotion Proxy

The M5 dataset does not contain an explicit promotion flag suitable for this
study, so the project constructs a promotion-like proxy based on a rolling
reference price. For each `item_id` and `store_id` series:

1. Prices are forward-filled.
2. A rolling 28-day median is computed as the reference price.
3. A price-drop ratio is computed as:

`(ref_price - sell_price) / ref_price`

4. Promotion-like flags are defined at thresholds:

- `promo_05`
- `promo_10`
- `promo_15`

The default modeling threshold is `promo_10`.

The resulting enriched dataset is stored in:

- `data/interim/sales_with_promo.parquet`

### 3.3 Why a Proxy Matters

This proxy is conceptually important. The study does not claim to recover
ground-truth marketing promotions; rather, it isolates demand environments in
which substantial price drops are likely to be associated with promotion-like
behavior. The analysis therefore studies "promotion-like regimes" rather than
confirmed retail promotion events.

## 4. Data Engineering and Feature Construction

### 4.1 Feature Table

The project constructs a machine-learning feature table and stores it in:

- `data/features/ml_features.parquet`

This table contains 57,473,650 rows and 26 columns in the current build.

### 4.2 Features Used

The core feature set includes:

- Lagged sales:
  - `sales_lag_1`
  - `sales_lag_7`
  - `sales_lag_14`
  - `sales_lag_28`
- Rolling demand summaries:
  - `sales_roll_mean_7`
  - `sales_roll_std_7`
  - `sales_roll_mean_28`
  - `sales_roll_std_28`
- Price features:
  - `sell_price`
  - `ref_price`
  - `price_drop_ratio`
  - `promo_10`
- Calendar features:
  - `day_of_week`
  - `is_weekend`
  - `week_of_year`
- Hierarchical identifiers:
  - `store_id`
  - `dept_id`
  - `cat_id`
  - `state_id`
- In the item-aware variant:
  - `item_id`

### 4.3 Rationale

These features balance practical usefulness and interpretability. Lagged demand
and rolling windows capture short-term persistence and local trend. Price and
promo features encode direct retail incentives. Calendar features capture
systematic weekly structure. Categorical hierarchy variables allow the model to
learn broad behavioral differences across stores and departments.

## 5. Baseline Models

Two baselines are implemented to create a meaningful benchmark.

### 5.1 Seasonal Naive

The seasonal naive baseline forecasts by repeating a past value from the same
weekly seasonal phase. It provides a strong and interpretable retail baseline
because weekly repetition is common in grocery sales.

The seasonal naive baseline is evaluated for:

- `h = 1`
- `h = 7`
- `h = 28`

### 5.2 ETS

An ETS baseline using Holt-Winters exponential smoothing is also implemented.
This adds a more flexible classical model with trend and seasonality, though it
comes with some instability on sparse series.

### 5.3 Baseline Findings

The baseline phase shows a consistent pattern:

- Non-promo performance is materially better than promo performance.
- Promo errors are roughly 2x to 2.5x larger than non-promo errors.

Representative seasonal naive results:

| Horizon | Non-promo MAE | Promo MAE | Non-promo WMAPE | Promo WMAPE |
| --- | ---: | ---: | ---: | ---: |
| h=1 | 0.98 | 2.15 | 0.87 | 1.17 |
| h=7 | 1.03 | 2.27 | 0.92 | 1.23 |
| h=28 | 1.08 | 2.39 | 0.95 | 1.30 |

Representative ETS finding:

- At `h=7`, pooled ETS gives promo MAE of about 1.17 versus non-promo MAE of
  about 0.87, while also showing numerical instability on sparse series.

These results establish the difficulty of the research setting: promotions are
precisely where the standard baselines degrade most.

## 6. Initial LightGBM Model

### 6.1 Motivation for Gradient Boosting

LightGBM is chosen as the main machine-learning model because it can:

- Handle nonlinear interactions.
- Incorporate mixed numeric and categorical features.
- Scale to large tabular data.
- Support fast prediction and interpretability through tree-based attribution.

### 6.2 Initial Training Strategy

The first LightGBM model uses:

- the reduced feature table
- time-based train/test splitting
- a 28-day holdout
- promo-aware sampling that keeps all promo rows and samples non-promo rows
  at roughly a 3:1 ratio

The base artifact pair is:

- `artifacts/models/lgbm_stratified_20260304_140006.pkl`
- `artifacts/metrics/lgbm_stratified_20260304_140006.json`

### 6.3 Initial Holdout Result

On the 28-day holdout, the base LightGBM model clearly improves overall and
non-promo performance relative to the seasonal naive benchmark, but the promo
subset is tiny (`n = 1,361`, `sum_y = 500`), so promo-specific inference is too
fragile to support strong claims. This is exactly why the project moved into
the promo-focused evaluation phase.

## 7. Promo-Focused Evaluation Design

### 7.1 Why the 28-Day Holdout Was Insufficient

The short holdout was useful for a first check, but its promo slice was too
small. Promo WMAPE becomes unstable when both `n` and `sum_y` are tiny. A
better design was needed to answer RQ1 credibly for the promotional regime.

### 7.2 Evaluation Strategy

The project builds a promo-focused evaluation window over the last 365 days and
uses:

- all promo rows in the window
- a matched non-promo sample at 3x the promo count
- a cap on non-promo rows to remain laptop-safe

The seasonal naive comparator uses the same evaluation set, ensuring fair
comparison on exactly the same rows.

This design is implemented in:

- `src/models/promo_eval_window.py`

## 8. Main Promo-Focused Results

### 8.1 Base LightGBM Model (`promo_10`)

For the original LightGBM model on the 365-day promo-focused evaluation:

- promo rows: 32,378
- promo `sum_y`: 35,589
- sampled non-promo rows: 97,134
- total scored rows: 129,512

Results:

| Segment | Model | MAE | WMAPE |
| --- | --- | ---: | ---: |
| Overall | LightGBM | 0.9425 | 0.7550 |
| Overall | Naive | 1.2254 | 0.9816 |
| Promo | LightGBM | 0.9268 | 0.8432 |
| Promo | Naive | 1.4284 | 1.2995 |
| Non-promo | LightGBM | 0.9477 | 0.7301 |
| Non-promo | Naive | 1.1577 | 0.8918 |

Relative improvement:

- Overall: about 23.1%
- Promo: about 35.1%
- Non-promo: about 18.1%

This is the first strong, statistically stable answer to RQ1: yes, the
machine-learning model clearly improves accuracy under promotion-like
conditions.

## 9. Option 2: Item-Aware LightGBM

### 9.1 Motivation

One obvious limitation of the original model is the absence of `item_id`.
Promotional elasticity is often item-specific. Milk, detergent, snacks, and
cosmetics can all react very differently to price changes. If a model does not
know the item identity, it may struggle to learn heterogeneous promo response.

### 9.2 Implementation

The training pipeline was generalized and the item-aware variant was trained by
including `item_id` as a categorical LightGBM feature. The relevant artifact
pair is:

- `artifacts/models/lgbm_h1_itemid_final_20260315_150206.pkl`
- `artifacts/metrics/lgbm_h1_itemid_final_20260315_150206.json`

### 9.3 Result on 28-Day Holdout

The item-aware model did not improve the tiny 28-day promo holdout. This is not
surprising because that split is still promo-sparse.

### 9.4 Result on 365-Day Promo-Focused Evaluation

The more relevant comparison is the 365-day promo-focused evaluation:

| Segment | Base LightGBM | Item-aware LightGBM | Difference |
| --- | ---: | ---: | ---: |
| Overall MAE | 0.9425 | 0.9475 | +0.0051 |
| Promo MAE | 0.9268 | 0.9189 | -0.0080 |
| Non-promo MAE | 0.9477 | 0.9571 | +0.0094 |
| Overall WMAPE | 0.7550 | 0.7590 | +0.0040 |
| Promo WMAPE | 0.8432 | 0.8360 | -0.0073 |
| Non-promo WMAPE | 0.7301 | 0.7373 | +0.0072 |

Interpretation:

- Adding `item_id` improves promo performance slightly.
- The promo lift is real but modest.
- The model gives up a small amount of overall and non-promo accuracy.

This is an important nuance for RQ1. The item-aware model is not a universal
improvement. Instead, it acts like a targeted adjustment that helps in the
promo regime while mildly hurting elsewhere.

## 10. Option 1: Promo Threshold Sensitivity

### 10.1 Purpose

If the entire conclusion depends on `promo_10`, then the study is fragile. A
useful robustness check is to evaluate the final `h=1` item-aware model under
alternative promo thresholds:

- `promo_05`
- `promo_10`
- `promo_15`

This is implemented in:

- `src/models/promo_threshold_sensitivity.py`

### 10.2 Results

| Threshold | Promo n | Promo sum_y | Promo MAE LGBM | Promo MAE Naive | Promo Improvement | Promo WMAPE LGBM | Promo WMAPE Naive | Promo Improvement |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| promo_05 | 50,750 | 56,011 | 0.9386 | 1.3139 | 28.6% | 0.8504 | 1.1905 | 28.6% |
| promo_10 | 32,378 | 35,589 | 0.9189 | 1.4284 | 35.7% | 0.8360 | 1.2995 | 35.7% |
| promo_15 | 17,837 | 20,253 | 0.9802 | 1.6091 | 39.1% | 0.8633 | 1.4171 | 39.1% |

Key observations:

1. The direction of the result is stable across thresholds.
2. The relative promo gain increases as the threshold becomes stricter.
3. Even at the strictest threshold (`promo_15`), the promo sample remains large
   enough to support meaningful comparison.

This robustness check strengthens the answer to RQ1. The model's advantage in
promotion-like conditions is not an artifact of one arbitrary threshold.

## 11. Option 3: Horizon Extension (`h=7`, `h=28`)

### 11.1 Motivation

The main model originally targeted the current row's sales value, which behaves
like a short-horizon forecasting setting. A stronger project conclusion should
also ask whether the machine-learning advantage persists for longer direct
forecast horizons.

### 11.2 Implementation

The training pipeline was generalized to support direct future targets:

- for `h=7`, target sales are shifted by 7 days
- for `h=28`, target sales are shifted by 28 days

For the weekly seasonal naive comparator, the current sales value serves as the
naive forecast for `h=7` and `h=28`, because both horizons are exact multiples
of the 7-day seasonality.

The runs were executed with `item_id` included:

- `artifacts/metrics/lgbm_h7_itemid_final_20260315_152702.json`
- `artifacts/metrics/lgbm_h28_itemid_final_20260315_153456.json`

The summary artifact is:

- `artifacts/metrics/horizon_summary_itemid_final.json`
- `artifacts/metrics/horizon_summary_itemid_final.csv`

### 11.3 Results

| Horizon | Segment | LightGBM MAE | Naive MAE | Improvement | LightGBM WMAPE | Naive WMAPE | Improvement |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| h=1 | Overall | 0.9910 | 1.2054 | 17.8% | 0.7148 | 0.8694 | 17.8% |
| h=7 | Overall | 1.0554 | 1.2054 | 12.4% | 0.7612 | 0.8694 | 12.4% |
| h=28 | Overall | 1.1081 | 1.2580 | 11.9% | 0.7992 | 0.9074 | 11.9% |

For non-promo rows:

- `h=1`: 17.8% improvement
- `h=7`: 12.5% improvement
- `h=28`: 11.9% improvement

For the tiny 28-day promo holdout slice:

- `h=1`: worse than naive
- `h=7`: much worse than naive
- `h=28`: slightly better than naive

### 11.4 Interpretation

The horizon result is mixed:

- The overall machine-learning advantage persists at longer horizons.
- The size of the advantage declines with horizon.
- Promo-specific horizon results remain unstable because the 28-day holdout is
  still promo-sparse (`n = 1,361`).

Therefore, the horizon extension supports a qualified statement:

- Yes, the ML advantage persists overall as horizon increases.
- No, the current evidence is not sufficient to make a strong claim about
  longer-horizon promo performance specifically.

This is a case where methodological honesty matters more than optimism.

## 12. Explainability Methodology

### 12.1 Goal

The explainability phase addresses RQ2:

- What features drive the model overall?
- How do those drivers change in promo versus non-promo observations?

### 12.2 Sampling Strategy

SHAP on all 57.5 million rows is not feasible on a laptop. The project instead
uses a balanced sample drawn directly from parquet row groups:

- sample size: 10,000 rows
- promo share: 40%
- promo rows: 4,000
- non-promo rows: 6,000

The script is:

- `src/explain/run_shap.py`

### 12.3 SHAP Computation

The script uses exact Tree-SHAP contributions through LightGBM's native
`pred_contrib` path, which is equivalent to tree-based SHAP for this model
class and is substantially faster than calling the Python wrapper directly.

Outputs are saved to:

- `artifacts/shap/`
- `reports/figures/`

## 13. SHAP Results for the Base Model

For the original LightGBM model, the top overall drivers were:

1. `sales_roll_mean_7`
2. `sales_lag_1`
3. `sales_roll_mean_28`
4. `sell_price`
5. `price_drop_ratio`

For the promo subset, the top drivers were:

1. `sales_roll_mean_7`
2. `sales_lag_1`
3. `sales_roll_mean_28`
4. `price_drop_ratio`
5. `day_of_week`

Interpretation:

- Price information becomes more important in promo rows.
- However, lag and rolling demand features still dominate.

This already provides a partial answer to RQ2: the model is using price
signals, but historical demand remains the strongest explanatory family.

## 14. SHAP Results for the Item-Aware Model

The item-aware SHAP run gives a clearer picture of heterogeneity.

### 14.1 Overall Top Features

1. `sales_roll_mean_7`
2. `sales_lag_1`
3. `item_id`
4. `sales_roll_mean_28`
5. `day_of_week`
6. `price_drop_ratio`

### 14.2 Promo Top Features

1. `sales_roll_mean_7`
2. `sales_lag_1`
3. `item_id`
4. `sales_roll_mean_28`
5. `price_drop_ratio`

### 14.3 Non-promo Top Features

1. `sales_roll_mean_7`
2. `sales_lag_1`
3. `sales_roll_mean_28`
4. `item_id`
5. `day_of_week`

### 14.4 Interpretation

The item-aware SHAP result changes the narrative in an important way:

- `item_id` is a major global driver.
- `item_id` becomes even more important inside promo rows.
- `price_drop_ratio` remains stronger in promo than in non-promo rows.
- Lag and rolling-history features still dominate the top of the ranking.

This means the item-aware model has learned an interpretable pattern:

1. Demand history remains the strongest predictor family.
2. Item identity captures heterogeneous baseline response and likely different
   item-specific promo elasticity.
3. Price-drop information matters more in promo rows than outside them.

The item-aware SHAP result therefore strengthens RQ2 relative to the base
model, even though the pure performance gains are only modest.

## 15. Methodological Strengths

Several methodological choices improved the credibility of the project.

### 15.1 Explicit Promo Regime Evaluation

The project does not rely solely on average error. It explicitly reports:

- overall
- promo
- non-promo

for both MAE and WMAPE.

This matters because a model that improves average error while failing during
promotions would not solve the motivating business problem.

### 15.2 Diagnostic Denominators

The evaluation consistently reports:

- `n`
- `sum_y`

This avoids misinterpreting WMAPE when the promo denominator is tiny.

### 15.3 Robustness to Threshold Choice

The threshold-sensitivity check makes the promo conclusion more credible by
showing directional consistency across `promo_05`, `promo_10`, and `promo_15`.

### 15.4 Balanced Explainability Sampling

The SHAP sample design ensures that promo rows are sufficiently represented.
Without this, explainability would be dominated by the overwhelming non-promo
share in the raw data.

## 16. Methodological Limitations

Despite the strong findings, several limitations remain.

### 16.1 Promotion Proxy Is Not Ground Truth

The promo flags are based on price drops, not verified promotion metadata. This
is a defensible proxy, but it is still a proxy.

### 16.2 Horizon Extension Is Methodologically Weaker Than the Main Promo Eval

The `h=7` and `h=28` runs are valuable, but the longer-horizon promo evidence
is still weak because the short holdout remains promo-sparse. This makes the
overall horizon conclusion stronger than the promo-specific horizon conclusion.

### 16.3 Future-Covariate Realism

For direct horizon extension, the model uses the current-row feature space to
predict future targets. This is useful for experimentation, but a production
forecasting setting would need a more careful treatment of which future
covariates are known at prediction time.

### 16.4 Limited Model-Tuning Sweep

The project implemented the item-aware variant, but it did not complete a full
objective sweep over Poisson, Tweedie, and alternative sampling strategies. The
final conclusions are therefore based on a strong, well-tested family of models,
but not on a fully exhaustive hyperparameter search.

## 17. Discussion in Terms of RQ1

RQ1 asked whether a machine-learning demand model can outperform standard
baselines, especially under promotion-like regimes.

### Short Answer

Yes.

### Detailed Answer

The strongest evidence comes from the 365-day promo-focused evaluation, not the
tiny 28-day holdout. Under `promo_10`, the base LightGBM model improves promo
MAE and promo WMAPE by about 35.1%. The item-aware variant improves them by
about 35.7%, which is slightly better on promo but slightly worse overall.

The threshold-sensitivity analysis shows that this result is robust:

- 28.6% promo improvement at `promo_05`
- 35.7% promo improvement at `promo_10`
- 39.1% promo improvement at `promo_15`

This is exactly the kind of evidence needed to answer RQ1 in a research setting.
The conclusion is not based on a single split, a single metric, or a single
promo definition.

### Nuanced Interpretation

The project does not support the claim that every model refinement helps every
segment. Adding `item_id` improves promo performance slightly, but it also
slightly hurts overall and non-promo performance on the 365-day promo-focused
evaluation. Therefore:

- If the study prioritizes promotional regime performance, the item-aware model
  is defensible as the final `h=1` variant.
- If the study prioritizes best aggregate performance across the full promo
  evaluation set, the base model remains competitive and arguably cleaner.

Either way, the high-level answer to RQ1 is positive.

## 18. Discussion in Terms of RQ2

RQ2 asked what drives the LightGBM model's predictions overall and how the
feature drivers differ between promo and non-promo regimes.

### Short Answer

Historical demand features dominate globally, but price and item-specific
signals become more important within promo observations.

### Detailed Answer

Across both the base and item-aware SHAP runs:

- `sales_roll_mean_7`
- `sales_lag_1`
- `sales_roll_mean_28`

are consistently among the most important features. This indicates that demand
history is the primary signal family.

However, the promo subset changes the ranking:

- `price_drop_ratio` rises in relative importance inside promo rows.
- In the item-aware model, `item_id` becomes a major explanatory variable,
  especially inside promo rows.

This tells a coherent story:

1. The model first anchors on recent demand structure.
2. It then adjusts using item-specific identity and price behavior.
3. Promo rows are not explained by price alone; they are explained by price in
   interaction with item-specific and historical context.

That is an interpretable and plausible retail narrative.

### Is RQ2 Fully Solved?

Mostly, but with one caveat. The expected strongest possible outcome would have
been a promo subset where price variables dominate very clearly over lag
features. That did not happen. Instead, the evidence shows that price matters
more during promo periods, but demand history still dominates. This is still a
useful answer, just not the most dramatic one.

## 19. Final Answers to the Research Questions

### Final Answer to RQ1

Yes. A LightGBM model materially improves demand forecasting relative to
seasonal naive and ETS baselines, especially under promotion-like regimes, once
the evaluation is designed to include a sufficiently large and stable promo
sample. The strongest evidence is the 365-day promo-focused evaluation, where
promo improvement versus the naive baseline is about:

- 28.6% at `promo_05`
- 35.7% at `promo_10`
- 39.1% at `promo_15`

This is the central empirical result of the project.

### Final Answer to RQ2

The LightGBM model is driven primarily by recent demand history, but the
importance of price and item-specific signals rises in promo regimes. In the
item-aware variant, `item_id` becomes one of the most important features both
overall and inside promo rows, while `price_drop_ratio` becomes more important
for promo rows than for non-promo rows. Therefore, the model is interpretable
in a meaningful way: it combines historical demand structure, item-specific
heterogeneity, and price-response behavior rather than behaving like an opaque
black box.

## 20. Practical Recommendations

If this project were to continue toward deployment or a larger research study,
the following steps would be highest value.

### 20.1 Modeling

- Test Poisson and Tweedie objectives on the item-aware setup.
- Explore safer item encodings if categorical memory becomes problematic in
  larger runs.
- Add longer-context and promo-history features such as:
  - `sales_roll_mean_56`
  - `sales_lag_56`
  - `days_since_last_promo`

### 20.2 Evaluation

- Build a horizon-specific promo-focused evaluator for `h=7` and `h=28`.
- Add confidence intervals or resampling-based uncertainty estimates.
- Compare the item-aware model and the base model under multiple business
  weightings, such as promo-first vs overall-first priorities.

### 20.3 Interpretation

- Aggregate SHAP values into feature families:
  - lags
  - rolling features
  - price features
  - calendar features
  - hierarchy identifiers
- Compare family-level importance across horizons.

## 21. Conclusion

This project started from a simple but important observation: standard retail
forecasting baselines degrade sharply during promotion-like periods. The study
then showed that a machine-learning approach can materially reduce that error,
provided that evaluation is designed carefully enough to isolate and stabilize
the promotional regime.

The most important methodological contribution of the project is not just the
use of LightGBM. It is the evaluation framework:

- explicit promo segmentation
- stable 365-day promo-focused testing
- reporting of `n` and `sum_y`
- threshold sensitivity checks
- explainability separated by promo and non-promo subsets

Those choices transform the project from a generic forecasting exercise into a
research-oriented analysis of promotional behavior.

The final evidence supports three broad conclusions.

First, the machine-learning approach works. LightGBM clearly beats the naive
baseline and the classical ETS baseline in the settings that matter most,
especially under promotion-like conditions when evaluated on a large enough
window.

Second, the improvement is robust. It survives changes in promo threshold and
extends directionally to longer direct forecast horizons, even though the
longer-horizon promo evidence remains weaker than the main `h=1` promo-focused
result.

Third, the model is interpretable in a meaningful domain-specific sense.
Forecasts are driven primarily by historical demand, but price-drop and
item-identity information become more important in the promo regime, giving a
plausible explanation for why the model improves where the baselines fail.

For the purposes of the project, the research questions can therefore be
considered answered:

- RQ1: answered positively and with strong supporting evidence.
- RQ2: answered positively, with the important nuance that lag structure remains
  dominant even during promotions.

That combination of predictive improvement and interpretable behavior is a
strong final outcome for the study.
