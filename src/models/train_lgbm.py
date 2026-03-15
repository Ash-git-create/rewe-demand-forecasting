import argparse
import json
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.utils.paths import FEATURES_DIR, METRICS_DIR, MODELS_DIR


SEED = 42
np.random.seed(SEED)
DEFAULT_PROMO_COL = "promo_10"
DEFAULT_TEST_DAYS = 28
DEFAULT_MAX_TRAIN_ROWS = 2_000_000
DEFAULT_NONPROMO_RATIO = 3.0
DEFAULT_MAX_TEST_NONPROMO_ROWS = 2_000_000


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def wmape(y_true, y_pred):
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def evaluate_split(df, y_col="target_sales", pred_col="y_hat", promo_col="eval_promo"):
    mask = df[pred_col].notna()

    overall = {
        "MAE": mae(df.loc[mask, y_col].values, df.loc[mask, pred_col].values),
        "WMAPE": wmape(df.loc[mask, y_col].values, df.loc[mask, pred_col].values),
        "n": int(mask.sum()),
        "sum_y": float(df.loc[mask, y_col].sum()),
    }

    promo_mask = mask & df[promo_col]
    nonpromo_mask = mask & (~df[promo_col])

    promo = (
        {
            "MAE": mae(df.loc[promo_mask, y_col].values, df.loc[promo_mask, pred_col].values),
            "WMAPE": wmape(df.loc[promo_mask, y_col].values, df.loc[promo_mask, pred_col].values),
            "n": int(promo_mask.sum()),
            "sum_y": float(df.loc[promo_mask, y_col].sum()),
        }
        if promo_mask.sum() > 0
        else {"MAE": None, "WMAPE": None, "n": 0, "sum_y": 0.0}
    )

    nonpromo = (
        {
            "MAE": mae(df.loc[nonpromo_mask, y_col].values, df.loc[nonpromo_mask, pred_col].values),
            "WMAPE": wmape(df.loc[nonpromo_mask, y_col].values, df.loc[nonpromo_mask, pred_col].values),
            "n": int(nonpromo_mask.sum()),
            "sum_y": float(df.loc[nonpromo_mask, y_col].sum()),
        }
        if nonpromo_mask.sum() > 0
        else {"MAE": None, "WMAPE": None, "n": 0, "sum_y": 0.0}
    )

    return {"overall": overall, "promo": promo, "non_promo": nonpromo}


def get_feature_parquet_columns(feature_promo_col):
    path = FEATURES_DIR / "ml_features.parquet"
    schema_cols = pq.ParquetFile(path).schema.names
    lag_cols = [c for c in schema_cols if c.startswith("sales_lag_") or c.startswith("sales_roll_")]

    base_cols = [
        "date",
        "sales",
        feature_promo_col,
        "sell_price",
        "ref_price",
        "price_drop_ratio",
        "day_of_week",
        "is_weekend",
        "week_of_year",
        "store_id",
        "dept_id",
        "cat_id",
        "state_id",
        "item_id",
    ]

    return [c for c in dict.fromkeys(base_cols + lag_cols) if c in schema_cols]


def load_feature_table(feature_promo_col):
    path = FEATURES_DIR / "ml_features.parquet"
    columns = get_feature_parquet_columns(feature_promo_col)
    table = pq.read_table(path, columns=columns)
    df = table.to_pandas(strings_to_categorical=True)
    df["date"] = pd.to_datetime(df["date"])
    return df


def get_cutoff_date(df, test_days):
    max_date = df["date"].max()
    return max_date - pd.Timedelta(days=test_days)


def prepare_target_frame(df, horizon, feature_promo_col):
    if horizon == 1:
        df["target_sales"] = df["sales"]
        df["eval_promo"] = df[feature_promo_col].fillna(False).astype(bool)
        naive_source = "sales_lag_7"
        target_mode = "current_row_sales"
        eval_date_col = "date"
    else:
        group_keys = ["item_id", "store_id"]
        grouped = df.groupby(group_keys, observed=False)
        df["target_sales"] = grouped["sales"].shift(-horizon)
        future_promo = grouped[feature_promo_col].shift(-horizon)
        df["eval_promo"] = future_promo.eq(True)
        df["target_date"] = df["date"] + pd.Timedelta(days=horizon)

        if horizon % 7 != 0:
            raise ValueError(
                "Seasonal naive comparison is only implemented for horizons that are multiples of 7 "
                "when using direct future targets."
            )

        naive_source = "sales"
        target_mode = "future_sales_shift"
        eval_date_col = "target_date"

    return df, target_mode, naive_source, eval_date_col


def make_samples_time_based(
    df,
    cutoff,
    promo_col="eval_promo",
    date_col="date",
    max_train_rows=DEFAULT_MAX_TRAIN_ROWS,
    nonpromo_ratio=DEFAULT_NONPROMO_RATIO,
    max_test_nonpromo_rows=DEFAULT_MAX_TEST_NONPROMO_ROWS,
    seed=SEED,
):
    promo_mask = df[promo_col].fillna(False).astype(bool)
    valid_target_mask = df["target_sales"].notna()
    is_train = valid_target_mask & (df[date_col] <= cutoff)
    is_test = valid_target_mask & (~is_train)

    train_promo = df[is_train & promo_mask]
    train_nonpromo = df[is_train & (~promo_mask)]

    if len(train_promo) == 0:
        n = min(max_train_rows, int(is_train.sum()))
        train_s = df[is_train].sample(n=n, random_state=seed)
    else:
        if len(train_promo) > max_train_rows:
            train_s = train_promo.sample(n=max_train_rows, random_state=seed)
        else:
            remaining = max_train_rows - len(train_promo)
            desired_nonpromo = int(len(train_promo) * nonpromo_ratio)
            n_nonpromo = min(remaining, desired_nonpromo, len(train_nonpromo))
            nonpromo_s = (
                train_nonpromo.sample(n=n_nonpromo, random_state=seed)
                if n_nonpromo > 0
                else train_nonpromo.head(0)
            )
            train_s = pd.concat([train_promo, nonpromo_s], axis=0).sample(frac=1.0, random_state=seed)

    test_promo = df[is_test & promo_mask]
    test_nonpromo = df[is_test & (~promo_mask)]

    if len(test_nonpromo) > max_test_nonpromo_rows:
        test_nonpromo = test_nonpromo.sample(n=max_test_nonpromo_rows, random_state=seed)

    test_s = pd.concat([test_promo, test_nonpromo], axis=0)

    return train_s, test_s


def build_feature_columns(df, include_item_id, feature_promo_col):
    drop_cols = {"sales", "date", "target_sales", "eval_promo", "target_date"}
    feature_cols = [c for c in df.columns if c not in drop_cols]

    if "item_id" in feature_cols and not include_item_id:
        feature_cols.remove("item_id")

    # Keep only the intended promo feature as a model input.
    promo_feature_cols = [c for c in feature_cols if c.startswith("promo_")]
    for col in promo_feature_cols:
        if col != feature_promo_col:
            feature_cols.remove(col)

    return feature_cols


def prepare_categorical_columns(train_s, test_s, feature_cols, include_item_id):
    categorical_candidates = ["store_id", "dept_id", "cat_id", "state_id"]
    if include_item_id:
        categorical_candidates.append("item_id")

    categorical_cols = []
    for col in categorical_candidates:
        if col in feature_cols:
            train_s[col] = train_s[col].astype("category")
            test_s[col] = test_s[col].astype("category")
            categorical_cols.append(col)

    return categorical_cols


def train_lightgbm(X_train, y_train, categorical_cols, objective):
    import lightgbm as lgb

    params = {
        "n_estimators": 2000,
        "learning_rate": 0.05,
        "num_leaves": 128,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "reg_alpha": 0.0,
        "reg_lambda": 0.0,
        "random_state": SEED,
        "n_jobs": -1,
        "objective": objective,
    }

    if objective == "tweedie":
        params["tweedie_variance_power"] = 1.2

    model = lgb.LGBMRegressor(**params)
    model.fit(X_train, y_train, categorical_feature=categorical_cols)
    return model


def artifact_prefix(horizon, include_item_id, objective, feature_promo_col, tag):
    if (
        horizon == 1
        and not include_item_id
        and objective == "regression"
        and feature_promo_col == DEFAULT_PROMO_COL
        and not tag
    ):
        return "lgbm_stratified"

    parts = ["lgbm", f"h{horizon}"]
    if include_item_id:
        parts.append("itemid")
    if objective != "regression":
        parts.append(objective)
    if feature_promo_col != DEFAULT_PROMO_COL:
        parts.append(feature_promo_col)
    if tag:
        parts.append(tag)
    return "_".join(parts)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train LightGBM on the retail feature table with configurable horizon and feature variants."
    )
    parser.add_argument("--horizon", type=int, default=1, help="Forecast horizon in days. Use 1, 7, or 28.")
    parser.add_argument(
        "--feature-promo-col",
        type=str,
        default=DEFAULT_PROMO_COL,
        help="Promo feature column included in the model.",
    )
    parser.add_argument(
        "--include-item-id",
        action="store_true",
        help="Include item_id as a categorical LightGBM feature.",
    )
    parser.add_argument(
        "--objective",
        type=str,
        default="regression",
        choices=["regression", "poisson", "tweedie"],
        help="LightGBM training objective.",
    )
    parser.add_argument("--test-days", type=int, default=DEFAULT_TEST_DAYS)
    parser.add_argument("--max-train-rows", type=int, default=DEFAULT_MAX_TRAIN_ROWS)
    parser.add_argument("--nonpromo-ratio", type=float, default=DEFAULT_NONPROMO_RATIO)
    parser.add_argument("--max-test-nonpromo-rows", type=int, default=DEFAULT_MAX_TEST_NONPROMO_ROWS)
    parser.add_argument("--tag", type=str, default="", help="Optional suffix for experiment artifact names.")
    return parser.parse_args()


def main():
    args = parse_args()

    print("Loading reduced feature table...")
    df = load_feature_table(feature_promo_col=args.feature_promo_col)
    print(f"Loaded rows/cols: {df.shape}")

    print(f"Preparing target for horizon h={args.horizon}...")
    df, target_mode, naive_source, eval_date_col = prepare_target_frame(
        df,
        horizon=args.horizon,
        feature_promo_col=args.feature_promo_col,
    )
    print(f"Prepared rows/cols: {df.shape}")
    print(f"Target mode: {target_mode}")

    cutoff = get_cutoff_date(df, test_days=args.test_days)
    print(f"Cutoff date on {eval_date_col}: {cutoff.date()}")

    print("Building stratified train/test samples...")
    train_s, test_s = make_samples_time_based(
        df,
        cutoff=cutoff,
        promo_col="eval_promo",
        date_col=eval_date_col,
        max_train_rows=args.max_train_rows,
        nonpromo_ratio=args.nonpromo_ratio,
        max_test_nonpromo_rows=args.max_test_nonpromo_rows,
        seed=SEED,
    )
    print(f"Train sample rows: {len(train_s):,} | promo share: {train_s['eval_promo'].mean():.3f}")
    print(f"Test sample rows:  {len(test_s):,} | promo share: {test_s['eval_promo'].mean():.3f}")

    feature_cols = build_feature_columns(
        df,
        include_item_id=args.include_item_id,
        feature_promo_col=args.feature_promo_col,
    )

    categorical_cols = prepare_categorical_columns(
        train_s=train_s,
        test_s=test_s,
        feature_cols=feature_cols,
        include_item_id=args.include_item_id,
    )

    X_train = train_s[feature_cols]
    y_train = train_s["target_sales"].values
    X_test = test_s[feature_cols]

    print(f"Training with {len(feature_cols)} features")
    print(f"Categorical columns: {categorical_cols}")
    print(f"Objective: {args.objective}")
    model = train_lightgbm(
        X_train,
        y_train,
        categorical_cols=categorical_cols,
        objective=args.objective,
    )

    print("Scoring sampled test set...")
    test_s = test_s.copy()
    test_s["y_hat"] = model.predict(X_test)
    test_s["y_hat_naive"] = test_s[naive_source]

    common_mask = test_s["y_hat"].notna() & test_s["y_hat_naive"].notna()
    scored_test = test_s.loc[common_mask].copy()

    lgbm_results = evaluate_split(scored_test, y_col="target_sales", pred_col="y_hat", promo_col="eval_promo")
    naive_results = evaluate_split(
        scored_test,
        y_col="target_sales",
        pred_col="y_hat_naive",
        promo_col="eval_promo",
    )

    print("LightGBM results:")
    print(json.dumps(lgbm_results, indent=2))
    print("Seasonal naive results:")
    print(json.dumps(naive_results, indent=2))

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = artifact_prefix(
        horizon=args.horizon,
        include_item_id=args.include_item_id,
        objective=args.objective,
        feature_promo_col=args.feature_promo_col,
        tag=args.tag,
    )

    metrics_path = METRICS_DIR / f"{prefix}_{ts}.json"
    model_path = MODELS_DIR / f"{prefix}_{ts}.pkl"

    payload = {
        "horizon": args.horizon,
        "feature_promo_col": args.feature_promo_col,
        "eval_promo_col": "eval_promo",
        "eval_date_col": eval_date_col,
        "target_mode": target_mode,
        "target_col": "target_sales",
        "naive_pred_source": naive_source,
        "objective": args.objective,
        "include_item_id": args.include_item_id,
        "cutoff": str(cutoff.date()),
        "train_rows": int(len(train_s)),
        "test_rows": int(len(test_s)),
        "scored_test_rows": int(len(scored_test)),
        "results": lgbm_results,
        "naive_results": naive_results,
        "feature_cols": feature_cols,
        "categorical_cols": categorical_cols,
    }

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Saved metrics: {metrics_path}")

    joblib.dump(model, model_path)
    print(f"Saved model: {model_path}")


if __name__ == "__main__":
    main()
