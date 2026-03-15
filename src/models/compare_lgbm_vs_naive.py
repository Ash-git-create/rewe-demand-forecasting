import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.utils.paths import INTERIM_DIR
from src.utils.paths import METRICS_DIR


DEFAULT_HORIZON = 1
DEFAULT_SEASONALITY = 7
SEGMENTS = ("overall", "promo", "non_promo")
METRICS = ("MAE", "WMAPE")


def latest_lgbm_metrics_path():
    candidates = sorted(METRICS_DIR.glob("lgbm_stratified_*.json"))
    if not candidates:
        raise FileNotFoundError(
            f"No LightGBM metrics found in {METRICS_DIR}. "
            "Run `python -m src.models.train_lgbm` first."
        )
    return candidates[-1]


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def get_lgbm_results(payload):
    results = payload.get("results")
    if not isinstance(results, dict):
        raise ValueError("LightGBM metrics file is missing a `results` object.")
    return results


def load_sales_data():
    path = INTERIM_DIR / "sales_with_promo.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing sales data at {path}. "
            "Run the data preparation pipeline first."
        )

    df = pd.read_parquet(
        path,
        columns=["item_id", "store_id", "date", "sales", "promo_10"],
    )
    df["date"] = pd.to_datetime(df["date"])
    return df


def seasonal_naive_forecast(df, horizon, seasonality=DEFAULT_SEASONALITY):
    target_col = f"y_hat_naive_h{horizon}"
    df = df.sort_values(["item_id", "store_id", "date"]).copy()
    df[target_col] = (
        df.groupby(["item_id", "store_id"])["sales"]
        .shift(seasonality + horizon - 1)
    )
    return df, target_col


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def wmape(y_true, y_pred):
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def evaluate_split(df, y_col="sales", pred_col="y_hat", promo_col="promo_10"):
    mask = df[pred_col].notna()

    overall = {
        "MAE": mae(df.loc[mask, y_col].values, df.loc[mask, pred_col].values),
        "WMAPE": wmape(df.loc[mask, y_col].values, df.loc[mask, pred_col].values),
        "n": int(mask.sum()),
    }

    promo_mask = mask & df[promo_col]
    nonpromo_mask = mask & (~df[promo_col])

    promo = (
        {
            "MAE": mae(df.loc[promo_mask, y_col].values, df.loc[promo_mask, pred_col].values),
            "WMAPE": wmape(df.loc[promo_mask, y_col].values, df.loc[promo_mask, pred_col].values),
            "n": int(promo_mask.sum()),
        }
        if promo_mask.sum() > 0
        else {"MAE": None, "WMAPE": None, "n": 0}
    )

    non_promo = (
        {
            "MAE": mae(df.loc[nonpromo_mask, y_col].values, df.loc[nonpromo_mask, pred_col].values),
            "WMAPE": wmape(df.loc[nonpromo_mask, y_col].values, df.loc[nonpromo_mask, pred_col].values),
            "n": int(nonpromo_mask.sum()),
        }
        if nonpromo_mask.sum() > 0
        else {"MAE": None, "WMAPE": None, "n": 0}
    )

    return {"overall": overall, "promo": promo, "non_promo": non_promo}


def compute_naive_holdout_results(cutoff, horizon):
    df = load_sales_data()
    df, pred_col = seasonal_naive_forecast(df, horizon=horizon)
    holdout = df[df["date"] > cutoff].copy()
    return evaluate_split(holdout, y_col="sales", pred_col=pred_col, promo_col="promo_10")


def fmt(value, digits=4):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def format_diff(lgbm_value, naive_value):
    if lgbm_value is None or naive_value is None:
        return "n/a"

    diff = naive_value - lgbm_value
    sign = "+" if diff >= 0 else "-"
    return f"{sign}{abs(diff):.4f}"


def build_comparison(lgbm_results, naive_results):
    comparison = {}

    for segment in SEGMENTS:
        lgbm_segment = lgbm_results.get(segment, {})
        naive_segment = naive_results.get(segment, {})
        comparison[segment] = {}

        for metric in METRICS:
            lgbm_value = lgbm_segment.get(metric)
            naive_value = naive_segment.get(metric)
            comparison[segment][metric] = {
                "lgbm": lgbm_value,
                "naive": naive_value,
                "improvement_vs_naive": (
                    None if lgbm_value is None or naive_value is None
                    else naive_value - lgbm_value
                ),
            }

    return comparison


def print_summary(comparison, lgbm_path, naive_path, horizon, lgbm_meta):
    cutoff = lgbm_meta.get("cutoff", "unknown")
    train_rows = lgbm_meta.get("train_rows", "unknown")
    test_rows = lgbm_meta.get("test_rows", "unknown")

    print("Comparing LightGBM vs seasonal naive baseline on the same holdout")
    print(f"LGBM metrics:  {lgbm_path}")
    print(f"Naive source:  {naive_path}")
    print(f"Naive horizon: h={horizon}")
    print(f"LGBM cutoff:   {cutoff}")
    print(f"Rows:          train={train_rows} test={test_rows}")
    print()
    print(
        f"{'segment':<12}"
        f"{'metric':<8}"
        f"{'lgbm':>10}"
        f"{'naive':>10}"
        f"{'naive-lgbm':>12}"
    )
    print("-" * 50)

    for segment in SEGMENTS:
        for metric in METRICS:
            values = comparison[segment][metric]
            print(
                f"{segment:<12}"
                f"{metric:<8}"
                f"{fmt(values['lgbm']):>10}"
                f"{fmt(values['naive']):>10}"
                f"{format_diff(values['lgbm'], values['naive']):>12}"
            )


def save_comparison(path, payload):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare the latest LightGBM metrics against a seasonal naive baseline on the same holdout."
    )
    parser.add_argument(
        "--lgbm-metrics",
        type=Path,
        default=None,
        help="Path to a LightGBM metrics JSON file. Defaults to the latest lgbm_stratified_*.json file.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=DEFAULT_HORIZON,
        help="Naive baseline horizon to compare against. Default: 1.",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=METRICS_DIR / "lgbm_vs_naive_comparison.json",
        help="Where to save the comparison JSON output.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    lgbm_path = args.lgbm_metrics or latest_lgbm_metrics_path()

    lgbm_payload = load_json(lgbm_path)
    lgbm_results = get_lgbm_results(lgbm_payload)
    cutoff = pd.to_datetime(lgbm_payload["cutoff"])
    naive_results = compute_naive_holdout_results(cutoff=cutoff, horizon=args.horizon)
    naive_path = INTERIM_DIR / "sales_with_promo.parquet"

    comparison = build_comparison(lgbm_results, naive_results)
    print_summary(
        comparison,
        lgbm_path=lgbm_path,
        naive_path=naive_path,
        horizon=args.horizon,
        lgbm_meta=lgbm_payload,
    )

    output_payload = {
        "lgbm_metrics_path": str(lgbm_path),
        "naive_metrics_path": str(naive_path),
        "naive_horizon": args.horizon,
        "cutoff": str(cutoff.date()),
        "naive_results": naive_results,
        "comparison": comparison,
    }
    save_comparison(args.save_json, output_payload)
    print()
    print(f"Saved comparison JSON to {args.save_json}")


if __name__ == "__main__":
    main()
