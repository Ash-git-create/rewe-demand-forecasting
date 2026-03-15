import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from src.models.promo_eval_window import (
    DEFAULT_EVAL_DAYS,
    DEFAULT_MAX_NONPROMO,
    DEFAULT_NONPROMO_MULTIPLIER,
    LGBM_PRED_COL,
    NAIVE_PRED_COL,
    NAIVE_SOURCE_COL,
    allocate_nonpromo_counts,
    build_eval_set,
    default_save_json_path,
    ensure_lightgbm_available,
    evaluate_predictions,
    get_parquet_file,
    latest_lgbm_metrics_path,
    load_model_metadata,
    model_path_for_metrics,
    parquet_max_date,
    print_results_table,
    window_counts_by_row_group,
)
from src.utils.paths import METRICS_DIR


DEFAULT_PROMO_COLS = ("promo_05", "promo_10", "promo_15")


def pct_improvement(lgbm_value, naive_value):
    if lgbm_value is None or naive_value in (None, 0):
        return None
    return float((naive_value - lgbm_value) / naive_value * 100.0)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run promo-threshold sensitivity checks for a trained LightGBM model."
    )
    parser.add_argument("--eval-days", type=int, default=DEFAULT_EVAL_DAYS)
    parser.add_argument(
        "--promo-cols",
        nargs="+",
        default=list(DEFAULT_PROMO_COLS),
        help="Promo flag columns to evaluate.",
    )
    parser.add_argument("--nonpromo-multiplier", type=float, default=DEFAULT_NONPROMO_MULTIPLIER)
    parser.add_argument("--max-nonpromo", type=int, default=DEFAULT_MAX_NONPROMO)
    parser.add_argument("--metrics-path", type=Path, default=None)
    parser.add_argument("--model-path", type=Path, default=None)
    parser.add_argument("--save-json", type=Path, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    metrics_path = args.metrics_path or latest_lgbm_metrics_path()
    model_path = args.model_path or model_path_for_metrics(metrics_path)
    save_json = args.save_json or (METRICS_DIR / f"promo_threshold_sensitivity_{metrics_path.stem}.json")

    ensure_lightgbm_available()
    metrics_payload, feature_cols, categorical_cols = load_model_metadata(metrics_path)
    horizon = int(metrics_payload.get("horizon", 1))
    if horizon != 1:
        raise SystemExit(
            "promo_threshold_sensitivity.py currently supports h=1 models only. "
            "Use it on a current-row sales model such as the base or item-aware h=1 run."
        )

    feature_path, parquet_file = get_parquet_file()
    available_columns = set(parquet_file.schema.names)
    model = joblib.load(model_path)

    max_date = parquet_max_date(parquet_file)
    start_date = max_date - pd.Timedelta(days=args.eval_days)

    summary = {
        "eval_days": args.eval_days,
        "metrics_path": str(metrics_path),
        "model_path": str(model_path),
        "feature_table_path": str(feature_path),
        "start_date": str(start_date.date()),
        "max_date": str(max_date.date()),
        "thresholds": {},
    }

    for promo_col in args.promo_cols:
        required_columns = ["date", "sales", promo_col, NAIVE_SOURCE_COL] + feature_cols
        required_columns = list(dict.fromkeys(required_columns))
        missing_columns = [col for col in required_columns if col not in available_columns]
        if missing_columns:
            raise ValueError(f"Feature table is missing required columns for {promo_col}: {missing_columns}")

        print()
        print(f"=== Threshold sensitivity for {promo_col} ===")

        row_group_counts, total_promo, total_nonpromo = window_counts_by_row_group(
            parquet_file,
            start_date=start_date,
            promo_col=promo_col,
        )
        sampled_nonpromo = min(
            total_nonpromo,
            int(total_promo * args.nonpromo_multiplier),
            args.max_nonpromo,
        )
        nonpromo_allocations = allocate_nonpromo_counts(
            [counts["nonpromo"] for counts in row_group_counts],
            sampled_nonpromo,
        )

        eval_set = build_eval_set(
            parquet_file=parquet_file,
            columns=required_columns,
            start_date=start_date,
            promo_col=promo_col,
            nonpromo_allocations=nonpromo_allocations,
            seed=42,
        )

        for col in categorical_cols:
            if col in eval_set.columns:
                eval_set[col] = eval_set[col].astype("category")

        eval_set[NAIVE_PRED_COL] = eval_set[NAIVE_SOURCE_COL]
        eval_set[LGBM_PRED_COL] = model.predict(eval_set[feature_cols])

        common_mask = eval_set[NAIVE_PRED_COL].notna() & eval_set[LGBM_PRED_COL].notna()
        scored_eval = eval_set.loc[common_mask, ["sales", promo_col, NAIVE_PRED_COL, LGBM_PRED_COL]].copy()

        results = {
            "lgbm": evaluate_predictions(scored_eval, pred_col=LGBM_PRED_COL, promo_col=promo_col),
            "naive": evaluate_predictions(scored_eval, pred_col=NAIVE_PRED_COL, promo_col=promo_col),
        }
        print_results_table(results)

        improvements = {}
        for segment in ("overall", "promo", "non_promo"):
            improvements[segment] = {
                "MAE_pct": pct_improvement(
                    results["lgbm"][segment]["MAE"],
                    results["naive"][segment]["MAE"],
                ),
                "WMAPE_pct": pct_improvement(
                    results["lgbm"][segment]["WMAPE"],
                    results["naive"][segment]["WMAPE"],
                ),
            }

        threshold_payload = {
            "promo_col": promo_col,
            "window_counts": {
                "promo": int(total_promo),
                "non_promo": int(total_nonpromo),
            },
            "sampled_nonpromo": int(sampled_nonpromo),
            "scored_rows": int(len(scored_eval)),
            "results": results,
            "improvement_pct_vs_naive": improvements,
        }
        summary["thresholds"][promo_col] = threshold_payload

        individual_path = default_save_json_path(
            eval_days=args.eval_days,
            promo_col=promo_col,
            metrics_path=metrics_path,
        )
        with open(individual_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "eval_days": args.eval_days,
                    "promo_col": promo_col,
                    "window_counts": threshold_payload["window_counts"],
                    "sampled_nonpromo": threshold_payload["sampled_nonpromo"],
                    "feature_table_path": str(feature_path),
                    "lgbm_metrics_path": str(metrics_path),
                    "lgbm_model_path": str(model_path),
                    "start_date": str(start_date.date()),
                    "max_date": str(max_date.date()),
                    "results": results,
                    "improvement_pct_vs_naive": improvements,
                },
                f,
                indent=2,
            )
        print(f"Saved {promo_col} evaluation to {individual_path}")

    with open(save_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print()
    print(f"Saved threshold sensitivity summary to {save_json}")


if __name__ == "__main__":
    main()
