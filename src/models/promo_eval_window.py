import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.utils.paths import FEATURES_DIR, METRICS_DIR, MODELS_DIR


SEED = 42
DEFAULT_EVAL_DAYS = 365
DEFAULT_PROMO_COL = "promo_10"
DEFAULT_NONPROMO_MULTIPLIER = 3.0
DEFAULT_MAX_NONPROMO = 2_000_000
NAIVE_PRED_COL = "y_hat_naive"
LGBM_PRED_COL = "y_hat_lgbm"
NAIVE_SOURCE_COL = "sales_lag_7"


def latest_lgbm_metrics_path():
    candidates = sorted(METRICS_DIR.glob("lgbm_stratified_*.json"))
    if not candidates:
        raise FileNotFoundError(
            f"No LightGBM metrics found in {METRICS_DIR}. "
            "Run `python -m src.models.train_lgbm` first."
        )
    return candidates[-1]


def model_path_for_metrics(metrics_path):
    candidate = MODELS_DIR / f"{metrics_path.stem}.pkl"
    if not candidate.exists():
        raise FileNotFoundError(
            f"Could not find model matching metrics file {metrics_path}. "
            f"Expected {candidate}."
        )
    return candidate


def default_save_json_path(eval_days, promo_col, metrics_path):
    if promo_col == DEFAULT_PROMO_COL and metrics_path.stem.startswith("lgbm_stratified_"):
        return METRICS_DIR / f"promo_eval_{eval_days}d.json"
    return METRICS_DIR / f"promo_eval_{eval_days}d_{promo_col}_{metrics_path.stem}.json"


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model_metadata(metrics_path):
    payload = load_json(metrics_path)
    feature_cols = payload.get("feature_cols")
    categorical_cols = payload.get("categorical_cols", [])

    if not isinstance(feature_cols, list) or not feature_cols:
        raise ValueError(f"Metrics file {metrics_path} is missing `feature_cols`.")

    if not isinstance(categorical_cols, list):
        raise ValueError(f"Metrics file {metrics_path} has invalid `categorical_cols`.")

    return payload, feature_cols, categorical_cols


def ensure_lightgbm_available():
    try:
        import lightgbm  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "This script needs `lightgbm` installed to load the saved model. "
            "Install project dependencies from `requirements.txt` and rerun."
        ) from exc


def get_parquet_file():
    path = FEATURES_DIR / "ml_features.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing feature table at {path}. "
            "Run `python -m src.features.build_features` first."
        )
    return path, pq.ParquetFile(path)


def read_row_group(parquet_file, row_group_idx, columns):
    table = parquet_file.read_row_group(row_group_idx, columns=columns)
    df = table.to_pandas()
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def parquet_max_date(parquet_file):
    max_date = None

    for row_group_idx in range(parquet_file.num_row_groups):
        df = read_row_group(parquet_file, row_group_idx, ["date"])
        if df.empty:
            continue
        row_group_max = df["date"].max()
        max_date = row_group_max if max_date is None else max(max_date, row_group_max)

    if max_date is None:
        raise ValueError("Feature parquet contains no rows.")

    return pd.Timestamp(max_date)


def window_counts_by_row_group(parquet_file, start_date, promo_col):
    counts = []
    total_promo = 0
    total_nonpromo = 0

    for row_group_idx in range(parquet_file.num_row_groups):
        df = read_row_group(parquet_file, row_group_idx, ["date", promo_col])
        if df.empty:
            counts.append({"promo": 0, "nonpromo": 0})
            continue

        promo_mask = df[promo_col].fillna(False).astype(bool)
        window_mask = df["date"] >= start_date

        promo_count = int((window_mask & promo_mask).sum())
        nonpromo_count = int((window_mask & (~promo_mask)).sum())

        counts.append({"promo": promo_count, "nonpromo": nonpromo_count})
        total_promo += promo_count
        total_nonpromo += nonpromo_count

    return counts, total_promo, total_nonpromo


def allocate_nonpromo_counts(group_nonpromo_counts, target_total):
    allocations = [0] * len(group_nonpromo_counts)

    if target_total <= 0:
        return allocations

    total_available = sum(group_nonpromo_counts)
    if total_available == 0:
        return allocations

    raw_targets = [
        (idx, target_total * count / total_available)
        for idx, count in enumerate(group_nonpromo_counts)
    ]

    allocations = [int(np.floor(target)) for _, target in raw_targets]
    remainder = target_total - sum(allocations)

    if remainder > 0:
        ranked = sorted(
            raw_targets,
            key=lambda item: (item[1] - np.floor(item[1]), group_nonpromo_counts[item[0]]),
            reverse=True,
        )
        for idx, _ in ranked[:remainder]:
            allocations[idx] += 1

    return allocations


def build_eval_set(
    parquet_file,
    columns,
    start_date,
    promo_col,
    nonpromo_allocations,
    seed,
):
    chunks = []

    for row_group_idx in range(parquet_file.num_row_groups):
        n_nonpromo = nonpromo_allocations[row_group_idx]
        df = read_row_group(parquet_file, row_group_idx, columns)
        if df.empty:
            continue

        df = df[df["date"] >= start_date]
        if df.empty:
            continue

        promo_mask = df[promo_col].fillna(False).astype(bool)
        promo_rows = df.loc[promo_mask]
        if not promo_rows.empty:
            chunks.append(promo_rows)

        if n_nonpromo > 0:
            nonpromo_rows = df.loc[~promo_mask]
            if len(nonpromo_rows) <= n_nonpromo:
                sampled_nonpromo = nonpromo_rows
            else:
                sampled_nonpromo = nonpromo_rows.sample(
                    n=n_nonpromo,
                    random_state=seed + row_group_idx,
                )
            if not sampled_nonpromo.empty:
                chunks.append(sampled_nonpromo)

    if not chunks:
        return pd.DataFrame(columns=columns)

    eval_set = pd.concat(chunks, ignore_index=True)
    eval_set[promo_col] = eval_set[promo_col].fillna(False).astype(bool)
    return eval_set


def mae(y_true, y_pred):
    return float(np.mean(np.abs(y_true - y_pred)))


def wmape(y_true, y_pred):
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def segment_summary(df, y_col, pred_col):
    if df.empty:
        return {"MAE": None, "WMAPE": None, "n": 0, "sum_y": 0.0}

    y_true = df[y_col].to_numpy()
    y_pred = df[pred_col].to_numpy()
    return {
        "MAE": mae(y_true, y_pred),
        "WMAPE": wmape(y_true, y_pred),
        "n": int(len(df)),
        "sum_y": float(df[y_col].sum()),
    }


def evaluate_predictions(df, pred_col, promo_col, y_col="sales"):
    promo_mask = df[promo_col].fillna(False).astype(bool)

    return {
        "overall": segment_summary(df, y_col=y_col, pred_col=pred_col),
        "promo": segment_summary(df.loc[promo_mask], y_col=y_col, pred_col=pred_col),
        "non_promo": segment_summary(df.loc[~promo_mask], y_col=y_col, pred_col=pred_col),
    }


def fmt_metric(value, digits=4):
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def print_results_table(results):
    print(
        f"{'model':<16}"
        f"{'segment':<12}"
        f"{'n':>10}"
        f"{'sum_y':>14}"
        f"{'MAE':>10}"
        f"{'WMAPE':>10}"
    )
    print("-" * 72)

    for model_name in ("lgbm", "naive"):
        for segment in ("overall", "promo", "non_promo"):
            metrics = results[model_name][segment]
            print(
                f"{model_name:<16}"
                f"{segment:<12}"
                f"{metrics['n']:>10,}"
                f"{metrics['sum_y']:>14.1f}"
                f"{fmt_metric(metrics['MAE']):>10}"
                f"{fmt_metric(metrics['WMAPE']):>10}"
            )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate LightGBM vs seasonal naive on a promo-focused window."
    )
    parser.add_argument(
        "--eval-days",
        type=int,
        default=DEFAULT_EVAL_DAYS,
        help="Length of the evaluation window ending at the latest date in the feature table.",
    )
    parser.add_argument(
        "--promo-col",
        type=str,
        default=DEFAULT_PROMO_COL,
        help="Promo flag column used to define promo and non-promo segments.",
    )
    parser.add_argument(
        "--nonpromo-multiplier",
        type=float,
        default=DEFAULT_NONPROMO_MULTIPLIER,
        help="Sample this many non-promo rows per promo row.",
    )
    parser.add_argument(
        "--max-nonpromo",
        type=int,
        default=DEFAULT_MAX_NONPROMO,
        help="Hard cap on sampled non-promo rows.",
    )
    parser.add_argument(
        "--metrics-path",
        type=Path,
        default=None,
        help="Path to a saved LightGBM metrics JSON file. Defaults to the latest one.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Path to a saved LightGBM model. Defaults to the model matching --metrics-path.",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=None,
        help="Where to save the promo evaluation JSON.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed used for non-promo sampling.",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.eval_days <= 0:
        raise ValueError("--eval-days must be > 0.")
    if args.nonpromo_multiplier < 0:
        raise ValueError("--nonpromo-multiplier must be >= 0.")
    if args.max_nonpromo < 0:
        raise ValueError("--max-nonpromo must be >= 0.")

    metrics_path = args.metrics_path or latest_lgbm_metrics_path()
    model_path = args.model_path or model_path_for_metrics(metrics_path)
    save_json = args.save_json or default_save_json_path(
        eval_days=args.eval_days,
        promo_col=args.promo_col,
        metrics_path=metrics_path,
    )

    ensure_lightgbm_available()
    metrics_payload, feature_cols, categorical_cols = load_model_metadata(metrics_path)
    feature_path, parquet_file = get_parquet_file()

    available_columns = set(parquet_file.schema.names)
    required_columns = ["date", "sales", args.promo_col, NAIVE_SOURCE_COL] + feature_cols
    required_columns = list(dict.fromkeys(required_columns))

    missing_columns = [col for col in required_columns if col not in available_columns]
    if missing_columns:
        raise ValueError(
            f"Feature table is missing required columns: {missing_columns}"
        )

    print("Scanning feature table for promo-focused evaluation window...")
    max_date = parquet_max_date(parquet_file)
    start_date = max_date - pd.Timedelta(days=args.eval_days)
    print(f"Evaluation window: {start_date.date()} to {max_date.date()}")

    row_group_counts, total_promo, total_nonpromo = window_counts_by_row_group(
        parquet_file,
        start_date=start_date,
        promo_col=args.promo_col,
    )

    sampled_nonpromo = min(
        total_nonpromo,
        int(total_promo * args.nonpromo_multiplier),
        args.max_nonpromo,
    )

    print(f"Promo rows in window:     {total_promo:,}")
    print(f"Non-promo rows in window: {total_nonpromo:,}")
    print(f"Sampled non-promo rows:   {sampled_nonpromo:,}")

    nonpromo_allocations = allocate_nonpromo_counts(
        [counts["nonpromo"] for counts in row_group_counts],
        sampled_nonpromo,
    )

    print("Building evaluation set...")
    eval_set = build_eval_set(
        parquet_file=parquet_file,
        columns=required_columns,
        start_date=start_date,
        promo_col=args.promo_col,
        nonpromo_allocations=nonpromo_allocations,
        seed=args.seed,
    )

    if eval_set.empty:
        raise ValueError("Evaluation set is empty after windowing and sampling.")

    print(f"Evaluation rows before scoring mask: {len(eval_set):,}")

    model = joblib.load(model_path)
    for col in categorical_cols:
        if col in eval_set.columns:
            eval_set[col] = eval_set[col].astype("category")

    eval_set[NAIVE_PRED_COL] = eval_set[NAIVE_SOURCE_COL]
    eval_set[LGBM_PRED_COL] = model.predict(eval_set[feature_cols])

    common_mask = eval_set[NAIVE_PRED_COL].notna() & eval_set[LGBM_PRED_COL].notna()
    scored_eval = eval_set.loc[common_mask, ["sales", args.promo_col, NAIVE_PRED_COL, LGBM_PRED_COL]].copy()

    if scored_eval.empty:
        raise ValueError("No scored rows remain after applying the common prediction mask.")

    print(f"Scored rows on common dataset:       {len(scored_eval):,}")
    print()

    results = {
        "lgbm": evaluate_predictions(scored_eval, pred_col=LGBM_PRED_COL, promo_col=args.promo_col),
        "naive": evaluate_predictions(scored_eval, pred_col=NAIVE_PRED_COL, promo_col=args.promo_col),
    }
    print_results_table(results)

    output_payload = {
        "eval_days": args.eval_days,
        "promo_col": args.promo_col,
        "nonpromo_multiplier": args.nonpromo_multiplier,
        "max_nonpromo": args.max_nonpromo,
        "seed": args.seed,
        "feature_table_path": str(feature_path),
        "lgbm_metrics_path": str(metrics_path),
        "lgbm_model_path": str(model_path),
        "model_cutoff": metrics_payload.get("cutoff"),
        "start_date": str(start_date.date()),
        "max_date": str(max_date.date()),
        "window_counts": {
            "promo": int(total_promo),
            "non_promo": int(total_nonpromo),
        },
        "sampled_nonpromo": int(sampled_nonpromo),
        "eval_rows_before_mask": int(len(eval_set)),
        "scored_rows_common_mask": int(len(scored_eval)),
        "naive_pred_col": NAIVE_SOURCE_COL,
        "feature_cols": feature_cols,
        "categorical_cols": categorical_cols,
        "results": results,
    }

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    with open(save_json, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    print()
    print(f"Saved promo-focused evaluation to {save_json}")


if __name__ == "__main__":
    main()
