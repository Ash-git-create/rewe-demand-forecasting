import argparse
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.utils.paths import FEATURES_DIR, FIGURES_DIR, METRICS_DIR, MODELS_DIR, SHAP_DIR


SEED = 42
DEFAULT_SAMPLE_SIZE = 10_000
DEFAULT_PROMO_FRACTION = 0.40
DEFAULT_PROMO_COL = "promo_10"
DEFAULT_TOP_N = 15


def ensure_dependencies():
    try:
        import lightgbm  # noqa: F401
    except ModuleNotFoundError as exc:
        raise SystemExit(
            "This script needs `lightgbm` installed to load the saved model. "
            "Install project dependencies from `requirements.txt` and rerun."
        ) from exc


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


def load_model_metadata(metrics_path):
    import json

    with open(metrics_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    feature_cols = payload.get("feature_cols")
    categorical_cols = payload.get("categorical_cols", [])

    if not isinstance(feature_cols, list) or not feature_cols:
        raise ValueError(f"Metrics file {metrics_path} is missing `feature_cols`.")
    if not isinstance(categorical_cols, list):
        raise ValueError(f"Metrics file {metrics_path} has invalid `categorical_cols`.")

    return payload, feature_cols, categorical_cols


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
    return table.to_pandas()


def count_segments_by_row_group(parquet_file, promo_col):
    counts = []
    total_promo = 0
    total_nonpromo = 0

    for row_group_idx in range(parquet_file.num_row_groups):
        df = read_row_group(parquet_file, row_group_idx, [promo_col])
        if df.empty:
            counts.append({"promo": 0, "non_promo": 0})
            continue

        promo_mask = df[promo_col].fillna(False).astype(bool)
        promo_count = int(promo_mask.sum())
        nonpromo_count = int((~promo_mask).sum())

        counts.append({"promo": promo_count, "non_promo": nonpromo_count})
        total_promo += promo_count
        total_nonpromo += nonpromo_count

    return counts, total_promo, total_nonpromo


def resolve_target_counts(total_promo, total_nonpromo, sample_size, promo_fraction):
    if sample_size <= 0:
        raise ValueError("--sample-size must be > 0.")
    if not 0 <= promo_fraction <= 1:
        raise ValueError("--promo-fraction must be between 0 and 1.")

    target_promo = min(total_promo, int(round(sample_size * promo_fraction)))
    target_nonpromo = min(total_nonpromo, sample_size - target_promo)

    remaining = sample_size - target_promo - target_nonpromo
    if remaining > 0:
        extra_promo = min(total_promo - target_promo, remaining)
        target_promo += extra_promo
        remaining -= extra_promo

    if remaining > 0:
        extra_nonpromo = min(total_nonpromo - target_nonpromo, remaining)
        target_nonpromo += extra_nonpromo

    return target_promo, target_nonpromo


def allocate_sample_counts(segment_counts, target_total):
    allocations = [0] * len(segment_counts)

    if target_total <= 0:
        return allocations

    total_available = sum(segment_counts)
    if total_available == 0:
        return allocations

    raw_targets = [
        (idx, target_total * count / total_available)
        for idx, count in enumerate(segment_counts)
    ]

    allocations = [int(np.floor(target)) for _, target in raw_targets]
    remainder = target_total - sum(allocations)

    if remainder > 0:
        ranked = sorted(
            raw_targets,
            key=lambda item: (item[1] - np.floor(item[1]), segment_counts[item[0]]),
            reverse=True,
        )
        for idx, _ in ranked[:remainder]:
            allocations[idx] += 1

    return allocations


def build_sample(parquet_file, columns, promo_col, promo_allocations, nonpromo_allocations, seed):
    chunks = []

    for row_group_idx in range(parquet_file.num_row_groups):
        n_promo = promo_allocations[row_group_idx]
        n_nonpromo = nonpromo_allocations[row_group_idx]

        if n_promo == 0 and n_nonpromo == 0:
            continue

        df = read_row_group(parquet_file, row_group_idx, columns)
        if df.empty:
            continue

        promo_mask = df[promo_col].fillna(False).astype(bool)
        promo_rows = df.loc[promo_mask]
        nonpromo_rows = df.loc[~promo_mask]

        if n_promo > 0:
            sampled_promo = (
                promo_rows if len(promo_rows) <= n_promo
                else promo_rows.sample(n=n_promo, random_state=seed + row_group_idx)
            )
            if not sampled_promo.empty:
                chunks.append(sampled_promo)

        if n_nonpromo > 0:
            sampled_nonpromo = (
                nonpromo_rows if len(nonpromo_rows) <= n_nonpromo
                else nonpromo_rows.sample(n=n_nonpromo, random_state=seed + 10_000 + row_group_idx)
            )
            if not sampled_nonpromo.empty:
                chunks.append(sampled_nonpromo)

    if not chunks:
        return pd.DataFrame(columns=columns)

    sample_df = pd.concat(chunks, ignore_index=True)
    sample_df[promo_col] = sample_df[promo_col].fillna(False).astype(bool)
    return sample_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def compute_shap_values(model, X):
    # LightGBM returns exact Tree SHAP contributions plus one bias column at the end.
    values = model.booster_.predict(X, pred_contrib=True)
    return np.asarray(values[:, :-1])


def importance_dataframe(X, shap_values):
    if len(X) == 0:
        return pd.DataFrame(columns=["feature", "mean_abs_shap", "sample_n"])

    importance = np.abs(shap_values).mean(axis=0)
    df = pd.DataFrame(
        {
            "feature": X.columns,
            "mean_abs_shap": importance,
            "sample_n": len(X),
        }
    )
    return df.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True)


def save_importance_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def plot_global_importance(df, out_path, top_n):
    top = df.head(top_n).sort_values("mean_abs_shap", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#1f77b4")
    ax.set_title(f"Global SHAP Importance (Top {min(top_n, len(top))})")
    ax.set_xlabel("Mean |SHAP value|")
    ax.set_ylabel("")
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_promo_vs_nonpromo(promo_df, nonpromo_df, out_path, top_n):
    merged = promo_df[["feature", "mean_abs_shap"]].merge(
        nonpromo_df[["feature", "mean_abs_shap"]],
        on="feature",
        how="outer",
        suffixes=("_promo", "_nonpromo"),
    ).fillna(0.0)

    merged["combined"] = merged["mean_abs_shap_promo"] + merged["mean_abs_shap_nonpromo"]
    top = merged.sort_values("combined", ascending=False).head(top_n)
    top = top.sort_values("combined", ascending=True)

    positions = np.arange(len(top))
    width = 0.38

    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(
        positions - width / 2,
        top["mean_abs_shap_promo"],
        height=width,
        color="#d62728",
        label="Promo",
    )
    ax.barh(
        positions + width / 2,
        top["mean_abs_shap_nonpromo"],
        height=width,
        color="#2ca02c",
        label="Non-promo",
    )
    ax.set_yticks(positions)
    ax.set_yticklabels(top["feature"])
    ax.set_title(f"Promo vs Non-promo SHAP Importance (Top {min(top_n, len(top))})")
    ax.set_xlabel("Mean |SHAP value|")
    ax.grid(axis="x", alpha=0.25, linestyle=":")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_top_features(label, df, top_n=10):
    print()
    print(f"Top {min(top_n, len(df))} {label} features:")
    for row in df.head(top_n).itertuples(index=False):
        print(f"  {row.feature:<24} {row.mean_abs_shap:.6f}")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run SHAP explainability for the latest LightGBM model on a promo-balanced sample."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=DEFAULT_SAMPLE_SIZE,
        help="Total number of rows to sample from the feature table. Use 20000 or 50000 for slower, larger runs.",
    )
    parser.add_argument(
        "--promo-fraction",
        type=float,
        default=DEFAULT_PROMO_FRACTION,
        help="Target promo share in the SHAP sample. Use 0.3-0.5 for balanced comparisons.",
    )
    parser.add_argument(
        "--promo-col",
        type=str,
        default=DEFAULT_PROMO_COL,
        help="Promo flag column used to split promo and non-promo subsets.",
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
        "--top-n",
        type=int,
        default=DEFAULT_TOP_N,
        help="Number of features to include in saved figures.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=SEED,
        help="Random seed used for sampling.",
    )
    parser.add_argument(
        "--output-prefix",
        type=str,
        default="",
        help="Optional suffix used when saving SHAP CSV and figure artifacts.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    ensure_dependencies()

    metrics_path = args.metrics_path or latest_lgbm_metrics_path()
    model_path = args.model_path or model_path_for_metrics(metrics_path)
    _, feature_cols, categorical_cols = load_model_metadata(metrics_path)
    feature_path, parquet_file = get_parquet_file()
    output_prefix = args.output_prefix or metrics_path.stem

    available_columns = set(parquet_file.schema.names)
    required_columns = [args.promo_col] + feature_cols
    required_columns = list(dict.fromkeys(required_columns))

    missing_columns = [col for col in required_columns if col not in available_columns]
    if missing_columns:
        raise ValueError(f"Feature table is missing required columns: {missing_columns}")

    print("Scanning feature table to size the SHAP sample...")
    row_group_counts, total_promo, total_nonpromo = count_segments_by_row_group(
        parquet_file,
        promo_col=args.promo_col,
    )

    target_promo, target_nonpromo = resolve_target_counts(
        total_promo=total_promo,
        total_nonpromo=total_nonpromo,
        sample_size=args.sample_size,
        promo_fraction=args.promo_fraction,
    )
    actual_sample_size = target_promo + target_nonpromo

    print(f"Feature table:        {feature_path}")
    print(f"Promo rows available: {total_promo:,}")
    print(f"Non-promo available:  {total_nonpromo:,}")
    print(f"Target sample size:   {actual_sample_size:,}")
    print(f"Target promo rows:    {target_promo:,}")
    print(f"Target non-promo:     {target_nonpromo:,}")

    promo_allocations = allocate_sample_counts(
        [counts["promo"] for counts in row_group_counts],
        target_promo,
    )
    nonpromo_allocations = allocate_sample_counts(
        [counts["non_promo"] for counts in row_group_counts],
        target_nonpromo,
    )

    print("Building promo-balanced SHAP sample...")
    sample_df = build_sample(
        parquet_file=parquet_file,
        columns=required_columns,
        promo_col=args.promo_col,
        promo_allocations=promo_allocations,
        nonpromo_allocations=nonpromo_allocations,
        seed=args.seed,
    )

    if sample_df.empty:
        raise ValueError("SHAP sample is empty after sampling.")

    for col in categorical_cols:
        if col in sample_df.columns:
            sample_df[col] = sample_df[col].astype("category")

    model = joblib.load(model_path)
    X = sample_df[feature_cols]

    print(f"Sampled rows:         {len(sample_df):,}")
    print(f"Sample promo share:   {sample_df[args.promo_col].mean():.3f}")
    print("Computing SHAP values...")
    shap_values = compute_shap_values(model, X)

    promo_mask = sample_df[args.promo_col].to_numpy(dtype=bool)
    nonpromo_mask = ~promo_mask

    global_df = importance_dataframe(X, shap_values)
    promo_df = importance_dataframe(X.loc[promo_mask], shap_values[promo_mask])
    nonpromo_df = importance_dataframe(X.loc[nonpromo_mask], shap_values[nonpromo_mask])

    global_csv = SHAP_DIR / f"shap_global_{output_prefix}.csv"
    promo_csv = SHAP_DIR / f"shap_promo_{output_prefix}.csv"
    nonpromo_csv = SHAP_DIR / f"shap_nonpromo_{output_prefix}.csv"

    save_importance_csv(global_df, global_csv)
    save_importance_csv(promo_df, promo_csv)
    save_importance_csv(nonpromo_df, nonpromo_csv)

    global_fig = FIGURES_DIR / f"shap_global_top15_{output_prefix}.png"
    promo_nonpromo_fig = FIGURES_DIR / f"shap_promo_vs_nonpromo_top15_{output_prefix}.png"

    plot_global_importance(global_df, global_fig, top_n=args.top_n)
    plot_promo_vs_nonpromo(promo_df, nonpromo_df, promo_nonpromo_fig, top_n=args.top_n)

    print_top_features("overall", global_df)
    print_top_features("promo", promo_df)
    print_top_features("non-promo", nonpromo_df)

    print()
    print(f"Saved SHAP CSVs to {SHAP_DIR}")
    print(f"Saved SHAP figures to {FIGURES_DIR}")
    print(f"  {global_csv.name}")
    print(f"  {promo_csv.name}")
    print(f"  {nonpromo_csv.name}")
    print(f"  {global_fig.name}")
    print(f"  {promo_nonpromo_fig.name}")


if __name__ == "__main__":
    main()
