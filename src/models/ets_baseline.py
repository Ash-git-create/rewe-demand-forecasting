import warnings
import numpy as np

# Silence all known harmless ETS warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Also silence numpy floating warnings inside workers
np.seterr(all="ignore")

import pandas as pd
import numpy as np
from tqdm import tqdm
from joblib import Parallel, delayed
import multiprocessing

from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.utils.paths import INTERIM_DIR, METRICS_DIR


# ============================================================
# Data loading & sampling
# ============================================================

def load_data():
    path = INTERIM_DIR / "sales_with_promo.parquet"
    return pd.read_parquet(path)


def sample_series(df, n_series=200, min_length=365, random_state=42):
    """
    Sample SKU–store series with sufficient history.
    """
    counts = (
        df.groupby(["item_id", "store_id"])
        .size()
        .reset_index(name="n_obs")
    )

    eligible = counts[counts["n_obs"] >= min_length]

    sampled = eligible.sample(
        n=min(n_series, len(eligible)),
        random_state=random_state
    )

    return df.merge(
        sampled[["item_id", "store_id"]],
        on=["item_id", "store_id"],
        how="inner"
    )


# ============================================================
# ETS logic (single series)
# ============================================================

def run_ets_for_one_series(g, horizon, min_train_size=365):
    """
    Run rolling-origin ETS for one SKU–store series.
    Returns a list of prediction dicts.
    """
    preds = []

    g = g.sort_values("date").reset_index(drop=True)

    if len(g) < min_train_size + horizon:
        return preds


    promo_indices = g.index[g["promo_10"]].tolist()

    for t in promo_indices:
        if t < min_train_size or t + horizon >= len(g):
            continue
        train_y = g.loc[:t - 1, "sales"]
        test_row = g.loc[t + horizon - 1]

        try:
            model = ExponentialSmoothing(
                train_y,
                trend="add",
                seasonal="add",
                seasonal_periods=7
            )
            fit = model.fit(optimized=True)
            y_hat = fit.forecast(horizon).iloc[-1]
        except Exception:
            continue

        preds.append({
            "item_id": test_row["item_id"],
            "store_id": test_row["store_id"],
            "date": test_row["date"],
            "y_true": test_row["sales"],
            "y_hat": y_hat,
            "promo_10": test_row["promo_10"]
        })

    return preds


# ============================================================
# Parallel pooled ETS
# ============================================================

def run_ets_pooled(df, horizon, min_train_size=365, n_jobs=None):
    """
    Parallel pooled ETS evaluation across SKU–store series.
    """
    if n_jobs is None:
        n_jobs = max(1, multiprocessing.cpu_count() - 1)

    groups = [g for _, g in df.groupby(["item_id", "store_id"])]

    print(
        f"Running pooled ETS for h={horizon} "
        f"on {len(groups)} series using {n_jobs} cores"
    )

    results = Parallel(
        n_jobs=n_jobs,
        backend="loky",
        verbose=5
    )(
        delayed(run_ets_for_one_series)(g, horizon, min_train_size)
        for g in groups
    )

    # Flatten list of lists
    flat = [row for series in results for row in series]

    return pd.DataFrame(flat)


# ============================================================
# Evaluation
# ============================================================

def mae(y, yhat):
    return np.mean(np.abs(y - yhat))


def wmape(y, yhat):
    return np.sum(np.abs(y - yhat)) / np.sum(np.abs(y))


def evaluate(df):
    df = df.dropna(subset=["y_hat"])

    overall = {
        "MAE": mae(df["y_true"], df["y_hat"]),
        "WMAPE": wmape(df["y_true"], df["y_hat"])
    }

    promo = df[df["promo_10"]]
    nonpromo = df[~df["promo_10"]]

    results = {"overall": overall}

    if len(promo) > 0:
        results["promo"] = {
            "MAE": mae(promo["y_true"], promo["y_hat"]),
            "WMAPE": wmape(promo["y_true"], promo["y_hat"])
        }
    else:
        results["promo"] = {"MAE": None, "WMAPE": None}

    results["non_promo"] = {
        "MAE": mae(nonpromo["y_true"], nonpromo["y_hat"]),
        "WMAPE": wmape(nonpromo["y_true"], nonpromo["y_hat"])
    }

    return results


# ============================================================
# Main
# ============================================================

def main():
    print("Loading data...")
    df = load_data()

    print("Sampling series...")
    df = sample_series(df, n_series=50, min_length=180)


    print(f"Sampled rows: {len(df)}")
    print(f"Sampled series: {df[['item_id','store_id']].drop_duplicates().shape[0]}")

    all_results = {}

    for h in [1, 7, 28]:
        print(f"\n==============================")
        print(f"Running pooled ETS baseline (h={h})")
        print(f"==============================")

        preds = run_ets_pooled(
            df,
            horizon=h,
            min_train_size=365
        )

        print(f"Generated {len(preds)} pooled predictions")

        print("Evaluating...")
        results = evaluate(preds)
        all_results[f"h{h}"] = results

        print(f"Results h={h}:")
        for k, v in results.items():
            print(f"{k}: {v}")

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = METRICS_DIR / "ets_baseline_pooled.json"
    pd.Series(all_results).to_json(out_path)

    print(f"\nSaved pooled ETS results to {out_path}")


if __name__ == "__main__":
    main()
