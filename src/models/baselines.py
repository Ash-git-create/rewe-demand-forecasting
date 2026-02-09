import pandas as pd
import numpy as np

from src.utils.paths import INTERIM_DIR, METRICS_DIR


def load_data():
    path = INTERIM_DIR / "sales_with_promo.parquet"
    df = pd.read_parquet(path)
    return df


def seasonal_naive_forecast(df, horizon, seasonality=7):
    """
    Seasonal naïve forecast:
    y_hat(t+h) = y(t+h-seasonality)
    """
    df = df.sort_values(["item_id", "store_id", "date"])

    target_col = f"y_hat_naive_h{horizon}"

    df[target_col] = (
        df.groupby(["item_id", "store_id"])["sales"]
        .shift(seasonality + horizon - 1)
    )

    return df



def mae(y_true, y_pred):
    return np.mean(np.abs(y_true - y_pred))


def wmape(y_true, y_pred):
    return np.sum(np.abs(y_true - y_pred)) / np.sum(np.abs(y_true))


def evaluate(df, pred_col, promo_col=None):
    mask = df[pred_col].notna()

    if promo_col:
        promo_mask = mask & df[promo_col]
        nonpromo_mask = mask & (~df[promo_col])

        return {
            "overall": {
                "MAE": mae(df.loc[mask, "sales"], df.loc[mask, pred_col]),
                "WMAPE": wmape(df.loc[mask, "sales"], df.loc[mask, pred_col]),
            },
            "promo": {
                "MAE": mae(df.loc[promo_mask, "sales"], df.loc[promo_mask, pred_col]),
                "WMAPE": wmape(df.loc[promo_mask, "sales"], df.loc[promo_mask, pred_col]),
            },
            "non_promo": {
                "MAE": mae(df.loc[nonpromo_mask, "sales"], df.loc[nonpromo_mask, pred_col]),
                "WMAPE": wmape(df.loc[nonpromo_mask, "sales"], df.loc[nonpromo_mask, pred_col]),
            }
        }

    else:
        return {
            "MAE": mae(df.loc[mask, "sales"], df.loc[mask, pred_col]),
            "WMAPE": wmape(df.loc[mask, "sales"], df.loc[mask, pred_col]),
        }


def main():
    print("Loading data...")
    df = load_data()

    all_results = {}

    for h in [1, 7, 28]:
        print(f"\nRunning seasonal naïve baseline (h={h})...")
        df_h = seasonal_naive_forecast(df.copy(), horizon=h, seasonality=7)

        print("Evaluating...")
        results = evaluate(
            df_h,
            pred_col=f"y_hat_naive_h{h}",
            promo_col="promo_10"
        )

        all_results[f"h{h}"] = results

        print(f"Results for h={h}:")
        for k, v in results.items():
            print(k, v)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    out_path = METRICS_DIR / "seasonal_naive_all_horizons.json"
    pd.Series(all_results).to_json(out_path)

    print(f"\nSaved metrics to {out_path}")



if __name__ == "__main__":
    main()
