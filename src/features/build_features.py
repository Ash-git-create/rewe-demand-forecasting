import pandas as pd
import numpy as np

from src.utils.paths import INTERIM_DIR, FEATURES_DIR


# ============================================================
# Feature engineering
# ============================================================

def load_data():
    path = INTERIM_DIR / "sales_with_promo.parquet"
    return pd.read_parquet(path)


def add_lag_features(df, lags=(1, 7, 14, 28)):
    for lag in lags:
        df[f"sales_lag_{lag}"] = (
            df.groupby(["item_id", "store_id"])["sales"]
            .shift(lag)
        )
    return df


def add_rolling_features(df, windows=(7, 28)):
    for w in windows:
        df[f"sales_roll_mean_{w}"] = (
            df.groupby(["item_id", "store_id"])["sales"]
            .shift(1)
            .rolling(w)
            .mean()
        )
        df[f"sales_roll_std_{w}"] = (
            df.groupby(["item_id", "store_id"])["sales"]
            .shift(1)
            .rolling(w)
            .std()
        )
    return df


def add_calendar_features(df):
    df["day_of_week"] = df["date"].dt.weekday
    df["is_weekend"] = df["day_of_week"] >= 5
    df["week_of_year"] = df["date"].dt.isocalendar().week.astype(int)
    return df


def build_feature_table():
    print("Loading base data...")
    df = load_data()

    print("Building lag features...")
    df = add_lag_features(df)

    print("Building rolling features...")
    df = add_rolling_features(df)

    print("Building calendar features...")
    df = add_calendar_features(df)

    # Drop rows with insufficient history
    feature_cols = [
        c for c in df.columns
        if c.startswith("sales_lag_") or c.startswith("sales_roll_")
    ]

    df = df.dropna(subset=feature_cols)

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    out_path = FEATURES_DIR / "ml_features.parquet"
    df.to_parquet(out_path)

    print(f"Saved feature table to {out_path}")
    print(f"Final feature table size: {df.shape}")


if __name__ == "__main__":
    build_feature_table()
