import pandas as pd

from src.utils.paths import INTERIM_DIR, RAW_DIR


def load_sales_long():
    path = INTERIM_DIR / "sales_long.parquet"
    return pd.read_parquet(path)


def load_prices():
    base = RAW_DIR / "m5"
    prices = pd.read_csv(base / "sell_prices.csv")
    return prices


def add_price_information(sales_long, prices):
    """
    Merge sell prices into long sales table.
    """
    merged = sales_long.merge(
        prices,
        on=["store_id", "item_id", "wm_yr_wk"],
        how="left"
    )
    return merged


def compute_promo_flags(df, ref_window=28, thresholds=(0.05, 0.10, 0.15)):
    """
    Compute rolling reference price and promotion-like flags.
    """
    df = df.sort_values(["item_id", "store_id", "date"])

    # Forward-fill prices within each SKU-store
    df["sell_price"] = (
        df.sort_values("date")
        .groupby(["item_id", "store_id"])["sell_price"]
        .ffill()
    )

    # Rolling median reference price (per SKU-store)
    df["ref_price"] = (
        df.groupby(["item_id", "store_id"])["sell_price"]
        .transform(lambda x: x.rolling(ref_window, min_periods=1).median())
    )

    # Price drop ratio
    df["price_drop_ratio"] = (
        (df["ref_price"] - df["sell_price"]) / df["ref_price"]
    )

    # Promo-like flags
    for t in thresholds:
        col = f"promo_{int(t*100):02d}"
        df[col] = (df["price_drop_ratio"] >= t) & df["price_drop_ratio"].notna()

    return df


def main():
    print("Loading sales_long...")
    sales_long = load_sales_long()

    print("Loading prices...")
    prices = load_prices()

    # --- Merge requires wm_yr_wk ---
    if "wm_yr_wk" not in sales_long.columns:
        calendar = pd.read_csv(RAW_DIR / "m5" / "calendar.csv")
        calendar["date"] = pd.to_datetime(calendar["date"])
        sales_long = sales_long.merge(
            calendar[["date", "wm_yr_wk"]],
            on="date",
            how="left"
        )

    print("Merging prices...")
    df = add_price_information(sales_long, prices)

    print("Computing promo-like flags...")
    df = compute_promo_flags(df)

    # --- Basic sanity checks ---
    #assert df["sell_price"].notna().mean() > 0.9, "Too many missing prices"
    #assert df["ref_price"].notna().all(), "Missing reference prices"

    out_path = INTERIM_DIR / "sales_with_promo.parquet"
    df.to_parquet(out_path)

    print(f"Saved to {out_path}")
    print(df[["price_drop_ratio", "promo_05", "promo_10", "promo_15"]].describe())

    missing_price_rate = df["sell_price"].isna().mean()
    print(f"Final missing sell_price rate: {missing_price_rate:.2%}")

    print(
        "Rows with no price info:",
        df["sell_price"].isna().sum(),
        f"({df['sell_price'].isna().mean():.2%})"
    )

    print(
        "Rows with no ref_price:",
        df["ref_price"].isna().sum(),
        f"({df['ref_price'].isna().mean():.2%})"
    )

if __name__ == "__main__":
    main()
