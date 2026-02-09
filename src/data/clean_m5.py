import pandas as pd

from src.data.load_m5 import load_m5
from src.utils.paths import INTERIM_DIR


def make_long_sales():
    """
    Convert M5 sales data from wide to long format
    and attach calendar dates.
    """
    sales, calendar, _ = load_m5()

    # --- Melt wide sales table ---
    id_cols = ["item_id", "dept_id", "cat_id", "store_id", "state_id"]
    value_cols = [c for c in sales.columns if c.startswith("d_")]

    sales_long = sales.melt(
        id_vars=id_cols,
        value_vars=value_cols,
        var_name="d",
        value_name="sales"
    )

    # --- Map d -> date ---
    calendar_small = calendar[["d", "date"]].copy()
    calendar_small["date"] = pd.to_datetime(calendar_small["date"])

    sales_long = sales_long.merge(calendar_small, on="d", how="left")

    # --- Basic sanity checks ---
    assert sales_long["date"].isna().sum() == 0, "Missing dates after merge"

    # --- Sort for time series correctness ---
    sales_long = sales_long.sort_values(
        ["item_id", "store_id", "date"]
    ).reset_index(drop=True)

    return sales_long


def main():
    sales_long = make_long_sales()

    print("Long sales shape:", sales_long.shape)
    print(sales_long.head())

    # Save to interim as parquet (fast + compressed)
    out_path = INTERIM_DIR / "sales_long.parquet"
    sales_long.to_parquet(out_path)

    print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
