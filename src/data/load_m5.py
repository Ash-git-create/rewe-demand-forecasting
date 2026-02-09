import pandas as pd
import sys
import os

# Add 'src' directory to the module search path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'src')))

from utils.paths import RAW_DIR

def load_m5():
    base = RAW_DIR / "m5"  # path to the m5 dataset folder

    # Load CSV files using absolute paths
    sales = pd.read_csv(base / "sales_train_validation.csv")
    calendar = pd.read_csv(base / "calendar.csv")
    prices = pd.read_csv(base / "sell_prices.csv")

    return sales, calendar, prices

if __name__ == "__main__":
    sales, calendar, prices = load_m5()
    print(sales.shape, calendar.shape, prices.shape)
