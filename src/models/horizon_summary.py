import argparse
import json
from pathlib import Path

import pandas as pd

from src.utils.paths import METRICS_DIR


def pct_improvement(lgbm_value, naive_value):
    if lgbm_value is None or naive_value in (None, 0):
        return None
    return float((naive_value - lgbm_value) / naive_value * 100.0)


def load_metrics(path):
    with open(path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    if "results" not in payload or "naive_results" not in payload:
        raise ValueError(f"Metrics file {path} is missing LightGBM or naive results.")

    return payload


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize horizon-specific LightGBM runs into one JSON and CSV report."
    )
    parser.add_argument(
        "--metrics-paths",
        nargs="+",
        type=Path,
        required=True,
        help="Metrics JSON files to summarize.",
    )
    parser.add_argument(
        "--save-json",
        type=Path,
        default=METRICS_DIR / "horizon_summary.json",
    )
    parser.add_argument(
        "--save-csv",
        type=Path,
        default=METRICS_DIR / "horizon_summary.csv",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    rows = []
    summary = {"runs": []}

    for path in args.metrics_paths:
        payload = load_metrics(path)
        run_info = {
            "metrics_path": str(path),
            "horizon": payload.get("horizon", 1),
            "include_item_id": payload.get("include_item_id", False),
            "objective": payload.get("objective", "regression"),
            "cutoff": payload.get("cutoff"),
            "segments": {},
        }

        for segment in ("overall", "promo", "non_promo"):
            lgbm_metrics = payload["results"][segment]
            naive_metrics = payload["naive_results"][segment]
            improvement = {
                "MAE_pct": pct_improvement(lgbm_metrics["MAE"], naive_metrics["MAE"]),
                "WMAPE_pct": pct_improvement(lgbm_metrics["WMAPE"], naive_metrics["WMAPE"]),
            }
            run_info["segments"][segment] = {
                "lgbm": lgbm_metrics,
                "naive": naive_metrics,
                "improvement_pct_vs_naive": improvement,
            }

            rows.append(
                {
                    "metrics_path": str(path),
                    "horizon": payload.get("horizon", 1),
                    "include_item_id": payload.get("include_item_id", False),
                    "objective": payload.get("objective", "regression"),
                    "segment": segment,
                    "lgbm_MAE": lgbm_metrics["MAE"],
                    "lgbm_WMAPE": lgbm_metrics["WMAPE"],
                    "lgbm_n": lgbm_metrics["n"],
                    "naive_MAE": naive_metrics["MAE"],
                    "naive_WMAPE": naive_metrics["WMAPE"],
                    "naive_n": naive_metrics["n"],
                    "MAE_improvement_pct": improvement["MAE_pct"],
                    "WMAPE_improvement_pct": improvement["WMAPE_pct"],
                }
            )

        summary["runs"].append(run_info)

    df = pd.DataFrame(rows).sort_values(["horizon", "segment"]).reset_index(drop=True)
    args.save_json.parent.mkdir(parents=True, exist_ok=True)
    args.save_csv.parent.mkdir(parents=True, exist_ok=True)

    with open(args.save_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    df.to_csv(args.save_csv, index=False)

    print(df.to_string(index=False))
    print()
    print(f"Saved horizon summary JSON to {args.save_json}")
    print(f"Saved horizon summary CSV to {args.save_csv}")


if __name__ == "__main__":
    main()
