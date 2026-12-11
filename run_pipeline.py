"""Rebuild every result from the raw data: ``python run_pipeline.py``."""

import argparse

from uplift_targeting import config
from uplift_targeting.pipeline import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--outcomes",
        nargs="+",
        default=["conversion", "visit", "spend"],
        choices=["conversion", "visit", "spend"],
    )
    ap.add_argument("--n-boot", type=int, default=config.N_BOOTSTRAP)
    ap.add_argument("--csv", default=None, help="Path to a local Hillstrom CSV (optional)")
    args = ap.parse_args()
    run(outcomes=args.outcomes, n_boot=args.n_boot, csv_path=args.csv)
