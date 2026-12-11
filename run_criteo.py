"""Criteo 10% scalability check (FR-14): ``python run_criteo.py``. Run after run_pipeline.py."""

import argparse

from uplift_targeting.criteo import run

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-boot", type=int, default=100)
    ap.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Use a fraction of the 10%% sample (for a quick test)",
    )
    args = ap.parse_args()
    run(n_boot=args.n_boot, sample_frac=args.sample_frac)
