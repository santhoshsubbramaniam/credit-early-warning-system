"""
End-to-end pipeline / auto-refresh entry point.

Runs the whole early-warning cycle in order:
  1. (optional) regenerate the synthetic portfolio panel
  2. build the 12-month trend and concentration view
  3. score every loan for next-month deterioration
  4. generate credit-watch memos for the flagged loans
  5. build the HTML dashboard

Run a full refresh:
    python -m src.pipeline --regenerate-data

Re-score and refresh on existing data:
    python -m src.pipeline
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402
from src import generate_data, memo, model, trend  # noqa: E402


def _validate_input(path: Path) -> None:
    """Fail fast with a clear message if a provided portfolio file is unusable."""
    import pandas as pd

    if not path.exists():
        sys.exit(f"ERROR: input file not found: {path}")
    try:
        header = pd.read_csv(path, nrows=0)
    except Exception as e:
        sys.exit(f"ERROR: could not read {path} as CSV: {e}")

    missing = [c for c in C.PANEL_REQUIRED_COLUMNS if c not in header.columns]
    if missing:
        print("ERROR: the input portfolio file is missing required columns:")
        for c in missing:
            print(f"  - {c}")
        print("\nSee the 'Data format' section in README.md for the full schema. "
              "The file data/raw/portfolio_panel.csv is a valid example.")
        sys.exit(1)

    rows = len(pd.read_csv(path, usecols=["loan_id"]))
    if rows == 0:
        sys.exit(f"ERROR: input file has a header but no data rows: {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Credit Early-Warning System pipeline")
    ap.add_argument("--input", metavar="CSV", default=None,
                    help="Run on your own portfolio file (one row per loan per "
                         "month) instead of synthetic data. See README 'Data format'.")
    ap.add_argument("--regenerate-data", action="store_true",
                    help="Rebuild the synthetic portfolio panel before scoring.")
    ap.add_argument("--memos", type=int, default=5,
                    help="How many flagged loans to write memos for (default 5).")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 64)
    print("AI CREDIT EARLY-WARNING SYSTEM  |  pipeline run")
    print("=" * 64)

    if args.input:
        input_path = Path(args.input).expanduser().resolve()
        _validate_input(input_path)
        # Point every downstream step at this file for the rest of the run.
        os.environ["CEWS_PANEL"] = str(input_path)
        if args.regenerate_data:
            print("\n[1/5] --input given, ignoring --regenerate-data.")
        print(f"\n[1/5] Using provided portfolio file: {input_path}")
    elif args.regenerate_data or not C.DEFAULT_PANEL.exists():
        print("\n[1/5] Generating synthetic portfolio panel ...")
        generate_data.main()
    else:
        print("\n[1/5] Using existing synthetic portfolio panel "
              "(pass --regenerate-data to rebuild, or --input to use your own).")

    print("\n[2/5] Building 12-month trend and concentration view ...")
    trend.run()

    print("\n[3/5] Scoring next-month deterioration ...")
    model.run()

    print("\n[4/5] Generating credit-watch memos ...")
    memo.run(top_n=args.memos)

    print("\n[5/5] Building dashboard ...")
    # imported here so the earlier steps do not depend on the dashboard module
    sys.path.insert(0, str(C.ROOT / "dashboard"))
    import build_dashboard  # noqa: E402
    build_dashboard.run()

    print("\n" + "=" * 64)
    print(f"Done in {time.time()-t0:.1f}s. Open outputs/dashboard.html")
    print("=" * 64)


if __name__ == "__main__":
    main()
