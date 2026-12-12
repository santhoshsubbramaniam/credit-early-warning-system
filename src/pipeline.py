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
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402
from src import generate_data, memo, model, trend  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="Credit Early-Warning System pipeline")
    ap.add_argument("--regenerate-data", action="store_true",
                    help="Rebuild the synthetic portfolio panel before scoring.")
    ap.add_argument("--memos", type=int, default=5,
                    help="How many flagged loans to write memos for (default 5).")
    args = ap.parse_args()

    t0 = time.time()
    print("=" * 64)
    print("AI CREDIT EARLY-WARNING SYSTEM  |  pipeline run")
    print("=" * 64)

    if args.regenerate_data or not (C.RAW / "portfolio_panel.csv").exists():
        print("\n[1/5] Generating synthetic portfolio panel ...")
        generate_data.main()
    else:
        print("\n[1/5] Using existing portfolio panel "
              "(pass --regenerate-data to rebuild).")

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
