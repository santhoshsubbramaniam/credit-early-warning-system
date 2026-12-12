"""
Feature engineering and the early-warning label.

From the raw 12-month panel we build, for every loan-month, a set of features
that describe not just the loan's current state but its recent trajectory
(3-month deltas, trailing downgrade counts, months spent criticized). Those
trajectory features are what let the model warn one month ahead instead of
just describing the present.

The label, `deteriorate_next`, is 1 if the loan deteriorates in the FOLLOWING
month, where deterioration means any of:
  - a risk-rating downgrade,
  - newly entering 90+ days past due,
  - newly going on non-accrual.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402

NUMERIC_FEATURES = [
    "risk_rating",
    "dpd",
    "utilization",
    "non_accrual",
    "log_balance",
    "interest_rate",
    "dpd_delta_3m",
    "util_delta_3m",
    "balance_pct_change_3m",
    "rating_delta_3m",
    "downgrades_6m",
    "months_criticized_6m",
    "covenant_flag",
]

# Human-readable labels used for per-loan reason codes in the memo layer.
FEATURE_LABELS = {
    "risk_rating": "current risk rating",
    "dpd": "days past due",
    "utilization": "line utilization",
    "non_accrual": "non-accrual status",
    "log_balance": "exposure size",
    "interest_rate": "interest rate",
    "dpd_delta_3m": "3-month rise in days past due",
    "util_delta_3m": "3-month rise in utilization",
    "balance_pct_change_3m": "3-month change in balance",
    "rating_delta_3m": "3-month risk-rating migration",
    "downgrades_6m": "downgrades in the last 6 months",
    "months_criticized_6m": "months criticized in the last 6",
    "covenant_flag": "covenant watch or breach",
}


def build(panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Return (train_df, score_df, feature_columns).

    train_df: all loan-months that have a known next-month outcome.
    score_df: the latest month only, for live scoring (no label).

    Trajectory features are computed with per-loan groupby transforms over the
    time-sorted panel, so every column keeps the loan_id key and nothing leaks
    across borrowers.
    """
    enriched = panel.sort_values(["loan_id", "month_index"]).reset_index(drop=True)
    g = enriched.groupby("loan_id", sort=False)

    enriched["log_balance"] = np.log1p(enriched["outstanding_balance"])
    enriched["covenant_flag"] = enriched["covenant_status"].isin(
        ["watch", "breach"]).astype(int)

    enriched["dpd_delta_3m"] = enriched["dpd"] - g["dpd"].shift(3)
    enriched["util_delta_3m"] = enriched["utilization"] - g["utilization"].shift(3)
    bal_lag3 = g["outstanding_balance"].shift(3)
    enriched["balance_pct_change_3m"] = (
        (enriched["outstanding_balance"] - bal_lag3) / bal_lag3.replace(0, np.nan))
    enriched["rating_delta_3m"] = enriched["risk_rating"] - g["risk_rating"].shift(3)

    enriched["downgrades_6m"] = g["risk_rating"].transform(
        lambda s: (s.diff() > 0).astype(int).rolling(6, min_periods=1).sum())
    enriched["months_criticized_6m"] = g["risk_rating"].transform(
        lambda s: (s >= C.CRITICIZED_FROM_RATING).astype(int).rolling(6, min_periods=1).sum())

    # One-month-ahead deterioration label
    nxt_rating = g["risk_rating"].shift(-1)
    nxt_bucket = g["delinquency_bucket"].shift(-1)
    nxt_na = g["non_accrual"].shift(-1)
    downgrade_next = nxt_rating > enriched["risk_rating"]
    into_90_next = (nxt_bucket == "90+ DPD") & (enriched["delinquency_bucket"] != "90+ DPD")
    into_na_next = (nxt_na == 1) & (enriched["non_accrual"] == 0)
    enriched["deteriorate_next"] = (downgrade_next | into_90_next | into_na_next).astype("float")
    enriched.loc[nxt_rating.isna(), "deteriorate_next"] = np.nan  # last month has no next

    # Fill trajectory NaNs (early months with no 3-month lag) with 0 = "no change".
    for col in ["dpd_delta_3m", "util_delta_3m", "balance_pct_change_3m",
                "rating_delta_3m"]:
        enriched[col] = enriched[col].fillna(0.0)

    # One-hot segment
    seg_dummies = pd.get_dummies(enriched["segment"], prefix="seg")
    feature_cols = NUMERIC_FEATURES + list(seg_dummies.columns)
    enriched = pd.concat([enriched, seg_dummies], axis=1)

    # Score the latest month present, whatever its index, so a real input file
    # with any number of months of history works, not just a 12-month panel.
    latest_month = int(enriched["month_index"].max())
    train_df = enriched[enriched["deteriorate_next"].notna()].copy()
    score_df = enriched[enriched["month_index"] == latest_month].copy()

    return train_df, score_df, feature_cols


def load_and_build() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    panel = pd.read_csv(C.panel_path())
    return build(panel)


if __name__ == "__main__":
    tr, sc, cols = load_and_build()
    print(f"Training rows (with next-month outcome): {len(tr):,}")
    print(f"Scoring rows (latest month):             {len(sc):,}")
    print(f"Features: {len(cols)}")
    print(f"Deterioration base rate in training: {tr['deteriorate_next'].mean()*100:.1f}%")
