"""
12-month portfolio trend and concentration engine.

This is the software version of the hand-built delinquency and non-accrual
trend analysis: it rolls the loan-month panel up to a segment-by-month view,
tracks month-over-month movement in delinquency, non-accrual, and criticized
balances, and flags segments approaching their concentration limits.

Outputs:
  data/processed/trend_segment.csv   segment x month aggregates
  data/processed/trend_portfolio.csv portfolio-level monthly totals
  outputs/portfolio_summary.json     latest-month headline numbers
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402


def _aggregate(df: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    g = df.groupby(by)
    out = g.agg(
        total_balance=("outstanding_balance", "sum"),
        loan_count=("loan_id", "nunique"),
    ).reset_index()

    def _share(mask_col_df, name):
        return mask_col_df.groupby(by)["outstanding_balance"].sum().reset_index(name=name)

    bal_90 = _share(df.assign(outstanding_balance=df["outstanding_balance"].where(
        df["delinquency_bucket"] == "90+ DPD", 0)), "bal_90plus")
    bal_3089 = _share(df.assign(outstanding_balance=df["outstanding_balance"].where(
        df["delinquency_bucket"] == "30-89 DPD", 0)), "bal_30_89")
    bal_na = _share(df.assign(outstanding_balance=df["outstanding_balance"].where(
        df["non_accrual"] == 1, 0)), "bal_non_accrual")
    bal_crit = _share(df.assign(outstanding_balance=df["outstanding_balance"].where(
        df["risk_rating"] >= C.CRITICIZED_FROM_RATING, 0)), "bal_criticized")

    for extra in (bal_90, bal_3089, bal_na, bal_crit):
        out = out.merge(extra, on=by, how="left")

    # Balance-weighted average risk rating
    wtd = (df.assign(w=df["outstanding_balance"] * df["risk_rating"])
             .groupby(by)["w"].sum().reset_index(name="w_sum"))
    out = out.merge(wtd, on=by, how="left")
    out["wavg_risk_rating"] = (out["w_sum"] / out["total_balance"]).round(3)
    out = out.drop(columns=["w_sum"])

    for col in ["bal_90plus", "bal_30_89", "bal_non_accrual", "bal_criticized"]:
        out[col.replace("bal_", "pct_")] = (out[col] / out["total_balance"]).round(4)
    return out


def run() -> dict:
    panel = pd.read_csv(C.RAW / "portfolio_panel.csv")

    seg = _aggregate(panel, ["as_of_month", "month_index", "segment"])
    seg = seg.sort_values(["segment", "month_index"])
    # Month-over-month movement in key ratios
    for col in ["pct_90plus", "pct_non_accrual", "pct_criticized", "wavg_risk_rating"]:
        seg[f"{col}_mom"] = seg.groupby("segment")[col].diff().round(4)
    seg.to_csv(C.PROCESSED / "trend_segment.csv", index=False)

    port = _aggregate(panel, ["as_of_month", "month_index"]).sort_values("month_index")
    for col in ["pct_90plus", "pct_non_accrual", "pct_criticized", "wavg_risk_rating"]:
        port[f"{col}_mom"] = port[col].diff().round(4)
    port.to_csv(C.PROCESSED / "trend_portfolio.csv", index=False)

    # Concentration check against policy limits (latest month)
    latest_idx = panel["month_index"].max()
    latest_seg = seg[seg["month_index"] == latest_idx].copy()
    total_latest = latest_seg["total_balance"].sum()
    latest_seg["concentration"] = (latest_seg["total_balance"] / total_latest).round(4)
    latest_seg["limit"] = latest_seg["segment"].map(C.CONCENTRATION_LIMITS)
    latest_seg["headroom"] = (latest_seg["limit"] - latest_seg["concentration"]).round(4)
    breaches = latest_seg[latest_seg["concentration"] > latest_seg["limit"]]
    approaching = latest_seg[(latest_seg["concentration"] <= latest_seg["limit"]) &
                             (latest_seg["headroom"] <= 0.03)]

    latest_port = port[port["month_index"] == latest_idx].iloc[0]
    first_port = port[port["month_index"] == port["month_index"].min()].iloc[0]

    summary = {
        "as_of_month": str(latest_port["as_of_month"]),
        "months_of_history": int(latest_idx),
        "total_outstanding": float(latest_port["total_balance"]),
        "loan_count": int(latest_port["loan_count"]),
        "pct_90plus": float(latest_port["pct_90plus"]),
        "pct_non_accrual": float(latest_port["pct_non_accrual"]),
        "pct_criticized": float(latest_port["pct_criticized"]),
        "wavg_risk_rating": float(latest_port["wavg_risk_rating"]),
        "trend_vs_start": {
            "pct_90plus": round(float(latest_port["pct_90plus"] - first_port["pct_90plus"]), 4),
            "pct_non_accrual": round(float(latest_port["pct_non_accrual"] - first_port["pct_non_accrual"]), 4),
            "pct_criticized": round(float(latest_port["pct_criticized"] - first_port["pct_criticized"]), 4),
        },
        "concentration_breaches": breaches[["segment", "concentration", "limit"]].to_dict("records"),
        "concentration_approaching": approaching[["segment", "concentration", "limit", "headroom"]].to_dict("records"),
    }
    (C.OUTPUTS / "portfolio_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    print(f"Portfolio as of {summary['as_of_month']}:")
    print(f"  Total outstanding: ${summary['total_outstanding']/1e9:.2f}B "
          f"across {summary['loan_count']} loans")
    print(f"  90+ DPD:    {summary['pct_90plus']*100:.2f}%  "
          f"(MoM/start {summary['trend_vs_start']['pct_90plus']*100:+.2f}pp)")
    print(f"  Non-accrual:{summary['pct_non_accrual']*100:.2f}%  "
          f"(vs start {summary['trend_vs_start']['pct_non_accrual']*100:+.2f}pp)")
    print(f"  Criticized: {summary['pct_criticized']*100:.2f}%  "
          f"(vs start {summary['trend_vs_start']['pct_criticized']*100:+.2f}pp)")
    if summary["concentration_breaches"]:
        print(f"  Concentration BREACHES: {[b['segment'] for b in summary['concentration_breaches']]}")
    if summary["concentration_approaching"]:
        print(f"  Approaching limit: {[b['segment'] for b in summary['concentration_approaching']]}")
    return summary


if __name__ == "__main__":
    run()
