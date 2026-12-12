"""
Synthetic commercial-loan portfolio generator.

Produces a 12-month panel (one row per loan per month) with realistic credit
dynamics: most loans stay healthy, a minority drift into stress through rising
delinquency, rising utilization, rating downgrades, covenant breaches, and
eventually non-accrual. The drift is driven by a hidden per-loan "stress"
factor so that the trailing trends genuinely predict next-month deterioration.
That is what gives the model something real to learn.

No real borrower, bank, or portfolio data is used anywhere. Run:

    python -m src.generate_data
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402

rng = np.random.default_rng(C.RANDOM_SEED)

INDUSTRIES = [
    "Manufacturing", "Healthcare", "Technology", "Retail", "Hospitality",
    "Energy", "Logistics", "Professional Services", "Food & Beverage",
    "Real Estate", "Education", "Construction Services",
]
REGIONS = ["Northeast", "Southeast", "Midwest", "Southwest", "West"]

_ADJ = ["Summit", "Harbor", "Granite", "Cedar", "Atlas", "Beacon", "Keystone",
        "Pioneer", "Vanguard", "Meridian", "Crestline", "Ironwood", "Bluewater",
        "Northbridge", "Riverstone", "Oakfield", "Silverpeak", "Brightway"]
_NOUN = ["Holdings", "Partners", "Industries", "Group", "Enterprises", "Capital",
         "Properties", "Logistics", "Systems", "Developments", "Ventures",
         "Manufacturing", "Solar", "Residences", "Builders", "Trading Co"]


def _borrower_name() -> str:
    return f"{rng.choice(_ADJ)} {rng.choice(_NOUN)}"


def _choose_segments(n: int) -> np.ndarray:
    segs = list(C.SEGMENT_WEIGHTS.keys())
    probs = np.array([C.SEGMENT_WEIGHTS[s] for s in segs], dtype=float)
    probs /= probs.sum()
    return rng.choice(segs, size=n, p=probs)


def _build_static(n: int) -> pd.DataFrame:
    segs = _choose_segments(n)
    # Commitment size varies by segment (CRE / Construction / Multifamily larger).
    base_size = {
        "C&I": 4.0, "CRE": 9.0, "Construction": 7.0, "Consumer": 0.4,
        "Consumer Solar": 0.3, "Multifamily": 11.0, "Residential": 0.8,
    }
    commitments = np.array([
        max(0.05, rng.lognormal(mean=np.log(base_size[s]), sigma=0.6))
        for s in segs
    ]) * 1_000_000  # dollars

    start = pd.Timestamp("2026-11-01") - pd.DateOffset(months=C.N_MONTHS - 1)
    orig_offsets = rng.integers(6, 96, size=n)  # 6 months to 8 years before start
    orig_dates = [start - pd.DateOffset(months=int(o)) for o in orig_offsets]

    return pd.DataFrame({
        "loan_id": [f"L{idx:05d}" for idx in range(1, n + 1)],
        "borrower": [_borrower_name() for _ in range(n)],
        "segment": segs,
        "industry": rng.choice(INDUSTRIES, size=n),
        "region": rng.choice(REGIONS, size=n),
        "origination_date": [d.date().isoformat() for d in orig_dates],
        "commitment": commitments.round(0),
        "interest_rate": (rng.normal(7.5, 1.4, size=n)).clip(3.5, 13.0).round(3),
        # Hidden stress factor as a mixture: about 8% of the book is a genuinely
        # stressed tail that tends to spiral, the rest is healthy and stable.
        # This is what the model learns to separate, and it keeps portfolio
        # ratios realistic.
        "_stress": np.where(
            rng.random(n) < 0.08,
            rng.uniform(0.30, 0.70, size=n),
            rng.beta(1.1, 40.0, size=n),
        ),
    })


def _simulate(static: pd.DataFrame) -> pd.DataFrame:
    n = len(static)
    months = [
        (pd.Timestamp("2026-11-01") - pd.DateOffset(months=C.N_MONTHS - 1 - k))
        for k in range(C.N_MONTHS)
    ]

    # Initial state: a healthy book, mostly Pass and current.
    rating = np.clip(rng.normal(3.0, 0.9, size=n).round().astype(int), 1, 6)
    dpd = np.zeros(n, dtype=int)
    non_accrual = np.zeros(n, dtype=int)
    utilization = rng.uniform(0.35, 0.80, size=n)
    stress = static["_stress"].to_numpy()

    rows = []
    for k, m in enumerate(months):
        # Monthly hazard of a worsening step scales with hidden stress and with
        # how bad the loan already is (momentum). Kept low so the portfolio only
        # drifts gradually, the way a real book does.
        # Momentum: once a loan starts slipping (rating above Pass), the hazard
        # climbs, so distressed credits spiral the way they do in a real book.
        severity = (rating - 3).clip(min=0) / 5.0
        hazard = (0.003 + 0.38 * stress + 0.08 * severity).clip(0, 0.6)
        worsen = rng.random(n) < hazard
        improve = (rng.random(n) < 0.12) & (~worsen)

        # Delinquency moves, in gradual steps so 90+ is reached only after a run
        # of bad months, not in one jump.
        dpd = dpd.copy()
        dpd[worsen] += rng.integers(12, 32, size=worsen.sum())
        dpd[improve] = np.maximum(0, dpd[improve] - rng.integers(15, 35, size=improve.sum()))
        dpd = dpd.clip(0, 240)

        # Utilization creep when worsening (drawing down lines under stress)
        utilization = utilization.copy()
        utilization[worsen] += rng.uniform(0.015, 0.05, size=worsen.sum())
        utilization[improve] -= rng.uniform(0.01, 0.03, size=improve.sum())
        utilization = utilization.clip(0.05, 1.05)

        # Rating migration: downgrade when worsening, occasional cure on improve
        rating = rating.copy()
        downgrade = worsen & (rng.random(n) < 0.50)
        rating[downgrade] += 1
        upgrade = improve & (rng.random(n) < 0.25) & (rating > 1)
        rating[upgrade] -= 1
        rating = rating.clip(1, 9)

        # Coherence: a materially past-due loan cannot stay Pass-rated. Enforce a
        # rating floor driven by delinquency, the way a real credit team would.
        floor = np.ones(n, dtype=int)
        floor = np.where(dpd >= 30, 6, floor)
        floor = np.where(dpd >= 60, 7, floor)
        floor = np.where(dpd >= 90, 8, floor)
        rating = np.maximum(rating, floor).clip(1, 9)

        # Non-accrual only for deeply delinquent, badly rated loans
        new_na = (dpd >= 90) & (rating >= 8) & (rng.random(n) < 0.30)
        non_accrual = np.where(new_na, 1, non_accrual)
        non_accrual = np.where((dpd == 0) & (rating <= 6), 0, non_accrual)

        # Covenant status
        cov = np.full(n, "ok", dtype=object)
        cov[(utilization > 0.92) | (rating == 7)] = "watch"
        cov[(rating >= 8) | (dpd >= 90)] = "breach"

        # Outstanding balance = utilization * commitment (amortizing slightly)
        commit = static["commitment"].to_numpy()
        amort = 1.0 - 0.004 * k
        outstanding = (utilization * commit * amort).round(0)

        cats = np.array([C.RISK_RATINGS[int(r)] for r in rating])
        buckets = np.array([C.delinquency_bucket(int(d)) for d in dpd])

        frame = pd.DataFrame({
            "loan_id": static["loan_id"],
            "as_of_month": m.date().isoformat(),
            "month_index": k + 1,
            "outstanding_balance": outstanding,
            "risk_rating": rating,
            "rating_category": cats,
            "dpd": dpd,
            "delinquency_bucket": buckets,
            "non_accrual": non_accrual,
            "utilization": utilization.round(4),
            "covenant_status": cov,
        })
        rows.append(frame)

    panel = pd.concat(rows, ignore_index=True)
    static_cols = static.drop(columns=["_stress"])
    panel = panel.merge(static_cols, on="loan_id", how="left")
    ordered = [
        "loan_id", "borrower", "segment", "industry", "region",
        "origination_date", "commitment", "interest_rate",
        "as_of_month", "month_index", "outstanding_balance",
        "risk_rating", "rating_category", "dpd", "delinquency_bucket",
        "non_accrual", "utilization", "covenant_status",
    ]
    return panel[ordered].sort_values(["loan_id", "month_index"]).reset_index(drop=True)


def main() -> None:
    static = _build_static(C.N_LOANS)
    panel = _simulate(static)
    out = C.RAW / "portfolio_panel.csv"
    panel.to_csv(out, index=False)

    latest = panel[panel["month_index"] == C.N_MONTHS]
    print(f"Wrote {len(panel):,} loan-month rows for {C.N_LOANS} loans "
          f"over {C.N_MONTHS} months -> {out}")
    print(f"Latest month: {latest['as_of_month'].iloc[0]}")
    print(f"  Total outstanding: ${latest['outstanding_balance'].sum()/1e9:.2f}B")
    print(f"  Criticized/classified (rating 7+): "
          f"{(latest['risk_rating'] >= C.CRITICIZED_FROM_RATING).mean()*100:.1f}%")
    print(f"  Non-accrual: {latest['non_accrual'].mean()*100:.1f}%")
    print(f"  90+ DPD: {(latest['delinquency_bucket'] == '90+ DPD').mean()*100:.1f}%")


if __name__ == "__main__":
    main()
