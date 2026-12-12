"""
Central configuration for the AI Credit Early-Warning System.

Everything domain-specific lives here so the pipeline stays readable and the
thresholds are easy to defend in an interview. The loan segments, risk-rating
scale, and delinquency buckets below are standard US commercial-banking
concepts (FFIEC / regulatory call-report categories), not proprietary to any
employer. All data used by this project is synthetic.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
SCORES = DATA / "scores"
MEMOS = DATA / "memos"
OUTPUTS = ROOT / "outputs"

for _p in (RAW, PROCESSED, SCORES, MEMOS, OUTPUTS):
    _p.mkdir(parents=True, exist_ok=True)

# Where the pipeline reads the portfolio panel from. By default it is the
# generated synthetic file; point it at a real exported portfolio with
# `pipeline --input your_file.csv` (which sets CEWS_PANEL for the run). The
# file must carry the columns in PANEL_REQUIRED_COLUMNS below.
DEFAULT_PANEL = RAW / "portfolio_panel.csv"


def panel_path() -> Path:
    """Resolve the portfolio panel to read: CEWS_PANEL override, else default."""
    override = os.environ.get("CEWS_PANEL")
    return Path(override) if override else DEFAULT_PANEL


# The schema a portfolio panel must satisfy to run through the pipeline. One row
# per loan per month. The generated synthetic file at data/raw/portfolio_panel.csv
# is itself a valid example of this format.
PANEL_REQUIRED_COLUMNS = [
    "loan_id",             # stable loan identifier (same across months)
    "borrower",            # borrower name
    "segment",             # one of SEGMENTS
    "industry",
    "region",
    "as_of_month",         # YYYY-MM-DD of the month-end snapshot
    "month_index",         # 1..N, increasing with time per loan
    "outstanding_balance", # dollars
    "commitment",          # dollars
    "interest_rate",       # percent
    "risk_rating",         # integer on the RISK_RATINGS scale (higher = worse)
    "rating_category",     # label for the rating (e.g. Pass, Substandard)
    "dpd",                 # days past due (integer)
    "delinquency_bucket",  # one of DELINQUENCY_BUCKETS
    "non_accrual",         # 0 or 1
    "utilization",         # drawn / commitment, 0..~1
    "covenant_status",     # ok | watch | breach
]

# ---------------------------------------------------------------------------
# Portfolio taxonomy
# ---------------------------------------------------------------------------
# The seven commercial loan segments this system monitors.
SEGMENTS = [
    "C&I",            # Commercial & Industrial
    "CRE",            # Commercial Real Estate
    "Construction",
    "Consumer",
    "Consumer Solar",
    "Multifamily",
    "Residential",
]

# Approximate share of the portfolio by segment (sums to 1.0). Loosely shaped
# like a real commercial book: C&I and CRE heavy.
SEGMENT_WEIGHTS = {
    "C&I": 0.26,
    "CRE": 0.24,
    "Construction": 0.10,
    "Consumer": 0.08,
    "Consumer Solar": 0.07,
    "Multifamily": 0.15,
    "Residential": 0.10,
}

# ---------------------------------------------------------------------------
# Risk-rating scale (CRR 1-9)
# ---------------------------------------------------------------------------
# Higher number = worse credit. Categories follow standard regulatory language.
RISK_RATINGS = {
    1: "Pass",
    2: "Pass",
    3: "Pass",
    4: "Pass",
    5: "Pass",
    6: "Pass-Watch",
    7: "Special Mention",
    8: "Substandard",
    9: "Doubtful",
}

# A loan is "criticized/classified" once it hits Special Mention or worse.
CRITICIZED_FROM_RATING = 7

# ---------------------------------------------------------------------------
# Delinquency buckets (days past due)
# ---------------------------------------------------------------------------
def delinquency_bucket(dpd: int) -> str:
    if dpd <= 0:
        return "Current"
    if dpd < 30:
        return "1-29 DPD"
    if dpd < 90:
        return "30-89 DPD"
    return "90+ DPD"


DELINQUENCY_BUCKETS = ["Current", "1-29 DPD", "30-89 DPD", "90+ DPD"]

# ---------------------------------------------------------------------------
# Early-warning definition
# ---------------------------------------------------------------------------
# A loan "deteriorates" in a given month if ANY of these happen versus the
# prior month. This is the label the model learns to predict one month ahead.
#   - risk rating is downgraded (number goes up)
#   - it enters 90+ days past due
#   - it goes on non-accrual
# This mirrors how a credit-risk team defines an early-warning event.

# Watchlist banding by relative risk-score percentile. A credit team reviews a
# capacity-sized queue, so the worst-ranked loans are Red, the next tier Amber,
# regardless of the absolute probability level in any given month.
#   Red   = top 5% of the book by model score
#   Amber = next 15%
#   Green = the rest
WATCHLIST_RED_PCTL = 0.95
WATCHLIST_AMBER_PCTL = 0.80

# ---------------------------------------------------------------------------
# Concentration limits (policy thresholds, as % of total portfolio)
# ---------------------------------------------------------------------------
# Used by the trend engine to flag segments approaching policy ceilings.
CONCENTRATION_LIMITS = {
    "C&I": 0.30,
    "CRE": 0.30,
    "Construction": 0.12,
    "Consumer": 0.12,
    "Consumer Solar": 0.10,
    "Multifamily": 0.20,
    "Residential": 0.15,
}

# ---------------------------------------------------------------------------
# Simulation settings
# ---------------------------------------------------------------------------
N_LOANS = 600          # number of distinct loans in the synthetic portfolio
N_MONTHS = 12          # months of history (mirrors a 12-month trend analysis)
RANDOM_SEED = 42
