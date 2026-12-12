# AI Credit Early-Warning System

An end-to-end, fully automated early-warning system for a commercial loan
portfolio. It scores every loan for the probability of credit deterioration in
the next month, explains why each flagged loan was raised, auto-generates a
plain-English credit-watch memo for the ones that matter, and rolls the whole
book up into a 12-month trend and concentration dashboard.

It is the software and machine-learning version of a manual, Excel-based
delinquency and non-accrual trend analysis: the kind a credit-risk team uses to
spot stress across a portfolio before the headline metrics move.

> All data in this project is synthetic. No real borrower, bank, or portfolio
> data is used anywhere. The loan segments, risk-rating scale, delinquency
> buckets, and regulatory concepts are standard US commercial-banking
> categories.

## Why this exists

I built this because I believe trouble caught early is trouble you still have a chance to fix.

In credit, by the time the headline numbers move, it is often too late, a business is already in deep, and that is when support gets pulled away, right when it is needed most. I wanted to build something that catches the early signs, a month ahead, even imperfectly, so there is still time to act.

Nothing here is 100 percent certain. No prediction ever is. But even a warning that is only partly right gives a company, and the bank standing beside it, a fighting chance: time to step in, work together, and help the business recover instead of fail. A company that comes back up keeps its people, keeps its doors open, and keeps its access to credit for the future.

That is the heart behind the code. Not just to flag risk, but to give people a chance to come through it.

## What it does

1. **Monitors** a 600-loan commercial portfolio across 7 standard segments
   (C&I, CRE, Construction, Consumer, Consumer Solar, Multifamily, Residential)
   over 12 months of history.
2. **Scores** each loan for the probability of deterioration next month, where
   deterioration means a risk-rating downgrade, newly entering 90+ days past due,
   or newly going on non-accrual.
3. **Explains** every flag with per-loan reason codes drawn from the model's own
   feature contributions, so each entry on the watchlist answers "why".
4. **Writes** a short credit-watch memo for each flagged loan, using the Claude
   API when available and a deterministic template otherwise.
5. **Reports** the portfolio's 12-month trend, segment heatmap, and concentration
   against policy limits in a self-contained HTML dashboard.

## The model

- **Primary model: logistic regression** on standardized features. It is chosen
  because in credit risk every flag has to be explainable, and a logistic model
  gives signed, per-loan feature contributions that translate directly into
  reason codes.
- **Benchmark: gradient boosting**, trained alongside purely to confirm the
  choice. On this data the logistic model generalizes better on the rare
  deterioration class, which is exactly why it is the one used for scoring.
- **Leakage-safe evaluation**: the train/test split is by loan (GroupShuffleSplit),
  so the same borrower never appears in both sets and the model cannot "remember"
  a loan across months.

The features are not just the loan's current state but its recent trajectory:
3-month changes in days past due, utilization, and balance; risk-rating
migration; trailing downgrade counts; and months spent criticized. Those
trajectory features are what let the system warn ahead of time rather than just
describe the present.

Reported metrics (held-out loans) are written to `outputs/model_metrics.json`
on every run.

## Architecture

```
config.py                  portfolio taxonomy, risk scale, thresholds
src/
  generate_data.py         synthetic 12-month portfolio panel generator
  features.py              trajectory features + one-month-ahead label
  model.py                 explainable scoring model + reason codes
  trend.py                 12-month trend and concentration engine
  memo.py                  LLM credit-watch memo generator (Claude + fallback)
  pipeline.py              end-to-end orchestrator / auto-refresh entry point
dashboard/
  build_dashboard.py       self-contained HTML dashboard
  powerbi_instructions.md  connect Power BI to the same output CSVs
data/                      generated panel, processed trends, scores, memos
outputs/                   dashboard.html, memos, metrics, portfolio summary
```

## Quick start

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

# Full run: generate data, score, write memos, build dashboard
python -m src.pipeline --regenerate-data
```

Then open `outputs/dashboard.html`.

Re-score and refresh on the existing data (no regeneration):

```bash
python -m src.pipeline
```

### Run it on your own portfolio

The synthetic data is only the default. Point the pipeline at a real exported
portfolio and the whole thing (scoring, reason codes, memos, dashboard) runs on
your numbers, no code changes:

```bash
python -m src.pipeline --input path/to/your_portfolio.csv
```

The file must be one row per loan per month and carry the columns listed under
Data format below. The pipeline validates the file first and tells you exactly
which columns are missing before it does anything, so a wrong file fails fast
and clearly instead of producing a misleading dashboard.

### Using the Claude API for memos (optional)

By default the memos are generated from a deterministic template, so the project
runs with no key and no cost. To use the Claude API instead:

```bash
export ANTHROPIC_API_KEY=your_key      # Windows: set ANTHROPIC_API_KEY=your_key
export CEWS_MODEL=claude-sonnet-5-5    # optional, this is the default
python -m src.pipeline
```

The memo prompt is grounded strictly in the structured facts for each loan, with
an explicit instruction not to invent any number or detail that is not provided.

## Data format

To run on a real portfolio (`--input your_file.csv`), provide a CSV with **one
row per loan per month** and these columns. The generated file at
`data/raw/portfolio_panel.csv` is itself a valid example to copy the shape from.

| Column | Meaning |
|--------|---------|
| `loan_id` | Stable loan identifier, the same across its months |
| `borrower` | Borrower name |
| `segment` | Loan segment (e.g. C&I, CRE, Construction, Multifamily, Residential, Consumer) |
| `industry` | Borrower industry |
| `region` | Geographic region |
| `as_of_month` | Month-end snapshot date, `YYYY-MM-DD` |
| `month_index` | 1, 2, 3 ... increasing with time for each loan |
| `outstanding_balance` | Current outstanding, in dollars |
| `commitment` | Total committed amount, in dollars |
| `interest_rate` | Rate, in percent |
| `risk_rating` | Internal risk rating as an integer, higher = worse |
| `rating_category` | Rating label (e.g. Pass, Special Mention, Substandard) |
| `dpd` | Days past due, integer |
| `delinquency_bucket` | Current, 1-29 DPD, 30-89 DPD, or 90+ DPD |
| `non_accrual` | 1 if on non-accrual, else 0 |
| `utilization` | Drawn / commitment, roughly 0 to 1 |
| `covenant_status` | ok, watch, or breach |

The risk-rating scale, delinquency buckets, and concentration limits live in
`config.py`, so you can tune them to your own policy without touching the model.

## Outputs

| File | What it is |
|------|------------|
| `outputs/dashboard.html` | one-page portfolio early-warning dashboard |
| `data/scores/watchlist.csv` | every loan scored and banded, with reason codes |
| `outputs/credit_watch_memos.md` | generated memos for the flagged loans |
| `data/processed/trend_*.csv` | 12-month trend, portfolio and by segment |
| `outputs/model_metrics.json` | held-out model performance |
| `outputs/portfolio_summary.json` | latest-month headline numbers |

## Roadmap

- Plug in a real public dataset (for example Lending Club) behind the same
  feature and scoring interface.
- Add SHAP values as a second explainability view alongside the reason codes.
- Add probability calibration and a backtest of the watchlist against realized
  outcomes.
