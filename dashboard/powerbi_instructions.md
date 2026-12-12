# Power BI version of the dashboard

The pipeline writes plain CSVs, so Power BI can sit directly on top of them for
an interactive version of the early-warning view. The static `outputs/dashboard.html`
is the quick look; Power BI is the drill-down.

## Data sources

Point Power BI at these files (Get Data > Text/CSV):

| File | Grain | Use for |
|------|-------|---------|
| `data/scores/watchlist.csv` | one row per loan (latest month) | watchlist table, band KPIs, reason codes |
| `data/processed/trend_segment.csv` | segment x month | trend lines and the segment heatmap |
| `data/processed/trend_portfolio.csv` | portfolio x month | headline trend lines and KPI cards |

All three refresh every time you run `python -m src.pipeline`, so in Power BI you
just hit Refresh.

## Suggested visuals

1. **KPI cards** (from `trend_portfolio.csv`, latest month): total outstanding,
   criticized %, 90+ DPD %, non-accrual %. Add the month-over-month delta columns
   (`pct_criticized_mom`, etc.) as the trend indicator.
2. **Line chart** (`trend_portfolio.csv`): `as_of_month` on the axis, with
   `pct_criticized`, `pct_90plus`, `pct_non_accrual` as values. This is the
   12-month early-warning trend.
3. **Heatmap / matrix** (`trend_segment.csv`, latest month): segment on rows,
   `pct_criticized` / `pct_90plus` / `pct_non_accrual` as values, conditional
   formatting red-to-green.
4. **Watchlist table** (`watchlist.csv`): sort by `deterioration_score` desc,
   color the `band` column, show `reason_1..3`. Add a slicer on `band` and
   `segment`.
5. **Concentration bar** (`trend_segment.csv`, latest month): segment balance
   share against the policy limit (hardcode limits from `config.py` or add a
   small reference table).

## Refresh

For a scheduled refresh, run the pipeline on a timer (Windows Task Scheduler or
cron) and enable scheduled refresh on the Power BI dataset against the same CSV
paths.
