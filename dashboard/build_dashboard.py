"""
Builds a single self-contained HTML dashboard from the pipeline outputs.

No server and no external libraries: the charts are inline SVG and the styling
is inline CSS, so outputs/dashboard.html opens with a double-click. This is the
quick-look view; see powerbi_instructions.md to point Power BI at the same CSVs
for the interactive version.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402

BAND_COLOR = {"Red": "#c0392b", "Amber": "#d08700", "Green": "#2e7d52"}
INK = "#1f2733"
MUTED = "#6b7785"
ACCENT = "#2f6fb0"
GRID = "#e6e9ee"


def _fmt_usd(x: float) -> str:
    if x >= 1e9:
        return f"${x/1e9:.2f}B"
    if x >= 1e6:
        return f"${x/1e6:.1f}M"
    return f"${x:,.0f}"


def _line_chart(port: pd.DataFrame) -> str:
    """Three-series 12-month trend as inline SVG (percent scale)."""
    w, h = 620, 240
    pad_l, pad_r, pad_t, pad_b = 46, 16, 16, 34
    series = [
        ("pct_criticized", "Criticized %", "#8e44ad"),
        ("pct_90plus", "90+ DPD %", "#c0392b"),
        ("pct_non_accrual", "Non-accrual %", "#d08700"),
    ]
    months = port["as_of_month"].tolist()
    n = len(months)
    ymax = max(0.001, max(port[c].max() for c, _, _ in series)) * 1.15

    def X(i):
        return pad_l + (w - pad_l - pad_r) * (i / max(1, n - 1))

    def Y(v):
        return pad_t + (h - pad_t - pad_b) * (1 - v / ymax)

    parts = [f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
             f'aria-label="12-month portfolio risk trend">']
    # gridlines + y labels
    for gy in range(5):
        v = ymax * gy / 4
        y = Y(v)
        parts.append(f'<line x1="{pad_l}" y1="{y:.1f}" x2="{w-pad_r}" y2="{y:.1f}" '
                     f'stroke="{GRID}" stroke-width="1"/>')
        parts.append(f'<text x="{pad_l-6}" y="{y+3:.1f}" text-anchor="end" '
                     f'font-size="10" fill="{MUTED}">{v*100:.1f}%</text>')
    # x labels (first, mid, last)
    for i in [0, n // 2, n - 1]:
        parts.append(f'<text x="{X(i):.1f}" y="{h-10}" text-anchor="middle" '
                     f'font-size="10" fill="{MUTED}">{months[i][:7]}</text>')
    # lines
    for col, _, color in series:
        pts = " ".join(f"{X(i):.1f},{Y(port[col].iloc[i]):.1f}" for i in range(n))
        parts.append(f'<polyline points="{pts}" fill="none" stroke="{color}" '
                     f'stroke-width="2.4"/>')
        cx, cy = X(n - 1), Y(port[col].iloc[-1])
        parts.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="3.2" fill="{color}"/>')
    parts.append("</svg>")
    # legend
    legend = " ".join(
        f'<span class="lg"><i style="background:{c}"></i>{lbl}</span>'
        for _, lbl, c in series
    )
    return f'<div class="chart">{"".join(parts)}</div><div class="legend">{legend}</div>'


def _segment_table(seg_latest: pd.DataFrame) -> str:
    rows = []
    for _, r in seg_latest.sort_values("pct_criticized", ascending=False).iterrows():
        conc = r["total_balance"] / seg_latest["total_balance"].sum()
        limit = C.CONCENTRATION_LIMITS.get(r["segment"], 0)
        over = conc > limit
        conc_cell = (f'<span class="{"bad" if over else ""}">{conc*100:.1f}% '
                     f'<small>/ {limit*100:.0f}%</small></span>')
        rows.append(
            f"<tr><td>{r['segment']}</td>"
            f"<td class='num'>{_fmt_usd(r['total_balance'])}</td>"
            f"<td class='num'>{conc_cell}</td>"
            f"<td class='num'>{r['pct_criticized']*100:.1f}%</td>"
            f"<td class='num'>{r['pct_90plus']*100:.1f}%</td>"
            f"<td class='num'>{r['pct_non_accrual']*100:.1f}%</td>"
            f"<td class='num'>{r['wavg_risk_rating']:.2f}</td></tr>"
        )
    return (
        "<table><thead><tr><th>Segment</th><th class='num'>Balance</th>"
        "<th class='num'>Concentration</th><th class='num'>Criticized</th>"
        "<th class='num'>90+ DPD</th><th class='num'>Non-accrual</th>"
        "<th class='num'>Wtd rating</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


def _watchlist_table(wl: pd.DataFrame, n: int = 20) -> str:
    rows = []
    for _, r in wl.head(n).iterrows():
        reasons = ", ".join([x for x in [r.get("reason_1"), r.get("reason_2")] if isinstance(x, str) and x])
        reasons = reasons[:1].upper() + reasons[1:]  # capitalize first letter
        color = BAND_COLOR.get(r["band"], MUTED)
        rows.append(
            f"<tr><td><span class='pill' style='background:{color}'>{r['band']}</span></td>"
            f"<td class='num'><b>{r['deterioration_score']:.0f}</b></td>"
            f"<td>{r['borrower']}<br><small>{r['loan_id']} &middot; {r['segment']}</small></td>"
            f"<td class='num'>{_fmt_usd(r['outstanding_balance'])}</td>"
            f"<td>{int(r['risk_rating'])} {r['rating_category']}</td>"
            f"<td>{r['delinquency_bucket']}</td>"
            f"<td><small>{reasons}</small></td></tr>"
        )
    return (
        "<table><thead><tr><th>Early-warning (EW)</th><th class='num'>EW Score</th><th>Borrower</th>"
        "<th class='num'>Exposure</th><th>Rating</th><th>Delinquency</th>"
        "<th>Top drivers</th></tr></thead><tbody>"
        + "".join(rows) + "</tbody></table>"
    )


CSS = """
* { box-sizing: border-box; }
body { font-family: -apple-system, Segoe UI, Roboto, Helvetica, Arial, sans-serif;
  color: #1f2733; margin: 0; background: #f4f6f9; }
.wrap { max-width: 1080px; margin: 0 auto; padding: 28px 22px 60px; }
h1 { font-size: 22px; margin: 0 0 2px; }
.sub { color: #6b7785; font-size: 13px; margin-bottom: 22px; }
.tiles { display: grid; grid-template-columns: repeat(4, 1fr); gap: 14px; margin-bottom: 26px; }
.tile { background: #fff; border: 1px solid #e6e9ee; border-radius: 10px; padding: 16px; }
.tile .k { font-size: 24px; font-weight: 700; }
.tile .l { font-size: 12px; color: #6b7785; margin-top: 4px; }
.tile .d { font-size: 12px; margin-top: 6px; font-weight: 600; }
.up { color: #c0392b; } .down { color: #2e7d52; }
.card { background: #fff; border: 1px solid #e6e9ee; border-radius: 10px; padding: 18px 18px 8px; margin-bottom: 22px; }
.card h2 { font-size: 15px; margin: 0 0 14px; }
.grid2 { display: grid; grid-template-columns: 1.1fr 1fr; gap: 22px; }
table { width: 100%; border-collapse: collapse; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid #eef1f4; vertical-align: top; }
th { font-size: 11px; text-transform: uppercase; letter-spacing: .03em; color: #6b7785; }
td.num, th.num { text-align: left; }
small { color: #6b7785; }
.pill { color: #fff; border-radius: 20px; padding: 2px 10px; font-size: 11px; font-weight: 700; }
.bad { color: #c0392b; font-weight: 700; }
.chart { margin-top: 4px; }
.legend { font-size: 12px; color: #6b7785; margin: 6px 0 10px; }
.lg { margin-right: 16px; } .lg i { display: inline-block; width: 11px; height: 11px; border-radius: 2px; margin-right: 5px; vertical-align: middle; }
.foot { color: #6b7785; font-size: 11px; margin-top: 10px; }
@media (max-width: 820px) { .tiles { grid-template-columns: repeat(2,1fr);} .grid2 { grid-template-columns: 1fr; } }
"""


def run() -> Path:
    summary = json.loads((C.OUTPUTS / "portfolio_summary.json").read_text())
    metrics = json.loads((C.OUTPUTS / "model_metrics.json").read_text())
    wl = pd.read_csv(C.SCORES / "watchlist.csv")
    port = pd.read_csv(C.PROCESSED / "trend_portfolio.csv")
    seg = pd.read_csv(C.PROCESSED / "trend_segment.csv")
    seg_latest = seg[seg["month_index"] == seg["month_index"].max()]

    t = summary["trend_vs_start"]

    def delta(v):
        cls = "up" if v > 0 else "down"
        arrow = "▲" if v > 0 else "▼"
        return f'<div class="d {cls}">{arrow} {abs(v)*100:.2f}pp vs start</div>'

    tiles = f"""
    <div class="tiles">
      <div class="tile"><div class="k">{_fmt_usd(summary['total_outstanding'])}</div>
        <div class="l">Total outstanding &middot; {summary['loan_count']} loans</div></div>
      <div class="tile"><div class="k">{summary['pct_criticized']*100:.1f}%</div>
        <div class="l">Criticized / classified</div>{delta(t['pct_criticized'])}</div>
      <div class="tile"><div class="k">{summary['pct_90plus']*100:.2f}%</div>
        <div class="l">90+ days past due</div>{delta(t['pct_90plus'])}</div>
      <div class="tile"><div class="k">{summary['pct_non_accrual']*100:.2f}%</div>
        <div class="l">Non-accrual</div>{delta(t['pct_non_accrual'])}</div>
    </div>"""

    red = int((wl["band"] == "Red").sum())
    amber = int((wl["band"] == "Amber").sum())
    lr = metrics["logistic_regression"]["roc_auc"]
    gb = metrics["gradient_boosting"]["roc_auc"]

    html = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width, initial-scale=1'>"
        "<title>Credit Early-Warning Dashboard</title>"
        f"<style>{CSS}</style></head><body><div class='wrap'>"
        "<h1>AI Credit Early-Warning System</h1>"
        f"<div class='sub'>Portfolio as of {summary['as_of_month']} &middot; "
        f"{summary['months_of_history']}-month trend &middot; "
        f"model held-out ROC-AUC: logistic {lr:.2f}, gradient boosting {gb:.2f}</div>"
        + tiles
        + "<div class='grid2'>"
        + f"<div class='card'><h2>12-month portfolio risk trend</h2>{_line_chart(port)}</div>"
        + f"<div class='card'><h2>Watchlist summary</h2>"
          f"<div class='tiles' style='grid-template-columns:repeat(2,1fr)'>"
          f"<div class='tile'><div class='k' style='color:{BAND_COLOR['Red']}'>{red}</div>"
          f"<div class='l'>Red (top 5% by score)</div></div>"
          f"<div class='tile'><div class='k' style='color:{BAND_COLOR['Amber']}'>{amber}</div>"
          f"<div class='l'>Amber (next 15%)</div></div></div>"
          f"<p class='foot'>Each flagged loan carries plain-English reason codes and a "
          f"generated credit-watch memo (see outputs/credit_watch_memos.md).</p></div>"
        + "</div>"
        + f"<div class='card'><h2>Segment view (latest month)</h2>{_segment_table(seg_latest)}</div>"
        + f"<div class='card'><h2>Top 20 watchlist</h2>{_watchlist_table(wl)}"
          f"<p class='foot'>Early-warning score is the modeled probability a loan "
          f"deteriorates next month, not its current rating, so a currently-Pass loan "
          f"can rank high if its trajectory is worsening. Reason codes come from the "
          f"model's per-loan feature contributions. Synthetic data.</p></div>"
        + "</div></body></html>"
    )

    out = C.OUTPUTS / "dashboard.html"
    out.write_text(html, encoding="utf-8")
    print(f"Dashboard -> {out}")
    return out


if __name__ == "__main__":
    run()
