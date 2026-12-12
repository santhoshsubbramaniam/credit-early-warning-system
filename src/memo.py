"""
LLM credit-watch memo generator.

For each flagged loan, turns the structured score, reason codes, and trend
context into a short plain-English credit-watch memo, the kind a credit officer
would skim before a portfolio review.

Two modes, chosen automatically:
  * If ANTHROPIC_API_KEY is set, it calls the Claude API. The prompt is grounded
    strictly in the structured facts passed in, with an explicit instruction not
    to invent any number or fact that is not provided. That grounding is the
    whole point: the model phrases, it does not fabricate.
  * Otherwise it uses a deterministic template, so the project runs end to end
    with no API key and no cost.

Model id is read from CEWS_MODEL (default: claude-sonnet-5-5).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402

MODEL = os.environ.get("CEWS_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = (
    "You are a commercial credit-risk analyst drafting a brief internal "
    "credit-watch memo. Write in plain, professional English for a credit "
    "officer. Use ONLY the facts provided in the data block. Do not invent any "
    "number, borrower detail, event, or cause that is not given. If something is "
    "not in the data, do not mention it. Keep it to 120-160 words: one short "
    "paragraph on what changed and why it was flagged, then 2-3 bullet "
    "recommended actions. Do not use em dashes."
)


def _facts_block(row: pd.Series) -> str:
    reasons = [r for r in [row.get("reason_1"), row.get("reason_2"),
                           row.get("reason_3")] if r]
    return (
        f"Loan ID: {row['loan_id']}\n"
        f"Borrower: {row['borrower']}\n"
        f"Segment: {row['segment']} ({row['industry']}, {row['region']})\n"
        f"Outstanding balance: ${row['outstanding_balance']:,.0f}\n"
        f"Line utilization: {row['utilization']*100:.0f}%\n"
        f"Risk rating: {row['risk_rating']} ({row['rating_category']})\n"
        f"Delinquency: {row['delinquency_bucket']} ({int(row['dpd'])} days past due)\n"
        f"Non-accrual: {'Yes' if int(row['non_accrual'])==1 else 'No'}\n"
        f"Deterioration score (next month): {row['deterioration_score']:.0f}/100 "
        f"({row['band']})\n"
        f"Top risk drivers: {', '.join(reasons)}\n"
        f"As of: {row['as_of_month']}"
    )


def _template_memo(row: pd.Series) -> str:
    reasons = [r for r in [row.get("reason_1"), row.get("reason_2"),
                           row.get("reason_3")] if r]
    reason_txt = "; ".join(reasons) if reasons else "an elevated overall risk profile"
    na = ", on non-accrual," if int(row["non_accrual"]) == 1 else ""
    body = (
        f"{row['borrower']} ({row['loan_id']}), a {row['segment']} exposure of "
        f"${row['outstanding_balance']:,.0f} in {row['industry']}, has been flagged "
        f"{row['band']} with a next-month deterioration score of "
        f"{row['deterioration_score']:.0f}/100. The loan is currently rated "
        f"{row['risk_rating']} ({row['rating_category']}){na} and sits in the "
        f"{row['delinquency_bucket']} bucket at {int(row['dpd'])} days past due, with "
        f"utilization at {row['utilization']*100:.0f}%. It was flagged primarily on "
        f"{reason_txt}."
    )
    actions = [
        "Pull the latest borrower financials and confirm the drivers above.",
        "Review covenant status and recent payment history for the account.",
    ]
    if row["band"] == "Red":
        actions.append("Escalate to the portfolio review and consider a rating action.")
    else:
        actions.append("Add to the active watch list and re-check next cycle.")
    return body + "\n\n" + "\n".join(f"- {a}" for a in actions)


def _claude_memo(row: pd.Series) -> str:
    import anthropic  # imported lazily so offline runs need no SDK call
    client = anthropic.Anthropic()
    msg = client.messages.create(
        model=MODEL,
        max_tokens=500,
        system=SYSTEM_PROMPT,
        messages=[{
            "role": "user",
            "content": (
                "Draft a credit-watch memo from this data block. Use only these "
                "facts.\n\n<data>\n" + _facts_block(row) + "\n</data>"
            ),
        }],
    )
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


def generate_one(row: pd.Series) -> tuple[str, str]:
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return _claude_memo(row), "claude"
        except Exception as e:  # fall back gracefully, never crash the pipeline
            print(f"  [memo] Claude call failed for {row['loan_id']} ({e}); "
                  f"using template.")
    return _template_memo(row), "template"


def run(top_n: int = 5) -> list[Path]:
    watchlist = pd.read_csv(C.SCORES / "watchlist.csv")
    flagged = watchlist[watchlist["band"].isin(["Red", "Amber"])].head(top_n)
    if flagged.empty:
        flagged = watchlist.head(top_n)

    written: list[Path] = []
    combined = ["# Credit-Watch Memos",
                f"_Generated for the top {len(flagged)} flagged loans._\n"]
    source_used = set()

    for _, row in flagged.iterrows():
        memo, source = generate_one(row)
        source_used.add(source)
        header = (f"## {row['borrower']} ({row['loan_id']}) - {row['band']} "
                  f"[score {row['deterioration_score']:.0f}/100]")
        path = C.MEMOS / f"{row['loan_id']}.md"
        path.write_text(f"{header}\n\n{memo}\n")
        written.append(path)
        combined.append(f"{header}\n\n{memo}\n")

    (C.OUTPUTS / "credit_watch_memos.md").write_text("\n".join(combined))
    src = " + ".join(sorted(source_used)) if source_used else "none"
    print(f"Wrote {len(written)} memos (source: {src}) -> {C.MEMOS}")
    print(f"Combined memo pack -> {C.OUTPUTS / 'credit_watch_memos.md'}")
    return written


if __name__ == "__main__":
    run()
