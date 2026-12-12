"""
Explainable deterioration-scoring model.

Design choices, and why they are defensible in an interview:

  * Primary model is logistic regression on standardized features. Every flag it
    raises can be traced to signed feature contributions, so each at-risk loan
    gets plain-English reason codes. In credit risk, "why was this flagged" is
    not optional, so an explainable model is the right default.
  * Gradient boosting is trained alongside purely as a performance benchmark,
    so model selection is an informed choice, not a guess.
  * Evaluation uses a split by loan_id (GroupShuffleSplit). The same loan never
    appears in both train and test, which prevents the model from "remembering"
    a borrower across months and inflating the score.

Outputs the scored latest month to data/scores/watchlist.csv and metrics to
outputs/model_metrics.json.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config as C  # noqa: E402
from src import features as F  # noqa: E402


def _reason_label(col: str) -> str:
    if col.startswith("seg_"):
        return f"concentration in {col[4:]}"
    return F.FEATURE_LABELS.get(col, col)


def _evaluate(train_df: pd.DataFrame, feat_cols: list[str]) -> dict:
    X = train_df[feat_cols].to_numpy(dtype=float)
    y = train_df["deteriorate_next"].to_numpy(dtype=int)
    groups = train_df["loan_id"].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=C.RANDOM_SEED)
    tr_idx, te_idx = next(gss.split(X, y, groups))

    scaler = StandardScaler().fit(X[tr_idx])
    Xtr, Xte = scaler.transform(X[tr_idx]), scaler.transform(X[te_idx])

    logit = LogisticRegression(max_iter=2000)
    logit.fit(Xtr, y[tr_idx])
    p_logit = logit.predict_proba(Xte)[:, 1]

    gbm = GradientBoostingClassifier(random_state=C.RANDOM_SEED)
    gbm.fit(X[tr_idx], y[tr_idx])  # trees do not need scaling
    p_gbm = gbm.predict_proba(X[te_idx])[:, 1]

    return {
        "n_train": int(len(tr_idx)),
        "n_test": int(len(te_idx)),
        "base_rate": float(y.mean()),
        "logistic_regression": {
            "roc_auc": round(float(roc_auc_score(y[te_idx], p_logit)), 4),
            "pr_auc": round(float(average_precision_score(y[te_idx], p_logit)), 4),
        },
        "gradient_boosting": {
            "roc_auc": round(float(roc_auc_score(y[te_idx], p_gbm)), 4),
            "pr_auc": round(float(average_precision_score(y[te_idx], p_gbm)), 4),
        },
    }


def _fit_final(train_df: pd.DataFrame, feat_cols: list[str]):
    X = train_df[feat_cols].to_numpy(dtype=float)
    y = train_df["deteriorate_next"].to_numpy(dtype=int)
    scaler = StandardScaler().fit(X)
    logit = LogisticRegression(max_iter=2000)
    logit.fit(scaler.transform(X), y)
    return scaler, logit


def _reason_codes(Xz_row: np.ndarray, coef: np.ndarray, feat_cols: list[str],
                  top_n: int = 3) -> list[str]:
    """Top positive drivers pushing this loan toward deterioration."""
    contrib = coef * Xz_row
    order = np.argsort(contrib)[::-1]
    reasons = []
    for j in order[:top_n]:
        if contrib[j] <= 0:
            break
        reasons.append(_reason_label(feat_cols[j]))
    return reasons or ["elevated overall risk profile"]


def run() -> pd.DataFrame:
    train_df, score_df, feat_cols = F.load_and_build()

    metrics = _evaluate(train_df, feat_cols)
    scaler, logit = _fit_final(train_df, feat_cols)
    coef = logit.coef_[0]

    Xs = score_df[feat_cols].to_numpy(dtype=float)
    Xs_z = scaler.transform(Xs)
    probs = logit.predict_proba(Xs_z)[:, 1]

    score_df = score_df.copy()
    score_df["deterioration_prob"] = probs.round(4)
    # Relative 0-100 risk score (percentile rank of the probability), so the
    # watchlist reads the same from month to month and the bands are capacity-based.
    pct = pd.Series(probs).rank(pct=True, method="average").to_numpy()
    score_df["deterioration_score"] = (pct * 100).round(1)
    score_df["band"] = np.where(
        pct >= C.WATCHLIST_RED_PCTL, "Red",
        np.where(pct >= C.WATCHLIST_AMBER_PCTL, "Amber", "Green"))
    reasons = [_reason_codes(Xs_z[i], coef, feat_cols) for i in range(len(score_df))]
    score_df["reason_1"] = [r[0] if len(r) > 0 else "" for r in reasons]
    score_df["reason_2"] = [r[1] if len(r) > 1 else "" for r in reasons]
    score_df["reason_3"] = [r[2] if len(r) > 2 else "" for r in reasons]

    keep = [
        "loan_id", "borrower", "segment", "industry", "region", "as_of_month",
        "commitment", "outstanding_balance", "interest_rate", "utilization",
        "risk_rating", "rating_category", "dpd", "delinquency_bucket",
        "non_accrual", "deterioration_prob", "deterioration_score", "band",
        "reason_1", "reason_2", "reason_3",
    ]
    watchlist = (score_df[keep]
                 .sort_values("deterioration_score", ascending=False)
                 .reset_index(drop=True))

    out = C.SCORES / "watchlist.csv"
    watchlist.to_csv(out, index=False)
    (C.OUTPUTS / "model_metrics.json").write_text(json.dumps(metrics, indent=2))

    print("Model evaluation (held-out loans):")
    print(f"  Logistic ROC-AUC {metrics['logistic_regression']['roc_auc']:.3f}"
          f" | PR-AUC {metrics['logistic_regression']['pr_auc']:.3f}")
    print(f"  GBM      ROC-AUC {metrics['gradient_boosting']['roc_auc']:.3f}"
          f" | PR-AUC {metrics['gradient_boosting']['pr_auc']:.3f}")
    print(f"  Base rate: {metrics['base_rate']*100:.1f}%")
    print(f"\nScored {len(watchlist)} loans -> {out}")
    print(f"  Red: {(watchlist['band']=='Red').sum()}  "
          f"Amber: {(watchlist['band']=='Amber').sum()}  "
          f"Green: {(watchlist['band']=='Green').sum()}")
    return watchlist


if __name__ == "__main__":
    run()
