"""Scores, bootstrap intervals, approval thresholds and the calibration chart."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from src.cleaning import SEED

LOAN_AMOUNT = 10_000  # simplification: every loan is the same size


def calibration_error(y_true, p, n_bins=10):
    """Expected calibration error: the average gap between predicted and actual
    default rate over equal-width bins, weighted by how many people are in each."""
    y_true, p = np.asarray(y_true), np.asarray(p)
    bins = np.digitize(p, np.linspace(0, 1, n_bins + 1)[1:-1])
    gaps = [
        (bins == b).mean() * abs(y_true[bins == b].mean() - p[bins == b].mean())
        for b in np.unique(bins)
    ]
    return float(sum(gaps))


def score(y_true, p):
    return {
        "ROC-AUC": roc_auc_score(y_true, p),
        "PR-AUC": average_precision_score(y_true, p),
        "Brier": brier_score_loss(y_true, p),
        "ECE": calibration_error(y_true, p),
    }


def bootstrap_auc(y_true, predictions, n_rounds=1000, seed=SEED):
    """ROC-AUC of each model on ``n_rounds`` resamples of the same people.

    Every model is scored on the same resample, so columns can be subtracted
    to get an interval for the difference between two models.
    """
    y_true = np.asarray(y_true)
    rng = np.random.default_rng(seed)
    rounds = []
    for _ in range(n_rounds):
        i = rng.integers(0, len(y_true), len(y_true))
        rounds.append({m: roc_auc_score(y_true[i], np.asarray(p)[i]) for m, p in predictions.items()})
    return pd.DataFrame(rounds)


def interval(values, level=0.95):
    tail = (1 - level) / 2
    low, high = np.quantile(values, [tail, 1 - tail])
    return float(low), float(high)


def threshold_table(y_true, p, thresholds):
    """What happens if everyone with a predicted risk below the threshold is approved."""
    y_true, p = np.asarray(y_true), np.asarray(p)
    rows = []
    for t in thresholds:
        ok = p < t
        rows.append({
            "Approve below": t,
            "Approved": ok.mean(),
            "Default rate among approved": y_true[ok].mean() if ok.any() else np.nan,
            "Defaulters approved": ok[y_true == 1].mean(),
            "Good borrowers declined": (~ok)[y_true == 0].mean(),
            "Expected loss ($)": p[ok].sum() * LOAN_AMOUNT,
            "Actual loss ($)": int(y_true[ok].sum()) * LOAN_AMOUNT,
        })
    return pd.DataFrame(rows)


def calibration_chart(y_true, before, after, model_name, method, path):
    """Predicted risk against the share who really defaulted, in ten equal-sized groups."""
    ink, muted = "#191919", "#666666"
    fig, ax = plt.subplots(figsize=(6.4, 5.4), facecolor="#ffffff")
    ax.set_facecolor("#ffffff")

    curves = {}
    for label, p in ((f"Before ({model_name})", before), (f"After ({method})", after)):
        actual, predicted = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
        curves[label] = (predicted, actual)
    top = max(max(x.max(), y.max()) for x, y in curves.values()) * 1.08

    ax.plot([0, top], [0, top], color="#a3a29c", lw=1, ls="--", label="Perfect calibration")
    for (label, (x, y)), colour, marker in zip(curves.items(), ("#257de0", "#f47230"), "os"):
        ax.plot(x, y, color=colour, lw=2, marker=marker, ms=8, mec="#ffffff", mew=1.5, clip_on=False, label=label)

    ax.set(xlim=(0, top), ylim=(0, top))
    ax.xaxis.set_major_formatter("{x:.0%}")
    ax.yaxis.set_major_formatter("{x:.0%}")
    ax.set_xlabel("Predicted chance of default", color=muted)
    ax.set_ylabel("Share who defaulted", color=muted)
    ax.set_title("Calibration before and after, final test set", color=ink, loc="left")
    ax.tick_params(colors=muted, length=0)
    ax.grid(color="#e4e3de", lw=0.6)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.legend(frameon=False, labelcolor=ink, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return fig
