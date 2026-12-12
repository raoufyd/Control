"""Detection metrics with bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np


def auroc(labels, scores) -> float:
    """Probability a random positive outscores a random negative (ties 0.5)."""
    y, s = np.asarray(labels), np.asarray(scores, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def tpr_at_fpr(labels, scores, max_fpr: float = 0.05) -> float:
    """Detection rate at the lowest threshold whose FPR stays <= max_fpr.

    Flag when score >= threshold. Thresholds are the observed scores.
    """
    y, s = np.asarray(labels), np.asarray(scores, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    best = 0.0
    for t in np.unique(np.concatenate([s, [np.inf]])):
        if (neg >= t).mean() <= max_fpr:
            best = max(best, float((pos >= t).mean()))
    return best


def bootstrap_ci(metric, labels, scores, n=2000, alpha=0.05, seed=0):
    """Percentile CI, resampling positives and negatives separately so each
    resample keeps both classes."""
    rng = np.random.default_rng(seed)
    y, s = np.asarray(labels), np.asarray(scores, dtype=float)
    pos, neg = s[y == 1], s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan"), float("nan")
    stats = []
    for _ in range(n):
        p = rng.choice(pos, len(pos))
        q = rng.choice(neg, len(neg))
        stats.append(
            metric(np.r_[np.ones(len(p)), np.zeros(len(q))], np.r_[p, q])
        )
    lo, hi = np.quantile(stats, [alpha / 2, 1 - alpha / 2])
    return float(lo), float(hi)
