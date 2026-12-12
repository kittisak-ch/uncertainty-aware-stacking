"""Paired inference.

The effects under test are around 0.0005 on the Brier scale, so how they are
compared matters more than usual.  Three additions to what the earlier
analysis did.

*Record-level paired intervals between two arms.*  The
earlier analysis compared each arm against Conventional and then compared the two
differences by eye.  The quantity the claim is about is Brier(UA-Entropy) -
Brier(Basis-Var) on the same records, and it has its own interval.

*An equivalence test.*  A correlation across seven
configurations that all share ET is weak evidence that two arms do the same
thing.  TOST against a margin fixed in advance states it properly: the claim
is that the difference is inside the margin, and the test can fail.

*The Nadeau-Bengio correction.*  Fold-level scores from repeated
cross-validation are not independent: the training sets overlap.  The ordinary
paired t-test over folds is anti-conservative; this variance correction is the
standard remedy.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from .config import Z95, BOOT_B, BOOT_SEED


# --------------------------------------------------------------- simple intervals
def ci_paired_mean(d):
    d = np.asarray(d, float)
    m = float(d.mean())
    se = float(d.std(ddof=1) / np.sqrt(len(d)))
    return m, m - Z95 * se, m + Z95 * se


def ci_paired_proportion(a_ok, b_ok):
    """Interval for the difference of two proportions on the same records."""
    a_ok = np.asarray(a_ok, bool); b_ok = np.asarray(b_ok, bool)
    n = len(a_ok)
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    diff = (b - c) / n
    var = (b + c - (b - c) ** 2 / n) / n ** 2
    se = float(np.sqrt(max(var, 0.0)))
    return diff, diff - Z95 * se, diff + Z95 * se


def mcnemar_exact(a_ok, b_ok):
    a_ok = np.asarray(a_ok, bool); b_ok = np.asarray(b_ok, bool)
    b = int((a_ok & ~b_ok).sum())
    c = int((~a_ok & b_ok).sum())
    if b + c == 0:
        return 1.0, b, c
    p = float(stats.binomtest(min(b, c), b + c, 0.5).pvalue)
    return min(1.0, p), b, c


# --------------------------------------------------------------- DeLong
def _midrank(x):
    x = np.asarray(x, float)
    order = np.argsort(x)
    s = x[order]
    n = len(x)
    r = np.empty(n, float)
    i = 0
    while i < n:
        j = i
        while j < n - 1 and s[j + 1] == s[i]:
            j += 1
        r[i:j + 1] = 0.5 * (i + j) + 1
        i = j + 1
    out = np.empty(n, float)
    out[order] = r
    return out


def delong(y, p1, p2):
    """Two-sided p-value for the difference of two correlated AUCs."""
    y = np.asarray(y, int)
    pos, neg = y == 1, y == 0
    m, n = int(pos.sum()), int(neg.sum())
    preds = np.vstack([np.asarray(p1, float), np.asarray(p2, float)])
    k = preds.shape[0]
    tx = np.vstack([_midrank(preds[r][pos]) for r in range(k)])
    ty = np.vstack([_midrank(preds[r][neg]) for r in range(k)])
    tz = np.vstack([_midrank(preds[r]) for r in range(k)])
    auc = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    L = np.array([1.0, -1.0])
    var = float(L @ s @ L)
    if var <= 0:
        return float(auc[0]), float(auc[1]), 1.0
    z = float((auc[0] - auc[1]) / np.sqrt(var))
    return float(auc[0]), float(auc[1]), float(2 * stats.norm.sf(abs(z)))


# --------------------------------------------------------------- bootstrap
def boot_ci_metric(y, pA, pB, metric, B=BOOT_B, seed=BOOT_SEED):
    """Percentile interval for metric(A) - metric(B) on the same records."""
    y = np.asarray(y, int); pA = np.asarray(pA, float); pB = np.asarray(pB, float)
    rng = np.random.default_rng(seed)
    n = len(y)
    obs = metric(y, pA) - metric(y, pB)
    draws = np.empty(B, float)
    for b in range(B):
        ix = rng.integers(0, n, n)
        yy = y[ix]
        if yy.min() == yy.max():
            draws[b] = np.nan
            continue
        draws[b] = metric(yy, pA[ix]) - metric(yy, pB[ix])
    draws = draws[~np.isnan(draws)]
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(obs), float(lo), float(hi)


def paired_brier(y, pA, pB):
    """Record-level Brier differences, and their interval.

    The squared error is a per-record quantity, so the difference between two
    arms has an exact paired interval without resampling.
    """
    y = np.asarray(y, float)
    d = (np.asarray(pA, float) - y) ** 2 - (np.asarray(pB, float) - y) ** 2
    m, lo, hi = ci_paired_mean(d)
    return dict(diff=m, lo=lo, hi=hi, n=int(len(d)),
                se=float(d.std(ddof=1) / np.sqrt(len(d))))


# --------------------------------------------------------------- equivalence
def tost(diff, se, margin):
    """Two one-sided tests for equivalence within +/- margin.

    Returns the larger of the two one-sided p-values, which is the p-value of
    the equivalence claim, together with the 90 per cent interval that the
    procedure is equivalent to inspecting.
    """
    if se <= 0 or not np.isfinite(se):
        return dict(p_equivalence=float('nan'), equivalent=False,
                    lo90=float('nan'), hi90=float('nan'), margin=margin)
    p_lower = float(stats.norm.sf((diff + margin) / se))   # H0: diff <= -margin
    p_upper = float(stats.norm.cdf((diff - margin) / se))  # H0: diff >= +margin
    p = max(p_lower, p_upper)
    z90 = 1.6448536269514722
    return dict(p_equivalence=p, equivalent=bool(p < 0.05),
                lo90=float(diff - z90 * se), hi90=float(diff + z90 * se),
                margin=float(margin))


# --------------------------------------------------------------- repeated CV
def nadeau_bengio(diffs, n_train, n_test):
    """Corrected resampled t-test for repeated k-fold cross-validation.

    `diffs` is one score difference per fold across all repeats.  The naive
    standard error treats them as independent; the correction inflates the
    variance by (1/n + n_test/n_train) instead of 1/n, which is the standard
    fix for overlapping training sets.
    """
    d = np.asarray(diffs, float)
    n = len(d)
    if n < 2:
        return dict(mean=float(d.mean()) if n else float('nan'),
                    t=float('nan'), p=float('nan'), df=0,
                    lo=float('nan'), hi=float('nan'))
    m = float(d.mean())
    var = float(d.var(ddof=1))
    factor = 1.0 / n + float(n_test) / float(n_train)
    se = float(np.sqrt(var * factor))
    if se <= 0:
        return dict(mean=m, t=float('nan'), p=float('nan'), df=n - 1,
                    lo=m, hi=m)
    t = m / se
    p = float(2 * stats.t.sf(abs(t), df=n - 1))
    crit = float(stats.t.ppf(0.975, df=n - 1))
    return dict(mean=m, t=float(t), p=p, df=n - 1,
                se=se, lo=m - crit * se, hi=m + crit * se)


def spread_across_repeats(values):
    """Mean and spread of a quantity measured once per repeat."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return dict(mean=float('nan'), sd=float('nan'), min=float('nan'),
                    max=float('nan'), n=0)
    return dict(mean=float(v.mean()),
                sd=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                min=float(v.min()), max=float(v.max()), n=int(len(v)))
