"""Exact analytic paired confidence intervals for the quantities compared in the study."""
import numpy as np
from scipy import stats

Z = 1.959963984540054


def ci_paired_mean(dvec):
    """CI for the mean of a paired per-record difference (Brier, log loss)."""
    n = len(dvec); m = float(dvec.mean()); se = float(dvec.std(ddof=1) / np.sqrt(n))
    return m, m - Z * se, m + Z * se, se


def ci_paired_proportion(a_ok, b_ok):
    """CI for P(B correct) - P(A correct) on paired binary outcomes (recall, accuracy).

    Uses the standard McNemar/Agresti paired-difference variance; b and c are the
    discordant counts.
    """
    n = len(a_ok)
    b = float(np.sum(a_ok & ~b_ok))          # A right, B wrong
    c = float(np.sum(~a_ok & b_ok))          # A wrong, B right
    d = (c - b) / n
    var = (b + c - (c - b) ** 2 / n) / n ** 2
    se = float(np.sqrt(max(var, 0.0)))
    return d, d - Z * se, d + Z * se, int(b), int(c), se


def _midrank(x):
    J = np.argsort(x, kind='mergesort'); Z_ = x[J]; N = len(x)
    T = np.zeros(N, float); i = 0
    while i < N:
        j = i
        while j < N and Z_[j] == Z_[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, float); out[J] = T
    return out


def delong_ci(y, p1, p2):
    """DeLong AUCs, the variance of their difference, the CI and the p-value."""
    order = np.argsort(-y, kind='mergesort')
    lab = y[order]; P = np.vstack([p1[order], p2[order]])
    m = int(lab.sum()); n = len(lab) - m
    tx = np.array([_midrank(r[:m]) for r in P])
    ty = np.array([_midrank(r[m:]) for r in P])
    tz = np.array([_midrank(r) for r in P])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    S = np.atleast_2d(np.cov(v01) / m + np.cov(v10) / n)
    L = np.array([[-1.0, 1.0]])                        # auc2 - auc1
    var = float(np.asarray(L @ S @ L.T).reshape(-1)[0])
    d = float(aucs[1] - aucs[0]); se = float(np.sqrt(max(var, 0.0)))
    p = 1.0 if se == 0 else float(2 * stats.norm.sf(abs(d / se)))
    return d, d - Z * se, d + Z * se, p, float(aucs[0]), float(aucs[1])


def mcnemar_exact(a_ok, b_ok):
    b = int(np.sum(a_ok & ~b_ok)); c = int(np.sum(~a_ok & b_ok)); n = b + c
    p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))
    return b, c, p


def ece(y, p, n_bins=10):
    idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins).astype(float)
    sy = np.bincount(idx, weights=y.astype(float), minlength=n_bins)
    sp = np.bincount(idx, weights=p, minlength=n_bins)
    nz = cnt > 0
    return float(np.sum(cnt[nz] / len(y) * np.abs(sy[nz] / cnt[nz] - sp[nz] / cnt[nz])))


def boot_ci_light(y, pA, pB, keys=('precision', 'f1', 'ece'), B=1000, thr=0.5, seed=7):
    """Paired percentile bootstrap, restricted to the cheap threshold-based measures."""
    rng = np.random.default_rng(seed)
    n = len(y); yhA = (pA >= thr).astype(np.int8); yhB = (pB >= thr).astype(np.int8)
    acc = {k: np.empty(B) for k in keys}
    for i in range(B):
        ix = rng.integers(0, n, n)
        yb = y[ix]
        for tag, yh, pp in (('A', yhA[ix], pA[ix]), ('B', yhB[ix], pB[ix])):
            tp = float(np.sum((yb == 1) & (yh == 1))); fp = float(np.sum((yb == 0) & (yh == 1)))
            fn = float(np.sum((yb == 1) & (yh == 0)))
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
            vals = dict(precision=pr, f1=f1, ece=ece(yb, pp))
            if tag == 'A':
                va = vals
            else:
                for k in keys:
                    acc[k][i] = vals[k] - va[k]
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in acc.items()}
