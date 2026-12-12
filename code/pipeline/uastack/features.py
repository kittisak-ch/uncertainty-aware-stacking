"""The meta-features, and the diagnostics that say what they contain.

Five columns can be formed from a base learner's output.  Three are functions
of the predicted probability alone and therefore carry no information the
meta-learner did not already have:

    H  = -p log p - (1-p) log(1-p)      binary entropy
    B  = p(1-p)                          the curvature control
    A  = |p - 0.5|                       a control that is not smooth at 0.5
    L  = logit p                         the scale the meta-learner is linear in

One is not:

    V  = variance of the per-tree probability

and it is the only feature in the study that could carry epistemic
information, because it is the only one that is not a function of p.

``variance_diagnostics`` tests whether that
is true in practice: for deep trees each member prediction is near 0 or 1 and
the across-tree variance collapses towards p(1-p), at which point the
"epistemic" feature is another curvature feature.  The function measures it
instead of asserting either way.
"""
from __future__ import annotations

import numpy as np

from .config import EPS


def entropy_binary(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def bernoulli_variance(p):
    p = np.asarray(p, float)
    return p * (1.0 - p)


def absolute_deviation(p):
    return np.abs(np.asarray(p, float) - 0.5)


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1.0 - p))


def tree_variance(fitted, X, chunk=20000):
    """Variance of the per-tree positive-class probability.

    Chunked because the full per-tree matrix is n x n_estimators and does not
    need to exist all at once.
    """
    out = np.empty(X.shape[0], dtype=float)
    for s in range(0, X.shape[0], chunk):
        Xc = X[s:s + chunk]
        P = np.column_stack([t.predict_proba(Xc)[:, 1] for t in fitted.estimators_])
        out[s:s + chunk] = P.var(axis=1)
    return out


def derive(p, v=None):
    """All meta-feature columns for one learner, from its probability."""
    cols = {'p': np.asarray(p, float),
            'H': entropy_binary(p),
            'B': bernoulli_variance(p),
            'A': absolute_deviation(p),
            'L': logit(p)}
    cols['V'] = np.zeros_like(cols['p']) if v is None else np.asarray(v, float)
    return cols


# --------------------------------------------------------------- diagnostics
def _r2_of(target, design):
    """R^2 of an ordinary least-squares fit, with an intercept added."""
    X = np.column_stack([np.ones(len(target))] + list(design))
    beta, *_ = np.linalg.lstsq(X, target, rcond=None)
    resid = target - X @ beta
    ss_tot = float(((target - target.mean()) ** 2).sum())
    return 1.0 - float((resid ** 2).sum()) / ss_tot if ss_tot > 0 else float('nan')


def basis_diagnostics(p):
    """How much of entropy a quadratic in p, or p(1-p) alone, accounts for.

    These are properties of the functions on the probabilities that actually
    occurred, computed without reference to the outcome, and they are what the
    appendix derivation predicts.
    """
    p = np.asarray(p, float)
    H = entropy_binary(p)
    B = bernoulli_variance(p)
    A = absolute_deviation(p)
    return dict(
        r_H_B=float(np.corrcoef(H, B)[0, 1]),
        r_H_A=float(np.corrcoef(H, A)[0, 1]),
        r2_H_on_quadratic=_r2_of(H, [p, p ** 2]),
        r2_H_on_B=_r2_of(H, [B]),
        r2_H_on_A=_r2_of(H, [A]),
        p_min=float(p.min()), p_max=float(p.max()),
        p_mean=float(p.mean()),
    )


def variance_diagnostics(p, v):
    """Is the across-tree variance a curvature feature?

    If every tree votes near 0 or 1 then v -> p(1-p) and the dispersion arm is
    the Basis-Var arm under another name.  Reported as a correlation and an
    R^2 so the manuscript can say how close the two are rather than assert
    that they differ.
    """
    p = np.asarray(p, float)
    v = np.asarray(v, float)
    B = bernoulli_variance(p)
    if np.allclose(v, 0) or v.std() == 0:
        return dict(r_V_B=float('nan'), r2_V_on_B=float('nan'),
                    r2_V_on_quadratic=float('nan'),
                    v_mean=float(v.mean()), v_max=float(v.max()),
                    ratio_v_over_B=float('nan'))
    with np.errstate(invalid='ignore', divide='ignore'):
        ratio = np.where(B > 1e-9, v / B, np.nan)
    return dict(
        r_V_B=float(np.corrcoef(v, B)[0, 1]),
        r2_V_on_B=_r2_of(v, [B]),
        r2_V_on_quadratic=_r2_of(v, [p, p ** 2]),
        v_mean=float(v.mean()), v_max=float(v.max()),
        ratio_v_over_B=float(np.nanmedian(ratio)),
    )
