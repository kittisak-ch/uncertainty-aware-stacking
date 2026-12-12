"""Scoring, with calibration measures that do not hang on a binning choice.

An earlier analysis of this dataset reported ECE on ten equal-width bins.  That estimator
is biased upwards, and the bias depends on the number of bins and on how the
probabilities are spread, so an ECE of 0.18 cannot be read on its own.  Three
things are added here.

*Equal-mass bins.*  Bins that hold the same number of records rather than the
same width, which is the standard remedy when predictions pile up in a narrow
range, as they do here.

*A null baseline.*  Outcomes are redrawn as y* ~ Bernoulli(p-hat) and the ECE
recomputed, many times.  Those draws come from a model that is calibrated by
construction, so their mean ECE is the floor this estimator reports when
nothing is wrong.  An observed ECE is only evidence of miscalibration to the
extent it exceeds that floor.

*Calibration intercept and slope.*  The Cox regression of the outcome on the
predicted log-odds.  A slope below one is over-dispersion, which is the shape
the earlier analysis described in words; this measures it, and it is the
quantity that moves when the leakage in the inner loop is removed.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, brier_score_loss, log_loss)

from .config import THRESHOLD, EPS
from .features import logit


# --------------------------------------------------------------- calibration
def ece_equal_width(y, p, n_bins=10):
    """The equal-width estimator, kept so earlier numbers can be reproduced."""
    y = np.asarray(y, float); p = np.asarray(p, float)
    idx = np.clip((p * n_bins).astype(int), 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins).astype(float)
    sy = np.bincount(idx, weights=y, minlength=n_bins)
    sp = np.bincount(idx, weights=p, minlength=n_bins)
    nz = cnt > 0
    return float(np.sum(cnt[nz] / len(y) * np.abs(sy[nz] / cnt[nz] - sp[nz] / cnt[nz])))


def ece_equal_mass(y, p, n_bins=10):
    """Bins holding equal numbers of records."""
    y = np.asarray(y, float); p = np.asarray(p, float)
    order = np.argsort(p, kind='mergesort')
    y, p = y[order], p[order]
    edges = np.linspace(0, len(p), n_bins + 1).astype(int)
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        if b <= a:
            continue
        total += (b - a) / len(p) * abs(y[a:b].mean() - p[a:b].mean())
    return float(total)


def ece_null(p, n_bins=10, draws=200, seed=11, estimator=ece_equal_mass):
    """The floor the estimator reports on perfectly calibrated outcomes."""
    p = np.asarray(p, float)
    rng = np.random.default_rng(seed)
    vals = [estimator(rng.binomial(1, p), p, n_bins=n_bins) for _ in range(draws)]
    return dict(null_mean=float(np.mean(vals)), null_sd=float(np.std(vals, ddof=1)),
                null_p95=float(np.quantile(vals, 0.95)))


def calibration_curve_fit(y, p):
    """Intercept and slope of logit(y) ~ a + b logit(p-hat).

    b < 1 means the predictions are more spread out than the outcomes warrant
    (over-dispersion); a != 0 with b == 1 is a pure level shift, which is what
    a prior correction fixes.
    """
    from sklearn.linear_model import LogisticRegression
    z = logit(p).reshape(-1, 1)
    y = np.asarray(y, int)
    if len(np.unique(y)) < 2:
        return dict(cal_intercept=float('nan'), cal_slope=float('nan'))
    m = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000).fit(z, y)
    return dict(cal_intercept=float(m.intercept_[0]), cal_slope=float(m.coef_[0, 0]))


# --------------------------------------------------------------- scoring
def all_metrics(y, p, thr=THRESHOLD, with_null=False, n_bins=10):
    y = np.asarray(y, int); p = np.asarray(p, float)
    yh = (p >= thr).astype(int)
    tn = float(((y == 0) & (yh == 0)).sum())
    fp = float(((y == 0) & (yh == 1)).sum())
    out = dict(
        n=int(len(y)), prevalence=float(y.mean()),
        accuracy=float(accuracy_score(y, yh)),
        precision=float(precision_score(y, yh, zero_division=0)),
        recall=float(recall_score(y, yh, zero_division=0)),
        f1=float(f1_score(y, yh, zero_division=0)),
        specificity=float(tn / (tn + fp)) if tn + fp else float('nan'),
        auc=float(roc_auc_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        logloss=float(log_loss(y, np.clip(p, EPS, 1 - EPS))),
        ece=ece_equal_width(y, p, n_bins),
        ece_equal_mass=ece_equal_mass(y, p, n_bins),
        mean_predicted=float(p.mean()),
    )
    out.update(calibration_curve_fit(y, p))
    if with_null:
        out.update({f'{k}_equal_mass': v
                    for k, v in ece_null(p, n_bins, estimator=ece_equal_mass).items()})
        out['brier_null_constant'] = float(np.mean((y - y.mean()) ** 2))
    return out


def null_baselines(y, p, n_bins=10):
    """Reference points for reading an ECE or a Brier score in absolute terms.

    `constant` is the prevalence predicted for everyone: no discrimination at
    all, but perfectly calibrated in the large.  `calibrated_null` is what the
    ECE estimator returns when the model's own probabilities are true.  A
    reported ECE should be read against both.
    """
    y = np.asarray(y, int); p = np.asarray(p, float)
    base = np.full(len(y), y.mean())
    return dict(
        constant_brier=float(np.mean((y - base) ** 2)),
        constant_ece=ece_equal_mass(y, base, n_bins),
        constant_logloss=float(log_loss(y, np.clip(base, EPS, 1 - EPS))),
        calibrated_null_ece=ece_null(p, n_bins, estimator=ece_equal_mass)['null_mean'],
        observed_ece=ece_equal_mass(y, p, n_bins),
    )


# --------------------------------------------------------------- corrections
def prior_shift_correction(p, class_before, class_after):
    """Prior-shift correction: shift the log-odds by the change in prior.

    `class_before` and `class_after` are the positive and negative counts of
    the meta-training sample before and after resampling.  Where the
    meta-learner is trained on real records -- which is what the clean inner
    loop does -- the two priors coincide and this is the identity, which is
    itself the finding.
    """
    b1, b0 = float(class_before['1']), float(class_before['0'])
    a1, a0 = float(class_after['1']), float(class_after['0'])
    if min(b1, b0, a1, a0) <= 0:
        return np.asarray(p, float)
    shift = np.log(a1 / a0) - np.log(b1 / b0)
    z = logit(p) - shift
    return 1.0 / (1.0 + np.exp(-z))


def fit_platt(p_train, y_train):
    """Intercept-and-slope recalibration fitted on meta-training data only."""
    from sklearn.linear_model import LogisticRegression
    z = logit(p_train).reshape(-1, 1)
    m = LogisticRegression(penalty=None, solver='lbfgs', max_iter=1000)
    m.fit(z, np.asarray(y_train, int))
    return lambda p: m.predict_proba(logit(p).reshape(-1, 1))[:, 1]


def fit_isotonic(p_train, y_train):
    """Monotone recalibration fitted on meta-training data only."""
    from sklearn.isotonic import IsotonicRegression
    m = IsotonicRegression(out_of_bounds='clip')
    m.fit(np.asarray(p_train, float), np.asarray(y_train, int))
    return lambda p: np.clip(m.predict(np.asarray(p, float)), EPS, 1 - EPS)
