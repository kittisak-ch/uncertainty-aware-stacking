"""Fast checks that each piece behaves.  Seconds, no data file needed.

Run with `python -m pytest tests -q`, or `python tests/test_smoke.py`.
"""
from __future__ import annotations

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from uastack import config as C                      # noqa: E402
from uastack.features import (basis_diagnostics, bernoulli_variance,  # noqa: E402
                              entropy_binary, variance_diagnostics)
from uastack.inference import (nadeau_bengio, paired_brier, tost)     # noqa: E402
from uastack.metrics import (calibration_curve_fit, ece_equal_mass,   # noqa: E402
                             ece_equal_width, ece_null, fit_platt,
                             prior_shift_correction)
from uastack.protocols import outer_fold                              # noqa: E402


def _toy(n=4000, seed=0):
    """A separable-ish binary problem with a 1:3 class ratio."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 6))
    z = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] - 1.1
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    return X, y


def test_entropy_is_affine_in_p_times_one_minus_p():
    """The appendix result, as a property of the functions.

    H(p) ~ (ln2 - 0.5) + 2 p(1-p) to second order about 0.5, so on the range
    where predictions actually live the two are almost perfectly correlated.
    """
    p = np.linspace(0.05, 0.95, 2001)
    d = basis_diagnostics(p)
    assert d['r2_H_on_B'] > 0.99, d
    p = np.linspace(0.3, 0.7, 2001)
    assert basis_diagnostics(p)['r2_H_on_B'] > 0.9999


def test_prior_correction_is_identity_when_the_prior_did_not_move():
    """Which is what the clean protocol produces, and is the point."""
    p = np.linspace(0.01, 0.99, 99)
    same = {'0': 500, '1': 250}
    assert np.allclose(prior_shift_correction(p, same, same), p, atol=1e-9)
    moved = prior_shift_correction(p, same, {'0': 250, '1': 250})
    assert (moved < p).all()


def test_ece_null_floor_is_not_zero():
    """An ECE of 0.02 on 2,000 records is not evidence of miscalibration."""
    rng = np.random.default_rng(1)
    p = rng.beta(2, 5, 2000)
    y = rng.binomial(1, p)                      # calibrated by construction
    observed = ece_equal_mass(y, p)
    floor = ece_null(p, draws=50)['null_mean']
    assert floor > 0
    assert abs(observed - floor) < 5 * ece_null(p, draws=50)['null_sd'] + 1e-9


def test_calibration_slope_detects_over_dispersion():
    rng = np.random.default_rng(2)
    z = rng.normal(0, 1.5, 20000)
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    p_true = 1 / (1 + np.exp(-z))
    p_over = 1 / (1 + np.exp(-2.0 * z))         # too spread out
    assert abs(calibration_curve_fit(y, p_true)['cal_slope'] - 1) < 0.1
    assert calibration_curve_fit(y, p_over)['cal_slope'] < 0.7


def test_tost_rejects_a_real_difference_and_accepts_a_tiny_one():
    big = tost(diff=0.01, se=0.0005, margin=C.TOST_MARGIN_BRIER)
    assert not big['equivalent']
    small = tost(diff=0.000001, se=0.00001, margin=C.TOST_MARGIN_BRIER)
    assert small['equivalent']


def test_nadeau_bengio_is_wider_than_the_naive_interval():
    d = np.random.default_rng(3).normal(0.001, 0.0005, 25)
    nb = nadeau_bengio(d, n_train=60000, n_test=15000)
    naive_se = d.std(ddof=1) / np.sqrt(len(d))
    assert nb['se'] > naive_se


def test_clean_protocol_leaves_the_meta_prior_alone():
    """The central claim of the study, on toy data.

    Under `leaky` the meta-learner sees a resampled sample whose positive rate
    has moved; under `clean` it sees real records at the original rate.
    """
    X, y = _toy()
    tr = np.arange(0, 3000)
    te = np.arange(3000, 4000)
    kw = dict(resampling='smoteenn', n_inner=3, n_jobs=1, verbose=False)

    leaky = outer_fold(X, y, tr, te, inner_loop='leaky', **kw)
    clean = outer_fold(X, y, tr, te, inner_loop='clean', **kw)

    def rate(c):
        return int(c['1']) / (int(c['0']) + int(c['1']))

    assert rate(clean['class_after']) == rate(clean['class_before'])
    assert rate(leaky['class_after']) > rate(leaky['class_before']) + 0.05
    assert len(clean['y_meta_train']) == len(tr)
    for learner in ('RF', 'ET', 'LR', 'SVM'):
        assert clean['oof'][learner]['p'].shape == (len(tr),)
        assert np.isfinite(clean['test'][learner]['p']).all()


def test_tree_variance_is_reported_for_the_forests_only():
    X, y = _toy(2000, seed=4)
    rec = outer_fold(X, y, np.arange(1500), np.arange(1500, 2000),
                     inner_loop='clean', resampling='none', n_inner=3,
                     n_jobs=1, verbose=False)
    for learner in C.TREE_MODELS:
        v = np.asarray(rec['test'][learner]['V'], float)
        assert v.std() > 0
        d = variance_diagnostics(np.asarray(rec['test'][learner]['p'], float), v)
        assert np.isfinite(d['r_V_B'])
    assert np.allclose(rec['test']['LR']['V'], 0)


def test_paired_brier_interval_covers_zero_for_identical_predictions():
    rng = np.random.default_rng(5)
    p = rng.beta(2, 3, 5000)
    y = rng.binomial(1, p)
    r = paired_brier(y, p, p)
    assert r['diff'] == 0.0


def test_every_arm_is_defined_for_every_configuration():
    for cfg in C.CONFIGS:
        base = len(C.ARMS['Conventional'](cfg))
        for arm, rule in C.ARMS.items():
            cols = rule(cfg)
            assert len(cols) >= base, (arm, cfg)
            assert all(k in 'pHVBAL' for _, k in cols)


def test_platt_moves_a_miscalibrated_prediction_towards_the_truth():
    rng = np.random.default_rng(6)
    z = rng.normal(0, 1.2, 8000)
    y = rng.binomial(1, 1 / (1 + np.exp(-z)))
    bad = 1 / (1 + np.exp(-(2.0 * z + 0.8)))
    fixed = fit_platt(bad, y)(bad)
    assert ece_equal_width(y, fixed) < ece_equal_width(y, bad)


if __name__ == '__main__':
    fns = [v for k, v in sorted(globals().items()) if k.startswith('test_')]
    failed = 0
    for fn in fns:
        try:
            fn()
            print(f'  ok    {fn.__name__}')
        except AssertionError as e:
            failed += 1
            print(f'  FAIL  {fn.__name__}: {e}')
        except Exception as e:                       # noqa: BLE001
            failed += 1
            print(f'  ERROR {fn.__name__}: {type(e).__name__}: {e}')
    print(f'\n  {len(fns) - failed} passed, {failed} failed')
    raise SystemExit(1 if failed else 0)
