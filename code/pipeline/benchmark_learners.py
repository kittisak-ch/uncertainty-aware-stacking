#!/usr/bin/env python
"""How long will a refitting experiment take?  Measure, don't guess.

The jackknife and bootstrap-ensemble estimators both mean refitting the base
learners many times over, and the cost is dominated by the SVM, whose training
is superlinear in the number of rows and which fits five extra models
internally when ``probability=True``.

This script fits each base learner once at a realistic inner-training-fold size
and reports the seconds.  Nothing is cached, nothing is written, no result of
the study is touched -- it only times things.

Run it before the comment-8(d) analysis is designed, so the design can be
chosen from measurements rather than from optimism.

Usage
-----
    python benchmark_learners.py
    python benchmark_learners.py --n 50000 --bag 0.5
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler          # noqa: E402

from uastack import config as C, data as D                # noqa: E402
from uastack.models import base_models                    # noqa: E402


def timed(label, fn):
    t0 = time.time()
    out = fn()
    dt = time.time() - t0
    print(f'  {label:<34} {dt:8.1f} s', flush=True)
    return dt, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data-dir', nargs='*', default=None)
    ap.add_argument('--n', type=int, default=50000,
                    help='rows to fit on; the real inner training folds are '
                         'about 50,000 under the class-weight protocol')
    ap.add_argument('--bag', type=float, default=0.5,
                    help='subbag fraction for the cheap bootstrap variant')
    ap.add_argument('--n-jobs', type=int, default=1)
    args = ap.parse_args(argv)

    print('locating data ...', flush=True)
    paths = D.locate(args.data_dir)
    X, y = D.xy(D.load_modelling(paths))
    n = min(args.n, len(y))
    rng = np.random.default_rng(0)
    idx = rng.choice(len(y), size=n, replace=False)
    X = StandardScaler().fit_transform(np.asarray(X, float)[idx])
    y = np.asarray(y, int)[idx]
    nb = int(round(args.bag * n))
    print(f'  {n:,} rows, {X.shape[1]} columns, positive rate {y.mean():.4f}')
    print(f'  subbag size {nb:,} ({args.bag:.0%})\n')

    models = dict(base_models(n_jobs=args.n_jobs))
    seconds = {}

    print('ONE FIT, full rows, as the pipeline fits them now')
    for name in ('RF', 'ET', 'LR', 'SVM'):
        est = models[name]
        seconds[name], _ = timed(name, lambda e=est: e.fit(X, y))

    print('\nSVM without the internal Platt step')
    svm_np = models['SVM'].__class__(**{**models['SVM'].get_params(),
                                        'probability': False})
    seconds['SVM_noproba'], _ = timed('SVM probability=False',
                                      lambda: svm_np.fit(X, y))

    print(f'\nONE FIT on a {args.bag:.0%} subbag -- the cheap bootstrap variant')
    sub = rng.choice(n, size=nb, replace=True)
    Xb, yb = X[sub], y[sub]
    for name, est in (('LR', models['LR']), ('SVM', svm_np)):
        seconds[f'{name}_bag'], _ = timed(f'{name} on subbag',
                                          lambda e=est: e.fit(Xb, yb))

    # ------------------------------------------------------------- the sums
    print('\n' + '=' * 62)
    print('  WHAT A REFITTING EXPERIMENT WOULD COST')
    print('=' * 62)
    folds = C.N_OUTER
    print(f'\n(a) infinitesimal jackknife, RF only -- ET uses bootstrap=False,')
    print(f'    so the jackknife is undefined for it and must be said so.')
    print(f'    RF refits: {folds} x {seconds["RF"]:.0f} s = '
          f'{folds * seconds["RF"] / 60:.0f} min, plus the variance pass.')

    for B in (10, 20):
        full = B * (seconds['RF'] + seconds['ET'] + seconds['LR']
                    + seconds['SVM_noproba']) * folds
        cheap = B * (seconds['RF'] + seconds['ET'] + seconds['LR_bag']
                     + seconds['SVM_bag']) * folds
        print(f'\n(b) bootstrap ensembles, B = {B}, one configuration, '
              f'{folds} folds, 1 repeat')
        print(f'    full rows  : {full / 3600:6.1f} h')
        print(f'    {args.bag:.0%} subbag : {cheap / 3600:6.1f} h')

    print('\n' + '-' * 62)
    s = seconds['SVM_noproba']
    if s < 60:
        verdict = ('B = 20 on full rows is affordable; design it that way.')
    elif s < 300:
        verdict = (f'use the {args.bag:.0%} subbag at B = 20 '
                   '(m-out-of-n bootstrap, which has theory behind it).')
    else:
        verdict = ('cut to one configuration and a smaller B, and say in the '
                   'paper why.')
    print(f'SVM probability=False took {s:.0f} s -> {verdict}')
    print(f'The internal Platt step costs '
          f'{seconds["SVM"] / max(s, 1e-9):.1f}x, which is why the bootstrap '
          'variance should be taken\non decision_function rather than on '
          'predict_proba.')
    print('-' * 62 + '\n')


if __name__ == '__main__':
    main()
