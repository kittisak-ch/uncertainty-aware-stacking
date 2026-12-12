#!/usr/bin/env python
"""Reproduce the analyses.  One command per question.

    python run_study.py check
        Find the data, report what each partition holds, and run a two-minute
        self-test on a subsample.  Run this first.

    python run_study.py main
        The main analysis: the clean inner loop, five repeats of five-fold
        cross-validation, every arm, every correction.

    python run_study.py legacy
        The earlier pipeline, re-run through the same code, so the two can
        be put side by side.

    python run_study.py reference
        No resampling, and class weights instead of resampling.

    python run_study.py nonlinear
        The gradient-boosted meta-learner, on predictions already cached.

    python run_study.py natural
        Calibration on a held-out set at the prevalence of the population.

    python run_study.py all
        check, legacy, main, reference, nonlinear, natural, in that order.

Everything is cached under --out-dir, so an interrupted run resumes where it
stopped and a second run only does what is missing.  Use --folds and --repeats
to split a long run across several sittings.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd

# scikit-learn's deprecation notices and the saga solver's convergence notice
# fire once per fit and would bury the output of a long run.  The versions
# actually used are recorded in results.json, which is where a reader should
# look.  Set UASTACK_WARNINGS=1 to see them.
if not os.environ.get('UASTACK_WARNINGS'):
    warnings.filterwarnings('ignore', category=FutureWarning)
    warnings.filterwarnings('ignore', category=DeprecationWarning)
    try:
        from sklearn.exceptions import ConvergenceWarning
        warnings.filterwarnings('ignore', category=ConvergenceWarning)
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from uastack import config as C                                  # noqa: E402
from uastack import data as D                                     # noqa: E402
from uastack import report as R                                   # noqa: E402
from uastack import stages as S                                   # noqa: E402


# --------------------------------------------------------------- helpers
def _banner(text):
    print()
    print('=' * 72)
    print(f'  {text}')
    print('=' * 72, flush=True)


def _load(args):
    paths = D.locate(args.data_dir)
    print(f'  modelling data: {paths["model"]}')
    print(f'  other partitions: {len(paths["extra"])} found')
    df = D.load_modelling(paths)
    if args.subsample:
        df = df.sample(n=min(args.subsample, len(df)), random_state=0
                       ).reset_index(drop=True)
        print(f'  SUBSAMPLED to {len(df):,} rows -- for testing only')
    X, y = D.xy(df)
    print(f'  {len(y):,} records, positive rate {y.mean():.5f}')
    return paths, X, y


def _out(args, name):
    d = os.path.join(args.out_dir, name)
    os.makedirs(d, exist_ok=True)
    return d


def _write_all(out_dir, analysis, args, diagnostics=None, natural=None,
               extra_json=None, notes=()):
    R.write_table(out_dir, 'effect_by_arm', R.effect_table(analysis))
    R.write_table(out_dir, 'calibration_by_arm', R.calibration_table(analysis))
    if not analysis['paired'].empty:
        R.write_table(out_dir, 'paired_vs_conventional', analysis['paired'])
    if not analysis['equivalence'].empty:
        R.write_table(out_dir, 'equivalence_tost', R.equivalence_table(analysis))
    if isinstance(analysis['nadeau_bengio'], pd.DataFrame) and \
            not analysis['nadeau_bengio'].empty:
        R.write_table(out_dir, 'nadeau_bengio', analysis['nadeau_bengio'])
    if not analysis['per_repeat'].empty:
        R.write_table(out_dir, 'metrics_per_repeat', analysis['per_repeat'])
    if not analysis['per_fold'].empty:
        R.write_table(out_dir, 'metrics_per_fold', analysis['per_fold'])
    if diagnostics is not None and len(diagnostics):
        R.write_table(out_dir, 'feature_diagnostics', diagnostics)
    if natural is not None and len(natural):
        R.write_table(out_dir, 'natural_prevalence', natural)

    payload = R.provenance(args, extra_json)
    payload['tag'] = analysis['tag']
    payload['repeats'] = analysis['repeats']
    payload['effect_by_arm'] = R.effect_table(analysis)
    payload['calibration_by_arm'] = R.calibration_table(analysis)
    payload['equivalence'] = R.equivalence_table(analysis)
    if natural is not None:
        payload['natural_prevalence'] = natural
    R.write_results_json(out_dir, payload)
    path, text = R.write_summary(out_dir, analysis, diagnostics, natural, notes)
    print()
    print(text)
    print(f'  written to {out_dir}')


# --------------------------------------------------------------- commands
def cmd_check(args):
    _banner('check: data, premises and a short self-test')
    paths = D.locate(args.data_dir)
    print(f'  modelling data: {paths["model"]}')
    for p in paths['extra']:
        print(f'  partition     : {os.path.basename(p)[:70]}')
    print()
    if len(paths['extra']) == 4:
        info = D.describe_partitions(paths)
        for row in info['files']:
            print(f'  {row["n"]:>7,} rows  {row["positives"]:>7,} positive  '
                  f'rate {row["positive_rate"]:.5f}   {row["file"][:46]}')
        print()
        print(f'  positives shared across all five files: '
              f'{info["positive_pattern_overlap"]:.4f} of patterns')
        print(f'  natural-prevalence reconstruction possible: '
              f'{"yes" if info["premise_holds"] else "NO"}')
    else:
        print(f'  only {len(paths["extra"])} of the four other partitions found; '
              'the natural-prevalence analysis needs all five files')
    print()
    print('  running a self-test on 3,000 records (about a minute)...')
    t0 = time.time()
    df = D.load_modelling(paths).sample(n=3000, random_state=0).reset_index(drop=True)
    X, y = D.xy(df)
    out = _out(args, 'selftest')
    for loop in ('leaky', 'clean'):
        S.stage_base(X, y, out_dir=out, inner_loop=loop, resampling='smoteenn',
                     repeats=1, folds=[0], n_jobs=args.n_jobs, force=True,
                     verbose=False)
        f = S.load_folds(out, S.run_tag(loop, 'smoteenn'), 0)[0]
        cb, ca = f['class_before'], f['class_after']
        rate_b = int(cb['1']) / (int(cb['0']) + int(cb['1']))
        rate_a = int(ca['1']) / (int(ca['0']) + int(ca['1']))
        print(f'    {loop:6s}: meta-training rows {len(f["y_meta_train"]):>6,}   '
              f'positive rate before {rate_b:.4f} -> meta-training {rate_a:.4f}')
    print(f'  self-test finished in {time.time() - t0:.0f}s')
    print()
    print('  If the two lines above differ in the way the README describes,')
    print('  the installation is sound and the long runs can start.')


def cmd_protocol(args, inner_loop, resampling, title, name):
    _banner(title)
    paths, X, y = _load(args)
    out = _out(args, name)
    S.stage_base(X, y, out_dir=out, inner_loop=inner_loop, resampling=resampling,
                 repeats=args.repeats, folds=args.folds, n_jobs=args.n_jobs,
                 force=args.force, verbose=True)
    S.stage_meta(out_dir=out, inner_loop=inner_loop, resampling=resampling,
                 meta_kind=args.meta, force=args.force, verbose=True)
    diag = S.stage_diagnose(out_dir=out, inner_loop=inner_loop,
                            resampling=resampling, verbose=True)
    analysis = S.stage_analyse(out_dir=out, inner_loop=inner_loop,
                               resampling=resampling, meta_kind=args.meta)
    _write_all(out, analysis, args, diagnostics=diag,
               extra_json=dict(data_file=R.file_fingerprint(paths['model']),
                               n_records=int(len(y)),
                               positive_rate=float(y.mean())))
    return analysis


def cmd_main(args):
    return cmd_protocol(args, 'clean', 'smoteenn',
                        'main: clean inner loop, SMOTE-ENN inside the inner '
                        'training folds', 'main')


def cmd_legacy(args):
    return cmd_protocol(args, 'leaky', 'smoteenn',
                        'legacy: the earlier pipeline, for comparison',
                        'legacy')


def cmd_reference(args):
    out = []
    for res, nm in (('none', 'reference-none'),
                    ('class-weight', 'reference-classweight')):
        out.append(cmd_protocol(args, 'clean', res,
                                f'reference: no SMOTE-ENN, resampling={res}', nm))
    return out


def cmd_nonlinear(args):
    _banner('nonlinear: gradient-boosted meta-learner on cached predictions')
    out = _out(args, 'main')
    if not S.available_repeats(out, S.run_tag('clean', 'smoteenn')):
        raise SystemExit('Run "main" first; this reuses its cached base '
                         'predictions and adds only the meta stage.')
    S.stage_meta(out_dir=out, inner_loop='clean', resampling='smoteenn',
                 meta_kind='gbm', force=args.force, verbose=True)
    analysis = S.stage_analyse(out_dir=out, inner_loop='clean',
                               resampling='smoteenn', meta_kind='gbm')
    nl = _out(args, 'nonlinear')
    _write_all(nl, analysis, args, notes=(
        'A meta-learner that can form arbitrary functions of the predicted',
        'probability should gain nothing from being handed one.  Compare the',
        'arms here against the same arms in ../main.',
    ))
    return analysis


def cmd_natural(args):
    _banner('natural: calibration at the prevalence of the population')
    paths = D.locate(args.data_dir)
    full, rep = D.natural_prevalence_frame(paths)
    model_df, test_df, info = D.split_natural(full, test_size=args.test_size)
    print(f'  modelling set {info["n_model_set"]:,} rows at '
          f'{info["model_set_prevalence"]:.5f}')
    print(f'  held-out set  {info["n_test"]:,} rows at '
          f'{info["test_prevalence"]:.5f}')
    if args.subsample:
        model_df = model_df.sample(n=min(args.subsample, len(model_df)),
                                   random_state=0).reset_index(drop=True)
        test_df = test_df.sample(n=min(args.subsample, len(test_df)),
                                 random_state=0).reset_index(drop=True)
        print(f'  SUBSAMPLED for testing: {len(model_df):,} / {len(test_df):,}')
    out = _out(args, 'natural')
    nat = S.natural_prevalence_run(model_df, test_df, out_dir=out,
                                   n_jobs=args.n_jobs, verbose=True)
    R.write_table(out, 'natural_prevalence', nat)
    payload = R.provenance(args, dict(reconstruction=rep, split=info))
    payload['natural_prevalence'] = nat
    R.write_results_json(out, payload)
    print()
    print(nat[['config', 'arm', 'prevalence', 'brier', 'ece_equal_mass',
               'cal_slope', 'cal_intercept']].to_string(index=False))
    print(f'\n  written to {out}')
    return nat


def cmd_all(args):
    cmd_check(args)
    cmd_legacy(args)
    cmd_main(args)
    cmd_reference(args)
    cmd_nonlinear(args)
    cmd_natural(args)


COMMANDS = {'check': cmd_check, 'main': cmd_main, 'legacy': cmd_legacy,
            'reference': cmd_reference, 'nonlinear': cmd_nonlinear,
            'natural': cmd_natural, 'all': cmd_all}


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('command', choices=sorted(COMMANDS), help='what to run')
    ap.add_argument('--data-dir', nargs='*', default=None,
                    help='folder(s) holding the partition CSV files; by '
                         'default the project tree is searched')
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'output'),
                    help='where results and the cache are written')
    ap.add_argument('--repeats', type=int, default=5,
                    help='repeats of %d-fold cross-validation (default 5)' % C.N_OUTER)
    ap.add_argument('--folds', type=int, nargs='*', default=None,
                    help='run only these outer folds, 0-based, to split a '
                         'long run across sittings')
    ap.add_argument('--meta', choices=('logistic', 'gbm'), default='logistic',
                    help='meta-learner for the main analysis')
    ap.add_argument('--n-jobs', type=int, default=1,
                    help='threads for the forests; keep it the same across '
                         'runs for bit-identical output')
    ap.add_argument('--test-size', type=float, default=0.2,
                    help='held-out share for the natural-prevalence analysis')
    ap.add_argument('--subsample', type=int, default=0,
                    help='use only this many records; for testing the code, '
                         'never for results')
    ap.add_argument('--force', action='store_true',
                    help='recompute even if a cached result exists')
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    COMMANDS[args.command](args)
    print(f'\n  total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
