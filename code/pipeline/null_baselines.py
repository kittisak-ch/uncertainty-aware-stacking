#!/usr/bin/env python
"""Null baselines for the main analysis.

An ECE or a Brier score means nothing on its own.  Both need a reference: how
well would a model that knows nothing do?  This script supplies two -- the
Brier score of predicting the prevalence for everyone, and the ECE a perfectly
calibrated predictor would still show at this sample size and binning.

`natural_prevalence_run` already computes them; `stage_analyse` does not, so the
main tables carry an ECE with nothing to read it against.  This script fills
that gap **from the cache that is already on disk** -- no model is refitted and
no pipeline is re-run.  Every `meta_r*_<kind>.pkl` stores the pooled test-set
probabilities for every (configuration, arm, correction) cell together with the
outcomes, which is all a null baseline needs.

Three reference points are produced for each cell:

``brier_constant``
    The Brier score of predicting the prevalence for everyone.  A model whose
    Brier exceeds this is worse than no model at all as a producer of risks.
``ece_null_mean`` / ``ece_null_p95``
    What the ECE estimator reports when the model's own probabilities are
    *true* -- the floor of the estimator at this sample size and binning.  An
    observed ECE should be read as a multiple of this, not in the absolute.
``ece_constant``
    The ECE of the constant predictor, for completeness.

Usage
-----
    python null_baselines.py                    # every run under output/
    python null_baselines.py --runs main legacy
    python null_baselines.py --draws 200               # slower, tighter floor

Writes ``tables/null_baselines.csv`` and ``.tex`` (one row per repeat x
configuration x arm x correction) and ``tables/null_baselines_by_arm.csv`` and
``.tex`` (averaged over repeats and configurations, which is the shape the
manuscript's calibration table uses) into each run directory.
"""
from __future__ import annotations

import argparse
import glob
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from uastack import report as R                      # noqa: E402
from uastack.metrics import (                        # noqa: E402
    ece_equal_mass, ece_equal_width, ece_null, null_baselines,
)


# ----------------------------------------------------------------- discovery
def find_meta_files(out_dir):
    """Yield (run_name, run_dir, meta_pickle_path) for everything cached."""
    for path in sorted(glob.glob(os.path.join(
            out_dir, '*', 'cache', '*', 'meta_r*_*.pkl'))):
        run_dir = os.path.dirname(os.path.dirname(os.path.dirname(path)))
        yield os.path.basename(run_dir), run_dir, path


def parse_meta_name(path):
    """meta_r3_logistic.pkl -> (3, 'logistic')."""
    stem = os.path.basename(path)[len('meta_r'):-len('.pkl')]
    r, _, kind = stem.partition('_')
    return int(r), kind


# ------------------------------------------------------------------- compute
def cell_rows(pooled, *, draws, n_bins, repeat, tag, verbose):
    rows = []
    cells = sorted(pooled.items(), key=lambda kv: (kv[0][0], kv[0][1]))
    for n, ((cfgname, arm), d) in enumerate(cells, 1):
        y = np.asarray(d['y'], int)
        base = float(y.mean())
        const = np.full(len(y), base)
        shared = dict(
            config=cfgname, arm=arm, repeat=repeat, tag=tag, n=int(len(y)),
            prevalence=base,
            brier_constant=float(np.mean((y - base) ** 2)),
            ece_constant=ece_equal_mass(y, const, n_bins),
        )
        for corr in [c for c in d if c not in ('y', 'cols')]:
            p = np.asarray(d[corr], float)
            nb = ece_null(p, n_bins, draws=draws, estimator=ece_equal_mass)
            obs_em = ece_equal_mass(y, p, n_bins)
            obs_ew = ece_equal_width(y, p, n_bins)
            rows.append(dict(
                shared, correction=corr,
                brier=float(np.mean((y - p) ** 2)),
                ece_equal_mass=obs_em,
                ece_equal_width=obs_ew,
                ece_null_mean=nb['null_mean'],
                ece_null_sd=nb['null_sd'],
                ece_null_p95=nb['null_p95'],
                ece_over_null=obs_em / nb['null_mean'] if nb['null_mean'] else np.nan,
                brier_over_constant=(float(np.mean((y - p) ** 2))
                                     / shared['brier_constant']),
                beats_constant=bool(np.mean((y - p) ** 2) < shared['brier_constant']),
            ))
        if verbose:
            print(f'    [{n:>3}/{len(cells)}] {cfgname:<14} {arm}', flush=True)
    return rows


def by_arm(df):
    """Average over repeats and configurations -- the manuscript's table shape."""
    num = ['brier', 'brier_constant', 'brier_over_constant',
           'ece_equal_mass', 'ece_equal_width', 'ece_null_mean',
           'ece_null_p95', 'ece_over_null']
    g = df.groupby(['arm', 'correction'])[num].mean().reset_index()
    g['n_cells'] = (df.groupby(['arm', 'correction'])['brier']
                      .size().reset_index(drop=True))
    return g.sort_values(['arm', 'correction'])


# ---------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'output'))
    ap.add_argument('--runs', nargs='*', default=None,
                    help='run directory names; default is all of them')
    ap.add_argument('--draws', type=int, default=200,
                    help='resamples for the ECE floor.  The default of 200 '
                         'matches what the natural-prevalence run already '
                         'used, so every floor in the paper is computed the '
                         'same way; --draws 50 is a four-times-faster preview')
    ap.add_argument('--bins', type=int, default=10)
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args(argv)

    found = list(find_meta_files(args.out_dir))
    if not found:
        raise SystemExit(f'no meta cache under {args.out_dir}; run the pipeline '
                         'first, or point --out-dir at the right folder')

    runs = {}
    for name, run_dir, path in found:
        if args.runs and name not in args.runs:
            continue
        runs.setdefault((name, run_dir), []).append(path)

    if not runs:
        raise SystemExit(f'--runs matched nothing; available: '
                         f'{sorted({n for n, _, _ in found})}')

    for (name, run_dir), paths in sorted(runs.items()):
        print(f'\n=== {name}  ({len(paths)} cached repeat-files) ===', flush=True)
        t0, rows = time.time(), []
        for path in sorted(paths):
            repeat, kind = parse_meta_name(path)
            with open(path, 'rb') as fh:
                M = pickle.load(fh)
            print(f'  repeat {repeat} ({kind})', flush=True)
            rows += cell_rows(M['pooled'], draws=args.draws, n_bins=args.bins,
                              repeat=repeat, tag=M.get('tag', kind),
                              verbose=not args.quiet)
        df = pd.DataFrame(rows)
        R.write_table(run_dir, 'null_baselines', df)
        agg = by_arm(df)
        R.write_table(run_dir, 'null_baselines_by_arm', agg)

        print(f'\n  {len(df)} cells in {time.time() - t0:.0f} s '
              f'-> {os.path.join(run_dir, "tables")}')
        show = agg[agg.correction == 'raw'][
            ['arm', 'brier', 'brier_constant', 'ece_equal_mass',
             'ece_null_mean', 'ece_over_null']]
        print(show.to_string(index=False,
                             float_format=lambda v: f'{v:.5f}'))
        worse = agg[(agg.correction == 'raw')
                    & (agg.brier >= agg.brier_constant)]
        if len(worse):
            print('\n  WORSE THAN PREDICTING THE PREVALENCE FOR EVERYONE: '
                  + ', '.join(worse.arm))
    print()


if __name__ == '__main__':
    main()
