"""Writing the results out.

Three kinds of output.

``tables/*.csv`` and ``tables/*.tex`` are the numbers, in a form that can be
read in a spreadsheet and pasted into the manuscript.  The LaTeX files hold
the rows only, between ``\\midrule`` and ``\\bottomrule``, so the caption and
the column specification stay in the manuscript where they belong.

``results.json`` holds everything, including the hyperparameters, the seeds
and the data provenance, so a number in the paper can be traced to the run
that produced it.

``SUMMARY.txt`` is the part a person reads first: what the run found, in
sentences, with the comparison against the earlier numbers spelled out.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from . import config as C
from .models import hyperparameter_record

#: What the earlier analysis of this dataset reported, so every run can say
#: what changed.
SUBMITTED = {
    'UA-Entropy': -0.000768,
    'Basis-Absdev': -0.000656,
    'Basis-Var': -0.000789,
    'Basis-Logit': -0.006824,
    'UA-Dispersion': +0.000024,
    'prior-shift-correction': -0.017262,
    'ece_raw': 0.1845,
    'ece_prior_corrected': 0.1618,
}


def _dirs(out_dir):
    for sub in ('tables', 'figures'):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    return out_dir


def write_table(out_dir, name, df, float_format='%.6f', index=False):
    """One table, as CSV and as LaTeX rows."""
    _dirs(out_dir)
    csv_path = os.path.join(out_dir, 'tables', f'{name}.csv')
    df.to_csv(csv_path, index=index, float_format=float_format.replace('%', '%'))
    tex_path = os.path.join(out_dir, 'tables', f'{name}.tex')
    with open(tex_path, 'w', encoding='utf-8') as fh:
        for _, row in df.iterrows():
            cells = []
            for v in row.tolist():
                if isinstance(v, float) and np.isfinite(v):
                    cells.append(float_format % v)
                elif isinstance(v, float):
                    cells.append('--')
                else:
                    cells.append(str(v).replace('_', r'\_'))
            fh.write(' & '.join(cells) + r' \\' + '\n')
    return csv_path, tex_path


def effect_table(analysis, correction='raw'):
    """Mean dBrier per arm per configuration, with the across-repeat spread."""
    spread = analysis['spread'].copy()
    if spread.empty:
        return spread
    out = spread.pivot_table(index='arm', values=['mean', 'sd', 'min', 'max'],
                             aggfunc='mean')
    out = out[['mean', 'sd', 'min', 'max']].sort_values('mean')
    out.insert(0, 'arm', out.index)
    out.insert(1, 'submitted', [SUBMITTED.get(a, np.nan) for a in out.index])
    out['moved_by'] = out['mean'] - out['submitted']
    return out.reset_index(drop=True)


def calibration_table(analysis):
    """Brier, ECE and the calibration slope for each arm under each correction."""
    pr = analysis['per_repeat']
    if pr.empty:
        return pr
    g = (pr.groupby(['arm', 'correction'])
           [['brier', 'ece', 'ece_equal_mass', 'logloss',
             'cal_intercept', 'cal_slope', 'mean_predicted']]
           .mean().reset_index())
    return g.sort_values(['arm', 'correction'])


def equivalence_table(analysis):
    e = analysis['equivalence']
    if e.empty:
        return e
    g = (e.groupby(['config', 'control'])
          [['d_brier', 'lo90', 'hi90', 'p_equivalence']].mean().reset_index())
    g['equivalent'] = g['p_equivalence'] < 0.05
    g['margin'] = C.TOST_MARGIN_BRIER
    return g


def write_results_json(out_dir, payload):
    _dirs(out_dir)
    path = os.path.join(out_dir, 'results.json')
    with open(path, 'w', encoding='utf-8') as fh:
        json.dump(payload, fh, indent=2, default=_jsonable)
    return path


def _jsonable(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, pd.DataFrame):
        return o.to_dict(orient='records')
    return str(o)


#: Arguments that hold a filesystem path.  They are useful while running and
#: meaningless (and identifying) in a published record, so they are dropped.
PATH_ARGS = ('data_dir', 'out_dir')


def file_fingerprint(path):
    """Identify an input file without disclosing where it sat on disk.

    Returns its base name, its size and the SHA-256 of its bytes, which is
    what a reader actually needs to confirm they hold the same file.
    """
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return dict(name=os.path.basename(path),
                bytes=os.path.getsize(path),
                sha256=h.hexdigest())


def provenance(args=None, extra=None):
    import sklearn
    rec = dict(
        generated_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
        python=platform.python_version(),
        platform=platform.platform(),
        numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
        seeds=dict(outer=C.OUTER_SEED, inner=C.INNER_SEED, smote=C.SMOTE_SEED,
                   bootstrap=C.BOOT_SEED, repeat_stride=C.REPEAT_STRIDE),
        n_outer=C.N_OUTER, n_inner=C.N_INNER,
        tost_margin_brier=C.TOST_MARGIN_BRIER,
        hyperparameters=hyperparameter_record(),
    )
    try:
        import imblearn
        rec['imbalanced_learn'] = imblearn.__version__
    except Exception:
        rec['imbalanced_learn'] = 'not installed'
    if args is not None:
        rec['command'] = {k: v for k, v in vars(args).items()
                          if k not in PATH_ARGS}
    if extra:
        rec.update(extra)
    return rec


# --------------------------------------------------------------- summary
def write_summary(out_dir, analysis, diagnostics=None, natural=None, notes=()):
    _dirs(out_dir)
    path = os.path.join(out_dir, 'SUMMARY.txt')
    L = []
    w = L.append
    tag = analysis['tag']
    rs = analysis['repeats']
    w('=' * 78)
    w(f'  {tag}   {len(rs)} repeat(s) of {C.N_OUTER}-fold cross-validation')
    w('=' * 78)
    w('')

    eff = effect_table(analysis)
    if not eff.empty:
        w('Change in Brier score against conventional stacking.')
        w('Negative is better.  "submitted" is the value reported by the')
        w('earlier analysis; "moved_by" is how far this run moved it.')
        w('')
        w(f'  {"arm":16s} {"mean":>11s} {"sd":>10s} {"submitted":>11s} {"moved by":>11s}')
        for _, r in eff.iterrows():
            sub = '' if not np.isfinite(r['submitted']) else f'{r["submitted"]:+.6f}'
            mv = '' if not np.isfinite(r['moved_by']) else f'{r["moved_by"]:+.6f}'
            w(f'  {r["arm"]:16s} {r["mean"]:+11.6f} {r["sd"]:10.6f} {sub:>11s} {mv:>11s}')
        w('')
        # A crude screening check of whether an effect clears the run-to-run
        # spread.  It is NOT a
        # significance test and must never be quoted as one.  It uses only the
        # standard deviation BETWEEN repeats: it ignores fold-level variance
        # and makes no correction for the overlap between training sets in
        # repeated cross-validation.  Checked against the corrected test on
        # two runs, it disagreed on 4 of 8 arms in one and 7 of 8 in the
        # other, always in the same direction -- it calls effects real that
        # are not.  The Nadeau-Bengio table below is the one to read.
        inside, outside = [], []
        single = len(rs) < 2
        for _, r in eff.iterrows():
            if r['arm'] == 'Conventional' or not np.isfinite(r['sd']):
                continue
            (inside if abs(r['mean']) <= r['sd'] else outside).append(r['arm'])
        if single:
            w('  Only one repeat was run, so there is no spread to compare the')
            w('  effects against.  Run at least three repeats before reading')
            w('  an effect of this size as real.')
            w('')
        elif inside or outside:
            w('  Screening check against the spread between repeats of the same')
            w('  pipeline.  THIS IS NOT A SIGNIFICANCE TEST: it ignores')
            w('  fold-level variance and the overlap between training sets, and')
            w('  it calls effects real that the corrected test does not.  Use')
            w('  the Nadeau-Bengio table below instead.')
            w('')
            w('    below that spread : ' + (', '.join(inside) or 'none'))
            w('    above that spread : ' + (', '.join(outside) or 'none'))
            w('')

    cal = calibration_table(analysis)
    if not cal.empty:
        w('Calibration.  A slope below 1 means the probabilities are more spread')
        w('out than the outcomes warrant; an intercept away from 0 is a level shift.')
        w('')
        w(f'  {"arm":16s} {"correction":16s} {"Brier":>9s} {"ECE":>8s} '
          f'{"ECE(eq)":>8s} {"slope":>7s} {"intercept":>10s}')
        for _, r in cal.iterrows():
            w(f'  {r["arm"]:16s} {r["correction"]:16s} {r["brier"]:9.6f} '
              f'{r["ece"]:8.4f} {r["ece_equal_mass"]:8.4f} '
              f'{r["cal_slope"]:7.3f} {r["cal_intercept"]:+10.3f}')
        w('')

    eq = equivalence_table(analysis)
    if not eq.empty:
        w(f'Equivalence of each control to the entropy arm, TOST at a margin of')
        w(f'{C.TOST_MARGIN_BRIER:.6f} Brier fixed before the analysis.')
        w('')
        for ctrl, g in eq.groupby('control'):
            n_eq = int(g['equivalent'].sum())
            w(f'  {ctrl:16s} equivalent in {n_eq} of {len(g)} configurations '
              f'(mean difference {g["d_brier"].mean():+.6f})')
        w('')

    nb = analysis['nadeau_bengio']
    if isinstance(nb, pd.DataFrame) and not nb.empty:
        sub = nb[nb['correction'] == 'raw']
        if not sub.empty:
            w('Corrected resampled t-test over folds (Nadeau and Bengio), which')
            w('accounts for the overlap between training sets in repeated CV.')
            w('')
            for _, r in sub.iterrows():
                w(f'  {r["arm"]:16s} mean {r["mean"]:+.6f}  '
                  f'95% CI [{r["lo"]:+.6f}, {r["hi"]:+.6f}]  p = {r["p"]:.4f}')
            w('')

    if diagnostics is not None and len(diagnostics):
        w('What the meta-features contain.')
        w('')
        g = diagnostics.groupby('learner')[['r2_H_on_B', 'r2_H_on_quadratic']].mean()
        for learner, r in g.iterrows():
            w(f'  entropy of {learner:4s}: R2 on p(1-p) = {r["r2_H_on_B"]:.5f}, '
              f'on (1, p, p^2) = {r["r2_H_on_quadratic"]:.5f}')
        if 'r_V_B' in diagnostics:
            t = diagnostics.dropna(subset=['r_V_B']).groupby('learner')[
                ['r_V_B', 'r2_V_on_B']].mean()
            for learner, r in t.iterrows():
                w(f'  across-tree variance of {learner:4s} against p(1-p): '
                  f'r = {r["r_V_B"]:+.4f}, R2 = {r["r2_V_on_B"]:.5f}')
        w('')

    if natural is not None and len(natural):
        w('Calibration on the held-out set at the natural prevalence.')
        w('')
        for _, r in natural.iterrows():
            w(f'  {r["config"]:13s} {r["arm"]:14s} prevalence {r["prevalence"]:.4f}  '
              f'Brier {r["brier"]:.6f}  ECE {r["ece_equal_mass"]:.4f}  '
              f'slope {r["cal_slope"]:.3f}')
        w('')

    for n in notes:
        w(n)
    if notes:
        w('')

    text = '\n'.join(L)
    with open(path, 'w', encoding='utf-8') as fh:
        fh.write(text + '\n')
    return path, text
