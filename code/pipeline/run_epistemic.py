#!/usr/bin/env python
"""A proper estimate of epistemic uncertainty, and what it is worth.

Raw across-tree variance is not the variance estimator of Mentch and Hooker,
and a study that rests on it is open to the objection that the epistemic
feature was never estimated properly in the first place.  Two estimators that
are proper:

* the **infinitesimal jackknife** variance for random forests (Wager, Hastie
  and Efron, 2014), defined only for a bagged forest;
* a **bootstrap ensemble**, defined for any learner, so that every base
  learner can have an epistemic feature rather than only the forests.

This script computes both, on the configuration **RF + LR + ET**:

* **RF** gets the infinitesimal jackknife variance of Wager, Hastie and Efron,
  computed with `forestci`.
* **ET** gets a bootstrap ensemble.  The jackknife is undefined for it: the
  tuned ET uses ``bootstrap=False``, so there is no resampling for a jackknife
  to differentiate.
* **LR** gets a bootstrap ensemble, so the non-tree learner is covered too.

Every arm is computed on the same folds, from the same base learners, in the
same run, so the question -- does a proper epistemic estimator beat a curvature
control with no uncertainty content? -- is answered internally and does not
depend on numbers carried over from another machine.

Two choices worth knowing about
-------------------------------

**The bootstrap resamples the training matrix the pipeline actually builds**,
after SMOTE-ENN, not the real rows before it.  Two reasons, and the second is
the stronger one: it avoids a second SMOTE-ENN per replicate, and it keeps
duplicated rows out of SMOTE's nearest-neighbour search, where ties make the
interpolation degenerate.  What the feature measures is therefore the
dispersion of the learner as the pipeline deploys it.

**`forestci` is called with ``class_index=1``** so the jackknife is taken over
the trees' ``predict_proba`` values.  Without that argument it falls back to
hard 0/1 votes, whose variance across trees is p(1-p) by construction -- which
is the curvature control this study uses, and would make the comparison
circular rather than informative.

Usage
-----
    python run_epistemic.py
    python run_epistemic.py --repeats 1 --B 5 --subsample 4000   # a quick check

Caches one pickle per (repeat, fold) and skips what is already there, so an
interrupted run resumes.
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import warnings

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

if not os.environ.get('UASTACK_WARNINGS'):
    warnings.filterwarnings('ignore')

from sklearn.base import clone                                  # noqa: E402
from sklearn.model_selection import StratifiedKFold             # noqa: E402
from sklearn.preprocessing import StandardScaler                # noqa: E402

from uastack import config as C                                 # noqa: E402
from uastack import data as D                                   # noqa: E402
from uastack import inference as I                              # noqa: E402
from uastack import report as R                                 # noqa: E402
from uastack.features import (                                  # noqa: E402
    bernoulli_variance, entropy_binary, tree_variance,
    variance_diagnostics,
)
from uastack.metrics import all_metrics, null_baselines         # noqa: E402
from uastack.models import base_models, meta_model              # noqa: E402

#: The configuration this analysis runs on.  SVM is excluded: a 20-replicate
#: bootstrap of it costs about nineteen hours per repeat at this sample size,
#: and the question being answered does not depend on which learners are in
#: the stack.  RF+LR+ET still covers both tree learners and the linear one,
#: which is exactly the split the two estimators fall along: the jackknife
#: needs a bagged forest, the bootstrap ensemble works for anything.
CONFIG = ('RF', 'LR', 'ET')
TREES = ('RF', 'ET')

#: feature key -> what it is
FEATURES = {
    'p': 'predicted probability',
    'H': 'binary entropy of p',
    'B': 'p(1-p): the curvature control, no uncertainty content',
    'V': 'variance of the per-tree probability (tree learners only)',
    'ij': 'infinitesimal jackknife variance, Wager-Hastie-Efron (RF only)',
    'bt': 'variance over B bootstrap refits of the learner',
}


def arm_columns(arm):
    """(learner, feature) pairs for each arm, or None if the arm is empty."""
    p = [(b, 'p') for b in CONFIG]
    if arm == 'Conventional':
        return p
    if arm == 'Basis-Var':
        return p + [(b, 'B') for b in CONFIG]
    if arm == 'UA-Entropy':
        return p + [(b, 'H') for b in CONFIG]
    if arm == 'UA-Dispersion':
        return p + [(b, 'V') for b in CONFIG if b in TREES]
    if arm == 'UA-IJ':
        return p + [('RF', 'ij')]
    if arm == 'UA-Boot':
        return p + [(b, 'bt') for b in CONFIG]
    if arm == 'UA-Proper':
        # both prescriptions taken literally: the jackknife where it is
        # defined, a bootstrap ensemble everywhere else
        return p + [('RF', 'ij')] + [(b, 'bt') for b in CONFIG if b != 'RF']
    raise KeyError(arm)


ARMS = ('Conventional', 'Basis-Var', 'UA-Entropy', 'UA-Dispersion',
        'UA-IJ', 'UA-Boot', 'UA-Proper')
REFERENCE = 'Conventional'


# ------------------------------------------------------------ the two features
def bootstrap_variance(est, Xr, yr, blocks, *, B, seed, n_jobs):
    """Variance of the predicted probability over B bootstrap refits.

    `blocks` is a list of matrices to predict.  Returns a list of variance
    vectors, one per block.  Replicates that lose a class are redrawn; after
    ten failures the replicate is skipped and the count is returned so the
    caller can report it.
    """
    rng = np.random.default_rng(seed)
    n = len(yr)
    acc = [[] for _ in blocks]
    skipped = 0
    for _ in range(B):
        for _attempt in range(10):
            idx = rng.integers(0, n, n)
            if len(np.unique(yr[idx])) > 1:
                break
        else:
            skipped += 1
            continue
        m = clone(est)
        if 'n_jobs' in m.get_params():
            m.set_params(n_jobs=n_jobs)
        m.fit(Xr[idx], yr[idx])
        for j, Xq in enumerate(blocks):
            if hasattr(m, 'predict_proba'):
                acc[j].append(m.predict_proba(Xq)[:, 1])
            else:                                  # e.g. SVC(probability=False)
                acc[j].append(m.decision_function(Xq))
    out = [np.var(np.asarray(a), axis=0, ddof=1) if len(a) > 1
           else np.zeros(len(b)) for a, b in zip(acc, blocks)]
    return out, skipped


def jackknife_variance(forest, n_train, blocks):
    """Infinitesimal jackknife variance of the forest's class-1 probability.

    Returns (list of vectors, note).  `note` is empty on success and carries
    the reason on failure, so a problem is reported rather than silently
    turning into a column of zeros.
    """
    try:
        import forestci as fci
    except ImportError:
        return [np.zeros(len(b)) for b in blocks], 'forestci not installed'
    if not getattr(forest, 'bootstrap', False):
        return ([np.zeros(len(b)) for b in blocks],
                'undefined: the forest was fitted with bootstrap=False')
    out = []
    for Xq in blocks:
        try:
            v = fci.random_forest_error(
                forest, (n_train, Xq.shape[1]), Xq, class_index=1,
                calibrate=True, memory_constrained=True, memory_limit=600)
        except Exception as exc:                   # noqa: BLE001 - report it
            return ([np.zeros(len(b)) for b in blocks],
                    f'{exc.__class__.__name__}: {exc}')
        out.append(np.maximum(np.asarray(v, float), 0.0))
    return out, ''


# ----------------------------------------------------------------- one fold
def fold_8d(X, y, tr, te, *, inner_seed, smote_seed, boot_seed, B, n_jobs,
            verbose=True, label=''):
    """The clean protocol of `uastack.protocols.outer_fold`, plus ij and bt.

    The ordinary columns are produced exactly as the main analysis produces
    them -- same splits, same seeds, same scaler placement -- so `Conventional`
    and `Basis-Var` here are the same quantities as in `output/main`.
    """
    from uastack.protocols import _resampler, _counts

    t_fold = time.time()
    Xtr, Xte, ytr = X[tr], X[te], np.asarray(y[tr], int)
    models = {k: v for k, v in base_models(n_jobs=n_jobs).items()
              if k in CONFIG}
    rec = {'test_index': np.asarray(te, np.int32),
           'y_test': np.asarray(y[te], np.int8),
           'class_before': _counts(ytr), 'notes': {}}

    inner = list(StratifiedKFold(C.N_INNER, shuffle=True,
                                 random_state=inner_seed).split(Xtr, ytr))
    blank = lambda: np.zeros(len(ytr))                          # noqa: E731
    oof = {n: {k: blank() for k in ('p', 'V', 'ij', 'bt')} for n in CONFIG}
    timing = {n: 0.0 for n in CONFIG}
    after, skipped_total = [], 0

    for f, (itr, iva) in enumerate(inner, 1):
        sc = StandardScaler().fit(Xtr[itr])
        Xi_tr, Xi_va = sc.transform(Xtr[itr]), sc.transform(Xtr[iva])
        res = _resampler('smoteenn', smote_seed)
        Xi_res, yi_res = res.fit_resample(Xi_tr, ytr[itr])
        yi_res = np.asarray(yi_res, int)
        after.append(_counts(yi_res))

        for name, est in models.items():
            t0 = time.time()
            m = clone(est).fit(Xi_res, yi_res)
            oof[name]['p'][iva] = m.predict_proba(Xi_va)[:, 1]
            if name in TREES:
                oof[name]['V'][iva] = tree_variance(m, Xi_va)
            if name == 'RF':
                (v,), note = jackknife_variance(m, len(yi_res), [Xi_va])
                oof[name]['ij'][iva] = v
                if note:
                    rec['notes'].setdefault('ij', note)
            (bv,), sk = bootstrap_variance(
                est, Xi_res, yi_res, [Xi_va],
                B=B, seed=boot_seed + 97 * f, n_jobs=n_jobs)
            oof[name]['bt'][iva] = bv
            skipped_total += sk
            timing[name] += time.time() - t0
        if verbose:
            print(f'    {label}inner {f}/{C.N_INNER} done '
                  f'({time.time() - t_fold:.0f}s)', flush=True)

    # the model that scores the untouched outer test fold
    sc = StandardScaler().fit(Xtr)
    Xr_raw, Xt = sc.transform(Xtr), sc.transform(Xte)
    res = _resampler('smoteenn', smote_seed)
    Xr, yr = res.fit_resample(Xr_raw, ytr)
    yr = np.asarray(yr, int)
    rec['class_after_base'] = _counts(yr)
    rec['class_after'] = _counts(ytr)

    test = {n: {} for n in CONFIG}
    for name, est in models.items():
        t0 = time.time()
        m = clone(est).fit(Xr, yr)
        test[name]['p'] = m.predict_proba(Xt)[:, 1]
        test[name]['V'] = tree_variance(m, Xt) if name in TREES else np.zeros(len(Xt))
        if name == 'RF':
            (v,), note = jackknife_variance(m, len(yr), [Xt])
            test[name]['ij'] = v
            if note:
                rec['notes'].setdefault('ij', note)
        else:
            test[name]['ij'] = np.zeros(len(Xt))
        (bv,), sk = bootstrap_variance(est, Xr, yr, [Xt],
                                       B=B, seed=boot_seed + 7, n_jobs=n_jobs)
        test[name]['bt'] = bv
        skipped_total += sk
        timing[name] += time.time() - t0

    for name in CONFIG:
        for d in (oof[name], test[name]):
            d['H'] = entropy_binary(d['p'])
            d['B'] = bernoulli_variance(d['p'])

    rec.update(y_meta_train=np.asarray(ytr, np.int8),
               inner_class_after=after,
               oof={n: {k: np.asarray(v, np.float32) for k, v in d.items()}
                    for n, d in oof.items()},
               test={n: {k: np.asarray(v, np.float32) for k, v in d.items()}
                     for n, d in test.items()},
               timing=timing, t_fold=time.time() - t_fold,
               bootstrap_B=B, bootstrap_replicates_skipped=skipped_total)
    return rec


# ------------------------------------------------------------------ stages
def stack(fold, where, cols):
    return np.column_stack([fold[where][b][k] for b, k in cols]).astype(float)


def run_folds(X, y, out_dir, *, repeats, B, n_jobs, force, verbose):
    cache = os.path.join(out_dir, 'cache')
    os.makedirs(cache, exist_ok=True)
    for r in range(repeats):
        o_seed = C.OUTER_SEED + r * C.REPEAT_STRIDE
        i_seed = C.INNER_SEED + r * C.REPEAT_STRIDE
        s_seed = C.SMOTE_SEED + r * C.REPEAT_STRIDE
        splits = list(StratifiedKFold(C.N_OUTER, shuffle=True,
                                      random_state=o_seed).split(X, y))
        for k, (tr, te) in enumerate(splits, 1):
            path = os.path.join(cache, f'r{r}_fold{k}.pkl')
            if os.path.exists(path) and not force:
                print(f'  repeat {r} fold {k}: cached', flush=True)
                continue
            print(f'  repeat {r} fold {k}  [B={B}]', flush=True)
            rec = fold_8d(X, y, tr, te, inner_seed=i_seed, smote_seed=s_seed,
                          boot_seed=C.BOOT_SEED + r * C.REPEAT_STRIDE, B=B,
                          n_jobs=n_jobs, verbose=verbose,
                          label=f'r{r} f{k} ')
            rec.update(repeat=r, fold=k, outer_seed=o_seed,
                       inner_seed=i_seed, smote_seed=s_seed)
            with open(path, 'wb') as fh:
                pickle.dump(rec, fh, protocol=4)
            print(f'    fold done in {rec["t_fold"]:.0f}s', flush=True)


def analyse(out_dir, *, meta_kind, verbose=True):
    cache = os.path.join(out_dir, 'cache')
    files = sorted(f for f in os.listdir(cache) if f.startswith('r'))
    per_fold, diffs, pooled_rows = [], {}, []
    n_tr = n_te = None

    by_repeat = {}
    for f in files:
        with open(os.path.join(cache, f), 'rb') as fh:
            by_repeat.setdefault(pickle.load(fh)['repeat'], []).append(f)

    for r, names in sorted(by_repeat.items()):
        folds = []
        for nm in sorted(names):
            with open(os.path.join(cache, nm), 'rb') as fh:
                folds.append(pickle.load(fh))
        n_total = int(max(f['test_index'].max() for f in folds)) + 1
        store = {a: np.full(n_total, np.nan) for a in ARMS}
        yy = np.full(n_total, -1, np.int8)

        for fold in folds:
            ix, yte = fold['test_index'], np.asarray(fold['y_test'], int)
            yy[ix] = yte
            n_tr = len(fold['y_meta_train']); n_te = len(yte)
            for arm in ARMS:
                cols = arm_columns(arm)
                Ztr, Zte = stack(fold, 'oof', cols), stack(fold, 'test', cols)
                sc = StandardScaler().fit(Ztr)
                est = meta_model(meta_kind, C.N_INNER)
                est.fit(sc.transform(Ztr), np.asarray(fold['y_meta_train'], int))
                p = est.predict_proba(sc.transform(Zte))[:, 1]
                store[arm][ix] = p
                m = all_metrics(yte, p)
                m.update(arm=arm, repeat=r, fold=int(fold['fold']))
                per_fold.append(m)

        keep = yy >= 0
        y = yy[keep]
        for arm in ARMS:
            p = store[arm][keep]
            m = all_metrics(y, p, with_null=True)
            m.update({f'null_{k}': v for k, v in null_baselines(y, p).items()})
            m.update(arm=arm, repeat=r)
            pooled_rows.append(m)
            if arm != REFERENCE:
                d = ((y - p) ** 2) - ((y - store[REFERENCE][keep]) ** 2)
                diffs.setdefault(arm, []).append(float(d.mean()))

    pooled = pd.DataFrame(pooled_rows)
    fold_df = pd.DataFrame(per_fold)

    # paired inference over folds, the same machinery as the main analysis
    nb = []
    for arm, per_repeat in sorted(diffs.items()):
        sub = fold_df[fold_df.arm == arm].sort_values(['repeat', 'fold'])
        ref = fold_df[fold_df.arm == REFERENCE].sort_values(['repeat', 'fold'])
        fold_diffs = (sub.brier.to_numpy() - ref.brier.to_numpy())
        row = I.nadeau_bengio(fold_diffs, n_tr, n_te)
        row.update(arm=arm, mean_over_repeats=float(np.mean(per_repeat)),
                   sd_over_repeats=float(np.std(per_repeat, ddof=1))
                   if len(per_repeat) > 1 else float('nan'))
        nb.append(row)
    return dict(pooled=pooled, per_fold=fold_df,
                nadeau_bengio=pd.DataFrame(nb))


def feature_diagnostics(out_dir):
    """How much of each dispersion feature is just p(1-p)?

    This is the number the whole question turns on.  Across-tree variance
    regresses on p(1-p) at R2 = 0.67-0.78; the same quantity for the
    jackknife and the bootstrap says whether a proper estimator escapes the
    curvature it is being compared against.
    """
    cache = os.path.join(out_dir, 'cache')
    acc = {}
    for f in sorted(os.listdir(cache)):
        with open(os.path.join(cache, f), 'rb') as fh:
            rec = pickle.load(fh)
        for learner, d in rec['oof'].items():
            for key in ('V', 'ij', 'bt'):
                v = np.asarray(d[key], float)
                if not np.any(v):
                    continue
                a = acc.setdefault((learner, key), [[], []])
                a[0].append(np.asarray(d['p'], float))
                a[1].append(v)
    rows = []
    for (learner, key), (ps, vs) in sorted(acc.items()):
        p = np.concatenate(ps); v = np.concatenate(vs)
        dg = variance_diagnostics(p, v)
        dg.update(learner=learner, feature=key,
                  what=FEATURES[key], n=int(len(p)))
        rows.append(dg)
    return pd.DataFrame(rows)


def summary(out_dir, res, extra):
    L = ['=' * 78,
         '  A proper epistemic estimator, and what it is worth',
         '=' * 78, '',
         f'  configuration {"+".join(CONFIG)}   bootstrap B = {extra["B"]}   '
         f'{extra["repeats"]} repeat(s) of {C.N_OUTER}-fold', '',
         '  RF   infinitesimal jackknife (Wager, Hastie and Efron)',
         '  ET   bootstrap ensemble; the jackknife is undefined because the',
         '       tuned ET uses bootstrap=False',
         '  LR   bootstrap ensemble', '']
    if extra.get('ij_note'):
        L += [f'  !! jackknife note: {extra["ij_note"]}', '']

    L += ['Change in Brier score against the conventional probability-only',
          'stack.  Negative is better.', '',
          f'  {"arm":<16}{"mean":>12}{"sd":>11}{"NB p":>10}{"95% CI":>26}']
    nb = res['nadeau_bengio'].sort_values('mean')
    for _, r in nb.iterrows():
        sd = '' if np.isnan(r.sd_over_repeats) else f'{r.sd_over_repeats:11.6f}'
        L.append(f'  {r.arm:<16}{r["mean"]:12.6f}{sd:>11}{r["p"]:10.4f}'
                 f'   [{r.lo:+.6f}, {r.hi:+.6f}]')

    diag = extra.get('diagnostics')
    if diag is not None and len(diag):
        L += ['', 'How much of each dispersion feature is curvature already?',
              'R2 of the feature regressed on p(1-p), pooled over all',
              'out-of-fold rows.  The manuscript reports 0.67-0.78 for the',
              'across-tree variance; a proper estimator should sit lower.', '']
        cols = [c for c in ('learner', 'feature', 'r_V_B', 'r2_V_on_B',
                            'r2_V_on_quadratic', 'ratio_v_over_B', 'n')
                if c in diag.columns]
        L += ['  ' + l for l in
              diag[cols].to_string(index=False).splitlines()]

    L += ['', 'The question this run answers: does a proper epistemic estimator',
          'beat Basis-Var, a feature with no uncertainty content at all?', '']
    piv = res['pooled'][res['pooled'].arm.isin(ARMS)]
    g = piv.groupby('arm')[['brier', 'ece_equal_mass', 'cal_slope',
                            'auc']].mean()
    L += ['  ' + l for l in g.round(6).to_string().splitlines()]
    L += ['', 'Compare Conventional and Basis-Var here against output/main: they',
          'are the same quantities, so a large gap means the two runs are not',
          'directly comparable and this analysis must be read on its own.', '']
    text = '\n'.join(L)
    with open(os.path.join(out_dir, 'SUMMARY.txt'), 'w') as fh:
        fh.write(text + '\n')
    return text


# ---------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--data-dir', nargs='*', default=None)
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'output', 'epistemic'))
    ap.add_argument('--repeats', type=int, default=3)
    ap.add_argument('--B', type=int, default=20,
                    help='bootstrap replicates per learner per fit (default 20)')
    ap.add_argument('--meta', choices=('logistic', 'gbm'), default='logistic')
    ap.add_argument('--n-jobs', type=int, default=1)
    ap.add_argument('--subsample', type=int, default=0,
                    help='use only this many records; for testing the code')
    ap.add_argument('--force', action='store_true')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args(argv)

    os.makedirs(args.out_dir, exist_ok=True)
    t0 = time.time()
    print('=' * 72)
    print('  infinitesimal jackknife and bootstrap ensembles')
    print('=' * 72, flush=True)

    paths = D.locate(args.data_dir)
    df = D.load_modelling(paths)
    if args.subsample:
        df = df.sample(n=min(args.subsample, len(df)),
                       random_state=0).reset_index(drop=True)
        print(f'  SUBSAMPLED to {len(df):,} rows -- for testing only')
    X, y = D.xy(df)
    print(f'  {len(y):,} records, positive rate {y.mean():.5f}')
    print(f'  configuration {"+".join(CONFIG)}, B = {args.B}, '
          f'{args.repeats} repeat(s)', flush=True)

    run_folds(X, y, args.out_dir, repeats=args.repeats, B=args.B,
              n_jobs=args.n_jobs, force=args.force, verbose=not args.quiet)
    res = analyse(args.out_dir, meta_kind=args.meta)

    R.write_table(args.out_dir, 'epistemic_by_arm', res['pooled'])
    R.write_table(args.out_dir, 'epistemic_per_fold', res['per_fold'])
    R.write_table(args.out_dir, 'epistemic_nadeau_bengio', res['nadeau_bengio'])

    note = ''
    for f in sorted(os.listdir(os.path.join(args.out_dir, 'cache'))):
        with open(os.path.join(args.out_dir, 'cache', f), 'rb') as fh:
            note = pickle.load(fh).get('notes', {}).get('ij', '') or note
    diag = feature_diagnostics(args.out_dir)
    R.write_table(args.out_dir, 'epistemic_feature_diagnostics', diag)
    text = summary(args.out_dir, res,
                   dict(B=args.B, repeats=args.repeats, ij_note=note,
                        diagnostics=diag))

    payload = R.provenance(args, dict(configuration=list(CONFIG),
                                      bootstrap_B=args.B,
                                      features=FEATURES,
                                      arms=list(ARMS)))
    payload['by_arm'] = res['pooled']
    payload['feature_diagnostics'] = diag
    payload['nadeau_bengio'] = res['nadeau_bengio']
    R.write_results_json(args.out_dir, payload)

    print()
    print(text)
    print(f'\n  written to {args.out_dir}')
    print(f'  total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
