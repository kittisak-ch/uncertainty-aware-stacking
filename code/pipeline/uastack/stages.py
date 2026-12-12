"""The four stages of a run.

    base      fit the base learners and store their predictions.  Expensive.
    meta      fit every arm on those stored predictions.  Cheap, because the
              arms differ only in which columns they are handed.
    diagnose  what the meta-features contain, measured rather than asserted.
    analyse   aggregate across repeats and produce the paired inference.

Splitting it this way means a question that occurs later -- another arm,
another correction, another test -- is answered by re-running `meta` in a
couple of minutes instead of refitting every forest.
"""
from __future__ import annotations

import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

from . import config as C
from .features import basis_diagnostics, variance_diagnostics
from .inference import (nadeau_bengio, paired_brier, spread_across_repeats, tost,
                        delong, mcnemar_exact, ci_paired_proportion)
from .metrics import (all_metrics, fit_isotonic, fit_platt, null_baselines,
                      prior_shift_correction)
from .models import meta_model
from .protocols import outer_fold


def run_tag(inner_loop, resampling, meta_kind='logistic'):
    """Short name for one combination, used for folders and table rows."""
    tag = f'{inner_loop}-{resampling}'
    return tag if meta_kind == 'logistic' else f'{tag}-{meta_kind}'


def _cache_dir(out_dir, tag):
    d = os.path.join(out_dir, 'cache', tag)
    os.makedirs(d, exist_ok=True)
    return d


# =================================================================== base
def stage_base(X, y, *, out_dir, inner_loop, resampling, repeats=1,
               folds=None, n_jobs=1, force=False, verbose=True):
    """Fit the base learners for every repeat and every outer fold."""
    tag = run_tag(inner_loop, resampling)
    cache = _cache_dir(out_dir, tag)
    for r in range(repeats):
        o_seed = C.OUTER_SEED + r * C.REPEAT_STRIDE
        i_seed = C.INNER_SEED + r * C.REPEAT_STRIDE
        s_seed = C.SMOTE_SEED + r * C.REPEAT_STRIDE
        splits = list(StratifiedKFold(C.N_OUTER, shuffle=True,
                                      random_state=o_seed).split(X, y))
        todo = folds if folds is not None else list(range(C.N_OUTER))
        for k in todo:
            path = os.path.join(cache, f'r{r}_fold{k + 1}.pkl')
            if os.path.exists(path) and not force:
                if verbose:
                    print(f'  repeat {r} fold {k + 1}: cached')
                continue
            if verbose:
                print(f'  repeat {r} fold {k + 1}  [{tag}]', flush=True)
            tr, te = splits[k]
            rec = outer_fold(X, y, tr, te, inner_loop=inner_loop,
                             resampling=resampling, n_inner=C.N_INNER,
                             inner_seed=i_seed, smote_seed=s_seed,
                             n_jobs=n_jobs, verbose=verbose,
                             fold_label=f'repeat {r} fold {k + 1}: ')
            rec.update(repeat=r, fold=k + 1, outer_seed=o_seed,
                       inner_seed=i_seed, smote_seed=s_seed)
            with open(path, 'wb') as fh:
                pickle.dump(rec, fh, protocol=4)


def load_folds(out_dir, tag, repeat):
    cache = _cache_dir(out_dir, tag)
    out = []
    for k in range(1, C.N_OUTER + 1):
        p = os.path.join(cache, f'r{repeat}_fold{k}.pkl')
        if os.path.exists(p):
            with open(p, 'rb') as fh:
                out.append(pickle.load(fh))
    return out


def available_repeats(out_dir, tag):
    cache = _cache_dir(out_dir, tag)
    rs = set()
    for f in os.listdir(cache):
        if f.startswith('r') and '_fold' in f:
            rs.add(int(f[1:f.index('_fold')]))
    return sorted(r for r in rs if len(load_folds(out_dir, tag, r)) == C.N_OUTER)


# =================================================================== meta
def _columns(arm, cfg):
    cols = C.ARMS[arm](tuple(cfg))
    if arm in C.NEEDS_TREE and len(cols) == len(C.ARMS['Conventional'](tuple(cfg))):
        return None
    return cols


def _stack(fold, where, cols):
    return np.column_stack([fold[where][b][k] for b, k in cols]).astype(float)


def _cheap_clone(fitted, meta_kind):
    """A single-fit version of a meta-learner that has already chosen its penalty."""
    if meta_kind == 'logistic':
        from sklearn.linear_model import LogisticRegression
        return LogisticRegression(C=float(fitted.C_[0]), max_iter=4000,
                                  random_state=0)
    from sklearn.base import clone
    return clone(fitted)


def stage_meta(*, out_dir, inner_loop, resampling, meta_kind='logistic',
               repeats=None, force=False, verbose=True):
    """Fit every arm, apply every correction, store pooled test predictions."""
    base_tag = run_tag(inner_loop, resampling)
    tag = run_tag(inner_loop, resampling, meta_kind)
    cache = _cache_dir(out_dir, base_tag)
    rs = available_repeats(out_dir, base_tag) if repeats is None else list(repeats)
    if not rs:
        raise RuntimeError(f'no complete repeats cached for {base_tag}; run the '
                           'base stage first')

    for r in rs:
        path = os.path.join(cache, f'meta_r{r}_{meta_kind}.pkl')
        if os.path.exists(path) and not force:
            if verbose:
                print(f'  repeat {r}: meta cached')
            continue
        folds = load_folds(out_dir, base_tag, r)
        n_total = int(max(f['test_index'].max() for f in folds)) + 1
        pooled, perfold = {}, {}

        for cfg in C.CONFIGS:
            name = '+'.join(cfg)
            for arm in C.ARMS:
                cols = _columns(arm, cfg)
                if cols is None:
                    continue
                store = {c: np.full(n_total, np.nan, np.float32) for c in C.CORRECTIONS}
                yy = np.full(n_total, -1, np.int8)
                rows = []
                for f in folds:
                    Ztr = _stack(f, 'oof', cols)
                    Zte = _stack(f, 'test', cols)
                    ymeta = np.asarray(f['y_meta_train'], int)
                    sc = StandardScaler().fit(Ztr)
                    Ztr_s, Zte_s = sc.transform(Ztr), sc.transform(Zte)

                    est = meta_model(meta_kind, C.N_INNER)
                    est.fit(Ztr_s, ymeta)
                    p_te = est.predict_proba(Zte_s)[:, 1]

                    # Out-of-sample meta predictions on the meta-training set,
                    # so the recalibrators below are not
                    # fitted on the meta-learner's own in-sample output.  The
                    # penalty chosen by the full fit is reused rather than
                    # re-selected inside every cross-validation fold: that
                    # keeps this five fits instead of three hundred, and the
                    # penalty is not the quantity under study.
                    p_cv = cross_val_predict(_cheap_clone(est, meta_kind),
                                             Ztr_s, ymeta, cv=C.N_INNER,
                                             method='predict_proba')[:, 1]

                    variants = {
                        'raw': p_te,
                        'prior-corrected': prior_shift_correction(
                            p_te, f['class_before'], f['class_after']),
                        'platt': fit_platt(p_cv, ymeta)(p_te),
                        'isotonic': fit_isotonic(p_cv, ymeta)(p_te),
                    }
                    ix = f['test_index']
                    yte = np.asarray(f['y_test'], int)
                    yy[ix] = yte
                    for c, pv in variants.items():
                        store[c][ix] = pv.astype(np.float32)
                        m = all_metrics(yte, pv)
                        m.update(config=name, arm=arm, correction=c,
                                 fold=int(f['fold']), repeat=r)
                        rows.append(m)

                keep = yy >= 0
                pooled[(name, arm)] = {c: store[c][keep] for c in C.CORRECTIONS}
                pooled[(name, arm)]['y'] = yy[keep].astype(np.int8)
                pooled[(name, arm)]['cols'] = [f'{b}_{k}' for b, k in cols]
                perfold[(name, arm)] = pd.DataFrame(rows)
                if verbose:
                    mm = all_metrics(yy[keep], store['raw'][keep])
                    print(f'  r{r} {name:13s} {arm:14s} {len(cols)} cols   '
                          f'Brier {mm["brier"]:.6f}   ECE {mm["ece"]:.4f}   '
                          f'slope {mm["cal_slope"]:.3f}', flush=True)

        meta_info = [{k: f[k] for k in
                      ('fold', 'class_before', 'class_after', 'timing',
                       't_resample', 't_fold', 'inner_loop', 'resampling')
                      if k in f} for f in folds]
        with open(path, 'wb') as fh:
            pickle.dump(dict(pooled=pooled, perfold=perfold, folds=meta_info,
                             repeat=r, tag=tag), fh, protocol=4)


def load_meta(out_dir, inner_loop, resampling, meta_kind, repeat):
    cache = _cache_dir(out_dir, run_tag(inner_loop, resampling))
    with open(os.path.join(cache, f'meta_r{repeat}_{meta_kind}.pkl'), 'rb') as fh:
        return pickle.load(fh)


# =================================================================== diagnose
def stage_diagnose(*, out_dir, inner_loop, resampling, verbose=True):
    """What the meta-features contain."""
    tag = run_tag(inner_loop, resampling)
    rows = []
    for r in available_repeats(out_dir, tag):
        for f in load_folds(out_dir, tag, r):
            for learner, d in f['test'].items():
                p = np.asarray(d['p'], float)
                rec = dict(repeat=r, fold=int(f['fold']), learner=learner,
                           **basis_diagnostics(p))
                if learner in C.TREE_MODELS:
                    rec.update(variance_diagnostics(p, np.asarray(d['V'], float)))
                rows.append(rec)
    df = pd.DataFrame(rows)
    if verbose and len(df):
        g = df.groupby('learner')[['r2_H_on_B', 'r2_H_on_quadratic', 'r2_H_on_A']].mean()
        print('  entropy against the curvature basis, mean over folds:')
        print(g.to_string(float_format=lambda v: f'{v:.5f}'))
        if 'r_V_B' in df:
            t = df.dropna(subset=['r_V_B']).groupby('learner')[
                ['r_V_B', 'r2_V_on_B', 'ratio_v_over_B']].mean()
            if len(t):
                print('  across-tree variance against p(1-p):')
                print(t.to_string(float_format=lambda v: f'{v:.5f}'))
    return df


# =================================================================== analyse
def _pooled_metrics(pooled, correction, with_null=False):
    rows = []
    for (cfgname, arm), d in pooled.items():
        y, p = d['y'], d[correction]
        m = all_metrics(y, p, with_null=with_null)
        m.update(config=cfgname, arm=arm, correction=correction)
        rows.append(m)
    return pd.DataFrame(rows)


def stage_analyse(*, out_dir, inner_loop, resampling, meta_kind='logistic',
                  reference='Conventional', verbose=True):
    """Aggregate every repeat and produce the paired inference.

    Returns a dict of data frames, written out by :mod:`uastack.report`.
    """
    tag = run_tag(inner_loop, resampling, meta_kind)
    rs = available_repeats(out_dir, run_tag(inner_loop, resampling))
    rs = [r for r in rs if os.path.exists(os.path.join(
        _cache_dir(out_dir, run_tag(inner_loop, resampling)),
        f'meta_r{r}_{meta_kind}.pkl'))]
    if not rs:
        raise RuntimeError(f'nothing to analyse for {tag}')

    per_repeat, per_fold, paired, equiv, diffs_for_nb = [], [], [], [], {}
    n_total = None
    for r in rs:
        M = load_meta(out_dir, inner_loop, resampling, meta_kind, r)
        pooled, perfold = M['pooled'], M['perfold']
        for c in C.CORRECTIONS:
            t = _pooled_metrics(pooled, c)
            t['repeat'] = r
            per_repeat.append(t)
        for key, df in perfold.items():
            per_fold.append(df)
        n_total = len(next(iter(pooled.values()))['y'])

        # record-level paired comparisons, raw probabilities
        for cfg in C.CONFIGS:
            name = '+'.join(cfg)
            ref = pooled.get((name, reference))
            if ref is None:
                continue
            y = ref['y']
            for arm in C.ARMS:
                if arm == reference or (name, arm) not in pooled:
                    continue
                a = pooled[(name, arm)]['raw']
                pb = paired_brier(y, a, ref['raw'])
                auc_a, auc_b, p_del = delong(y, a, ref['raw'])
                ok_a = ((a >= C.THRESHOLD).astype(int) == y)
                ok_b = ((ref['raw'] >= C.THRESHOLD).astype(int) == y)
                p_mc, n01, n10 = mcnemar_exact(ok_a, ok_b)
                drec, dlo, dhi = ci_paired_proportion(ok_a, ok_b)
                paired.append(dict(repeat=r, config=name, arm=arm,
                                   vs=reference, d_brier=pb['diff'],
                                   lo=pb['lo'], hi=pb['hi'], se=pb['se'],
                                   auc_arm=auc_a, auc_ref=auc_b, p_delong=p_del,
                                   d_accuracy=drec, acc_lo=dlo, acc_hi=dhi,
                                   p_mcnemar=p_mc, discordant_arm=n01,
                                   discordant_ref=n10))
                diffs_for_nb.setdefault((name, arm), []).append(pb['diff'])

            # the equivalence question: entropy against each basis control
            if (name, 'UA-Entropy') in pooled:
                e = pooled[(name, 'UA-Entropy')]['raw']
                for ctrl in ('Basis-Var', 'Basis-Absdev', 'Basis-Logit',
                             'UA-Dispersion'):
                    if (name, ctrl) not in pooled:
                        continue
                    pb = paired_brier(y, e, pooled[(name, ctrl)]['raw'])
                    t = tost(pb['diff'], pb['se'], C.TOST_MARGIN_BRIER)
                    equiv.append(dict(repeat=r, config=name, control=ctrl,
                                      d_brier=pb['diff'], lo=pb['lo'],
                                      hi=pb['hi'], **t))

    per_repeat = pd.concat(per_repeat, ignore_index=True)
    per_fold = pd.concat(per_fold, ignore_index=True)
    paired = pd.DataFrame(paired)
    equiv = pd.DataFrame(equiv)

    # across-repeat spread: how much one pipeline moves between repeats
    spread = []
    for (name, arm), vals in diffs_for_nb.items():
        s = spread_across_repeats(vals)
        s.update(config=name, arm=arm, vs=reference)
        spread.append(s)
    spread = pd.DataFrame(spread)

    # Nadeau-Bengio on fold-level Brier differences across all repeats
    nb = []
    if len(per_fold):
        n_test = int(n_total / C.N_OUTER)
        n_train = int(n_total - n_test)
        piv = per_fold.pivot_table(index=['config', 'repeat', 'fold', 'correction'],
                                   columns='arm', values='brier')
        if reference in piv.columns:
            for arm in piv.columns:
                if arm == reference:
                    continue
                for c in C.CORRECTIONS:
                    sub = piv.xs(c, level='correction')
                    d = (sub[arm] - sub[reference]).dropna().to_numpy()
                    if len(d) < 2:
                        continue
                    res = nadeau_bengio(d, n_train, n_test)
                    res.update(arm=arm, vs=reference, correction=c,
                               n_folds=int(len(d)))
                    nb.append(res)
    nb = pd.DataFrame(nb)

    if verbose and len(spread):
        print('\n  mean dBrier against Conventional, with spread across '
              f'{len(rs)} repeat(s):')
        s = (spread.groupby('arm')[['mean', 'sd']].mean()
             .sort_values('mean'))
        print(s.to_string(float_format=lambda v: f'{v:+.6f}'))

    return dict(per_repeat=per_repeat, per_fold=per_fold, paired=paired,
                equivalence=equiv, spread=spread, nadeau_bengio=nb,
                repeats=rs, tag=tag)


# =================================================================== external
def natural_prevalence_run(model_df, test_df, *, out_dir, inner_loop='clean',
                           resampling='smoteenn', meta_kind='logistic',
                           arms=('Conventional', 'UA-Entropy', 'Basis-Var',
                                 'UA-Dispersion'),
                           configs=(('SVM', 'ET'), ('RF', 'LR', 'SVM', 'ET')),
                           n_jobs=1, verbose=True):
    """Calibration at the prevalence the population actually has.

    The stack is built on a modelling set drawn the way the study draws one,
    and then scored on a held-out block that was
    never undersampled, so the probabilities are read against a 9 per cent
    prevalence rather than a 33 per cent one.  Only a few configurations are
    run, because the question is about the level of calibration, not about
    which configuration wins.
    """
    from .data import xy
    Xm, ym = xy(model_df)
    Xe, ye = xy(test_df)
    splits = list(StratifiedKFold(C.N_OUTER, shuffle=True,
                                  random_state=C.OUTER_SEED).split(Xm, ym))
    rows = []
    for cfg in configs:
        name = '+'.join(cfg)
        acc = {arm: np.zeros(len(ye)) for arm in arms}
        used = 0
        for k, (tr, te) in enumerate(splits):
            if verbose:
                print(f'  natural-prevalence {name} fold {k + 1}', flush=True)
            # the held-out natural-prevalence rows ride along as an extra
            # block inside the fold's test set, so they are scored by exactly
            # the model that scores the fold and never touch training
            rec = _fold_with_external(Xm, ym, tr, te, Xe, inner_loop=inner_loop,
                                      resampling=resampling, n_jobs=n_jobs)
            for arm in arms:
                cols = _columns(arm, cfg)
                if cols is None:
                    continue
                Ztr = _stack(rec, 'oof', cols)
                Zex = _stack(rec, 'external', cols)
                sc = StandardScaler().fit(Ztr)
                est = meta_model(meta_kind, C.N_INNER)
                est.fit(sc.transform(Ztr), np.asarray(rec['y_meta_train'], int))
                acc[arm] += est.predict_proba(sc.transform(Zex))[:, 1]
            used += 1
        for arm in arms:
            if used == 0:
                continue
            p = acc[arm] / used
            m = all_metrics(ye, p, with_null=True)
            m.update(config=name, arm=arm, correction='raw',
                     evaluation='natural-prevalence-holdout')
            m.update({f'null_{k}': v for k, v in null_baselines(ye, p).items()})
            rows.append(m)
            if verbose:
                print(f'    {name:13s} {arm:14s} Brier {m["brier"]:.6f}  '
                      f'ECE {m["ece_equal_mass"]:.4f}  slope {m["cal_slope"]:.3f}')
    return pd.DataFrame(rows)


def _fold_with_external(X, y, tr, te, X_ext, *, inner_loop, resampling, n_jobs):
    """One outer fold whose test block is the fold plus the external set."""
    X_aug = np.vstack([X, X_ext])
    y_aug = np.concatenate([y, np.zeros(len(X_ext), int)])
    ext_idx = np.arange(len(X), len(X_aug))
    rec = outer_fold(X_aug, y_aug, tr, np.concatenate([te, ext_idx]),
                     inner_loop=inner_loop, resampling=resampling,
                     n_inner=C.N_INNER, inner_seed=C.INNER_SEED,
                     n_jobs=n_jobs, verbose=False)
    n_te = len(te)
    rec['external'] = {b: {k: v[n_te:] for k, v in d.items()}
                       for b, d in rec['test'].items()}
    rec['test'] = {b: {k: v[:n_te] for k, v in d.items()}
                   for b, d in rec['test'].items()}
    return rec
