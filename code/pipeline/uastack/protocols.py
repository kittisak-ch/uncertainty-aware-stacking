"""The nested cross-validation, in two versions.

This module is the core of the study.  The earlier pipeline leaks inside its
inner loop, and that leak is a plausible cause of the over-dispersion it
reports.  Both versions live here side by side so the claim can be tested
rather than argued about.

``leaky`` -- the earlier pipeline
------------------------------------------------------------------
SMOTE-ENN is applied to the whole outer training set.  The resampled set is
then split into inner folds.  A synthetic record is an interpolation between
two real neighbours, so when the record lands in an inner validation fold its
parents are usually in the inner training fold.  The base learners, the two
forests above all, predict such records far too well, and the meta-learner is
fitted on out-of-fold predictions that are cleaner than any it will meet at
test time.  It therefore learns a slope that is too steep.

The scaler is also fitted on the resampled data, so synthetic records
influence the scaling parameters.

``clean`` -- the corrected pipeline
------------------------------------------------------------------
The outer training set is split into inner folds *first*, while it still holds
only real records.  SMOTE-ENN is then applied inside each inner training fold
alone, so every inner validation fold contains real records only and no
synthetic record can have a parent in the fold it is scored on.  The scaler is
fitted before resampling, on real data.  The meta-learner is fitted on real
records with their real labels.

That last consequence is worth stating plainly.  Under ``leaky`` the
meta-learner is trained on a resampled sample whose positive rate is about
0.52 while the test fold sits at 0.327, and a prior-shift correction removes
that gap.  Under ``clean`` the meta-learner is trained on real records at
0.327, the same rate as the test fold, so there is no prior gap left for the
correction to remove, and the benchmark built on it shrinks towards nothing.
That is a result, not a bug in this code.

The resampling itself is a separate switch, so the reference pipelines -- no
resampling at all, or class weights instead -- run through the same code path
and differ from the main pipeline in one argument.
"""
from __future__ import annotations

import time
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .config import TREE_MODELS, SMOTE_SEED
from .features import derive, tree_variance
from .models import base_models

INNER_LOOPS = ('clean', 'leaky')
RESAMPLINGS = ('smoteenn', 'none', 'class-weight')


def _resampler(kind, seed):
    if kind != 'smoteenn':
        return None
    from imblearn.combine import SMOTEENN
    return SMOTEENN(random_state=seed)


def _counts(y):
    y = np.asarray(y, int)
    return {'0': int((y == 0).sum()), '1': int((y == 1).sum())}


def _fit_predict(est, Xtr, ytr, Xpr, want_variance, n_jobs):
    """Fit one base learner and return its probability and tree variance."""
    m = clone(est).fit(Xtr, ytr)
    p = m.predict_proba(Xpr)[:, 1]
    v = tree_variance(m, Xpr) if want_variance else None
    return m, p, v


def outer_fold(X, y, train_idx, test_idx, *,
               inner_loop='clean', resampling='smoteenn',
               n_inner=5, inner_seed=0, smote_seed=SMOTE_SEED,
               n_jobs=1, verbose=True, fold_label=''):
    """Base-learner predictions for one outer fold.

    Returns a dict holding, for the meta-training rows, each learner's
    out-of-fold probability and tree variance; the same for the test fold; the
    class counts before and after resampling; and timings.
    """
    if inner_loop not in INNER_LOOPS:
        raise ValueError(f'inner_loop must be one of {INNER_LOOPS}')
    if resampling not in RESAMPLINGS:
        raise ValueError(f'resampling must be one of {RESAMPLINGS}')

    Xtr, ytr = X[train_idx], y[train_idx]
    Xte, yte = X[test_idx], y[test_idx]
    class_weight = 'balanced' if resampling == 'class-weight' else None
    models = base_models(n_jobs=n_jobs, class_weight=class_weight)
    want_v = {name: name in TREE_MODELS for name in models}

    rec = {'test_index': np.asarray(test_idx, np.int32),
           'y_test': yte.astype(np.int8),
           'inner_loop': inner_loop, 'resampling': resampling,
           'class_before': _counts(ytr)}
    t_fold = time.time()

    # ---------------------------------------------------------------- leaky
    if inner_loop == 'leaky':
        t0 = time.time()
        res = _resampler(resampling, smote_seed)
        if res is None:
            Xres, yres = Xtr, ytr
        else:
            Xres, yres = res.fit_resample(Xtr, ytr)
            yres = np.asarray(yres, int)
        rec['t_resample'] = time.time() - t0
        rec['class_after'] = _counts(yres)

        # the scaler sees synthetic records, which is what `clean` avoids
        sc = StandardScaler().fit(Xres)
        Xr, Xt = sc.transform(Xres), sc.transform(Xte)
        y_meta = np.asarray(yres, int)
        inner = list(StratifiedKFold(n_inner, shuffle=True,
                                     random_state=inner_seed).split(Xr, y_meta))

        oof, test, timing = {}, {}, {}
        for name, est in models.items():
            t0 = time.time()
            p_oof = np.zeros(len(y_meta)); v_oof = np.zeros(len(y_meta))
            for itr, iva in inner:
                _, p, v = _fit_predict(est, Xr[itr], y_meta[itr], Xr[iva],
                                       want_v[name], n_jobs)
                p_oof[iva] = p
                if v is not None:
                    v_oof[iva] = v
            t_oof = time.time() - t0
            t0 = time.time()
            _, p_te, v_te = _fit_predict(est, Xr, y_meta, Xt, want_v[name], n_jobs)
            t_te = time.time() - t0
            oof[name] = derive(p_oof, v_oof if want_v[name] else None)
            test[name] = derive(p_te, v_te if want_v[name] else None)
            timing[name] = dict(oof_seconds=t_oof, refit_predict_seconds=t_te)
            if verbose:
                print(f'    {name:4s} out-of-fold {t_oof:6.1f}s   '
                      f'refit+predict {t_te:6.1f}s', flush=True)

    # ---------------------------------------------------------------- clean
    else:
        y_meta = np.asarray(ytr, int)           # real records, real labels
        inner = list(StratifiedKFold(n_inner, shuffle=True,
                                     random_state=inner_seed).split(Xtr, y_meta))
        oof = {name: {'p': np.zeros(len(y_meta)), 'V': np.zeros(len(y_meta))}
               for name in models}
        timing = {name: dict(oof_seconds=0.0, refit_predict_seconds=0.0)
                  for name in models}
        t_res_total, after_counts = 0.0, []

        for itr, iva in inner:
            # scaler fitted on real training data, before any resampling
            sc = StandardScaler().fit(Xtr[itr])
            Xi_tr, Xi_va = sc.transform(Xtr[itr]), sc.transform(Xtr[iva])
            t0 = time.time()
            res = _resampler(resampling, smote_seed)
            if res is None:
                Xi_res, yi_res = Xi_tr, y_meta[itr]
            else:
                Xi_res, yi_res = res.fit_resample(Xi_tr, y_meta[itr])
                yi_res = np.asarray(yi_res, int)
            t_res_total += time.time() - t0
            after_counts.append(_counts(yi_res))

            for name, est in models.items():
                t0 = time.time()
                _, p, v = _fit_predict(est, Xi_res, yi_res, Xi_va,
                                       want_v[name], n_jobs)
                oof[name]['p'][iva] = p
                if v is not None:
                    oof[name]['V'][iva] = v
                timing[name]['oof_seconds'] += time.time() - t0

        rec['t_resample'] = t_res_total
        rec['inner_class_after'] = after_counts

        # the model that scores the untouched outer test fold
        sc = StandardScaler().fit(Xtr)
        Xr_raw, Xt = sc.transform(Xtr), sc.transform(Xte)
        t0 = time.time()
        res = _resampler(resampling, smote_seed)
        if res is None:
            Xr, yr = Xr_raw, y_meta
        else:
            Xr, yr = res.fit_resample(Xr_raw, y_meta)
            yr = np.asarray(yr, int)
        rec['t_resample'] += time.time() - t0
        rec['class_after'] = _counts(y_meta)        # what the META-learner saw
        rec['class_after_base'] = _counts(yr)       # what the BASE learners saw

        test = {}
        for name, est in models.items():
            t0 = time.time()
            _, p_te, v_te = _fit_predict(est, Xr, yr, Xt, want_v[name], n_jobs)
            timing[name]['refit_predict_seconds'] = time.time() - t0
            test[name] = derive(p_te, v_te if want_v[name] else None)
            oof[name] = derive(oof[name]['p'],
                               oof[name]['V'] if want_v[name] else None)
            if verbose:
                print(f'    {name:4s} out-of-fold {timing[name]["oof_seconds"]:6.1f}s   '
                      f'refit+predict {timing[name]["refit_predict_seconds"]:6.1f}s',
                      flush=True)

    rec['y_meta_train'] = np.asarray(y_meta, np.int8)
    rec['oof'] = {n: {k: v.astype(np.float32) for k, v in d.items()}
                  for n, d in oof.items()}
    rec['test'] = {n: {k: v.astype(np.float32) for k, v in d.items()}
                   for n, d in test.items()}
    rec['timing'] = timing
    rec['t_fold'] = time.time() - t_fold
    if verbose:
        print(f'  {fold_label}done in {rec["t_fold"]:.0f}s   '
              f'meta-training positive rate '
              f'{rec["class_after"]["1"] / max(1, sum(map(int, rec["class_after"].values()))):.4f}',
              flush=True)
    return rec


def score_external(rec_models, X_ext):
    """Apply stored base models to an external set.  Not used by the main run."""
    raise NotImplementedError(
        'External scoring is done inside stages.natural_prevalence_run, which '
        'keeps the fitted models in memory rather than pickling them.')
