#!/usr/bin/env python3
r"""
run_all.py -- reproduce every number, table and figure of

    "An Uncertainty-Aware Stacking Framework for Heart Disease Prediction
     in Healthcare Analytics"

One command does the whole thing. From the folder this file is in:

    python run_all.py --out-dir ../output --n-jobs 1

With no --data-dir the script searches the folders above itself for the CSV files,
so run it from inside this folder and it will find them on its own.
To point it somewhere explicitly:

    python run_all.py --data-dir "C:\path\to\csv\folder" --out-dir ./output

--data-dir may be given more than once if the files live in different folders.

Input files
-----------
  Partition class 0 Five_5 cluster on cleaned_data_afterDuplicate_tranform_dummies_numerical_STD_drop_Outlier.csv
  New Data (...2...) ... .csv      the four additional evaluation sets, optional
  New Data (...3...) ... .csv
  New Data (...4...) ... .csv
  New Data (...5...) ... .csv

The "New Data" files are matched by the prefix "New Data" and sorted by name; they
become Dataset 1 to Dataset 4 in that order. If they are absent the script skips
Section 4.5 and does everything else.

What it writes to --out-dir
---------------------------
  cache/fold{1..5}.pkl        base-model predictions per outer fold (expensive; reused)
  cache/meta.pkl              every arm's pooled out-of-fold predictions
  cache/extra.pkl             the additional evaluation sets
  tables/*.tex                LaTeX table bodies, ready to paste into the manuscript
  tables/*.csv                the same numbers as CSV
  figures/*.png               Figures 3 to 7
  results.json                every headline number
  SUMMARY.txt                 a readable summary of the main findings

Requirements: scikit-learn, imbalanced-learn, pandas, numpy, scipy, matplotlib.

Runtime: about 90 minutes on two CPU cores, almost all of it the SVM. Stages are
cached, so re-running only repeats what is missing. Use --folds to spread the
outer folds over several machines or several sittings, for example

    python run_all.py --folds 0 1     # on one machine
    python run_all.py --folds 2 3 4   # on another, sharing --out-dir

Reproducibility: every stage is seeded, and a full run reproduces the tables in the
manuscript exactly. One caveat: random forest and extra trees sum their member
probabilities in an order that depends on --n-jobs, which changes results by about
1e-16. That is normally invisible, but it can occasionally flip which penalty the
meta-learner's inner cross-validation selects from the grid when two values are
nearly tied, and the Section 4.5 summaries can then move in the fifth decimal
place. Use the same --n-jobs throughout if you want bit-identical output; the
manuscript was produced with --n-jobs 1.

Author note: base-learner hyper-parameters are the tuned values from the
Table 3 tuning notebooks and are deliberately identical in both arms.
"""

import argparse, glob, json, os, pickle, sys, time, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import (accuracy_score, brier_score_loss, f1_score, log_loss,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings('ignore')

TARGET = 'HeartDisease'
MODEL_CSV = ('Partition class 0 Five_5 cluster on cleaned_data_afterDuplicate_'
             'tranform_dummies_numerical_STD_drop_Outlier.csv')
N_OUTER, N_INNER = 5, 5
OUTER_SEED, INNER_SEED, SMOTE_SEED = 42, 0, 0
THRESHOLD = 0.5
BOOT_B = 1000
Z95 = 1.959963984540054
EPS = 1e-12

CONFIGS = [('LR', 'ET'), ('RF', 'ET'), ('SVM', 'ET'), ('RF', 'LR', 'ET'),
           ('RF', 'SVM', 'ET'), ('LR', 'SVM', 'ET'), ('RF', 'LR', 'SVM', 'ET')]
SELECTED = 'SVM+ET'
TREE_MODELS = ('RF', 'ET')


# ----------------------------------------------------------------- base learners
def base_models(n_jobs=1):
    """One tuned configuration per base learner, shared by both arms."""
    return {
        'RF': RandomForestClassifier(n_estimators=136, max_depth=15, min_samples_split=9,
                                     min_samples_leaf=8, max_features='sqrt', bootstrap=True,
                                     random_state=0, n_jobs=n_jobs),
        'LR': _lr_l1(C=0.010289782695947526, max_iter=20),
        'SVM': SVC(C=0.30695155161630694, kernel='linear', gamma='auto',
                   probability=True, random_state=0, cache_size=1000),
        'ET': ExtraTreesClassifier(n_estimators=104, max_depth=28, min_samples_split=10,
                                   min_samples_leaf=10, max_features='sqrt', bootstrap=False,
                                   random_state=0, n_jobs=n_jobs),
    }


def _lr_l1(C, max_iter):
    """Pure L1 logistic regression, spelled so it works on old and new scikit-learn."""
    import inspect
    kw = dict(solver='saga', C=C, max_iter=max_iter, random_state=0)
    if 'l1_ratio' in inspect.signature(LogisticRegression.__init__).parameters:
        try:
            return LogisticRegression(penalty='elasticnet', l1_ratio=1.0, **kw)
        except Exception:
            pass
    return LogisticRegression(penalty='l1', **kw)


# ----------------------------------------------------------------- meta-feature arms
def cols_conventional(cfg):
    return [(b, 'p') for b in cfg]


ARMS = {
    'Conventional':  lambda c: cols_conventional(c),
    'UA-Entropy':    lambda c: cols_conventional(c) + [(b, 'H') for b in c],
    'UA-Dispersion': lambda c: cols_conventional(c) + [(b, 'V') for b in c if b in TREE_MODELS],
    'UA':            lambda c: cols_conventional(c) + [(b, 'V' if b == 'RF' else 'H') for b in c],
    'UA-Full':       lambda c: (cols_conventional(c) + [(b, 'H') for b in c]
                                + [(b, 'V') for b in c if b in TREE_MODELS]),
}
MAIN_ARMS = ('Conventional', 'UA')


# ----------------------------------------------------------------- small helpers
def entropy_binary(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def tree_variance(fitted, X, chunk=20000):
    """Variance of the per-tree positive-class probability (Eq. 1 of the manuscript)."""
    out = np.empty(X.shape[0])
    for s in range(0, X.shape[0], chunk):
        Xc = X[s:s + chunk]
        P = np.column_stack([t.predict_proba(Xc)[:, 1] for t in fitted.estimators_])
        out[s:s + chunk] = P.var(axis=1)
    return out


def ece(y, p, n_bins=10):
    idx = np.clip((np.asarray(p) * n_bins).astype(int), 0, n_bins - 1)
    cnt = np.bincount(idx, minlength=n_bins).astype(float)
    sy = np.bincount(idx, weights=np.asarray(y, float), minlength=n_bins)
    sp = np.bincount(idx, weights=np.asarray(p, float), minlength=n_bins)
    nz = cnt > 0
    return float(np.sum(cnt[nz] / len(y) * np.abs(sy[nz] / cnt[nz] - sp[nz] / cnt[nz])))


def all_metrics(y, p, thr=THRESHOLD):
    yh = (p >= thr).astype(int)
    tn = float(((y == 0) & (yh == 0)).sum()); fp = float(((y == 0) & (yh == 1)).sum())
    return dict(accuracy=accuracy_score(y, yh),
                precision=precision_score(y, yh, zero_division=0),
                recall=recall_score(y, yh, zero_division=0),
                f1=f1_score(y, yh, zero_division=0),
                auc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
                ece=ece(y, p), logloss=log_loss(y, p),
                specificity=tn / (tn + fp) if tn + fp else float('nan'))


# ----------------------------------------------------------------- paired inference
def ci_paired_mean(dvec):
    n = len(dvec); m = float(np.mean(dvec)); se = float(np.std(dvec, ddof=1) / np.sqrt(n))
    return m, m - Z95 * se, m + Z95 * se


def ci_paired_proportion(a_ok, b_ok):
    """Difference in the proportion correct, for two models scored on the same records."""
    n = len(a_ok)
    b = float(np.sum(a_ok & ~b_ok)); c = float(np.sum(~a_ok & b_ok))
    d = (c - b) / n
    se = float(np.sqrt(max((b + c - (c - b) ** 2 / n) / n ** 2, 0.0)))
    return d, d - Z95 * se, d + Z95 * se, int(b), int(c)


def mcnemar_exact(a_ok, b_ok):
    b = int(np.sum(a_ok & ~b_ok)); c = int(np.sum(~a_ok & b_ok)); n = b + c
    p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))
    return b, c, p


def _midrank(x):
    J = np.argsort(x, kind='mergesort'); Z = x[J]; N = len(x)
    T = np.zeros(N, float); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, float); out[J] = T
    return out


def delong(y, p1, p2):
    """DeLong comparison of two correlated AUCs. Returns d, lo, hi, p, auc1, auc2."""
    order = np.argsort(-y, kind='mergesort')
    lab = y[order]; P = np.vstack([p1[order], p2[order]])
    m = int(lab.sum()); n = len(lab) - m
    tx = np.array([_midrank(r[:m]) for r in P])
    ty = np.array([_midrank(r[m:]) for r in P])
    tz = np.array([_midrank(r) for r in P])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    S = np.atleast_2d(np.cov(v01) / m + np.cov(v10) / n)
    L = np.array([[-1.0, 1.0]])
    var = float(np.asarray(L @ S @ L.T).reshape(-1)[0])
    d = float(aucs[1] - aucs[0]); se = float(np.sqrt(max(var, 0.0)))
    p = 1.0 if se == 0 else float(2 * stats.norm.sf(abs(d / se)))
    return d, d - Z95 * se, d + Z95 * se, p, float(aucs[0]), float(aucs[1])


def boot_ci(y, pA, pB, B=BOOT_B, seed=7):
    """Paired percentile bootstrap for the measures with no closed paired form."""
    rng = np.random.default_rng(seed)
    n = len(y); yhA = (pA >= THRESHOLD).astype(np.int8); yhB = (pB >= THRESHOLD).astype(np.int8)
    keys = ('precision', 'f1', 'ece')
    acc = {k: np.empty(B) for k in keys}
    for i in range(B):
        ix = rng.integers(0, n, n); yb = y[ix]
        vals = {}
        for tag, yh, pp in (('A', yhA[ix], pA[ix]), ('B', yhB[ix], pB[ix])):
            tp = float(((yb == 1) & (yh == 1)).sum()); fp = float(((yb == 0) & (yh == 1)).sum())
            fn = float(((yb == 1) & (yh == 0)).sum())
            pr = tp / (tp + fp) if tp + fp else 0.0
            rc = tp / (tp + fn) if tp + fn else 0.0
            vals[tag] = dict(precision=pr, f1=2 * pr * rc / (pr + rc) if pr + rc else 0.0,
                             ece=ece(yb, pp))
        for k in keys:
            acc[k][i] = vals['B'][k] - vals['A'][k]
    return {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in acc.items()}


def youden_threshold(y, p):
    o = np.argsort(-p); ys = y[o]; ps = p[o]
    P = ys.sum(); N = len(ys) - P
    j = np.cumsum(ys) / P - np.cumsum(1 - ys) / N
    return float(ps[int(np.argmax(j))])


# ----------------------------------------------------------------- stage 1
def stage_base_predictions(args, paths):
    """Per outer fold: SMOTE-ENN, scale, inner out-of-fold base predictions, base refit."""
    from imblearn.combine import SMOTEENN
    df = pd.read_csv(paths['model_csv'])
    X = df.drop(TARGET, axis=1); y = df[TARGET]
    outer = list(StratifiedKFold(N_OUTER, shuffle=True, random_state=OUTER_SEED).split(X, y))
    todo = args.folds if args.folds is not None else list(range(N_OUTER))

    for k in todo:
        out = os.path.join(paths['cache'], f'fold{k + 1}.pkl')
        if os.path.exists(out) and not args.force:
            print(f'  fold {k + 1}: cached, skipping')
            continue
        t_fold = time.time()
        tr, te = outer[k]
        Xtr, ytr = X.iloc[tr].to_numpy(float), y.iloc[tr].to_numpy(int)
        Xte, yte = X.iloc[te].to_numpy(float), y.iloc[te].to_numpy(int)

        rec = {'fold': k + 1, 'test_index': te.astype(np.int32), 'y_test': yte.astype(np.int8),
               'class_before': {'0': int((ytr == 0).sum()), '1': int((ytr == 1).sum())}}
        t0 = time.time()
        Xres, yres = SMOTEENN(random_state=SMOTE_SEED).fit_resample(Xtr, ytr)
        yres = np.asarray(yres).astype(int)
        rec['t_smoteenn'] = time.time() - t0
        rec['class_after'] = {'0': int((yres == 0).sum()), '1': int((yres == 1).sum())}
        print(f'  fold {k + 1}: SMOTE-ENN {rec["t_smoteenn"]:.0f}s  '
              f'{rec["class_before"]} -> {rec["class_after"]}', flush=True)

        sc = StandardScaler().fit(Xres)
        Xr, Xt = sc.transform(Xres), sc.transform(Xte)
        rec['y_meta_train'] = yres.astype(np.int8)
        inner = list(StratifiedKFold(N_INNER, shuffle=True,
                                     random_state=INNER_SEED).split(Xr, yres))

        oof, test, timing = {}, {}, {}
        for name, est in base_models(args.n_jobs).items():
            t0 = time.time()
            p_oof = np.zeros(len(yres)); v_oof = np.zeros(len(yres))
            for itr, iva in inner:
                m = clone(est).fit(Xr[itr], yres[itr])
                p_oof[iva] = m.predict_proba(Xr[iva])[:, 1]
                if name in TREE_MODELS:
                    v_oof[iva] = tree_variance(m, Xr[iva])
            t_oof = time.time() - t0

            t0 = time.time(); mf = clone(est).fit(Xr, yres); t_fit = time.time() - t0
            t0 = time.time(); p_te = mf.predict_proba(Xt)[:, 1]; t_pred = time.time() - t0
            v_te = tree_variance(mf, Xt) if name in TREE_MODELS else np.zeros(len(yte))

            oof[name] = {'p': p_oof, 'H': entropy_binary(p_oof), 'V': v_oof}
            test[name] = {'p': p_te, 'H': entropy_binary(p_te), 'V': v_te}
            timing[name] = dict(oof_seconds=t_oof, fit_seconds=t_fit, predict_seconds=t_pred)
            print(f'    {name:4s} out-of-fold {t_oof:6.1f}s  refit {t_fit:6.1f}s  '
                  f'predict {t_pred:5.2f}s', flush=True)

        rec['timing'] = timing
        rec['oof'] = {n: {a: b.astype(np.float32) for a, b in d.items()} for n, d in oof.items()}
        rec['test'] = {n: {a: b.astype(np.float32) for a, b in d.items()} for n, d in test.items()}
        with open(out, 'wb') as fh:
            pickle.dump(rec, fh)
        print(f'  fold {k + 1}: done in {time.time() - t_fold:.0f}s', flush=True)


# ----------------------------------------------------------------- stage 2
def stage_meta(args, paths):
    """Fit every arm on the shared base predictions. Cheap: the base models are reused."""
    out = os.path.join(paths['cache'], 'meta.pkl')
    if os.path.exists(out) and not args.force:
        print('  cached, skipping')
        return
    folds = _load_folds(paths)
    n_total = int(max(np.asarray(f['test_index']).max() for f in folds)) + 1
    Cs = np.logspace(-5, 2, 12)
    pooled, perfold, meta_models = {}, {}, {}

    for cfg in CONFIGS:
        name = '+'.join(cfg)
        for arm, colf in ARMS.items():
            cols = colf(cfg)
            if arm == 'UA-Dispersion' and len(cols) == len(cols_conventional(cfg)):
                continue
            pr = np.full(n_total, np.nan); yy = np.zeros(n_total, int)
            pf, t_meta, ptrain = [], 0.0, []
            for f in folds:
                Ztr = np.column_stack([f['oof'][b][k] for b, k in cols]).astype(float)
                Zte = np.column_stack([f['test'][b][k] for b, k in cols]).astype(float)
                t0 = time.time()
                sc = StandardScaler().fit(Ztr)
                meta = LogisticRegressionCV(Cs=Cs, cv=N_INNER, scoring='neg_log_loss',
                                            max_iter=4000, random_state=0, n_jobs=1)
                meta.fit(sc.transform(Ztr), np.asarray(f['y_meta_train']).astype(int))
                t_meta += time.time() - t0
                p = meta.predict_proba(sc.transform(Zte))[:, 1]
                ptrain.append(meta.predict_proba(sc.transform(Ztr))[:, 1].astype(np.float32))
                ix = np.asarray(f['test_index'])
                pr[ix] = p; yy[ix] = np.asarray(f['y_test']).astype(int)
                pf.append(all_metrics(np.asarray(f['y_test']).astype(int), p))
                if name == SELECTED:
                    meta_models.setdefault(arm, []).append(
                        dict(coef=meta.coef_.ravel().copy(), intercept=float(meta.intercept_[0]),
                             C=float(meta.C_[0]), cols=[f'{b}_{k}' for b, k in cols],
                             mean=sc.mean_.copy(), scale=sc.scale_.copy()))
            keep = ~np.isnan(pr)
            pooled[(name, arm)] = dict(y=yy[keep], p=pr[keep], t_meta=t_meta, p_train=ptrain,
                                       cols=[f'{b}_{k}' for b, k in cols])
            perfold[(name, arm)] = pd.DataFrame(pf)
            m = all_metrics(yy[keep], pr[keep])
            print(f'  {name:13s} {arm:14s} {len(cols)} features   '
                  f'recall {m["recall"]:.4f}   Brier {m["brier"]:.6f}', flush=True)

    with open(out, 'wb') as fh:
        pickle.dump(dict(pooled=pooled, perfold=perfold, meta_models=meta_models,
                         folds_meta=[{k: v for k, v in f.items()
                                      if k in ('fold', 'class_before', 'class_after',
                                               'timing', 't_smoteenn')} for f in folds]), fh)


# ----------------------------------------------------------------- stage 3
def stage_tables(args, paths):
    """Tables 1 and 3 to 8, the paired inference, and Figures 3 and 4."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    folds = _load_folds(paths)
    d = pickle.load(open(os.path.join(paths['cache'], 'meta.pkl'), 'rb'))
    pooled, fmeta = d['pooled'], d['folds_meta']
    names = ['+'.join(c) for c in CONFIGS]
    R = {}
    f4 = lambda v: f'{v:.4f}'
    f6 = lambda v: f'{v:.6f}'
    sg = lambda v, n=4: f'{v:+.{n}f}'
    civ = lambda lo, hi, n=4: f'({lo:+.{n}f}, {hi:+.{n}f})'
    ps = lambda p: r'$<$0.001' if p < 0.001 else f'{p:.3f}'

    # --- Table 3, base learners
    n_total = int(max(np.asarray(f['test_index']).max() for f in folds)) + 1
    y_all = np.zeros(n_total, int)
    bp = {b: np.zeros(n_total) for b in ('RF', 'LR', 'SVM', 'ET')}
    for f in folds:
        ix = np.asarray(f['test_index']); y_all[ix] = np.asarray(f['y_test']).astype(int)
        for b in bp:
            bp[b][ix] = f['test'][b]['p'].astype(float)
    R['base'] = {b: all_metrics(y_all, bp[b]) for b in bp}
    _write(paths, 'T3_base',
           [[b] + [f4(R['base'][b][k]) for k in ('accuracy', 'precision', 'recall', 'f1', 'auc')]
            for b in ('RF', 'LR', 'SVM', 'ET')],
           ['Model', 'Accuracy', 'Precision', 'Recall', 'F1', 'AUC'])

    # --- Table 1, SMOTE-ENN
    rows, tb0, tb1, ta0, ta1 = [], 0, 0, 0, 0
    for f in fmeta:
        b, a = f['class_before'], f['class_after']
        tb0 += b['0']; tb1 += b['1']; ta0 += a['0']; ta1 += a['1']
        rows.append([str(f['fold']), f"{b['0']:,}", f"{b['1']:,}", f"1 : {b['0'] / b['1']:.2f}",
                     f"{a['0']:,}", f"{a['1']:,}", f"1 : {a['0'] / a['1']:.2f}"])
    rows.append([r'\textit{Mean}', f'{tb0 / N_OUTER:,.0f}', f'{tb1 / N_OUTER:,.0f}',
                 f'1 : {tb0 / tb1:.2f}', f'{ta0 / N_OUTER:,.0f}', f'{ta1 / N_OUTER:,.0f}',
                 f'1 : {ta0 / ta1:.2f}'])
    _write(paths, 'T1_smoteenn', rows,
           ['Fold', 'Class 0 before', 'Class 1 before', 'Ratio before',
            'Class 0 after', 'Class 1 after', 'Ratio after'])
    R['smoteenn'] = dict(before_ratio=tb0 / tb1, after_ratio=ta0 / ta1,
                         maj_drop=1 - ta0 / tb0, min_gain=ta1 / tb1 - 1,
                         n_drop=1 - (ta0 + ta1) / (tb0 + tb1))

    # --- Tables 4, 6, 7 and the paired inference
    r4, r6, r7, D = [], [], [], {}
    for name in names:
        c, u = pooled[(name, 'Conventional')], pooled[(name, 'UA')]
        y, pc, pu = c['y'], c['p'], u['p']
        mc, mu = all_metrics(y, pc), all_metrics(y, pu)
        r4.append([name] + [x for k in ('accuracy', 'precision', 'recall', 'f1', 'auc')
                            for x in (f4(mc[k]), f4(mu[k]))])
        r7.append([name] + [x for k in ('brier', 'ece', 'logloss')
                            for x in (f6(mc[k]), f6(mu[k]))])
        pos = y == 1
        d_rec, rlo, rhi, b_, c_ = ci_paired_proportion(pc[pos] >= THRESHOLD, pu[pos] >= THRESHOLD)
        _, _, p_mc = mcnemar_exact(pc[pos] >= THRESHOLD, pu[pos] >= THRESHOLD)
        d_acc, alo, ahi, ba, ca = ci_paired_proportion((pc >= THRESHOLD) == y, (pu >= THRESHOLD) == y)
        _, _, p_ma = mcnemar_exact((pc >= THRESHOLD) == y, (pu >= THRESHOLD) == y)
        d_auc, ulo, uhi, p_dl, _, _ = delong(y, pc, pu)
        d_bri, blo, bhi = ci_paired_mean((pu - y) ** 2 - (pc - y) ** 2)
        ll = lambda p: -(y * np.log(np.clip(p, 1e-15, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-15, 1)))
        d_ll, llo, lhi = ci_paired_mean(ll(pu) - ll(pc))
        bc = boot_ci(y, pc, pu)
        r6.append([name, sg(d_rec), civ(rlo, rhi), ps(p_mc), sg(d_auc), civ(ulo, uhi), ps(p_dl),
                   sg(d_bri, 6), civ(blo, bhi, 6)])
        D[name] = dict(conv=mc, ua=mu, d_recall=d_rec, ci_recall=(rlo, rhi),
                       mcnemar_recall=(b_, c_, p_mc), d_accuracy=d_acc, ci_accuracy=(alo, ahi),
                       mcnemar_acc=(ba, ca, p_ma), d_auc=d_auc, ci_auc=(ulo, uhi), delong_p=p_dl,
                       d_brier=d_bri, ci_brier=(blo, bhi), d_logloss=d_ll, ci_logloss=(llo, lhi),
                       d_ece=mu['ece'] - mc['ece'], ci_ece=bc['ece'],
                       d_f1=mu['f1'] - mc['f1'], ci_f1=bc['f1'],
                       d_precision=mu['precision'] - mc['precision'], ci_precision=bc['precision'])
        print(f'  {name:13s} dRecall {d_rec:+.4f} {civ(rlo, rhi)}  p={p_mc:.3g}   '
              f'dAUC {d_auc:+.5f}  p={p_dl:.3g}   dBrier {d_bri:+.6f}', flush=True)
    R['deltas'] = D
    _write(paths, 'T4_stacking', r4,
           ['Model'] + [f'{m} {a}' for m in ('Accuracy', 'Precision', 'Recall', 'F1', 'AUC')
                        for a in ('conv', 'UA')])
    _write(paths, 'T6_delta', r6,
           ['Model', 'dRecall', 'CI', 'p', 'dAUC', 'CI', 'p', 'dBrier', 'CI'])
    _write(paths, 'T7_calibration', r7,
           ['Model'] + [f'{m} {a}' for m in ('Brier', 'ECE', 'LogLoss') for a in ('conv', 'UA')])

    # --- Table 8, the uncertainty-family ablation
    arms = list(ARMS)
    r8, tax = [], {}
    for name in names:
        row = [name]; tax[name] = {}
        for arm in arms:
            key = (name, arm)
            if key not in pooled:
                row += ['--', '--']; tax[name][arm] = None; continue
            m = all_metrics(pooled[key]['y'], pooled[key]['p'])
            row += [f4(m['recall']), f6(m['brier'])]; tax[name][arm] = m
        r8.append(row)
    _write(paths, 'T8_taxonomy', r8, ['Model'] + [f'{a} {m}' for a in arms for m in ('Recall', 'Brier')])
    R['taxonomy'] = tax
    R['families'] = {}
    for arm in arms[1:]:
        ok = [n for n in names if tax[n][arm]]
        g = lambda k: np.array([tax[n][arm][k] - tax[n]['Conventional'][k] for n in ok])
        db = g('brier')
        R['families'][arm] = dict(n=len(ok), d_recall=float(g('recall').mean()),
                                  d_brier=float(db.mean()), d_auc=float(g('auc').mean()),
                                  d_ece=float(g('ece').mean()),
                                  n_brier_down=int((db < 0).sum()),
                                  max_abs_brier=float(np.abs(db).max()))

    # --- Table 5, threshold chosen on meta-training data
    r5, thr = [], {}
    for name in names:
        row = [name]
        for arm in MAIN_ARMS:
            q = pooled[(name, arm)]
            ths = [youden_threshold(np.asarray(f['y_meta_train']).astype(int),
                                    np.asarray(pt).astype(float))
                   for f, pt in zip(folds, q['p_train'])]
            pred = np.zeros(n_total, int)
            for f, t in zip(folds, ths):
                ix = np.asarray(f['test_index']); pred[ix] = (q['p'][ix] >= t).astype(int)
            y = q['y']
            tp = float(((y == 1) & (pred == 1)).sum()); fp = float(((y == 0) & (pred == 1)).sum())
            fn = float(((y == 1) & (pred == 0)).sum()); tn = float(((y == 0) & (pred == 0)).sum())
            pr_, rc_ = tp / (tp + fp), tp / (tp + fn)
            f1_ = 2 * pr_ * rc_ / (pr_ + rc_)
            row += [f'{np.mean(ths):.3f}', f4((tp + tn) / len(y)), f4(pr_), f4(rc_), f4(f1_)]
            thr[f'{name}|{arm}'] = dict(thr=float(np.mean(ths)), recall=rc_, precision=pr_,
                                        accuracy=(tp + tn) / len(y), f1=f1_)
        r5.append(row)
    _write(paths, 'T5_threshold', r5,
           ['Model'] + [f'{a} {m}' for a in ('conv', 'UA')
                        for m in ('Thr', 'Accuracy', 'Precision', 'Recall', 'F1')])
    R['threshold'] = thr

    # --- Table 10, computational cost
    tb = {b: dict(oof=0., fit=0., pred=0.) for b in ('RF', 'LR', 'SVM', 'ET')}
    t_sm = 0.
    for f in fmeta:
        t_sm += f['t_smoteenn']
        for b, v in f['timing'].items():
            tb[b]['oof'] += v['oof_seconds']; tb[b]['fit'] += v['fit_seconds']
            tb[b]['pred'] += v['predict_seconds']
    rows = [['SMOTE-ENN resampling', '--', f'{t_sm / N_OUTER:.1f}', '--']]
    for b in ('RF', 'LR', 'SVM', 'ET'):
        rows.append([f'{b} base learner', f'{tb[b]["oof"] / N_OUTER:.1f}',
                     f'{tb[b]["fit"] / N_OUTER:.1f}', f'{tb[b]["pred"] / N_OUTER:.2f}'])
    mtc = float(np.mean([pooled[(n, 'Conventional')]['t_meta'] for n in names]) / N_OUTER)
    mtu = float(np.mean([pooled[(n, 'UA')]['t_meta'] for n in names]) / N_OUTER)
    rows.append(['Meta-learner, conventional arm', '--', f'{mtc:.2f}', r'$<$0.01'])
    rows.append(['Meta-learner, uncertainty-aware arm', '--', f'{mtu:.2f}', r'$<$0.01'])
    _write(paths, 'T10_cost', rows, ['Stage', 'Out-of-fold (s)', 'Refit (s)', 'Inference (s)'])
    R['cost'] = dict(smoteenn=t_sm / N_OUTER, meta_conv=mtc, meta_ua=mtu,
                     base={b: {k: v / N_OUTER for k, v in x.items()} for b, x in tb.items()},
                     total_fold=t_sm / N_OUTER + sum(x['oof'] + x['fit'] for x in tb.values()) / N_OUTER)

    # --- Figure 4, calibration curves
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8))
    for ax, name in zip(axes.ravel(), names):
        for arm, lab, col, mk in (('Conventional', 'Conventional stacking', '#1f77b4', 'o'),
                                  ('UA', 'Uncertainty-aware stacking', '#d62728', 's')):
            q = pooled[(name, arm)]
            ft, mp = calibration_curve(q['y'], q['p'], n_bins=10, strategy='quantile')
            ax.plot(mp, ft, marker=mk, ms=4, lw=1.4, color=col, label=lab)
        ax.plot([0, 1], [0, 1], 'k--', lw=.9, label='Perfectly calibrated')
        ax.set_title(name, fontsize=11)
        ax.set_xlabel('Mean predicted probability', fontsize=9)
        ax.set_ylabel('Observed frequency', fontsize=9)
        ax.tick_params(labelsize=8); ax.grid(alpha=.25)
    axes.ravel()[-1].axis('off')
    h, l = axes.ravel()[0].get_legend_handles_labels()
    axes.ravel()[-1].legend(h, l, loc='center', fontsize=11, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(paths['figures'], 'Calibration_Curves_All_Models.png'), dpi=200)
    plt.close(fig)

    # --- Figure 3, paired differences
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    yy = np.arange(len(names))[::-1]
    for ax, (dk, ck, lab, ttl) in zip(axes, [
            ('d_recall', 'ci_recall', r'$\Delta$ Recall', 'Discrimination at threshold 0.5'),
            ('d_auc', 'ci_auc', r'$\Delta$ AUC', 'Ranking performance'),
            ('d_brier', 'ci_brier', r'$\Delta$ Brier score', 'Probabilistic calibration')]):
        pt = np.array([D[n][dk] for n in names])
        lo = np.array([D[n][ck][0] for n in names]); hi = np.array([D[n][ck][1] for n in names])
        ax.errorbar(pt, yy, xerr=[pt - lo, hi - pt], fmt='o', ms=5, color='#d62728',
                    ecolor='#555555', capsize=3, lw=1.2)
        ax.axvline(0, color='k', lw=.9, ls='--')
        ax.set_yticks(yy); ax.set_yticklabels(names, fontsize=9)
        ax.set_xlabel(lab, fontsize=10); ax.set_title(ttl, fontsize=10.5)
        ax.grid(axis='x', alpha=.25)
        ax.ticklabel_format(axis='x', style='sci', scilimits=(-3, 3), useMathText=True)
    fig.suptitle('Uncertainty-aware $-$ conventional stacking, with 95% confidence intervals',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(paths['figures'], 'Delta_forest.png'), dpi=200, bbox_inches='tight')
    plt.close(fig)
    return R


# ----------------------------------------------------------------- stage 4
def stage_shap(args, paths, R):
    """Figures 6 and 7. For a model linear in its inputs the Shapley value is exact:
    phi_j(x) = w_j (x_j - E[x_j]), so no sampling is needed."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from imblearn.combine import SMOTEENN

    cmap = LinearSegmentedColormap.from_list('shapish', ['#1f77dd', '#b44ac0', '#ff2d55'])
    pretty = {'SVM_p': r'$p_{\rm svm}$', 'ET_p': r'$p_{\rm et}$', 'SVM_H': r'$H_{\rm svm}$',
              'ET_H': r'$H_{\rm et}$', 'ET_V': r'$\mathrm{Var}_{\rm et}$',
              'RF_p': r'$p_{\rm rf}$', 'RF_V': r'$\mathrm{Var}_{\rm rf}$',
              'RF_H': r'$H_{\rm rf}$', 'LR_p': r'$p_{\rm lr}$', 'LR_H': r'$H_{\rm lr}$'}

    def beeswarm(ax, S, Xv, nm, max_show=12, seed=0):
        rng = np.random.default_rng(seed)
        order = np.argsort(np.abs(S).mean(0))[::-1][:max_show][::-1]
        for row, j in enumerate(order):
            s = S[:, j]; v = Xv[:, j].astype(float)
            lo, hi = np.percentile(v, [1, 99])
            c = np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)
            jit = rng.normal(0, 0.11, len(s))
            dens = np.histogram(s, bins=40)[0]
            jit *= 1 + 0.6 * np.interp(s, np.linspace(s.min(), s.max(), 40), dens / (dens.max() + 1e-9))
            ax.scatter(s, row + jit, c=c, cmap=cmap, s=3.2, alpha=.55, linewidths=0, rasterized=True)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([nm[j] for j in order], fontsize=9)
        ax.axvline(0, color='#999999', lw=.8)
        ax.set_xlabel('SHAP value (impact on model output)', fontsize=9)
        ax.grid(axis='x', alpha=.2)
        sm = plt.cm.ScalarMappable(cmap=cmap); sm.set_array([])
        cb = ax.figure.colorbar(sm, ax=ax, pad=.01, fraction=.035, ticks=[0, 1])
        cb.ax.set_yticklabels(['Low', 'High'], fontsize=8)
        cb.set_label('Feature value', fontsize=8)

    def barplot(ax, S, nm, max_show=12):
        imp = np.abs(S).mean(0)
        order = np.argsort(imp)[::-1][:max_show][::-1]
        ax.barh(range(len(order)), imp[order], color='#d62728', height=.62)
        ax.set_yticks(range(len(order))); ax.set_yticklabels([nm[j] for j in order], fontsize=9)
        ax.set_xlabel('Mean $|$SHAP value$|$', fontsize=9); ax.grid(axis='x', alpha=.2)
        for i, j in enumerate(order):
            ax.text(imp[j], i, f'  {imp[j]:.3f}', va='center', fontsize=7.5)

    folds = _load_folds(paths)
    mm = pickle.load(open(os.path.join(paths['cache'], 'meta.pkl'), 'rb'))['meta_models']['UA']
    cols = mm[0]['cols']
    S, V = [], []
    for m, f in zip(mm, folds):
        Z = np.column_stack([f['test'][c.split('_')[0]][c.split('_')[1]] for c in cols]).astype(float)
        Zs = (Z - m['mean']) / m['scale']
        S.append(m['coef'] * (Zs - Zs.mean(0))); V.append(Z)
    S, V = np.vstack(S), np.vstack(V)
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.6))
    beeswarm(ax[0], S, V, [pretty.get(c, c) for c in cols])
    barplot(ax[1], S, [pretty.get(c, c) for c in cols])
    ax[0].set_title('(a)', loc='left', fontsize=11); ax[1].set_title('(b)', loc='left', fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(paths['figures'], 'SHAP meta1.png'), dpi=200)
    plt.close(fig)
    R['shap_meta'] = {c: float(v) for c, v in zip(cols, np.abs(S).mean(0))}

    df = pd.read_csv(paths['model_csv'])
    X = df.drop(TARGET, axis=1); y = df[TARGET]
    feats = list(X.columns)
    tr, te = list(StratifiedKFold(N_OUTER, shuffle=True, random_state=OUTER_SEED).split(X, y))[0]
    Xres, yres = SMOTEENN(random_state=SMOTE_SEED).fit_resample(X.iloc[tr].to_numpy(float),
                                                                y.iloc[tr].to_numpy(int))
    sc = StandardScaler().fit(Xres)
    svm = SVC(C=0.30695155161630694, kernel='linear', gamma='auto', random_state=0,
              cache_size=1000).fit(sc.transform(Xres), yres)
    w = np.asarray(svm.coef_).ravel()
    Xt = sc.transform(X.iloc[te].to_numpy(float))
    Sb = w * (Xt - Xt.mean(0))
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    beeswarm(ax[0], Sb, X.iloc[te].to_numpy(), feats, max_show=15)
    barplot(ax[1], Sb, feats, max_show=15)
    ax[0].set_title('(a)', loc='left', fontsize=11); ax[1].set_title('(b)', loc='left', fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(paths['figures'], 'SHAP base SVM.png'), dpi=200)
    plt.close(fig)
    imp = np.abs(Sb).mean(0)
    R['shap_base_svm'] = {k: float(v) for k, v in sorted(zip(feats, imp), key=lambda t: -t[1])[:8]}
    return R


# ----------------------------------------------------------------- stage 5
def stage_extra(args, paths, R):
    """Section 4.5: the final model applied to the four additional evaluation sets."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from imblearn.combine import SMOTEENN

    extra = paths.get('extra') or []
    if not extra:
        print('  no "New Data*.csv" found, skipping Section 4.5')
        return R
    labels = [f'Dataset {i}' for i in range(1, len(extra) + 1)]
    for l, f in zip(labels, extra):
        print(f'  {l} = {os.path.basename(f)}')

    cache = os.path.join(paths['cache'], 'extra.pkl')
    if os.path.exists(cache) and not args.force:
        store = pickle.load(open(cache, 'rb'))
    else:
        df = pd.read_csv(paths['model_csv'])
        X = df.drop(TARGET, axis=1).to_numpy(float); y = df[TARGET].to_numpy(int)
        t0 = time.time()
        Xres, yres = SMOTEENN(random_state=SMOTE_SEED).fit_resample(X, y)
        yres = np.asarray(yres).astype(int)
        print(f'  SMOTE-ENN on the whole modelling set: {time.time() - t0:.0f}s, n={len(yres)}')
        sc = StandardScaler().fit(Xres); Xr = sc.transform(Xres)
        inner = list(StratifiedKFold(N_INNER, shuffle=True, random_state=INNER_SEED).split(Xr, yres))
        oof, final = {}, {}
        for name, est in base_models(args.n_jobs).items():
            t0 = time.time()
            p = np.zeros(len(yres)); v = np.zeros(len(yres))
            for itr, iva in inner:
                m = clone(est).fit(Xr[itr], yres[itr])
                p[iva] = m.predict_proba(Xr[iva])[:, 1]
                if name in TREE_MODELS:
                    v[iva] = tree_variance(m, Xr[iva])
            oof[name] = {'p': p, 'H': entropy_binary(p), 'V': v}
            final[name] = clone(est).fit(Xr, yres)
            print(f'    {name:4s} out-of-fold + refit {time.time() - t0:.0f}s', flush=True)
        feats, ys = [], []
        for lab, f in zip(labels, extra):
            dd = pd.read_csv(f)
            Xn = sc.transform(dd.drop(TARGET, axis=1).to_numpy(float))
            yn = dd[TARGET].to_numpy(int)
            fe = {}
            for name, m in final.items():
                pp = m.predict_proba(Xn)[:, 1]
                fe[name] = {'p': pp, 'H': entropy_binary(pp),
                            'V': tree_variance(m, Xn) if name in TREE_MODELS else np.zeros(len(yn))}
            feats.append(fe); ys.append(yn)
            print(f'    {lab}: n={len(yn)}, positives={int(yn.sum())}', flush=True)
        store = dict(oof=oof, yres=yres, feats=feats, ys=ys, labels=labels)
        pickle.dump(store, open(cache, 'wb'))

    Cs = np.logspace(-5, 2, 12)
    res = {}
    for cfg in CONFIGS:
        name = '+'.join(cfg)
        for arm in MAIN_ARMS:
            cols = ARMS[arm](cfg)
            Ztr = np.column_stack([store['oof'][b][k] for b, k in cols])
            s2 = StandardScaler().fit(Ztr)
            meta = LogisticRegressionCV(Cs=Cs, cv=N_INNER, scoring='neg_log_loss',
                                        max_iter=4000, random_state=0, n_jobs=1)
            meta.fit(s2.transform(Ztr), store['yres'])
            for lab, fe, yn in zip(store['labels'], store['feats'], store['ys']):
                Zte = np.column_stack([fe[b][k] for b, k in cols])
                p = meta.predict_proba(s2.transform(Zte))[:, 1]
                m = all_metrics(yn, p); m.update(n=len(yn), n_pos=int(yn.sum()))
                res[(name, arm, lab)] = m

    D = R['deltas']
    f4 = lambda v: f'{v:.4f}'; f6 = lambda v: f'{v:.6f}'
    rows = []
    for lab in store['labels']:
        c, u = res[(SELECTED, 'Conventional', lab)], res[(SELECTED, 'UA', lab)]
        rows.append([lab, f"{c['n']:,}", f"{c['n_pos']:,}",
                     f4(c['recall']), f4(c['specificity']), f4(c['auc']), f6(c['brier']),
                     f4(u['recall']), f4(u['specificity']), f4(u['auc']), f6(u['brier'])])
    cvc, cvu = D[SELECTED]['conv'], D[SELECTED]['ua']
    _cvy = pickle.load(open(os.path.join(paths['cache'], 'meta.pkl'), 'rb'))\
        ['pooled'][(SELECTED, 'Conventional')]['y']
    n_cv, pos_cv = int(len(_cvy)), int(_cvy.sum())
    rows.append([r'\textit{5-fold CV}', f'{n_cv:,}', f'{pos_cv:,}', f4(cvc['recall']), f4(cvc['specificity']),
                 f4(cvc['auc']), f6(cvc['brier']), f4(cvu['recall']), f4(cvu['specificity']),
                 f4(cvu['auc']), f6(cvu['brier'])])
    _write(paths, 'T9_extra', rows,
           ['Evaluation set', 'n', 'Positives'] + [f'{a} {m}' for a in ('conv', 'UA')
                                                   for m in ('Recall', 'Specificity', 'AUC', 'Brier')])

    fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
    x = np.arange(len(store['labels'])); w = 0.34
    for a, key, lab in ((ax[0], 'recall', 'Recall'), (ax[1], 'specificity', 'Specificity')):
        cv = [res[(SELECTED, 'Conventional', t)][key] for t in store['labels']]
        uv = [res[(SELECTED, 'UA', t)][key] for t in store['labels']]
        a.bar(x - w / 2, cv, w, color='#1f77b4', label='Conventional stacking')
        a.bar(x + w / 2, uv, w, color='#d62728', label='Uncertainty-aware stacking')
        for xi, (c_, u_) in enumerate(zip(cv, uv)):
            a.text(xi - w / 2, c_ + 0.0012, f'{c_:.4f}', ha='center', fontsize=7.4)
            a.text(xi + w / 2, u_ + 0.0012, f'{u_:.4f}', ha='center', fontsize=7.4)
        a.axhline(cvc[key], color='#1f77b4', ls='--', lw=1.1, label='Conventional, 5-fold CV')
        a.axhline(cvu[key], color='#d62728', ls=':', lw=1.4, label='Uncertainty-aware, 5-fold CV')
        lo = min(min(cv), min(uv), cvc[key], cvu[key]); hi = max(max(cv), max(uv))
        a.set_ylim(lo - 0.010, hi + 0.008)
        a.set_xticks(x); a.set_xticklabels(store['labels'], fontsize=9)
        a.set_ylabel(lab, fontsize=10); a.grid(axis='y', alpha=.25); a.set_axisbelow(True)
        a.legend(fontsize=7.8, loc='lower left', framealpha=.95, ncol=2)
    ax[0].set_title('Positives shared with the training set', fontsize=10)
    ax[1].set_title('Majority records not seen in training', fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(paths['figures'],
                             'Recall performance on additional sampled partitions.png'), dpi=200)
    plt.close(fig)

    names = ['+'.join(c) for c in CONFIGS]
    R['extra'] = dict(
        labels=store['labels'],
        optimism={f'{n}|{a}': float(np.mean([res[(n, a, t)]['recall'] for t in store['labels']])
                                    - D[n]['conv' if a == 'Conventional' else 'ua']['recall'])
                  for n in names for a in MAIN_ARMS},
        delta={n: dict(
            d_recall=float(np.mean([res[(n, 'UA', t)]['recall'] - res[(n, 'Conventional', t)]['recall']
                                    for t in store['labels']])),
            d_spec=float(np.mean([res[(n, 'UA', t)]['specificity'] - res[(n, 'Conventional', t)]['specificity']
                                  for t in store['labels']])),
            d_brier=float(np.mean([res[(n, 'UA', t)]['brier'] - res[(n, 'Conventional', t)]['brier']
                                   for t in store['labels']]))) for n in names},
        table={f'{k[0]}|{k[1]}|{k[2]}': v for k, v in res.items()})
    print('  Section 4.5 done')
    return R


# ----------------------------------------------------------------- output helpers
def _load_folds(paths):
    folds = []
    for k in range(1, N_OUTER + 1):
        f = os.path.join(paths['cache'], f'fold{k}.pkl')
        if not os.path.exists(f):
            sys.exit(f'ERROR: {f} is missing. Run stage 1 for every fold first '
                     f'(python run_all.py --stages base).')
        folds.append(pickle.load(open(f, 'rb')))
    return folds


def _write(paths, tag, rows, header):
    """Write a table twice: LaTeX body for the manuscript, CSV for inspection."""
    with open(os.path.join(paths['tables'], f'{tag}.tex'), 'w') as fh:
        fh.write('\n'.join(' & '.join(str(c) for c in r) + r' \\' for r in rows) + '\n')
    pd.DataFrame(rows, columns=header).to_csv(
        os.path.join(paths['tables'], f'{tag}.csv'), index=False)


def write_summary(paths, R):
    names = ['+'.join(c) for c in CONFIGS]
    D, fam, sm, cost = R['deltas'], R['families'], R['smoteenn'], R['cost']
    L = []
    add = L.append
    add('=' * 78)
    add('UNCERTAINTY-AWARE STACKING -- RESULTS')
    add('=' * 78)
    add('')
    add('Protocol: both arms share the same outer folds, resampled training sets, base')
    add('learners, hyper-parameters and nested out-of-fold base predictions. The only')
    add('difference between them is which meta-feature columns reach the meta-learner.')
    add('')
    add('-' * 78)
    add('1. DISCRIMINATION  (uncertainty-aware minus conventional)')
    add('-' * 78)
    add(f'{"configuration":14s} {"dRecall":>10s} {"95% CI":>22s} {"McNemar p":>11s} {"dAUC":>10s} {"DeLong p":>10s}')
    for n in names:
        d = D[n]
        ci = '({:+.4f},{:+.4f})'.format(*d['ci_recall'])
        add(f'{n:14s} {d["d_recall"]:+10.4f} {ci:>22s} '
            f'{d["mcnemar_recall"][2]:11.2e} {d["d_auc"]:+10.5f} {d["delong_p"]:10.2e}')
    add('')
    add(f'  largest |dAUC| over all configurations: {max(abs(D[n]["d_auc"]) for n in names):.5f}')
    add(f'  recall lower for the uncertainty-aware arm in '
        f'{sum(1 for n in names if D[n]["d_recall"] < 0)} of {len(names)} configurations')
    add('')
    add('-' * 78)
    add('2. PROBABILITY QUALITY')
    add('-' * 78)
    add(f'{"configuration":14s} {"dBrier":>11s} {"95% CI":>26s} {"dECE":>10s} {"dLogLoss":>10s}')
    for n in names:
        d = D[n]
        ci = '({:+.6f},{:+.6f})'.format(*d['ci_brier'])
        add(f'{n:14s} {d["d_brier"]:+11.6f} {ci:>26s} '
            f'{d["d_ece"]:+10.5f} {d["d_logloss"]:+10.5f}')
    add('')
    add(f'  Brier improved in {sum(1 for n in names if D[n]["d_brier"] < 0)} of {len(names)}, '
        f'ECE in {sum(1 for n in names if D[n]["d_ece"] < 0)}, '
        f'log loss worse in {sum(1 for n in names if D[n]["d_logloss"] > 0)}')
    add('')
    add('-' * 78)
    add('3. WHICH FAMILY OF UNCERTAINTY FEATURE DOES THE WORK')
    add('-' * 78)
    add(f'{"arm":16s} {"mean dRecall":>13s} {"mean dBrier":>13s} {"mean dAUC":>11s} {"Brier better":>13s}')
    for arm, v in fam.items():
        add(f'{arm:16s} {v["d_recall"]:+13.5f} {v["d_brier"]:+13.6f} {v["d_auc"]:+11.6f} '
            f'{v["n_brier_down"]:>8d}/{v["n"]}')
    add('')
    ent, dis = fam['UA-Entropy']['d_brier'], fam['UA-Dispersion']['d_brier']
    add('  Entropy is a deterministic function of the predicted probability, so it cannot')
    add('  carry information the probability does not already carry. Ensemble dispersion')
    add('  is the only genuinely epistemic quantity available here.')
    add(f'  Mean change in Brier score: entropy {ent:+.6f} '
        f'(better in {fam["UA-Entropy"]["n_brier_down"]}/{fam["UA-Entropy"]["n"]}), '
        f'dispersion {dis:+.6f} (better in {fam["UA-Dispersion"]["n_brier_down"]}/{fam["UA-Dispersion"]["n"]}).')
    if ent < 0 and abs(ent) > 3 * abs(dis):
        add('  The improvement comes from the entropy features, not from dispersion, which')
        add('  makes it a meta-level re-parameterisation rather than new information.')
    add('')
    add('-' * 78)
    add('4. RESAMPLING AND COST')
    add('-' * 78)
    add(f'  SMOTE-ENN: majority {sm["maj_drop"] * 100:.1f}% smaller, minority {sm["min_gain"] * 100:.1f}% larger,')
    add(f'             training fold {sm["n_drop"] * 100:.1f}% smaller overall, '
        f'ratio 1:{sm["before_ratio"]:.2f} -> 1:{sm["after_ratio"]:.2f}')
    add(f'  Cost per outer fold: {cost["total_fold"] / 60:.1f} min, of which SVM '
        f'{(cost["base"]["SVM"]["oof"] + cost["base"]["SVM"]["fit"]) / 60:.1f} min')
    add(f'  Meta-learner: {cost["meta_conv"]:.2f}s conventional vs {cost["meta_ua"]:.2f}s '
        f'uncertainty-aware (overhead {cost["meta_ua"] - cost["meta_conv"]:.2f}s)')
    add('')
    if 'threshold' in R:
        add('-' * 78)
        add('5. RECALL AT A THRESHOLD CHOSEN ON VALIDATION DATA (not fixed at 0.5)')
        add('-' * 78)
        for n in names:
            c = R['threshold'][f'{n}|Conventional']; u = R['threshold'][f'{n}|UA']
            add(f'  {n:14s} conventional {c["recall"]:.4f}   uncertainty-aware {u["recall"]:.4f}'
                f'   difference {u["recall"] - c["recall"]:+.4f}')
        add('')
        add('  The recall gap seen at threshold 0.5 is an operating-point effect.')
        add('')
    if 'extra' in R:
        e = R['extra']
        add('-' * 78)
        add('6. ADDITIONAL EVALUATION SETS (Section 4.5)')
        add('-' * 78)
        add('  The minority class of these sets is the same as the training minority class,')
        add('  so recall on them is optimistic. Specificity is measured on unseen records.')
        add(f'  Recall optimism over all configurations: '
            f'{min(e["optimism"].values()):+.4f} to {max(e["optimism"].values()):+.4f}')
        for n in names:
            d = e['delta'][n]
            add(f'  {n:14s} dRecall {d["d_recall"]:+.4f}   dSpecificity {d["d_spec"]:+.4f}   '
                f'dBrier {d["d_brier"]:+.6f}')
        add('')
    add('=' * 78)
    add('Tables are in tables/ (.tex for the manuscript, .csv to read).')
    add('Figures are in figures/. Every number is in results.json.')
    add('=' * 78)
    txt = '\n'.join(L)
    open(os.path.join(paths['out'], 'SUMMARY.txt'), 'w').write(txt + '\n')
    print('\n' + txt)


# ----------------------------------------------------------------- finding the data
def _scan(folder, depth=4):
    """Recursive search for the modelling CSV and the additional evaluation sets."""
    model, extra = [], []
    folder = os.path.abspath(folder)
    base_depth = folder.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(folder):
        if root.count(os.sep) - base_depth >= depth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if not d.startswith(('.', '@', '#'))]
        for f in files:
            if not f.lower().endswith('.csv'):
                continue
            full = os.path.join(root, f)
            if f == MODEL_CSV:
                model.append(full)
            elif f.startswith('New Data'):
                extra.append(full)
    return model, extra


def locate_data(data_dirs):
    """Resolve the input files, searching upward from this script when not told where."""
    if data_dirs:
        roots = [os.path.abspath(d) for d in data_dirs]
        for d in roots:
            if not os.path.isdir(d):
                sys.exit(f'ERROR: --data-dir {d} is not a folder.')
    else:
        here = os.path.dirname(os.path.abspath(__file__))
        roots = [here] + [os.path.abspath(os.path.join(here, *['..'] * k)) for k in (1, 2, 3)]
        print('no --data-dir given, searching for the CSV files under:')
        for d in roots:
            print('   ', d)

    model, extra = [], []
    for d in roots:
        m, e = _scan(d)
        model += m; extra += e
        if model:
            break
    if not model:
        # last resort: a single non-"New Data" CSV sitting in one of the folders
        for d in roots:
            hits = [f for f in glob.glob(os.path.join(d, '*.csv'))
                    if not os.path.basename(f).startswith('New Data')]
            if len(hits) == 1:
                model = hits; break
    if not model:
        sys.exit('ERROR: could not find the modelling dataset.\n'
                 f'Looked for a file named:\n  {MODEL_CSV}\n'
                 'Pass its folder explicitly, for example:\n'
                 '  python run_all.py --data-dir "C:\\path\\to\\the\\csv\\folder"')
    if not extra:
        for d in roots:
            _, e = _scan(d)
            extra += e
            if extra:
                break
    # drop duplicates that live in more than one folder, keep a stable order
    seen, uniq = set(), []
    for f in sorted(extra):
        k = os.path.basename(f)
        if k not in seen:
            seen.add(k); uniq.append(f)
    return model[0], uniq


# ----------------------------------------------------------------- main
def main():
    try:
        import imblearn  # noqa: F401
    except ImportError:
        sys.exit('ERROR: imbalanced-learn is not installed. Run:\n'
                 '  pip install imbalanced-learn')
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data-dir', nargs='*', default=None,
                    help='folder(s) holding the CSV files. If omitted, the script searches '
                         'the folders above itself for them.')
    ap.add_argument('--out-dir', default='./output', help='where everything is written')
    ap.add_argument('--folds', type=int, nargs='*', default=None,
                    help='outer folds to compute in stage 1 (default: all five)')
    ap.add_argument('--stages', nargs='*',
                    default=['base', 'meta', 'tables', 'shap', 'extra'],
                    choices=['base', 'meta', 'tables', 'shap', 'extra'],
                    help='which stages to run')
    ap.add_argument('--n-jobs', type=int, default=1, help='threads for RF and ET')
    ap.add_argument('--force', action='store_true', help='recompute even if cached')
    args = ap.parse_args()

    model_csv, extra = locate_data(args.data_dir)
    paths = dict(out=args.out_dir, model_csv=model_csv, extra=extra,
                 cache=os.path.join(args.out_dir, 'cache'),
                 tables=os.path.join(args.out_dir, 'tables'),
                 figures=os.path.join(args.out_dir, 'figures'))
    for k in ('out', 'cache', 'tables', 'figures'):
        os.makedirs(paths[k], exist_ok=True)
    print(f'modelling dataset : {model_csv}')
    print(f'evaluation sets   : {len(extra)} found'
          + (''.join('\n                    ' + os.path.basename(f) for f in extra) if extra else ''))
    print(f'output            : {os.path.abspath(args.out_dir)}')

    t00 = time.time()
    R = {}
    if 'base' in args.stages:
        print('\n[1/5] base-model predictions per outer fold')
        stage_base_predictions(args, paths)
    if 'meta' in args.stages:
        print('\n[2/5] meta-learners for every configuration and arm')
        stage_meta(args, paths)
    if 'tables' in args.stages:
        print('\n[3/5] tables, confidence intervals, Figures 3 and 4')
        R = stage_tables(args, paths)
    if 'shap' in args.stages and R:
        print('\n[4/5] SHAP, Figures 6 and 7')
        R = stage_shap(args, paths, R)
    if 'extra' in args.stages and R:
        print('\n[5/5] additional evaluation sets, Table 9 and Figure 5')
        R = stage_extra(args, paths, R)

    if R:
        json.dump(R, open(os.path.join(paths['out'], 'results.json'), 'w'), indent=1, default=float)
        write_summary(paths, R)
    print(f'\ntotal wall-clock: {(time.time() - t00) / 60:.1f} min')


if __name__ == '__main__':
    main()
