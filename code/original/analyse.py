"""Assemble all stacking arms from the shared base predictions and run paired inference."""
import os, pickle, json, time, warnings
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, brier_score_loss, log_loss)
from scipy import stats
warnings.filterwarnings('ignore')

OUT = 'rev3/out'
RES = 'rev3/results'
os.makedirs(RES, exist_ok=True)
RNG = np.random.default_rng(20260916)

CONFIGS = [('LR', 'ET'), ('RF', 'ET'), ('SVM', 'ET'), ('RF', 'LR', 'ET'),
           ('RF', 'SVM', 'ET'), ('LR', 'SVM', 'ET'), ('RF', 'LR', 'SVM', 'ET')]
TREE = ('RF', 'ET')

# arm -> function(config) -> list of (learner, feature_key)
def cols_S0(cfg):   return [(b, 'p') for b in cfg]
def cols_S1(cfg):   return cols_S0(cfg) + [(b, 'H') for b in cfg]
def cols_S2(cfg):   return cols_S0(cfg) + [(b, 'V') for b in cfg if b in TREE]
def cols_S3(cfg):   return cols_S0(cfg) + [(b, 'V' if b == 'RF' else 'H') for b in cfg]
def cols_S4(cfg):   return cols_S0(cfg) + [(b, 'H') for b in cfg] + [(b, 'V') for b in cfg if b in TREE]

ARMS = {'Conventional': cols_S0, 'UA-Entropy': cols_S1, 'UA-Dispersion': cols_S2,
        'UA': cols_S3, 'UA-Full': cols_S4}


def ece(y, p, n_bins=10):
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1], right=False), 0, n_bins - 1)
    e = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.sum():
            e += m.mean() * abs(y[m].mean() - p[m].mean())
    return e


def all_metrics(y, p, thr=0.5):
    yh = (p >= thr).astype(int)
    return dict(accuracy=accuracy_score(y, yh), precision=precision_score(y, yh, zero_division=0),
                recall=recall_score(y, yh, zero_division=0), f1=f1_score(y, yh, zero_division=0),
                auc=roc_auc_score(y, p), brier=brier_score_loss(y, p),
                ece=ece(y, p), logloss=log_loss(y, p))


# ---------------------------------------------------------------- fast DeLong
def _midrank(x):
    J = np.argsort(x); Z = x[J]; N = len(x); T = np.zeros(N, float); i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N, float); out[J] = T
    return out


def delong_test(y, p1, p2):
    """Two-sided DeLong test for two correlated ROC AUCs."""
    order = np.argsort(-y, kind='mergesort')
    lab = y[order]; X1 = p1[order]; X2 = p2[order]
    m = int(lab.sum()); n = len(lab) - m
    preds = np.vstack([X1, X2])
    tx = np.array([_midrank(r[:m]) for r in preds])
    ty = np.array([_midrank(r[m:]) for r in preds])
    tz = np.array([_midrank(r) for r in preds])
    aucs = (tz[:, :m].sum(axis=1) / m - (m + 1) / 2) / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1 - (tz[:, m:] - ty) / m
    s = np.cov(v01) / m + np.cov(v10) / n
    s = np.atleast_2d(s)
    L = np.array([[1.0, -1.0]])
    var = float(np.asarray(L @ s @ L.T).reshape(-1)[0])
    if var <= 0:
        return float(aucs[0]), float(aucs[1]), 0.0, 1.0
    z = float((aucs[0] - aucs[1]) / np.sqrt(var))
    return float(aucs[0]), float(aucs[1]), z, float(2 * stats.norm.sf(abs(z)))


def mcnemar_exact(a_correct, b_correct):
    """Exact (binomial) McNemar on paired discordant binary outcomes."""
    b = int(np.sum(a_correct & ~b_correct))   # A right, B wrong
    c = int(np.sum(~a_correct & b_correct))   # A wrong, B right
    n = b + c
    p = 1.0 if n == 0 else float(min(1.0, 2 * stats.binom.cdf(min(b, c), n, 0.5)))
    return b, c, p


def paired_bootstrap(y, pA, pB, B=2000, thr=0.5):
    """Percentile CIs for Delta M = M_B - M_A, resampling instances (paired)."""
    keys = ['accuracy', 'precision', 'recall', 'f1', 'auc', 'brier', 'ece', 'logloss']
    n = len(y); acc = {k: np.empty(B) for k in keys}
    yhA = (pA >= thr).astype(int); yhB = (pB >= thr).astype(int)
    for b in range(B):
        idx = RNG.integers(0, n, n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == n:
            for k in keys:
                acc[k][b] = np.nan
            continue
        mA = _fast_metrics(yb, pA[idx], yhA[idx])
        mB = _fast_metrics(yb, pB[idx], yhB[idx])
        for k in keys:
            acc[k][b] = mB[k] - mA[k]
    return {k: (float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))) for k, v in acc.items()}


def _fast_metrics(y, p, yh):
    tp = float(np.sum((y == 1) & (yh == 1))); fp = float(np.sum((y == 0) & (yh == 1)))
    fn = float(np.sum((y == 1) & (yh == 0))); tn = float(np.sum((y == 0) & (yh == 0)))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(accuracy=(tp + tn) / len(y), precision=prec, recall=rec, f1=f1,
                auc=roc_auc_score(y, p), brier=float(np.mean((p - y) ** 2)),
                ece=ece(y, p), logloss=log_loss(y, p, labels=[0, 1]))


# ---------------------------------------------------------------- assemble
def build(folds):
    """Fit every arm on the shared base predictions; return pooled + per-fold results."""
    pooled = {}; perfold = {}; meta_models = {}
    Cs = np.logspace(-5, 2, 12)
    for cfg in CONFIGS:
        name = '+'.join(cfg)
        for arm, colf in ARMS.items():
            cols = colf(cfg)
            if arm == 'UA-Dispersion' and len(cols) == len(cols_S0(cfg)):
                continue                        # no tree learner -> arm undefined
            n_total = int(max(np.asarray(f['test_index']).max() for f in folds)) + 1
            pr = np.full(n_total, np.nan)
            yy = np.zeros(n_total, dtype=int)
            pf = []; t_meta = 0.0; ptrain = []
            for f in folds:
                Ztr = np.column_stack([f['oof'][b][k] for b, k in cols]).astype(float)
                Zte = np.column_stack([f['test'][b][k] for b, k in cols]).astype(float)
                _t = time.time()
                sc = StandardScaler().fit(Ztr)
                meta = LogisticRegressionCV(Cs=Cs, cv=5, scoring='neg_log_loss',
                                            max_iter=4000, random_state=0, n_jobs=1)
                meta.fit(sc.transform(Ztr), np.asarray(f['y_meta_train']).astype(int))
                t_meta += time.time() - _t
                p = meta.predict_proba(sc.transform(Zte))[:, 1]
                p_tr = meta.predict_proba(sc.transform(Ztr))[:, 1]
                ptrain.append(p_tr.astype(np.float32))
                ix = np.asarray(f['test_index'])
                pr[ix] = p; yy[ix] = np.asarray(f['y_test']).astype(int)
                pf.append(all_metrics(np.asarray(f['y_test']).astype(int), p))
                if name == 'SVM+ET':
                    meta_models.setdefault(arm, []).append(
                        dict(coef=meta.coef_.ravel().copy(), intercept=float(meta.intercept_[0]),
                             C=float(meta.C_[0]), cols=[f'{b}_{k}' for b, k in cols],
                             mean=sc.mean_.copy(), scale=sc.scale_.copy()))
            keep = ~np.isnan(pr)
            pooled[(name, arm)] = dict(y=yy[keep], p=pr[keep], idx=np.where(keep)[0],
                                       cols=[f'{b}_{k}' for b, k in cols])
            perfold[(name, arm)] = pd.DataFrame(pf)
            pooled[(name, arm)]['t_meta'] = t_meta
            pooled[(name, arm)]['p_train'] = ptrain
            mm_ = all_metrics(yy[keep], pr[keep])
            print(f'  {name:14s} {arm:15s} n_feat={len(cols)}  '
                  f'recall={mm_["recall"]:.4f}  brier={mm_["brier"]:.6f}', flush=True)
    return pooled, perfold, meta_models


if __name__ == '__main__':
    folds = []
    for k in range(1, 6):
        with open(f'{OUT}/fold{k}.pkl', 'rb') as fh:
            folds.append(pickle.load(fh))
    print('loaded', len(folds), 'folds', flush=True)

    t0 = time.time()
    pooled, perfold, meta_models = build(folds)
    print(f'meta-learning done in {time.time()-t0:.1f}s', flush=True)

    with open(f'{RES}/pooled.pkl', 'wb') as fh:
        pickle.dump(dict(pooled=pooled, perfold=perfold, meta_models=meta_models,
                         folds_meta=[{k: v for k, v in f.items()
                                      if k in ('fold', 'class_before', 'class_after',
                                               'timing', 't_smoteenn')} for f in folds]), fh)
    print('saved', flush=True)
