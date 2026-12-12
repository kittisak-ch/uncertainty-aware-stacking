"""Matched uncertainty-aware stacking pipeline, first implementation.

For each outer fold:
  SMOTE-ENN on the training portion only -> scale -> inner 5-fold out-of-fold base
  predictions (meta-training features) + base models refit on the full resampled
  training fold (test-fold features).  All arms share identical folds, base learners,
  hyper-parameters and base predictions; the ONLY difference between arms is which
  meta-feature columns are supplied to the meta-learner.
"""
import os, sys, time, pickle, inspect, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.exceptions import ConvergenceWarning
from imblearn.combine import SMOTEENN

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

# Set DATA_DIR to the folder holding the partition CSV files, or edit the
# path below.  These scripts are kept as a historical record of the
# earlier analysis; the maintained entry point is
# ../pipeline/run_study.py, which takes --data-dir.
CSV = os.path.join(
    os.environ.get('DATA_DIR', 'PATH/TO/partition/folder'),
    'Partition class 0 Five_5 cluster on cleaned_data_afterDuplicate_tranform_dummies_'
    'numerical_STD_drop_Outlier.csv')
OUT = 'rev3/out'
NJ = int(os.environ.get('NJ', 1))


def make_lr_l1(C, max_iter, random_state=0):
    """Pure L1-penalised logistic regression (saga), portable across sklearn versions."""
    kw = dict(solver='saga', C=C, max_iter=max_iter, random_state=random_state)
    params = inspect.signature(LogisticRegression.__init__).parameters
    if 'l1_ratio' in params:
        try:
            m = LogisticRegression(penalty='elasticnet', l1_ratio=1.0, **kw)
            m._test = None
            return m
        except Exception:
            pass
    return LogisticRegression(penalty='l1', **kw)


def base_models():
    """One tuned configuration per base learner (Table 2 tuning notebooks), shared by all arms."""
    return {
        'RF':  RandomForestClassifier(n_estimators=136, max_depth=15, min_samples_split=9,
                                      min_samples_leaf=8, max_features='sqrt', bootstrap=True,
                                      random_state=0, n_jobs=NJ),
        'LR':  make_lr_l1(C=0.010289782695947526, max_iter=20),
        'SVM': SVC(C=0.30695155161630694, kernel='linear', gamma='auto',
                   probability=True, random_state=0, cache_size=1000),
        'ET':  ExtraTreesClassifier(n_estimators=104, max_depth=28, min_samples_split=10,
                                    min_samples_leaf=10, max_features='sqrt', bootstrap=False,
                                    random_state=0, n_jobs=NJ),
    }


TREE_MODELS = ('RF', 'ET')
EPS = 1e-12


def entropy_binary(p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def tree_variance(fitted, X, chunk=20000):
    """Population variance of the per-tree positive-class probability (Eq. 1)."""
    out = np.empty(X.shape[0])
    for s in range(0, X.shape[0], chunk):
        Xc = X[s:s + chunk]
        P = np.column_stack([t.predict_proba(Xc)[:, 1] for t in fitted.estimators_])
        out[s:s + chunk] = P.var(axis=1)
    return out


def run_fold(k, X, y, outer_splits):
    tr_idx, te_idx = outer_splits[k]
    Xtr, ytr = X.iloc[tr_idx].to_numpy(), y.iloc[tr_idx].to_numpy()
    Xte, yte = X.iloc[te_idx].to_numpy(), y.iloc[te_idx].to_numpy()

    rec = {'fold': k + 1, 'test_index': te_idx.astype(np.int32), 'y_test': yte.astype(np.int8)}
    rec['class_before'] = {'0': int((ytr == 0).sum()), '1': int((ytr == 1).sum())}

    t0 = time.time()
    Xres, yres = SMOTEENN(random_state=0).fit_resample(Xtr, ytr)
    rec['t_smoteenn'] = time.time() - t0
    rec['class_after'] = {'0': int((yres == 0).sum()), '1': int((yres == 1).sum())}
    print(f'  [fold {k+1}] SMOTE-ENN {rec["t_smoteenn"]:.1f}s  '
          f'{rec["class_before"]} -> {rec["class_after"]}', flush=True)

    sc = StandardScaler().fit(Xres)
    Xr, Xt = sc.transform(Xres), sc.transform(Xte)
    yres = np.asarray(yres).astype(int)
    rec['y_meta_train'] = yres.astype(np.int8)

    inner_splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=0).split(Xr, yres))

    oof, test, timing = {}, {}, {}
    for name, est in base_models().items():
        t0 = time.time()
        p_oof = np.zeros(len(yres)); v_oof = np.zeros(len(yres))
        for itr, iva in inner_splits:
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
        timing[name] = {'oof_seconds': t_oof, 'fit_seconds': t_fit, 'predict_seconds': t_pred}
        print(f'  [fold {k+1}] {name}: oof {t_oof:.1f}s  fit {t_fit:.1f}s  pred {t_pred:.2f}s',
              flush=True)

    rec['timing'] = timing
    rec['oof'] = {n: {a: b.astype(np.float32) for a, b in d.items()} for n, d in oof.items()}
    rec['test'] = {n: {a: b.astype(np.float32) for a, b in d.items()} for n, d in test.items()}
    with open(f'{OUT}/fold{k+1}.pkl', 'wb') as f:
        pickle.dump(rec, f)
    return rec


if __name__ == '__main__':
    df = pd.read_csv(CSV)
    X = df.drop('HeartDisease', axis=1); y = df['HeartDisease']
    outer = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(X, y))
    for k in [int(a) for a in sys.argv[1:]]:
        t0 = time.time()
        run_fold(k, X, y, outer)
        print(f'== fold {k+1} done in {time.time()-t0:.1f}s', flush=True)
