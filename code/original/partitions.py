"""Section 4.5: evaluate the final matched models on the four additional majority-class partitions.

The final model is built exactly as each fold model is built in pipeline.py, but on the whole
modelling dataset: SMOTE-ENN -> scale -> inner 5-fold out-of-fold base predictions for the
meta-learner -> base refit on the full resampled sample.  It is then applied unchanged to each
additional partition.
"""
import os, sys, time, pickle, glob, warnings
import numpy as np, pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegressionCV
from imblearn.combine import SMOTEENN
sys.path.insert(0, 'rev3')
from pipeline import base_models, entropy_binary, tree_variance, TREE_MODELS, CSV
import analyse as A
warnings.filterwarnings('ignore')

RES = 'rev3/results'
# Set DATA_DIR to the folder holding the partition CSV files, or edit the
# path below.  These scripts are kept as a historical record of the
# earlier analysis; the maintained entry point is
# ../pipeline/run_study.py, which takes --data-dir.
PART_DIR = os.environ.get('PART_DIR',
                          'PATH/TO/Additional sample partition, Figure 4')


def build_final():
    df = pd.read_csv(CSV)
    X = df.drop('HeartDisease', axis=1).to_numpy(float); y = df['HeartDisease'].to_numpy(int)
    t0 = time.time()
    Xres, yres = SMOTEENN(random_state=0).fit_resample(X, y)
    yres = np.asarray(yres).astype(int)
    print(f'SMOTE-ENN {time.time()-t0:.0f}s  n={len(yres)}  '
          f'{{0: {(yres==0).sum()}, 1: {(yres==1).sum()}}}', flush=True)
    sc = StandardScaler().fit(Xres)
    Xr = sc.transform(Xres)
    inner = list(StratifiedKFold(5, shuffle=True, random_state=0).split(Xr, yres))

    oof, final = {}, {}
    for name, est in base_models().items():
        t0 = time.time()
        p = np.zeros(len(yres)); v = np.zeros(len(yres))
        for itr, iva in inner:
            m = clone(est).fit(Xr[itr], yres[itr])
            p[iva] = m.predict_proba(Xr[iva])[:, 1]
            if name in TREE_MODELS:
                v[iva] = tree_variance(m, Xr[iva])
        oof[name] = {'p': p, 'H': entropy_binary(p), 'V': v}
        final[name] = clone(est).fit(Xr, yres)
        print(f'  {name}: oof+refit {time.time()-t0:.0f}s', flush=True)
    return sc, oof, final, yres


def partition_features(sc, final, path):
    d = pd.read_csv(path)
    Xn = sc.transform(d.drop('HeartDisease', axis=1).to_numpy(float))
    yn = d['HeartDisease'].to_numpy(int)
    feat = {}
    for name, m in final.items():
        p = m.predict_proba(Xn)[:, 1]
        feat[name] = {'p': p, 'H': entropy_binary(p),
                      'V': tree_variance(m, Xn) if name in TREE_MODELS else np.zeros(len(yn))}
    return feat, yn


if __name__ == '__main__':
    t00 = time.time()
    sc, oof, final, yres = build_final()

    parts = sorted(glob.glob(f'{PART_DIR}/New Data*.csv'))
    feats, ys, tags = [], [], []
    for f in parts:
        t0 = time.time()
        fe, yn = partition_features(sc, final, f)
        feats.append(fe); ys.append(yn)
        # the parenthesised part of each file name is the Thai word for
        # "set" followed by a digit; strip the word and keep the digit
        tags.append('Partition ' + f.split('(')[1].split(')')[0]
                    .replace('\u0e0a\u0e38\u0e14', ''))
        print(f'  {tags[-1]}: n={len(yn)} pos={int(yn.sum())} predicted in {time.time()-t0:.0f}s', flush=True)

    Cs = np.logspace(-5, 2, 12)
    out = {}
    for cfg in A.CONFIGS:
        name = '+'.join(cfg)
        for arm in ('Conventional', 'UA'):
            cols = A.ARMS[arm](cfg)
            Ztr = np.column_stack([oof[b][k] for b, k in cols])
            s2 = StandardScaler().fit(Ztr)
            meta = LogisticRegressionCV(Cs=Cs, cv=5, scoring='neg_log_loss',
                                        max_iter=4000, random_state=0, n_jobs=1)
            meta.fit(s2.transform(Ztr), yres)
            for tag, fe, yn in zip(tags, feats, ys):
                Zte = np.column_stack([fe[b][k] for b, k in cols])
                p = meta.predict_proba(s2.transform(Zte))[:, 1]
                yh = (p >= 0.5).astype(int)
                tp = float(((yn == 1) & (yh == 1)).sum()); fp = float(((yn == 0) & (yh == 1)).sum())
                fn = float(((yn == 1) & (yh == 0)).sum()); tn = float(((yn == 0) & (yh == 0)).sum())
                m = A.all_metrics(yn, p)
                m.update(specificity=tn / (tn + fp), fpr=fp / (tn + fp),
                         mean_p_neg=float(p[yn == 0].mean()), n=len(yn), n_pos=int(yn.sum()))
                out[(name, arm, tag)] = m
            print(f'  {name:13s} {arm:13s} ' + '  '.join(
                f'{t.split()[-1]}: rec {out[(name,arm,t)]["recall"]:.4f} spec '
                f'{out[(name,arm,t)]["specificity"]:.4f}' for t in tags), flush=True)

    pickle.dump(dict(results=out, tags=tags), open(f'{RES}/partitions.pkl', 'wb'))
    print(f'\ntotal {time.time()-t00:.0f}s', flush=True)
