"""Exact SHAP values for the linear meta-learner and the linear base SVM.

For a model that is linear in its inputs, the Shapley value of feature j is exactly
phi_j(x) = w_j * (x_j - E[x_j]), so no sampling approximation is required.
"""
import pickle, warnings, numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from imblearn.combine import SMOTEENN
warnings.filterwarnings('ignore')

RES = 'rev3/results'
TEX = 'rev3/tex'
# Set DATA_DIR to the folder holding the partition CSV files, or edit the
# path below.  These scripts are kept as a historical record of the
# earlier analysis; the maintained entry point is
# ../pipeline/run_study.py, which takes --data-dir.
CSV = os.path.join(
    os.environ.get('DATA_DIR', 'PATH/TO/partition/folder'),
    'Partition class 0 Five_5 cluster on cleaned_data_afterDuplicate_tranform_dummies_'
    'numerical_STD_drop_Outlier.csv')
CMAP = LinearSegmentedColormap.from_list('shapish', ['#1f77dd', '#b44ac0', '#ff2d55'])

PRETTY = {'SVM_p': r'$p_{\rm svm}$', 'ET_p': r'$p_{\rm et}$',
          'SVM_H': r'$H_{\rm svm}$', 'ET_H': r'$H_{\rm et}$',
          'ET_V': r'$\mathrm{Var}_{\rm et}$', 'RF_p': r'$p_{\rm rf}$',
          'RF_V': r'$\mathrm{Var}_{\rm rf}$', 'RF_H': r'$H_{\rm rf}$',
          'LR_p': r'$p_{\rm lr}$', 'LR_H': r'$H_{\rm lr}$'}


def beeswarm(ax, S, Xv, names, max_show=12, seed=0):
    rng = np.random.default_rng(seed)
    order = np.argsort(np.abs(S).mean(0))[::-1][:max_show][::-1]
    for row, j in enumerate(order):
        s = S[:, j]
        v = Xv[:, j].astype(float)
        lo, hi = np.percentile(v, [1, 99])
        c = np.clip((v - lo) / (hi - lo + 1e-12), 0, 1)
        jitter = rng.normal(0, 0.11, len(s))
        dens = np.histogram(s, bins=40)[0]
        jitter *= 1.0 + 0.6 * np.interp(s, np.linspace(s.min(), s.max(), 40), dens / (dens.max() + 1e-9))
        ax.scatter(s, row + jitter, c=c, cmap=CMAP, s=3.2, alpha=.55, linewidths=0, rasterized=True)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[j] for j in order], fontsize=9)
    ax.axvline(0, color='#999999', lw=.8)
    ax.set_xlabel('SHAP value (impact on model output)', fontsize=9)
    ax.grid(axis='x', alpha=.2)
    sm = plt.cm.ScalarMappable(cmap=CMAP); sm.set_array([])
    cb = ax.figure.colorbar(sm, ax=ax, pad=.01, fraction=.035, ticks=[0, 1])
    cb.ax.set_yticklabels(['Low', 'High'], fontsize=8)
    cb.set_label('Feature value', fontsize=8)


def barplot(ax, S, names, max_show=12):
    imp = np.abs(S).mean(0)
    order = np.argsort(imp)[::-1][:max_show][::-1]
    ax.barh(range(len(order)), imp[order], color='#d62728', height=.62)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([names[j] for j in order], fontsize=9)
    ax.set_xlabel('Mean $|$SHAP value$|$', fontsize=9)
    ax.grid(axis='x', alpha=.2)
    for i, j in enumerate(order):
        ax.text(imp[j], i, f'  {imp[j]:.3f}', va='center', fontsize=7.5)


def meta_figure():
    d = pickle.load(open(f'{RES}/pooled.pkl', 'rb'))
    mm = d['meta_models']['UA']                       # one entry per outer fold
    folds = [pickle.load(open(f'rev3/out/fold{k}.pkl', 'rb')) for k in range(1, 6)]
    cols = mm[0]['cols']
    S, V = [], []
    for m, f in zip(mm, folds):
        Z = np.column_stack([f['test'][c.split('_')[0]][c.split('_')[1]] for c in cols]).astype(float)
        Zs = (Z - m['mean']) / m['scale']
        S.append(m['coef'] * (Zs - Zs.mean(0)))
        V.append(Z)
    S, V = np.vstack(S), np.vstack(V)
    names = [PRETTY.get(c, c) for c in cols]
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 3.6))
    beeswarm(ax[0], S, V, names)
    barplot(ax[1], S, names)
    ax[0].set_title('(a)', loc='left', fontsize=11)
    ax[1].set_title('(b)', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{TEX}/SHAP meta1.png', dpi=200)
    plt.close(fig)
    imp = np.abs(S).mean(0)
    return {c: float(v) for c, v in zip(cols, imp)}


def base_svm_figure():
    df = pd.read_csv(CSV)
    X = df.drop('HeartDisease', axis=1); y = df['HeartDisease']
    feats = list(X.columns)
    tr, te = list(StratifiedKFold(5, shuffle=True, random_state=42).split(X, y))[0]
    Xres, yres = SMOTEENN(random_state=0).fit_resample(X.iloc[tr].to_numpy(), y.iloc[tr].to_numpy())
    sc = StandardScaler().fit(Xres)
    svm = SVC(C=0.30695155161630694, kernel='linear', gamma='auto', random_state=0,
              cache_size=1000).fit(sc.transform(Xres), yres)
    w = np.asarray(svm.coef_).ravel()
    Xt = sc.transform(X.iloc[te].to_numpy())
    S = w * (Xt - Xt.mean(0))
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    beeswarm(ax[0], S, X.iloc[te].to_numpy(), feats, max_show=15)
    barplot(ax[1], S, feats, max_show=15)
    ax[0].set_title('(a)', loc='left', fontsize=11)
    ax[1].set_title('(b)', loc='left', fontsize=11)
    fig.tight_layout()
    fig.savefig(f'{TEX}/SHAP base SVM.png', dpi=200)
    plt.close(fig)
    imp = np.abs(S).mean(0)
    top = sorted(zip(feats, imp), key=lambda t: -t[1])[:8]
    return {k: float(v) for k, v in top}


if __name__ == '__main__':
    a = meta_figure(); print('meta importances:', a)
    b = base_svm_figure(); print('base SVM top features:', b)
    import json
    json.dump(dict(meta=a, base_svm=b), open(f'{RES}/shap.json', 'w'), indent=1)
