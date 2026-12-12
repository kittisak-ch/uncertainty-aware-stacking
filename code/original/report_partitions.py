"""Section 4.5 table and figure: stability with respect to the majority-class draw."""
import pickle, json, numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

RES = 'rev3/results'
TEX = 'rev3/tex'
CFG = ['LR+ET', 'RF+ET', 'SVM+ET', 'RF+LR+ET', 'RF+SVM+ET', 'LR+SVM+ET', 'RF+LR+SVM+ET']
SEL = 'SVM+ET'

d = pickle.load(open(f'{RES}/partitions.pkl', 'rb'))
R, tags = d['results'], d['tags']
D = json.load(open(f'{RES}/headline.json'))['deltas']
f4 = lambda v: f'{v:.4f}'
f6 = lambda v: f'{v:.6f}'

# ---------------------------------------------------------------- table
rows = []
for t in tags:
    c, u = R[(SEL, 'Conventional', t)], R[(SEL, 'UA', t)]
    rows.append([t.replace('Partition ', 'Partition~'), f"{c['n']:,}", f"{c['n_pos']:,}",
                 f4(c['recall']), f4(c['specificity']), f4(c['auc']), f6(c['brier']),
                 f4(u['recall']), f4(u['specificity']), f4(u['auc']), f6(u['brier'])])
cv_c, cv_u = dict(D[SEL]['conv']), dict(D[SEL]['ua'])
_p = pickle.load(open(f'{RES}/pooled.pkl', 'rb'))['pooled']
for _arm, _m in (('Conventional', cv_c), ('UA', cv_u)):
    _q = _p[(SEL, _arm)]; _y = _q['y']; _yh = (_q['p'] >= 0.5).astype(int)
    _tn = float(((_y == 0) & (_yh == 0)).sum()); _fp = float(((_y == 0) & (_yh == 1)).sum())
    _m['specificity'] = _tn / (_tn + _fp)
rows.append([r'\textit{5-fold CV}', '78,384', '25,611',
             f4(cv_c['recall']), f4(cv_c['specificity']), f4(cv_c['auc']), f6(cv_c['brier']),
             f4(cv_u['recall']), f4(cv_u['specificity']), f4(cv_u['auc']), f6(cv_u['brier'])])
open(f'{RES}/tab_T9.tex', 'w').write('\n'.join(' & '.join(r) + r' \\' for r in rows))

# ---------------------------------------------------------------- figure
fig, ax = plt.subplots(1, 2, figsize=(11, 3.9))
x = np.arange(len(tags)); w = 0.34
for a, (key, lab, cvkey) in zip(ax, [('recall', 'Recall', 'recall'),
                                     ('specificity', 'Specificity', 'specificity')]):
    cv = [R[(SEL, 'Conventional', t)][key] for t in tags]
    uv = [R[(SEL, 'UA', t)][key] for t in tags]
    a.bar(x - w / 2, cv, w, color='#1f77b4', label='Conventional stacking')
    a.bar(x + w / 2, uv, w, color='#d62728', label='Uncertainty-aware stacking')
    for xi, (c_, u_) in enumerate(zip(cv, uv)):
        a.text(xi - w / 2, c_ + 0.0012, f'{c_:.4f}', ha='center', fontsize=7.4)
        a.text(xi + w / 2, u_ + 0.0012, f'{u_:.4f}', ha='center', fontsize=7.4)
    if cvkey:
        a.axhline(cv_c[cvkey], color='#1f77b4', ls='--', lw=1.1,
                  label='Conventional, 5-fold CV')
        a.axhline(cv_u[cvkey], color='#d62728', ls=':', lw=1.4,
                  label='Uncertainty-aware, 5-fold CV')
    lo = min(min(cv), min(uv)); hi = max(max(cv), max(uv))
    if cvkey:
        lo = min(lo, cv_c[cvkey], cv_u[cvkey])
    a.set_ylim(lo - 0.010, hi + 0.008)
    a.set_xticks(x); a.set_xticklabels([t.replace('Partition ', 'Partition ') for t in tags], fontsize=9)
    a.set_ylabel(lab, fontsize=10); a.grid(axis='y', alpha=.25)
    a.set_axisbelow(True)
ax[0].set_title('Positives shared with the training set', fontsize=10)
ax[1].set_title('Majority records not seen in training', fontsize=10)
ax[0].legend(fontsize=7.8, loc='lower left', framealpha=.95, ncol=2)
ax[1].legend(fontsize=7.8, loc='lower left', framealpha=.95, ncol=2)
fig.tight_layout()
fig.savefig(f'{TEX}/Recall performance on additional sampled partitions.png', dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- headline numbers
opt = {}
for n in CFG:
    for arm, k in (('Conventional', 'conv'), ('UA', 'ua')):
        opt[f'{n}|{arm}'] = float(np.mean([R[(n, arm, t)]['recall'] for t in tags]) - D[n][k]['recall'])
delta = {n: dict(d_recall=float(np.mean([R[(n, 'UA', t)]['recall'] - R[(n, 'Conventional', t)]['recall'] for t in tags])),
                 d_spec=float(np.mean([R[(n, 'UA', t)]['specificity'] - R[(n, 'Conventional', t)]['specificity'] for t in tags])),
                 d_brier=float(np.mean([R[(n, 'UA', t)]['brier'] - R[(n, 'Conventional', t)]['brier'] for t in tags])))
         for n in CFG}
out = dict(optimism=opt, delta=delta,
           sel_recall_range={a: [min(R[(SEL, a, t)]['recall'] for t in tags),
                                 max(R[(SEL, a, t)]['recall'] for t in tags)] for a in ('Conventional', 'UA')},
           sel_spec_range={a: [min(R[(SEL, a, t)]['specificity'] for t in tags),
                               max(R[(SEL, a, t)]['specificity'] for t in tags)] for a in ('Conventional', 'UA')},
           n_spec_up=int(sum(1 for n in CFG if delta[n]['d_spec'] > 0)),
           n_brier_down=int(sum(1 for n in CFG if delta[n]['d_brier'] < 0)))
json.dump(out, open(f'{RES}/partitions_headline.json', 'w'), indent=1)
print(json.dumps(out, indent=1))
