"""Turn the pooled predictions into LaTeX tables, figures and a JSON of headline numbers."""
import os, pickle, json, warnings, sys
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.calibration import calibration_curve
sys.path.insert(0, 'rev3')
import analyse as A
import stats_exact as S
warnings.filterwarnings('ignore')

RES = 'rev3/results'
TEX = 'rev3/tex'
CFG = ['LR+ET', 'RF+ET', 'SVM+ET', 'RF+LR+ET', 'RF+SVM+ET', 'LR+SVM+ET', 'RF+LR+SVM+ET']
ARMS = ['Conventional', 'UA-Entropy', 'UA-Dispersion', 'UA', 'UA-Full']
f4 = lambda v: f'{v:.4f}'
f6 = lambda v: f'{v:.6f}'
sg = lambda v, nd=4: f'{v:+.{nd}f}'
ci = lambda lo, hi, nd=4: f'({lo:+.{nd}f}, {hi:+.{nd}f})'
ps = lambda p: r'$<$0.001' if p < 0.001 else f'{p:.3f}'


def youden_threshold(y, p):
    """Threshold maximising Youden's J, computed on meta-training data only."""
    o = np.argsort(-p); ys = y[o]; psrt = p[o]
    P = ys.sum(); N = len(ys) - P
    tp = np.cumsum(ys); fp = np.cumsum(1 - ys)
    j = tp / P - fp / N
    return float(psrt[int(np.argmax(j))])


def main():
    d = pickle.load(open(f'{RES}/pooled.pkl', 'rb'))
    pooled, fmeta = d['pooled'], d['folds_meta']
    folds = [pickle.load(open(f'rev3/out/fold{k}.pkl', 'rb')) for k in range(1, 6)]
    head = {}

    # ------------------------------------------------ base learners
    y_all = np.zeros(78384, dtype=int)
    bp = {b: np.zeros(78384) for b in ('RF', 'LR', 'SVM', 'ET')}
    for f in folds:
        ix = np.asarray(f['test_index']); y_all[ix] = np.asarray(f['y_test']).astype(int)
        for b in bp:
            bp[b][ix] = f['test'][b]['p'].astype(float)
    rows, head['base'] = [], {}
    for b in ('RF', 'LR', 'SVM', 'ET'):
        m = A.all_metrics(y_all, bp[b]); head['base'][b] = m
        rows.append([b] + [f4(m[k]) for k in ('accuracy', 'precision', 'recall', 'f1', 'auc')])
    tab_base = '\n'.join(' & '.join(r) + r' \\' for r in rows)

    # ------------------------------------------------ SMOTE-ENN class distribution
    rows = []; tb0 = tb1 = ta0 = ta1 = 0
    for f in fmeta:
        b, a = f['class_before'], f['class_after']
        tb0 += b['0']; tb1 += b['1']; ta0 += a['0']; ta1 += a['1']
        rows.append([str(f['fold']), f"{b['0']:,}", f"{b['1']:,}", f"1 : {b['0']/b['1']:.2f}",
                     f"{a['0']:,}", f"{a['1']:,}", f"1 : {a['0']/a['1']:.2f}"])
    rows.append([r'\textit{Mean}', f'{tb0/5:,.0f}', f'{tb1/5:,.0f}', f'1 : {tb0/tb1:.2f}',
                 f'{ta0/5:,.0f}', f'{ta1/5:,.0f}', f'1 : {ta0/ta1:.2f}'])
    tab_cd = '\n'.join(' & '.join(r) + r' \\' for r in rows)
    head['smoteenn'] = dict(before_ratio=tb0 / tb1, after_ratio=ta0 / ta1,
                            before_n=(tb0 + tb1) / 5, after_n=(ta0 + ta1) / 5,
                            maj_drop=1 - ta0 / tb0, min_gain=ta1 / tb1 - 1,
                            n_drop=1 - (ta0 + ta1) / (tb0 + tb1))

    # ------------------------------------------------ Tables 3, 4, 5
    r3, r4, r5, D = [], [], [], {}
    for name in CFG:
        c, u = pooled[(name, 'Conventional')], pooled[(name, 'UA')]
        y, pc, pu = c['y'], c['p'], u['p']
        mc, mu = A.all_metrics(y, pc), A.all_metrics(y, pu)
        r3.append([name] + [x for k in ('accuracy', 'precision', 'recall', 'f1', 'auc')
                            for x in (f4(mc[k]), f4(mu[k]))])
        r4.append([name] + [x for k in ('brier', 'ece', 'logloss')
                            for x in (f6(mc[k]), f6(mu[k]))])

        pos = y == 1
        d_rec, rlo, rhi, b_, c_, _ = S.ci_paired_proportion(pc[pos] >= .5, pu[pos] >= .5)
        _, _, p_mc = S.mcnemar_exact(pc[pos] >= .5, pu[pos] >= .5)
        d_acc, alo, ahi, ba, ca, _ = S.ci_paired_proportion((pc >= .5) == y, (pu >= .5) == y)
        _, _, p_ma = S.mcnemar_exact((pc >= .5) == y, (pu >= .5) == y)
        d_auc, ulo, uhi, p_dl, _, _ = S.delong_ci(y, pc, pu)
        d_bri, blo, bhi, _ = S.ci_paired_mean((pu - y) ** 2 - (pc - y) ** 2)
        eps = 1e-15
        ll = lambda p: -(y * np.log(np.clip(p, eps, 1)) + (1 - y) * np.log(np.clip(1 - p, eps, 1)))
        d_ll, llo, lhi, _ = S.ci_paired_mean(ll(pu) - ll(pc))
        bc = S.boot_ci_light(y, pc, pu, B=1000)

        r5.append([name, sg(d_rec), ci(rlo, rhi), ps(p_mc),
                   sg(d_auc), ci(ulo, uhi), ps(p_dl), sg(d_bri, 6), ci(blo, bhi, 6)])
        D[name] = dict(conv=mc, ua=mu, d_recall=d_rec, ci_recall=(rlo, rhi), mcnemar_recall=(b_, c_, p_mc),
                       d_accuracy=d_acc, ci_accuracy=(alo, ahi), mcnemar_acc=(ba, ca, p_ma),
                       d_auc=d_auc, ci_auc=(ulo, uhi), delong_p=p_dl,
                       d_brier=d_bri, ci_brier=(blo, bhi),
                       d_logloss=d_ll, ci_logloss=(llo, lhi),
                       d_ece=mu['ece'] - mc['ece'], ci_ece=bc['ece'],
                       d_f1=mu['f1'] - mc['f1'], ci_f1=bc['f1'],
                       d_precision=mu['precision'] - mc['precision'], ci_precision=bc['precision'])
        print(f'{name:13s} dRec {d_rec:+.4f} {ci(rlo,rhi)} p={p_mc:.2g} | dAUC {d_auc:+.5f} '
              f'{ci(ulo,uhi,5)} p={p_dl:.2g} | dBrier {d_bri:+.6f} {ci(blo,bhi,6)} | '
              f'dECE {mu["ece"]-mc["ece"]:+.5f} | dLL {d_ll:+.5f}', flush=True)
    head['deltas'] = D

    # ------------------------------------------------ taxonomy ablation
    r6, tax = [], {}
    for name in CFG:
        row = [name]; tax[name] = {}
        for arm in ARMS:
            k = (name, arm)
            if k not in pooled:
                row += ['--', '--']; tax[name][arm] = None; continue
            m = A.all_metrics(pooled[k]['y'], pooled[k]['p'])
            row += [f4(m['recall']), f6(m['brier'])]; tax[name][arm] = m
        r6.append(row)
    tab6 = '\n'.join(' & '.join(r) + r' \\' for r in r6)
    head['taxonomy'] = tax
    fam = {}
    for arm in ARMS[1:]:
        ok = [n for n in CFG if tax[n][arm]]
        dr = np.array([tax[n][arm]['recall'] - tax[n]['Conventional']['recall'] for n in ok])
        db = np.array([tax[n][arm]['brier'] - tax[n]['Conventional']['brier'] for n in ok])
        da = np.array([tax[n][arm]['auc'] - tax[n]['Conventional']['auc'] for n in ok])
        de = np.array([tax[n][arm]['ece'] - tax[n]['Conventional']['ece'] for n in ok])
        fam[arm] = dict(n=len(ok), d_recall=float(dr.mean()), d_brier=float(db.mean()),
                        d_auc=float(da.mean()), d_ece=float(de.mean()),
                        n_brier_down=int((db < 0).sum()), n_recall_up=int((dr > 0).sum()),
                        max_abs_brier=float(np.abs(db).max()))
    head['families'] = fam

    # ------------------------------------------------ validation-selected threshold
    r8, thr_res = [], {}
    for name in CFG:
        row = [name]
        for arm in ('Conventional', 'UA'):
            q = pooled[(name, arm)]
            ths = [youden_threshold(np.asarray(f['y_meta_train']).astype(int), np.asarray(pt).astype(float))
                   for f, pt in zip(folds, q['p_train'])]
            pred = np.zeros(78384, dtype=int)
            for f, t in zip(folds, ths):
                ix = np.asarray(f['test_index'])
                pred[ix] = (q['p'][ix] >= t).astype(int)
            y = q['y']
            tp = float(((y == 1) & (pred == 1)).sum()); fp = float(((y == 0) & (pred == 1)).sum())
            fn = float(((y == 1) & (pred == 0)).sum()); tn = float(((y == 0) & (pred == 0)).sum())
            pr = tp / (tp + fp); rc = tp / (tp + fn)
            row += [f'{np.mean(ths):.3f}', f4((tp + tn) / len(y)), f4(pr), f4(rc),
                    f4(2 * pr * rc / (pr + rc))]
            thr_res[(name, arm)] = dict(thr=float(np.mean(ths)), recall=rc, precision=pr,
                                        accuracy=(tp + tn) / len(y), f1=2 * pr * rc / (pr + rc))
        r8.append(row)
    tab8 = '\n'.join(' & '.join(r) + r' \\' for r in r8)
    head['threshold'] = {f'{k[0]}|{k[1]}': v for k, v in thr_res.items()}

    # ------------------------------------------------ computational cost
    tbm = {b: dict(oof=0., fit=0., pred=0.) for b in ('RF', 'LR', 'SVM', 'ET')}
    t_sm = 0.
    for f in fmeta:
        t_sm += f['t_smoteenn']
        for b, v in f['timing'].items():
            tbm[b]['oof'] += v['oof_seconds']; tbm[b]['fit'] += v['fit_seconds']
            tbm[b]['pred'] += v['predict_seconds']
    rows = [['SMOTE-ENN resampling', '--', f'{t_sm/5:.1f}', '--']]
    for b in ('RF', 'LR', 'SVM', 'ET'):
        rows.append([f'{b} base learner', f'{tbm[b]["oof"]/5:.1f}', f'{tbm[b]["fit"]/5:.1f}',
                     f'{tbm[b]["pred"]/5:.2f}'])
    mtc = float(np.mean([pooled[(n, 'Conventional')]['t_meta'] for n in CFG]) / 5)
    mtu = float(np.mean([pooled[(n, 'UA')]['t_meta'] for n in CFG]) / 5)
    rows.append(['Meta-learner, conventional arm', '--', f'{mtc:.2f}', r'$<$0.01'])
    rows.append(['Meta-learner, uncertainty-aware arm', '--', f'{mtu:.2f}', r'$<$0.01'])
    tab7 = '\n'.join(' & '.join(r) + r' \\' for r in rows)
    head['cost'] = dict(smoteenn=t_sm / 5, base={b: {k: v / 5 for k, v in x.items()} for b, x in tbm.items()},
                        meta_conv=mtc, meta_ua=mtu,
                        total_fold=t_sm / 5 + sum(x['oof'] + x['fit'] for x in tbm.values()) / 5)

    # ------------------------------------------------ Figure: calibration curves
    fig, axes = plt.subplots(2, 4, figsize=(16.5, 8))
    for ax, name in zip(axes.ravel(), CFG):
        for arm, lab, col, mk in [('Conventional', 'Conventional stacking', '#1f77b4', 'o'),
                                  ('UA', 'Uncertainty-aware stacking', '#d62728', 's')]:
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
    fig.tight_layout(); fig.savefig(f'{TEX}/Calibration_Curves_All_Models.png', dpi=200); plt.close(fig)

    # ------------------------------------------------ Figure: forest plot
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    yy = np.arange(len(CFG))[::-1]
    spec = [('d_recall', 'ci_recall', r'$\Delta$ Recall', 'Discrimination at threshold 0.5'),
            ('d_auc', 'ci_auc', r'$\Delta$ AUC', 'Ranking performance'),
            ('d_brier', 'ci_brier', r'$\Delta$ Brier score', 'Probabilistic calibration')]
    for ax, (dk, ck, lab, ttl) in zip(axes, spec):
        pt = np.array([D[n][dk] for n in CFG])
        lo = np.array([D[n][ck][0] for n in CFG]); hi = np.array([D[n][ck][1] for n in CFG])
        ax.errorbar(pt, yy, xerr=[pt - lo, hi - pt], fmt='o', ms=5, color='#d62728',
                    ecolor='#555555', capsize=3, lw=1.2)
        ax.axvline(0, color='k', lw=.9, ls='--')
        ax.set_yticks(yy); ax.set_yticklabels(CFG, fontsize=9)
        ax.set_xlabel(lab, fontsize=10); ax.set_title(ttl, fontsize=10.5)
        ax.grid(axis='x', alpha=.25)
        ax.ticklabel_format(axis='x', style='sci', scilimits=(-3, 3), useMathText=True)
    fig.suptitle('Uncertainty-aware $-$ conventional stacking, with 95% confidence intervals',
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(f'{TEX}/Delta_forest.png', dpi=200, bbox_inches='tight'); plt.close(fig)

    for k, v in dict(BASE=tab_base, CLASSDIST=tab_cd, T3='\n'.join(' & '.join(r) + r' \\' for r in r3),
                     T4='\n'.join(' & '.join(r) + r' \\' for r in r4),
                     T5='\n'.join(' & '.join(r) + r' \\' for r in r5),
                     T6=tab6, T7=tab7, T8=tab8).items():
        open(f'{RES}/tab_{k}.tex', 'w').write(v)
    json.dump(head, open(f'{RES}/headline.json', 'w'), indent=1, default=float)
    print('\nwrote tables + figures')


if __name__ == '__main__':
    main()
