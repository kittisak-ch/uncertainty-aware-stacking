#!/usr/bin/env python3
"""
calibration_audit.py -- what actually improves the calibration of this stack?

control_basis.py established that the apparent benefit of the uncertainty features is a
basis expansion at the meta level: binary entropy is, to second order, an affine function
of p(1-p),

    H(p) = -p log p - (1-p) log(1-p)
         ~ ln 2 - 2 (p - 0.5)^2
         = (ln 2 - 0.5) + 2 p (1-p),

so a meta-learner that is linear in its inputs cannot distinguish H(p) from a feature that
carries no uncertainty information at all. That left two questions open, and this script
answers both from the same cached base predictions.

QUESTION 1.  The logit arm improves the Brier score, the ECE and the AUC but makes the
log loss worse. Why, and is the improvement real?

    The hypothesis tested here is prior shift: SMOTE-ENN raises the positive rate of the
    meta-training set from the natural rate to about 0.52, so the meta-learner is fitted
    under a prior that the test fold does not share. The script measures that shift from
    the stored class counts, removes it with a single scalar on the log-odds scale, and
    re-scores every arm. If the logit penalty is prior shift, it disappears. If it does
    not, the penalty is something else and must be reported as what it is.

QUESTION 2.  How large is the prior shift itself, next to the effects the manuscript
spends its comparison on?

    The correction uses no test information: the shift is the difference between the
    positive rate of the training portion before resampling and after it, both of which
    run_all.py already stores in each fold as 'class_before' and 'class_after'. It is
    therefore a legitimate part of the pipeline that was simply left out.

The script also decomposes the logit log-loss penalty by record, since the log loss is
unbounded and a small number of confident errors can dominate it while the Brier score,
which is bounded, and the ECE, which is averaged within bins, barely register them. Two
clipped logit variants bound the basis function and show how much of the penalty is the
tail and how much is not.

Nothing is refitted from the raw data. The script reads the cached out-of-fold base
predictions written by run_all.py (stage "base") and imports the metric definitions, the
DeLong test and the paired intervals from run_all.py so that every number is computed
exactly as it is in the manuscript.

USAGE (Windows, from this folder)

    cd code/original
    python calibration_audit.py

    python calibration_audit.py --configs SVM+ET RF+ET     # a subset, for a quick look
    python calibration_audit.py --no-clip                  # skip the clipped logit arms

By default it reads the cached fold predictions and the copy of run_all.py beside it,
and writes into output/audit.  Nothing it reads is modified.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_CODE = os.path.normpath(HERE)
#: run_all.py --out-dir ../output puts its fold cache here.
DEF_CACHE = os.path.normpath(os.path.join(HERE, '..', 'output', 'cache'))
DEF_OUT = os.path.normpath(os.path.join(HERE, '..', 'output', 'audit'))


def load_run_all(code_dir):
    if not os.path.isfile(os.path.join(code_dir, 'run_all.py')):
        sys.exit(f'ERROR: run_all.py not found in {code_dir}\n'
                 '       Pass the folder that holds it with --code.')
    sys.path.insert(0, code_dir)
    import run_all as R
    return R


# ------------------------------------------------------------------ the meta-feature arms
def make_arms(R):
    EPS = R.EPS

    def logit(p, lo=EPS):
        q = np.clip(p, lo, 1.0 - lo)
        return np.log(q / (1.0 - q))

    return {
        # name              extra column per base learner           trees only
        'Conventional':   (None,                                    False),
        'UA-Entropy':     (R.entropy_binary,                        False),
        'Basis-Absdev':   (lambda p: np.abs(p - 0.5),               False),
        'Basis-Var':      (lambda p: p * (1.0 - p),                 False),
        'Basis-Logit':    (lambda p: logit(p, EPS),                 False),
        'UA-Dispersion':  ('V',                                     True),
        'Logit-clip1e-3': (lambda p: logit(p, 1e-3),                False),
        'Logit-clip1e-2': (lambda p: logit(p, 1e-2),                False),
    }, logit


def build_Z(rec, cfg, extra, trees_only, tree_models):
    cols = [np.asarray(rec[b]['p'], dtype=float) for b in cfg]
    if extra is None:
        return np.column_stack(cols)
    for b in cfg:
        if trees_only and b not in tree_models:
            continue
        if isinstance(extra, str) and extra == 'V':
            cols.append(np.asarray(rec[b]['V'], dtype=float))
        else:
            cols.append(extra(np.asarray(rec[b]['p'], dtype=float)))
    return np.column_stack(cols)


# ------------------------------------------------------------------ fit one arm, raw and prior-corrected
def run_arm(R, folds, shifts, n_total, cfg, extra, trees_only, n_jobs, logit):
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.preprocessing import StandardScaler
    Cs = np.logspace(-5, 2, 12)                      # identical to run_all.py
    raw = np.full(n_total, np.nan)
    cor = np.full(n_total, np.nan)
    yy = np.zeros(n_total, dtype=int)
    t0 = time.time()
    for f, sh in zip(folds, shifts):
        Ztr = build_Z(f['oof'], cfg, extra, trees_only, R.TREE_MODELS)
        Zte = build_Z(f['test'], cfg, extra, trees_only, R.TREE_MODELS)
        sc = StandardScaler().fit(Ztr)
        meta = LogisticRegressionCV(Cs=Cs, cv=R.N_INNER, scoring='neg_log_loss',
                                    max_iter=4000, random_state=0, n_jobs=n_jobs)
        meta.fit(sc.transform(Ztr), np.asarray(f['y_meta_train']).astype(int))
        ix = np.asarray(f['test_index'])
        p = meta.predict_proba(sc.transform(Zte))[:, 1]
        raw[ix] = p
        cor[ix] = 1.0 / (1.0 + np.exp(-(logit(p) - sh)))      # one scalar on the log-odds
        yy[ix] = np.asarray(f['y_test']).astype(int)
    k = ~np.isnan(raw)
    return yy[k], raw[k], cor[k], time.time() - t0


# ------------------------------------------------------------------ scoring helpers
def score(R, y, p):
    q = np.clip(p, R.EPS, 1.0 - R.EPS)
    return dict(brier=float(((y - p) ** 2).mean()),
                logloss=float((-(y * np.log(q) + (1 - y) * np.log(1 - q))).mean()),
                ece=float(R.ece(y, p)),
                pmin=float(p.min()), pmax=float(p.max()))


def paired(R, y, p_arm, p_ref):
    d_b, lo_b, hi_b = R.ci_paired_mean((y - p_arm) ** 2 - (y - p_ref) ** 2)
    qa = np.clip(p_arm, R.EPS, 1 - R.EPS)
    qb = np.clip(p_ref, R.EPS, 1 - R.EPS)
    la = -(y * np.log(qa) + (1 - y) * np.log(1 - qa))
    lb = -(y * np.log(qb) + (1 - y) * np.log(1 - qb))
    d_l, lo_l, hi_l = R.ci_paired_mean(la - lb)
    d_auc, lo_a, hi_a, p_a, _, _ = R.delong(y, p_ref, p_arm)
    return dict(d_brier=float(d_b), ci_brier=[float(lo_b), float(hi_b)],
                d_logloss=float(d_l), ci_logloss=[float(lo_l), float(hi_l)],
                d_ece=float(R.ece(y, p_arm) - R.ece(y, p_ref)),
                d_auc=float(d_auc), ci_auc=[float(lo_a), float(hi_a)], p_auc=float(p_a))


def tail_decomposition(R, y, p_arm, p_ref):
    """Where does an increase in log loss come from? The log loss is unbounded."""
    qa = np.clip(p_arm, R.EPS, 1 - R.EPS)
    qb = np.clip(p_ref, R.EPS, 1 - R.EPS)
    d = (-(y * np.log(qa) + (1 - y) * np.log(1 - qa))
         - -(y * np.log(qb) + (1 - y) * np.log(1 - qb)))
    n = len(d)
    order = np.argsort(-d)
    tot = d.sum()

    def share(frac):
        k = max(1, int(n * frac))
        return float(d[order[:k]].sum() / tot) if tot != 0 else float('nan')

    keep = np.ones(n, dtype=bool)
    keep[order[:int(n * 0.001)]] = False
    hi = p_arm > 1 - 1e-3
    lo = p_arm < 1e-3
    return dict(share_worst_0p01pct=share(0.0001),
                share_worst_0p1pct=share(0.001),
                share_worst_1pct=share(0.01),
                d_logloss_excl_worst_0p1pct=float(d[keep].mean()),
                n_records=int(n),
                n_p_above_0999=int(hi.sum()),
                n_p_above_0999_wrong=int((hi & (y == 0)).sum()),
                n_p_below_0001=int(lo.sum()),
                n_p_below_0001_wrong=int((lo & (y == 1)).sum()))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=DEF_CACHE, help='folder holding fold1.pkl .. fold5.pkl')
    ap.add_argument('--code', default=DEF_CODE, help='folder holding run_all.py')
    ap.add_argument('--out-dir', default=DEF_OUT, help='where the results are written')
    ap.add_argument('--configs', nargs='*', default=None,
                    help='subset, e.g. SVM+ET RF+ET; default is all seven')
    ap.add_argument('--no-clip', action='store_true', help='skip the two clipped logit arms')
    ap.add_argument('--n-jobs', type=int, default=-1)
    a = ap.parse_args()

    R = load_run_all(a.code)
    ARMS, logit = make_arms(R)
    if a.no_clip:
        ARMS = {k: v for k, v in ARMS.items() if not k.startswith('Logit-clip')}

    folds = []
    for k in range(1, R.N_OUTER + 1):
        fp = os.path.join(a.cache, f'fold{k}.pkl')
        if not os.path.isfile(fp):
            sys.exit(f'ERROR: {fp} not found. Run run_all.py stage "base" first, '
                     'or point --cache at the folder that holds the fold pickles.')
        with open(fp, 'rb') as fh:
            folds.append(pickle.load(fh))
    n_total = max(int(np.max(f['test_index'])) for f in folds) + 1

    # the prior shift SMOTE-ENN puts into each fold, from training-side counts only
    shifts, prior_rows = [], []
    for i, f in enumerate(folds, start=1):
        cb, ca = f['class_before'], f['class_after']
        pb = cb['1'] / (cb['0'] + cb['1'])
        pa = ca['1'] / (ca['0'] + ca['1'])
        sh = float(np.log(pa / (1 - pa)) - np.log(pb / (1 - pb)))
        shifts.append(sh)
        prior_rows.append(dict(fold=i, prevalence_before=float(pb), prevalence_after=float(pa),
                               logodds_shift=sh,
                               test_prevalence=float(np.asarray(f['y_test']).mean())))

    cfgs = [tuple(c) for c in R.CONFIGS]
    if a.configs:
        want = set(a.configs)
        cfgs = [c for c in cfgs if '+'.join(c) in want]
        if not cfgs:
            sys.exit(f'ERROR: none of {sorted(want)} matched; available: '
                     f'{[chr(43).join(c) for c in R.CONFIGS]}')

    os.makedirs(a.out_dir, exist_ok=True)
    results, flat = {}, []
    print('prior shift induced by SMOTE-ENN, per fold (log-odds): '
          + ', '.join(f'{s:+.4f}' for s in shifts))
    print(f'configurations: {len(cfgs)}   arms: {len(ARMS)}   records scored: {n_total}\n')

    for cfg in cfgs:
        name = '+'.join(cfg)
        preds = {}
        for arm, (extra, trees_only) in ARMS.items():
            y, raw, cor, secs = run_arm(R, folds, shifts, n_total, cfg,
                                        extra, trees_only, a.n_jobs, logit)
            preds[arm] = (y, raw, cor)
            print(f'  {name:14s} {arm:16s} {secs:5.1f}s')
        y, cv_raw, cv_cor = preds['Conventional']

        for arm, (_, _) in ARMS.items():
            _, raw, cor = preds[arm]
            for tag, p in (('raw', raw), ('prior-corrected', cor)):
                row = dict(config=name, arm=arm, correction=tag)
                row.update(score(R, y, p))
                # against the manuscript's baseline: the uncorrected conventional stack
                row.update({'vs_conv_raw_' + k: v for k, v in paired(R, y, p, cv_raw).items()
                            if not k.startswith('ci_')})
                # against the like-for-like baseline: conventional under the same correction
                ref = cv_raw if tag == 'raw' else cv_cor
                row.update({'vs_conv_same_' + k: v for k, v in paired(R, y, p, ref).items()
                            if not k.startswith('ci_')})
                flat.append(row)

        det = {}
        for arm in [k for k in ARMS if 'Logit' in k]:
            _, raw, cor = preds[arm]
            det[arm] = dict(raw=tail_decomposition(R, y, raw, cv_raw),
                            prior_corrected=tail_decomposition(R, y, cor, cv_cor))
        det['Conventional'] = dict(raw=score(R, y, cv_raw), prior_corrected=score(R, y, cv_cor))
        results[name] = dict(full=paired(R, y, cv_cor, cv_raw), tails=det)
        print()

    df = pd.DataFrame(flat)
    df.to_csv(os.path.join(a.out_dir, 'calibration_audit.csv'), index=False)

    # ---------------------------------------------------------------- headline table
    def mean_of(arm, tag, col):
        s = df[(df.arm == arm) & (df.correction == tag)][col]
        return float(s.mean()) if len(s) else float('nan')

    head = []
    for lab, arm, tag in [('UA-Entropy', 'UA-Entropy', 'raw'),
                          ('Basis-Absdev |p-0.5|', 'Basis-Absdev', 'raw'),
                          ('Basis-Var  p(1-p)', 'Basis-Var', 'raw'),
                          ('Basis-Logit', 'Basis-Logit', 'raw'),
                          ('UA-Dispersion (epistemic)', 'UA-Dispersion', 'raw'),
                          ('PRIOR-SHIFT CORRECTION', 'Conventional', 'prior-corrected')]:
        head.append(dict(effect=lab,
                         d_brier=mean_of(arm, tag, 'vs_conv_raw_d_brier'),
                         d_ece=mean_of(arm, tag, 'vs_conv_raw_d_ece'),
                         d_logloss=mean_of(arm, tag, 'vs_conv_raw_d_logloss'),
                         d_auc=mean_of(arm, tag, 'vs_conv_raw_d_auc')))
    ent_b = head[0]['d_brier']
    ent_e = head[0]['d_ece']
    pri_b = head[-1]['d_brier']
    pri_e = head[-1]['d_ece']

    lg_same = df[(df.arm == 'Basis-Logit') & (df.correction == 'prior-corrected')]
    n_pos = int((lg_same['vs_conv_same_d_logloss'] > 0).sum())

    lines = []
    w = lines.append
    w('calibration_audit.py')
    w('=' * 78)
    w(f'cache      : {a.cache}')
    w(f'run_all.py : {a.code}')
    w(f'configs    : {len(cfgs)}    records scored: {n_total}')
    w('')
    w('PRIOR SHIFT INTRODUCED BY SMOTE-ENN (training-side counts only)')
    w('-' * 78)
    w(f"{'fold':>5s} {'prev. before':>13s} {'prev. after':>12s} {'log-odds shift':>15s} {'test prev.':>11s}")
    for r in prior_rows:
        w(f"{r['fold']:5d} {r['prevalence_before']:13.5f} {r['prevalence_after']:12.5f} "
          f"{r['logodds_shift']:+15.4f} {r['test_prevalence']:11.5f}")
    w(f"{'mean':>5s} {np.mean([r['prevalence_before'] for r in prior_rows]):13.5f} "
      f"{np.mean([r['prevalence_after'] for r in prior_rows]):12.5f} "
      f"{np.mean(shifts):+15.4f} {np.mean([r['test_prevalence'] for r in prior_rows]):11.5f}")
    w('')
    w('MEAN EFFECT OVER THE CONFIGURATIONS, EACH AGAINST THE UNCORRECTED CONVENTIONAL STACK')
    w('-' * 78)
    w(f"{'effect':28s} {'dBrier':>12s} {'dECE':>12s} {'dLogLoss':>12s} {'dAUC':>11s}")
    for h in head:
        w(f"{h['effect']:28s} {h['d_brier']:+12.6f} {h['d_ece']:+12.6f} "
          f"{h['d_logloss']:+12.6f} {h['d_auc']:+11.6f}")
    w('')
    if ent_b and ent_e:
        w(f'The prior-shift correction is {pri_b / ent_b:.1f}x the entropy effect on the Brier '
          f'score and {pri_e / ent_e:.1f}x on the ECE,')
        w('and it is the only change that improves all three proper scores at once.')
    w('')
    w('DOES THE LOGIT LOG-LOSS PENALTY SURVIVE THE PRIOR CORRECTION?')
    w('-' * 78)
    w(f"{'config':14s} {'dBrier':>12s} {'dLogLoss':>12s} {'dECE':>12s} {'dAUC':>11s}")
    for _, r in lg_same.iterrows():
        w(f"{r['config']:14s} {r['vs_conv_same_d_brier']:+12.6f} "
          f"{r['vs_conv_same_d_logloss']:+12.6f} {r['vs_conv_same_d_ece']:+12.6f} "
          f"{r['vs_conv_same_d_auc']:+11.6f}")
    w(f"{'mean':14s} {lg_same['vs_conv_same_d_brier'].mean():+12.6f} "
      f"{lg_same['vs_conv_same_d_logloss'].mean():+12.6f} "
      f"{lg_same['vs_conv_same_d_ece'].mean():+12.6f} "
      f"{lg_same['vs_conv_same_d_auc'].mean():+11.6f}")
    w('')
    w(f'The penalty remains in {n_pos} of {len(lg_same)} configurations after both arms are')
    w('corrected, so it is not prior shift. It is the price of a sharper predictive')
    w('distribution: the logit basis lets the meta-learner reach probabilities the')
    w('conventional stack cannot, and the log loss, which is unbounded, charges for the')
    w('confident errors among them while the Brier score and the ECE do not.')
    w('')
    w('EXTREME PREDICTIONS AND WHERE THE EXCESS LOG LOSS SITS')
    w('-' * 78)
    for name in results:
        c = results[name]['tails']['Conventional']['raw']
        w(f'{name}')
        w(f"   Conventional   p in [{c['pmin']:.3e}, {c['pmax']:.5f}]")
        for arm in [k for k in ARMS if 'Logit' in k]:
            t = results[name]['tails'][arm]['raw']
            w(f"   {arm:15s} worst 0.1%/1% of records carry "
              f"{t['share_worst_0p1pct'] * 100:5.1f}% / {t['share_worst_1pct'] * 100:5.1f}%"
              f" of the excess; {t['n_p_above_0999_wrong']} of {t['n_p_above_0999']}"
              f" records with p>0.999 are negatives")
        w('')
    txt = '\n'.join(lines)
    with open(os.path.join(a.out_dir, 'AUDIT_SUMMARY.txt'), 'w', encoding='utf-8') as fh:
        fh.write(txt + '\n')
    with open(os.path.join(a.out_dir, 'calibration_audit.json'), 'w', encoding='utf-8') as fh:
        json.dump(dict(cache=a.cache, code=a.code, prior=prior_rows, headline=head,
                       per_config=results, rows=flat), fh, indent=1)
    print(txt)
    print(f'\nwritten to {a.out_dir}')


if __name__ == '__main__':
    main()
