#!/usr/bin/env python3
"""
control_basis.py -- the control experiment for the entropy effect.

The ablation in the manuscript shows that the whole of the calibration benefit of
uncertainty-aware stacking comes from the entropy features and none of it from the
ensemble-dispersion features. The manuscript asserts the reason: binary entropy

    H(p) = -p log p - (1-p) log(1-p)

is a deterministic, symmetric, concave function of the predicted probability, so
supplying it to a meta-learner that is linear in its inputs is a change of basis
rather than a transfer of information from the base learners.

This script tests that assertion directly. It gives the meta-learner plain nonlinear
functions of p and NO uncertainty estimate of any kind, and asks whether the entropy
effect reappears.

    Conventional    p_1 ... p_K                        baseline
    UA-Entropy      p_1 ... p_K , H(p_1) ... H(p_K)    the effect to be explained
    Basis-Absdev    p_1 ... p_K , |p_i - 0.5|          symmetric, piecewise linear
    Basis-Var       p_1 ... p_K , p_i(1 - p_i)         symmetric, quadratic
    Basis-Logit     p_1 ... p_K , logit(p_i)           monotone: the negative control
    UA-Dispersion   p_1 ... p_K , Var_i over trees     reference, tree learners only

Every arm except UA-Dispersion adds exactly one column per base learner, so each is
matched to UA-Entropy in dimension and the comparison is not confounded by the number
of free parameters.

Reading the result:

    If the Basis arms reproduce the entropy effect, the mechanism is confirmed. The
    benefit is a basis expansion at the meta level and is obtainable with no
    uncertainty estimate at all.

    If they do not, entropy carries something a plain nonlinear function of p does
    not, and the original framework is partly vindicated.

Both outcomes are informative, which is why this is worth running before anything else.

Nothing is recomputed. The script reads the cached out-of-fold base predictions written
by run_all.py (stage "base"), so the expensive part, the SVM, is not refitted. It writes
only into its own output folder and does not touch run_all.py, the cache, or the
manuscript.

    cd code/original
    python control_basis.py

    python control_basis.py --cache ../output/cache --out-dir ../output/control
    python control_basis.py --configs SVM+ET RF+ET        # a subset, for a quick look

Requires run_all.py in the same folder: the metric definitions, the DeLong test and the
paired intervals are imported from it so that every number is computed exactly as it is
in the manuscript.
"""

import argparse
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegressionCV
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from run_all import (CONFIGS, EPS, N_INNER, N_OUTER, SELECTED, THRESHOLD,
                         TREE_MODELS, all_metrics, boot_ci, ci_paired_mean,
                         delong, ece, entropy_binary)
except ImportError as exc:                                       # pragma: no cover
    sys.exit(f'ERROR: could not import run_all.py from {HERE}\n        {exc}\n'
             '        Keep control_basis.py in the same folder as run_all.py.')

Cs_GRID = np.logspace(-5, 2, 12)        # identical to the meta-learner of run_all.py


# --------------------------------------------------------------- the extra columns
def t_entropy(p):
    return entropy_binary(p)


def t_absdev(p):
    return np.abs(p - 0.5)


def t_var(p):
    return p * (1.0 - p)


def t_logit(p):
    q = np.clip(p, EPS, 1 - EPS)
    return np.log(q / (1.0 - q))


# Each entry builds the meta-feature matrix for one arm from the stored base output.
# 'p' and 'V' are read from the cache; the rest are functions of the stored 'p'.
ARMS = {
    'Conventional':  dict(extra=None,      trees_only=False,
                          note='predicted probabilities only'),
    'UA-Entropy':    dict(extra=t_entropy, trees_only=False,
                          note='+ binary entropy of p'),
    'Basis-Absdev':  dict(extra=t_absdev,  trees_only=False,
                          note='+ |p - 0.5|, no uncertainty estimate'),
    'Basis-Var':     dict(extra=t_var,     trees_only=False,
                          note='+ p(1 - p), no uncertainty estimate'),
    'Basis-Logit':   dict(extra=t_logit,   trees_only=False,
                          note='+ logit(p), monotone negative control'),
    'UA-Dispersion': dict(extra='V',       trees_only=True,
                          note='+ across-tree variance (reference, tree learners only)'),
}
BASIS_ARMS = ('Basis-Absdev', 'Basis-Var', 'Basis-Logit')
ORDER = list(ARMS)


def build_Z(rec, cfg, arm):
    """Meta-feature matrix for one arm, from one fold's stored base output."""
    spec = ARMS[arm]
    cols, names = [], []
    for b in cfg:
        cols.append(np.asarray(rec[b]['p'], dtype=float))
        names.append(f'{b}_p')
    if spec['extra'] is None:
        return np.column_stack(cols), names
    for b in cfg:
        if spec['trees_only'] and b not in TREE_MODELS:
            continue
        if spec['extra'] == 'V':
            cols.append(np.asarray(rec[b]['V'], dtype=float))
            names.append(f'{b}_V')
        else:
            cols.append(spec['extra'](np.asarray(rec[b]['p'], dtype=float)))
            names.append(f'{b}_{arm.split("-")[-1].lower()}')
    return np.column_stack(cols), names


# --------------------------------------------------------------- how close is H to a low-order function of p?
def entropy_diagnostics(folds, cfg):
    """Regress H(p) on simple functions of p. A high R^2 is the point of the paper."""
    out = {}
    for b in cfg:
        p = np.concatenate([np.asarray(f['oof'][b]['p'], float) for f in folds])
        h = entropy_binary(p)
        def r2(X):
            X = np.column_stack([np.ones(len(p))] + X)
            beta, *_ = np.linalg.lstsq(X, h, rcond=None)
            resid = h - X @ beta
            return float(1.0 - resid.var() / h.var())
        out[b] = dict(n=int(len(p)),
                      corr_absdev=float(np.corrcoef(h, t_absdev(p))[0, 1]),
                      r2_quadratic=r2([p, p ** 2]),
                      r2_absdev=r2([t_absdev(p)]),
                      r2_var=r2([t_var(p)]))
    return out


# --------------------------------------------------------------- fit one arm
def run_arm(folds, cfg, arm, n_total, n_jobs):
    pr = np.full(n_total, np.nan)
    yy = np.zeros(n_total, dtype=int)
    names, t0 = None, time.time()
    for f in folds:
        Ztr, names = build_Z(f['oof'], cfg, arm)
        Zte, _ = build_Z(f['test'], cfg, arm)
        sc = StandardScaler().fit(Ztr)
        meta = LogisticRegressionCV(Cs=Cs_GRID, cv=N_INNER, scoring='neg_log_loss',
                                    max_iter=4000, random_state=0, n_jobs=n_jobs)
        meta.fit(sc.transform(Ztr), np.asarray(f['y_meta_train']).astype(int))
        ix = np.asarray(f['test_index'])
        pr[ix] = meta.predict_proba(sc.transform(Zte))[:, 1]
        yy[ix] = np.asarray(f['y_test']).astype(int)
    keep = ~np.isnan(pr)
    return yy[keep], pr[keep], names, time.time() - t0


# --------------------------------------------------------------- paired contrast vs the baseline
def contrast(y, p_base, p_arm, with_bootstrap):
    """Everything is paired at the record level, as in Section 3.9 of the manuscript."""
    d_br, lo_br, hi_br = ci_paired_mean((y - p_arm) ** 2 - (y - p_base) ** 2)
    q_a = np.clip(p_arm, EPS, 1 - EPS)
    q_b = np.clip(p_base, EPS, 1 - EPS)
    ll_a = -(y * np.log(q_a) + (1 - y) * np.log(1 - q_a))
    ll_b = -(y * np.log(q_b) + (1 - y) * np.log(1 - q_b))
    d_ll, lo_ll, hi_ll = ci_paired_mean(ll_a - ll_b)
    d_auc, lo_auc, hi_auc, p_auc, _, _ = delong(y, p_base, p_arm)
    out = dict(d_brier=d_br, ci_brier=[lo_br, hi_br],
               d_logloss=d_ll, ci_logloss=[lo_ll, hi_ll],
               d_auc=d_auc, ci_auc=[lo_auc, hi_auc], p_auc=p_auc,
               d_ece=float(ece(y, p_arm) - ece(y, p_base)))
    if with_bootstrap:
        bb = boot_ci(y, p_base, p_arm)
        out['ci_ece_boot'] = list(bb['ece'])
        out['ci_f1_boot'] = list(bb['f1'])
    return out


# --------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--cache', default=None,
                    help='folder holding fold1.pkl .. fold5.pkl (default: ../output/cache)')
    ap.add_argument('--out-dir', default=None,
                    help='where to write the results (default: ../output/control)')
    ap.add_argument('--configs', nargs='*', default=None,
                    help='base-learner configurations to run, e.g. SVM+ET RF+ET (default: all seven)')
    ap.add_argument('--arms', nargs='*', default=None,
                    help=f'arms to run (default: {" ".join(ORDER)})')
    ap.add_argument('--n-jobs', type=int, default=1,
                    help='threads for the meta-learner cross-validation (default 1, reproducible)')
    ap.add_argument('--bootstrap', action='store_true',
                    help='also compute paired bootstrap intervals for ECE and F1 (slower)')
    args = ap.parse_args()

    cache = args.cache or os.path.join(HERE, '..', 'output', 'cache')
    out_dir = args.out_dir or os.path.join(HERE, '..', 'output', 'control')
    cache = os.path.abspath(cache)
    out_dir = os.path.abspath(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    # ---- load the cached base predictions ----
    folds = []
    for k in range(1, N_OUTER + 1):
        f = os.path.join(cache, f'fold{k}.pkl')
        if not os.path.exists(f):
            sys.exit(f'ERROR: {f} is missing.\n'
                     '       This script reads the cache written by run_all.py stage "base".\n'
                     '       Point --cache at the folder that holds fold1.pkl .. fold5.pkl.')
        folds.append(pickle.load(open(f, 'rb')))
    n_total = int(max(np.asarray(f['test_index']).max() for f in folds)) + 1
    print(f'cache   : {cache}')
    print(f'output  : {out_dir}')
    print(f'folds   : {len(folds)}   records pooled: {n_total:,}')

    cfg_list = CONFIGS
    if args.configs:
        want = {c.replace(' ', '') for c in args.configs}
        cfg_list = [c for c in CONFIGS if '+'.join(c) in want]
        if not cfg_list:
            sys.exit(f'ERROR: no configuration matched {args.configs}.\n'
                     '       Available: ' + ', '.join('+'.join(c) for c in CONFIGS))
    arm_list = args.arms or ORDER
    bad = [a for a in arm_list if a not in ARMS]
    if bad:
        sys.exit(f'ERROR: unknown arm(s) {bad}. Available: ' + ', '.join(ORDER))
    if 'Conventional' not in arm_list:
        arm_list = ['Conventional'] + list(arm_list)
    print(f'configs : {len(cfg_list)}   arms: {len(arm_list)}\n')

    # ---- how close is entropy to a low-order function of p? ----
    diag = entropy_diagnostics(folds, sorted({b for c in cfg_list for b in c}))
    print('Is H(p) a deterministic low-order function of p?')
    print(f'  {"learner":<8}{"corr(H,|p-.5|)":>16}{"R2 on 1,p,p2":>15}{"R2 on |p-.5|":>15}')
    for b, d in diag.items():
        print(f'  {b:<8}{d["corr_absdev"]:>16.4f}{d["r2_quadratic"]:>15.4f}{d["r2_absdev"]:>15.4f}')
    print()

    # ---- run every arm ----
    results, rows = {}, []
    for cfg in cfg_list:
        name = '+'.join(cfg)
        print(f'{name}')
        store = {}
        for arm in arm_list:
            if ARMS[arm]['trees_only'] and not any(b in TREE_MODELS for b in cfg):
                print(f'  {arm:<15} skipped, no tree learner in this configuration')
                continue
            y, p, cols, secs = run_arm(folds, cfg, arm, n_total, args.n_jobs)
            m = all_metrics(y, p)
            store[arm] = dict(y=y, p=p)
            results[(name, arm)] = dict(metrics=m, columns=cols, seconds=secs)
            print(f'  {arm:<15} {len(cols)} cols  recall {m["recall"]:.4f}  '
                  f'AUC {m["auc"]:.4f}  Brier {m["brier"]:.6f}  '
                  f'ECE {m["ece"]:.6f}  logloss {m["logloss"]:.6f}  [{secs:.0f}s]',
                  flush=True)

        base = store['Conventional']
        for arm in arm_list:
            if arm == 'Conventional' or arm not in store:
                continue
            c = contrast(base['y'], base['p'], store[arm]['p'], args.bootstrap)
            results[(name, arm)]['vs_conventional'] = c
            rows.append(dict(config=name, arm=arm, n_columns=len(results[(name, arm)]['columns']),
                             **{k: v for k, v in results[(name, arm)]['metrics'].items()},
                             d_brier=c['d_brier'], brier_lo=c['ci_brier'][0], brier_hi=c['ci_brier'][1],
                             d_ece=c['d_ece'],
                             d_logloss=c['d_logloss'], logloss_lo=c['ci_logloss'][0],
                             logloss_hi=c['ci_logloss'][1],
                             d_auc=c['d_auc'], auc_p=c['p_auc']))
        print()

    # ---- the question the script exists to answer ----
    df = pd.DataFrame(rows)
    verdict = {}
    if not df.empty and 'UA-Entropy' in set(df['arm']):
        ent = df[df['arm'] == 'UA-Entropy'].set_index('config')['d_brier']
        for arm in BASIS_ARMS:
            sub = df[df['arm'] == arm]
            if sub.empty:
                continue
            bas = sub.set_index('config')['d_brier']
            common = ent.index.intersection(bas.index)
            if not len(common):
                continue
            e, b = ent.loc[common], bas.loc[common]
            ratio = float(b.mean() / e.mean()) if e.mean() != 0 else float('nan')
            if not np.isfinite(ratio):
                call = 'no entropy effect to compare against'
            elif ratio > 1.25:
                call = 'EXCEEDS the entropy effect'
            elif ratio >= 0.60:
                call = 'reproduces the entropy effect'
            elif ratio > 0.0:
                call = 'reproduces it only in part'
            else:
                call = 'does NOT reproduce it'
            ea = df[df['arm'] == 'UA-Entropy'].set_index('config')['d_auc'].loc[common]
            ba = sub.set_index('config')['d_auc'].loc[common]
            ee = df[df['arm'] == 'UA-Entropy'].set_index('config')['d_ece'].loc[common]
            be = sub.set_index('config')['d_ece'].loc[common]
            el = df[df['arm'] == 'UA-Entropy'].set_index('config')['d_logloss'].loc[common]
            bl = sub.set_index('config')['d_logloss'].loc[common]
            verdict[arm] = dict(
                n_configs=int(len(common)),
                mean_d_brier_entropy=float(e.mean()),
                mean_d_brier_basis=float(b.mean()),
                ratio_to_entropy=ratio,
                call=call,
                n_configs_basis_improves=int((b < 0).sum()),
                max_abs_gap=float((b - e).abs().max()),
                mean_d_ece_entropy=float(ee.mean()), mean_d_ece_basis=float(be.mean()),
                mean_d_auc_entropy=float(ea.mean()), mean_d_auc_basis=float(ba.mean()),
                mean_d_logloss_entropy=float(el.mean()), mean_d_logloss_basis=float(bl.mean()))

    # ---- write it all out ----
    jpath = os.path.join(out_dir, 'control_basis.json')
    with open(jpath, 'w') as fh:
        json.dump(dict(cache=cache, configs=['+'.join(c) for c in cfg_list], arms=arm_list,
                       entropy_diagnostics=diag, verdict=verdict,
                       results={f'{k[0]}|{k[1]}': {kk: vv for kk, vv in v.items()
                                                   if kk != 'columns'} | {'columns': v['columns']}
                                for k, v in results.items()}), fh, indent=1)
    cpath = os.path.join(out_dir, 'control_basis.csv')
    df.to_csv(cpath, index=False)

    lines = []
    w = lines.append
    w('CONTROL EXPERIMENT: is the entropy effect a basis expansion in p?')
    w('=' * 72)
    w('')
    w('Question. The manuscript reports that the calibration benefit of')
    w('uncertainty-aware stacking comes entirely from the entropy features and')
    w('not from the ensemble-dispersion features, and explains this by saying that')
    w('entropy is a deterministic function of the predicted probability. This run')
    w('tests that explanation by giving the meta-learner plain nonlinear functions')
    w('of p and no uncertainty estimate of any kind.')
    w('')
    w('Step 1. How close is H(p) to a low-order function of p?')
    for b, d in diag.items():
        w(f'  {b:<6} corr(H, |p-0.5|) = {d["corr_absdev"]:+.4f}   '
          f'R2 of H on (1, p, p^2) = {d["r2_quadratic"]:.4f}   '
          f'R2 of H on |p-0.5| = {d["r2_absdev"]:.4f}')
    w('')
    w('Step 2. Does a plain basis in p reproduce the entropy effect on the Brier score?')
    w('  (negative delta = better than the probability-only baseline)')
    w('')
    if verdict:
        for arm, v in verdict.items():
            w(f'  {arm}:  {v["call"]}')
            w(f'     mean delta Brier    UA-Entropy {v["mean_d_brier_entropy"]:+.6f}   '
              f'this arm {v["mean_d_brier_basis"]:+.6f}   '
              f'ratio {v["ratio_to_entropy"]:.2f}x')
            w(f'     mean delta ECE      UA-Entropy {v["mean_d_ece_entropy"]:+.6f}   '
              f'this arm {v["mean_d_ece_basis"]:+.6f}')
            w(f'     mean delta AUC      UA-Entropy {v["mean_d_auc_entropy"]:+.6f}   '
              f'this arm {v["mean_d_auc_basis"]:+.6f}')
            w(f'     mean delta log loss UA-Entropy {v["mean_d_logloss_entropy"]:+.6f}   '
              f'this arm {v["mean_d_logloss_basis"]:+.6f}')
            w(f'     improves the Brier score in {v["n_configs_basis_improves"]} of '
              f'{v["n_configs"]} configurations')
            w('')
        w('How to read this.')
        w('  Basis-Absdev and Basis-Var are symmetric functions of p that peak at p = 0.5,')
        w('  like entropy. Basis-Logit is monotone and is the negative control.')
        w('')
        w('  If the symmetric arms recover most of the entropy effect, the benefit is a')
        w('  change of basis at the meta level and needs no uncertainty estimate. The')
        w('  framework then has no informational content beyond the predicted probability.')
        w('')
        w('  If they do not, entropy carries something a plain function of p does not,')
        w('  and the original claim survives in a weaker but real form.')
    else:
        w('  UA-Entropy was not run, so there is nothing to compare against.')
    w('')
    w('Full numbers: control_basis.csv and control_basis.json in this folder.')
    spath = os.path.join(out_dir, 'CONTROL_SUMMARY.txt')
    open(spath, 'w').write('\n'.join(lines) + '\n')

    print('=' * 72)
    print('\n'.join(lines[-0:]) if False else '\n'.join(lines[8:]))
    print('=' * 72)
    print(f'wrote {jpath}')
    print(f'wrote {cpath}')
    print(f'wrote {spath}')


if __name__ == '__main__':
    main()
