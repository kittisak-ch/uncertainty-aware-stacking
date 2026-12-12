#!/usr/bin/env python3
"""
make_control_figure.py -- the figure for the basis control of Section 4.5.

Each point is one base-learner configuration. The horizontal axis is the change in
Brier score produced by adding the entropy features; the vertical axis is the change
produced by adding one of the control features instead. A point on the dashed
diagonal means the control did exactly what entropy did. A point on the dotted
horizontal means the feature did nothing.

Everything plotted, including the correlations printed in the legend, is computed
from the audit output, so the figure cannot drift from Table 10.

It reads the output of ../original/calibration_audit.py.

    cd code/figures
    python make_control_figure.py

Writes Basis_control_scatter.png beside this script. Override the input and
output with --csv and --out.
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
#: Where ../original/calibration_audit.py writes its table by default.
DEF_CSV = os.path.normpath(os.path.join(HERE, '..', 'output', 'audit',
                                        'calibration_audit.csv'))
DEF_OUT = os.path.join(HERE, 'Basis_control_scatter.png')

ORDER = ['LR+ET', 'RF+ET', 'SVM+ET', 'RF+LR+ET',
         'RF+SVM+ET', 'LR+SVM+ET', 'RF+LR+SVM+ET']

# Okabe-Ito hues: colourblind-safe, and each series also carries its own marker
# shape so the figure survives greyscale printing.
SERIES = [
    ('Basis-Var',     r'$\hat{p}(1-\hat{p})$',      '#0072B2', 'o', 'full'),
    ('Basis-Absdev',  r'$|\hat{p}-0.5|$',           '#D55E00', 's', 'none'),
    ('UA-Dispersion', 'across-tree variance',       '#009E73', '^', 'full'),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--csv', default=DEF_CSV)
    ap.add_argument('--out', default=DEF_OUT)
    ap.add_argument('--dpi', type=int, default=600)
    a = ap.parse_args()

    if not os.path.isfile(a.csv):
        sys.exit(f'ERROR: {a.csv} not found.\n'
                 '       Run calibration_audit.py first, or pass --csv.')

    d = pd.read_csv(a.csv)
    raw = d[d.correction == 'raw']
    piv = raw.pivot_table(index='config', columns='arm',
                          values='vs_conv_raw_d_brier').loc[ORDER]
    missing = [s for s, _, _, _, _ in SERIES if s not in piv.columns]
    if missing:
        sys.exit(f'ERROR: arms {missing} are not in {a.csv}. '
                 'Re-run calibration_audit.py with every arm enabled.')

    x = piv['UA-Entropy'].to_numpy() * 1e3          # per mille, so the axes read cleanly
    lo = min(x.min(), min(piv[s].min() * 1e3 for s, _, _, _, _ in SERIES))
    hi = max(x.max(), max(piv[s].max() * 1e3 for s, _, _, _, _ in SERIES))
    pad = 0.08 * (hi - lo)
    lim = (lo - pad, hi + pad)

    fig, ax = plt.subplots(figsize=(6.0, 6.2))

    ax.plot(lim, lim, ls='--', lw=1.1, color='#9a9a9a', zorder=1)
    ax.axhline(0.0, ls=':', lw=1.1, color='#9a9a9a', zorder=1)

    for name, sym, colour, marker, fill in SERIES:
        y = piv[name].to_numpy() * 1e3
        r = float(np.corrcoef(x, y)[0, 1])
        ax.plot(x, y, marker, markersize=7.5, linestyle='none',
                color=colour, markerfacecolor=(colour if fill == 'full' else 'none'),
                markeredgecolor=colour, markeredgewidth=1.6,
                label=f'{name},  {sym}      $r = {r:.3f}$', zorder=3)

    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    ax.set_aspect('equal', adjustable='box')

    # reference-line labels, placed where no point falls
    mid = lim[0] + 0.34 * (lim[1] - lim[0])
    ax.annotate('does what entropy does', xy=(mid, mid),
                xytext=(10, -12), textcoords='offset points',
                fontsize=8.5, color='#6b6b6b', rotation=45,
                rotation_mode='anchor', ha='left', va='top')
    ax.annotate('does nothing', xy=(lim[0], 0.0), xytext=(5, 5),
                textcoords='offset points', fontsize=8.5,
                color='#6b6b6b', ha='left', va='bottom')

    ax.set_xlabel(r'$\Delta$ Brier from adding entropy $H(\hat{p})$   ($\times 10^{-3}$)')
    ax.set_ylabel(r'$\Delta$ Brier from adding the control feature   ($\times 10^{-3}$)')
    ax.grid(True, lw=0.5, color='#e3e3e3', zorder=0)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color('#8a8a8a')
    ax.tick_params(colors='#4a4a4a', labelsize=9)

    # legend below the axes so it cannot cover any point
    leg = ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.13),
                    frameon=False, fontsize=9, ncol=1,
                    handletextpad=0.6, labelspacing=0.5)
    for s in leg.get_texts():
        s.set_color('#333333')

    fig.tight_layout()
    fig.savefig(a.out, dpi=a.dpi, bbox_inches='tight', facecolor='white')
    print(f'wrote {a.out}  ({a.dpi} dpi)')
    print('correlations with the entropy arm, computed from the data:')
    for name, _, _, _, _ in SERIES:
        print(f'   {name:15s} r = {np.corrcoef(x, piv[name].to_numpy())[0,1]:+.4f}'
              f'   mean dBrier = {piv[name].mean():+.6f}')


if __name__ == '__main__':
    main()
