#!/usr/bin/env python3
"""
make_pipeline_figure.py -- draw Figure 3 of the manuscript.

Figure 3 is a schematic of the modeling pipeline for one outer fold. It contains
no results, only the structure of the procedure, so it is drawn rather than
computed. The one number on it is the size of the modeling dataset, which the
script reads from the CSV when it can find it.

    python make_pipeline_figure.py                      # writes into this folder
    python make_pipeline_figure.py --out ../Figure3.png
    python make_pipeline_figure.py --n-records 78384    # skip reading the CSV

Requires matplotlib only.
"""

import argparse, glob, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

MODEL_CSV = ('Partition class 0 Five_5 cluster on cleaned_data_afterDuplicate_'
             'tranform_dummies_numerical_STD_drop_Outlier.csv')

C_TRAIN, C_TEST, C_STEP, C_META, C_EDGE = '#d6e9f8', '#fde2e0', '#fdf3e0', '#e6e0f5', '#2b2b2b'


def count_records(explicit):
    """Return the number of records in the modeling dataset."""
    if explicit:
        return explicit, 'given on the command line'
    here = os.path.dirname(os.path.abspath(__file__))
    roots = [here] + [os.path.abspath(os.path.join(here, *['..'] * k)) for k in (1, 2, 3)]
    for root in roots:
        for dirpath, dirs, files in os.walk(root):
            dirs[:] = [d for d in dirs if not d.startswith(('.', '@', '#'))]
            if MODEL_CSV in files:
                path = os.path.join(dirpath, MODEL_CSV)
                with open(path, 'r', encoding='utf-8', errors='ignore') as fh:
                    n = sum(1 for _ in fh) - 1          # minus the header
                return n, path
    return 78384, 'not found, using the value reported in the manuscript'


def draw(n_records, out):
    fig, ax = plt.subplots(figsize=(13.6, 6.9))
    ax.set_xlim(0, 136); ax.set_ylim(0, 69); ax.axis('off')

    def box(x, y, w, h, text, fc, fs=12.4, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.25', facecolor=fc,
                                    edgecolor=C_EDGE, linewidth=1.5))
        ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
                fontweight='bold' if bold else 'normal', linespacing=1.45)

    def arrow(x1, y1, x2, y2, ls='-', color=C_EDGE, rad=0.0):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle='-|>', mutation_scale=17,
                                     linewidth=1.7, linestyle=ls, color=color,
                                     connectionstyle=f'arc3,rad={rad}', shrinkA=1, shrinkB=1))

    box(40, 62.5, 56, 5.4, f'Modeling dataset, {n_records:,} records', '#eeeeee', fs=13.5, bold=True)
    arrow(68, 62.5, 68, 59.6)
    box(40, 54.2, 56, 5.4, 'Stratified outer 5-fold split   (one fold shown below)', '#eeeeee', fs=13.5)
    arrow(56, 54.2, 32, 50.4, rad=0.05)
    arrow(80, 54.2, 112, 50.4, rad=-0.05)

    box(6, 44.6, 52, 5.6, 'Training portion   (4 of 5 folds)', C_TRAIN, fs=13.5, bold=True)
    box(94, 44.6, 38, 5.6, 'Outer test fold   (1 of 5)', C_TEST, fs=13.5, bold=True)
    ax.text(113, 41.8, 'used only at the evaluation step', ha='center', va='center',
            fontsize=11.3, style='italic', color='#8a2b26')

    box(6, 37.6, 52, 5.2, 'SMOTE-ENN, fitted on this portion only', C_STEP)
    arrow(32, 44.6, 32, 42.8)
    box(6, 31.0, 52, 5.2, 'Standardization, statistics from this portion only', C_STEP)
    arrow(32, 37.6, 32, 36.2)
    box(6, 24.4, 52, 5.2, 'base-learner hyper-parameters fixed in advance,\nidentical in both arms', '#ffffff', fs=11.9)
    arrow(32, 31.0, 32, 29.6)

    ax.add_patch(Rectangle((4, 7.0), 56, 15.6, facecolor='#f7fbff', edgecolor='#6f93b5',
                           linewidth=1.15, linestyle=(0, (5, 3))))
    ax.text(32, 21.1, 'Inner stratified 5-fold split, repeated for each base learner',
            ha='center', va='center', fontsize=12.2, fontweight='bold', color='#33566f')
    arrow(32, 24.4, 32, 22.6)
    box(6.5, 13.6, 24, 5.6, 'fit $B_i$ on 4 of 5\ninner folds', '#ffffff', fs=11.6)
    box(33.5, 13.6, 24, 5.6, 'predict on the\nheld-out inner fold', '#ffffff', fs=11.6)
    arrow(30.5, 16.4, 33.5, 16.4)
    box(6.5, 8.0, 51, 4.6, r'out-of-fold meta-features  $p_i$  and  $u_i$', '#ffffff', fs=12.4)
    arrow(45.5, 13.6, 45.5, 12.6)

    box(64, 24.4, 30, 7.0, 'refit $B_i$ on the whole\nresampled training portion', C_STEP, fs=11.9)
    arrow(58, 27.0, 64, 27.9, rad=-0.12)
    arrow(94, 27.9, 113, 44.6, rad=-0.22)
    ax.text(101, 36.0, 'applied to the\ntest fold', ha='left', va='center', fontsize=11.1,
            style='italic', color='#8a2b26')

    box(64, 13.0, 30, 7.4, 'meta-learner\ntrained on the out-of-fold\nmeta-features only', C_META, fs=11.9)
    arrow(57.5, 10.3, 64, 15.2, rad=-0.15)
    box(64, 3.0, 68, 6.2, 'predictions on the outer test fold   $\\rightarrow$   evaluation',
        C_TEST, fs=13.0, bold=True)
    arrow(79, 13.0, 79, 9.2)
    arrow(113, 44.6, 113, 9.2, ls=(0, (4, 3)))

    ax.add_patch(FancyBboxPatch((96.5, 13.0), 38, 7.4, boxstyle='round,pad=0.25',
                                facecolor='#ffffff', edgecolor='#8a2b26', linewidth=1.15,
                                linestyle=(0, (4, 2))))
    ax.text(115.5, 18.3, 'the only difference between arms', ha='center', va='center',
            fontsize=11.3, fontweight='bold', color='#8a2b26')
    ax.text(115.5, 15.6, 'conventional:  $Z=(p_1,\\dots,p_K)$\nuncertainty-aware:  '
                       '$Z=(p_1,u_1,\\dots,p_K,u_K)$',
            ha='center', va='center', fontsize=10.4, linespacing=1.5)
    arrow(96.5, 16.7, 94, 16.7, color='#8a2b26')

    fig.tight_layout(pad=0.4)
    fig.savefig(out, dpi=210, bbox_inches='tight', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=None, help='output PNG (default: Pipeline_detail.png beside this script)')
    ap.add_argument('--n-records', type=int, default=None, help='record count, instead of reading the CSV')
    args = ap.parse_args()
    out = args.out or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'Pipeline_detail.png')
    n, src = count_records(args.n_records)
    print(f'record count : {n:,}  ({src})')
    draw(n, out)
    print(f'wrote        : {os.path.abspath(out)}')
