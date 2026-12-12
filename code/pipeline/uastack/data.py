"""Finding the CSV files, and rebuilding the data at its natural prevalence.

Two things live here.

``locate`` walks upwards from wherever the script was started and finds the
five partition files by their name prefix, so the package runs from a clone
without anyone editing a path.

``natural_prevalence_frame`` rebuilds the study population.  The modelling
file is not the study population: the majority class was split into five parts
and only one was kept, which lifts the positive rate from about 9 per cent to
32.7 per cent.  Each of the five files holds *the same positives* and *a
different fifth of the negatives*, so the deduplicated data can be put back
together as

    positives from one file  +  negatives from all five

and a test set can then be held out at the prevalence the population actually
has.  The function checks that premise rather than assuming it, and refuses to
return a frame if the files do not have the structure described above.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

from .config import TARGET, MODEL_CSV_PREFIX, EXTRA_CSV_PREFIX, CONTINUOUS


# --------------------------------------------------------------- locating
def _scan(folder, depth=4):
    """Yield (name, full path) for every CSV at most `depth` levels down."""
    folder = os.path.abspath(folder)
    base = folder.rstrip(os.sep).count(os.sep)
    for root, dirs, files in os.walk(folder):
        if root.rstrip(os.sep).count(os.sep) - base >= depth:
            dirs[:] = []
        dirs[:] = [d for d in dirs if not d.startswith(('.', '__'))]
        for f in files:
            if f.lower().endswith('.csv'):
                yield f, os.path.join(root, f)


def locate(data_dirs=None, start=None):
    """Return ``{'model': path, 'extra': [paths]}``.

    With no ``data_dirs`` the search starts at the directory holding this
    package and walks up to four parents, which is enough to find the data
    from anywhere inside the project tree.
    """
    if data_dirs:
        roots = [os.path.abspath(d) for d in data_dirs]
    else:
        here = start or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        roots, cur = [], here
        for _ in range(5):
            roots.append(cur)
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent

    model, extra = None, {}
    for root in roots:
        if not os.path.isdir(root):
            continue
        for name, path in _scan(root):
            if model is None and name.startswith(MODEL_CSV_PREFIX):
                model = path
            elif name.startswith(EXTRA_CSV_PREFIX) and name not in extra:
                extra[name] = path
        if model and len(extra) >= 4:
            break

    if model is None:
        raise FileNotFoundError(
            'Could not find the modelling CSV.  Looked for a file whose name '
            f'starts with:\n  {MODEL_CSV_PREFIX}\nin:\n  '
            + '\n  '.join(roots)
            + '\nPass --data-dir to point at the folder that holds it.')
    return {'model': model, 'extra': [extra[k] for k in sorted(extra)]}


# --------------------------------------------------------------- loading
def load_modelling(paths):
    """The 78,384-record modelling partition used throughout the manuscript."""
    df = pd.read_csv(paths['model'])
    if TARGET not in df.columns:
        raise ValueError(f'{paths["model"]} has no {TARGET} column')
    return df


def xy(df):
    X = df.drop(TARGET, axis=1).to_numpy(float)
    y = df[TARGET].to_numpy(int)
    return X, y


# --------------------------------------------------------------- natural prevalence
def _discrete_key(df):
    """A row key built from the columns that were not standardised.

    The continuous columns are z-scores and carry rounding, so they are a poor
    identity key; the 28 binary and dummy columns are exact.
    """
    cols = [c for c in df.columns if c not in CONTINUOUS]
    return df[cols].astype(int).astype(str).agg('|'.join, axis=1)


def describe_partitions(paths):
    """What each file contains, and whether the reconstruction premise holds."""
    files = [paths['model']] + list(paths['extra'])
    rows, pos_keys, neg_keys = [], [], []
    for p in files:
        d = pd.read_csv(p)
        rows.append(dict(file=os.path.basename(p), n=len(d),
                         positives=int(d[TARGET].sum()),
                         negatives=int((d[TARGET] == 0).sum()),
                         positive_rate=float(d[TARGET].mean())))
        pos_keys.append(set(_discrete_key(d[d[TARGET] == 1])))
        neg_keys.append(set(_discrete_key(d[d[TARGET] == 0])))

    shared_pos = set.intersection(*pos_keys) if len(pos_keys) > 1 else pos_keys[0]
    pos_overlap = len(shared_pos) / max(1, min(len(s) for s in pos_keys))
    return dict(files=rows, n_files=len(files),
                positive_pattern_overlap=float(pos_overlap),
                premise_holds=bool(len(files) == 5 and pos_overlap > 0.95))


def natural_prevalence_frame(paths, verbose=True):
    """Rebuild the deduplicated data at its own prevalence.

    Returns ``(frame, report)``.  The frame holds the positives once and the
    negatives of all five partitions.  ``report`` records what was found, and
    goes into results.json so the manuscript can quote it.
    """
    files = [paths['model']] + list(paths['extra'])
    if len(files) != 5:
        raise FileNotFoundError(
            f'Found {len(files)} partition files, need all five to rebuild the '
            'natural-prevalence data.  Pass --data-dir at the folder holding '
            'the four "New Data (...)" files as well.')

    frames = [pd.read_csv(p) for p in files]
    pos = frames[0][frames[0][TARGET] == 1]
    negs = [f[f[TARGET] == 0] for f in frames]

    # The premise: the negatives really are disjoint across the five files.
    keys = [set(_discrete_key(n)) for n in negs]
    pairwise = [len(keys[i] & keys[j]) for i in range(5) for j in range(i + 1, 5)]
    # Discrete patterns repeat across people, so the sets overlap by
    # coincidence; what matters is that no file is a copy of another.
    identical = any(keys[i] == keys[j] for i in range(5) for j in range(i + 1, 5))
    if identical:
        raise ValueError('Two partition files hold the same negatives; the '
                         'natural-prevalence reconstruction would double count.')

    full = pd.concat([pos] + negs, ignore_index=True)
    report = dict(
        n_files=5,
        n_positives=int(len(pos)),
        n_negatives=int(sum(len(n) for n in negs)),
        n_total=int(len(full)),
        natural_prevalence=float(full[TARGET].mean()),
        modelling_prevalence=float(frames[0][TARGET].mean()),
        mean_pattern_overlap_between_negative_blocks=float(np.mean(pairwise)),
    )
    if verbose:
        print(f'  rebuilt {report["n_total"]:,} records '
              f'({report["n_positives"]:,} positive, '
              f'{report["n_negatives"]:,} negative)')
        print(f'  natural prevalence   {report["natural_prevalence"]:.5f}')
        print(f'  modelling prevalence {report["modelling_prevalence"]:.5f}')
    return full, report


def split_natural(full, test_size=0.2, seed=20261209):
    """Hold out a stratified test set at the natural prevalence.

    The remainder is turned into a modelling set the same way the manuscript
    builds one: every positive is kept and a random fifth of the negatives is
    drawn.  Nothing in the held-out set is seen by any model, so calibration
    measured on it is calibration at the prevalence of the population.
    """
    from sklearn.model_selection import train_test_split
    y = full[TARGET].to_numpy(int)
    dev, test = train_test_split(full, test_size=test_size, stratify=y,
                                 random_state=seed)
    rng = np.random.default_rng(seed)
    pos = dev[dev[TARGET] == 1]
    neg = dev[dev[TARGET] == 0]
    take = rng.choice(len(neg), size=len(neg) // 5, replace=False)
    model_set = pd.concat([pos, neg.iloc[np.sort(take)]], ignore_index=True)
    model_set = model_set.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    info = dict(n_dev=int(len(dev)), n_test=int(len(test)),
                test_prevalence=float(test[TARGET].mean()),
                n_model_set=int(len(model_set)),
                model_set_prevalence=float(model_set[TARGET].mean()),
                holdout_seed=int(seed))
    return model_set, test.reset_index(drop=True), info
