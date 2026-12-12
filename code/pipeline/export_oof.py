#!/usr/bin/env python
"""Export the cached out-of-fold predictions.

The out-of-fold predictions are what every number in the study is computed
from, so they belong with the code.  The cache as it sits on disk does not:
it is hundreds of megabytes of pickled scikit-learn objects whose format is
tied to one library version.

This script extracts the part a reader actually needs -- the predictions
themselves -- into one compressed, version-independent ``.npz`` per run, holding
plain float32 arrays and nothing executable.

Each archive contains, for every repeat and fold:

    r{R}_f{F}_test_index   positions of the fold's test rows in the modelling set
    r{R}_f{F}_y_test       outcomes of those rows
    r{R}_f{F}_y_meta_train outcomes the meta-learner was trained against
    r{R}_f{F}_oof__{L}_{K} out-of-fold meta-feature K of learner L
    r{R}_f{F}_test__{L}_{K} the same feature on the test rows

plus a ``manifest`` JSON string recording the protocol, the seeds, the class
counts before and after resampling, and the column names, so the archive is
self-describing.

Usage
-----
    python export_oof.py                        # every run under output/
    python export_oof.py --runs main legacy
    python export_oof.py --out-dir output --dest oof_export
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

FOLD_RE = re.compile(r'^r(\d+)_fold(\d+)\.pkl$')

#: Keys whose values are predictions or labels; everything else is metadata.
ARRAY_KEYS = ('test_index', 'y_test', 'y_meta_train')
BLOCK_KEYS = ('oof', 'test')

#: The two quantities a base learner actually measures.  Everything else the
#: cache holds is a deterministic function of ``p`` and is reconstructed by the
#: formulas below rather than stored, which cuts the archive by about two
#: thirds without losing a single number.
PRIMITIVE = ('p', 'V')
DERIVED = {
    'H': 'binary entropy: -p*log(p) - (1-p)*log(1-p)',
    'B': 'p*(1-p)',
    'A': 'abs(p - 0.5)',
    'L': 'log(p / (1-p))',
}
META_KEYS = ('inner_loop', 'resampling', 'class_before', 'class_after',
             'class_after_base', 'inner_class_after', 'repeat', 'fold',
             'outer_seed', 'inner_seed', 'smote_seed', 't_fold', 't_resample')


def find_runs(out_dir):
    """Yield (run_name, run_dir, config_tag, [fold pickle paths])."""
    seen = {}
    for path in sorted(glob.glob(os.path.join(
            out_dir, '*', 'cache', '*', 'r*_fold*.pkl'))):
        if not FOLD_RE.match(os.path.basename(path)):
            continue
        cfg_dir = os.path.dirname(path)
        run_dir = os.path.dirname(os.path.dirname(cfg_dir))
        key = (os.path.basename(run_dir), run_dir, os.path.basename(cfg_dir))
        seen.setdefault(key, []).append(path)
    for (name, run_dir, tag), paths in sorted(seen.items()):
        yield name, run_dir, tag, sorted(paths)


def flatten(rec, prefix, arrays, columns, keep_derived=False):
    """Turn rec['oof'] / rec['test'] into named float32 vectors.

    The cache nests them two deep -- ``rec['oof']['RF']['p']`` -- so a learner
    and a meta-feature are joined into one flat name, ``oof__RF_p``.  The
    feature letters are the ones `uastack.config` documents: ``p`` predicted
    probability, ``V`` across-tree variance (zero for the non-tree learners),
    and the derived ``H``, ``B``, ``A``, ``L``.  Only ``p`` and ``V`` are
    stored unless ``keep_derived``.
    """
    block = rec.get(prefix)
    if not isinstance(block, dict):
        return
    for learner, feats in block.items():
        if not isinstance(feats, dict):          # defensive: a flat block
            feats = {'p': feats}
        for key, val in feats.items():
            if key not in PRIMITIVE and not keep_derived:
                continue
            name = f'{learner}_{key}'
            arrays[f'{prefix}__{name}'] = np.asarray(
                val, dtype=np.float32).ravel()
            columns.setdefault(prefix, []).append(name)


def export_run(name, run_dir, tag, paths, dest, verbose=True,
               keep_derived=False):
    arrays = {}
    manifest = dict(run=name, config=tag, folds=[], columns={},
                    stored_features=list(PRIMITIVE) if not keep_derived
                    else list(PRIMITIVE) + list(DERIVED),
                    derived_features=({} if keep_derived else DERIVED),
                    note=('Only the measured quantities are stored. The '
                          'derived columns are exact functions of p; '
                          'reconstruct them with the formulas in '
                          'derived_features.') if not keep_derived else '')
    for path in paths:
        m = FOLD_RE.match(os.path.basename(path))
        r, f = int(m.group(1)), int(m.group(2))
        with open(path, 'rb') as fh:
            rec = pickle.load(fh)
        stem = f'r{r}_f{f}'
        for k in ARRAY_KEYS:
            if k in rec:
                v = np.asarray(rec[k])
                arrays[f'{stem}_{k}'] = v.astype(
                    np.int32 if v.dtype.kind in 'iub' else np.float32)
        sub, cols = {}, {}
        for prefix in BLOCK_KEYS:
            flatten(rec, prefix, sub, cols, keep_derived=keep_derived)
        for k, v in sub.items():
            arrays[f'{stem}_{k}'] = v
        manifest['columns'].update({k: v for k, v in cols.items()})
        manifest['folds'].append({k: _jsonable(rec[k])
                                  for k in META_KEYS if k in rec})
        if verbose:
            print(f'    r{r} fold{f}: {len(sub)} prediction columns', flush=True)

    os.makedirs(dest, exist_ok=True)
    out = os.path.join(dest, f'oof_{name}_{tag}.npz')
    np.savez_compressed(out, manifest=json.dumps(manifest, indent=1), **arrays)
    return out, len(arrays)


def _jsonable(v):
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out-dir', default=os.path.join(HERE, 'output'))
    ap.add_argument('--dest', default=os.path.join(HERE, 'oof_export'))
    ap.add_argument('--runs', nargs='*', default=None)
    ap.add_argument('--keep-derived', action='store_true',
                    help='also store H, B, A and L, which are exact functions '
                         'of p; roughly triples the archive for no new '
                         'information')
    ap.add_argument('--quiet', action='store_true')
    args = ap.parse_args(argv)

    runs = [r for r in find_runs(args.out_dir)
            if not args.runs or r[0] in args.runs]
    if not runs:
        raise SystemExit(f'no fold cache under {args.out_dir}')

    total = 0
    for name, run_dir, tag, paths in runs:
        print(f'\n=== {name} / {tag}  ({len(paths)} fold files) ===', flush=True)
        t0 = time.time()
        out, n = export_run(name, run_dir, tag, paths, args.dest,
                            verbose=not args.quiet,
                            keep_derived=args.keep_derived)
        mb = os.path.getsize(out) / 1e6
        total += mb
        print(f'  {n} arrays -> {out}  ({mb:.1f} MB, {time.time() - t0:.0f} s)')

    print(f'\n{len(runs)} archive(s), {total:.1f} MB in total, in {args.dest}')
    print('These are plain float32 arrays plus a JSON manifest: no pickles, '
          'nothing executable, no dependency on a scikit-learn version.')


if __name__ == '__main__':
    main()
