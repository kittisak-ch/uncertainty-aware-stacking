#!/usr/bin/env python
"""Run only the class-weight reference arm.

`run_study.py reference` runs two settings, ``resampling=none`` and
``resampling=class-weight``.  The first costs about 1.7 hours per fold because
nothing shrinks the training set before the SVM sees it; the second costs about
1.3.  When only the class-weight arm needs more repeats, running both wastes
most of a day.

This is a thin wrapper, not a copy: it imports ``run_study``, swaps in a
one-setting version of the ``reference`` command, and hands every argument
straight to the real parser.  Output directory, caching, seeds, table writing
and resume behaviour are therefore identical to a normal run, and nothing here
can drift away from the package if a default changes.

Usage
-----
    python run_class_weight.py --repeats 3

Any flag ``run_study.py`` accepts works here, including ``--folds`` to split
a long run across sittings and ``--out-dir``.  Repeat 0 is already cached, so
``--repeats 3`` computes repeats 1 and 2 only.
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import run_study as RR                            # noqa: E402


def reference_classweight_only(args):
    """The ``reference`` command, minus the expensive no-resampling setting."""
    return [RR.cmd_protocol(
        args, 'clean', 'class-weight',
        'reference: no SMOTE-ENN, resampling=class-weight',
        'reference-classweight')]


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in RR.COMMANDS:
        argv = argv[1:]                     # tolerate an explicit 'reference'
    RR.COMMANDS['reference'] = reference_classweight_only
    RR.main(['reference'] + argv)


if __name__ == '__main__':
    main()
