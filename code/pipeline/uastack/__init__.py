"""Uncertainty-derived meta-features in stacked heart-disease risk prediction.

A negative-control study of whether the calibration gain reported for
uncertainty-aware stacking comes from the uncertainty itself.
The entry point is ``run_study.py`` in the directory above this package;
nothing in here needs to be imported by hand to reproduce the study.
"""
__version__ = '2.0.0'

from . import config, data, features, inference, metrics, models, protocols  # noqa: F401
from . import report, stages  # noqa: F401

__all__ = ['config', 'data', 'features', 'inference', 'metrics', 'models',
           'protocols', 'report', 'stages', '__version__']
