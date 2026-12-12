"""Base and meta learners, built from the values in :mod:`uastack.config`.

Every arm and every protocol gets the same base learners with the same
hyperparameters.  That is what makes the comparison an ablation: the only
thing that differs between two arms is which columns the meta-learner is
handed.
"""
from __future__ import annotations

import inspect

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.svm import SVC

from .config import BASE_HYPERPARAMETERS, GBM_META, META_C_LOGSPACE, N_INNER


def _logistic_l1(C, max_iter, class_weight=None):
    """Pure L1 logistic regression, spelled so it works on old and new sklearn."""
    kw = dict(solver='saga', C=C, max_iter=max_iter, random_state=0,
              class_weight=class_weight)
    if 'l1_ratio' in inspect.signature(LogisticRegression.__init__).parameters:
        try:
            return LogisticRegression(penalty='elasticnet', l1_ratio=1.0, **kw)
        except Exception:
            pass
    return LogisticRegression(penalty='l1', **kw)


def base_models(n_jobs=1, class_weight=None):
    """One tuned configuration per base learner, shared by every arm.

    `class_weight` is None for the resampling protocols and 'balanced' for the
    class-weight reference pipeline.
    """
    rf = dict(BASE_HYPERPARAMETERS['RF']); rf.update(n_jobs=n_jobs, class_weight=class_weight)
    et = dict(BASE_HYPERPARAMETERS['ET']); et.update(n_jobs=n_jobs, class_weight=class_weight)
    lr = dict(BASE_HYPERPARAMETERS['LR'])
    sv = dict(BASE_HYPERPARAMETERS['SVM']); sv.update(class_weight=class_weight)
    return {
        'RF': RandomForestClassifier(**rf),
        'ET': ExtraTreesClassifier(**et),
        'LR': _logistic_l1(C=lr['C'], max_iter=lr['max_iter'], class_weight=class_weight),
        'SVM': SVC(**sv),
    }


def meta_model(kind='logistic', n_inner=N_INNER):
    """The meta-learner.

    'logistic' is the L2 logistic regression of the manuscript, with its
    penalty chosen by inner cross-validation.  It is linear in its inputs,
    which is the premise the appendix derivation rests on.

    'gbm' is the non-linear alternative.  A
    learner that can form arbitrary functions of the predicted probability
    should gain nothing from being handed one, and the point of running it is
    to see whether that is what happens.
    """
    import numpy as np
    if kind == 'logistic':
        return LogisticRegressionCV(
            Cs=np.logspace(*META_C_LOGSPACE), cv=n_inner, scoring='neg_log_loss',
            max_iter=4000, random_state=0, n_jobs=1)
    if kind == 'gbm':
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(**GBM_META)
    raise ValueError(f'unknown meta-learner {kind!r}; use "logistic" or "gbm"')


def hyperparameter_record():
    """The fitted configuration, as it goes into results.json."""
    import numpy as np
    return dict(
        base=BASE_HYPERPARAMETERS,
        meta_logistic=dict(penalty='l2', Cs=list(np.logspace(*META_C_LOGSPACE)),
                           selection='inner cross-validation on negative log loss',
                           cv=N_INNER, max_iter=4000),
        meta_gbm=GBM_META,
        note=('Base-learner values were tuned once, by Bayesian optimisation, '
              'before the arms were defined, and are identical in every arm '
              'and every protocol.  No value was re-tuned for this analysis.'),
    )
