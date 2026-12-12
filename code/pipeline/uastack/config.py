"""Every constant the study depends on, in one place.

Nothing here is computed; nothing here is read from a notebook.  If a number
appears in the manuscript it is either in this file or produced by the code
that reads this file.
"""
from __future__ import annotations

# --------------------------------------------------------------- data
TARGET = 'HeartDisease'

#: Continuous columns.  They were standardised once, on the full deduplicated
#: data, before the majority class was partitioned, so values are comparable
#: across the five partition files.
CONTINUOUS = ('BMI', 'PhysicalHealth', 'MentalHealth', 'SleepTime')

#: The modelling partition used throughout the manuscript.
MODEL_CSV_PREFIX = ('Partition class 0 Five_5 cluster on cleaned_data_'
                    'afterDuplicate_tranform_dummies_numerical_STD_drop_Outlier')
#: The other four partitions.  Each holds the same positives and a different
#: fifth of the negatives, which is what makes the natural-prevalence
#: reconstruction in :mod:`uastack.data` possible.
EXTRA_CSV_PREFIX = 'New Data'

# --------------------------------------------------------------- resampling
#: Seeds.  Held apart from the repeat seeds so a single-repeat run reproduces
#: the earlier analysis of this dataset exactly.
OUTER_SEED = 42
INNER_SEED = 0
SMOTE_SEED = 0
BOOT_SEED = 7

N_OUTER = 5
N_INNER = 5

#: Repeat r uses OUTER_SEED + r * REPEAT_STRIDE for the outer split and
#: INNER_SEED + r * REPEAT_STRIDE for the inner split, so repeat 0 is the
#: original configuration and the repeats do not collide.
REPEAT_STRIDE = 1000

# --------------------------------------------------------------- evaluation
THRESHOLD = 0.5
BOOT_B = 1000
Z95 = 1.959963984540054
EPS = 1e-12

#: Equivalence margin for the TOST, on the Brier
#: scale.  Stated here, before the analysis runs, so it cannot be chosen to
#: suit the answer.  It is a quarter of the entropy effect reported in the
#: earlier analysis of this dataset (0.000768), i.e. a difference smaller than this is
#: too small to be the thing the uncertainty literature claims.
TOST_MARGIN_BRIER = 0.000192

# --------------------------------------------------------------- learners
#: The tuned base-learner values.  These came from the Bayesian optimisation
#: described in the manuscript and are deliberately identical in every arm:
#: that is what makes the comparison an ablation rather than a tuning contest.
#: They are printed into results.json by every run, so a reader can see
#: exactly what was fitted without reading the code.
BASE_HYPERPARAMETERS = {
    'RF':  dict(n_estimators=136, max_depth=15, min_samples_split=9,
                min_samples_leaf=8, max_features='sqrt', bootstrap=True,
                random_state=0),
    'ET':  dict(n_estimators=104, max_depth=28, min_samples_split=10,
                min_samples_leaf=10, max_features='sqrt', bootstrap=False,
                random_state=0),
    'LR':  dict(penalty='l1', C=0.010289782695947526, max_iter=20,
                solver='saga', random_state=0),
    'SVM': dict(C=0.30695155161630694, kernel='linear', gamma='auto',
                probability=True, random_state=0, cache_size=1000),
}

#: Learners that expose per-tree predictions, so an across-tree variance can
#: be formed for them.
TREE_MODELS = ('RF', 'ET')

#: Inverse-regularisation grid for the logistic meta-learner, as the
#: (start, stop, num) of a base-10 logspace.  Unchanged from the earlier
#: analysis so the legacy protocol reproduces it exactly.
META_C_LOGSPACE = (-5, 2, 12)

#: Non-linear alternative to the logistic meta-learner.  Deliberately small: the
#: question is whether a learner that can form arbitrary functions of the
#: predicted probability still benefits from being handed one, not whether a
#: bigger model wins.
GBM_META = dict(max_depth=3, max_iter=200, learning_rate=0.1,
                early_stopping=True, validation_fraction=0.1,
                random_state=0)

# --------------------------------------------------------------- study design
CONFIGS = (('LR', 'ET'), ('RF', 'ET'), ('SVM', 'ET'), ('RF', 'LR', 'ET'),
           ('RF', 'SVM', 'ET'), ('LR', 'SVM', 'ET'), ('RF', 'LR', 'SVM', 'ET'))

#: The configuration whose meta-model is reported in the SHAP analysis.
SELECTED = 'SVM+ET'


def _p(cfg):
    return [(b, 'p') for b in cfg]


#: Each arm is a rule for turning a base-learner configuration into a list of
#: (learner, feature) meta-feature columns.  Every arm starts from the same
#: predicted probabilities; the arms differ only in what is added.
#:
#:   p  predicted probability                    (all learners)
#:   H  binary entropy of p                      (all learners)
#:   V  variance of the per-tree probability     (RF and ET only)
#:   B  p(1-p)            curvature control, no uncertainty content
#:   A  |p-0.5|           curvature control, not smooth at 0.5
#:   L  logit p           the link the meta-learner is already linear in
ARMS = {
    # --- the comparison the manuscript makes -------------------------------
    'Conventional':   lambda c: _p(c),
    'UA-Entropy':     lambda c: _p(c) + [(b, 'H') for b in c],
    'UA-Dispersion':  lambda c: _p(c) + [(b, 'V') for b in c if b in TREE_MODELS],
    'UA':             lambda c: _p(c) + [(b, 'V' if b == 'RF' else 'H') for b in c],
    'UA-Full':        lambda c: (_p(c) + [(b, 'H') for b in c]
                                 + [(b, 'V') for b in c if b in TREE_MODELS]),
    # --- variance for both tree learners, not just RF
    'UA-VarBoth':     lambda c: _p(c) + [(b, 'V' if b in TREE_MODELS else 'H') for b in c],
    # --- the negative controls --------------------------------------------
    'Basis-Var':      lambda c: _p(c) + [(b, 'B') for b in c],
    'Basis-Absdev':   lambda c: _p(c) + [(b, 'A') for b in c],
    'Basis-Logit':    lambda c: _p(c) + [(b, 'L') for b in c],
}

#: Arms that need at least one tree learner present to differ from Conventional.
NEEDS_TREE = ('UA-Dispersion', 'UA-VarBoth')

#: Post-hoc transforms applied to every arm's test-fold probabilities.
#:
#:   raw              what the meta-learner produced
#:   prior-corrected  one scalar from the training counts (prior-shift)
#:   platt            intercept and slope fitted on meta-training data
#:   isotonic         monotone fit on meta-training data
#: The last two show how much of the
#: miscalibration is reachable at all, so the prior correction can be read as
#: a share of that rather than on its own.
CORRECTIONS = ('raw', 'prior-corrected', 'platt', 'isotonic')

__all__ = [n for n in dir() if not n.startswith('_')]
