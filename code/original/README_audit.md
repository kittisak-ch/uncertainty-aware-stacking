# The calibration audit

`calibration_audit.py` re-scores every configuration and arm from the cached
base-learner predictions, without refitting anything, and decomposes where the
differences between arms come from.

It is kept here because it produced part of the earlier analysis of this
dataset. **It runs on the earlier inner-loop ordering**, in which SMOTE-ENN is
applied to the whole outer training portion before the inner split. The current
pipeline in `../pipeline/` implements that ordering as the `leaky` protocol and
the corrected one as `clean`, and the difference between them is one of the
study's results. Numbers produced by this script therefore describe the earlier
ordering, not the corrected one; for the current figures see `../../results/`.

## How to run it

```
python calibration_audit.py
```

Seven configurations by default, about five to ten minutes. For a quick look:

```
python calibration_audit.py --configs SVM+ET RF+ET
```

It reads the cached fold predictions and imports the metric definitions, the
DeLong test and the paired intervals from `run_all.py`, so every number is
computed the same way the tables are. Nothing is refitted from the raw data.
Override either location with `--cache` and `--code`.

## What it computes

**Why does the logit arm improve the Brier score, the ECE and the AUC but
worsen the log loss?** The hypothesis is prior shift: under the earlier
ordering, resampling raises the positive rate of the meta-training set from
0.327 to about 0.522, a shift of roughly +0.81 on the log-odds scale, and the
meta-learner is fitted under a prior the test fold does not share. The script
removes that shift with one scalar and re-scores every arm. The shift is
computed from `class_before` and `class_after`, both of which `run_all.py`
already stores in each fold, so the correction uses no test information.

It also decomposes the logit log-loss penalty by record. The log loss is
unbounded and a few confident errors can dominate it, while the Brier score,
which is bounded, and the ECE, which is averaged within bins, barely register
them. Two clipped logit arms bound the basis function and separate the tail
from the rest.

## A caveat worth carrying forward

Stratified cross-validation makes the test prevalence equal the pre-resampling
training prevalence, which is why a single scalar suffices here. Under
deployment on a population with a different prevalence the correction has to
target that prevalence instead. That belongs in a limitations section, not in
the results.

The prior shift this script measures is a consequence of the inner-loop
ordering, not a property of stacking. Under the corrected ordering the
meta-learner trains on real records at the same positive rate as the test
fold, there is no prior gap left to remove, and the correction has nothing to
do. `../../results/legacy/` and `../../results/main/` are the two sides of
that, run on the same seeds.
