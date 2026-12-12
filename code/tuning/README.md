# Hyperparameter tuning notebooks

Bayesian search with Optuna's TPE sampler, run once per learner and per
stacking combination before the main experiments. The adopted values are in
`../pipeline/uastack/config.py`.

**The notebooks are not uniform.** They were written in two passes and the two
differ in the trial budget, the seeds, the objective and -- for four of them --
in where the resampling sits. What follows is what each file actually
contains, read off the code. None of them retains its output, so where the
code admits two readings there is no record to settle it.

## Group A -- thirteen notebooks

`01`-`11`, `13`, `15`. One driver per notebook with a tuning helper called
once per outer fold: `nested_cv_pipeline_stacking_joint` in the stacking
notebooks, and `nested_cv_pipeline`, `..._logreg`, `..._svm` and
`..._extratrees` in `01`-`04`. The protocol below is identical in all
thirteen.

| | |
|---|---|
| outer split | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| inner split | `StratifiedKFold(n_splits=3, shuffle=True, random_state=123)` |
| sampler | `TPESampler(seed=42 + outer fold index)` -- a different seed per fold |
| trials | the driver's default is **30** per outer fold; see below |
| objective | the mean inner-fold **recall** |
| resampling | `SMOTEENN` fitted **inside each inner training split only**, then the scaler on the resampled split |
| after tuning | the model is refitted on the whole outer training set, resampled, and scored on the outer test fold |

**The trial budget is not the same in all thirteen.** Six of them -- `05`,
`08`, `09`, `10`, `11` and `15` -- end with a call that passes
`n_trials=100`; the other seven leave the default of 30. With no saved
outputs there is no way to tell which of the two a given result came from.

`SMOTEENN`'s own seed inside the inner loop is 42 everywhere except `13`,
where it is 0. The refit outside the inner loop seeds it 42 in `01`-`04` and
0 in the rest.

## Group B -- four notebooks

`12`, `14`, `16`, `17`. A different driver per combination
(`novel_stacking_*_with_bayes_oof_thresh`) with `tune_<learner>_bayes` helpers.

| | |
|---|---|
| outer split | `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` |
| inner split | `StratifiedKFold(n_splits=min(3, minority count), shuffle=True, random_state=0)` |
| sampler | `TPESampler(seed=0)`, the same seed in every fold |
| trials | **25** per outer fold (`bayes_trials=25`) |
| objective | **0.5 x mean recall + 0.5 x mean ROC-AUC**, not recall alone |
| resampling | `SMOTEENN` fitted on the **whole outer training set**, and the tuning CV then splits the resampled data; seeded 0, or with the driver's `random_state`, depending on the notebook |

That last row is the ordering the study is about. Inside these four
notebooks the inner tuning split is taken *after* resampling, so a synthetic
record's parents can sit across the split. It affects which hyperparameters
were selected for those four combinations; it does not affect the measured
out-of-fold predictions, which are produced by `../pipeline/` and
`../original/`, where both orderings are implemented explicitly. The adopted
hyperparameters are used identically in every arm, so the comparison between
arms is unaffected either way.

## Files

| notebook | what it tunes | group |
|---|---|---|
| `01_tune_rf` | Random Forest | A |
| `02_tune_lr` | Logistic Regression | A |
| `03_tune_svm` | Support Vector Machine | A |
| `04_tune_et` | Extremely Randomised Trees | A |
| `05`-`11` `_stack_plain_*` | conventional stacking, one per base-learner combination | A |
| `12`-`18` `_stack_novel_*` | uncertainty-aware stacking, one per base-learner combination | `13`, `15` are A; `12`, `14`, `16`, `17` are B |

`18_stack_novel_RF_LR_SVM_ET.ipynb` is **empty**: the file was saved without
its cells and the original could not be recovered. It is kept in place so the
gap is visible.

The notebooks were written with Thai comments and docstrings, which have been
translated into English. Every code statement is unchanged.

## No saved outputs

None of these notebooks retains its execution output, and the console logs
were not kept. The per-fold parameter values, the per-fold inner-CV scores and
the number of trials actually run are therefore unrecoverable. The **adopted**
values survive, in `../pipeline/uastack/config.py`.

## Paths

Each notebook reads
`../../data/Partition class 0 Five_5 cluster on ..._drop_Outlier.csv`.
Place the CSV as `data/README.md` describes.
