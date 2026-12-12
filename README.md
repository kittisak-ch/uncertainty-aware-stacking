# Uncertainty-derived meta-features in stacked heart-disease risk prediction

Code, computed results and cached out-of-fold predictions for the study

> **Uncertainty-Derived Meta-Features in Stacked Heart Disease Risk
> Prediction** -- Tassaneeporn Tuion, Klairung Samart, Kittisak Chumpong.
> Prince of Songkla University, Thailand.

Stacking ensembles are increasingly given the base learners' uncertainty
estimates as extra meta-features, and report better calibrated probabilities as
a result. **This study asks whether the gain comes from the uncertainty at
all**, or simply from handing a meta-learner that is linear in its inputs a
curved function of the predicted probability.

It answers with a **negative control**: a feature carrying no uncertainty
information whatsoever, constructed to span the same curvature. If the control
reproduces the effect, the effect was never about uncertainty.

A second question runs alongside it. Applying SMOTE-ENN to the whole outer
training set *before* the inner split that generates the out-of-fold
meta-features leaks synthetic records' parents into the folds they are scored
on. Both orderings are implemented here and selectable from the command line,
so the calibration cost of that one choice can be measured rather than argued
about.

---

## What it found

All numbers are in `results/`, computed, with nothing to re-run.

**The uncertainty features do nothing that a curvature control does not.**
Under the best of the three imbalance strategies, and on the uncorrected
probabilities, no uncertainty-derived arm reaches significance: the smallest
Nadeau-Bengio p is 0.075. The only arm that does reach it is `Basis-Logit`, a
control with no uncertainty content at all. After isotonic recalibration, no
arm does.

**What a dispersion feature is worth tracks how much of it is already
p(1-p).** Four independent measurements, with the curvature stripped out two
different ways:

| estimator and pipeline | configurations | R-squared of the feature on p(1-p) | change in Brier | p |
|---|---|---|---|---|
| across-tree variance, SMOTE-ENN | all seven | 0.78 | -0.000122 | 0.0024 |
| across-tree variance, SMOTE-ENN | RF+LR+ET | 0.78 | -0.000171 | 0.0020 |
| across-tree variance, class weights | all seven | 0.35 | -0.000015 | 0.4409 |
| **infinitesimal jackknife** | **RF+LR+ET** | **0.05** | **-0.000000** | **0.9958** |

The infinitesimal jackknife of Wager, Hastie and Efron is the one feature in
the study that is not mostly curvature, and it is the one that moves the Brier
score by nothing at all.

**Where the inner-loop ordering matters.** Same seeds, one difference.
Conventional stacking on `RF+LR+SVM+ET`, uncorrected probabilities:

| pipeline | Brier | ECE | calibration slope |
|---|---|---|---|
| resample before the inner split | 0.210872 | 0.180 | **0.403** |
| resample inside each inner training fold | 0.154984 | 0.038 | 0.999 |
| no resampling | 0.152469 | 0.026 | 0.995 |
| class weights | **0.151794** | **0.017** | 0.995 |

At that configuration the ordering is worth 0.056 Brier, the choice between
imbalance strategies 0.003, and the uncertainty meta-feature 0.0004 -- three
orders of magnitude between the first and the last.

---

## Layout

```
code/
  pipeline/     the pipeline: both inner-loop orderings, one entry point
  original/     the first implementation, kept because several tables come from it
  tuning/       the Optuna hyperparameter searches
  figures/      figure-generating scripts
results/        every computed table, as produced
data/           no CSVs committed; provenance and checksums are in data/README.md
```

---

## Getting started

```
cd code/pipeline
pip install -r requirements.txt
python run_study.py check
```

`check` locates the data, reports what each partition file holds, and runs a
one-minute self-test. It ends with the meta-training positive rate under each
ordering, which is the whole second question in miniature.

| command | what it runs |
|---|---|
| `check` | locate the data, self-test |
| `main` | resampling inside each inner training fold |
| `legacy` | resampling before the inner split |
| `reference` | no resampling, and class weights instead |
| `nonlinear` | a gradient-boosted meta-learner |
| `natural` | a held-out block at the prevalence of the population |
| `all` | all of the above |

Five stand-alone scripts sit beside it:

| script | what it adds |
|---|---|
| `run_epistemic.py` | infinitesimal jackknife for RF, bootstrap ensembles for every learner |
| `null_baselines.py` | constant-predictor Brier and a resampled ECE floor, per arm |
| `export_oof.py` | the fold cache as compressed `.npz` plus a JSON manifest |
| `run_class_weight.py` | only the class-weight half of `reference` |
| `benchmark_learners.py` | times one fit of each learner, to size a run before starting it |

### Expect hours, not minutes

Measured on the authors' machine (Windows, Python 3.8.5, single-threaded), per
outer fold of the full 78,384 records:

| protocol | per outer fold |
|---|---|
| `main`, SMOTE-ENN inside the inner folds | about 13 min |
| `reference`, class weights | about 77 min |
| `reference`, no resampling | about 104 min |

The SVM is 98-99% of that cost in the no-resampling protocols, and it is
single-threaded, so a faster machine helps far less than its core count
suggests. Base-learner predictions are cached per fold under
`output/<run>/cache/`, so an interrupted run resumes and loses at most one
fold. Those per-fold files are also the reliable progress signal: a log
redirected to a file is held open by the process for the whole run.

---

## What each run writes

Into `output/<run>/`:

| file | contents |
|---|---|
| `SUMMARY.txt` | what the run found, in sentences |
| `results.json` | every number, plus seeds, hyperparameters and library versions |
| `tables/effect_by_arm.*` | change in Brier score against conventional stacking |
| `tables/calibration_by_arm.*` | Brier, ECE, calibration slope and intercept, under four corrections |
| `tables/equivalence_tost.*` | equivalence tests against the entropy arm |
| `tables/nadeau_bengio.*` | corrected resampled *t*-tests over folds |
| `tables/paired_vs_conventional.*` | paired intervals, arm by arm |
| `tables/metrics_per_fold.*`, `metrics_per_repeat.*` | the raw per-fold and per-repeat numbers |
| `tables/feature_diagnostics.*` | how much of each meta-feature is explained by p(1-p) |
| `tables/null_baselines*.*` | written by `null_baselines.py` |

Both `.csv` and `.tex` are written for each table. `results/` here carries the
`.csv` form of all of them. The exception is `natural`, which is a single fit
on one held-out block: it writes `tables/natural_prevalence.*` and
`results.json`, and no summary.

### Two outputs to read with care

**`SUMMARY.txt` prints a screening line comparing each effect with the spread
between repeats. It is not a significance test** -- it ignores fold-level
variance and the overlap between training sets in repeated CV, and on these
runs it called effects real that the corrected test did not -- in between 1 and
7 of the 8 arms, depending on the run. The code now prints that warning beside
the line; the summaries shipped in `results/` were produced before it was added.
Read `tables/nadeau_bengio.*` instead; every summary prints that table too.

**The TOST margin was fixed in advance at 0.000192 Brier**, a quarter of the
entropy effect measured in an earlier analysis of this dataset. Correcting the
inner loop shrank that effect to roughly 0.00015, below the margin, so the
equivalence test is close to vacuous and is reported for completeness only. The
argument rests on the derivation, on `feature_diagnostics` and on
`nadeau_bengio`.

---

## Reproducibility

Seeds are fixed in `code/pipeline/uastack/config.py` (outer 42, inner 0,
SMOTE 0, bootstrap 7; repeats are offset by a fixed stride). `results.json`
records the Python, NumPy, pandas, scikit-learn and imbalanced-learn versions
of the run, and identifies the input file by **SHA-256** rather than by its
path.

The shipped `results/*/results.json` files were produced before that last
change and have been edited to match it: `command.data_dir` and
`command.out_dir` were dropped and `data_file` was replaced by the file's name,
size and SHA-256. Each records this in a `provenance_note` field. Two lines of
prose in the shipped `SUMMARY.txt` files were likewise brought into line with
the current wording. No computed value was touched.

**Two machines.** Everything except the jackknife and bootstrap-ensemble
analysis was produced on one machine; that analysis was produced on a second,
with a different Python and scikit-learn. The `RF+LR+ET` configuration exists
in both, and they agree on the Conventional Brier to **7.3e-6** (0.155025
against 0.155033) and on the sign and order of every arm effect. Absolute
numbers from `results/epistemic/` are still not comparable with the
four-learner tables, because the configuration differs.

**Portability.** This code was also run end to end on Python 3.13.18 with
numpy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1 and imbalanced-learn 0.14.2 -- a
stack five years newer than the one that produced the results. It finds the
same 78,384 rows at a positive rate of 0.32674, confirms the
natural-prevalence reconstruction, and reproduces the leak signature in its
self-test: a meta-training positive rate of **0.5725 under the earlier
ordering against 0.3183 under the corrected one**, where the data itself sits
at 0.3183. All eleven unit tests pass. The one limit is that scikit-learn 1.10
removes the `penalty` argument of `LogisticRegression`, which
`uastack/models.py` relies on, so `requirements.txt` stops below that version.

---

## Tests

```
cd code/pipeline
python -m pytest tests -q
```

---

## Known gaps -- stated plainly

- `code/pipeline` does **not** regenerate every table and figure. The
  base-learner comparison, the Youden-threshold table, the
  additional-partition analysis, the SHAP figures and the cost table come from
  `code/original`.
- `code/original` holds the scripts as they were run, edited only to replace
  absolute paths with placeholders. They are a record, not a maintained
  package, and are not guaranteed to run unchanged. They expect a working
  directory laid out as `rev3/out`, `rev3/results` and `rev3/tex`, and they
  read the input CSV from `DATA_DIR` (or `PART_DIR` for the additional
  partitions).
- `code/tuning/18_stack_novel_RF_LR_SVM_ET.ipynb` is **empty** -- the file was
  saved without its cells and the original is lost. It is kept in place so the
  gap is visible. The other seventeen are intact.
- None of the tuning notebooks has saved outputs, so the per-fold search
  trajectories cannot be recovered. The adopted hyperparameters are in
  `code/pipeline/uastack/config.py`.
- **The tuning notebooks are not uniform.** Thirteen of them use one protocol
  (30 or 100 trials, inner seed 123, recall as the objective, resampling
  inside each inner training split) and four use another (25 trials, inner
  seed 0, half recall and half ROC-AUC, resampling before the tuning split).
  `code/tuning/README.md` sets out both and says which notebook is which. The
  hyperparameters this produced are used identically in every arm, so the
  comparison between arms does not turn on it.
- `uastack/models.py` fits logistic regression with `max_iter=20` and the saga
  solver, the value the search selected. **Twenty iterations do not converge**,
  so LR's fitted coefficients depend on the numerical path and will differ
  between library versions. Comparisons within a run are unaffected, because
  every arm shares the same base learners, and the cross-machine check above
  shows the stacked Brier is not measurably affected either.
- The `natural` command writes no fold cache, so its out-of-fold predictions
  cannot be exported. Its full output is in `results/natural/`.
- The tuning notebooks were written with Thai comments and have been
  translated into English. Every code statement is unchanged.

---

## Licence

Code: MIT, see `LICENSE`. The underlying survey data is CC0; see
`data/README.md`. The archived results and out-of-fold predictions are
CC BY 4.0.

## Citing

See `CITATION.cff`.
