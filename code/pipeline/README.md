# The pipeline

Code for *Uncertainty-Derived Meta-Features in Stacked Heart Disease Risk
Prediction*.

This file is about running the code. The repository's top-level `README.md`
summarises what the study found; the computed tables are in `../../results/`
and do not need to be re-run.

The study asks whether the calibration gain reported for uncertainty-aware
stacking comes from the uncertainty, or from the fact that a curved function
of the predicted probability was added to a meta-learner linear in its inputs.
It answers with a negative control: a feature with no uncertainty content at
all, built to span the same curvature.

---

## Running it

Two lines, from a prompt that has Python on it:

```
cd code/pipeline
python run_study.py check
```

`check` finds the data, reports what each partition file holds, and runs a
one-minute self-test. Run it first. It ends with two lines like

```
    leaky : meta-training rows  1,930   positive rate before 0.3183 -> meta-training 0.5725
    clean : meta-training rows  2,400   positive rate before 0.3183 -> meta-training 0.3183
```

Those two lines are the whole second question in miniature. Under the earlier
pipeline the meta-learner is trained on a resampled sample whose positive rate
has been pushed from 0.32 to 0.57; under the corrected one it is trained on
real records at the rate the test fold actually has.

### The commands

| Command | What it produces |
|---|---|
| `python run_study.py legacy` | the earlier pipeline, re-run through this code so the before/after is like for like |
| `python run_study.py main` | the corrected pipeline |
| `python run_study.py reference` | no resampling, and class weights instead |
| `python run_study.py nonlinear` | a gradient-boosted meta-learner, reusing `main`'s cached predictions |
| `python run_study.py natural` | calibration on a held-out block at the prevalence of the population |
| `python run_study.py all` | all of the above, in that order |

Five stand-alone scripts sit beside it:

| Script | What it adds |
|---|---|
| `run_epistemic.py` | infinitesimal jackknife (Wager, Hastie and Efron) for RF, bootstrap ensembles for every learner |
| `null_baselines.py` | constant-predictor Brier and a resampled ECE floor, per arm, computed from the cache |
| `export_oof.py` | the fold cache as compressed `.npz` plus a JSON manifest |
| `run_class_weight.py` | runs only the class-weight half of `reference`, for when the no-resampling half is already cached |
| `benchmark_learners.py` | times one fit of each learner, to size a run before starting it; writes nothing |

### How long it takes

Measured on the authors' machine (Windows, Python 3.8.5, `--n-jobs 1`) on the
full 78,384 records. Per **outer fold**; a run of R repeats is 5R folds.

| | per outer fold |
|---|---|
| `main`, clean SMOTE-ENN | about 13 min |
| `reference`, class weights | about 77 min |
| `reference`, no resampling | about 104 min |
| `run_epistemic.py`, B = 20 | 9 to 17 min (on a second, faster machine) |

The SVM is 98 to 99 per cent of the cost in the two `reference` protocols, and
it is single-threaded, so a faster machine helps far less than its core count
suggests. `nonlinear` refits only the meta-learner over `main`'s cache, about
9 min per repeat. `legacy` is cheaper per fold than `main`, because it resamples
once per outer fold rather than once per inner training fold, but it was not
separately timed. Neither was `natural`. Where a number is not given here, it
was not measured; do not infer one.

### Caching, and watching progress

Everything is cached under `--out-dir`, so an interrupted run resumes and a
second run only does what is missing. A fold is written only once it finishes,
so a crash costs at most one fold. To split a long run across sittings:

```
python run_study.py main --repeats 5 --folds 0 1      # one sitting
python run_study.py main --repeats 5 --folds 2 3 4    # another
```

The per-fold files under `output/<run>/cache/` are also the reliable progress
signal. A log redirected to a file is held open by the process for the whole
run and may not be flushed where another machine can see it, which looks
exactly like a crash and is not one.

Useful flags: `--n-jobs` (threads for the forests; keep it the same across runs
for bit-identical output), `--data-dir` to point at the CSV folder explicitly,
`--repeats`, `--force` to recompute something already cached, and `--subsample N`
to exercise the code on a few thousand records. **Never report a number
produced with `--subsample`.**

### Requirements

```
pip install -r requirements.txt
```

`numpy`, `pandas`, `scipy`, `scikit-learn`, `imbalanced-learn`, and `forestci`
for the jackknife arm of `run_epistemic.py`.

The published results were produced with Python 3.8.5, scikit-learn 1.2.2,
numpy 1.24.4, pandas 1.5.2 and imbalanced-learn 0.12.4. The code has also been
run end to end on Python 3.13.18 with scikit-learn 1.9.1, numpy 2.5.3 and
pandas 3.0.5. **scikit-learn 1.10 removes the `penalty` argument of
`LogisticRegression`**, which `uastack/models.py` relies on, so
`requirements.txt` stops below that version. Every run records the versions it
actually used in `results.json`, which is where a reader should look rather
than at this file.

### Where the data has to be

With no `--data-dir` the five partition CSVs are found by walking up from this
folder. The files are the modelling partition

```
Partition class 0 Five_5 cluster on cleaned_data_afterDuplicate_tranform_dummies_numerical_STD_drop_Outlier.csv
```

and the four `New Data (...)` partitions. The `natural` command needs all five;
everything else needs only the first. `../../data/README.md` gives the size and
SHA-256 of each one.

---

## The two inner-loop orderings

### The inner loop

The earlier pipeline applied SMOTE-ENN to the whole outer training set and
*then* split it into inner folds. A synthetic record is an interpolation
between two real neighbours, so when it lands in an inner validation fold its
parents are usually sitting in the inner training fold. The base learners, the
two forests above all, predict such records far too well. The meta-learner is
then fitted on out-of-fold predictions cleaner than any it will meet at test
time, and learns a slope that is too steep, which is the over-dispersion the
earlier analysis described.

`uastack/protocols.py` holds both versions:

* `leaky` - resample, then split. The earlier ordering.
* `clean` - split into inner folds while the data is still real, resample
  **inside each inner training fold only**, score on real records.

The consequence anticipated when this was written has since been measured.
Under `clean` the meta-learner trains on real records at the same positive
rate as the test fold, so the prior-shift correction has nothing left to
remove, and the benchmark built on it does not survive.
That is the finding, not a bug. `../../results/legacy/` and
`../../results/main/` are the same seeds with that one difference.

### The scaler

`leaky` fits the scaler on resampled data, so synthetic records influence the
scaling parameters. `clean` fits it on real data, before resampling.

### Where each piece lives

| Question | Where it is answered in this folder |
|---|---|
| calibration at the population's own prevalence | `run_study.py natural`; `uastack/data.py` rebuilds the deduplicated data from the five partitions and holds out a block that was never undersampled |
| the cost of the inner-loop ordering | `uastack/protocols.py`, `inner_loop='clean'` against `'leaky'` |
| what happens without resampling | `run_study.py reference`, `resampling='none'` and `'class-weight'` |
| is the dispersion feature really epistemic | `uastack/features.py: variance_diagnostics`, reported in `tables/feature_diagnostics.csv` |
| what a proper epistemic estimator is worth | `run_epistemic.py` |
| the hyperparameters that were used | `uastack/config.py: BASE_HYPERPARAMETERS`, copied into every `results.json` |
| calibration measures that do not hang on a binning choice | `uastack/metrics.py` for equal-mass ECE and the calibration intercept and slope |
| what an ECE or a Brier score means in absolute terms | `null_baselines.py` |
| variability across refits | `--repeats`, plus `uastack/inference.py: nadeau_bengio` |
| paired intervals and equivalence | `uastack/inference.py: paired_brier` and `tost`, margin fixed in `config.py` before the run |
| how much miscalibration is reachable at all | `CORRECTIONS` in `config.py`: raw, prior-corrected, Platt, isotonic, each fitted by cross-validation on meta-training data only |
| a non-linear meta-learner | `run_study.py nonlinear` |
| the cached out-of-fold predictions | `export_oof.py`, and `../../data/README.md` |

---

## What comes out

Under `--out-dir`, one folder per command:

| Path | Contents |
|---|---|
| `tables/*.csv` | every table, readable in a spreadsheet |
| `tables/*.tex` | the same rows, ready to paste between `\midrule` and `\bottomrule` |
| `results.json` | every number, with the seeds, hyperparameters and package versions that produced it |
| `SUMMARY.txt` | what the run found, in sentences, beside what the earlier analysis reported |
| `cache/` | base-learner predictions, so re-running the analysis costs minutes rather than hours |

The cache is large, around 400 MB for five repeats. It can be deleted once the
tables are written; the tables and `results.json` are the record. `export_oof.py`
turns it into a compact, version-independent `.npz` first.

### Two lines in the output to read with care

`SUMMARY.txt` prints a **screening check** that compares each arm's effect with
the standard deviation between repeats of the same pipeline. It is not a
significance test, it ignores fold-level variance and the overlap between
training sets in repeated cross-validation, and on these runs it called effects
real that the corrected test did not -- in between 1 and 7 of the 8 arms,
depending on the run. The code now prints that warning beside the line; the
summaries shipped in `../../results/` were produced before it was added. Read
`tables/nadeau_bengio.csv` instead; every summary prints that table too.

The **TOST margin** in `config.py` was fixed in advance at 0.000192 Brier, a
quarter of the entropy effect as measured in the earlier analysis. Correcting
the inner loop shrank that effect to roughly 0.00015, below the margin, so
`equivalence_tost.csv`
is close to vacuous and is kept for completeness. The argument rests on the
derivation in the paper, on `feature_diagnostics.csv` and on
`nadeau_bengio.csv`.

---

## The arms

Every arm hands the meta-learner the same predicted probabilities. They differ
only in what is added beside them, and every arm adds the same number of
columns.

The right-hand column is the measured R-squared of the added feature regressed
on p(1-p), pooled over all out-of-fold rows. It is the quantity that decides
whether a feature can carry anything the meta-learner did not already have.

| Arm | Added | R-squared on p(1-p) |
|---|---|---|
| `Conventional` | nothing | - |
| `UA-Entropy` | `H(p)` for every learner | 0.988 to 0.997 |
| `UA-Dispersion` | across-tree variance, RF and ET | RF 0.78, ET 0.67 under SMOTE-ENN; RF 0.35, ET 0.20 under class weights |
| `UA` | variance for RF, entropy elsewhere - the study's headline configuration | |
| `UA-Full` | both families wherever defined | |
| `UA-VarBoth` | variance for RF *and* ET | both tree learners, not only RF |
| `Basis-Var` | `p(1-p)` | 1 by construction - the control |
| `Basis-Absdev` | `\|p-0.5\|` | a function of p alone |
| `Basis-Logit` | `logit p` | a function of p alone |

The three `Basis-` arms are functions of the predicted probability alone. They
cannot carry information the meta-learner did not already have. That is what
makes them a control: if one of them reproduces the effect of the entropy arm,
the effect was never about uncertainty.

`run_epistemic.py` adds three more arms on the same footing: `UA-IJ`, the
infinitesimal jackknife for RF; `UA-Boot`, a bootstrap-ensemble variance for
every learner; and `UA-Proper`, the jackknife where it is defined and a
bootstrap ensemble elsewhere. The jackknife is the one feature in the study
that is not mostly curvature, at R-squared 0.05 on p(1-p).

## Layout

```
code/pipeline/
  run_study.py            the main entry point
  run_epistemic.py        the jackknife and bootstrap-ensemble arms
  null_baselines.py       null baselines, from the cache
  export_oof.py           the cache as .npz
  run_class_weight.py     only the class-weight reference arm
  benchmark_learners.py   one fit of each learner, timed
  requirements.txt
  uastack/
    config.py          every constant, hyperparameter, seed and arm definition
    data.py            finding the CSVs; rebuilding the natural-prevalence data
    models.py          base and meta learners
    features.py        the meta-features, and what they contain
    metrics.py         scoring and calibration
    inference.py       paired intervals, TOST, Nadeau-Bengio, DeLong, McNemar
    protocols.py       the nested cross-validation: leaky vs clean
    stages.py          base / meta / diagnose / analyse
    report.py          tables, results.json, SUMMARY.txt
  tests/
    test_smoke.py      seconds-long checks that the pieces behave
```

Run the tests with `python -m pytest tests -q`, or `python tests/test_smoke.py`
if pytest is not installed.
