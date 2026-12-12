# Data

No CSV files are committed here. This file says exactly which files are
needed, how to identify them, and where the cached out-of-fold predictions
have been archived.

## 1. The input files

Five partition files. The code reads the first for every command; `natural`
reads all five in order to rebuild the original prevalence.

| role | file name | bytes | SHA-256 |
|---|---|---|---|
| modelling set | `Partition class 0 Five_5 cluster on cleaned_data_afterDuplicate_tranform_dummies_numerical_STD_drop_Outlier.csv` | 10,593,515 | `005940b006ae4aa6858b3e89bcab3cd0a9cfef22f912f8ef6dcc2f465e679d28` |
| partition 2 | `New Data (...2) from Partition class 0 Five_5 cluster on ..._drop_Outlier.csv` | 10,617,663 | `73c2374361dc2a31d91c4bd824e9f86dbd88e13f5a0f0d9ff6bd7f26b091a882` |
| partition 3 | `New Data (...3) from Partition class 0 Five_5 cluster on ..._drop_Outlier.csv` | 10,636,439 | `1eb4cb5370d4b9c83c59d17b3b47eac0277ac58ca8f9275fa7a0181749c0a1b6` |
| partition 4 | `New Data (...4) from Partition class 0 Five_5 cluster on ..._drop_Outlier.csv` | 10,593,064 | `3d2d046463a5e67e6529f8560bd8c285197c752051cda84e2ededea2a7d10d7c` |
| partition 5 | `New Data (...5) from Partition class 0 Five_5 cluster on ..._drop_Outlier.csv` | 10,648,733 | `3681b336607d1bf92bccf45f701611ac6ddd7a90d982479258d09fc8283e5a5d` |

The `...` in the four `New Data` names stands for a Thai word meaning "set",
which is part of the file name as distributed. The modelling file holds
**78,384 rows and 32 columns** and a positive rate of **0.32674**, which is
what every run reports on startup.

Put the files in this directory, or point the code elsewhere with
`python run_study.py <command> --data-dir /path/to/folder`.

## 2. Provenance of the input

The source is the *Personal Key Indicators of Heart Disease* dataset published
on Kaggle by Kamil Pytlak, built from the CDC's Behavioral Risk Factor
Surveillance System (BRFSS). It is released under **CC0 (public domain)**.

- Kaggle: https://www.kaggle.com/datasets/kamilpytlak/personal-key-indicators-of-heart-disease
- BRFSS: https://www.cdc.gov/brfss/annual_data/annual_data.htm

The release used here is the **2020** one, file `heart_2020_cleaned.csv`,
319,795 records x 18 variables. Identify it by the file name rather than by a
Kaggle version number: the dataset was updated in place and that URL now
serves the 2022 data, which uses a different target variable and 40 columns.

The five files above are a processed derivative of it: duplicates removed,
dummy-coded, standardised, outlier-trimmed, and partitioned so that each file
holds the full minority class and one fifth of the majority class. The
manuscript describes the preprocessing.

Two consequences worth stating here, because they change how the numbers read.

- **The modelling set is not at the survey's natural prevalence.** The
  partitioning raises the positive rate from roughly 0.089 to 0.327. The
  `natural` command rebuilds the original prevalence from the five files and
  scores a held-out block at it.
- **The survey weights are not in the file.** CDC's guidance for BRFSS 2020
  calls for `_LLCPWT`, `_STSTR` and `_PSU`; none of the three survives into
  the eighteen-column redistribution, so a weighted analysis is not possible
  from this input at all. Every rate reported describes the respondents in the
  file, not the US adult population.

## 3. The cached out-of-fold predictions

These are what every number in the study is computed from. They are too large
for a code repository, so they are archived with the dataset record rather
than here -
see `CITATION.cff` and the Data Availability statement of the paper for the
DOI.

| archive | bytes | protocol |
|---|---|---|
| `oof_legacy_leaky-smoteenn.npz` | 34,921,758 | SMOTE-ENN before the inner split (the earlier ordering) |
| `oof_main_clean-smoteenn.npz` | 43,108,248 | SMOTE-ENN inside each inner training fold |
| `oof_reference-none_clean-none.npz` | 8,604,426 | no resampling |
| `oof_reference-classweight_clean-class-weight.npz` | 25,642,386 | class weights instead of resampling |

Each is a plain compressed NumPy archive: **float32 arrays plus one JSON
manifest string. No pickles, nothing executable, and no dependence on a
scikit-learn version.** Keys are

```
r{R}_f{F}_test_index        positions of the fold's test rows in the modelling set
r{R}_f{F}_y_meta_train      labels the meta-learner was trained on
r{R}_f{F}_y_test            labels of the fold's test rows
r{R}_f{F}_oof__{L}_{K}      out-of-fold meta-feature K of learner L
r{R}_f{F}_test__{L}_{K}     the same learner and feature on the test rows
manifest                    JSON: run, protocol, seeds, class counts, columns
```

Only the **measured** quantities are stored: `p`, the predicted probability,
and `V`, the across-tree variance where it is defined. Entropy, p(1-p),
|p-0.5| and logit(p) are exact functions of `p`, so they are not stored; the
manifest gives their formulas under `derived_features`. This roughly halves
the size and removes any chance of a stored derived column disagreeing with
the probability it came from.

To read one:

```python
import numpy as np, json
z = np.load('oof_main_clean-smoteenn.npz')
manifest = json.loads(str(z['manifest']))
p = z['r0_f1_oof__RF_p']          # RF out-of-fold probabilities, repeat 0, fold 1
y = z['r0_f1_y_meta_train']
```

As a check on the class-weight archive: 286 arrays, 15 folds, 3,762,432
out-of-fold probabilities all strictly inside (0, 1) with no missing values,
and 940,608 labels at a positive rate of 0.32674 -- the rate every run reports.

The `natural` command is not represented here. It builds its folds in memory
and writes no fold cache, so there is nothing to export; its complete output
is in `results/natural/`.
