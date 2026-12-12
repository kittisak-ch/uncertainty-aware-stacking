> **The first implementation.**
>
> These scripts produced the base-learner comparison, the threshold table, the
> additional-partition analysis, the SHAP figures and the cost table, so they
> are kept and should still run. They are a record rather than a maintained
> package.
>
> One thing in them to read with care: the `base` stage described below applies
> SMOTE-ENN to the whole outer training portion and *then* splits it into inner
> folds to build the out-of-fold meta-features. That ordering leaks synthetic
> records' parents into the folds they are scored on. `../pipeline/` implements
> it as the `leaky` protocol beside the corrected `clean` one, and the
> difference between the two is one of the study's results.
>
> **For the maintained pipeline and the current numbers see `../pipeline/` and
> `../../results/`.**

---

# The first implementation

## The short version

From a prompt that has Python on it, two lines:

```
cd code/original
python run_all.py --out-dir ../output --n-jobs 1
```

That is the whole thing. It writes every table, every figure and every number in
the manuscript.

If `imbalanced-learn` is missing, install it once with `pip install imbalanced-learn`.

### Where the script looks for the data

With no `--data-dir` it searches the folders above itself, so run it from inside
this folder and it finds the CSV files by itself. It needs:

```
Partition class 0 Five_5 cluster on cleaned_data_afterDuplicate_tranform_dummies_numerical_STD_drop_Outlier.csv
New Data (<set>2) from Partition class 0 ... .csv    -> becomes Dataset 1
New Data (<set>3) from Partition class 0 ... .csv    -> becomes Dataset 2
New Data (<set>4) from Partition class 0 ... .csv    -> becomes Dataset 3
New Data (<set>5) from Partition class 0 ... .csv    -> becomes Dataset 4

(`<set>` stands for a Thai word meaning "set" that is part of the file
names as distributed; the files are matched by the `New Data (` prefix.)
```

The "New Data" files are matched by their prefix and sorted by name. Leave them out
and the script skips Section 4.5 and does everything else.

To point it somewhere explicitly, which is also how to run it on another machine:

```
python run_all.py --data-dir "D:\csv\folder" --out-dir ./output
```

`--data-dir` takes more than one folder if the files are split across them.

### What comes out in `--out-dir`

| Path | Contents |
|---|---|
| `tables/*.tex` | LaTeX table bodies, ready to paste between `\midrule` and `\bottomrule` |
| `tables/*.csv` | the same numbers, readable in Excel |
| `figures/*.png` | Figures 4 to 8 of the manuscript |
| `results.json` | every number the manuscript quotes |
| `SUMMARY.txt` | a plain-language summary of the findings |
| `cache/*.pkl` | intermediate results, so a re-run skips what is already done |

Table file names map to the manuscript as `T1` = Table 1, `T3` = Table 3, and so on.
The figures produced here are Figures 4 to 8 of the manuscript:

| File | Manuscript |
|---|---|
| `Delta_forest.png` | Figure 4, paired differences |
| `Calibration_Curves_All_Models.png` | Figure 5, calibration curves |
| `Recall performance on additional sampled partitions.png` | Figure 6, the four evaluation sets |
| `SHAP meta1.png` | Figure 7, meta-learner SHAP |
| `SHAP base SVM.png` | Figure 8, base SVM SHAP |

Figure 3, the pipeline diagram, carries no results and is drawn separately:

```
cd ../figures
python make_pipeline_figure.py
```

It writes `Pipeline_detail.png` beside itself and reads the record count from
the modelling CSV, which it locates the same way `run_all.py` does. Figures 1
and 2 are the authors' own diagrams and are not produced by code.

### Runtime

About 90 minutes on two cores, nearly all of it the SVM. Everything is cached, so
a second run only repeats what is missing. To split the work:

```
python run_all.py --folds 0 1        # one sitting
python run_all.py --folds 2 3 4      # another, same --out-dir
```

Useful flags: `--stages base meta tables shap extra` to run part of the pipeline,
`--force` to recompute something already cached, `--n-jobs` for RF and ET threads.

Requirements: `scikit-learn`, `imbalanced-learn`, `pandas`, `numpy`, `scipy`, `matplotlib`.

## How the five stages fit together

1. **base** -- per outer fold: SMOTE-ENN on the training portion only, standardisation
   fitted there, inner five-fold out-of-fold base predictions for the meta-learner,
   and a refit on the full resampled training portion for predicting the test fold.
   Stores the probability `p`, the binary entropy `H` and the across-tree variance `V`
   (RF and ET only) for all four base learners. This is the expensive stage.
2. **meta** -- builds every configuration and every arm from the *same* stored base
   predictions, so the arms differ only in which meta-feature columns are supplied.
3. **tables** -- all tables, the paired confidence intervals and tests, Figures 4 and 5.
4. **shap** -- Figures 7 and 8. For a model linear in its inputs the Shapley value is
   exact, phi_j(x) = w_j (x_j - E[x_j]), so no sampling is needed.
5. **extra** -- Section 4.5: the final model applied to the four additional evaluation
   sets, giving Table 9 and Figure 6.

## The arms being compared

| Arm | Meta-features |
|---|---|
| `Conventional` | predicted probabilities only |
| `UA-Entropy` | probabilities + H(p) for every base learner |
| `UA-Dispersion` | probabilities + across-tree variance (RF and ET only) |
| `UA` | the configuration of Algorithm 1: variance for RF, entropy for LR, SVM and ET |
| `UA-Full` | probabilities + both families wherever defined |

## Notes

- Seeds: outer folds `random_state=42`, inner folds `0`, SMOTE-ENN `0`.
- Base-learner hyper-parameters are the tuned values from the Table 3 tuning notebooks
  and are deliberately identical in both arms; that is what makes the comparison a
  clean ablation.
- The decision threshold is fixed at 0.5 for the main analysis. The Youden-J threshold
  reported in Table 5 is computed on meta-training data only.
- The minority class of the four additional evaluation sets is the same as the training
  minority class, so recall on them is optimistic. Specificity is the unbiased quantity,
  and the script reports both separately.
- Reproducibility: RF and ET sum member probabilities in an order that depends on
  `--n-jobs`, a difference of about 1e-16. That is normally invisible, but it can
  occasionally flip which penalty the meta-learner's inner cross-validation picks when
  two grid values are nearly tied, moving the Section 4.5 summaries in the fifth decimal
  place. Use the same `--n-jobs` throughout for bit-identical output. The manuscript was
  produced with `--n-jobs 1`.

## The other files

`run_all.py` is self-contained and is all you need. The remaining scripts are the
working versions used while preparing the analysis, kept for reference:
`pipeline.py`, `analyse.py`, `stats_exact.py`, `report.py`, `report_shap.py`,
`partitions.py`, `report_partitions.py`, and `fill_ms.py`, which splices the generated
tables into the manuscript.
