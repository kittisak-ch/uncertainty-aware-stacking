# Figure scripts

Two figures carry no results of their own and are drawn rather than computed,
so they live here instead of in a results pipeline. Neither needs a run to
have been done first.

| Script | What it draws |
|---|---|
| `make_pipeline_figure.py` | the schematic of one outer fold of the nested cross-validation |
| `make_control_figure.py` | the entropy effect against the control effect, one point per base-learner configuration |

```
cd code/figures
python make_pipeline_figure.py
python make_control_figure.py
```

Each writes a PNG beside itself; `--out` sends it somewhere else. Both take
`--help`.

`make_pipeline_figure.py` prints one number, the size of the modelling set. It
reads that from the modelling CSV, found the same way `../pipeline/run_study.py`
finds it, and falls back to the published value with a note if the file is not
there; `--n-records N` skips the lookup.

`make_control_figure.py` reads the per-configuration effects produced by
`../original/calibration_audit.py`, which writes
`code/output/audit/calibration_audit.csv`; that is where this script looks
unless `--csv` points it elsewhere. `--dpi` sets the resolution, 600 by
default.

The data figures of the study are produced by `../original/run_all.py`; see
`../original/README.md`.

Requires `matplotlib` in addition to the packages in
`../pipeline/requirements.txt`.
