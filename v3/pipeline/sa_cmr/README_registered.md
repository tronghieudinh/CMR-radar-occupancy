# Rerunning the registered evaluation

The registered evaluation was made once, from a frozen commit, on the locked test split of RADIal and on the held-out Boreas drives. The result files are in `v3/results/registered/`. This file explains how to run the same code again on your own copy. The registered settings are in `v3/plan/config_prereg.yaml` and the design in `v3/plan/DESIGN_TN1_TN6.md`.

## 1. What you need

- Python 3.12 with the packages of `requirements-v3.txt`, 20 CPU cores, and about 3.5 hours.
- The logits and labels of the networks, one folder per network with `val_logits.npy`, `val_labels.npy`, `test_logits.npy`, `test_labels.npy` (float32 and uint8 arrays of shape `[N, rows, cols]`) and `frame_ids_val.txt`, `frame_ids_test.txt`. You obtain them by training and exporting (`Code/radar_missctl`, see `README.md`), from RADIal and Boreas that you download yourself.
- The folder layout that the driver expects (override the defaults with the environment variables below): `$ROOT/radial_runs_balanced_fp32/seed2026..2030`, `$ROOT/radial_runs_balanced_unet_reversed/seed2026..2030`, `$ROOT/radial_runs_split300{1..4}_fp32/seed2026`, `$ROOT/data_boreas_lodo/<drive>/...`, the Boreas logit exports under `$DATA/`, and the RADIal labels file `$LABELS`.

## 2. Freeze your own copy

The driver refuses to start unless the working tree is a clean commit that carries a tag and whose file hashes match a manifest, so that a registered run is made once from a fixed state and never repeated for a better number. The manifest shipped with this repository describes the authors' freeze and cannot match a copy that you have modified or that was cleaned for release (see `README.md`), so create your own:

```bash
git init && git add -A && git commit -m "copy for the registered run"
python v3/pipeline/sa_cmr/make_freeze_manifest.py          # writes v3/plan/FREEZE_MANIFEST.sha256 for this copy
git add -A && git commit -m "freeze manifest of this copy"
git tag v3-freeze-local
```

## 3. Run

```bash
FREEZE_TAG=v3-freeze-local ROOT=/path/to/runs DATA=/path/to/exports LABELS=/path/to/RADIal/labels.csv \
  PY=python3 JOBS=18 v3/pipeline/sa_cmr/run_registered_all.sh
```

`REG_DRY=1` prints the commands after the guards and runs nothing. The output folder `$OUT` (default `$ROOT/registered_$FREEZE_TAG`) must not exist; every step writes `$OUT/<step>/` and a log in `$OUT/logs/<step>.log`, and a finished step leaves the marker `$OUT/.done_<step>`. If a step fails, read its log, fix what is not part of the registered files (environment, paths), and run the same command again: finished steps are skipped.

| Step | Driver | Content | Rough cost (20 cores) |
|---|---|---|---|
| tn1 | `tn1_tn2_radial_val.py --tn1` | invariance of the masks to monotone maps (validation only) | minutes |
| radial | `registered_radial.py` | ablation V0-V4, baselines, OS-CFAR, temperature scaling, LTS on the RADIal test split | about 1 h |
| radial_tn3_tn5 | `registered_radial_tn3_tn5.py` | violation rates by calibration unit, corridor planning | about 1 h |
| radial_full | `registered_radial_range_splits.py --mode full` | ablation and baselines over the full 0-103 m range | about 30 min |
| radial_splits | `registered_radial_range_splits.py --mode splits` | the main evaluation for the networks of the four alternative splits | about 30 min |
| boreas_tn3 | `registered_boreas.py` | leave-one-drive-out, 24 calibration units | about 1 to 2 h |
| boreas_tn4 | `registered_boreas_tn4.py` | weather drives, online policies | about 1 h |
| boreas_tn5 | `registered_boreas_tn5.py` | corridor planning on sampled frames | about 2 to 3 h |

The Boreas offline steps need the 40 leave-one-drive-out exports of `v3/pipeline/boreas_extra/` (markers `lodo_new_*_b*.done` in `$STATE`).

## 4. Compare and rebuild the numbers

Copy `$OUT/<step>/*` into a copy of `v3/results/registered/` and compare with the files shipped there (thresholds and rates come from sorting and counting and are deterministic given the logits; the LTS baseline can differ in the last digits across PyTorch versions). To rebuild the numbers and figures of the paper from result files, see "Rebuild the numbers of the paper" in `README.md`.
