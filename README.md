# Conformal Risk Control for Automotive Radar Occupancy Grids Under Temporal Dependence and Weather Shift

Code, registered design, and results of the paper by Trong-Minh Hoang, Thanh-Long Tran, Minh-Hoang Nguyen, Yibeltal F. Alem, and Trong-Hieu Dinh.

A threshold on the score of a learned radar occupancy grid is chosen by conformal risk control with a range-weighted loss that includes the front
edge of obstacles, a joint threshold for occupancy and vehicle labels, an explicit choice of calibration unit (recordings or drives carry the
guarantee, gapped sub-blocks do not), an unclipped delayed online update, an unlabeled fallback, and a reachability loss on a corridor for planning.
Experiments use RADIal and Boreas. The design and the predictions were written before the test split was opened and frozen in a tagged commit of the authors' working repository; the design document is in `v3/plan/DESIGN_TN1_TN6.md` (public copy, see its first lines).

## Contents

| Folder | Content |
|---|---|
| `v3/plan/` | the registered design (`DESIGN_TN1_TN6.md`, Vietnamese, public copy), the registered configuration (`config_prereg.yaml`), the calibration core (`sa_cmr_core.py`), and the freeze manifest restricted to the files that are unchanged since the freeze (`FREEZE_MANIFEST.sha256`) |
| `v3/pipeline/sa_cmr/` | baselines, drivers of the registered run (`run_registered_all.sh`, `README_registered.md`), analyses added after the freeze (`addendum_*.py`, `registered_radial_nearzone.py`), and the known-answer tests of every script (`tests/`) |
| `v3/pipeline/boreas_extra/`, `v3/pipeline/audit/` | export of logits for the additional Boreas drives, integrity checks, and their tests |
| `v3/results/registered/` | result files of the registered run |
| `v3/results/addenda/` | results of analyses made after the registered run (marked post hoc in the paper) |
| `v3/results/splits/` | lists of the frames and drives of every split (identifier and index lists only, no data), with `MANIFEST.json` |
| `v3/results/` (other folders) | the few pilot and simulation files that numbers of the paper read |
| `v3/paper/` | scripts that build every number and figure of the paper from the result files (`make_numbers.py`, `text_numbers.py`, `make_figures.py`, `gen_*.py`, specifications) and their tests |
| `formal/` | Lean 4 formalization of the finite-sample arguments |
| `Code/radar_missctl/` | data preparation, network training and logit export for RADIal and Boreas; only the commands `download-boreas`, `prepare-boreas`, and `train` of `main.py` belong to this release |

Each release of this repository is archived on Zenodo with identical content (concept DOI, which always points to the latest release): [doi:10.5281/zenodo.25650107](https://doi.org/10.5281/zenodo.25650107).

## Datasets

The datasets are not redistributed. Get them from their authors.

| Dataset | Where | Terms |
|---|---|---|
| RADIal (Valeo) | https://github.com/valeoai/RADIal | set by its authors |
| Boreas (University of Toronto) | https://www.boreas.utias.utoronto.ca and https://registry.opendata.aws/boreas/ | CC BY 4.0 |

The FFT-RadNet code and the beamforming calibration table of RADIal belong to Valeo and are not part of this repository; `Code/radar_missctl/missctl/model/valeo_fftradnet.py` loads the network from a checkout that you obtain yourself.

**One frame of RADIal.** The two files `v3/results/addenda/figure_frame_20261225_b19.csv` and `.json` hold values derived from one frame of the RADIal dataset (Valeo): scores of our network, cell labels derived from the annotation, and a path; they hold no raw radar data and no camera image. The terms of the dataset are not stated in its repository. We wrote to the contact named there (email of 9 December 2026; a second address bounced) and opened an issue on the licence (`valeoai/RADIal#85`),. A representative of the RADIal authors has since confirmed that the data may be used and the results published. We will remove the files if the data owner asks us to.

**Boreas labels.** On Boreas, a cell labeled occupied is a cell that the lidar did not observe as free, not necessarily a measured obstacle (addendum B49). Where a comment in a frozen file says otherwise, this note applies.

## Install

Python 3.12. `pip install -r requirements-v3.txt` (PyTorch is needed only for the learned baselines, their tests, and training).

## The freeze and this copy

The design, the predictions, and the registered code were frozen in the commit tagged `v3-freeze-20261225` of the authors' working repository before the test split was opened; the SHA-256 of its full manifest is `bbc8549209ecc243ce279fe2edfdc75dce9da601bbeeed28899ed9695d7e2b6e`. `sha256sum -c v3/plan/FREEZE_MANIFEST.sha256` checks the files of this copy that are identical to the frozen ones. The other frozen files differ in this copy, and only in these ways:

- English versions of `sa_cmr_core.py`, `sa_cmr_pipeline.py`, `sa_cmr_stats.py`, `baselines_g1_g2.py`, and `config_prereg.yaml`: comments, docstrings, one error message, and text values were translated from Vietnamese. The code and the numerical configuration are identical; the build of this repository compared the syntax trees and the keys and numbers of the configuration.
- Generic default paths in `run_registered_all.sh`, `run_addendum_lattice_bootstrap.sh`, and `run_addendum_unseen10_cluster.sh` (the lab's folders were replaced by `PROJECT`, `DATA`, and `python3`).
- `v3/plan/DESIGN_TN1_TN6.md` is an English public copy of the design without sections 15 to 19 (related work and submission); the registered content is unchanged.
- Seven scripts of `v3/paper/` changed after the freeze: `gen_ablation_spec.py`, `gen_boreas_spec.py`, `gen_offline_spec.py`, `gen_plan_spec.py`, `gen_shift_spec.py` (entries and columns added for analyses made after the registered run), `make_numbers.py` (median aggregation), and `make_figures.py` (qualitative and redesigned figures). They select and format cells of result files and change no registered result.

## Rebuild the numbers of the paper (CPU, seconds)

```bash
cd v3/paper
python3 make_numbers.py $(ls numbers_spec_*.yaml | grep -v _pilot) --stage registered --out /tmp/numbers_v3.tex
python3 text_numbers.py --out /tmp/numbers_text.tex
diff <(tail -n +2 /tmp/numbers_v3.tex) <(tail -n +2 tables/numbers_v3.tex) && diff /tmp/numbers_text.tex tables/numbers_text.tex   # the first line of the first file is a time stamp
```

Figures: `python3 make_figures.py --stage registered` (matplotlib).

## Tests

Known-answer tests of the code that makes the numbers (`tests/` folders of `v3/pipeline/sa_cmr`, `v3/pipeline/audit`, `v3/pipeline/boreas_extra`, and `v3/paper`; no dataset is needed):

```bash
cd v3/pipeline/sa_cmr && ./run_tests.sh      # set TORCH_PY and VENV_SITE for your machine, see the header of the script (about 3 minutes)
cd ../audit && python3 -m pytest tests && cd ../boreas_extra && python3 -m pytest tests && cd ../../paper && python3 -m pytest tests
```

The tests of the scripts that need PyTorch fail instead of being skipped when PyTorch is missing.

## Formal verification

`MATHLIB_PROJECT=/path/to/built/lake/project formal/check.sh` (see `formal/README.md`).

## Run the registered evaluation again

`v3/pipeline/sa_cmr/README_registered.md` gives the steps, including how to freeze your own copy; it needs the logits of the networks, which come from the datasets above and from training (`Code/radar_missctl`).

## Cite

See `CITATION.cff`. Licence: BSD 3-Clause (`LICENSE`).
