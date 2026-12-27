# Analyses after the registered run (addenda B1 to B32)

The registered evaluation was run once from the frozen commit (see `README.md` at the top of the repository). The analyses below were added afterwards. Each is post hoc in time and is marked as such in the paper. B1 to B3 followed the first look at the registered results. Each later addendum was planned in a written note before it was run; the notes are kept in the authors' working repository and are available to reviewers on request. The table at the end gives the dates of the plans and of the results. The result files carry the date of the run in their names. The paper reports each analysis in the section of the supplement named in the last column (S = supplement) or in the main text.

| Addendum | Question | Code | Result files here | Reported in |
|---|---|---|---|---|
| B1–B3 | How much does the annotation convention of the first meters ahead (labeled occupied, camera blind zone) change the registered cell-level rates? Extent of the zone measured on validation | `v3/pipeline/sa_cmr/addendum_blind_zone.py` | `blind_zone_cells_*` | S III, main text (ablation) |
| B4–B5 | Recalibration with the loss and the metrics restricted to 9–50 m | `v3/pipeline/sa_cmr/registered_radial_nearzone.py` | `nearzone_*` | main text (ablation, last columns) |
| B6, B8 | Health gate switched off on the weather drives (prediction P4.4 of the design) | `v3/pipeline/sa_cmr/addendum_gate_off.py` | `g3_gate_off_rows_*` | S X |
| B7, B8 | Collision probability against the reachability event H (prediction P5.4) | `v3/pipeline/sa_cmr/addendum_p54.py` | `p54_*` | S XI |
| B9, B10 | Last-epoch checkpoints, which involve no selection on the calibration data | `v3/pipeline/sa_cmr/prepare_last_epoch_runs.py`, `run_last_epoch_export.sh`, `addendum_lastepoch_val_loss.py` | `lastepoch_*` | S XIII |
| B11, B13 | Forward lattice planner instead of A\* | `v3/pipeline/sa_cmr/run_addendum_lattice_bootstrap.sh` (calls `registered_radial_tn3_tn5.py`) | `b11_lattice_*` | S XII |
| B12, B13 | Per-recording losses and two-level bootstrap intervals of the unit rules | `v3/pipeline/sa_cmr/addendum_unit_bootstrap.py` | `b12_*` | S XII, main text (unit table) |
| B14, B16 | Calibration on the ten clear extra drives that the networks never saw (Boreas) | `v3/pipeline/sa_cmr/addendum_boreas_unseen10.py` | `unseen10_*` | S IX |
| B15, B16 | Cluster weight: kappa and c_min around the registered values (Boreas) | `v3/pipeline/sa_cmr/addendum_boreas_cluster_ablation.py` | `cluster_*` | S XVII |
| B17, B18 | Within-recording autocorrelation of the frame loss, used to choose the gap g | `v3/pipeline/audit/acf_by_recording.py` | `acf_within_val_*` | S XVI |
| B19, B20 | Qualitative figure of one RADIal test frame | `v3/pipeline/audit/export_figure_frame.py` | `figure_frame_*` | main text (Fig. 2) |
| B21, B22 | Time per frame of the added components | `v3/pipeline/audit/measure_latency.py` | `latency_*` | S V, main text |
| B23, B25 | Diagnostics of the calibration units: differences between units, drift in time, agreement between networks | `v3/pipeline/audit/exchangeability_diagnostics.py` | `exchangeability_*` | S II, main text |
| B24, B26 | Clearance greater than zero and collisions on the segments between path cells | `v3/pipeline/audit/clearance_swept_check.py` | `clearance_swept_*` | S XI, main text |
| B27, B30 | Loss parameters r0 and mu chosen on a selection set of 6 recordings, threshold calibrated on the other 12 (RADIal, last-epoch networks) | `v3/pipeline/sa_cmr/addendum_radial_selection_split.py` | `b27_selection_*` | S XIII, main text |
| B28, B31 | Front-edge term switched off, and uniform cell loss, on Boreas (lidar labels) | `v3/pipeline/sa_cmr/addendum_boreas_edge_ablation.py` | `b28_edge_*` | S XVII, main text |
| B29, B32 | Loss of the online rule over the first minutes of a weather stream, and coverage of the sensor-health gate | `v3/pipeline/sa_cmr/addendum_online_short_horizon.py` | `b29_*` | S X, main text |

`v3/pipeline/sa_cmr/run_addenda_b27_b29.sh` runs B27 to B29; it needs the environment variables named in its header.

The numbers of every addendum in the paper are generated from these files by the scripts of `v3/paper/` (`make_numbers.py`, `text_numbers.py`, `gen_*.py`).

## Dates of the plans and of the results

Commit times (UTC+7) in the authors' working repository, 2026-12-25 unless stated. For B4 to B17 the plan and the result were committed separately, and the plan came first.

| Addendum | Plan committed | Result committed |
|---|---|---|
| B4 | 06:12 | 08:05 |
| B6, B7 | 08:36, 08:37 | 09:12 |
| B9 | 10:05 | 11:55 |
| B11, B12 | 12:29 | 13:04 |
| B14, B15 | 14:05 | 16:04 |
| B17 | 16:33 | 16:38 |
| B27 to B29 | 08:22 (2026-12-27) | 10:12 (2026-12-27) |

For B19 to B26 the written plan precedes the run in the working note, but plan and result share one commit (23:17 and 23:51 on 2026-12-25, 00:42 on 2026-12-26), so the repository history does not show the order. B1 to B3 have no earlier plan (post hoc).

## Origin of the figure-frame files (B19, B20)

The two files `v3/results/addenda/figure_frame_20261225_b19.csv` and `.json` hold values derived from one frame of the RADIal dataset (Valeo): scores of our network, cell labels derived from the annotation, and a path; they hold no raw radar data and no camera image. The terms of the dataset are not stated in its repository. We wrote to the contact named there (email of 9 December 2026; a second address bounced) and opened an issue on the licence (`valeoai/RADIal#85`), and have received no answer. We will remove the files if the data owner asks us to.
