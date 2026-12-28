# Analyses after the registered run (addenda B1 to B49)

The registered evaluation was run once from the frozen commit (see `README.md` at the top of the repository). The analyses below were added afterwards. Each is post hoc in time and is marked as such in the paper. B1 to B3 followed the first look at the registered results, and B49 corrects a description without a new run of the evaluation; B48 adds machine-checked proofs. Each other addendum was planned in a written note before it was run; the notes are kept in the authors' working repository and are available to reviewers on request. The table at the end gives the dates of the plans and of the results. The result files carry the date of the run in their names. The paper reports each analysis in the section of the supplement named in the last column (S = supplement) or in the main text.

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
| B33, B34 | Calibration on one recording day and evaluation on the other (RADIal), sweep of the gap g of the sub-block tier, temperature baseline fitted on separate recordings | `v3/pipeline/sa_cmr/addendum_radial_robustness.py` | `b33_*` | S XVI, S VIII, main text |
| B35, B36 | Vehicle detection by range band and by the share of the vehicle window that the mask covers; local temperature scaling fitted on separate recordings; the step size of the online rule on the weather streams; edge cells of several frames | `v3/pipeline/sa_cmr/addendum_radial_vehicle_detection.py`, `addendum_radial_robustness.py --analysis ltssplit`, `addendum_online_eta_tradeoff.py`, `v3/pipeline/audit/export_edge_cells.py` | `b35_vehicles_*`, `b35_ltssplit_*`, `b35_eta_*`, `b35_edge_cells_*` | S VII, S VIII, S X, S XVII, main text |
| B37, B38 | Boreas calibration drives seen or unseen in training, compared on identical frames | `v3/pipeline/sa_cmr/addendum_boreas_seen_unseen.py` | `seenunseen_*` | S IX, main text |
| B39a, B44 | Fixed grid of logits against rank-based candidates under strictly increasing score maps | `v3/pipeline/sa_cmr/addendum_radial_grid_resolution.py` | `b39a_*` | S VI, main text |
| B39b, B41 | Spread of the loss over the evaluation units (recordings, drives) | `v3/pipeline/sa_cmr/addendum_unit_distribution.py` | `b39_unit_distribution_*` | S XII |
| B40, B41 | Loss parameters chosen on a selection set with a wider grid, for selected and last-epoch checkpoints; stability of a choice made on the calibration recordings | `v3/pipeline/sa_cmr/addendum_radial_selection_stability.py` | `b40sel_*`, `b40last_*` | S XIII, main text |
| B43, B45 | Selection rule with a common yardstick, on the registered networks | `v3/pipeline/sa_cmr/addendum_radial_selection_r2.py` | `b43selected_*`, `b43last_*` | S XIII |
| B42, B47 | Ten RADIal networks trained with a selection set taken from the training recordings: registered evaluation repeated, loss parameters chosen on the selection set | `v3/pipeline/audit/make_selection_split.py`, `split_selection_exports.py`, `v3/pipeline/sa_cmr/addendum_radial_selection_threeway.py`, `run_addendum_b42.sh` | `b42_*` | S XIII, main text |
| B46, B47 | Gap g of the sub-block tier chosen on the selection recordings | `v3/pipeline/sa_cmr/addendum_radial_gap_selection.py` | `b46_*` | S XVI, main text |
| B48 | Lean 4: Proposition 5 of the supplement (parameters chosen on the calibration units), Theorem 4 Parts 2 and 3 for Learn-then-Test thresholds (the inequalities of Hoeffding and Bentkus enter as named hypotheses) | `formal/CmrFormal/SelectionStability.lean`, `LttOrdering.lean`, `LttValidity.lean` | -- | S I |
| B49 | How many cells labeled occupied on Boreas carry a lidar obstacle return; the joint threshold is the multiple-risk rule of conformal risk control | `v3/pipeline/sa_cmr/addendum_boreas_label_hits.py` | `b49_*` | main text (limitations), S XI |


`v3/pipeline/sa_cmr/run_addenda_b27_b29.sh` runs B27 to B29; it needs the environment variables named in its header.
`v3/pipeline/sa_cmr/run_addendum_b33.sh` runs B33 in the same way; `run_addendum_b35.sh`, `run_addendum_b39_b40.sh`, and `run_addendum_b42.sh` run B35, B39a with B40, and the evaluation of B42. The training of the networks of B42 needs the code of Valeo and is not included; its recipe is in the supplement (Section III).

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
| B33 | 13:03 (2026-12-27) | 13:46 (2026-12-27) |
| B35 | 14:06 (2026-12-27) | 11:53 (2026-12-28) |

For B19 to B26 the written plan precedes the run in the working note, but plan and result share one commit (23:17 and 23:51 on 2026-12-25, 00:42 on 2026-12-26), so the repository history does not show the order. B1 to B3 have no earlier plan (post hoc). For B37 to B47 the written plan precedes the run in the working note, but plans and result records share one commit (11:53 on 2026-12-28), so the repository history does not show the order. B49 was committed at 17:47 on 2026-12-28.

## Origin of the figure-frame files (B19, B20)

The two files `v3/results/addenda/figure_frame_20261225_b19.csv` and `.json` hold values derived from one frame of the RADIal dataset (Valeo): scores of our network, cell labels derived from the annotation, and a path; they hold no raw radar data and no camera image. The terms of the dataset are not stated in its repository. We wrote to the contact named there (email of 9 December 2026; a second address bounced) and opened an issue on the licence (`valeoai/RADIal#85`),. A representative of the RADIal authors has since confirmed that the data may be used and the results published. We will remove the files if the data owner asks us to.
