# Design of experiments TN1–TN6 (SA-CMR, v3)

Public English copy of the design document. Compared with the authors' original (in Vietnamese), sections 15 to 19 (reading of related work, positioning, submission target) and references to internal documents are left out; the numbering is kept. The registered content (sections 1 to 11, 24, 25) and the predictions are unchanged. The original, whose hash is in the freeze manifest, is in the authors' working repository; the SHA-256 of the full manifest is given in `README.md`. This file differs from the original, so it is not in the manifest of this repository.

Sources of the design: `config_prereg.yaml`, `sa_cmr_core.py`, and the Lean verification in `formal/`.

## 1. General setting

**Input (the existing logit format, not `.npz`).** Each network and seed has one folder: `{val,test}_logits.npy` float32 [N,H,W] (row 0 = nearest), `{val,test}_labels.npy` uint8 [N,H,W], `frame_ids_{val,test}.txt`; optionally `_valid.npy`, `_speed.npy`. The score is s = logit. RADIal vehicle points come from `labels.csv` (R, A) and are mapped to a cell with s = −1 (`row = floor(R/0.402)`, `col = floor(112 − A/0.4)`). Boreas: grid 128×224, 0–50 m, ±50°; the file layout was not yet confirmed (section 9).

**Data split.** RADIal: val 1666 frames / 18 recordings, test 1659 frames / 16 recordings (20 contiguous segments: the block split cuts some recordings; val and test share no recording; checked 2026-12-24); thresholds are learned on val only, and the test split is run once for each registered configuration. Boreas (updated 2026-12-24, sections 23 and 24): the full leave-one-drive-out (LODO) protocol with n = 24 is the main protocol for TN3 and TN5; TN4 uses the stratified networks (trained only on the 10 nominal drives, never on the weather drives) and the 15 weather drives; cross-day is used only for the TN6 pilots on val.

**Calibration units (option C, two tiers).**
- **Tier 1 (main, with a guarantee):** each RADIal recording (each Boreas drive) is one unit. This is the only level at which exchangeability of units is still plausible. Feasibility needs n ≥ 1/α − 1; with 18 val recordings, α ≥ 1/19 ≈ 0.053. Main α_safe: {0.06, 0.08, 0.10}.
- **Tier 2 (practical, not a guarantee):** sub-blocks with a buffer, L = 20, no limit on the number of blocks per recording, blocks shorter than L dropped. **Main configuration g = 15** (46 units on val, α ≥ 0.0213), α_safe {0.03, 0.04}; g is chosen by the pre-registered ACF rule (TN3, part B). **Sensitivity configuration g = 10** (53 units, α ≥ 0.0185), α_safe {0.02, 0.03, 0.04}, reported in full in the supplement. The paper calls it a practical method; the evidence is the empirical violation rate of TN3 part C, not the 4β(g) bound.
- α_safe = 0.01 is dropped from every table (infeasible in every configuration).

**Autocorrelation (RADIal val, FFT-RadNet seed 2026, ROI 0–50 m, 2026-12-24).** ACF of the frame loss at the frame-level CRC threshold: lag 1: 0.75; 5: 0.48; 10: 0.36; 15: 0.31; 20: 0.34; 30: 0.19; 40: 0.14; 60: 0.16 (α = 0.04; α = 0.08 gives higher values: 0.38 at lag 15, 0.29 at lag 60). The ACF does not fall to ≤ 0.1 before lag 60. A large part is the difference between recordings (global mean removed), which a buffer cannot cut. Consequence: two sub-blocks of one recording are not exchangeable, the 4β(g) bound of Theorem 2 has no quantitative content on these data, and the main g is chosen by the within-recording ACF rule (TN3 part B); g = 10 is kept as a sensitivity value, not by the ACF.

**Actual number of units on the 18 val recordings** (recording lengths: 11, 41, 290, 8, 228, 108, 179, 208, 5, 56, 31, 69, 75, 25, 1, 38, 110, 183; computed with `build_gapped_subblocks` itself):

| (L, g, M_max) | units | full-length L | smallest feasible α (full n) |
|---|---|---|---|
| 20, 15, 6 (earlier configuration) | 48 | 44 | 0.0222 |
| 20, 15, unlimited | 50 | 46 | 0.0213 |
| 20, 10, unlimited (sensitivity) | 57 | 53 | 0.0185 |
| 20, 15, unlimited (main) | 50 | 46 | 0.0213 |
| 20, 0, unlimited | 79 | 75 | 0.0132 |
| 10, 10, unlimited | 86 | 83 | 0.0119 |

Consequence: with the earlier (20, 15, 6), α = 0.02 is infeasible (44 units of the same length, 49 needed) and α = 0.01 is infeasible in every configuration (99 needed). The main configuration (20, 15, unlimited, short blocks dropped) gives **46 units**: α = 0.02 is infeasible, α ≥ 0.0213. The sensitivity configuration (20, 10) gives **53 units**, and α = 0.02 is feasible with a thin margin (49 needed). When an (α, unit) pair is infeasible, γ̂ = −∞ (everything masked) and P_FA = 1; the result is valid but is left out of P_FA comparisons.

**Statistics.** Two-level bootstrap (B = 2000) over (seed, unit); paired permutation test at the unit level (10 000 draws), Holm correction within each family (one family = one table, one α), with d_z. Seed 2026. Confidence intervals are rounded outward.

**Code and output.** Every core computation calls `sa_cmr_core`; the glue is `v3/pipeline/sa_cmr/sa_cmr_pipeline.py`. Every result file has a time stamp and is never overwritten. Numbers in the paper are generated as macros. Runs on CPU from logits; no GPU is needed.

## 2. Analysis "simulate first"

| TN | Is a prior simulation useful? | Reason and action |
|---|---|---|
| TN1 | Not needed | Invariance is a deterministic identity; checked by known-answer tests. |
| TN2 | Yes, small | Simulate feasibility and sample size (the table of section 1 is part of this). Add a simulation of vehicle labels outside the mask to show that sampling noise at n ≈ 40 can miss α_veh even when the theory is right. |
| TN3 | **Mandatory, run first** | The Monte Carlo is part of the measurement; a two-state Markov chain has a closed-form β(g), so the 4β(g) bound can be checked and the region where it is informative can be shown. |
| TN4 | Yes | Theorem 3 is deterministic: simulate synthetic sequences (including the counterexample of `clip`) and check the bound before touching Boreas; code that produces conclusions must have tests. |
| TN5 | Yes, small | Check H(γ) found by bisection against brute force on a small grid; check the size of the cost. |
| TN6 | Not needed | A parameter sweep is an exploratory measurement; cell positions follow a fixed table and are not chosen by simulation. |

The validity domain of each simulator is recorded at each TN; results outside it are only hypotheses. A simulation does not replace a measurement.

## 3. TN1: calibration invariance and comparison of architectures (Lemma 1)

**Goal.** Check Lemma 1: γ̂_joint(h∘s) = h(γ̂_joint(s)) with identical masks; compare networks at absolute α.

**Procedure.**
1. For each (network, seed, α), compute γ̂_safe, γ̂_veh, γ̂_joint from the original logits and from h∘s with h ∈ {sigmoid, tanh, cube, exp(x/8)} computed **in float64** (a float32 sigmoid saturates and creates ties, which break "strictly increasing").
2. Count the cells that differ between the two masks on test; measure |γ̂(h∘s) − h(γ̂(s))|.
3. RADIal: FFT-RadNet and RA-U-Net, 5 seeds each; Boreas: U-Net w12/24/48 and LogReg. At α_safe of tier 1 ∈ {0.06, 0.08, 0.10} and tier 2 ∈ {0.03, 0.04} with g = 15, plus {0.02} with g = 10 (sensitivity) (RADIal); Boreas {0.04, 0.08, 0.12} (feasibility not yet checked, section 9). Report P_M, P_FA, the realized ratio P_M/α, and the number of units.

**Registered predictions.**
- P1.1 (deterministic): the number of cells that differ between the two masks is 0 and the threshold difference is < 1e-6 for every (network, seed, α, h). A nonzero count is a code error or a tie, not evidence against the lemma; report the number of ties.
- P1.2: for each network and tier, the mean test P_M does not exceed α in the sense that the 95% bootstrap interval has a lower bound ≤ α. A single run above α is acceptable (the theorem is about the expectation); report the share of configurations above.
- P1.3 (descriptive, no registered direction): P_FA at the same α differs between networks; report the order and the Holm p, and do not claim that one network is better.

**Known-answer tests.** h = identity gives the same result as no transformation; a non-strictly-increasing h (rounding) must be detected by counting ties.

## 4. TN2: ablation V0→V4 and dual labels (Theorem 1)

**Variants** (RADIal, ROI 0–50 m main, full 0–103 m for comparison):
V0 = CRC with the uniform cell loss (v2); V1 = V0 + ROI; V2 = V1 + range weights exp(−r/r0); V3 = V2 + front edge by clusters (β ∈ {0.5, 1.0}); V4 = V3 + joint threshold of the dual labels (α_veh ∈ {0.10, 0.15, 0.20}). Run at tier 1 (main) and tier 2. V0–V3 have one threshold; V4 is min(γ_safe, γ_veh).

**Measures.** P_M (uniform) and the realized L^safe, vehicle miss rate (each vehicle point, 5×5 window), P_FA, split into `Near` (≤ 15 m) and `Mid`; split of vehicles inside the label (63%) and outside it (37%), and the share of frames in which the vehicle branch binds (`veh_binding`).

**Registered predictions.**
- P2.1 (deterministic): γ_joint ≤ γ_safe, so P_FA(V4) ≥ P_FA(V3) and vehicle miss(V4) ≤ vehicle miss(V3) on every frame. A violation is a code error.
- P2.2 (corrected 2026-12-24 after the val pilot): the guarantee is stated only for **tier 1** (unit = recording): the expected vehicle miss of V4 over the recordings that contain vehicles is ≤ α_veh (the confidence interval does not clearly exceed it). At **tier 2** (sub-blocks) there is no guarantee; the share of splits that violate is reported as a measurement. The val pilot (random 12/6 recording splits, 200 times, 5 + 5 networks) gave for tier 1: 0.014 to 0.123 against α_veh = 0.10 and 0.20 (met); tier 2 with α_safe = 0.08, α_veh = 0.20: 0.219 (FFT-RadNet) and 0.196 (U-Net), share of violating splits 0.3–0.55 (slightly above, as expected without a guarantee).
- P2.3 (corrected 2026-12-24 after the val pilot; the earlier text gave a threshold of 0.20 at α_safe = 0.06 and 0.04, which is infeasible with 12 calibration recordings and not met at α = 0.04: 0.19 for V3a, 0.09–0.2 for V0–V2): the vehicle miss of V0–V3 **grows with α_safe** and exceeds 0.20 from α_safe ≥ 0.08 (tier 2, FFT-RadNet: 0.53–0.75) or α_safe ≥ 0.10 (tier 1: 0.23–0.50 for V1, V3a). Anchor from v2: 63% of the vehicle points lie in a cell labeled occupied, and 32% of vehicles are missed at the cell threshold. If this is wrong on test, the statement "camera labels miss vehicles, so a vehicle branch is needed" is weakened and reported as such. Procedure: the prediction was corrected after seeing val and before opening test; dated.
- P2.4: the vehicle branch binds (γ_veh < γ_safe) in most frames at α_veh = 0.10 and in fewer at α_veh = 0.20 (monotone in α_veh).
- P2.5 (descriptive): the effect of β on the realized L^safe and on P_FA; no direction claimed.

**Risk.** At tier 1 there are at most 18 units, the number of units with vehicles is ≤ 18 and may be smaller; if it is < 1/α_veh − 1 (α_veh = 0.10 needs 9; 0.15 needs 6; 0.20 needs 4), then γ_veh = −∞ and the case is reported as infeasible, not dropped. The simulation of vehicle labels outside the mask (section 2) shows the sampling noise before the measurement.

## 5. TN3: autocorrelation, buffered sub-blocks, Monte Carlo of the 4β(g) bound (Theorem 2)

**Part A: Monte Carlo (run first).** Symmetric two-state Markov chain with persistence λ ∈ {0.5, 0.8, 0.9, 0.95, 0.99}, κ = 2λ − 1, Bernoulli loss that depends on the state. For this chain, β(g) ≤ |κ|^g / 2 (equality when the observation is the state). R = 18 independent recordings with the lengths of RADIal val, g ∈ {0, 1, 5, 10, 20, 40}, L = 20, α ∈ {0.04, 0.08}. Each cell has ≥ 20 000 repetitions, and the Monte Carlo error is reported.
- P3.1 (true by the theorem, checked in practice): the excess E[L_{n+1}] − α ≤ 4(n−R)/(n+1)·β(g) + 3 SE in every cell.
- P3.2: the bound is informative (4β(g) < α) only when |κ|^g < α/2; for example λ = 0.95, g = 15 gives 4β ≈ 0.41 ≫ α. This result is registered as an **honest limit**: for slowly changing scenes, the sub-block guarantee has no quantitative content.
- P3.3: the realized excess is orders of magnitude below the bound in every cell (the bound is loose); report the ratio.

**Part B: autocorrelation on val (measured 2026-12-24, 10 RADIal networks, val only).** The global ACF does not fall to ≤ 0.1 up to lag 60, so the earlier rule was dropped. **Registered rule:** g is the smallest value for which the within-recording ACF (each recording's mean removed), averaged over the 10 networks, is ≤ 0.10 at both α = 0.04 and 0.08. Measured values (mean of 10 networks; α = 0.04 / 0.08): g = 10: 0.16 / 0.18; 12: 0.13 / 0.14; **15: 0.09 / 0.10**; 18: 0.08 / 0.11; 20: 0.06 / 0.09; 25: 0.02 / 0.05. The rule gives g = 15 (main configuration). g = 10 is kept as the sensitivity value because α = 0.02 is feasible only there. The min–max range between networks at g = 15 is still 0.01–0.17, larger than the difference between g = 10 and 15; the global correlation (differences between recordings) remains at 0.3–0.4 at lag 20 and does not change with g.
- P3.6: the ACF with each recording's mean removed is smaller than the ACF with the global mean removed at every lag ≥ 10 (the slow correlation is mostly due to recordings). If wrong, it is recorded.

**Part C: comparison of units, on val only (test kept locked; decided).** Randomly split the 18 val recordings into 12 calibration / 6 evaluation, 200 times; compare Frame (g = 0, L = 1), adjacent Block (g = 0, L = 20), Gapped g ∈ {10, 15, 20, 25} (L = 20; g = 15 is the main), and Whole recording (tier 1). This is the only empirical evidence for tier 2. Measures: the share of splits in which the evaluation P_M > α, the mean P_M, P_FA, and the feasibility rate. α ∈ {0.08, 0.12} for tier 1 (12 units need α ≥ 0.077) and {0.04, 0.08} for tier 2 (about 30 blocks for g = 15, α ≥ 0.03).
- P3.4: the violation rate of Frame ≥ that of Gapped ≥ that of Whole recording at every α (autocorrelation makes Frame optimistic). If Gapped violates clearly more than α allows (clarified 2026-12-24: the mean evaluation P_M over the splits is > 2α at a registered α; the share of splits above α is only reported and is not a criterion, because the theorem is about the expectation), tier 2 is downgraded to "not recommended" in the paper.
- P3.7 (robust to g): the conclusion of P3.4 is the same at g = 10 and g = 15. If it differs, it is recorded as "sensitive to g" and is not promoted to a main conclusion.
- P3.5: P_FA(Gapped) ≥ P_FA(Frame) (fewer units, so more conservative); report the difference.

## 6. TN4: unclipped ACI, health gate, Mode 2 (Theorem 3, Boreas)

**Streams.** 10 LODO + 10 weather drives in time order, 2 Hz, α_safe ∈ {0.04, 0.08, 0.12}, η = 0.02, a grid of 400 candidates fixed offline, Δ ∈ {0, 1, 10, 40}. The health-gate threshold is learned **on train only** (quantiles 0.005 / 0.995 of the share of occupied cells within 15 m). Three drives with faulty lidar labels (`01-26`, `11-28`, `07-20`) test the gate; the rain drive with a firmware change `10-26` uses the correct resolution (0.04381 m) and is reported separately.

**Compared methods** (G3): static γ̂_nom; always-on γ̂_fb (ρ_safe = 2.2); Mode 2 with the entropy only; Mode 2 with the multi-feature D_t; clipped ACI; unclipped ACI; oracle per drive. Auxiliary: concatenate hard RADIal recordings into a stream for ACI with dual labels (**exploratory**: RADIal is not one continuous drive).

**Registered predictions.**
- P4.1 (deterministic, mandatory): for unclipped ACI, the mean loss over the set of clean frames is ≤ α + 1/(η|U|) + (Δ+1)(1−α)/|U| in **100%** of (drive, α, Δ), both sides by Part 1 of the theorem. A violation is a code error. Report the slack (with |U| = 1000, α = 0.08, Δ = 10: bound = α + 0.060).
- P4.2 (deterministic): P_FA(Mode 2) ≤ P_FA(always-on γ̂_fb) and P_M(Mode 2) ≥ P_M(always-on) on every frame, because γ_fb ≤ γ_nom and Mode 2 only lowers the threshold when the trigger fires.
- P4.3: the counterexample of `clip` (α = 0.02, η = 0.05, Δ = 0) is reproduced exactly: q2 = 0.001, a two-frame cycle, mean 0.50. On real data, clipped ACI exceeds the bound of P4.1 on at least one drive with a faulty gate when the gate is off; unclipped never exceeds it. (If clipped ACI exceeds it on no drive, this is recorded as "the counterexample does not appear on real data".)
- P4.4: with the gate off, on the snow / faulty-lidar drives, P_FA is higher than with the gate on by at least 0.10 (absolute) on ≥ 2 of 3 drives; with the gate on, P_M/α does not exceed the bound of P4.1. The basis of the 0.10 threshold is a guess, stated as such.
- P4.5: the multi-feature Mode 2 lowers P_M/α against static on ≥ 70% of the drives with ρ > 1 (anchor: rain 2.19) and keeps the sunny-day P_FA below always-on γ̂_fb (implied by P4.2).
- P4.6 (honest limit): on drive `03-09` (silent shift), Mode 2 fires on < 20% of the frames while P_M/α > 1.5; reported as a limitation, and the trigger is not adjusted after seeing it.
- P4.7: P_M/α grows (does not fall) with Δ on the rain drives: P_M(Δ = 40) ≥ P_M(Δ = 0).

**Simulation first.** Synthetic sequences with step shifts and interleaved "hard" frames, run with clipped and unclipped ACI; check P4.1 and the counterexample before using Boreas. Domain: loss in [0, 1], monotone grid, fixed delay.

**Mode 2 has no guarantee on the false-alarm level** when validation frames are autocorrelated; report the actual firing rate on val and on a sunny drive as measurements, not as guarantees.

## 7. TN5: corridor and planning (Theorem 4)

**Design.** Project the polar scores to a 0.5 m Cartesian grid by **nearest neighbor** (it keeps the order, so the calibration invariance still holds; bilinear interpolation is forbidden because it breaks the invariance). Points outside the field of view: score −∞ (free), a label without obstacle, and excluded from K. The corridor K, the start region S (first 2 m of K, |y| ≤ 1 m), and the goal G (last 2 m of K) are defined only by fixed geometry, independent of s and y.
- **RADIal (corrected 2026-12-24 after the val pilot):** the RADIal label "occupied" means "not annotated free" (free labels come from the camera), not an obstacle. 0–6 m ahead is always occupied (the camera is blind near the vehicle; the radar has a minimum range and a near field), so the corridor starts at x₀ = 9 m (share of occupied cells at 9–12 m, central lane: 0.001). Main: D_stop = 25 m, half width 3 m (one lane); sensitivity: D_stop = 35 m, half width 6 m (30–60% of the cells outside the lane are occupied because of sidewalks, parked cars, buildings). With x₀ = 0 (the earlier configuration) the start region is occupied in 100% of the frames and Found ≈ 0 for every masking rule, so that configuration was dropped.
- **Boreas (main for conclusions about collision):** lidar labels are measured obstacles; x₀ = 0, D_stop ∈ {25, 35} m, half width ∈ {3, 6} m; only 0.9% of the start region is occupied and 13% of the corridor.
- Two planners: A* (8 neighbors) and Lattice (one row ahead, offset ≤ 2 cells). α_c ∈ {0.05, 0.10, 0.20}, LTT δ = 0.10 for the "Direct Planner LTT" baseline. Every planner is confined to K (the class covered by Theorem 4).

**Computational efficiency.** H(γ) is monotone and binary, so each frame has a transition threshold γ*_i; it is found by bisection on the candidate grid (about 11 BFS runs per frame instead of 1600). Test: agreement with brute force on a small grid.

**Measures.** P_FA, the success rate, two separate columns Pr{Found ∧ Coll} and Pr{Coll | Found}, and the slack Pr{Coll}/Pr{H = 1}. "Coll" = the path touches a cell labeled occupied within d_min; missed labels (37% of the vehicles are outside the RADIal label) are inherited here and must be stated.

**Registered predictions.**
- P5.1 (deterministic): P_FA(γ̂_{K,G}) ≤ P_FA(γ̂_K) ≤ P_FA(γ̂_H) on every frame, every α_c, for both CRC and LTT (numerical check for LTT, since Lean does not prove it).
- P5.2 (theorem): Pr{Found ∧ Coll} ≤ α_c in expectation for every K-confined planner; the confidence interval does not clearly exceed it.
- P5.3: the K,G threshold is wider than H (less masking), but Pr{Coll | Found} may be higher than that of H; report both columns and do not choose the better-looking one.
- P5.4 (anchor from v2: the path bound is tighter than the event "any cell missed"): Pr{Coll} ≤ Pr{H = 1} always holds; the slack is a registered measurement without a threshold.
- P5.5: record the part that is not covered: a planner that leaves K has no guarantee.

## 8. TN6: robustness, label loss, five splits

**Sensitivity sweep (one parameter at a time, around the registered center, on val only):** r0 ∈ {15, 25, 40}, μ ∈ {0, 0.25, 0.5, 0.75}, β ∈ {0, 0.5, 1}, c_min ∈ {1, 2, 4}, G ∈ {400, 1600, 6400}, η ∈ {0.01, 0.02, 0.05}, τ_D by δ_trig ∈ {0.01, 0.05, 0.10}, K_hold ∈ {10, 40, 80}. **Robustness criterion (registered):** the conclusions C1 (P2.1, P2.2), C2 (P4.1), and C3 (P5.1) do not change over the whole grid; if a parameter reverses a conclusion, it is recorded as "sensitive".

**Label loss.** Randomly drop a share ε ∈ {0, 0.1, 0.2, 0.4} of the occupied cells from the labels at calibration, and measure on the full labels.
- P6.1 (deterministic, by the v2 appendix): true P_M ≤ label P_M + ε(1 − label P_M); equality when every dropped cell is missed.
- P6.2 (descriptive): the weighted L^safe is more sensitive than the plain P_M to label loss at the edge; no direction registered.

**Five RADIal splits.** `split3001..3004` and the standard split; report the distribution of P_M/α and P_FA; P6.3: the mean P_M over the five splits does not exceed α in the bootstrap interval.

## 9. Decisions

Decided (2026-12-24, option C): (1) two unit tiers, tier 1 is the recording, tier 2 is the sub-block (L = 20, short blocks dropped, no limit on the number of blocks): **main g = 15** (α_safe {0.03, 0.04}, by the within-recording ACF rule), **sensitivity g = 10** (α_safe {0.02, 0.03, 0.04}); α_safe = 0.01 is dropped, α = 0.02 exists only in the sensitivity configuration; Holm is computed separately for each g; (2) short blocks are dropped (matches the config `drop_short`); (3) TN3 part C uses val only, test stays locked.

Still open:
1. **Boreas logit layout** (read on the compute machine on 2026-12-24; consequences still to decide):
   - Logits are in `data_boreas_crossday/runs/seed2026..2030` (5 seeds) and `data_boreas_lodo/<drive>/runs/seed2026` (10 drives, **one seed only**), with the same `.npy` layout as RADIal: `{val,test}_{logits,labels,speed}.npy` (float32/uint8/float32, [N,128,224]) and `frame_ids_{val,test}.txt`. There is no `*_valid.npy`; the mask `observed.npy` (bool, [N,128,224]) is in the data folder and must be joined by `frame_ids`.
   - Frame id: `boreas-2021-04-08-12-44-000_1617900271271733` (drive, index of the 40-frame block, time stamp in μs; step 0.5 s = 2 Hz). Grid 128×224, 0–50 m, ±50°; the range resolution per drive is in `meta.json` (`range_res_by_sequence`).
   - Cross-day: val = 2 drives (05-13, 08-05; 4450 frames), test = 2 drives (06-17, 09-07; 4258 frames). LODO: each drive is held out as test (for example 04-08: 1839 frames), val consists of blocks of the 9 other drives (3825 frames).
   - **Weather drives: logits already exist** (this corrects an earlier statement; `data_boreas_shift/` only holds input data, and the logits are on the data disk `DATA/`): `logits_boreas_shift_20261206_112817/` (7 drives: 01-26, 03-09, 04-29, 09-14, 10-26, 11-06, 11-28) and `logits_boreas_rain_20261206_112817/` (3 drives: 06-29-18-53, 06-29-20-43, 07-20-17-33), 5 seeds each, 10 weather drives in total, as planned. Each seed has `test_*` (the whole drive) and `val_*` (4185 frames, the val of the stratified split `data_boreas`). The folders `logits_boreas_t4_*` are subsets for TN4; `boreas_project/shift_logits/nominal/` holds the logits of the 10 nominal drives.
   - **Feasibility consequence (tier 1 on Boreas):** cross-day val has only 2 drives, so unit = drive is infeasible (n ≥ 1/α − 1 ≥ 7 at α = 0.12). LODO val has 9 drives: α ≥ 0.1, only α = 0.12 is feasible. Unit = 40-frame block (≈ 111 blocks in cross-day, ≈ 96 in LODO) is feasible for all three α but is tier 2 (adjacent blocks of the same drive, not exchangeable): on Boreas a guarantee exists only at tier 1 with α = 0.12 on LODO. **To decide:** treat the Boreas results at α ∈ {0.04, 0.08} as practical (tier 2) like RADIal, or download more drives for the calibration pool (analysis 2026-12-24 in section 9a).

1a. **Additional Boreas data (analysis 2026-12-24, not yet downloaded).** The public bucket `s3://boreas` (CC BY 4.0) has 44 sequences from 2020-11 to 2021-11 with radar + lidar + the same structure; 20 are used so far (10 nominal + 10 weather). 24 sequences are unused: 2020-11-26-13-58, 2020-12-01-13-26, 2020-12-04-14-00, 2020-12-18-13-44, 2021-01-15, 01-19, 01-26-10-59, 02-02, 02-09, 03-02, 03-23, 03-30, 04-13, 04-15, 04-20, 04-22, 07-27, 09-08, 09-09, 10-05, 10-15, 10-22, 11-14, 11-16. Need: unit = drive needs n ≥ 24 drives for α = 0.04 and ≥ 12 for α = 0.08; there are 10 now. Adding ≥ 14 nominal drives (not used for training, only inference with the existing `model.pt`) gives n = 24 and brings tier 1 on Boreas to α = 0.04. Estimate: about 12 GB per drive, about 30 minutes to download (the last speed was about 7 MB/s), 1.5 TB free on the data disk. The weather and radar resolution of each sequence must be checked before roles are assigned; roles are assigned before seeing results. Not downloaded yet because it needs the authors' agreement (about 170–290 GB, hours).

2. **Boreas has no vehicle branch**: the dual-label branch applies to RADIal only; dual-label ACI on RADIal is exploratory.
3. **Renaming of the code** — done 2026-12-24: `v3/pipeline/sa_cmr/sa_cmr_pipeline.py`, with tests in `v3/pipeline/sa_cmr/tests/`.
4. The audit `audit_logits.py` by the `.npy` format (the checklist still says `.npz` + `range_axis`).
5. The tier-1 guarantee still needs exchangeable recordings; check by comparing recordings of the same day with recordings of different days (RADIal val has two days, 2020-11-21 and 2020-11-22): recorded in TN3 part C as an additional analysis.

## 10. Known-answer tests (must pass before measuring)

- `frame_safe_loss_curve` matches the brute-force sum on a small grid; Σ w_eff = 1 when the ROI is not empty; L(+∞) = 1, L(−∞) = 0.
- `crc_select_threshold`: n < 1/α − 1 gives −∞; the deterministic bound Σ L_j(γ̂_j) ≤ α(n+1) (leave-one-unit-out permutation) on random data.
- Joint threshold: γ_joint = min; under a strictly increasing h, the threshold and the mask transform accordingly.
- `build_gapped_subblocks` and `make_units`: the buffer between two adjacent blocks is ≥ g; on the val lengths, `make_units(..., "subblock", drop_short=True)` gives exactly 46 units at g = 15 (53 at g = 10) and `"record"` gives 18 (checked 2026-12-24); every remaining block has length exactly L.
- ACI: the two-frame counterexample (q2 = 0.001, mean 0.5 when clipped) and the bound P4.1 on random sequences with shift.
- Corridor: H found by bisection matches brute force; the order H_{K,G} ≤ H_K ≤ H.
- Pipeline: run on synthetic data (a smoke run exists from 2026-12-24, not in the repository), check γ_fb ≤ γ_nom.

## 11. Registration and file management

Committed before measuring: this document, `config_prereg.yaml`, `sa_cmr_core.py`, the pipeline code and the registered drivers, the results of the small TN3/TN4/TN5 simulations, and the SHA-256 of every file of the freeze list (`make_freeze_manifest.py`, tag `v3-freeze-*`). After the commit these files are frozen; changes are recorded as dated additions. Result files carry a time stamp and are not overwritten. The test split is run only after the main configuration is locked.

## 12. Simulation results run before measuring (2026-12-24)

Code `v3/pipeline/sa_cmr/sim_tn3_mixing.py` and `sim_tn4_aci.py`; results `v3/results/sim_20261224_022047/` (CSV + README). Validity domain: symmetric two-state Markov chain (μ = 2, L = 20, the recording lengths of RADIal val, 18 recordings), synthetic losses on a fixed grid. Outside this domain results are only hypotheses; a simulation does not replace a measurement.

**TN3 part A (5000 repetitions per cell).**
- P3.1 met: 70/70 cells (λ ∈ {0.5, 0.8, 0.9, 0.95, 0.99}, g ∈ {0, 1, 5, 10, 15, 20, 40}, α ∈ {0.04, 0.08}) satisfy excess ≤ bound + 3 SE. No cell has a significant positive excess; every cell is conservative (excess from −0.015 to −0.032 at α = 0.04).
- P3.2 met: the 4β(g) bound is informative (4β < α) only in 27/70 cells: 12 cells at λ = 0.5 (independent), 8 at λ = 0.8, 5 at λ = 0.9, 2 at λ = 0.95, 0 at λ = 0.99. Example λ = 0.95, g = 15: β = 0.103, bound = 0.28 ≫ α; λ = 0.8, g = 15: bound = 0.0006.
- P3.3 met: the bound is loose by orders of magnitude (bound 0.28 against a realized excess of −0.022 at λ = 0.95, g = 15).
- Random effect per recording (standard deviation σ ∈ {0.5, 1.0, 1.5} of the score shift of each recording; 60 cells): no cell exceeds, but with adjacent-block units (g = 0) the excess approaches 0 as σ grows (−0.013 at σ = 0.5 → +0.0003 at σ = 1.5, λ = 0.95, α = 0.08), so tier 2 gradually loses its conservativeness when the differences between recordings are large; units that are recordings (n = 18) are valid for every σ (α = 0.08), and α = 0.04 is infeasible (n = 18 < 24), so the mask covers everything.
- Implication for the paper: the tier-2 guarantee does not rest on the 4β(g) bound (empty for slowly changing scenes); the evidence is the empirical test of TN3 part C, and the simulation shows that the risk grows with the size of the differences between recordings.

**TN4 (ACI, 3600 runs).**
- P4.1 met: unclipped ACI has 0 violations of the upper and lower bounds in 3600 runs (iid, step shift, hard frames; Δ ∈ {0, 1, 10, 40}; α ∈ {0.04, 0.08, 0.12}; η = 0.02; T = 2000). The realized mean is ≈ α (for example the shift example, α = 0.08: 0.0793 against the bound 0.105–0.124).
- P4.3 (simulation part): clipped ACI violates the bound in 1200/1200 runs of the "hard frames" scenario (mean ≈ 0.50 against the bound 0.065–0.085) and does not violate it in the iid and shift scenarios; that is, the phenomenon appears only when every finite threshold fails, as in the counterexample of Theorem 3, and may not appear on real data.

**TN5.** Code `corridor_tn5.py`: the transition threshold of H(γ) found by bisection matches brute force (A* and lattice, 40 random scenes each, two variants), the order H_{K,G} ≤ H_K, monotonicity, and the inclusion of Theorem 4 Part 1 (a path that is in the corridor and avoids the mask but touches an occupied cell gives H_K = H_{K,G} = 1; 300 scenes per planner, more than 20 collisions checked).

## 13. TN1/TN2 pilot on RADIal val (2026-12-24, before the freeze)

Code `v3/pipeline/sa_cmr/tn1_tn2_radial_val.py` (val only), results `v3/results/val_pilot_20261224/` (TN2 summary and the TN1 table). 10 networks (FFT-RadNet and the `reversed` U-Net, 5 seeds each), 200 random 12/6 recording splits.
- TN1: invariance met, 0 differing mask cells and a threshold difference of 0 with `tanh(x/10)`, `x^3`, `exp(x/8)`; the negative control `sin(x)` breaks 4/4 rows (P1.1).
- TN2: P2.1 (V4 never has a lower P_FA or a higher vehicle miss than V3a) 0 violations in 96 000 rows; P2.2 and P2.3 corrected as above.
- Conservativeness of tier 1: with n = 12 recordings the realized loss of the variant is ≈ (α(n+1) − 1)/n (0.003 at α = 0.08), P_FA 0.3–0.6 at α ≤ 0.10; with the full 18 val recordings the remaining budget is small (≈ 0.008 at α = 0.06, ≈ 0.05 at α = 0.10). This must be stated honestly in the paper; more drives (Boreas) or recordings reduce it.

## 14. TN5/G4 pilot on RADIal val (2026-12-24, before the freeze)

Code `v3/pipeline/sa_cmr/g4_planning.py` (with tests), one network (FFT-RadNet seed 2026), 20 random 12/6 recording splits, frame tier, α_c = 0.10, A* (lattice similar). Only a check of the code and of a geometric decision, not a result.
- The earlier corridor (x₀ = 0): the start region is occupied in 100% of the frames, Found ≈ 0 for every masking rule, Coll = 1 without masking. Dropped.
- Corridor x₀ = 9 m, D = 25 m, ±3 m: Found∧Coll without masking 0.079; `fixed_g0` 0.073 (violates α_c in 20% of the splits); `global_H` 0.004 (Found 0.51, P_FA 0.74); `corridor_K` 0.007 (0.66; 0.67); `corridor_KG` 0.009 (0.77; 0.61). The P_FA order is as in Theorem 4 Part 3 and there are 0 violations for the rules with a guarantee.
- D = 35 m: Found∧Coll without masking 0.21; `fixed_g0` 0.14 (violates in 75% of the splits); `direct_ltt` 0.11 (violates in 45%); the corridor rules 0.000–0.005, at the price of Found only 0.16–0.47.
- Limitation: Coll counts only touching a cell labeled "not drivable"; one network and 20 splits, so the violation rates are coarse.
- Result: `v3/results/pilots_20261224/g4_x0_9_*.csv`.

## 20. Tier-1 feasibility on Boreas after the 24 additional drives (2026-12-24; main pool 25 and sensitivity pool 20 approved)

The tier-1 unit is one drive; calibration needs n ≥ 1/α − 1 drives. Nominal-drive pools: main 25 (10 old + 15 new), sensitivity 20 (5 drives with small patches of remnant snow removed). With the sensitivity pool, α_safe = 0.04 is recorded as "infeasible" in the sensitivity table.

| Split | n | smallest feasible α | α_safe [0.04, 0.08, 0.12] |
|---|---|---|---|
| leave-one-drive-out (LODO), 25 nominal drives | 24 | 0.0400 | all three feasible (0.04 at the edge) |
| LODO, 20 nominal drives | 19 | 0.0500 | only 0.08 and 0.12 |
| earlier LODO, 10 drives | 9 | 0.1000 | only 0.12 |

The numbers above are computed from the number of drives and are not calibration results. LODO with 25 drives needs leave-one-out networks for the 15 new drives (the LODO networks so far cover only the 10 old drives); if the 15 new drives are used only as calibration units, the existing networks (trained on 10 drives, never on the new drives) are enough for the model "calibration on unseen drives".

## 21. TN5 pilot on Boreas (2026-12-24, val, not a result)

One LODO network (held-out drive 2021-04-08, seed 2026), val of 9 other drives split again into 6 calibration / 3 evaluation, 20 times; corridor from 0 m, stop at 25 m, half width 3 m, A*. At the frame tier with α_c = 0.10: the corridors K and K,G keep Pr{Found ∧ Coll} at 0.010 and 0.016 (below α_c) with a path found in 82% and 85% of the frames and P_FA 0.29 and 0.24; the full-grid H gives 0.001 with a path found in 55% and P_FA 0.51; the logit-0 threshold gives 0.094 (violates in 50% of the splits); no mask 0.215; direct LTT 0.095 (violates in 50%). The P_FA order matches P5.1 for every α_c. Lidar labels give measured obstacles, so this is stronger evidence on collision than RADIal (camera labels of free area). With 6 calibration units at the recording tier only α_c = 0.20 is feasible and LTT is infeasible. The result must be confirmed on the pool of 25 drives after the freeze.

## 22. TN6 pilot on val (2026-12-24, not a result)

**Offline (RADIal val, 4 networks, 100 splits, V3a as the center; `tn6_offline_val_summary_*.csv`).** μ is the most sensitive parameter: at the recording tier with α = 0.08, the P_FA of V3a is 0.39 and the vehicle miss 0.026; μ = 0 gives P_FA 0.47 and vehicle miss 0.009; μ = 0.75 gives P_FA 0.30 and vehicle miss 0.067. r0 has a small effect (r0 = 15: P_FA 0.38; r0 = 40: 0.39). **β and c_min have no effect in any cell** (the numbers equal V3a to three digits): a check of the labels shows that on RADIal the front-edge layer has exactly one cluster in every sampled frame (60 frames; the labels span 180°, so the occupied half forms one connected cluster), so the factor |C|^-β cancels in the normalization and c_min removes no cluster. On Boreas (80 sampled frames of one drive) there are about 30 clusters per frame on average, so β and c_min act there. Consequence for the paper: V3a = V3b on RADIal is due to the structure of the labels, not an error; the analysis of β moves to Boreas. New test: the weights change with β only when there are at least two clusters of different sizes.

**Online (cross-day val, 05-13 for calibration, 08-05 for the run; α = 0.08; `tn6_online_crossday_val_*.csv`).** The bound P4.1 of unclipped ACI holds in every setting (0 violations in 594 rows). The grid size (400, 1600, 6400) does not affect unclipped ACI (the same loss 1.003 α and P_FA 0.214). η = 0.05 raises the P_FA of ACI with Δ = 40 to 0.675 (η = 0.02: 0.214; η = 0.01: 0.167) while the loss is almost unchanged (1.03 / 1.00 / 0.99 α). The feature trigger (ρ = 2.0): δ_trig = 0.01, 0.05, 0.10 give fallback duty cycles 0.15, 0.30, 0.61 and losses 0.57, 0.51, 0.36 α; K_hold = 10, 40, 80 give 0.16, 0.30, 0.40 and 0.58, 0.51, 0.45 α. This is cross-day (no weather shift), so it checks only stability, not the quality of the trigger.

## 23. Registered Boreas protocol, offline part (2026-12-24, the authors chose "full LODO, n = 24")

For each network that leaves out drive j (10 drives × 5 seeds): calibrate by CRC with the unit = drive on the 9 other old drives (the val blocks of that network) and the 15 new nominal drives (logits of that same network, exported by `run_lodo_export_new_drives_20261224.sh`), so n = 24 and α = 0.04 is feasible; the sensitivity pool drops the 5 drives with remnant snow (n = 19). Evaluate on all frames of drive j. Only the safe loss exists (Boreas has no vehicle branch). Comparison: CRC by drive (proposed), CRC by frame, CRC by 40-frame block, and the logit-0 threshold. To reduce cost, calibration frames take a stride of 4 (registered; the evaluation drive uses all frames). Driver: `registered_boreas.py` (needs the freeze tag). Still to do: TN4 (weather drives, stratified networks, the calibrator of 15 new drives) and TN5 (corridor; frames must be sampled because planning one frame takes about 0.8 core-seconds).

**Corridor part (TN5) of the registered Boreas protocol (2026-12-24).** The same LODO networks and the same calibration pools (unit = drive, n = 24 and 19) as TN3; the six methods of Table VI; the main planner A*; corridor from 0 m, stop at 25 m, half width 3 m (35 m and 6 m are sensitivity). Because planning at every threshold costs about 0.8 core-seconds per frame, frames are sampled with the registered stride: every 20th frame of the calibration drive and every 10th frame of the evaluation drive (`boreas.registered_tn5` in the configuration). Driver: `registered_boreas_tn5.py`; the core that selects thresholds and evaluates, `select_rows`, is shared with the driver of the random-split pilot (`g4_planning.py`). With n = 24, LTT is feasible at α_c ≥ 0.10 (p = 0.9^24 ≈ 0.08 ≤ δ = 0.10) and infeasible at 0.05.

**RADIal on test (2026-12-24).** `registered_radial.py` (TN2, G1/G2, OS-CFAR, temperature, LTS) and `registered_radial_tn3_tn5.py` (TN3: the share of test recordings above α for the V1 loss rules with the unit frame, block of 20, sub-block g = 15, g = 10, and recording; TN5: the six methods at the corridor x0 = 9 m, D = 25 m, half width 3 m, A*, all val and test frames). Every registered driver requires the freeze tag.

## 24. Review of the design (2026-12-24, before the freeze)

The whole document and the configuration were reviewed for gaps or unreasonable choices. Each was patched (V) or recorded as a limit (G); every item was written before the test split was opened.

**V1. Exchangeability in Boreas LODO (a real gap, patched with a new sensitivity pool).** In the main pool of 25 drives, 9 old drives are drives that the network saw during training (the val blocks are other blocks of the same drive, possibly adjacent to training blocks), while the 15 new drives and the held-out drive j were never seen by the network. The calibration units are therefore not distributed like the evaluation unit; 9 of the 24 units may be easier, so the threshold may be optimistic. Patch: add the pool **`unseen_15`** (only the 15 new drives, never seen by the network, like drive j) as a second sensitivity pool next to `sensitivity_20` (`registered_boreas.pools`, with a test). n = 15 is feasible only for α ≥ 0.0625: α_safe 0.04 is recorded as infeasible, 0.08 and 0.12 are feasible; LTT in TN5 is infeasible (0.9^15 = 0.21 > δ). Registered reading rule: if P_M/α of `primary_25` exceeds 1 while `unseen_15` does not, record the main pool as optimistic and report `unseen_15` as the guaranteed number; if they agree, record "robust to the pool".

**V2. Ambiguous criterion at tier 2 (clarified at P3.4).** "Exceeds 2×" now means the mean evaluation P_M > 2α, not the share of splits that exceed.

**V3. α_safe = 0.04 at LODO n = 24 sits exactly at the feasibility edge.** When n = 1/α − 1, the CRC rule accepts only a threshold at which every unit has zero loss, so the threshold masks almost everything. Registered prediction **P3.8**: at α_safe = 0.04, the `deg_rate` and the P_FA of the by-drive rule are high (P_FA close to 1 for many networks); reported as an honest limit of the sample size, with no adjustment after seeing it. Conclusions about the reliability of Boreas rest on 0.08 and 0.12.

**V4. Meaninglessness of the robustness criterion in TN6.** C2 (P4.1) and C3 (P5.1) are deterministic inequalities, so they do not change over any grid by structure; only C1 (P2.2) has empirical content. Stated in the paper; "robust" is claimed only for C1 and for the size of P_FA.

**V5. Text corrections.** Wrong section reference (section 8 → 10), the lines "Cross-day + 10 LODO is the main protocol" and "Stratified only for the leakage audit" were out of date (TN4 uses stratified networks because the weather drives were never seen by the network), the title of section 12, and section 11 (the freeze list is now produced by `make_freeze_manifest.py`). Corrected.

**G1. The RADIal test split has been seen before.** The RADIal test split was used in earlier manuscripts of the authors (the RAC configuration was chosen on test according to an older document). Every v3 parameter is set on val, but the design choices (ROI 0–50 m, the vehicle branch, the 63%/32% anchors from v2) are influenced by the v2 results. Pre-registration here is therefore **partial**: it is not rebuilt as if the test split had not been seen. The paper must say so; the evidence that does not depend on the old test is Boreas (LODO, new weather drives: 3 snow, 2 low light).

**G2. TN4 predictions are anchored to data already seen.** P4.5 (anchor rain ρ = 2.19), P4.6 (drive 03-09), and P4.4 (the 3 drives with faulty lidar) rest on the earlier weather drives, whose results were seen in v2. They are informed expectations, not blind. The five new drives (3 snow, 2 low light) are an unseen sample; two groups are reported separately. "A drive with ρ > 1" in P4.5 is determined by the shift statistic from the calibration pool, not by the actual P_M on that drive.

**G3. Primary endpoints (fixed by the authors 2026-12-24).** There are many predictions P1–P6; the registered primary endpoints are: P2.2 (vehicle miss at tier 1, RADIal test), P3.4 together with P3.8 (unit tier on Boreas LODO), and P5.2 (Pr{Found ∧ Coll} ≤ α_c, Boreas). The other P are descriptive or deterministic (code checks); Holm is computed per family as in section 1, with no correction across families.

**G4. Dependence between evaluation units.** The five seeds share the test drives, and the 24 calibration drives of the LODO networks overlap; the two-level bootstrap over (seed, drive) treats the 10 test drives as independent, while the Boreas drives repeat the same route. The confidence intervals may be narrower than the truth; recorded as a limitation.

**G5. Loss parameters and calibration chosen on the same val.** r0, μ, k_edge were set after seeing val (TN6 confirms that μ is the most sensitive), and then the threshold is also learned on val. This selects the loss family with the calibration data and breaks exchangeability slightly; the tier-1 guarantee on test is not affected because test is not used for selection. Stated in the limitations. **Confirmed (2026-12-25, reading the training code `train.py`, `train_fftradnet.py` on the compute machine):** the checkpoint is the epoch with the lowest val loss (`model.pt.best`), on the same val set that is used for calibration (RADIal val; the val blocks of the 9 old drives in Boreas LODO); after training, the code loads `.best` and exports the logits. Test, the held-out drive, the 24 additional drives, and the weather drives take no part in checkpoint selection. A small bias, of the same kind as the choice of loss parameters; stated in item (viii) of the paper and in the Setup of the supplement.

**Included in the paper (2026-12-24):** G1, G4, G5 and V1, V3 appear as items (vii)–(x) of the limitations of the manuscript; the primary endpoints are stated in this section and in the Setup when numbers exist.

## 25. Registered run for the full range and the five RADIal splits (2026-12-25)

Driver `registered_radial_range_splits.py` (steps `radial_full`, `radial_splits` of `run_registered_all.sh`), with known-answer tests.
- **Full range 0–103 m (`--mode full`):** the variants V0–V4 and the G1/G2 rules of the main run, but every variant sets its weights and measures on 0–103 m (V1 coincides with V0 by structure), and vehicles beyond 50 m are counted. OS-CFAR, range-band temperature, and LTS are dropped because their bands are defined on 0–50 m. No direction of results is registered beyond P2.1 and P2.2 (deterministic / guarantee).
- **Five splits (`--mode splits`):** the FFT-RadNet network of seed 2026 for each split `split3001`–`split3004` (`radial_runs_split300k_fp32/seed2026`), with the same registered evaluation as the main run (ROI 0–50 m, every baseline), calibrated on val and evaluated once on the test part of its own split. The standard split is taken from the main run, FFT-RadNet seed 2026 (the same network family; one network per split). P6.3: the mean P_M over the five splits does not exceed α in the bootstrap interval over the splits.
- **Finding during preparation (checked on val, test not opened):** the val part of `split3001`, `split3003`, and `split3004` cuts a recording into several non-adjacent segments (`split3002` is contiguous); `prep_run` in val mode requires contiguity, so it would stop. Extended: in `splits` mode, a recording of several segments is **one** tier-1 unit (the mean over all its frames), and sub-blocks are cut inside each segment (the buffer does not cross a segment boundary). The behavior of the main run is unchanged (it still requires contiguity; tested).
- **Number of val recordings in the splits** (14–19) differs from the main run (18), so the smallest feasible α also differs; recorded per split (`n_units` in the result file).
- **Note on checkpoints:** the network folder has both `model.pt` and `model.pt.best`, that is, training saved a checkpoint selected by a measure on a set; it must be confirmed which checkpoint was exported as logits and on which set the selection measure was computed (see G5).
