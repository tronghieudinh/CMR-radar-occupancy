# Formal verification of the theory of the paper (Lean 4 + Mathlib)

Machine-checked proofs of the mathematical statements of the paper.
Empirical numbers (realized P_M/alpha, violation rates, ...) are **not** covered:
they are measurements, not theorems.

## Run

```bash
MATHLIB_PROJECT=/path/to/built/lake/project formal/check.sh
```

`MATHLIB_PROJECT` is any built Lake project that requires Mathlib with the same
Lean toolchain as `lean` (tested: Lean 4.37.0-rc2 / Mathlib `v4.37.0-rc2`).
The script compiles the files in dependency order, fails on `sorry` or a new
axiom, and fails unless every headline theorem depends only on
`propext, Classical.choice, Quot.sound`.

Checker self-test (done 2026-12-19 on copies): a planted `sorry`, the removal of
the `+1` margin from `Feasible`, and a syntax error are each rejected.

## Statement of the paper -> theorem

| Paper | Lean theorem | File |
|---|---|---|
| Eq. (1): P_M non-decreasing, P_FA non-increasing, P_M(-inf)=0, values in [0,1] | `missProb_isLossCurve`, `falseAlarm_anti` | LossCurve |
| Theorem 1, deterministic core (every sample; candidate set may depend on the data) | `leave_one_out_bound` | ThresholdRule |
| Theorem 1, expectation form (exchangeable units, finite probability space) | `crc_guarantee_exchangeable` | ThresholdRule |
| Theorem 1 with `Gamma` chosen from the labeled data (expectation form; `cand` any symmetric function of the labeled units) | `crc_guarantee_exchangeable_data` | ThresholdRule |
| Rule feasible iff alpha >= 1/(n+1); otherwise gamma-hat = -inf | `feasible_iff`, `rule_eq_bot_of_infeasible` | ThresholdRule |
| Sample mean below alpha - (1-alpha)/n | `mean_below_target` | ThresholdRule |
| Corollary 1: blocks as units; non-trivial iff n_b >= 1/alpha - 1 | `IsLossCurve.blockMean`, `nonTrivial_iff` | LossCurve, ThresholdRule |
| Remark 1 (rank invariance) | `rank_invariance` | CalibrationInvariance |
| Proposition 1 (calibration invariance): P_M, P_FA, mask, threshold | `missProb_map`, `falseAlarm_map`, `rule_map`, `mask_iff` | CalibrationInvariance |
| Proof step Gamma(h∘s) = h(Gamma(s)) for order statistics, and Proposition 1 for the quantile grid (`gamma-hat(h∘s) = h(gamma-hat(s))`) | `kth_map`, `quantileGrid_map`, `rule_quantileGrid_map` | CalibrationInvariance |
| Remark 1, "same DET curve": thresholding `h∘z` and `z` gives the same masks, hence the same (P_FA, P_M) points (continuous strictly increasing `h`, finitely many cells) | `maskFamily_comp`, `det_curve_eq` | CalibrationInvariance |
| Section IV-A, first limit: omitting a share eps of the occupied cells raises the true P_M by at most eps; by nothing if the omitted cells are missed in the same proportion | `omission_bound`, `omission_eq` | AnnotationOmission |
| Supplement, "Lower Bound on the Threshold Grid" (the authors' adaptation of CRC Theorem 2): `E[L_{n+1}(gamma-hat)] >= alpha - 1/(n+1) - E[J]` | `grid_lower_bound`, `grid_lower_bound_pointwise` | LowerBound |
| Supplement, "Labels That Omit Occupied Cells": `P_M^T <= P_M^L + eps (1 - P_M^L)`, equality when every omitted cell is missed | `omission_bound_sharp`, `omission_eq_sharp` | AnnotationOmission |
| Section IV-D: the event "some occupied cell is missed" is never smaller than H | `lossH_le_lossAny` | PathCollision |
| Paper, Lemma 1: weighted miss fractions (range-weighted regular loss, cluster-weighted edge loss, vehicle loss) and convex combinations are loss curves; `L(+inf)=1`; window maximum, rule and `min(gamma_safe, gamma_veh)` commute with a strictly increasing map | `wMiss_isLossCurve`, `IsLossCurve.convex`, `wMiss_one_of_above`, `wMiss_map`, `windowMax_map`, `rule_map_curves`, `joint_map` | JointThreshold |
| Paper, Theorem 1: both safe and vehicle guarantees hold at the same joint threshold, no union bound (conditional on a vehicle in the new unit) | `leave_one_out_bound_finset`, `joint_guarantee`, `joint_guarantee_conditional` | JointGuarantee |
| Paper, Theorem 1 with data-dependent candidate sets (`Γ_safe` symmetric in the labeled units, `Γ_veh` symmetric in the labeled vehicle units, as the order statistics of the proof file) | `joint_guarantee_data`, `joint_guarantee_data_conditional` | JointGuaranteeData |
| Paper, Theorems 2 and 4 (Part 1) with data-dependent candidate sets (`cand` symmetric in the labeled units): CRC for units, event bound, swap-form bound, assembled bound | `crc_guarantee_units`, `event_prob_bound_data`, `gapped_swap_bound_data`, `gapped_bound_final_data` | DataDependentCandidates |
| Paper, Theorem 2 (only the chain part): `E_P <= alpha + m beta` if the real law reaches an exchangeable law in `m` steps of total variation `beta` | `expectation_perturbation`, `tv_chain`, `gapped_crc_bound`, `count_pairs`, `design_bound_le`, `design_constant_le_chain` | GappedSubblocks |
| Paper, Theorem 3: unclipped delayed counterfactual ACI, `avg <= alpha + 1/(eta N) + (Delta+1)(1-alpha)/N`; no overshoot below `-eta(1-alpha)(Delta+1)`; output threshold below the internal one keeps the bound | `queue_lower_bound`, `delayed_aci_bound`, `delayed_aci_bound_out` | DelayedAci |
| Paper, Theorem 3: lower side (queue upper bound `1 + eta alpha (Delta+1)`, avg `>= alpha - (1+(Delta+1) eta alpha)/(eta N)`) | `queue_upper_bound`, `delayed_aci_lower` | DelayedAci |
| Paper, Theorem 3: clipping the queue breaks the bound (the two-frame cycle of the paper, and an exact run with `T = 38`) | `clipped_two_frame_cycle`, `clipped_aci_violates_bound` | Counterexamples |
| Paper, Corollary (Mode 2 fallback): `E_use <= rho-bar alpha/rho_safe <= alpha`, feasible iff `n_b >= rho_safe/alpha - 1` | `fallback_bound`, `fallback_feasible_iff` | ShiftBound, ThresholdRule |
| Paper, Theorem 4: corridor and goal-consistent losses are loss curves; confined planners collide only through `H_K`; `Found and Coll` only through `H_{K,G}`; `H_{K,G} <= H_K <= H` and `P_FA` dominance order | `lossK_isLossCurve`, `lossKG_isLossCurve`, `lossKG_le_lossK`, `lossK_le_lossH`, `confined_collision_imp`, `found_collision_imp`, `event_prob_bound`, `rule_anti`, `pfa_dominance` | CorridorReachability |
| Proposition 2 (shift bound) and the interval bound (also Supplement, "Shift Bound on an Interval") | `shift_bound`, `shift_bound_interval` | ShiftBound |
| Proposition 3 (path collision implies a reachable missed cell; H is a loss) | `collision_imp_reachableMissed`, `lossH_isLossCurve`, `collisions_bounded` | PathCollision |
| Paper, Theorem 4, Part 2 for Learn-then-Test thresholds: the Hoeffding--Bentkus p-value is nondecreasing in the empirical risk (`g1` through the convexity of `klFun`, `g2` as a distribution function), fixed-sequence testing accepts a longer initial segment for smaller p-values, so `gamma_{K,T} >= gamma_K >= gamma_H` and `P_FA` is ordered the other way | `h1_antitoneOn`, `g1_mono`, `g2_mono`, `pvalue_mono`, `acceptedLen_anti`, `ltt_threshold_ordering`, `ltt_pfa_ordering` | LttOrdering |
| Paper, Theorem 4, Part 3 (LTT): with i.i.d. units, the Hoeffding--Bentkus p-value is valid at the first null threshold, and the fixed-sequence threshold exceeds the risk `alpha_c` with probability at most `delta`. **Cited theorems used as hypotheses, not reproved:** Hoeffding (1963) Theorem 1 (`HoeffdingKL`), Bentkus (2004) Theorem 1.2 (`BentkusHB`), monotonicity of the binomial distribution function in its parameter (`BinomialCdfAntitone`) | `pvalue_valid`, `ltt_validity` | LttValidity |
| Necessity of the `+1` margin, of "strictly" increasing | `plugin_violates_bound`, `nonstrict_changes_mask` | Counterexamples |
| Supplement, Proposition 5 (loss parameters chosen from the calibration units; expected loss `<= alpha + delta`, `delta` = probability that the choice changes when the new unit joins) | `selection_stability` | SelectionStability |
| Proposition 3, offline--online remark: the mean over all frames is at most the mean over the eligible frames when the others have loss zero | `eligible_average_le` | SelectionStability |
| Numbers: 49 recordings for alpha = 0.0202, 8 too few, 52 blocks, 266 frames | `feasibility_numbers` | Counterexamples |

`CmrFormal/Summary.lean` prints the axioms of each.

## What is and is not proved

Proved as stated above, in full.

Not formalized (the check is therefore silent on them):

* **General measure-theoretic exchangeability.** Theorem 1 is proved for a
  finite probability space (weights `p`, invariance of the law under every
  permutation). The general case reduces to this one by the same permutation
  argument, but that reduction is not in Lean.
* **The real-line maximum.** The paper compares the grid rule with the maximum
  over the real line. Lean proves the guarantee directly for the grid, with
  `Gamma` any symmetric function of the labeled units, so that comparison is not
  needed and not formalized. `Gamma` that depends on the test unit, or in a
  non-symmetric way, is not covered by the expectation form.
* **The original lower bound** (CRC Theorem 2 with its regularity conditions, and
  the lower bound of Proposition 2), **LTT / Hoeffding-Bentkus** high-probability bounds,
  effective sample size, and the Boreas/RADIal simulations.
* **Proposition 2 hypotheses.** `hlab` (expected labeled miss at gamma-hat is
  at most alpha) is an assumption; independence of the new unit from gamma-hat
  is the reading `E[P_M^use(gamma-hat)] = sum q(g) Ruse(g)`, stated in the file.

## What is not proved in Lean (paper, supplement Section I)

* **Theorem 2, Step 3.** The bound `tv(L(Z), L(Z^{tau_j})) <= c_j` (2 beta at the ends of a
  recording, 4 beta inside) uses beta-mixing, product laws and data processing for total
  variation; it is the hypothesis `hc`. Everything else (Steps 1, 2, 4 and the final
  inequality) is proved. The earlier note that the constant `4(n-R)/(n+1)` had no proof
  was wrong: it holds by the swap-form argument of the proof file.
* **Theorem 3.** Proved for the clean frames with arrived feedback (`s < T - Delta`); the
  "flush" of the paper up to `T + Delta` is the same theorem applied at horizon
  `T + Delta`, so it covers all clean frames `s < T`.
* **Theorem 4, Part 3 (LTT).** Formalized in `LttValidity` (fixed-sequence argument, nesting of the two
  p-value events, validity of the Hoeffding--Bentkus p-value) **given three cited results as hypotheses**:
  `HoeffdingKL` (Hoeffding 1963, Thm 1, lower tail), `BentkusHB` (Bentkus 2004, Thm 1.2, with the log-linear
  interpolation `P°` bounded by the survival function at the lower adjacent atom, which gives `⌈n r⌉`) and
  `BinomialCdfAntitone`. These are stated for every finite probability space and are not axioms. Part 2 is
  formalized for the CRC thresholds (`pfa_dominance`) and for the LTT thresholds (`LttOrdering`).
* **Theorems 1 and 4** are proved for the model written in the Lean files (finite
  probability space; corridor, start and goal regions fixed); the corridor losses are
  defined in `CorridorReachability.lean`.
