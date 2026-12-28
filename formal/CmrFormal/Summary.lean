/-
Index of the machine-checked statements and their axioms.

Purpose : map each formal theorem to the statement of the paper it verifies and
          print the axioms it depends on (must be the standard three:
          propext, Classical.choice, Quot.sound).
Input   : none.
Output  : `#print axioms` lines read by `formal/check.sh`.
Run     : see formal/README.md (`formal/check.sh`).
-/
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule
import CmrFormal.CalibrationInvariance
import CmrFormal.ShiftBound
import CmrFormal.PathCollision
import CmrFormal.AnnotationOmission
import CmrFormal.LowerBound
import CmrFormal.DelayedAci
import CmrFormal.GappedSubblocks
import CmrFormal.JointThreshold
import CmrFormal.JointGuarantee
import CmrFormal.JointGuaranteeData
import CmrFormal.DataDependentCandidates
import CmrFormal.CorridorReachability
import CmrFormal.Counterexamples
import CmrFormal.SelectionStability
import CmrFormal.LttOrdering
import CmrFormal.LttValidity

-- Eq. (1): P_M non-decreasing, P_FA non-increasing, P_M(-inf) = 0
#print axioms Cmr.missProb_isLossCurve
#print axioms Cmr.falseAlarm_anti
-- Theorem 1 (deterministic core, data-dependent candidates) and expectation form
#print axioms Cmr.leave_one_out_bound
#print axioms Cmr.crc_guarantee_exchangeable
#print axioms Cmr.crc_guarantee_exchangeable_data
-- Feasibility, Corollary 1 (blocks as units), sample-mean remark
#print axioms Cmr.feasible_iff
#print axioms Cmr.nonTrivial_iff
#print axioms Cmr.mean_below_target
#print axioms Cmr.IsLossCurve.blockMean
-- Remark 1 and Proposition 1
#print axioms Cmr.rank_invariance
#print axioms Cmr.rule_map
#print axioms Cmr.mask_iff
#print axioms Cmr.maskFamily_comp
#print axioms Cmr.det_curve_eq
#print axioms Cmr.kth_map
#print axioms Cmr.quantileGrid_map
#print axioms Cmr.rule_quantileGrid_map
-- Proposition 2 and the interval bound
#print axioms Cmr.shift_bound
#print axioms Cmr.shift_bound_interval
-- Proposition 3
#print axioms Cmr.collision_imp_reachableMissed
#print axioms Cmr.lossH_isLossCurve
#print axioms Cmr.collisions_bounded
#print axioms Cmr.lossH_le_lossAny
-- Section IV-A, first limit of the guarantee (incomplete annotation)
#print axioms Cmr.omission_bound
#print axioms Cmr.omission_eq
#print axioms Cmr.omission_bound_sharp
#print axioms Cmr.omission_eq_sharp
-- Supplement: lower bound of the threshold on the grid
#print axioms Cmr.grid_lower_bound
-- Necessity of hypotheses and numbers of the paper
#print axioms Cmr.plugin_violates_bound
#print axioms Cmr.nonstrict_changes_mask
#print axioms Cmr.feasibility_numbers
#print axioms Cmr.clipped_aci_violates_bound

-- Lemma 1, Theorems 1-4 of the paper
#print axioms Cmr.wMiss_isLossCurve
#print axioms Cmr.IsLossCurve.convex
#print axioms Cmr.wMiss_map
#print axioms Cmr.windowMax_map
#print axioms Cmr.rule_map_curves
#print axioms Cmr.joint_map
#print axioms Cmr.joint_guarantee
#print axioms Cmr.joint_guarantee_conditional
#print axioms Cmr.joint_guarantee_data
#print axioms Cmr.joint_guarantee_data_conditional
#print axioms Cmr.crc_guarantee_units
#print axioms Cmr.event_prob_bound_data
#print axioms Cmr.gapped_swap_bound_data
#print axioms Cmr.gapped_bound_final_data
#print axioms Cmr.gapped_crc_bound
#print axioms Cmr.design_bound_le
#print axioms Cmr.design_constant_le_chain
#print axioms Cmr.delayed_aci_bound
#print axioms Cmr.delayed_aci_bound_out
#print axioms Cmr.queue_lower_bound
#print axioms Cmr.lossK_isLossCurve
#print axioms Cmr.lossKG_isLossCurve
#print axioms Cmr.lossKG_le_lossK
#print axioms Cmr.lossK_le_lossH
#print axioms Cmr.confined_collision_imp
#print axioms Cmr.found_collision_imp
#print axioms Cmr.event_prob_bound
#print axioms Cmr.pfa_dominance

-- Further statements (paper, supplement Section I)
#print axioms Cmr.gapped_swap_bound
#print axioms Cmr.blockConst_sum
#print axioms Cmr.total_const
#print axioms Cmr.gapped_bound_final
#print axioms Cmr.queue_upper_bound
#print axioms Cmr.delayed_aci_lower
#print axioms Cmr.clipped_two_frame_cycle
#print axioms Cmr.fallback_bound
#print axioms Cmr.fallback_feasible_iff
-- Proposition 5 of the supplement (loss parameters chosen on the calibration units) and the eligible-frame remark
#print axioms Cmr.selection_stability
#print axioms Cmr.eligible_average_le
-- Theorem 4, Part 2 for Learn-then-Test thresholds (p-values nondecreasing, fixed-sequence testing, ordering)
#print axioms Cmr.h1_antitoneOn
#print axioms Cmr.g1_mono
#print axioms Cmr.g2_mono
#print axioms Cmr.pvalue_mono
#print axioms Cmr.acceptedLen_anti
#print axioms Cmr.ltt_threshold_ordering
#print axioms Cmr.ltt_pfa_ordering
-- Theorem 4, Part 3 (LTT): validity of the Hoeffding--Bentkus p-value and of the fixed-sequence threshold,
-- with the cited theorems of Hoeffding and Bentkus as hypotheses (HoeffdingKL, BentkusHB, BinomialCdfAntitone)
#print axioms Cmr.h1_mono_right
#print axioms Cmr.pvalue_valid
#print axioms Cmr.ltt_validity
