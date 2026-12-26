/-
Dual-label joint guarantee with candidate sets chosen from the labeled data.

Purpose : extend `joint_guarantee` (Theorem 1 of the paper) from a fixed
          candidate set `Γ` to candidate sets built from the labeled units, as in the
          proof file where `Γ_safe(Z_{1:n})` and `Γ_veh(Z_I)` are order statistics of
          the scores. The safe candidates are a symmetric function of the units used
          for calibration, the vehicle candidates of the units with a vehicle.
Input   : none (definitions and theorems only).
Output  : `joint_guarantee_data`, `joint_guarantee_data_conditional`.
Run     : see formal/README.md (`formal/check.sh`).

Symmetry hypothesis (same as `crc_guarantee_exchangeable_data`): relabeling the units by
`σ` relabels the set of labeled units the same way,
`cand (z ∘ σ) S = cand z (σ '' S)`.
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule
import CmrFormal.JointGuarantee

open Finset Classical

set_option linter.deprecated false

namespace Cmr

variable {T : Type*} [LinearOrder T] [OrderBot T]

section JointData

variable {Ω V : Type*} [Fintype Ω]

/-- Vehicle units among the units other than `j`. -/
def vehSet {n : ℕ} (flag : V → Bool) (z : Fin (n + 1) → V) (j : Fin (n + 1)) :
    Finset (Fin (n + 1)) :=
  (univ.erase j).filter fun i => flag (z i) = true

/-- Safe threshold with candidates built from the labeled units. -/
noncomputable def gammaSafeD {n : ℕ} (cS : V → T → ℝ)
    (candS : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T) (αS : ℝ)
    (z : Fin (n + 1) → V) : T :=
  rule (candS z (univ.erase (Fin.last n))) (fun i => cS (z i)) αS (univ.erase (Fin.last n))

/-- Vehicle threshold with candidates built from the labeled units with a vehicle. -/
noncomputable def gammaVehD {n : ℕ} (cV : V → T → ℝ) (flag : V → Bool)
    (candV : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T) (αV : ℝ)
    (z : Fin (n + 1) → V) : T :=
  rule (candV z (vehSet flag z (Fin.last n))) (fun i => cV (z i)) αV (vehSet flag z (Fin.last n))

/-- Safe test loss of unit `j`, all other units labeled. -/
noncomputable def safeLossD {n : ℕ} (cS : V → T → ℝ)
    (candS : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T) (αS : ℝ)
    (j : Fin (n + 1)) (z : Fin (n + 1) → V) : ℝ :=
  testLoss (candS z (univ.erase j)) αS j (fun i => cS (z i))

/-- Vehicle test loss of unit `j` (`0` without a vehicle). -/
noncomputable def vehLossD {n : ℕ} (cV : V → T → ℝ) (flag : V → Bool)
    (candV : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T) (αV : ℝ)
    (j : Fin (n + 1)) (z : Fin (n + 1) → V) : ℝ :=
  vehLoss cV flag (candV z (vehSet flag z j)) αV j z

theorem image_erase_swap {n : ℕ} (j : Fin (n + 1)) :
    (univ.erase (Fin.last n)).image (Equiv.swap j (Fin.last n)) = univ.erase j := by
  ext i
  simp only [Finset.mem_image, Finset.mem_erase, Finset.mem_univ, and_true]
  constructor
  · rintro ⟨a, ha, rfl⟩
    rwa [ne_eq, Equiv.swap_apply_eq_iff, Equiv.swap_apply_left]
  · intro hi
    refine ⟨Equiv.swap j (Fin.last n) i, ?_, by simp⟩
    rwa [ne_eq, Equiv.swap_apply_eq_iff, Equiv.swap_apply_right]

theorem image_vehSet_swap {n : ℕ} (flag : V → Bool) (z : Fin (n + 1) → V) (j : Fin (n + 1)) :
    (vehSet flag (fun i => z (Equiv.swap j (Fin.last n) i)) (Fin.last n)).image
        (Equiv.swap j (Fin.last n)) = vehSet flag z j := by
  ext i
  simp only [vehSet, Finset.mem_image, Finset.mem_filter, Finset.mem_erase, Finset.mem_univ,
    and_true]
  constructor
  · rintro ⟨a, ⟨ha, hf⟩, rfl⟩
    exact ⟨by rwa [ne_eq, Equiv.swap_apply_eq_iff, Equiv.swap_apply_left], hf⟩
  · rintro ⟨hi, hf⟩
    refine ⟨Equiv.swap j (Fin.last n) i, ⟨?_, by simpa using hf⟩, by simp⟩
    rwa [ne_eq, Equiv.swap_apply_eq_iff, Equiv.swap_apply_right]

/-- **Theorem 1 of the paper with data-dependent candidate sets.**
Same statement as `joint_guarantee`, with `Γ_safe` a symmetric function of the labeled
units and `Γ_veh` a symmetric function of the labeled units with a vehicle. -/
theorem joint_guarantee_data
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ} (Z : Ω → Fin (n + 1) → V)
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → V) → ℝ),
      ∑ ω, p ω * f (fun i => Z ω (σ i)) = ∑ ω, p ω * f (Z ω))
    (cS cV : V → T → ℝ) (flag : V → Bool)
    (hS : ∀ ω i, IsLossCurve (cS (Z ω i)))
    (hV : ∀ ω i, flag (Z ω i) = true → IsLossCurve (cV (Z ω i)))
    (candS candV : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T)
    (hsymmS : ∀ (σ : Equiv.Perm (Fin (n + 1))) z S,
      candS (fun i => z (σ i)) S = candS z (S.image σ))
    (hsymmV : ∀ (σ : Equiv.Perm (Fin (n + 1))) z S,
      candV (fun i => z (σ i)) S = candV z (S.image σ))
    {αS αV : ℝ} (hαS : 0 ≤ αS) (hαV : 0 ≤ αV) :
    (∑ ω, p ω * cS (Z ω (Fin.last n)) (min (gammaSafeD cS candS αS (Z ω))
        (gammaVehD cV flag candV αV (Z ω))) ≤ αS) ∧
    (∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then
        cV (Z ω (Fin.last n)) (min (gammaSafeD cS candS αS (Z ω))
          (gammaVehD cV flag candV αV (Z ω)))
        else 0)
      ≤ αV * ∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then 1 else 0)) := by
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  constructor
  · -- safe branch
    have hswap : ∀ j z, safeLossD cS candS αS (Fin.last n) (fun i => z (Equiv.swap j (Fin.last n) i))
        = safeLossD cS candS αS j z := by
      intro j z
      unfold safeLossD
      rw [hsymmS, image_erase_swap]
      exact testLoss_swap _ αS j (fun i => cS (z i))
    have hsame : ∀ j, ∑ ω, p ω * safeLossD cS candS αS j (Z ω)
        = ∑ ω, p ω * safeLossD cS candS αS (Fin.last n) (Z ω) := by
      intro j
      have := hexch (Equiv.swap j (Fin.last n)) (safeLossD cS candS αS (Fin.last n))
      simpa only [hswap] using this
    have hpt : ∀ ω, ∑ j, safeLossD cS candS αS j (Z ω) ≤ αS * (n + 1) := fun ω =>
      leave_one_out_bound (by simp) (fun i => cS (Z ω i)) (hS ω) hαS
        (insert ⊥ (Finset.univ.biUnion fun j => candS (Z ω) (univ.erase j)))
        (Finset.mem_insert_self _ _) (fun j => candS (Z ω) (univ.erase j))
        (fun j => (Finset.subset_biUnion_of_mem (fun j => candS (Z ω) (univ.erase j))
          (Finset.mem_univ j)).trans (Finset.subset_insert _ _))
    have hsum : ((n : ℝ) + 1) * ∑ ω, p ω * safeLossD cS candS αS (Fin.last n) (Z ω)
        ≤ αS * (n + 1) := by
      calc ((n : ℝ) + 1) * ∑ ω, p ω * safeLossD cS candS αS (Fin.last n) (Z ω)
          = ∑ j : Fin (n + 1), ∑ ω, p ω * safeLossD cS candS αS j (Z ω) := by
            rw [Finset.sum_congr rfl fun j _ => hsame j]; simp
        _ = ∑ ω, p ω * ∑ j, safeLossD cS candS αS j (Z ω) := by
            rw [Finset.sum_comm]; simp [Finset.mul_sum]
        _ ≤ ∑ ω, p ω * (αS * (n + 1)) :=
            Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpt ω) (hp0 ω)
        _ = αS * (n + 1) := by rw [← Finset.sum_mul, hp1, one_mul]
    have h1 : ∑ ω, p ω * safeLossD cS candS αS (Fin.last n) (Z ω) ≤ αS := by nlinarith
    refine le_trans (Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (hp0 ω)) h1
    exact (hS ω _).mono (min_le_left _ _)
  · -- vehicle branch
    have hswap : ∀ j z, vehLossD cV flag candV αV (Fin.last n)
        (fun i => z (Equiv.swap j (Fin.last n) i)) = vehLossD cV flag candV αV j z := by
      intro j z
      unfold vehLossD
      rw [hsymmV, image_vehSet_swap]
      exact vehLoss_swap cV flag _ αV j z
    have hpt : ∀ ω, ∑ j, vehLossD cV flag candV αV j (Z ω)
        ≤ αV * ∑ j, (if flag (Z ω j) = true then (1 : ℝ) else 0) := by
      intro ω
      set K := (univ : Finset (Fin (n + 1))).filter (fun i => flag (Z ω i) = true) with hK
      have hKj : ∀ j ∈ K, vehSet flag (Z ω) j = K.erase j := by
        intro j _
        ext i
        simp [vehSet, hK, Finset.mem_erase, Finset.mem_filter]
      have hsumG : ∑ j, vehLossD cV flag candV αV j (Z ω)
          = ∑ j ∈ K, cV (Z ω j) (rule (candV (Z ω) (K.erase j)) (fun i => cV (Z ω i)) αV
              (K.erase j)) := by
        rw [hK, Finset.sum_filter]
        apply Finset.sum_congr rfl
        intro j _
        unfold vehLossD vehLoss
        split_ifs with hf
        · have hm : j ∈ K := by simp [hK, hf]
          have e := hKj j hm
          have e' : (univ.erase j).filter (fun i => flag (Z ω i) = true) = K.erase j := e
          rw [e, e']
        · rfl
      have hsumF : ∑ j, (if flag (Z ω j) = true then (1 : ℝ) else 0) = K.card := by
        rw [hK, Finset.card_filter]; simp
      rw [hsumG, hsumF]
      by_cases h0 : K.card = 0
      · rw [Finset.card_eq_zero] at h0; simp [h0]
      · obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero h0
        have hL : ∀ i ∈ K, IsLossCurve (cV (Z ω i)) := fun i hi =>
          hV ω i (Finset.mem_filter.mp hi).2
        have := leave_one_out_bound_finset K hm (fun i => cV (Z ω i)) hL hαV
          (insert ⊥ (Finset.univ.biUnion fun j => candV (Z ω) (K.erase j)))
          (Finset.mem_insert_self _ _) (fun j => candV (Z ω) (K.erase j))
          (fun j => (Finset.subset_biUnion_of_mem (fun j => candV (Z ω) (K.erase j))
            (Finset.mem_univ j)).trans (Finset.subset_insert _ _))
        rw [hm]; push_cast; exact this
    have hsame : ∀ j, ∑ ω, p ω * vehLossD cV flag candV αV j (Z ω)
        = ∑ ω, p ω * vehLossD cV flag candV αV (Fin.last n) (Z ω) := by
      intro j
      have := hexch (Equiv.swap j (Fin.last n)) (vehLossD cV flag candV αV (Fin.last n))
      simpa only [hswap] using this
    have hsameF : ∀ j, ∑ ω, p ω * (if flag (Z ω j) = true then (1 : ℝ) else 0)
        = ∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then (1 : ℝ) else 0) := by
      intro j
      have := hexch (Equiv.swap j (Fin.last n))
        (fun z => if flag (z (Fin.last n)) = true then (1 : ℝ) else 0)
      simpa only [Equiv.swap_apply_right] using this
    have hmain : ((n : ℝ) + 1) * ∑ ω, p ω * vehLossD cV flag candV αV (Fin.last n) (Z ω)
        ≤ ((n : ℝ) + 1) * (αV * ∑ ω, p ω *
            (if flag (Z ω (Fin.last n)) = true then (1 : ℝ) else 0)) := by
      calc ((n : ℝ) + 1) * ∑ ω, p ω * vehLossD cV flag candV αV (Fin.last n) (Z ω)
          = ∑ j : Fin (n + 1), ∑ ω, p ω * vehLossD cV flag candV αV j (Z ω) := by
            rw [Finset.sum_congr rfl fun j _ => hsame j]; simp
        _ = ∑ ω, p ω * ∑ j, vehLossD cV flag candV αV j (Z ω) := by
            rw [Finset.sum_comm]; simp [Finset.mul_sum]
        _ ≤ ∑ ω, p ω * (αV * ∑ j, (if flag (Z ω j) = true then (1 : ℝ) else 0)) :=
            Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpt ω) (hp0 ω)
        _ = αV * ∑ j : Fin (n + 1), ∑ ω, p ω * (if flag (Z ω j) = true then (1 : ℝ) else 0) := by
            simp only [Finset.mul_sum]
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl; intro j _
            apply Finset.sum_congr rfl; intro ω _; ring
        _ = ((n : ℝ) + 1) * (αV * ∑ ω, p ω *
              (if flag (Z ω (Fin.last n)) = true then (1 : ℝ) else 0)) := by
            rw [Finset.sum_congr rfl fun j _ => hsameF j]; simp; ring
    have hcancel := le_of_mul_le_mul_left hmain hpos
    refine le_trans (Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (hp0 ω)) hcancel
    unfold vehLossD vehLoss
    split_ifs with hf
    · exact (hV ω _ hf).mono (min_le_right _ _)
    · exact le_rfl

/-- Conditional form: given a vehicle in the new unit, expected vehicle loss `≤ α_veh`. -/
theorem joint_guarantee_data_conditional
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ} (Z : Ω → Fin (n + 1) → V)
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → V) → ℝ),
      ∑ ω, p ω * f (fun i => Z ω (σ i)) = ∑ ω, p ω * f (Z ω))
    (cS cV : V → T → ℝ) (flag : V → Bool)
    (hS : ∀ ω i, IsLossCurve (cS (Z ω i)))
    (hV : ∀ ω i, flag (Z ω i) = true → IsLossCurve (cV (Z ω i)))
    (candS candV : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T)
    (hsymmS : ∀ (σ : Equiv.Perm (Fin (n + 1))) z S,
      candS (fun i => z (σ i)) S = candS z (S.image σ))
    (hsymmV : ∀ (σ : Equiv.Perm (Fin (n + 1))) z S,
      candV (fun i => z (σ i)) S = candV z (S.image σ))
    {αS αV : ℝ} (hαS : 0 ≤ αS) (hαV : 0 ≤ αV)
    (hpos : 0 < ∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then (1 : ℝ) else 0)) :
    (∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then
        cV (Z ω (Fin.last n)) (min (gammaSafeD cS candS αS (Z ω))
          (gammaVehD cV flag candV αV (Z ω)))
        else 0))
      / (∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then (1 : ℝ) else 0)) ≤ αV := by
  rw [div_le_iff₀ hpos]
  exact (joint_guarantee_data p hp0 hp1 Z hexch cS cV flag hS hV candS candV hsymmS hsymmV
    hαS hαV).2

end JointData

end Cmr
