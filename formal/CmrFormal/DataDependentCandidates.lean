/-
Theorems 2 and 4 of the paper with candidate sets chosen from the labeled data.

Purpose : the fixed-`Γ` statements `gapped_swap_bound`, `gapped_bound_final` (Theorem 2) and
          `event_prob_bound` (Theorem 4, Part 1) are repeated for a candidate set that is a
          symmetric function of the labeled units (order statistics of the scores in the
          proof file). A unit `z : V` carries its loss curve `c z`.
Input   : none (definitions and theorems only).
Output  : `crc_guarantee_units`, `event_prob_bound_data`, `gapped_swap_bound_data`,
          `gapped_bound_final_data`.
Run     : see formal/README.md (`formal/check.sh`).

Symmetry hypothesis (as in `crc_guarantee_exchangeable_data`):
`cand (z ∘ σ) S = cand z (σ '' S)`.
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule
import CmrFormal.GappedSubblocks
import CmrFormal.JointGuaranteeData

open Finset Classical

set_option linter.deprecated false

namespace Cmr

variable {T : Type*} [LinearOrder T] [OrderBot T]

section Units

variable {Ω V : Type*} [Fintype Ω]

/-- Swapping unit `j` with the test unit moves its loss to the last position. -/
theorem unitLoss_swap {n : ℕ} (c : V → T → ℝ)
    (cand : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T)
    (hsymm : ∀ (σ : Equiv.Perm (Fin (n + 1))) z S,
      cand (fun i => z (σ i)) S = cand z (S.image σ))
    (α : ℝ) (j : Fin (n + 1)) (z : Fin (n + 1) → V) :
    safeLossD c cand α (Fin.last n) (fun i => z (Equiv.swap j (Fin.last n) i))
      = safeLossD c cand α j z := by
  unfold safeLossD
  rw [hsymm, image_erase_swap]
  exact testLoss_swap _ α j (fun i => c (z i))

/-- Deterministic leave-one-out bound for data-dependent candidates. -/
theorem unitLoss_loo {n : ℕ} (c : V → T → ℝ)
    (cand : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T)
    {α : ℝ} (hα : 0 ≤ α) (z : Fin (n + 1) → V) (hz : ∀ i, IsLossCurve (c (z i))) :
    ∑ j, safeLossD c cand α j z ≤ α * (n + 1) :=
  leave_one_out_bound (by simp) (fun i => c (z i)) hz hα
    (insert ⊥ (Finset.univ.biUnion fun j => cand z (univ.erase j)))
    (Finset.mem_insert_self _ _) (fun j => cand z (univ.erase j))
    (fun j => (Finset.subset_biUnion_of_mem (fun j => cand z (univ.erase j))
      (Finset.mem_univ j)).trans (Finset.subset_insert _ _))

/-- **Theorem 1 (CRC) for units with data-dependent candidates.** -/
theorem crc_guarantee_units
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ} (Z : Ω → Fin (n + 1) → V)
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → V) → ℝ),
      ∑ ω, p ω * f (fun i => Z ω (σ i)) = ∑ ω, p ω * f (Z ω))
    (c : V → T → ℝ) (hc : ∀ ω i, IsLossCurve (c (Z ω i)))
    (cand : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T)
    (hsymm : ∀ (σ : Equiv.Perm (Fin (n + 1))) z S,
      cand (fun i => z (σ i)) S = cand z (S.image σ))
    {α : ℝ} (hα : 0 ≤ α) :
    ∑ ω, p ω * safeLossD c cand α (Fin.last n) (Z ω) ≤ α := by
  have hsame : ∀ j, ∑ ω, p ω * safeLossD c cand α j (Z ω)
      = ∑ ω, p ω * safeLossD c cand α (Fin.last n) (Z ω) := by
    intro j
    have := hexch (Equiv.swap j (Fin.last n)) (safeLossD c cand α (Fin.last n))
    simpa only [unitLoss_swap c cand hsymm] using this
  have hsum : ((n : ℝ) + 1) * ∑ ω, p ω * safeLossD c cand α (Fin.last n) (Z ω)
      ≤ α * (n + 1) := by
    calc ((n : ℝ) + 1) * ∑ ω, p ω * safeLossD c cand α (Fin.last n) (Z ω)
        = ∑ j : Fin (n + 1), ∑ ω, p ω * safeLossD c cand α j (Z ω) := by
          rw [Finset.sum_congr rfl fun j _ => hsame j]; simp
      _ = ∑ ω, p ω * ∑ j, safeLossD c cand α j (Z ω) := by
          rw [Finset.sum_comm]; simp [Finset.mul_sum]
      _ ≤ ∑ ω, p ω * (α * (n + 1)) :=
          Finset.sum_le_sum fun ω _ =>
            mul_le_mul_of_nonneg_left (unitLoss_loo c cand hα (Z ω) (hc ω)) (hp0 ω)
      _ = α * (n + 1) := by rw [← Finset.sum_mul, hp1, one_mul]
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  nlinarith

/-- **Theorem 4, Part 1, with data-dependent candidates.** If an event forces the
loss of the test unit at the CRC threshold to be `1`, its probability is at most `α`. -/
theorem event_prob_bound_data
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ} (Z : Ω → Fin (n + 1) → V)
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → V) → ℝ),
      ∑ ω, p ω * f (fun i => Z ω (σ i)) = ∑ ω, p ω * f (Z ω))
    (c : V → T → ℝ) (hc : ∀ ω i, IsLossCurve (c (Z ω i)))
    (cand : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T)
    (hsymm : ∀ (σ : Equiv.Perm (Fin (n + 1))) z S,
      cand (fun i => z (σ i)) S = cand z (S.image σ))
    {α : ℝ} (hα : 0 ≤ α) (Event : Ω → Prop)
    (hev : ∀ ω, Event ω → 1 ≤ safeLossD c cand α (Fin.last n) (Z ω)) :
    ∑ ω, p ω * (if Event ω then (1 : ℝ) else 0) ≤ α := by
  refine le_trans (Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (hp0 ω))
    (crc_guarantee_units p hp0 hp1 Z hexch c hc cand hsymm hα)
  split_ifs with h
  · exact hev ω h
  · unfold safeLossD testLoss; exact (hc ω _).nonneg _

/-- **Theorem 2, swap form, with data-dependent candidates.** `Rl j` is the law of the
tuple with unit `j` exchanged with the test unit (`hR`); `tv P (Rl j) ≤ cc j`. -/
theorem gapped_swap_bound_data {n : ℕ}
    (P : Ω → ℝ) (hP0 : ∀ ω, 0 ≤ P ω) (hP1 : ∑ ω, P ω = 1)
    (Rl : Fin (n + 1) → Ω → ℝ) (cc : Fin (n + 1) → ℝ) (Z : Ω → Fin (n + 1) → V)
    (c : V → T → ℝ) (hc : ∀ ω i, IsLossCurve (c (Z ω i)))
    (cand : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T)
    {α : ℝ} (hα : 0 ≤ α)
    (hR : ∀ j, ∑ ω, Rl j ω * safeLossD c cand α (Fin.last n) (Z ω)
      = ∑ ω, P ω * safeLossD c cand α j (Z ω))
    (htv : ∀ j, tv P (Rl j) ≤ cc j) :
    ∑ ω, P ω * safeLossD c cand α (Fin.last n) (Z ω) ≤ α + (∑ j, cc j) / ((n : ℝ) + 1) := by
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have hnn : ∀ j ω, 0 ≤ safeLossD c cand α j (Z ω) := fun j ω => by
    unfold safeLossD testLoss; exact (hc ω _).nonneg _
  have hle : ∀ j ω, safeLossD c cand α j (Z ω) ≤ 1 := fun j ω => by
    unfold safeLossD testLoss; exact (hc ω _).le_one _
  have hLoo : ∑ j, ∑ ω, P ω * safeLossD c cand α j (Z ω) ≤ α * (n + 1) := by
    calc ∑ j, ∑ ω, P ω * safeLossD c cand α j (Z ω)
        = ∑ ω, P ω * ∑ j, safeLossD c cand α j (Z ω) := by
          rw [Finset.sum_comm]; simp [Finset.mul_sum]
      _ ≤ ∑ ω, P ω * (α * (n + 1)) :=
          Finset.sum_le_sum fun ω _ =>
            mul_le_mul_of_nonneg_left (unitLoss_loo c cand hα (Z ω) (hc ω)) (hP0 ω)
      _ = α * (n + 1) := by rw [← Finset.sum_mul, hP1, one_mul]
  have hj : ∀ j, ∑ ω, P ω * safeLossD c cand α (Fin.last n) (Z ω)
      ≤ ∑ ω, P ω * safeLossD c cand α j (Z ω) + cc j := by
    intro j
    have h := expectation_perturbation P (Rl j) (fun ω => safeLossD c cand α (Fin.last n) (Z ω))
      (hnn _) (hle _)
    rw [hR j] at h
    linarith [htv j]
  have hsum : ((n : ℝ) + 1) * ∑ ω, P ω * safeLossD c cand α (Fin.last n) (Z ω)
      ≤ α * (n + 1) + ∑ j, cc j := by
    calc ((n : ℝ) + 1) * ∑ ω, P ω * safeLossD c cand α (Fin.last n) (Z ω)
        = ∑ _j : Fin (n + 1), ∑ ω, P ω * safeLossD c cand α (Fin.last n) (Z ω) := by simp
      _ ≤ ∑ j : Fin (n + 1), (∑ ω, P ω * safeLossD c cand α j (Z ω) + cc j) :=
          Finset.sum_le_sum fun j _ => hj j
      _ = ∑ j, ∑ ω, P ω * safeLossD c cand α j (Z ω) + ∑ j, cc j := Finset.sum_add_distrib
      _ ≤ α * (n + 1) + ∑ j, cc j := by linarith
  rw [← sub_le_iff_le_add', ← mul_le_mul_iff_of_pos_left hpos]
  field_simp
  linarith

/-- **Theorem 2, assembled, with data-dependent candidates:**
`E_P[L_{n+1}(γ̂)] ≤ α + 4 (n−R)/(n+1) β ≤ α + 4 β`. -/
theorem gapped_bound_final_data {n R : ℕ} {β : ℝ} (hβ : 0 ≤ β)
    (P : Ω → ℝ) (hP0 : ∀ ω, 0 ≤ P ω) (hP1 : ∑ ω, P ω = 1)
    (Rl : Fin (n + 1) → Ω → ℝ) (cc : Fin (n + 1) → ℝ) (Z : Ω → Fin (n + 1) → V)
    (c : V → T → ℝ) (hc : ∀ ω i, IsLossCurve (c (Z ω i)))
    (cand : (Fin (n + 1) → V) → Finset (Fin (n + 1)) → Finset T)
    {α : ℝ} (hα : 0 ≤ α)
    (hR : ∀ j, ∑ ω, Rl j ω * safeLossD c cand α (Fin.last n) (Z ω)
      = ∑ ω, P ω * safeLossD c cand α j (Z ω))
    (htv : ∀ j, tv P (Rl j) ≤ cc j)
    (hsumc : ∑ j, cc j = 4 * ((n : ℝ) - R) * β) :
    ∑ ω, P ω * safeLossD c cand α (Fin.last n) (Z ω)
      ≤ α + 4 * ((n : ℝ) - R) / (n + 1) * β ∧
    ∑ ω, P ω * safeLossD c cand α (Fin.last n) (Z ω) ≤ α + 4 * β := by
  have h := gapped_swap_bound_data P hP0 hP1 Rl cc Z c hc cand hα hR htv
  rw [hsumc] at h
  have e : 4 * ((n : ℝ) - R) * β / ((n : ℝ) + 1) = 4 * ((n : ℝ) - R) / (n + 1) * β := by ring
  rw [e] at h
  exact ⟨h, h.trans (by linarith [design_bound_le (n := n) (R := R) hβ])⟩

end Units

end Cmr
