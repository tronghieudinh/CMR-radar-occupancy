/-
Proposition 5 of the supplement: loss parameters chosen on the calibration units themselves.

Purpose : the expected loss of a new unit is at most `α + δ` when the loss parameter `θ̂_n` is chosen from the `n`
          calibration units by a rule that does not depend on their order, the CRC threshold is calibrated on the same
          units with the losses of `θ̂_n`, and `δ` is the probability that `θ̂_n` differs from the parameter chosen
          from all `n+1` units (addendum B40, Section "Why Selection and Calibration Share Validation Data").
          A second lemma gives the offline--online remark of Proposition 3: the mean over all frames of a unit
          is at most the mean over the eligible frames when the other frames have loss zero.
Input   : none (definitions and theorems only).
Output  : `selection_stability`, `eligible_average_le`.
Run     : see formal/README.md (`formal/check.sh`).

Modelling choices: finite probability space with weights `p`; units `Z ω i : U`; a family of loss curves
`L θ u` (each satisfying (L1)--(L3)); the candidate set is a fixed finite `Γ`; `sel1` is a symmetric function of
`n+1` units, `selN` any function of `n` units (the first `n` of them).
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule

open Finset Classical

namespace Cmr

variable {T : Type*} [LinearOrder T] [OrderBot T]

section Selection

variable {Ω U Θ : Type*} [Fintype Ω]

/-- **Proposition 5.** Expected loss of the new unit when the loss parameter is selected from the labeled units:
at most `α` plus the probability that the parameter would change if the new unit joined the selection. -/
theorem selection_stability
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ}
    (Z : Ω → Fin (n + 1) → U) (L : Θ → U → T → ℝ) (hL : ∀ θ u, IsLossCurve (L θ u))
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → U) → ℝ),
      ∑ ω, p ω * f (fun i => Z ω (σ i)) = ∑ ω, p ω * f (Z ω))
    (selN : (Fin n → U) → Θ) (sel1 : (Fin (n + 1) → U) → Θ)
    (hsym : ∀ (σ : Equiv.Perm (Fin (n + 1))) z, sel1 (fun i => z (σ i)) = sel1 z)
    (Γ : Finset T) {α : ℝ} (hα : 0 ≤ α) :
    ∑ ω, p ω * testLoss Γ α (Fin.last n)
        (fun i => L (selN (fun k => Z ω (Fin.castSucc k))) (Z ω i))
      ≤ α + ∑ ω, p ω * (if selN (fun k => Z ω (Fin.castSucc k)) = sel1 (Z ω) then 0 else 1) := by
  -- Step 1: with the parameter chosen from all `n+1` units the losses stay exchangeable.
  have hX : ∀ ω i, IsLossCurve (L (sel1 (Z ω)) (Z ω i)) := fun ω i => hL _ _
  have hexchX : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → T → ℝ) → ℝ),
      ∑ ω, p ω * f (fun i => L (sel1 (Z ω)) (Z ω (σ i)))
        = ∑ ω, p ω * f (fun i => L (sel1 (Z ω)) (Z ω i)) := by
    intro σ f
    have e : ∀ ω, (fun i => L (sel1 (Z ω)) (Z ω (σ i)))
        = fun i => L (sel1 (fun j => Z ω (σ j))) ((fun j => Z ω (σ j)) i) := by
      intro ω; funext i; rw [hsym]
    simp_rw [e]
    exact hexch σ (fun z => f (fun i => L (sel1 z) (z i)))
  have h1 : ∑ ω, p ω * testLoss Γ α (Fin.last n) (fun i => L (sel1 (Z ω)) (Z ω i)) ≤ α :=
    crc_guarantee_exchangeable_data p hp0 hp1 (fun ω i => L (sel1 (Z ω)) (Z ω i)) hX hexchX
      (fun _ _ => Γ) (fun _ _ _ => rfl) hα
  -- Step 2: pointwise, the two test losses coincide unless the parameter changes, and the loss lies in [0,1].
  have hpt : ∀ ω, p ω * testLoss Γ α (Fin.last n)
        (fun i => L (selN (fun k => Z ω (Fin.castSucc k))) (Z ω i))
      ≤ p ω * testLoss Γ α (Fin.last n) (fun i => L (sel1 (Z ω)) (Z ω i))
        + p ω * (if selN (fun k => Z ω (Fin.castSucc k)) = sel1 (Z ω) then 0 else 1) := by
    intro ω
    by_cases h : selN (fun k => Z ω (Fin.castSucc k)) = sel1 (Z ω)
    · simp [h]
    · simp only [h, if_false]
      have hle : testLoss Γ α (Fin.last n)
          (fun i => L (selN (fun k => Z ω (Fin.castSucc k))) (Z ω i)) ≤ 1 :=
        (hL _ _).le_one _
      have hge : 0 ≤ testLoss Γ α (Fin.last n) (fun i => L (sel1 (Z ω)) (Z ω i)) :=
        (hL _ _).nonneg _
      have := hp0 ω
      nlinarith
  calc ∑ ω, p ω * testLoss Γ α (Fin.last n)
          (fun i => L (selN (fun k => Z ω (Fin.castSucc k))) (Z ω i))
      ≤ ∑ ω, (p ω * testLoss Γ α (Fin.last n) (fun i => L (sel1 (Z ω)) (Z ω i))
          + p ω * (if selN (fun k => Z ω (Fin.castSucc k)) = sel1 (Z ω) then 0 else 1)) :=
        Finset.sum_le_sum fun ω _ => hpt ω
    _ = ∑ ω, p ω * testLoss Γ α (Fin.last n) (fun i => L (sel1 (Z ω)) (Z ω i))
          + ∑ ω, p ω * (if selN (fun k => Z ω (Fin.castSucc k)) = sel1 (Z ω) then 0 else 1) :=
        Finset.sum_add_distrib
    _ ≤ α + ∑ ω, p ω * (if selN (fun k => Z ω (Fin.castSucc k)) = sel1 (Z ω) then 0 else 1) := by
        linarith

end Selection

/-- Proposition 3, offline--online remark: when the frames outside the eligible set `A` have loss zero, the mean
over all frames `B` is at most the mean over the eligible frames. -/
theorem eligible_average_le {ι : Type*} (A B : Finset ι) (hAB : A ⊆ B) (hA : 0 < A.card)
    (L : ι → ℝ) (h0 : ∀ i ∈ B, 0 ≤ L i) (hz : ∀ i ∈ B, i ∉ A → L i = 0) :
    (∑ i ∈ B, L i) / B.card ≤ (∑ i ∈ A, L i) / A.card := by
  have hsum : ∑ i ∈ B, L i = ∑ i ∈ A, L i :=
    (Finset.sum_subset hAB fun i hi hiA => hz i hi hiA).symm
  rw [hsum]
  have hS : 0 ≤ ∑ i ∈ A, L i := Finset.sum_nonneg fun i hi => h0 i (hAB hi)
  have hAr : (0 : ℝ) < A.card := by exact_mod_cast hA
  have hle : (A.card : ℝ) ≤ B.card := by exact_mod_cast Finset.card_le_card hAB
  exact div_le_div_of_nonneg_left hS hAr hle

end Cmr
