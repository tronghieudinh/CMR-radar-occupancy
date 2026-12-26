/-
Loss curves and the per-frame rates of Eq. (1) of the paper.

Purpose : define the per-frame miss probability P_M and false-alarm
          probability P_FA of a thresholded score map, and prove the
          properties that the rest of the formalization relies on.
Input   : none (definitions and lemmas only).
Output  : theorems `missProb_mono`, `falseAlarm_anti`, `missProb_bot`,
          `IsLossCurve.blockMean` (used by the block-level corollary).
Run     : see formal/README.md (`formal/check.sh`).

Thresholds live in `WithBot ℝ`, where `⊥` plays the role of -∞ (every cell is
masked, no cell is missed).
-/
import Mathlib

open Classical

namespace Cmr

/-- A loss curve over an ordered threshold type: non-decreasing, values in
[0,1], and zero at the bottom threshold (-∞). These are exactly the
hypotheses of conformal risk control used in Theorem 1. -/
structure IsLossCurve {T : Type*} [Preorder T] [OrderBot T] (L : T → ℝ) : Prop where
  mono : Monotone L
  nonneg : ∀ t, 0 ≤ L t
  le_one : ∀ t, L t ≤ 1
  bot : L ⊥ = 0

section Rates

variable {C : Type*}

/-- Per-frame miss probability, Eq. (1): fraction of occupied cells `O` whose
score is below the threshold; `0` if there is no occupied cell. -/
noncomputable def missProb (O : Finset C) (s : C → ℝ) (γ : WithBot ℝ) : ℝ :=
  if O.card = 0 then 0 else ((O.filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ) / O.card

/-- Per-frame false-alarm probability, Eq. (1): fraction of free cells `F`
whose score is at least the threshold; `0` if there is no free cell. -/
noncomputable def falseAlarm (F : Finset C) (s : C → ℝ) (γ : WithBot ℝ) : ℝ :=
  if F.card = 0 then 0 else ((F.filter fun u => γ ≤ ((s u : ℝ) : WithBot ℝ)).card : ℝ) / F.card

theorem missProb_nonneg (O : Finset C) (s : C → ℝ) (γ : WithBot ℝ) : 0 ≤ missProb O s γ := by
  unfold missProb; split_ifs <;> positivity

theorem missProb_le_one (O : Finset C) (s : C → ℝ) (γ : WithBot ℝ) : missProb O s γ ≤ 1 := by
  unfold missProb
  split_ifs with h
  · exact zero_le_one
  · have hpos : (0 : ℝ) < O.card := by exact_mod_cast Nat.pos_of_ne_zero h
    rw [div_le_one hpos]
    exact_mod_cast Finset.card_filter_le _ _

/-- P_M is non-decreasing in the threshold. -/
theorem missProb_mono (O : Finset C) (s : C → ℝ) : Monotone (missProb O s) := by
  intro γ γ' hγ
  unfold missProb
  split_ifs with h
  · exact le_refl _
  · have hpos : (0 : ℝ) < O.card := by exact_mod_cast Nat.pos_of_ne_zero h
    apply div_le_div_of_nonneg_right _ hpos.le
    exact_mod_cast Finset.card_le_card (Finset.monotone_filter_right O
      (fun u _ hu => lt_of_lt_of_le hu hγ))

/-- At the threshold -∞ no cell is missed. -/
theorem missProb_bot (O : Finset C) (s : C → ℝ) : missProb O s ⊥ = 0 := by
  unfold missProb
  split_ifs with h
  · rfl
  · simp

/-- Every miss-probability curve is a loss curve in the sense of CRC. -/
theorem missProb_isLossCurve (O : Finset C) (s : C → ℝ) : IsLossCurve (missProb O s) :=
  ⟨missProb_mono O s, missProb_nonneg O s, missProb_le_one O s, missProb_bot O s⟩

/-- P_FA is non-increasing in the threshold. -/
theorem falseAlarm_anti (F : Finset C) (s : C → ℝ) : Antitone (falseAlarm F s) := by
  intro γ γ' hγ
  unfold falseAlarm
  split_ifs with h
  · exact le_refl _
  · have hpos : (0 : ℝ) < F.card := by exact_mod_cast Nat.pos_of_ne_zero h
    apply div_le_div_of_nonneg_right _ hpos.le
    exact_mod_cast Finset.card_le_card (Finset.monotone_filter_right F
      (fun u _ hu => le_trans hγ hu))

end Rates

/-- The mean of the loss curves of a non-empty block of frames is again a loss
curve. This is why Corollary 1 (block level) follows from Theorem 1 with blocks
as units. -/
theorem IsLossCurve.blockMean {ι T : Type*} [Preorder T] [OrderBot T] (B : Finset ι)
    (hB : B.Nonempty) (L : ι → T → ℝ) (hL : ∀ i, IsLossCurve (L i)) :
    IsLossCurve (fun t => (∑ i ∈ B, L i t) / B.card) := by
  have hc : (0 : ℝ) < B.card := by exact_mod_cast hB.card_pos
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro a b hab
    exact div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => (hL i).mono hab) hc.le
  · intro t; exact div_nonneg (Finset.sum_nonneg fun i _ => (hL i).nonneg t) hc.le
  · intro t
    rw [div_le_one hc]
    calc ∑ i ∈ B, L i t ≤ ∑ _i ∈ B, (1 : ℝ) := Finset.sum_le_sum fun i _ => (hL i).le_one t
      _ = B.card := by simp
  · simp [(hL _).bot]

end Cmr
