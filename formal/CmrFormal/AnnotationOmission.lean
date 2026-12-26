/-
Limit of the guarantee: incomplete annotation (Section IV-A, first limit).

Purpose : prove that if the annotation omits a share ε of the truly occupied
          cells, the true miss probability of a frame exceeds the labeled one by
          at most ε, and equals it when the omitted cells are missed in the same
          proportion as the labeled ones.
Input   : none (definitions and theorems only).
Output  : `omission_bound`, `omission_eq`.
Run     : see formal/README.md (`formal/check.sh`).

`O` are the cells marked occupied by the annotation, `Ostar ⊇ O` the truly
occupied cells; `missProb` is Eq. (1).
-/
import Mathlib
import CmrFormal.LossCurve

open Finset Classical

set_option linter.deprecated false

namespace Cmr

variable {C : Type*}

/-- Missed cells of `Ostar` split into those of `O` and those of the omitted cells. -/
theorem missed_split (O Ostar : Finset C) (hO : O ⊆ Ostar) (s : C → ℝ) (γ : WithBot ℝ) :
    (Ostar.filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card
      = (O.filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card
        + ((Ostar \ O).filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card := by
  have : Ostar.filter (fun u => ((s u : ℝ) : WithBot ℝ) < γ)
      = O.filter (fun u => ((s u : ℝ) : WithBot ℝ) < γ)
        ∪ (Ostar \ O).filter (fun u => ((s u : ℝ) : WithBot ℝ) < γ) := by
    ext u
    simp only [Finset.mem_filter, Finset.mem_union, Finset.mem_sdiff]
    constructor
    · rintro ⟨h1, h2⟩
      by_cases hu : u ∈ O
      · exact Or.inl ⟨hu, h2⟩
      · exact Or.inr ⟨⟨h1, hu⟩, h2⟩
    · rintro (⟨h1, h2⟩ | ⟨⟨h1, _⟩, h2⟩)
      · exact ⟨hO h1, h2⟩
      · exact ⟨h1, h2⟩
  rw [this, Finset.card_union_of_disjoint]
  rw [Finset.disjoint_left]
  intro u hu hu'
  simp only [Finset.mem_filter, Finset.mem_sdiff] at hu hu'
  exact hu'.1.2 hu.1

/-- **If the annotation omits at most a share `ε` of the occupied cells, the true
miss probability exceeds the labeled one by at most `ε`.** -/
theorem omission_bound (O Ostar : Finset C) (hO : O ⊆ Ostar) (s : C → ℝ) (γ : WithBot ℝ)
    {ε : ℝ} (hε0 : 0 ≤ ε) (hε : ((Ostar \ O).card : ℝ) ≤ ε * Ostar.card) :
    missProb Ostar s γ ≤ missProb O s γ + ε := by
  have hP := missProb_nonneg O s γ
  by_cases hb : Ostar.card = 0
  · have : missProb Ostar s γ = 0 := by unfold missProb; rw [if_pos hb]
    linarith
  have hbpos : (0 : ℝ) < Ostar.card := by exact_mod_cast Nat.pos_of_ne_zero hb
  have hab : (O.card : ℝ) ≤ Ostar.card := by exact_mod_cast Finset.card_le_card hO
  have hsplit := missed_split O Ostar hO s γ
  have hx : (((Ostar \ O).filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ)
      ≤ ((Ostar \ O).card : ℝ) := by exact_mod_cast Finset.card_filter_le _ _
  set m : ℝ := ((O.filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ) with hm
  have hmpos : 0 ≤ m := by positivity
  have hmO : m ≤ O.card := by rw [hm]; exact_mod_cast Finset.card_filter_le _ _
  have hstar : missProb Ostar s γ
      = (m + (((Ostar \ O).filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ)) / Ostar.card := by
    unfold missProb; rw [if_neg hb, hsplit]; push_cast; rfl
  rw [hstar, div_le_iff₀ hbpos]
  by_cases ha : O.card = 0
  · have : m = 0 := by
      have : (O.card : ℝ) = 0 := by exact_mod_cast ha
      linarith
    have : missProb O s γ = 0 := by unfold missProb; rw [if_pos ha]
    nlinarith
  · have hapos : (0 : ℝ) < O.card := by exact_mod_cast Nat.pos_of_ne_zero ha
    have hPO : missProb O s γ = m / O.card := by unfold missProb; rw [if_neg ha]
    have h1 : m ≤ missProb O s γ * Ostar.card := by
      rw [hPO, div_mul_eq_mul_div, le_div_iff₀ hapos]
      nlinarith
    nlinarith

/-- **Omission unrelated to the scores.** If the omitted cells are missed in the
same proportion as the labeled ones, the true and the labeled miss probabilities
coincide. -/
theorem omission_eq (O Ostar : Finset C) (hO : O ⊆ Ostar) (s : C → ℝ) (γ : WithBot ℝ)
    (ha : 0 < O.card)
    (hprop : (((Ostar \ O).filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ) * O.card
      = ((O.filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ) * ((Ostar \ O).card : ℝ)) :
    missProb Ostar s γ = missProb O s γ := by
  have hb : Ostar.card ≠ 0 := by
    have := Finset.card_le_card hO; omega
  have hapos : (0 : ℝ) < O.card := by exact_mod_cast ha
  have hbpos : (0 : ℝ) < Ostar.card := by exact_mod_cast Nat.pos_of_ne_zero hb
  have hsd : ((Ostar \ O).card : ℝ) = Ostar.card - O.card := by
    rw [Finset.card_sdiff_of_subset hO]; push_cast [Nat.cast_sub (Finset.card_le_card hO)]; ring
  have hsplit := missed_split O Ostar hO s γ
  unfold missProb
  rw [if_neg hb, if_neg (by omega), hsplit]
  push_cast
  rw [div_eq_div_iff hbpos.ne' hapos.ne']
  rw [hsd] at hprop
  nlinarith

/-- The number of missed labeled cells is `P_M · |O|` (also when `O` is empty). -/
theorem missed_card_eq (O : Finset C) (s : C → ℝ) (γ : WithBot ℝ) :
    ((O.filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ) = missProb O s γ * O.card := by
  unfold missProb
  by_cases h : O.card = 0
  · rw [Finset.card_eq_zero] at h
    simp [h]
  · rw [if_neg h]
    have : (O.card : ℝ) ≠ 0 := by exact_mod_cast h
    field_simp

/-- **Supplement, "Labels That Omit Occupied Cells".** With `ε = |D|/|O^T|` the
share of omitted cells, `P_M^T ≤ P_M^L + ε (1 − P_M^L)` at every threshold. -/
theorem omission_bound_sharp (O Ostar : Finset C) (hO : O ⊆ Ostar) (s : C → ℝ) (γ : WithBot ℝ)
    (hb : 0 < Ostar.card) :
    missProb Ostar s γ
      ≤ missProb O s γ + (((Ostar \ O).card : ℝ) / Ostar.card) * (1 - missProb O s γ) := by
  have hbpos : (0 : ℝ) < Ostar.card := by exact_mod_cast hb
  have hsplit := missed_split O Ostar hO s γ
  have hmO := missed_card_eq O s γ
  have hx : (((Ostar \ O).filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ)
      ≤ ((Ostar \ O).card : ℝ) := by exact_mod_cast Finset.card_filter_le _ _
  have hsd : ((Ostar \ O).card : ℝ) = Ostar.card - O.card := by
    rw [Finset.card_sdiff_of_subset hO]; push_cast [Nat.cast_sub (Finset.card_le_card hO)]; ring
  have hstar : missProb Ostar s γ * Ostar.card
      = ((O.filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ)
        + (((Ostar \ O).filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ) := by
    unfold missProb
    rw [if_neg (by omega), hsplit]; push_cast
    field_simp
  have e : missProb O s γ + ((Ostar \ O).card : ℝ) / Ostar.card * (1 - missProb O s γ)
      = (missProb O s γ * Ostar.card + ((Ostar \ O).card : ℝ) * (1 - missProb O s γ))
        / Ostar.card := by field_simp
  rw [e, le_div_iff₀ hbpos, hstar, hmO, hsd]
  nlinarith

/-- Equality when every omitted cell is missed. -/
theorem omission_eq_sharp (O Ostar : Finset C) (hO : O ⊆ Ostar) (s : C → ℝ) (γ : WithBot ℝ)
    (hb : 0 < Ostar.card) (hall : ∀ u ∈ Ostar \ O, ((s u : ℝ) : WithBot ℝ) < γ) :
    missProb Ostar s γ
      = missProb O s γ + (((Ostar \ O).card : ℝ) / Ostar.card) * (1 - missProb O s γ) := by
  have hbpos : (0 : ℝ) < Ostar.card := by exact_mod_cast hb
  have hsplit := missed_split O Ostar hO s γ
  have hmO := missed_card_eq O s γ
  have hxall : ((Ostar \ O).filter fun u => ((s u : ℝ) : WithBot ℝ) < γ) = Ostar \ O :=
    Finset.filter_true_of_mem hall
  have hsd : ((Ostar \ O).card : ℝ) = Ostar.card - O.card := by
    rw [Finset.card_sdiff_of_subset hO]; push_cast [Nat.cast_sub (Finset.card_le_card hO)]; ring
  have hstar : missProb Ostar s γ * Ostar.card
      = ((O.filter fun u => ((s u : ℝ) : WithBot ℝ) < γ).card : ℝ) + ((Ostar \ O).card : ℝ) := by
    unfold missProb
    rw [if_neg (by omega), hsplit, hxall]; push_cast
    field_simp
  have e : missProb O s γ + ((Ostar \ O).card : ℝ) / Ostar.card * (1 - missProb O s γ)
      = (missProb O s γ * Ostar.card + ((Ostar \ O).card : ℝ) * (1 - missProb O s γ))
        / Ostar.card := by field_simp
  rw [e, eq_div_iff hbpos.ne', hstar, hmO, hsd]
  ring

end Cmr
