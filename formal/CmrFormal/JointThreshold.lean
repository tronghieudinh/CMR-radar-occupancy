/-
Lemma 1 of the paper: loss-curve properties of the beta-safe and vehicle
losses and calibration invariance of the joint threshold.

Purpose : prove that (i) a weighted miss fraction with fixed non-negative weights (the
          range-weighted regular loss, the cluster-weighted edge loss, and the vehicle
          loss over window maxima) satisfies (L1)-(L3); (ii) a convex combination of
          loss curves does; (iii) the threshold rule, the window maximum, and the joint
          threshold min(γ_safe, γ_veh) commute with every strictly increasing map h.
Input   : none (definitions and theorems only).
Output  : `wMiss_isLossCurve`, `IsLossCurve.convex`, `wMiss_map`, `windowMax_map`,
          `rule_map_curves`, `joint_map`, `wMiss_one_of_above`.
Run     : see formal/README.md (`formal/check.sh`).

The weights (range decay, cluster size |C|^(-β), vehicle windows) are functions of the
labels and the geometry only, never of the scores; this is what (i) needs.
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule
import CmrFormal.CalibrationInvariance

open Finset Classical

set_option linter.deprecated false

namespace Cmr

variable {C ι : Type*}

/-- Weighted miss fraction over a finite item set `I` with weights `w`: the share of
the weight of the items whose score is below the threshold (`0` if the weight is `0`). -/
noncomputable def wMiss (I : Finset C) (w : C → ℝ) (s : C → ℝ) (γ : WithBot ℝ) : ℝ :=
  if ∑ u ∈ I, w u = 0 then 0
  else (∑ u ∈ I.filter (fun u => ((s u : ℝ) : WithBot ℝ) < γ), w u) / ∑ u ∈ I, w u

/-- **Lemma 1 (i).** The weighted miss fraction with non-negative weights is a loss
curve. This covers `L^reg` (range weights `exp(-r/r0)·1{r ≤ r_max}`), `L^edge`
(cluster weights `|C|^(-β)`) and, with unit weights on vehicles, `L^veh`. -/
theorem wMiss_isLossCurve (I : Finset C) (w : C → ℝ) (hw : ∀ u, 0 ≤ w u) (s : C → ℝ) :
    IsLossCurve (wMiss I w s) := by
  have hpos : 0 ≤ ∑ u ∈ I, w u := Finset.sum_nonneg fun u _ => hw u
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro γ γ' h
    unfold wMiss
    split_ifs with h0
    · exact le_rfl
    · have hp : 0 < ∑ u ∈ I, w u := lt_of_le_of_ne hpos (Ne.symm h0)
      apply div_le_div_of_nonneg_right _ hp.le
      apply Finset.sum_le_sum_of_subset_of_nonneg
      · exact Finset.monotone_filter_right I (fun u _ hu => lt_of_lt_of_le hu h)
      · intro u _ _; exact hw u
  · intro γ
    unfold wMiss
    split_ifs with h0
    · exact le_rfl
    · exact div_nonneg (Finset.sum_nonneg fun u _ => hw u) hpos
  · intro γ
    unfold wMiss
    split_ifs with h0
    · exact zero_le_one
    · have hp : 0 < ∑ u ∈ I, w u := lt_of_le_of_ne hpos (Ne.symm h0)
      rw [div_le_one hp]
      exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
        (fun u _ _ => hw u)
  · unfold wMiss
    split_ifs with h0
    · rfl
    · simp

/-- Convention of the design: with a threshold above every score of a non-empty item
set of positive weight, the loss is `1` (`L(+∞) = 1`). -/
theorem wMiss_one_of_above (I : Finset C) (w : C → ℝ) (s : C → ℝ) (γ : WithBot ℝ)
    (hpos : ∑ u ∈ I, w u ≠ 0) (hall : ∀ u ∈ I, ((s u : ℝ) : WithBot ℝ) < γ) :
    wMiss I w s γ = 1 := by
  unfold wMiss
  rw [if_neg hpos, Finset.filter_true_of_mem hall, div_self hpos]

/-- **Lemma 1 (ii).** A convex combination of loss curves is a loss curve:
`L^safe = (1-μ) L^reg + μ L^edge`. -/
theorem IsLossCurve.convex {T : Type*} [Preorder T] [OrderBot T] {L₁ L₂ : T → ℝ}
    (h₁ : IsLossCurve L₁) (h₂ : IsLossCurve L₂) {μ : ℝ} (hμ0 : 0 ≤ μ) (hμ1 : μ ≤ 1) :
    IsLossCurve (fun t => (1 - μ) * L₁ t + μ * L₂ t) := by
  have h : 0 ≤ 1 - μ := by linarith
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro a b hab
    have := h₁.mono hab; have := h₂.mono hab
    nlinarith
  · intro t; have := h₁.nonneg t; have := h₂.nonneg t; positivity
  · intro t; have := h₁.le_one t; have := h₂.le_one t; nlinarith
  · simp [h₁.bot, h₂.bot]

/-- **Lemma 1 (iii), losses.** A strictly increasing map of the scores and of the
threshold does not change the weighted miss fraction. -/
theorem wMiss_map {h : ℝ → ℝ} (hs : StrictMono h) (I : Finset C) (w : C → ℝ) (s : C → ℝ)
    (γ : WithBot ℝ) : wMiss I w (h ∘ s) (calT h γ) = wMiss I w s γ := by
  unfold wMiss
  simp only [Function.comp_apply, lt_calT_iff hs]

/-- The maximum of the scores in a window (the vehicle score `s̃_p`) commutes with a
non-decreasing map. -/
theorem windowMax_map {h : ℝ → ℝ} (hm : Monotone h) (W : Finset C) (hW : W.Nonempty)
    (s : C → ℝ) : h (W.sup' hW s) = W.sup' hW (h ∘ s) :=
  Finset.apply_sup'_eq_sup'_comp hW h (fun x y => hm.map_sup x y)

/-- **Lemma 1 (iii), rule.** For any family of curves such that mapping scores and
thresholds by `h` leaves each curve unchanged, the threshold of Eq. (2) computed on
the candidate set `h(Γ)` is `h` of the threshold on `Γ`. -/
theorem rule_map_curves {h : ℝ → ℝ} (hs : StrictMono h) (Lraw Lcal : ι → WithBot ℝ → ℝ)
    (hL : ∀ i γ, Lcal i (calT h γ) = Lraw i γ) (α : ℝ) (Γ : Finset (WithBot ℝ))
    (S : Finset ι) :
    rule (Γ.image (calT h)) Lcal α S = calT h (rule Γ Lraw α S) := by
  have hmono : Monotone (calT h) := by
    intro a b hab
    induction a using WithBot.recBotCoe <;> induction b using WithBot.recBotCoe <;>
      simp_all [calT, hs.le_iff_le]
  have hfe : ∀ g, Feasible Lcal α S (calT h g) ↔ Feasible Lraw α S g := by
    intro g; unfold Feasible; simp only [hL]
  unfold rule
  have himg : (Γ.image (calT h)).filter (Feasible Lcal α S)
      = (Γ.filter (Feasible Lraw α S)).image (calT h) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_image]
    constructor
    · rintro ⟨⟨g, hg, rfl⟩, hf⟩; exact ⟨g, ⟨hg, (hfe g).1 hf⟩, rfl⟩
    · rintro ⟨g, ⟨hg, hf⟩, rfl⟩; exact ⟨⟨g, hg, rfl⟩, (hfe g).2 hf⟩
  rw [himg, Finset.sup_image]
  exact (Finset.apply_sup_eq_sup_comp_of_linearOrder (calT h) hmono (by simp [calT])
    (s := Finset.filter (Feasible Lraw α S) Γ) (f := id)).symm

/-- **Lemma 1 (iii), joint threshold.** `γ̂_joint = min(γ̂_safe, γ̂_veh)` is equivariant:
`γ̂_joint(h∘s) = h(γ̂_joint(s))` for every strictly increasing `h`. -/
theorem joint_map {h : ℝ → ℝ} (hs : StrictMono h) (Ls Lv Ls' Lv' : ι → WithBot ℝ → ℝ)
    (hs' : ∀ i γ, Ls' i (calT h γ) = Ls i γ) (hv' : ∀ i γ, Lv' i (calT h γ) = Lv i γ)
    (αs αv : ℝ) (Γ : Finset (WithBot ℝ)) (S Sv : Finset ι) :
    min (rule (Γ.image (calT h)) Ls' αs S) (rule (Γ.image (calT h)) Lv' αv Sv)
      = calT h (min (rule Γ Ls αs S) (rule Γ Lv αv Sv)) := by
  have hmono : Monotone (calT h) := by
    intro a b hab
    induction a using WithBot.recBotCoe <;> induction b using WithBot.recBotCoe <;>
      simp_all [calT, hs.le_iff_le]
  rw [rule_map_curves hs Ls Ls' hs' αs Γ S, rule_map_curves hs Lv Lv' hv' αv Γ Sv]
  exact (hmono.map_min).symm

end Cmr
