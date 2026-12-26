/-
From cell misses to path collisions (Proposition 3).

Purpose : prove that a planner that never enters the obstacle mask can collide
          only through a reachable missed cell, that the frame loss
          H(γ) = 1{there is a reachable missed cell} is a valid loss curve
          (non-decreasing, in [0,1], zero at -∞), and hence that the rule of
          Eq. (2) applied to H bounds the collision probability by α.
Input   : none (definitions and theorems only).
Output  : `collision_imp_reachableMissed`, `lossH_isLossCurve`,
          `collisions_bounded`.
Run     : see formal/README.md (`formal/check.sh`).

Model: cells `C` with an adjacency relation `adj`; the mask of a frame at
threshold γ is `{u | γ ≤ score u}`. A planner path is `p : ℕ → C` with `k+1`
cells `p 0 … p k`.
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule

open Classical

set_option linter.deprecated false

namespace Cmr

variable {C : Type*}

/-- Obstacle mask at threshold `γ`: cells declared blocked. -/
def mask (s : C → ℝ) (γ : WithBot ℝ) : Set C := {u | γ ≤ ((s u : ℝ) : WithBot ℝ)}

/-- `u` is connected to the start region `S` through cells outside the mask `M`. -/
def Reachable (adj : C → C → Prop) (M S : Set C) (u : C) : Prop :=
  ∃ s ∈ S, s ∉ M ∧ Relation.ReflTransGen (fun a b => adj a b ∧ b ∉ M) s u

/-- Reachable missed cells `A_γ`: occupied cells outside the mask that connect to
the start region through cells outside the mask. -/
def reachableMissed (adj : C → C → Prop) (O S : Set C) (s : C → ℝ) (γ : WithBot ℝ) : Set C :=
  {u | u ∈ O ∧ u ∉ mask s γ ∧ Reachable adj (mask s γ) S u}

/-- A planner path `p 0 … p k` respects the mask: it starts in `S \ M`, moves
between adjacent cells and never enters `M`. -/
structure RespectsMask (adj : C → C → Prop) (M S : Set C) (k : ℕ) (p : ℕ → C) : Prop where
  start : p 0 ∈ S ∧ p 0 ∉ M
  step : ∀ i, i < k → adj (p i) (p (i + 1))
  avoid : ∀ i, i ≤ k → p i ∉ M

/-- Every cell of a mask-respecting path is connected to the start. -/
theorem RespectsMask.reach {adj : C → C → Prop} {M S : Set C} {k : ℕ} {p : ℕ → C}
    (h : RespectsMask adj M S k p) :
    ∀ i, i ≤ k → Relation.ReflTransGen (fun a b => adj a b ∧ b ∉ M) (p 0) (p i) := by
  intro i
  induction i with
  | zero => intro _; exact Relation.ReflTransGen.refl
  | succ i ih =>
    intro hi
    exact (ih (by omega)).tail ⟨h.step i (by omega), h.avoid (i + 1) hi⟩

/-- **Proposition 3, first part.** If a planner that respects the mask enters an
occupied cell, the set of reachable missed cells is non-empty. -/
theorem collision_imp_reachableMissed {adj : C → C → Prop} {O S : Set C} {s : C → ℝ}
    {γ : WithBot ℝ} {k : ℕ} {p : ℕ → C} (h : RespectsMask adj (mask s γ) S k p)
    (hcol : ∃ i, i ≤ k ∧ p i ∈ O) : (reachableMissed adj O S s γ).Nonempty := by
  obtain ⟨i, hi, hO⟩ := hcol
  exact ⟨p i, hO, h.avoid i hi, p 0, h.start.1, h.start.2, h.reach i hi⟩

/-- Frame loss `H(γ) = 1{|A_γ| ≥ 1}`. -/
noncomputable def lossH (adj : C → C → Prop) (O S : Set C) (s : C → ℝ) (γ : WithBot ℝ) : ℝ :=
  if (reachableMissed adj O S s γ).Nonempty then 1 else 0

theorem mask_anti (s : C → ℝ) {γ γ' : WithBot ℝ} (h : γ ≤ γ') : mask s γ' ⊆ mask s γ :=
  fun _ hu => le_trans h hu

/-- The set of reachable missed cells grows with the threshold. -/
theorem reachableMissed_mono (adj : C → C → Prop) (O S : Set C) (s : C → ℝ) :
    Monotone (reachableMissed adj O S s) := by
  intro γ γ' h u ⟨hO, hu, x, hxS, hx, hr⟩
  have hsub := mask_anti s h
  refine ⟨hO, fun hm => hu (hsub hm), x, hxS, fun hm => hx (hsub hm), ?_⟩
  exact Relation.ReflTransGen.mono (fun _ _ hab => ⟨hab.1, fun hm => hab.2 (hsub hm)⟩) _ _ hr

/-- At -∞ everything is masked, so no cell is reachable and missed. -/
theorem reachableMissed_bot (adj : C → C → Prop) (O S : Set C) (s : C → ℝ) :
    reachableMissed adj O S s ⊥ = ∅ := by
  ext u
  simp only [reachableMissed, mask, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]
  rintro ⟨-, hu, -⟩
  exact hu bot_le

/-- **Proposition 3, second part.** `H` is a loss curve, so Theorem 1 applies to it. -/
theorem lossH_isLossCurve (adj : C → C → Prop) (O S : Set C) (s : C → ℝ) :
    IsLossCurve (lossH adj O S s) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro γ γ' h
    unfold lossH
    by_cases h1 : (reachableMissed adj O S s γ).Nonempty
    · have h2 : (reachableMissed adj O S s γ').Nonempty :=
        h1.mono (reachableMissed_mono adj O S s h)
      rw [if_pos h1, if_pos h2]
    · rw [if_neg h1]; split_ifs <;> norm_num
  · intro γ; unfold lossH; split_ifs <;> norm_num
  · intro γ; unfold lossH; split_ifs <;> norm_num
  · unfold lossH
    rw [reachableMissed_bot]; simp

/-- The planner-independent event "some occupied cell is missed". -/
noncomputable def lossAny (O : Set C) (s : C → ℝ) (γ : WithBot ℝ) : ℝ :=
  if ∃ u, u ∈ O ∧ u ∉ mask s γ then 1 else 0

/-- Section IV-D: the event that counts every missed occupied cell is never
smaller than `H` for the same mask, so `H` gives the tighter bound. -/
theorem lossH_le_lossAny (adj : C → C → Prop) (O S : Set C) (s : C → ℝ) (γ : WithBot ℝ) :
    lossH adj O S s γ ≤ lossAny O s γ := by
  unfold lossH lossAny
  by_cases h : (reachableMissed adj O S s γ).Nonempty
  · obtain ⟨u, hu⟩ := h
    have hex : ∃ u, u ∈ O ∧ u ∉ mask s γ := ⟨u, hu.1, hu.2.1⟩
    rw [if_pos (show (reachableMissed adj O S s γ).Nonempty from ⟨u, hu⟩), if_pos hex]
  · rw [if_neg h]; split_ifs <;> norm_num

/-- **Proposition 3, third part.** Let `n+1` frames have collision events
`Collision j γ` (for any planner family that respects the mask at threshold `γ`,
each collision implies `H = 1`). Setting `γ̂` by Eq. (2) with `H` as the loss, the
number of collisions when each frame is in turn the test frame is at most
`α (n+1)`; the expectation form follows from `crc_guarantee_exchangeable`. -/
theorem collisions_bounded {ι : Type*} [Fintype ι] [DecidableEq ι] {n : ℕ}
    (hn : Fintype.card ι = n + 1) (adj : ι → C → C → Prop) (O S : ι → Set C)
    (s : ι → C → ℝ) (Collision : ι → WithBot ℝ → Prop)
    (hcol : ∀ j γ, Collision j γ → 1 ≤ lossH (adj j) (O j) (S j) (s j) γ)
    (Γ : Finset (WithBot ℝ)) {α : ℝ} (hα : 0 ≤ α) :
    ∑ j, (if Collision j (rule Γ (fun i => lossH (adj i) (O i) (S i) (s i)) α
        (Finset.univ.erase j)) then (1 : ℝ) else 0) ≤ α * (n + 1) := by
  refine le_trans (Finset.sum_le_sum fun j _ => ?_)
    (leave_one_out_bound hn (fun i => lossH (adj i) (O i) (S i) (s i))
      (fun i => lossH_isLossCurve _ _ _ _) hα (insert ⊥ Γ) (Finset.mem_insert_self _ _)
      (fun _ => Γ) (fun _ => Finset.subset_insert _ _))
  split_ifs with hc
  · exact hcol j _ hc
  · exact (lossH_isLossCurve _ _ _ _).nonneg _

end Cmr
