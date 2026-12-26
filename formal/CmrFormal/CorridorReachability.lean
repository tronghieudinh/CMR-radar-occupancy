/-
Corridor-restricted and goal-consistent reachability (Theorem 4 of the paper).

Purpose : prove (i) the corridor loss H_K and the goal-consistent loss H_{K,G} are loss
          curves, so Theorem 1 applies; (ii) collisions of every K-confined planner
          require a K-reachable missed cell, and "goal found and collision" requires a
          goal-consistent one, so Pr{Found ∧ Coll} <= α for the threshold set with
          H_{K,G}; (iii) the deterministic dominance order
              H_{K,G} <= H_K <= H   ⇒   γ̂_H <= γ̂_K <= γ̂_{K,G}
              ⇒   P_FA(γ̂_{K,G}) <= P_FA(γ̂_K) <= P_FA(γ̂_H).
Input   : none (definitions and theorems only).
Output  : `lossK_isLossCurve`, `lossKG_isLossCurve`, `lossKG_le_lossK`, `lossK_le_lossH`,
          `confined_collision_imp`, `found_collision_imp`, `event_prob_bound`,
          `rule_anti`, `pfa_dominance`.
Run     : see formal/README.md (`formal/check.sh`).

The corridor `K`, start region `S`, goal region `G`, adjacency and occupied set `O` are
fixed parameters: they do not depend on the scores or on the labels of the unit, which
is the independence assumption of the theorem.
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule
import CmrFormal.PathCollision

open Classical

set_option linter.deprecated false

namespace Cmr

variable {C : Type*}

/-- One move of a corridor-confined walk: adjacent, inside `K`, outside the mask. -/
def stepK (adj : C → C → Prop) (K M : Set C) (a b : C) : Prop := adj a b ∧ b ∈ K ∧ b ∉ M

/-- Missed occupied cells of the corridor that connect to the start region inside `K`. -/
def missedK (adj : C → C → Prop) (K O S : Set C) (s : C → ℝ) (γ : WithBot ℝ) : Set C :=
  {u | u ∈ O ∧ u ∈ K ∧ u ∉ mask s γ ∧
    ∃ x ∈ S, x ∈ K ∧ x ∉ mask s γ ∧ Relation.ReflTransGen (stepK adj K (mask s γ)) x u}

/-- Goal-consistent version: the missed cell also leads to the goal region inside `K`. -/
def missedKG (adj : C → C → Prop) (K O S G : Set C) (s : C → ℝ) (γ : WithBot ℝ) : Set C :=
  {u | u ∈ missedK adj K O S s γ ∧
    ∃ g ∈ G, Relation.ReflTransGen (stepK adj K (mask s γ)) u g}

noncomputable def lossK (adj : C → C → Prop) (K O S : Set C) (s : C → ℝ) (γ : WithBot ℝ) : ℝ :=
  if (missedK adj K O S s γ).Nonempty then 1 else 0

noncomputable def lossKG (adj : C → C → Prop) (K O S G : Set C) (s : C → ℝ)
    (γ : WithBot ℝ) : ℝ :=
  if (missedKG adj K O S G s γ).Nonempty then 1 else 0

theorem stepK_mono (adj : C → C → Prop) (K : Set C) (s : C → ℝ) {γ γ' : WithBot ℝ}
    (h : γ ≤ γ') {a b : C} (hab : stepK adj K (mask s γ) a b) : stepK adj K (mask s γ') a b :=
  ⟨hab.1, hab.2.1, fun hm => hab.2.2 (mask_anti s h hm)⟩

theorem missedK_mono (adj : C → C → Prop) (K O S : Set C) (s : C → ℝ) :
    Monotone (missedK adj K O S s) := by
  intro γ γ' h u ⟨hO, hK, hu, x, hxS, hxK, hx, hr⟩
  have hsub := mask_anti s h
  refine ⟨hO, hK, fun hm => hu (hsub hm), x, hxS, hxK, fun hm => hx (hsub hm), ?_⟩
  exact Relation.ReflTransGen.mono (fun _ _ hab => stepK_mono adj K s h hab) _ _ hr

theorem missedKG_mono (adj : C → C → Prop) (K O S G : Set C) (s : C → ℝ) :
    Monotone (missedKG adj K O S G s) := by
  intro γ γ' h u ⟨hu, g, hg, hr⟩
  exact ⟨missedK_mono adj K O S s h hu, g, hg,
    Relation.ReflTransGen.mono (fun _ _ hab => stepK_mono adj K s h hab) _ _ hr⟩

theorem missedK_bot (adj : C → C → Prop) (K O S : Set C) (s : C → ℝ) :
    missedK adj K O S s ⊥ = ∅ := by
  ext u
  simp only [missedK, mask, Set.mem_setOf_eq, Set.mem_empty_iff_false, iff_false]
  rintro ⟨-, -, hu, -⟩
  exact hu bot_le

/-- **Theorem 4 (i).** `H_K` is a loss curve. -/
theorem lossK_isLossCurve (adj : C → C → Prop) (K O S : Set C) (s : C → ℝ) :
    IsLossCurve (lossK adj K O S s) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro γ γ' h
    unfold lossK
    by_cases h1 : (missedK adj K O S s γ).Nonempty
    · rw [if_pos h1, if_pos (h1.mono (missedK_mono adj K O S s h))]
    · rw [if_neg h1]; split_ifs <;> norm_num
  · intro γ; unfold lossK; split_ifs <;> norm_num
  · intro γ; unfold lossK; split_ifs <;> norm_num
  · unfold lossK; rw [missedK_bot]; simp

/-- **Theorem 4 (i).** `H_{K,G}` is a loss curve. -/
theorem lossKG_isLossCurve (adj : C → C → Prop) (K O S G : Set C) (s : C → ℝ) :
    IsLossCurve (lossKG adj K O S G s) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro γ γ' h
    unfold lossKG
    by_cases h1 : (missedKG adj K O S G s γ).Nonempty
    · rw [if_pos h1, if_pos (h1.mono (missedKG_mono adj K O S G s h))]
    · rw [if_neg h1]; split_ifs <;> norm_num
  · intro γ; unfold lossKG; split_ifs <;> norm_num
  · intro γ; unfold lossKG; split_ifs <;> norm_num
  · unfold lossKG
    have : missedKG adj K O S G s ⊥ = ∅ := by
      ext u
      simp only [Set.mem_empty_iff_false, iff_false]
      intro ⟨hu, _⟩
      rw [missedK_bot] at hu
      exact hu
    rw [this]; simp

/-- **Theorem 4 (ii), dominance of the losses**: `H_{K,G} ≤ H_K`. -/
theorem lossKG_le_lossK (adj : C → C → Prop) (K O S G : Set C) (s : C → ℝ) (γ : WithBot ℝ) :
    lossKG adj K O S G s γ ≤ lossK adj K O S s γ := by
  unfold lossKG lossK
  by_cases h : (missedKG adj K O S G s γ).Nonempty
  · have hsub : missedKG adj K O S G s γ ⊆ missedK adj K O S s γ := fun u hu => hu.1
    rw [if_pos h, if_pos (h.mono hsub)]
  · rw [if_neg h]; split_ifs <;> norm_num

/-- **Theorem 4 (ii), dominance of the losses**: `H_K ≤ H` (the global loss of
Proposition 3, with unrestricted reachability). -/
theorem lossK_le_lossH (adj : C → C → Prop) (K O S : Set C) (s : C → ℝ) (γ : WithBot ℝ) :
    lossK adj K O S s γ ≤ lossH adj O S s γ := by
  unfold lossK lossH
  by_cases h : (missedK adj K O S s γ).Nonempty
  · obtain ⟨u, hO, hKu, hu, x, hxS, hxK, hx, hr⟩ := h
    have hne : (reachableMissed adj O S s γ).Nonempty :=
      ⟨u, hO, hu, x, hxS, hx,
        Relation.ReflTransGen.mono (fun _ _ hab => ⟨hab.1, hab.2.2⟩) _ _ hr⟩
    rw [if_pos ⟨u, hO, hKu, hu, x, hxS, hxK, hx, hr⟩, if_pos hne]
  · rw [if_neg h]; split_ifs <;> norm_num

/-- A planner path `p 0 … p k` confined to the corridor `K`, respecting the mask. -/
structure ConfinedPath (adj : C → C → Prop) (K M S : Set C) (k : ℕ) (p : ℕ → C) : Prop where
  start : p 0 ∈ S
  inK : ∀ i, i ≤ k → p i ∈ K
  avoid : ∀ i, i ≤ k → p i ∉ M
  step : ∀ i, i < k → adj (p i) (p (i + 1))

theorem ConfinedPath.walk {adj : C → C → Prop} {K M S : Set C} {k : ℕ} {p : ℕ → C}
    (h : ConfinedPath adj K M S k p) :
    ∀ i j, i ≤ j → j ≤ k → Relation.ReflTransGen (stepK adj K M) (p i) (p j) := by
  intro i j hij
  induction j, hij using Nat.le_induction with
  | base => intro _; exact Relation.ReflTransGen.refl
  | succ j hij ih =>
    intro hj
    exact (ih (by omega)).tail ⟨h.step j (by omega), h.inK _ hj, h.avoid _ hj⟩

/-- **Theorem 4 (ii), safety.** A collision of any `K`-confined mask-respecting planner
implies `H_K = 1`. -/
theorem confined_collision_imp {adj : C → C → Prop} {K O S : Set C} {s : C → ℝ}
    {γ : WithBot ℝ} {k : ℕ} {p : ℕ → C} (h : ConfinedPath adj K (mask s γ) S k p)
    (hcol : ∃ i, i ≤ k ∧ p i ∈ O) : lossK adj K O S s γ = 1 := by
  obtain ⟨i, hi, hO⟩ := hcol
  unfold lossK
  rw [if_pos]
  exact ⟨p i, hO, h.inK i hi, h.avoid i hi, p 0, h.start, h.inK 0 (Nat.zero_le _),
    h.avoid 0 (Nat.zero_le _), h.walk 0 i (Nat.zero_le _) hi⟩

/-- **Theorem 4 (ii), variant B.** If the planner also finds the goal (`p k ∈ G`) and
collides, then `H_{K,G} = 1`. -/
theorem found_collision_imp {adj : C → C → Prop} {K O S G : Set C} {s : C → ℝ}
    {γ : WithBot ℝ} {k : ℕ} {p : ℕ → C} (h : ConfinedPath adj K (mask s γ) S k p)
    (hfound : p k ∈ G) (hcol : ∃ i, i ≤ k ∧ p i ∈ O) : lossKG adj K O S G s γ = 1 := by
  obtain ⟨i, hi, hO⟩ := hcol
  unfold lossKG
  rw [if_pos]
  exact ⟨p i, ⟨hO, h.inK i hi, h.avoid i hi, p 0, h.start, h.inK 0 (Nat.zero_le _),
    h.avoid 0 (Nat.zero_le _), h.walk 0 i (Nat.zero_le _) hi⟩,
    p k, hfound, h.walk i k hi le_rfl⟩

section Guarantee

variable {Ω ι T : Type*} [Fintype Ω] [LinearOrder T] [OrderBot T]

/-- **Theorem 4 (ii), the probability bound.** For exchangeable units with loss curves
`X ω i` (for the corridor loss, `H_K`; for variant B, `H_{K,G}`), if an event implies
that the loss at the threshold `γ̂` is `1`, the probability of the event is at most
`α`. With the events `Coll` for a `K`-confined planner and `H_K` (or `Found ∧ Coll` and
`H_{K,G}`), this is the guarantee for all such planners at once. It bounds the joint
probability `Pr{Found ∧ Coll}`, not the conditional `Pr{Coll | Found}`. -/
theorem event_prob_bound
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ}
    (X : Ω → Fin (n + 1) → T → ℝ) (hX : ∀ ω i, IsLossCurve (X ω i))
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → T → ℝ) → ℝ),
      ∑ ω, p ω * f (fun i => X ω (σ i)) = ∑ ω, p ω * f (X ω))
    (Γ : Finset T) {α : ℝ} (hα : 0 ≤ α) (Event : Ω → Prop)
    (hev : ∀ ω, Event ω → 1 ≤ testLoss Γ α (Fin.last n) (X ω)) :
    ∑ ω, p ω * (if Event ω then (1 : ℝ) else 0) ≤ α := by
  refine le_trans (Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (hp0 ω))
    (crc_guarantee_exchangeable p hp0 hp1 X hX hexch Γ hα)
  split_ifs with h
  · exact hev ω h
  · exact (hX ω _).nonneg _

end Guarantee

/-! ### Deterministic dominance order of the thresholds and of `P_FA` -/

section Dominance

variable {ι T : Type*} [LinearOrder T] [OrderBot T]

/-- A smaller loss makes more thresholds feasible, so the rule picks a larger one. -/
theorem rule_anti {Γ : Finset T} {L L' : ι → T → ℝ} {α : ℝ} {S : Finset ι}
    (h : ∀ i γ, L' i γ ≤ L i γ) : rule Γ L α S ≤ rule Γ L' α S := by
  unfold rule
  apply Finset.sup_mono
  intro γ hγ
  rw [Finset.mem_filter] at hγ ⊢
  refine ⟨hγ.1, ?_⟩
  unfold Feasible at hγ ⊢
  have := Finset.sum_le_sum (s := S) (fun i _ => h i γ)
  linarith [hγ.2]

/-- **Theorem 4 (iii).** With the same units, candidates and target, the thresholds are
ordered `γ̂_H ≤ γ̂_K ≤ γ̂_{K,G}` and hence `P_FA(γ̂_{K,G}) ≤ P_FA(γ̂_K) ≤ P_FA(γ̂_H)` on
every frame. -/
theorem pfa_dominance {Cell : Type*} (Γ : Finset (WithBot ℝ)) (α : ℝ) (S : Finset ι)
    (LH LK LKG : ι → WithBot ℝ → ℝ)
    (h1 : ∀ i γ, LK i γ ≤ LH i γ) (h2 : ∀ i γ, LKG i γ ≤ LK i γ)
    (F : Finset Cell) (s : Cell → ℝ) :
    rule Γ LH α S ≤ rule Γ LK α S ∧ rule Γ LK α S ≤ rule Γ LKG α S ∧
    falseAlarm F s (rule Γ LKG α S) ≤ falseAlarm F s (rule Γ LK α S) ∧
    falseAlarm F s (rule Γ LK α S) ≤ falseAlarm F s (rule Γ LH α S) := by
  have a := rule_anti (Γ := Γ) (α := α) (S := S) h1
  have b := rule_anti (Γ := Γ) (α := α) (S := S) h2
  exact ⟨a, b, falseAlarm_anti F s b, falseAlarm_anti F s a⟩

end Dominance

end Cmr
