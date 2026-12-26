/-
The constant miss rate threshold rule, Eq. (2), and its guarantee, Theorem 1.

Purpose : prove the finite-sample guarantee E[P_M(new frame)] <= alpha of
          conformal risk control for the rule of the paper, together with the
          feasibility statements around it (Section IV-A, Corollary 1).
Input   : none (definitions and theorems only).
Output  : `leave_one_out_bound`   (deterministic core: holds for every sample),
          `crc_guarantee_exchangeable` (expectation form, finite probability
          space, exchangeable units), `feasible_iff`, `mean_below_target`,
          `nonTrivial_iff`, `rule_eq_bot_of_infeasible`.
Run     : see formal/README.md (`formal/check.sh`).

Modelling choices (stated so the reader can compare with the paper):
* A unit is a frame, or a block of frames (Corollary 1); it is represented by
  its loss curve gamma |-> P_M(gamma), a `IsLossCurve`.
* The candidate set `Γ` is a finite set of thresholds; `⊥` is -infinity.
* Exchangeability is the statement that the law of the unit tuple is invariant
  under every permutation (finite probability space with weights `p`).
-/
import Mathlib
import CmrFormal.LossCurve

open Finset Classical

set_option linter.unusedSectionVars false

namespace Cmr

variable {ι T : Type*} [LinearOrder T] [OrderBot T]

/-- Feasibility in Eq. (2): `(1/(n+1)) (Σ_{i∈S} L_i(γ) + 1) ≤ α`, written without
division. `S` is the set of labeled units, `n = |S|`. -/
def Feasible (L : ι → T → ℝ) (α : ℝ) (S : Finset ι) (γ : T) : Prop :=
  ∑ i ∈ S, L i γ + 1 ≤ α * (S.card + 1)

/-- The rule of Eq. (2): the largest feasible candidate; `⊥` (= -∞, every cell
masked) when no candidate is feasible (`Finset.sup` of the empty set). -/
noncomputable def rule (Γ : Finset T) (L : ι → T → ℝ) (α : ℝ) (S : Finset ι) : T :=
  (Γ.filter (Feasible L α S)).sup id

theorem rule_le {Γ : Finset T} {L : ι → T → ℝ} {α : ℝ} {S : Finset ι} {g : T}
    (h : ∀ γ ∈ Γ, Feasible L α S γ → γ ≤ g) : rule Γ L α S ≤ g :=
  Finset.sup_le fun γ hγ => by
    rw [Finset.mem_filter] at hγ; exact h γ hγ.1 hγ.2

/-- If no candidate is feasible, the rule returns `⊥`: all cells are masked. -/
theorem rule_eq_bot_of_infeasible {Γ : Finset T} {L : ι → T → ℝ} {α : ℝ} {S : Finset ι}
    (h : ∀ γ ∈ Γ, ¬ Feasible L α S γ) : rule Γ L α S = ⊥ := by
  unfold rule
  rw [Finset.filter_false_of_mem h]; rfl

/-! ### Theorem 1, deterministic core -/

/-- **Leave-one-out form of Theorem 1.** For any `n+1` loss curves, if each unit
in turn plays the test frame and the rule is computed from the other `n`, the
sum of the test losses is at most `α (n+1)`. No probability is involved. The
candidate set may depend on `j` (for example on the labeled data), as long as it
lies in a common finite set `U`; this proves the remark of Section IV-A that the
guarantee also holds when `Γ` is chosen from labeled data. -/
theorem leave_one_out_bound [Fintype ι] [DecidableEq ι] {n : ℕ} (hn : Fintype.card ι = n + 1)
    (L : ι → T → ℝ) (hL : ∀ i, IsLossCurve (L i)) {α : ℝ} (hα : 0 ≤ α)
    (U : Finset T) (hU : ⊥ ∈ U) (Γ : ι → Finset T) (hΓ : ∀ j, Γ j ⊆ U) :
    ∑ j, L j (rule (Γ j) L α (univ.erase j)) ≤ α * (n + 1) := by
  have hcard : ∀ j : ι, (univ.erase j).card = n := by
    intro j; rw [Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, hn]; rfl
  -- γ' : the largest threshold of U that is feasible when all n+1 units are used.
  set A := U.filter (fun γ => ∑ i, L i γ ≤ α * (n + 1)) with hA
  have hbot : (⊥ : T) ∈ A := by
    rw [hA, Finset.mem_filter]
    refine ⟨hU, ?_⟩
    simp only [(hL _).bot, Finset.sum_const_zero]
    positivity
  obtain ⟨g, hgA, hg⟩ := Finset.exists_mem_eq_sup A ⟨_, hbot⟩ id
  have hgmem : A.sup id ∈ A := by rw [hg]; exact hgA
  have hgsum : ∑ i, L i (A.sup id) ≤ α * (n + 1) := (Finset.mem_filter.mp hgmem).2
  -- Each held-out threshold is at most γ'.
  have hle : ∀ j, rule (Γ j) L α (univ.erase j) ≤ A.sup id := by
    intro j
    apply rule_le
    intro γ hγ hfeas
    apply Finset.le_sup (f := id)
    rw [hA, Finset.mem_filter]
    refine ⟨hΓ j hγ, ?_⟩
    have h1 : L j γ + ∑ i ∈ univ.erase j, L i γ = ∑ i, L i γ :=
      Finset.add_sum_erase _ _ (Finset.mem_univ j)
    have h2 := (hL j).le_one γ
    unfold Feasible at hfeas
    rw [hcard j] at hfeas
    linarith
  calc ∑ j, L j (rule (Γ j) L α (univ.erase j))
      ≤ ∑ j, L j (A.sup id) := Finset.sum_le_sum fun j _ => (hL j).mono (hle j)
    _ ≤ α * (n + 1) := hgsum

/-! ### Theorem 1, expectation form under exchangeability -/

section Exchangeable

variable {Ω : Type*} [Fintype Ω]

/-- Test loss when unit `j` is the new frame and the others are labeled. -/
noncomputable def testLoss {n : ℕ} (Γ : Finset T) (α : ℝ) (j : Fin (n + 1))
    (x : Fin (n + 1) → T → ℝ) : ℝ :=
  x j (rule Γ x α (univ.erase j))

/-- Relabeling the units by the swap of `j` and the last unit moves the role of
test frame from `j` to the last unit. -/
theorem testLoss_swap {n : ℕ} (Γ : Finset T) (α : ℝ) (j : Fin (n + 1))
    (x : Fin (n + 1) → T → ℝ) :
    testLoss Γ α (Fin.last n) (fun i => x (Equiv.swap j (Fin.last n) i)) = testLoss Γ α j x := by
  unfold testLoss
  simp only [Equiv.swap_apply_right]
  congr 1
  unfold rule
  congr 1
  apply Finset.filter_congr
  intro γ _
  unfold Feasible
  have hsum : ∑ i ∈ univ.erase (Fin.last n), x (Equiv.swap j (Fin.last n) i) γ
      = ∑ i ∈ univ.erase j, x i γ := by
    apply Finset.sum_equiv (Equiv.swap j (Fin.last n))
    · intro i
      simp only [Finset.mem_erase, Finset.mem_univ, and_true]
      rw [ne_eq, ne_eq, Equiv.swap_apply_eq_iff, Equiv.swap_apply_left]
    · intro i _; rfl
  have hc : (univ.erase (Fin.last n)).card = (univ.erase j).card := by
    rw [Finset.card_erase_of_mem (Finset.mem_univ _), Finset.card_erase_of_mem (Finset.mem_univ _)]
  rw [hsum, hc]

/-- **Theorem 1 (finite-sample miss-probability guarantee).** Let `n+1` units be
exchangeable (their joint law, on a finite probability space with weights `p`,
is invariant under every permutation). Each unit is described by a loss curve
(for the paper, `γ ↦ P_M^{(i)}(γ)`). If the rule of Eq. (2) is computed from the
first `n` units, the expected loss of the last unit is at most `α`. -/
theorem crc_guarantee_exchangeable
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ}
    (X : Ω → Fin (n + 1) → T → ℝ) (hX : ∀ ω i, IsLossCurve (X ω i))
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → T → ℝ) → ℝ),
      ∑ ω, p ω * f (fun i => X ω (σ i)) = ∑ ω, p ω * f (X ω))
    (Γ : Finset T) {α : ℝ} (hα : 0 ≤ α) :
    ∑ ω, p ω * testLoss Γ α (Fin.last n) (X ω) ≤ α := by
  -- every unit has the same expected test loss as the last one
  have hsame : ∀ j, ∑ ω, p ω * testLoss Γ α j (X ω) = ∑ ω, p ω * testLoss Γ α (Fin.last n) (X ω) := by
    intro j
    have := hexch (Equiv.swap j (Fin.last n)) (testLoss Γ α (Fin.last n))
    simpa only [testLoss_swap] using this
  -- pointwise leave-one-out bound
  have hpt : ∀ ω, ∑ j, testLoss Γ α j (X ω) ≤ α * (n + 1) := fun ω =>
    leave_one_out_bound (by simp) (X ω) (hX ω) hα (insert ⊥ Γ) (Finset.mem_insert_self _ _)
      (fun _ => Γ) (fun _ => Finset.subset_insert _ _)
  have hsum : ((n : ℝ) + 1) * ∑ ω, p ω * testLoss Γ α (Fin.last n) (X ω) ≤ α * (n + 1) := by
    calc ((n : ℝ) + 1) * ∑ ω, p ω * testLoss Γ α (Fin.last n) (X ω)
        = ∑ j : Fin (n + 1), ∑ ω, p ω * testLoss Γ α j (X ω) := by
          rw [Finset.sum_congr rfl fun j _ => hsame j]; simp
      _ = ∑ ω, p ω * ∑ j, testLoss Γ α j (X ω) := by
          rw [Finset.sum_comm]; simp [Finset.mul_sum]
      _ ≤ ∑ ω, p ω * (α * (n + 1)) :=
          Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpt ω) (hp0 ω)
      _ = α * (n + 1) := by rw [← Finset.sum_mul, hp1, one_mul]
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  nlinarith

end Exchangeable

/-! ### Feasibility and non-trivial mask -/

/-- Eq. (2) written as in the paper, with the division. -/
theorem feasible_iff_div (L : ι → T → ℝ) (α : ℝ) (S : Finset ι) (γ : T) :
    Feasible L α S γ ↔ (∑ i ∈ S, L i γ + 1) / (S.card + 1) ≤ α := by
  have : (0 : ℝ) < S.card + 1 := by positivity
  rw [div_le_iff₀ this]; rfl

/-- The rule is feasible (some candidate satisfies Eq. (2)) iff `α ≥ 1/(n+1)`.
Candidates need only contain `⊥`. -/
theorem feasible_iff {Γ : Finset T} (hΓ : ⊥ ∈ Γ) {L : ι → T → ℝ} (hL : ∀ i, IsLossCurve (L i))
    {α : ℝ} {S : Finset ι} :
    (∃ γ ∈ Γ, Feasible L α S γ) ↔ 1 / ((S.card : ℝ) + 1) ≤ α := by
  have hpos : (0 : ℝ) < S.card + 1 := by positivity
  rw [div_le_iff₀ hpos]
  constructor
  · rintro ⟨γ, -, h⟩
    unfold Feasible at h
    have : 0 ≤ ∑ i ∈ S, L i γ := Finset.sum_nonneg fun i _ => (hL i).nonneg γ
    linarith
  · intro h
    refine ⟨⊥, hΓ, ?_⟩
    unfold Feasible
    simp only [(hL _).bot, Finset.sum_const_zero]
    linarith

/-- With `n` labeled units, `1/(n+1) ≤ α` iff `n ≥ 1/α − 1` (`α > 0`):
the condition for a non-trivial mask in Corollary 1. -/
theorem nonTrivial_iff {α : ℝ} (hα : 0 < α) (n : ℕ) :
    1 / ((n : ℝ) + 1) ≤ α ↔ 1 / α - 1 ≤ n := by
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  rw [div_le_iff₀ hpos, sub_le_iff_le_add, div_le_iff₀ hα]
  constructor <;> intro h <;> nlinarith

/-- Section IV-A: when the rule is feasible, the sample mean of the loss on the
labeled units is below `α − (1−α)/n` (`n ≥ 1`). -/
theorem mean_below_target (L : ι → T → ℝ) {α : ℝ} {S : Finset ι} (hn : 0 < S.card) {γ : T}
    (h : Feasible L α S γ) :
    (∑ i ∈ S, L i γ) / S.card ≤ α - (1 - α) / S.card := by
  have hc : (0 : ℝ) < S.card := by exact_mod_cast hn
  unfold Feasible at h
  have e : α - (1 - α) / S.card = (α * S.card - (1 - α)) / S.card := by field_simp
  rw [e, div_le_div_iff_of_pos_right hc]
  linarith

/-! ### Theorem 1 with a candidate set chosen from the labeled data -/

section DataDependent

variable {Ω : Type*} [Fintype Ω]

/-- A data-dependent candidate set: `cand x S` is the finite set of thresholds
built from the units of `x` indexed by `S` (for the paper, order statistics of
their pooled occupied scores). -/
abbrev Candidates (T : Type*) (n : ℕ) :=
  (Fin (n + 1) → T → ℝ) → Finset (Fin (n + 1)) → Finset T

/-- Test loss when unit `j` is the new frame, the other units are labeled, and
the candidate set is built from the labeled units only. -/
noncomputable def testLossD {n : ℕ} (cand : Candidates T n) (α : ℝ) (j : Fin (n + 1))
    (x : Fin (n + 1) → T → ℝ) : ℝ :=
  testLoss (cand x (univ.erase j)) α j x

/-- **Theorem 1 with `Γ` chosen from the labeled data (expectation form).**
Let `cand` be a symmetric function of the labeled units: relabeling the units by
`σ` relabels the set of labeled units the same way,
`cand (x∘σ) S = cand x (σ '' S)`. (This holds for any construction that treats
the labeled frames alike, such as pooled order statistics.) Then for exchangeable
units the expected loss of the new unit is still at most `α`. -/
theorem crc_guarantee_exchangeable_data
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ}
    (X : Ω → Fin (n + 1) → T → ℝ) (hX : ∀ ω i, IsLossCurve (X ω i))
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → T → ℝ) → ℝ),
      ∑ ω, p ω * f (fun i => X ω (σ i)) = ∑ ω, p ω * f (X ω))
    (cand : Candidates T n)
    (hsymm : ∀ (σ : Equiv.Perm (Fin (n + 1))) x S,
      cand (fun i => x (σ i)) S = cand x (S.image σ))
    {α : ℝ} (hα : 0 ≤ α) :
    ∑ ω, p ω * testLossD cand α (Fin.last n) (X ω) ≤ α := by
  have hswap : ∀ j x, testLossD cand α (Fin.last n) (fun i => x (Equiv.swap j (Fin.last n) i))
      = testLossD cand α j x := by
    intro j x
    unfold testLossD
    have himg : (univ.erase (Fin.last n)).image (Equiv.swap j (Fin.last n))
        = univ.erase j := by
      ext i
      simp only [Finset.mem_image, Finset.mem_erase, Finset.mem_univ, and_true]
      constructor
      · rintro ⟨a, ha, rfl⟩
        rwa [ne_eq, Equiv.swap_apply_eq_iff, Equiv.swap_apply_left]
      · intro hi
        refine ⟨Equiv.swap j (Fin.last n) i, ?_, by simp⟩
        rwa [ne_eq, Equiv.swap_apply_eq_iff, Equiv.swap_apply_right] 
    rw [hsymm, himg]
    exact testLoss_swap _ α j x
  have hsame : ∀ j, ∑ ω, p ω * testLossD cand α j (X ω)
      = ∑ ω, p ω * testLossD cand α (Fin.last n) (X ω) := by
    intro j
    have := hexch (Equiv.swap j (Fin.last n)) (testLossD cand α (Fin.last n))
    simpa only [hswap] using this
  have hpt : ∀ ω, ∑ j, testLossD cand α j (X ω) ≤ α * (n + 1) := fun ω =>
    leave_one_out_bound (by simp) (X ω) (hX ω) hα
      (insert ⊥ (Finset.univ.biUnion fun j => cand (X ω) (univ.erase j)))
      (Finset.mem_insert_self _ _) (fun j => cand (X ω) (univ.erase j))
      (fun j => (Finset.subset_biUnion_of_mem (fun j => cand (X ω) (univ.erase j))
        (Finset.mem_univ j)).trans (Finset.subset_insert _ _))
  have hsum : ((n : ℝ) + 1) * ∑ ω, p ω * testLossD cand α (Fin.last n) (X ω) ≤ α * (n + 1) := by
    calc ((n : ℝ) + 1) * ∑ ω, p ω * testLossD cand α (Fin.last n) (X ω)
        = ∑ j : Fin (n + 1), ∑ ω, p ω * testLossD cand α j (X ω) := by
          rw [Finset.sum_congr rfl fun j _ => hsame j]; simp
      _ = ∑ ω, p ω * ∑ j, testLossD cand α j (X ω) := by
          rw [Finset.sum_comm]; simp [Finset.mul_sum]
      _ ≤ ∑ ω, p ω * (α * (n + 1)) :=
          Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpt ω) (hp0 ω)
      _ = α * (n + 1) := by rw [← Finset.sum_mul, hp1, one_mul]
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  nlinarith

end DataDependent

/-- Feasibility of the Mode 2 fallback `α/ρ_safe`: `1/(n_b+1) ≤ α/ρ_safe` iff
`n_b ≥ ρ_safe/α − 1`. -/
theorem fallback_feasible_iff {α ρs : ℝ} (hα : 0 < α) (hρs : 0 < ρs) (n : ℕ) :
    1 / ((n : ℝ) + 1) ≤ α / ρs ↔ ρs / α - 1 ≤ n := by
  have := nonTrivial_iff (div_pos hα hρs) n
  rw [this]
  have e : 1 / (α / ρs) = ρs / α := by field_simp
  rw [e]

end Cmr
