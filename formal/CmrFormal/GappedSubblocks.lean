/-
Gapped sub-block CRC under beta-mixing (Theorem 2 of the paper): the part
that can be proved from a coupling chain.

Purpose : prove the perturbation argument behind Theorem 2. If the real law P of the
          sub-blocks can be moved to an exchangeable law Q through a chain of `m`
          laws, consecutive laws at total-variation distance at most β, then the
          CRC functional satisfies  E_P[L_{n+1}(γ̂)] <= α + m β.  With one chain step
          for each pair of adjacent gapped sub-blocks of a recording, m = n − R.
Input   : none (definitions and theorems only).
Output  : `expectation_perturbation`, `tv_chain`, `gapped_crc_bound`, `count_pairs`,
          `design_bound_le`, `design_constant_le_chain`, `gapped_swap_bound`, `blockConst_sum`,
          `total_const`, `gapped_bound_final`.
Run     : see formal/README.md (`formal/check.sh`).

Second route, the one of the proof in the paper (swap form): compare the law of
Z with the law of Z^{τ_j} (unit j exchanged with the test unit). `gapped_swap_bound`
proves Steps 1-2 (deterministic leave-one-out plus perturbation), `blockConst_sum` and
`total_const` prove the counting of Step 4 (a recording of m sub-blocks contributes
4(m−1)β), and `gapped_bound_final` combines them into
    E[L_{n+1}(γ̂)] <= α + 4 (n−R)/(n+1) β  <=  α + 4 β.
The only hypothesis not proved in Lean is the per-pair total-variation bound of Step 3,
`tv P (R j) <= c j` (β-mixing, product laws, data processing); it is taken as `hc`.
The weaker chain route (`gapped_crc_bound`) is kept; it gives `α + (n−R)β`.
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule

open Finset Classical

set_option linter.deprecated false

namespace Cmr

variable {Ω : Type*} [Fintype Ω]

/-- Total-variation distance of two weight functions: `Σ max(0, p − q)`. -/
noncomputable def tv (p q : Ω → ℝ) : ℝ := ∑ ω, max 0 (p ω - q ω)

/-- For a function with values in `[0,1]`, the expectations under two laws differ by
at most their total-variation distance. -/
theorem expectation_perturbation (p q F : Ω → ℝ) (hF0 : ∀ ω, 0 ≤ F ω) (hF1 : ∀ ω, F ω ≤ 1) :
    ∑ ω, p ω * F ω ≤ ∑ ω, q ω * F ω + tv p q := by
  unfold tv
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro ω _
  have h1 : (p ω - q ω) * F ω ≤ max 0 (p ω - q ω) := by
    rcases le_total 0 (p ω - q ω) with h | h
    · rw [max_eq_right h]; nlinarith [hF0 ω, hF1 ω]
    · rw [max_eq_left h]; nlinarith [hF0 ω, hF1 ω]
  nlinarith

theorem tv_triangle (p q r : Ω → ℝ) : tv p r ≤ tv p q + tv q r := by
  unfold tv
  rw [← Finset.sum_add_distrib]
  apply Finset.sum_le_sum
  intro ω _
  rcases le_total 0 (p ω - r ω) with h | h
  · rw [max_eq_right h]
    have := le_max_right 0 (p ω - q ω); have := le_max_right 0 (q ω - r ω)
    have := le_max_left 0 (p ω - q ω); have := le_max_left 0 (q ω - r ω)
    rcases le_total 0 (p ω - q ω) with h1 | h1 <;> rcases le_total 0 (q ω - r ω) with h2 | h2 <;>
      simp only [max_eq_right, max_eq_left, h1, h2] <;> linarith
  · rw [max_eq_left h]; positivity

/-- A chain of laws with steps `≤ β` moves the law by at most `m β`. -/
theorem tv_chain (P : ℕ → Ω → ℝ) (β : ℝ) (hstep : ∀ k, tv (P k) (P (k + 1)) ≤ β) :
    ∀ m, tv (P 0) (P m) ≤ m * β := by
  intro m
  induction m with
  | zero => simp [tv]
  | succ m ih =>
    calc tv (P 0) (P (m + 1)) ≤ tv (P 0) (P m) + tv (P m) (P (m + 1)) := tv_triangle _ _ _
      _ ≤ m * β + β := add_le_add ih (hstep m)
      _ = (m + 1 : ℕ) * β := by push_cast; ring

/-- **Gapped sub-block CRC (chain form).** `Q = P m` is the exchangeable ideal law on
the same space of unit data `X`, `P 0` the real law, and consecutive laws of the chain
are within `β` in total variation. Then the new unit's expected loss under the real law
is at most `α + m β`. -/
theorem gapped_crc_bound {T : Type*} [LinearOrder T] [OrderBot T] {n : ℕ}
    (P : ℕ → Ω → ℝ) (m : ℕ) (β : ℝ) (hstep : ∀ k, tv (P k) (P (k + 1)) ≤ β)
    (hP0 : ∀ k ω, 0 ≤ P k ω) (hQ1 : ∑ ω, P m ω = 1)
    (X : Ω → Fin (n + 1) → T → ℝ) (hX : ∀ ω i, IsLossCurve (X ω i))
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → T → ℝ) → ℝ),
      ∑ ω, P m ω * f (fun i => X ω (σ i)) = ∑ ω, P m ω * f (X ω))
    (Γ : Finset T) {α : ℝ} (hα : 0 ≤ α) :
    ∑ ω, P 0 ω * testLoss Γ α (Fin.last n) (X ω) ≤ α + m * β := by
  have hQ := crc_guarantee_exchangeable (P m) (hP0 m) hQ1 X hX hexch Γ hα
  have hpert := expectation_perturbation (P 0) (P m) (fun ω => testLoss Γ α (Fin.last n) (X ω))
    (fun ω => (hX ω _).nonneg _) (fun ω => (hX ω _).le_one _)
  have := tv_chain P β hstep m
  linarith

/-- With `R` recordings of `m_r ≥ 1` gapped sub-blocks each and `n = Σ m_r`, the number of
adjacent pairs is `Σ (m_r − 1) = n − R`. -/
theorem count_pairs {R : ℕ} (mr : Fin R → ℕ) (h : ∀ r, 1 ≤ mr r) :
    ∑ r, (mr r - 1) = ∑ r, mr r - R := by
  have : ∑ r, mr r = ∑ r, (mr r - 1) + R := by
    have h2 : ∀ r, mr r = (mr r - 1) + 1 := fun r => by have := h r; omega
    calc ∑ r, mr r = ∑ r, ((mr r - 1) + 1) := Finset.sum_congr rfl fun r _ => h2 r
      _ = ∑ r, (mr r - 1) + R := by rw [Finset.sum_add_distrib]; simp
  omega

/-- The second inequality of Theorem 2, `4 (n−R)/(n+1) β ≤ 4 β` (not multiplied by `n`). -/
theorem design_bound_le {n R : ℕ} {β : ℝ} (hβ : 0 ≤ β) :
    4 * ((n : ℝ) - R) / (n + 1) * β ≤ 4 * β := by
  have h1 : ((n : ℝ) - R) ≤ n := by
    have : (0 : ℝ) ≤ R := by positivity
    linarith
  have h2 : 4 * ((n : ℝ) - R) / (n + 1) ≤ 4 := by
    rw [div_le_iff₀ (by positivity)]; nlinarith
  exact mul_le_mul_of_nonneg_right h2 hβ

/-- The constant of the paper is the smaller one for `n ≥ 3`:
`4 (n−R)/(n+1) ≤ n−R`. Hence the chain bound `(n−R) β` does not imply Theorem 2 as
stated; the swap-form route (`gapped_bound_final`) proves it. -/
theorem design_constant_le_chain {n R : ℕ} (hn : 3 ≤ n) (hR : R ≤ n) :
    4 * ((n : ℝ) - R) / (n + 1) ≤ (n : ℝ) - R := by
  have h0 : (0 : ℝ) ≤ (n : ℝ) - R := by
    have : (R : ℝ) ≤ n := by exact_mod_cast hR
    linarith
  have h3 : (3 : ℝ) ≤ n := by exact_mod_cast hn
  rw [div_le_iff₀ (by positivity)]
  nlinarith

/-- **Steps 1-2 of the proof of Theorem 2 (swap form).** `R j` is the law of the tuple with
unit `j` exchanged with the test unit (`hR`: its expectation of the last-unit loss is the
`P`-expectation of the loss of unit `j`, which is the definition of the swapped law
when the candidate set is a symmetric function of the labeled units). If
`tv P (R j) ≤ c j`, then
`E_P[L_{n+1}(γ̂)] ≤ α + (Σ_j c_j)/(n+1)`. -/
theorem gapped_swap_bound {T : Type*} [LinearOrder T] [OrderBot T] {n : ℕ}
    (P : Ω → ℝ) (hP0 : ∀ ω, 0 ≤ P ω) (hP1 : ∑ ω, P ω = 1)
    (R : Fin (n + 1) → Ω → ℝ) (c : Fin (n + 1) → ℝ)
    (X : Ω → Fin (n + 1) → T → ℝ) (hX : ∀ ω i, IsLossCurve (X ω i))
    (Γ : Finset T) {α : ℝ} (hα : 0 ≤ α)
    (hR : ∀ j, ∑ ω, R j ω * testLoss Γ α (Fin.last n) (X ω)
      = ∑ ω, P ω * testLoss Γ α j (X ω))
    (hc : ∀ j, tv P (R j) ≤ c j) :
    ∑ ω, P ω * testLoss Γ α (Fin.last n) (X ω) ≤ α + (∑ j, c j) / ((n : ℝ) + 1) := by
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  -- deterministic leave-one-out bound, pointwise in the sample
  have hpt : ∀ ω, ∑ j, testLoss Γ α j (X ω) ≤ α * (n + 1) := fun ω =>
    leave_one_out_bound (by simp) (X ω) (hX ω) hα (insert ⊥ Γ) (Finset.mem_insert_self _ _)
      (fun _ => Γ) (fun _ => Finset.subset_insert _ _)
  have hLoo : ∑ j, ∑ ω, P ω * testLoss Γ α j (X ω) ≤ α * (n + 1) := by
    calc ∑ j, ∑ ω, P ω * testLoss Γ α j (X ω)
        = ∑ ω, P ω * ∑ j, testLoss Γ α j (X ω) := by
          rw [Finset.sum_comm]; simp [Finset.mul_sum]
      _ ≤ ∑ ω, P ω * (α * (n + 1)) :=
          Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpt ω) (hP0 ω)
      _ = α * (n + 1) := by rw [← Finset.sum_mul, hP1, one_mul]
  -- E_P[F_last] ≤ E_P[F_j] + c_j for every j
  have hj : ∀ j, ∑ ω, P ω * testLoss Γ α (Fin.last n) (X ω)
      ≤ ∑ ω, P ω * testLoss Γ α j (X ω) + c j := by
    intro j
    have h := expectation_perturbation P (R j) (fun ω => testLoss Γ α (Fin.last n) (X ω))
      (fun ω => (hX ω _).nonneg _) (fun ω => (hX ω _).le_one _)
    rw [hR j] at h
    linarith [hc j]
  have hsum : ((n : ℝ) + 1) * ∑ ω, P ω * testLoss Γ α (Fin.last n) (X ω)
      ≤ α * (n + 1) + ∑ j, c j := by
    calc ((n : ℝ) + 1) * ∑ ω, P ω * testLoss Γ α (Fin.last n) (X ω)
        = ∑ _j : Fin (n + 1), ∑ ω, P ω * testLoss Γ α (Fin.last n) (X ω) := by simp
      _ ≤ ∑ j : Fin (n + 1), (∑ ω, P ω * testLoss Γ α j (X ω) + c j) :=
          Finset.sum_le_sum fun j _ => hj j
      _ = ∑ j, ∑ ω, P ω * testLoss Γ α j (X ω) + ∑ j, c j := Finset.sum_add_distrib
      _ ≤ α * (n + 1) + ∑ j, c j := by linarith
  rw [← sub_le_iff_le_add', ← mul_le_mul_iff_of_pos_left hpos]
  field_simp
  linarith

/-- Step 3 constant of the paper: a sub-block that is alone in its recording
contributes `0`; the first or last of `m ≥ 2` sub-blocks `2β`; an interior one `4β`. -/
def blockConst (β : ℝ) (m k : ℕ) : ℝ :=
  if m = 1 then 0 else if k = 0 ∨ k = m - 1 then 2 * β else 4 * β

/-- **Step 4 (counting).** A recording of `m ≥ 1` sub-blocks contributes `4 (m−1) β`
(`0` for `m = 1`, `2·2β` for `m = 2`, `2·2β + (m−2)·4β` for `m ≥ 3`). -/
theorem blockConst_sum (β : ℝ) {m : ℕ} (hm : 1 ≤ m) :
    ∑ k ∈ Finset.range m, blockConst β m k = 4 * ((m : ℝ) - 1) * β := by
  by_cases h1 : m = 1
  · subst h1; simp [blockConst]
  · have h2 : 2 ≤ m := by omega
    unfold blockConst
    simp only [if_neg h1]
    have hfilter : (Finset.range m).filter (fun k => k = 0 ∨ k = m - 1) = {0, m - 1} := by
      ext k; simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_insert,
        Finset.mem_singleton]; omega
    have hcard : ((Finset.range m).filter (fun k => k = 0 ∨ k = m - 1)).card = 2 := by
      rw [hfilter]; exact Finset.card_pair (by omega)
    have : ∑ k ∈ Finset.range m, (if k = 0 ∨ k = m - 1 then 2 * β else 4 * β)
        = ∑ k ∈ Finset.range m, 4 * β
          - ∑ k ∈ Finset.range m, (if k = 0 ∨ k = m - 1 then 2 * β else 0) := by
      rw [← Finset.sum_sub_distrib]
      apply Finset.sum_congr rfl; intro k _
      split_ifs <;> ring
    rw [this, Finset.sum_ite, Finset.sum_const_zero, add_zero]
    simp only [Finset.sum_const, Finset.card_range, hcard, nsmul_eq_mul]
    push_cast
    ring

/-- Total of the Step 3 constants over `R` recordings: `4 (n−R) β`, `n = Σ m_r`. -/
theorem total_const {R : ℕ} (β : ℝ) (mr : Fin R → ℕ) (h : ∀ r, 1 ≤ mr r) :
    ∑ r, ∑ k ∈ Finset.range (mr r), blockConst β (mr r) k
      = 4 * (((∑ r, mr r : ℕ) : ℝ) - R) * β := by
  have : ∀ r, ∑ k ∈ Finset.range (mr r), blockConst β (mr r) k = 4 * (((mr r : ℕ) : ℝ) - 1) * β :=
    fun r => blockConst_sum β (h r)
  rw [Finset.sum_congr rfl fun r _ => this r]
  push_cast
  rw [← Finset.sum_mul, ← Finset.mul_sum, Finset.sum_sub_distrib]
  simp

/-- **Theorem 2, assembled.** With `c` the Step 3 constants of the sub-blocks of `R`
recordings (`Σ_j c_j = 4 (n−R) β`; the unit `n+1`, the test unit, contributes `0`):
`E_P[L_{n+1}(γ̂)] ≤ α + 4 (n−R)/(n+1) β ≤ α + 4 β`. -/
theorem gapped_bound_final {T : Type*} [LinearOrder T] [OrderBot T] {n R : ℕ} {β : ℝ}
    (hβ : 0 ≤ β) (P : Ω → ℝ) (hP0 : ∀ ω, 0 ≤ P ω) (hP1 : ∑ ω, P ω = 1)
    (Rl : Fin (n + 1) → Ω → ℝ) (c : Fin (n + 1) → ℝ)
    (X : Ω → Fin (n + 1) → T → ℝ) (hX : ∀ ω i, IsLossCurve (X ω i))
    (Γ : Finset T) {α : ℝ} (hα : 0 ≤ α)
    (hR : ∀ j, ∑ ω, Rl j ω * testLoss Γ α (Fin.last n) (X ω)
      = ∑ ω, P ω * testLoss Γ α j (X ω))
    (hc : ∀ j, tv P (Rl j) ≤ c j)
    (hsumc : ∑ j, c j = 4 * ((n : ℝ) - R) * β) :
    ∑ ω, P ω * testLoss Γ α (Fin.last n) (X ω)
      ≤ α + 4 * ((n : ℝ) - R) / (n + 1) * β ∧
    ∑ ω, P ω * testLoss Γ α (Fin.last n) (X ω) ≤ α + 4 * β := by
  have h := gapped_swap_bound P hP0 hP1 Rl c X hX Γ hα hR hc
  rw [hsumc] at h
  have e : 4 * ((n : ℝ) - R) * β / ((n : ℝ) + 1) = 4 * ((n : ℝ) - R) / (n + 1) * β := by ring
  rw [e] at h
  exact ⟨h, h.trans (by linarith [design_bound_le (n := n) (R := R) hβ])⟩

end Cmr
