/-
Theorem 4, Part 2 for Learn-then-Test thresholds: the thresholds are ordered like the losses.

Purpose : the paper states that the pointwise order of the three reachability losses,
          `H_{K,T} <= H_K <= H`, carries over to the Learn-then-Test (LTT) thresholds with Hoeffding--Bentkus
          p-values: `gamma_{K,T} >= gamma_K >= gamma_H`, and so `P_FA` is ordered the other way. The proof has
          four steps: the p-value is nondecreasing in the empirical risk; the empirical risks are ordered; fixed-sequence
          testing accepts an initial segment of the grid, which is longer when the p-values are smaller; the threshold is
          the last accepted grid point. This file proves all four (the CRC case is `pfa_dominance` in PathCollision).
Input   : none (definitions and theorems only).
Output  : `h1_antitoneOn`, `g1_mono`, `g2_mono`, `pvalue_mono`, `acceptedLen_anti`, `ltt_threshold_ordering`,
          `ltt_pfa_ordering`.
Run     : see formal/README.md (`formal/check.sh`).

Modelling choices:
* The grid is `γ : ℕ → T`, monotone with `γ 0 = ⊥` (index `k >= 1` is the `k`-th tested threshold, as in the paper
  where `γ_0 := -∞`). `K` thresholds are tested; the test at position `j < K` is of `γ (j+1)`.
* Fixed-sequence testing stops at the first p-value above `δ`; with `m` accepted tests the output is `γ m`
  (`γ 0 = ⊥` when the first test fails, `γ K` when all pass).
* The p-value is `min (g1 r) (g2 r)` with `g1 r = exp(-n h1(min r α, α))` and `g2 r = e * P(Bin(n, α) <= ⌈n r⌉)`,
  the Hoeffding--Bentkus p-value of the paper, for `0 < α < 1`.
-/
import Mathlib
import CmrFormal.LossCurve

open Finset Real Classical

set_option linter.unusedSectionVars false

namespace Cmr

/-! ### The two p-values are nondecreasing in the empirical risk -/

/-- Relative entropy of two Bernoulli laws, `h₁(a, b)` of the paper (with `0 log 0 = 0`, as `Real.log 0 = 0`). -/
noncomputable def h1 (a b : ℝ) : ℝ := a * Real.log (a / b) + (1 - a) * Real.log ((1 - a) / (1 - b))

section KL

open InformationTheory

/-- `h₁(a, α) = α klFun(a/α) + (1-α) klFun((1-a)/(1-α))`, which exhibits it as a sum of nonnegative convex terms. -/
theorem h1_eq_klFun {a α : ℝ} (hα0 : 0 < α) (hα1 : α < 1) :
    h1 a α = α * klFun (a / α) + (1 - α) * klFun ((1 - a) / (1 - α)) := by
  have h1α : (1 - α) ≠ 0 := by linarith
  have hα : α ≠ 0 := hα0.ne'
  unfold h1 klFun
  field_simp
  ring

/-- A convex function on `[0, ∞)` with `f 1 = 0` and `f ≥ 0` does not increase on `[0, 1]`. -/
theorem klFun_antitoneOn : AntitoneOn klFun (Set.Icc (0 : ℝ) 1) := by
  intro x hx y hy hxy
  rcases eq_or_lt_of_le hy.2 with hy1 | hy1
  · -- y = 1
    rw [hy1, klFun_one]; exact klFun_nonneg hx.1
  · have hx1 : x < 1 := lt_of_le_of_lt hxy hy1
    set t : ℝ := (1 - y) / (1 - x) with ht
    have h1x : 0 < 1 - x := by linarith
    have ht0 : 0 ≤ t := div_nonneg (by linarith) h1x.le
    have ht1 : t ≤ 1 := by rw [ht, div_le_one h1x]; linarith
    have hy' : y = t * x + (1 - t) * 1 := by rw [ht]; field_simp; ring
    have hconv := convexOn_klFun.2 (Set.mem_Ici.2 hx.1) (Set.mem_Ici.2 (zero_le_one' ℝ)) ht0 (by linarith : 0 ≤ 1 - t)
      (by ring : t + (1 - t) = 1)
    simp only [smul_eq_mul] at hconv
    rw [← hy', klFun_one, mul_zero, add_zero] at hconv
    have hx0 := klFun_nonneg hx.1
    nlinarith

/-- It does not decrease on `[1, ∞)`. -/
theorem klFun_monotoneOn : MonotoneOn klFun (Set.Ici (1 : ℝ)) := by
  intro x hx y hy hxy
  have hx' : (1 : ℝ) ≤ x := hx
  have hy' : (1 : ℝ) ≤ y := hy
  rcases eq_or_lt_of_le hx' with hx1 | hx1
  · rw [← hx1, klFun_one]; exact klFun_nonneg (by linarith)
  · have hy1 : (1 : ℝ) < y := lt_of_lt_of_le hx1 hxy
    set t : ℝ := (y - x) / (y - 1) with ht
    have hy1' : 0 < y - 1 := by linarith
    have ht0 : 0 ≤ t := div_nonneg (by linarith) hy1'.le
    have ht1 : t ≤ 1 := by rw [ht, div_le_one hy1']; linarith
    have hx' : x = t * 1 + (1 - t) * y := by rw [ht]; field_simp; ring
    have hconv := convexOn_klFun.2 (Set.mem_Ici.2 (zero_le_one' ℝ)) (Set.mem_Ici.2 (by linarith : (0 : ℝ) ≤ y)) ht0
      (by linarith : 0 ≤ 1 - t) (by ring : t + (1 - t) = 1)
    simp only [smul_eq_mul] at hconv
    rw [← hx', klFun_one, mul_zero, zero_add] at hconv
    have hy0 := klFun_nonneg (by linarith : (0 : ℝ) ≤ y)
    nlinarith

/-- `a ↦ h₁(a, α)` does not increase on `[0, α]`: this is the monotonicity of the Hoeffding p-value. -/
theorem h1_antitoneOn {α : ℝ} (hα0 : 0 < α) (hα1 : α < 1) :
    AntitoneOn (fun a => h1 a α) (Set.Icc 0 α) := by
  intro a ha b hb hab
  simp only [h1_eq_klFun hα0 hα1]
  have h1α : 0 < 1 - α := by linarith
  have e1 : klFun (b / α) ≤ klFun (a / α) := by
    refine klFun_antitoneOn ⟨div_nonneg ha.1 hα0.le, ?_⟩ ⟨div_nonneg (ha.1.trans hab) hα0.le, ?_⟩ ?_
    · rw [div_le_one hα0]; exact ha.2
    · rw [div_le_one hα0]; exact hb.2
    · exact div_le_div_of_nonneg_right hab hα0.le
  have e2 : klFun ((1 - b) / (1 - α)) ≤ klFun ((1 - a) / (1 - α)) := by
    refine klFun_monotoneOn ?_ ?_ ?_
    · show (1 : ℝ) ≤ (1 - b) / (1 - α); rw [le_div_iff₀ h1α]; linarith [hb.2]
    · show (1 : ℝ) ≤ (1 - a) / (1 - α); rw [le_div_iff₀ h1α]; linarith [ha.2]
    · exact div_le_div_of_nonneg_right (by linarith) h1α.le
  have hk1 := mul_le_mul_of_nonneg_left e1 hα0.le
  have hk2 := mul_le_mul_of_nonneg_left e2 h1α.le
  linarith

end KL

/-- First p-value: `g₁(r) = exp(-n h₁(r ∧ α, α))`. -/
noncomputable def g1 (n : ℕ) (α r : ℝ) : ℝ := Real.exp (-(n : ℝ) * h1 (min r α) α)

/-- `g₁` is nondecreasing on `r ≥ 0`. -/
theorem g1_mono {n : ℕ} {α : ℝ} (hα0 : 0 < α) (hα1 : α < 1) {r s : ℝ} (hr : 0 ≤ r) (hrs : r ≤ s) :
    g1 n α r ≤ g1 n α s := by
  unfold g1
  apply Real.exp_le_exp.2
  have hanti := h1_antitoneOn hα0 hα1
  have hmin : h1 (min s α) α ≤ h1 (min r α) α :=
    hanti ⟨le_min hr hα0.le, min_le_right _ _⟩ ⟨le_min (hr.trans hrs) hα0.le, min_le_right _ _⟩
      (min_le_min_right α hrs)
  have hn : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  nlinarith

/-- Binomial distribution function `P(Bin(n, α) ≤ k)`, written as a finite sum. -/
noncomputable def binomCdf (n : ℕ) (α : ℝ) (k : ℕ) : ℝ :=
  ∑ i ∈ range (k + 1), (n.choose i : ℝ) * α ^ i * (1 - α) ^ (n - i)

/-- Second p-value: `g₂(r) = e P(Bin(n, α) ≤ ⌈n r⌉)`. -/
noncomputable def g2 (n : ℕ) (α r : ℝ) : ℝ := Real.exp 1 * binomCdf n α ⌈(n : ℝ) * r⌉₊

/-- `g₂` is nondecreasing in `r` (for `0 ≤ α ≤ 1`). -/
theorem g2_mono {n : ℕ} {α : ℝ} (hα0 : 0 ≤ α) (hα1 : α ≤ 1) {r s : ℝ} (hrs : r ≤ s) :
    g2 n α r ≤ g2 n α s := by
  unfold g2
  refine mul_le_mul_of_nonneg_left ?_ (Real.exp_pos 1).le
  unfold binomCdf
  have hk : ⌈(n : ℝ) * r⌉₊ ≤ ⌈(n : ℝ) * s⌉₊ :=
    Nat.ceil_mono (mul_le_mul_of_nonneg_left hrs (Nat.cast_nonneg n))
  refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono (Nat.succ_le_succ hk)) ?_
  intro i _ _
  have h1α : 0 ≤ 1 - α := by linarith
  positivity

/-- The Hoeffding--Bentkus p-value of the paper. -/
noncomputable def pvalue (n : ℕ) (α r : ℝ) : ℝ := min (g1 n α r) (g2 n α r)

/-- **The p-value is nondecreasing in the empirical risk** (`r ≥ 0`). -/
theorem pvalue_mono {n : ℕ} {α : ℝ} (hα0 : 0 < α) (hα1 : α < 1) {r s : ℝ} (hr : 0 ≤ r) (hrs : r ≤ s) :
    pvalue n α r ≤ pvalue n α s :=
  min_le_min (g1_mono hα0 hα1 hr hrs) (g2_mono hα0.le hα1.le hrs)

/-! ### Fixed-sequence testing -/

/-- The first `m` tests all pass. -/
def PrefixOK (δ : ℝ) (pv : ℕ → ℝ) (m : ℕ) : Prop := ∀ j < m, pv j ≤ δ

/-- Number of leading tests that pass, among the `K` tests (fixed-sequence testing stops at the first failure). -/
noncomputable def acceptedLen (δ : ℝ) (pv : ℕ → ℝ) (K : ℕ) : ℕ :=
  ((range (K + 1)).filter (PrefixOK δ pv)).sup id

theorem acceptedLen_le (δ : ℝ) (pv : ℕ → ℝ) (K : ℕ) : acceptedLen δ pv K ≤ K := by
  unfold acceptedLen
  refine Finset.sup_le fun m hm => ?_
  have := (Finset.mem_filter.1 hm).1
  simpa [Nat.lt_succ_iff] using this

/-- **Smaller p-values accept a longer initial segment.** -/
theorem acceptedLen_anti {δ : ℝ} {pv pv' : ℕ → ℝ} {K : ℕ} (h : ∀ j < K, pv j ≤ pv' j) :
    acceptedLen δ pv' K ≤ acceptedLen δ pv K := by
  unfold acceptedLen
  refine Finset.sup_mono ?_
  intro m hm
  rw [Finset.mem_filter] at hm ⊢
  refine ⟨hm.1, fun j hj => ?_⟩
  have hjK : j < K := lt_of_lt_of_le hj (Nat.lt_succ_iff.1 (Finset.mem_range.1 hm.1))
  exact (h j hjK).trans (hm.2 j hj)

variable {T : Type*} [Preorder T]

/-- The LTT threshold: with `m` accepted tests, `γ m` (`γ 0 = ⊥`; `γ K` when every test passes). -/
noncomputable def lttThreshold (γ : ℕ → T) (δ : ℝ) (pv : ℕ → ℝ) (K : ℕ) : T := γ (acceptedLen δ pv K)

/-- Empirical risk of the loss `L` (one curve per unit of `S`) at the `k`-th grid threshold. -/
noncomputable def empRisk {ι : Type*} (S : Finset ι) (L : ι → T → ℝ) (γ : ℕ → T) (k : ℕ) : ℝ :=
  (∑ i ∈ S, L i (γ k)) / S.card

/-- p-value of the test of the `k`-th grid threshold, `k = j + 1` for position `j`. -/
noncomputable def lttPvalues {ι : Type*} (S : Finset ι) (L : ι → T → ℝ) (γ : ℕ → T) (α : ℝ) (j : ℕ) : ℝ :=
  pvalue S.card α (empRisk S L γ (j + 1))

/-- **Theorem 4, Part 2 for LTT thresholds.** If three losses are ordered pointwise,
`A ≤ B ≤ C` (for the paper `A = H_{K,T}`, `B = H_K`, `C = H`), all nonnegative, the grid is monotone and the
p-value is the Hoeffding--Bentkus one with `0 < α < 1`, then the LTT thresholds are ordered the other way. -/
theorem ltt_threshold_ordering {ι : Type*} (S : Finset ι) (A B C : ι → T → ℝ)
    (hA : ∀ i t, 0 ≤ A i t) (hAB : ∀ i t, A i t ≤ B i t) (hBC : ∀ i t, B i t ≤ C i t)
    (γ : ℕ → T) (hγ : Monotone γ) {α δ : ℝ} (hα0 : 0 < α) (hα1 : α < 1) (K : ℕ) :
    lttThreshold γ δ (lttPvalues S C γ α) K ≤ lttThreshold γ δ (lttPvalues S B γ α) K ∧
    lttThreshold γ δ (lttPvalues S B γ α) K ≤ lttThreshold γ δ (lttPvalues S A γ α) K := by
  have hrisk : ∀ (L L' : ι → T → ℝ), (∀ i t, 0 ≤ L i t) → (∀ i t, L i t ≤ L' i t) → ∀ k,
      0 ≤ empRisk S L γ k ∧ empRisk S L γ k ≤ empRisk S L' γ k := by
    intro L L' h0 hle k
    unfold empRisk
    exact ⟨div_nonneg (Finset.sum_nonneg fun i _ => h0 i _) (Nat.cast_nonneg _),
      div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => hle i _) (Nat.cast_nonneg _)⟩
  have hB0 : ∀ i t, 0 ≤ B i t := fun i t => (hA i t).trans (hAB i t)
  have hpv : ∀ (L L' : ι → T → ℝ), (∀ i t, 0 ≤ L i t) → (∀ i t, L i t ≤ L' i t) → ∀ j,
      lttPvalues S L γ α j ≤ lttPvalues S L' γ α j := by
    intro L L' h0 hle j
    obtain ⟨h0', hle'⟩ := hrisk L L' h0 hle (j + 1)
    exact pvalue_mono hα0 hα1 h0' hle'
  unfold lttThreshold
  exact ⟨hγ (acceptedLen_anti fun j _ => hpv B C hB0 hBC j),
    hγ (acceptedLen_anti fun j _ => hpv A B hA hAB j)⟩

/-- Hence any nonincreasing function of the threshold, in particular the false-alarm rate, is ordered the other way:
`P_FA(γ_{K,T}) ≤ P_FA(γ_K) ≤ P_FA(γ_H)` for the LTT thresholds. -/
theorem ltt_pfa_ordering {ι : Type*} (S : Finset ι) (A B C : ι → T → ℝ)
    (hA : ∀ i t, 0 ≤ A i t) (hAB : ∀ i t, A i t ≤ B i t) (hBC : ∀ i t, B i t ≤ C i t)
    (γ : ℕ → T) (hγ : Monotone γ) {α δ : ℝ} (hα0 : 0 < α) (hα1 : α < 1) (K : ℕ)
    (F : T → ℝ) (hF : Antitone F) :
    F (lttThreshold γ δ (lttPvalues S A γ α) K) ≤ F (lttThreshold γ δ (lttPvalues S B γ α) K) ∧
    F (lttThreshold γ δ (lttPvalues S B γ α) K) ≤ F (lttThreshold γ δ (lttPvalues S C γ α) K) := by
  obtain ⟨h1, h2⟩ := ltt_threshold_ordering S A B C hA hAB hBC γ hγ hα0 hα1 (δ := δ) K
  exact ⟨hF h2, hF h1⟩

end Cmr
