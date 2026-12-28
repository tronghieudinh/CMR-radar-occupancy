/-
Theorem 4, Part 3: the Learn-then-Test threshold with Hoeffding--Bentkus p-values controls the risk with high probability.

Purpose : with i.i.d. calibration units, a monotone grid `γ` with `γ 0 = ⊥`, and losses satisfying (L1)--(L3), the
          fixed-sequence procedure of `LttOrdering` outputs a threshold whose expected loss on a new unit exceeds
          `α_c` with probability at most `δ`. The proof is the one of the paper: the error event requires the first
          null threshold to be rejected, and its p-value is valid.
Input   : none (definitions and theorems only).
Output  : `pvalue_valid`, `ltt_validity`.
Run     : see formal/README.md (`formal/check.sh`).

Cited results, used as named hypotheses and not reproved:
* `HoeffdingKL` -- Hoeffding (1963), Theorem 1 (eq. 2.1), lower tail of the mean of independent variables in `[0,1]`:
  `P(mean ≤ r) ≤ exp(-n h₁(r, μ))` for `0 ≤ r < μ < 1`, where `h₁` is the Bernoulli relative entropy and `μ` the
  mean (the theorem is stated for the upper tail `P(X̄ - μ ≥ t)`, `0 < t < 1 - μ`, with the bound `H(μ + t; μ)^n`;
  apply it to `1 - X_i`; the endpoint `r = 0` is the case `a = 1` of Bentkus' eq. (1.18)).
* `BentkusHB` -- Bentkus (2004), Theorem 1.2 (`P{M_n ≥ x} ≤ e P°{S_n ≥ x}` for martingale differences in
  `[-p_k, 1-p_k]`, `S_n` a sum of `n` independent centered Bernoulli variables of mean `p`, `P°` the log-linear
  interpolation of the survival function, which does not exceed the survival function at the lower adjacent atom).
  Applied to `1 - X_i`, it gives `P(mean ≤ r) ≤ e P(Bin(n, μ) ≤ ⌈n r⌉)` for every `r` (and independence, not
  identical distribution, is what the theorem needs).
* `BinomialCdfAntitone` -- the distribution function of the binomial law does not increase with the success
  probability (classical).
The first two are quantified over every finite probability space, so the theorem uses them for the space at hand
and for nothing else. They are hypotheses, not axioms: `check.sh` forbids axioms.
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.LttOrdering

open Finset Real Classical

set_option linter.unusedSectionVars false

namespace Cmr

/-- Probability of the event `E` for `n` independent draws from the finite law `w`. -/
noncomputable def iidProb {Ω₀ : Type} [Fintype Ω₀] (w : Ω₀ → ℝ) (n : ℕ) (E : (Fin n → Ω₀) → Prop) : ℝ :=
  ∑ ω : Fin n → Ω₀, (∏ i, w (ω i)) * (if E ω then 1 else 0)

/-- Hoeffding (1963), Theorem 1, for the lower tail of the mean of independent variables in `[0, 1]`. -/
def HoeffdingKL : Prop :=
  ∀ (Ω₀ : Type) [Fintype Ω₀] (w f : Ω₀ → ℝ), (∀ x, 0 ≤ w x) → ∑ x, w x = 1 → (∀ x, 0 ≤ f x ∧ f x ≤ 1) →
    ∀ n : ℕ, 0 < n → ∀ r : ℝ, 0 ≤ r → r < ∑ x, w x * f x → ∑ x, w x * f x < 1 →
      iidProb w n (fun ω => (∑ i, f (ω i)) / n ≤ r) ≤ Real.exp (-(n : ℝ) * h1 r (∑ x, w x * f x))

/-- Bentkus (2004), Theorem 1.2, in the form used by the Hoeffding--Bentkus p-value. -/
def BentkusHB : Prop :=
  ∀ (Ω₀ : Type) [Fintype Ω₀] (w f : Ω₀ → ℝ), (∀ x, 0 ≤ w x) → ∑ x, w x = 1 → (∀ x, 0 ≤ f x ∧ f x ≤ 1) →
    ∀ n : ℕ, 0 < n → ∀ r : ℝ, 0 ≤ r →
      iidProb w n (fun ω => (∑ i, f (ω i)) / n ≤ r)
        ≤ Real.exp 1 * binomCdf n (∑ x, w x * f x) ⌈(n : ℝ) * r⌉₊

/-- The binomial distribution function does not increase with the success probability. -/
def BinomialCdfAntitone : Prop :=
  ∀ (n k : ℕ) (a μ : ℝ), 0 ≤ a → a ≤ μ → μ ≤ 1 → binomCdf n μ k ≤ binomCdf n a k

section Basic

variable {Ω₀ : Type} [Fintype Ω₀]

theorem iidProb_nonneg {w : Ω₀ → ℝ} (hw : ∀ x, 0 ≤ w x) {n : ℕ} (E : (Fin n → Ω₀) → Prop) :
    0 ≤ iidProb w n E := by
  unfold iidProb
  refine Finset.sum_nonneg fun ω _ => mul_nonneg (Finset.prod_nonneg fun i _ => hw _) ?_
  split_ifs <;> norm_num

theorem iidProb_mono {w : Ω₀ → ℝ} (hw : ∀ x, 0 ≤ w x) {n : ℕ} {E E' : (Fin n → Ω₀) → Prop}
    (h : ∀ ω, E ω → E' ω) : iidProb w n E ≤ iidProb w n E' := by
  unfold iidProb
  refine Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (Finset.prod_nonneg fun i _ => hw _)
  by_cases hE : E ω
  · simp [hE, h ω hE]
  · simp only [hE, if_false]; split_ifs <;> norm_num

theorem iidProb_eq_zero {w : Ω₀ → ℝ} {n : ℕ} {E : (Fin n → Ω₀) → Prop} (h : ∀ ω, E ω → ∏ i, w (ω i) = 0) :
    iidProb w n E = 0 := by
  unfold iidProb
  refine Finset.sum_eq_zero fun ω _ => ?_
  by_cases hE : E ω
  · rw [h ω hE, zero_mul]
  · simp [hE]

end Basic

/-- `h₁(r, ·)` does not decrease on `[r, 1)`: with `a ≤ b < 1`, `r ≤ a`, `0 < a`. -/
theorem h1_mono_right {r a b : ℝ} (hr : 0 ≤ r) (hra : r ≤ a) (ha0 : 0 < a) (hab : a ≤ b) (hb1 : b < 1) :
    h1 r a ≤ h1 r b := by
  have hb0 : 0 < b := lt_of_lt_of_le ha0 hab
  have ha1 : a < 1 := lt_of_le_of_lt hab hb1
  have h1a : 0 < 1 - a := by linarith
  have h1b : 0 < 1 - b := by linarith
  -- log y ≥ 1 - 1/y
  have hl : ∀ y : ℝ, 0 < y → 1 - 1 / y ≤ Real.log y := fun y hy => by
    have := Real.log_le_sub_one_of_pos (inv_pos.2 hy)
    rw [Real.log_inv] at this
    simp only [one_div]; linarith
  unfold h1
  have e1 : Real.log (r / a) = Real.log r - Real.log a ∨ r = 0 := by
    by_cases h : r = 0
    · exact Or.inr h
    · exact Or.inl (Real.log_div h ha0.ne')
  have key : r * Real.log (a / b) + (1 - r) * Real.log ((1 - a) / (1 - b)) ≥ 0 := by
    have k1 := hl (a / b) (div_pos ha0 hb0)
    have k2 := hl ((1 - a) / (1 - b)) (div_pos h1a h1b)
    have c1 : r * (1 - 1 / (a / b)) ≤ r * Real.log (a / b) := mul_le_mul_of_nonneg_left k1 hr
    have c2 : (1 - r) * (1 - 1 / ((1 - a) / (1 - b))) ≤ (1 - r) * Real.log ((1 - a) / (1 - b)) :=
      mul_le_mul_of_nonneg_left k2 (by linarith)
    have : r * (1 - 1 / (a / b)) + (1 - r) * (1 - 1 / ((1 - a) / (1 - b))) = (b - a) * (a - r) / (a * (1 - a)) := by
      field_simp; ring
    have hnn : 0 ≤ (b - a) * (a - r) / (a * (1 - a)) :=
      div_nonneg (mul_nonneg (by linarith) (by linarith)) (mul_pos ha0 h1a).le
    linarith
  -- h1 r b - h1 r a = r log(a/b) + (1-r) log((1-a)/(1-b)), valid also for r = 0 or r = 1 (zero terms)
  have hd : r * Real.log (r / b) + (1 - r) * Real.log ((1 - r) / (1 - b))
      - (r * Real.log (r / a) + (1 - r) * Real.log ((1 - r) / (1 - a)))
      = r * Real.log (a / b) + (1 - r) * Real.log ((1 - a) / (1 - b)) := by
    by_cases hr0 : r = 0
    · subst hr0
      simp only [zero_mul, zero_add, sub_zero, one_mul, zero_div, Real.log_zero]
      rw [Real.log_div h1a.ne' h1b.ne', Real.log_div (by linarith) h1b.ne', Real.log_div (by linarith) h1a.ne']
      ring
    · by_cases hr1 : r = 1
      · subst hr1
        simp only [sub_self, zero_mul, add_zero, one_mul]
        rw [Real.log_div hr0 hb0.ne', Real.log_div hr0 ha0.ne', Real.log_div ha0.ne' hb0.ne']
        ring
      · have hr1' : 1 - r ≠ 0 := sub_ne_zero.2 (Ne.symm hr1)
        rw [Real.log_div hr0 hb0.ne', Real.log_div hr1' h1b.ne', Real.log_div hr0 ha0.ne',
          Real.log_div hr1' h1a.ne', Real.log_div ha0.ne' hb0.ne', Real.log_div h1a.ne' h1b.ne']
        ring
  linarith

theorem prefixOK_acceptedLen (δ : ℝ) (pv : ℕ → ℝ) (K : ℕ) : PrefixOK δ pv (acceptedLen δ pv K) := by
  unfold acceptedLen
  have hne : ((range (K + 1)).filter (PrefixOK δ pv)).Nonempty :=
    ⟨0, Finset.mem_filter.2 ⟨by simp, fun j hj => absurd hj (Nat.not_lt_zero j)⟩⟩
  obtain ⟨m, hm, hmax⟩ := Finset.exists_mem_eq_sup _ hne id
  rw [hmax]
  exact (Finset.mem_filter.1 hm).2

theorem iidProb_false {Ω₀ : Type} [Fintype Ω₀] (w : Ω₀ → ℝ) (n : ℕ) : iidProb w n (fun _ => False) = 0 := by
  simp [iidProb]

/-- `g₁` and `g₂` order the values of the empirical risk: one of the two sets `{g ≤ δ}` contains the other. -/
theorem nested_down_sets {g1 g2 : ℝ → ℝ} {δ : ℝ} (m1 : ∀ r s, 0 ≤ r → r ≤ s → g1 r ≤ g1 s)
    (m2 : ∀ r s, 0 ≤ r → r ≤ s → g2 r ≤ g2 s) :
    (∀ r, 0 ≤ r → g1 r ≤ δ → g2 r ≤ δ) ∨ (∀ r, 0 ≤ r → g2 r ≤ δ → g1 r ≤ δ) := by
  by_contra h
  push_neg at h
  obtain ⟨⟨r, hr, h1r, h2r⟩, ⟨s, hs, h2s, h1s⟩⟩ := h
  rcases le_total r s with hrs | hsr
  · exact absurd ((m2 r s hr hrs).trans h2s) (not_le.2 h2r)
  · exact absurd ((m1 s r hs hsr).trans h1r) (not_le.2 h1s)

/-- **Validity of the Hoeffding--Bentkus p-value** (`pvalue n a`): under a null risk `μ > a`, the p-value is at most `δ`
with probability at most `δ`. -/
theorem pvalue_valid (hH : HoeffdingKL) (hB : BentkusHB) (hM : BinomialCdfAntitone)
    {Ω₀ : Type} [Fintype Ω₀] (w f : Ω₀ → ℝ) (hw0 : ∀ x, 0 ≤ w x) (hw1 : ∑ x, w x = 1)
    (hf : ∀ x, 0 ≤ f x ∧ f x ≤ 1) {n : ℕ} (hn : 0 < n) {a δ : ℝ} (ha0 : 0 < a) (ha1 : a < 1)
    (hδ0 : 0 < δ) (hδ1 : δ < 1) (hμ : a < ∑ x, w x * f x) :
    iidProb w n (fun ω => pvalue n a ((∑ i, f (ω i)) / n) ≤ δ) ≤ δ := by
  set μ : ℝ := ∑ x, w x * f x with hμdef
  have hμ1 : μ ≤ 1 := by
    calc μ ≤ ∑ x, w x := Finset.sum_le_sum fun x _ => by nlinarith [hw0 x, (hf x).1, (hf x).2]
      _ = 1 := hw1
  set Rh : (Fin n → Ω₀) → ℝ := fun ω => (∑ i, f (ω i)) / n with hRh
  have hnR : (0 : ℝ) < n := by exact_mod_cast hn
  have hRh0 : ∀ ω, 0 ≤ Rh ω := fun ω =>
    div_nonneg (Finset.sum_nonneg fun i _ => (hf _).1) hnR.le
  have hRh1 : ∀ ω, Rh ω ≤ 1 := fun ω => by
    simp only [hRh]
    rw [div_le_one hnR]
    calc ∑ i, f (ω i) ≤ ∑ _i : Fin n, (1 : ℝ) := Finset.sum_le_sum fun i _ => (hf _).2
      _ = n := by simp
  -- the two tails
  have tail : ∀ g : ℝ → ℝ, (∀ r, 0 ≤ r → g r ≤ δ → iidProb w n (fun ω => Rh ω ≤ r) ≤ δ) →
      iidProb w n (fun ω => g (Rh ω) ≤ δ) ≤ δ := by
    intro g hg
    by_cases hne : ∃ ω, g (Rh ω) ≤ δ
    · set V : Finset ℝ := (Finset.univ.image Rh).filter (fun r => g r ≤ δ) with hV
      have hVne : V.Nonempty := by
        obtain ⟨ω, hω⟩ := hne
        exact ⟨Rh ω, Finset.mem_filter.2 ⟨Finset.mem_image_of_mem _ (Finset.mem_univ _), hω⟩⟩
      have hmem := Finset.max'_mem V hVne
      obtain ⟨hmem1, hmem2⟩ := Finset.mem_filter.1 hmem
      obtain ⟨ω0, -, hω0⟩ := Finset.mem_image.1 hmem1
      have hr0 : 0 ≤ V.max' hVne := by rw [← hω0]; exact hRh0 ω0
      calc iidProb w n (fun ω => g (Rh ω) ≤ δ) ≤ iidProb w n (fun ω => Rh ω ≤ V.max' hVne) := by
            refine iidProb_mono hw0 fun ω hω => ?_
            exact Finset.le_max' V _ (Finset.mem_filter.2 ⟨Finset.mem_image_of_mem _ (Finset.mem_univ _), hω⟩)
        _ ≤ δ := hg _ hr0 hmem2
    · push_neg at hne
      calc iidProb w n (fun ω => g (Rh ω) ≤ δ) ≤ iidProb w n (fun _ => False) :=
            iidProb_mono hw0 fun ω hω => absurd hω (not_le.2 (hne ω))
        _ = 0 := iidProb_false w n
        _ ≤ δ := hδ0.le
  have hb1 : ∀ r, 0 ≤ r → g1 n a r ≤ δ → iidProb w n (fun ω => Rh ω ≤ r) ≤ δ := by
    intro r hr hgr
    have hra : r < a := by
      by_contra hcon
      push_neg at hcon
      have : g1 n a r = 1 := by
        unfold g1 h1
        rw [min_eq_right hcon, div_self ha0.ne', div_self (by linarith : (1 - a) ≠ 0)]
        simp
      linarith
    by_cases hμlt : μ < 1
    · have h := hH Ω₀ w f hw0 hw1 hf n hn r hr (lt_trans hra hμ) hμlt
      refine h.trans ?_
      refine le_trans (Real.exp_le_exp.2 ?_) hgr
      have hh := h1_mono_right hr hra.le ha0 hμ.le hμlt
      rw [min_eq_left hra.le]
      nlinarith
    · have hμeq : μ = 1 := le_antisymm hμ1 (not_lt.1 hμlt)
      have hzero : ∀ x, f x < 1 → w x = 0 := by
        intro x hx
        have hsum : ∑ y, w y * (1 - f y) = 0 := by
          have : ∑ y, w y * (1 - f y) = ∑ y, w y - ∑ y, w y * f y := by
            rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun y _ => by ring
          rw [this, hw1]; simp only [hμdef] at hμeq; linarith
        have h0 := (Finset.sum_eq_zero_iff_of_nonneg (fun y _ => mul_nonneg (hw0 y) (by linarith [(hf y).2]))).1 hsum x
          (Finset.mem_univ x)
        rcases mul_eq_zero.1 h0 with h | h
        · exact h
        · exact absurd h (by linarith)
      have : iidProb w n (fun ω => Rh ω ≤ r) = 0 := by
        refine iidProb_eq_zero fun ω hω => ?_
        have : ∃ i, f (ω i) < 1 := by
          by_contra hcon
          push_neg at hcon
          have hall : ∀ i, f (ω i) = 1 := fun i => le_antisymm (hf _).2 (hcon i)
          have hs : ∑ i, f (ω i) = n := by simp [hall]
          have : Rh ω = 1 := by
            simp only [hRh]; rw [hs]; exact div_self hnR.ne'
          linarith
        obtain ⟨i, hi⟩ := this
        exact Finset.prod_eq_zero (Finset.mem_univ i) (hzero _ hi)
      rw [this]; exact hδ0.le
  have hb2 : ∀ r, 0 ≤ r → g2 n a r ≤ δ → iidProb w n (fun ω => Rh ω ≤ r) ≤ δ := by
    intro r hr hgr
    refine (hB Ω₀ w f hw0 hw1 hf n hn r hr).trans ?_
    refine le_trans ?_ hgr
    unfold g2
    exact mul_le_mul_of_nonneg_left (hM n _ a μ ha0.le hμ.le hμ1) (Real.exp_pos 1).le
  have t1 := tail (g1 n a) hb1
  have t2 := tail (g2 n a) hb2
  rcases nested_down_sets (δ := δ) (fun r s hr hrs => g1_mono ha0 ha1 hr hrs)
      (fun r s _ hrs => g2_mono ha0.le ha1.le hrs) with h | h
  · refine le_trans (iidProb_mono hw0 fun ω hω => ?_) t2
    unfold pvalue at hω
    rcases min_le_iff.1 hω with h1 | h2
    · exact h _ (hRh0 ω) h1
    · exact h2
  · refine le_trans (iidProb_mono hw0 fun ω hω => ?_) t1
    unfold pvalue at hω
    rcases min_le_iff.1 hω with h1 | h2
    · exact h1
    · exact h _ (hRh0 ω) h2

section Main

variable {T : Type*} [LinearOrder T] [OrderBot T]

/-- **Theorem 4, Part 3 (LTT high-probability guarantee).** For i.i.d. calibration units, a monotone grid with
`γ 0 = ⊥`, and unit losses that are loss curves (L1)--(L3), the probability over the calibration data that the
expected loss of a new unit at the LTT threshold exceeds `α_c` is at most `δ`. Here `n` is the number of units,
`K` the number of tested thresholds, and `w` the law of one unit. -/
theorem ltt_validity (hH : HoeffdingKL) (hB : BentkusHB) (hM : BinomialCdfAntitone)
    {Ω₀ : Type} [Fintype Ω₀] (w : Ω₀ → ℝ) (hw0 : ∀ x, 0 ≤ w x) (hw1 : ∑ x, w x = 1)
    (L : Ω₀ → T → ℝ) (hL : ∀ x, IsLossCurve (L x))
    (γ : ℕ → T) (hγ0 : γ 0 = ⊥) {n : ℕ} (hn : 0 < n) {αc δ : ℝ} (hα0 : 0 < αc) (hα1 : αc < 1)
    (hδ0 : 0 < δ) (hδ1 : δ < 1) (K : ℕ) :
    iidProb w n (fun ω : Fin n → Ω₀ =>
      αc < ∑ x, w x * L x (lttThreshold γ δ (lttPvalues (Finset.univ : Finset (Fin n)) (fun i => L (ω i)) γ αc) K))
      ≤ δ := by
  set Rt : T → ℝ := fun t => ∑ x, w x * L x t with hRt
  have hRtbot : Rt ⊥ = 0 := by simp [hRt, (hL _).bot]
  by_cases hex : ∃ k, αc < Rt (γ k)
  · set ks := Nat.find hex with hks
    have hk : αc < Rt (γ ks) := Nat.find_spec hex
    have hk1 : 1 ≤ ks := by
      by_contra hcon
      have h0 : ks = 0 := by omega
      rw [h0, hγ0, hRtbot] at hk
      linarith
    have hpv := pvalue_valid hH hB hM w (fun x => L x (γ ks)) hw0 hw1
      (fun x => ⟨(hL x).nonneg _, (hL x).le_one _⟩) hn hα0 hα1 hδ0 hδ1 hk
    refine le_trans (iidProb_mono hw0 ?_) hpv
    intro ω herr
    set pv := lttPvalues (Finset.univ : Finset (Fin n)) (fun i => L (ω i)) γ αc with hpvdef
    have herr' : αc < Rt (γ (acceptedLen δ pv K)) := herr
    have hnull : ks ≤ acceptedLen δ pv K := Nat.find_min' hex herr'
    have hprefix := prefixOK_acceptedLen δ pv K
    have hj := hprefix (ks - 1) (by omega)
    have hidx : ks - 1 + 1 = ks := Nat.sub_add_cancel hk1
    simp only [hpvdef, lttPvalues, empRisk, hidx, Finset.card_univ, Fintype.card_fin] at hj
    exact hj
  · push_neg at hex
    calc iidProb w n (fun ω : Fin n → Ω₀ =>
          αc < ∑ x, w x * L x (lttThreshold γ δ (lttPvalues (Finset.univ : Finset (Fin n)) (fun i => L (ω i)) γ αc) K))
        ≤ iidProb w n (fun _ => False) :=
          iidProb_mono hw0 fun ω hω => absurd hω (not_lt.2 (hex _))
      _ = 0 := iidProb_false w n
      _ ≤ δ := hδ0.le

end Main

end Cmr
