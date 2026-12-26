/-
Miss-probability bound under distribution shift (Proposition 2 and the interval
bound that follows it).

Purpose : prove E[P_M^use(γ̂)] <= ρ̄ α from E[P_M^lab(γ̂)] <= α, where ρ is the
          shift ratio R_use/R_lab with the conventions of the paper, and the
          bound on an interval I of thresholds.
Input   : none (definitions and theorems only).
Output  : `use_le_of_rho`, `shift_bound`, `shift_bound_interval`.
Run     : see formal/README.md (`formal/check.sh`).

Model: γ̂ takes values in a finite candidate set Γ with law `q` (weights, ≥ 0).
`Rlab γ` and `Ruse γ` are the expected miss probabilities of the same network
under labeled and operating conditions. A new operating unit is independent of
γ̂, so E[P_M^use(γ̂)] = Σ_γ q γ · Ruse γ; and E[P_M^lab(γ̂)] = Σ_γ q γ · Rlab γ,
which Theorem 1 bounds by α (hypothesis `hlab`).
-/
import Mathlib

open Finset Classical ENNReal

set_option linter.deprecated false

namespace Cmr

variable {T : Type*}

/-- Shift ratio with the conventions of Proposition 2: `1` if both risks vanish,
`∞` if only the labeled risk vanishes. -/
noncomputable def rho (Rlab Ruse : T → ℝ) (γ : T) : ℝ≥0∞ :=
  if Rlab γ = 0 then (if Ruse γ = 0 then 1 else ⊤) else ENNReal.ofReal (Ruse γ / Rlab γ)

/-- A finite bound `b` on the shift ratio at `γ` gives `Ruse γ ≤ b · Rlab γ`
(non-negative risks). This is the pointwise fact used in the proof. -/
theorem use_le_of_rho {Rlab Ruse : T → ℝ} (hl : ∀ γ, 0 ≤ Rlab γ)
    {γ : T} {b : ℝ} (hb : 0 ≤ b) (h : rho Rlab Ruse γ ≤ ENNReal.ofReal b) :
    Ruse γ ≤ b * Rlab γ := by
  unfold rho at h
  by_cases h0 : Rlab γ = 0
  · rw [if_pos h0] at h
    by_cases hu0 : Ruse γ = 0
    · rw [h0, hu0]; simp
    · rw [if_neg hu0] at h
      exact absurd h (by simp)
  · rw [if_neg h0] at h
    have hpos : 0 < Rlab γ := lt_of_le_of_ne (hl γ) (Ne.symm h0)
    rw [ENNReal.ofReal_le_ofReal_iff hb, div_le_iff₀ hpos] at h
    linarith

/-- **Proposition 2 (shift bound).** If `ρ(γ) ≤ ρ̄ < ∞` for all candidates and
`E[P_M^lab(γ̂)] ≤ α`, then `E[P_M^use(γ̂)] ≤ ρ̄ α`. -/
theorem shift_bound {Γ : Finset T} {q Rlab Ruse : T → ℝ} (hq : ∀ γ, 0 ≤ q γ)
    (hl : ∀ γ, 0 ≤ Rlab γ) {α ρbar : ℝ} (hρ0 : 0 ≤ ρbar)
    (hρ : ∀ γ ∈ Γ, rho Rlab Ruse γ ≤ ENNReal.ofReal ρbar)
    (hlab : ∑ γ ∈ Γ, q γ * Rlab γ ≤ α) :
    ∑ γ ∈ Γ, q γ * Ruse γ ≤ ρbar * α := by
  calc ∑ γ ∈ Γ, q γ * Ruse γ ≤ ∑ γ ∈ Γ, q γ * (ρbar * Rlab γ) :=
        Finset.sum_le_sum fun γ hγ =>
          mul_le_mul_of_nonneg_left (use_le_of_rho hl hρ0 (hρ γ hγ)) (hq γ)
    _ = ρbar * ∑ γ ∈ Γ, q γ * Rlab γ := by
        rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun γ _ => by ring
    _ ≤ ρbar * α := mul_le_mul_of_nonneg_left hlab hρ0

/-- **Corollary (Mode 2 shift-bounded fallback).** If the fallback is calibrated at
`α/ρ_safe` and the shift ratio satisfies `ρ̄ ≤ ρ_safe`, then under the operating
conditions the expected miss probability is at most `ρ̄ · α/ρ_safe ≤ α`. -/
theorem fallback_bound {Γ : Finset T} {q Rlab Ruse : T → ℝ} (hq : ∀ γ, 0 ≤ q γ)
    (hl : ∀ γ, 0 ≤ Rlab γ) {α ρs ρbar : ℝ} (hρs : 0 < ρs) (hρ0 : 0 ≤ ρbar)
    (hρbar : ρbar ≤ ρs) (hρ : ∀ γ ∈ Γ, rho Rlab Ruse γ ≤ ENNReal.ofReal ρbar)
    (hα : 0 ≤ α) (hlab : ∑ γ ∈ Γ, q γ * Rlab γ ≤ α / ρs) :
    ∑ γ ∈ Γ, q γ * Ruse γ ≤ ρbar * (α / ρs) ∧ ρbar * (α / ρs) ≤ α := by
  refine ⟨shift_bound hq hl hρ0 hρ hlab, ?_⟩
  calc ρbar * (α / ρs) ≤ ρs * (α / ρs) :=
        mul_le_mul_of_nonneg_right hρbar (div_nonneg hα hρs.le)
    _ = α := by field_simp

variable [LinearOrder T]

/-- **Interval bound** after Proposition 2: with `ρ_I` the bound of the ratio on
`I = [a,b]`, `Ruse` non-decreasing and at most `1`,
`E[P_M^use(γ̂)] ≤ ρ_I α + Ruse(a) Pr{γ̂ < a} + Pr{γ̂ > b}`. -/
theorem shift_bound_interval {Γ : Finset T} {q Rlab Ruse : T → ℝ} (hq : ∀ γ, 0 ≤ q γ)
    (hl : ∀ γ, 0 ≤ Rlab γ) (hu : ∀ γ, 0 ≤ Ruse γ) (hmono : Monotone Ruse)
    (hle1 : ∀ γ, Ruse γ ≤ 1) {α ρI : ℝ} (hρ0 : 0 ≤ ρI) (a b : T)
    (hρ : ∀ γ ∈ Γ, a ≤ γ → γ ≤ b → rho Rlab Ruse γ ≤ ENNReal.ofReal ρI)
    (hlab : ∑ γ ∈ Γ, q γ * Rlab γ ≤ α) :
    ∑ γ ∈ Γ, q γ * Ruse γ
      ≤ ρI * α + Ruse a * ∑ γ ∈ Γ.filter (· < a), q γ + ∑ γ ∈ Γ.filter (b < ·), q γ := by
  have pt : ∀ γ ∈ Γ, q γ * Ruse γ ≤ ρI * (q γ * Rlab γ)
      + Ruse a * (if γ < a then q γ else 0) + (if b < γ then q γ else 0) := by
    intro γ _
    have hqγ := hq γ
    have h1 : 0 ≤ ρI * (q γ * Rlab γ) := mul_nonneg hρ0 (mul_nonneg hqγ (hl γ))
    have h2 : 0 ≤ Ruse a * (if γ < a then q γ else 0) :=
      mul_nonneg (hu a) (by split_ifs <;> linarith)
    have h3 : 0 ≤ (if b < γ then q γ else 0) := by split_ifs <;> linarith
    by_cases hb : b < γ
    · rw [if_pos hb] at h3 ⊢
      nlinarith [hle1 γ]
    · by_cases ha : γ < a
      · have : Ruse γ ≤ Ruse a := hmono ha.le
        rw [if_pos ha] at h2 ⊢
        rw [if_neg hb] at h3 ⊢
        nlinarith
      · have := use_le_of_rho hl hρ0 (hρ γ ‹_› (not_lt.mp ha) (not_lt.mp hb))
        rw [if_neg ha] at h2 ⊢
        rw [if_neg hb] at h3 ⊢
        nlinarith
  calc ∑ γ ∈ Γ, q γ * Ruse γ
      ≤ ∑ γ ∈ Γ, (ρI * (q γ * Rlab γ) + Ruse a * (if γ < a then q γ else 0)
          + (if b < γ then q γ else 0)) := Finset.sum_le_sum pt
    _ = ρI * ∑ γ ∈ Γ, q γ * Rlab γ + Ruse a * ∑ γ ∈ Γ.filter (· < a), q γ
          + ∑ γ ∈ Γ.filter (b < ·), q γ := by
        rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum,
          Finset.sum_filter, Finset.sum_filter]
    _ ≤ ρI * α + Ruse a * ∑ γ ∈ Γ.filter (· < a), q γ + ∑ γ ∈ Γ.filter (b < ·), q γ := by
        have := mul_le_mul_of_nonneg_left hlab hρ0
        linarith

end Cmr
