/-
Lower bound of the threshold on a finite grid (Supplement, Section "Lower Bound
on the Threshold Grid", the paper's adaptation of Theorem 2 of CRC).

Purpose : prove the Claim of the supplement: for a fixed finite candidate set
          Γ ∋ -∞ whose largest element has mean loss above α, exchangeable units
          and non-decreasing losses in [0,1],
              E[L_{n+1}(γ̂)] ≥ α − 1/(n+1) − E[J],
          where J is the largest increase of the mean loss R̂ between neighboring
          candidates.
Input   : none (definitions and theorems only).
Output  : `grid_lower_bound_pointwise`, `grid_lower_bound`.
Run     : see formal/README.md (`formal/check.sh`).

`J ω` is any number that bounds the increase of `R̂` between two neighboring
candidates of the sample `ω` (hypothesis `hJ`); the largest increase is the
smallest such number, so the result holds for it.
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule

open Finset Classical

namespace Cmr

variable {T : Type*} [LinearOrder T] [OrderBot T]

/-- Mean loss of all `n+1` units at threshold `γ`. -/
noncomputable def meanLoss {n : ℕ} (x : Fin (n + 1) → T → ℝ) (γ : T) : ℝ :=
  (∑ i, x i γ) / (n + 1)

/-- `γ''` of the proof: the largest candidate with `R̂(γ'') + 1/(n+1) ≤ α`. It is a
symmetric function of the `n+1` units. -/
noncomputable def gammaPP {n : ℕ} (Γ : Finset T) (α : ℝ) (x : Fin (n + 1) → T → ℝ) : T :=
  (Γ.filter fun γ => meanLoss x γ + 1 / (n + 1) ≤ α).sup id

theorem gammaPP_perm {n : ℕ} (Γ : Finset T) (α : ℝ) (x : Fin (n + 1) → T → ℝ)
    (σ : Equiv.Perm (Fin (n + 1))) : gammaPP Γ α (fun i => x (σ i)) = gammaPP Γ α x := by
  have key : ∀ γ, ∑ i, x (σ i) γ = ∑ i, x i γ := fun γ => Equiv.sum_comp σ (fun i => x i γ)
  unfold gammaPP meanLoss
  simp only [key]

/-- `γ̂ ≥ γ''` when all losses are non-negative. -/
theorem gammaPP_le_rule {n : ℕ} (Γ : Finset T) {α : ℝ} (x : Fin (n + 1) → T → ℝ)
    (hx : ∀ i, IsLossCurve (x i)) :
    gammaPP Γ α x ≤ rule Γ x α (univ.erase (Fin.last n)) := by
  unfold gammaPP rule
  apply Finset.sup_le
  intro γ hγ
  apply Finset.le_sup (f := id)
  rw [Finset.mem_filter] at hγ ⊢
  refine ⟨hγ.1, ?_⟩
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have h1 : x (Fin.last n) γ + ∑ i ∈ univ.erase (Fin.last n), x i γ = ∑ i, x i γ :=
    Finset.add_sum_erase univ (fun i => x i γ) (Finset.mem_univ _)
  have h2 := (hx (Fin.last n)).nonneg γ
  have hc : (univ.erase (Fin.last n)).card = n := by simp
  have h3 := hγ.2
  unfold meanLoss at h3
  unfold Feasible
  rw [hc]
  have : (∑ i, x i γ) + 1 ≤ α * ((n : ℝ) + 1) := by
    have e : (∑ i, x i γ) / ((n : ℝ) + 1) + 1 / ((n : ℝ) + 1) = ((∑ i, x i γ) + 1) / ((n : ℝ) + 1) := by
      ring
    rw [e, div_le_iff₀ hpos] at h3
    exact h3
  linarith

/-- **Pointwise step of the Claim.** `R̂(γ'') > α − 1/(n+1) − J`. -/
theorem grid_lower_bound_pointwise {n : ℕ} (Γ : Finset T) (hbot : ⊥ ∈ Γ) {α : ℝ}
    (hα : 1 / ((n : ℝ) + 1) ≤ α) (x : Fin (n + 1) → T → ℝ) (hx : ∀ i, IsLossCurve (x i))
    (top : T) (htopΓ : top ∈ Γ) (htop : ∀ c ∈ Γ, c ≤ top) (htopα : α < meanLoss x top)
    (J : ℝ)
    (hJ : ∀ g ∈ Γ, ∀ g' ∈ Γ, g < g' → (∀ c ∈ Γ, ¬ (g < c ∧ c < g')) →
      meanLoss x g' ≤ meanLoss x g + J) :
    α - 1 / ((n : ℝ) + 1) - J < meanLoss x (gammaPP Γ α x) := by
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  have hnn : ∀ γ, 0 ≤ meanLoss x γ := fun γ =>
    div_nonneg (Finset.sum_nonneg fun i _ => (hx i).nonneg γ) hpos.le
  set F := Γ.filter (fun γ => meanLoss x γ + 1 / ((n : ℝ) + 1) ≤ α) with hF
  have hbotF : (⊥ : T) ∈ F := by
    rw [hF, Finset.mem_filter]
    refine ⟨hbot, ?_⟩
    have : meanLoss x ⊥ = 0 := by simp [meanLoss, (hx _).bot]
    rw [this]; linarith
  obtain ⟨g, hgF, hg⟩ := Finset.exists_mem_eq_sup F ⟨_, hbotF⟩ id
  have hgPP : gammaPP Γ α x = g := by unfold gammaPP; rw [← hF, hg]; rfl
  rw [hgPP]
  have hgF' := Finset.mem_filter.mp hgF
  have hglt : g < top := by
    refine lt_of_le_of_ne (htop g hgF'.1) ?_
    rintro rfl
    have := hgF'.2
    have : 0 < 1 / ((n : ℝ) + 1) := by positivity
    linarith
  -- the successor of g in Γ
  set U := Γ.filter (fun c => g < c) with hU
  have hUne : U.Nonempty := ⟨top, Finset.mem_filter.mpr ⟨htopΓ, hglt⟩⟩
  set g' := U.min' hUne with hg'
  have hg'U : g' ∈ U := Finset.min'_mem U hUne
  have hg'Γ : g' ∈ Γ := (Finset.mem_filter.mp hg'U).1
  have hgg' : g < g' := (Finset.mem_filter.mp hg'U).2
  have hnb : ∀ c ∈ Γ, ¬ (g < c ∧ c < g') := by
    rintro c hc ⟨h1, h2⟩
    exact absurd (Finset.min'_le U c (Finset.mem_filter.mpr ⟨hc, h1⟩)) (not_le.mpr h2)
  have hviol : α < meanLoss x g' + 1 / ((n : ℝ) + 1) := by
    by_contra hc
    rw [not_lt] at hc
    have hin : g' ∈ F := Finset.mem_filter.mpr ⟨hg'Γ, hc⟩
    have hle := Finset.le_sup (f := id) hin
    rw [hg] at hle
    exact absurd hgg' (not_lt.mpr hle)
  have := hJ g hgF'.1 g' hg'Γ hgg' hnb
  linarith

section Exchangeable

variable {Ω : Type*} [Fintype Ω]

/-- **Claim of the supplement (lower bound on the grid).** Fixed finite candidate
set `Γ ∋ ⊥`, exchangeable units with loss curves, `α ≥ 1/(n+1)`; in every sample the
largest candidate `top` has mean loss above `α`, and `J ω` bounds the increase of
the mean loss between neighboring candidates. Then
`E[L_{n+1}(γ̂)] ≥ α − 1/(n+1) − E[J]`. -/
theorem grid_lower_bound
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ}
    (X : Ω → Fin (n + 1) → T → ℝ) (hX : ∀ ω i, IsLossCurve (X ω i))
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → T → ℝ) → ℝ),
      ∑ ω, p ω * f (fun i => X ω (σ i)) = ∑ ω, p ω * f (X ω))
    (Γ : Finset T) (hbot : ⊥ ∈ Γ) {α : ℝ} (hα : 1 / ((n : ℝ) + 1) ≤ α)
    (top : T) (htopΓ : top ∈ Γ) (htop : ∀ c ∈ Γ, c ≤ top)
    (htopα : ∀ ω, α < meanLoss (X ω) top)
    (J : Ω → ℝ)
    (hJ : ∀ ω, ∀ g ∈ Γ, ∀ g' ∈ Γ, g < g' → (∀ c ∈ Γ, ¬ (g < c ∧ c < g')) →
      meanLoss (X ω) g' ≤ meanLoss (X ω) g + J ω) :
    α - 1 / ((n : ℝ) + 1) - ∑ ω, p ω * J ω ≤ ∑ ω, p ω * testLoss Γ α (Fin.last n) (X ω) := by
  have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
  -- 1. the test loss is at least the loss at γ''
  have h1 : ∀ ω, X ω (Fin.last n) (gammaPP Γ α (X ω)) ≤ testLoss Γ α (Fin.last n) (X ω) :=
    fun ω => (hX ω _).mono (gammaPP_le_rule Γ (X ω) (hX ω))
  -- 2. by exchangeability every unit has the same expected loss at γ''
  have hsame : ∀ j : Fin (n + 1), ∑ ω, p ω * X ω j (gammaPP Γ α (X ω))
      = ∑ ω, p ω * X ω (Fin.last n) (gammaPP Γ α (X ω)) := by
    intro j
    have := hexch (Equiv.swap j (Fin.last n)) (fun x => x (Fin.last n) (gammaPP Γ α x))
    simpa [gammaPP_perm] using this
  have h2 : ∑ ω, p ω * X ω (Fin.last n) (gammaPP Γ α (X ω))
      = ∑ ω, p ω * meanLoss (X ω) (gammaPP Γ α (X ω)) := by
    have hs : ((n : ℝ) + 1) * ∑ ω, p ω * X ω (Fin.last n) (gammaPP Γ α (X ω))
        = ((n : ℝ) + 1) * ∑ ω, p ω * meanLoss (X ω) (gammaPP Γ α (X ω)) := by
      calc ((n : ℝ) + 1) * ∑ ω, p ω * X ω (Fin.last n) (gammaPP Γ α (X ω))
          = ∑ j : Fin (n + 1), ∑ ω, p ω * X ω j (gammaPP Γ α (X ω)) := by
            rw [Finset.sum_congr rfl fun j _ => hsame j]; simp
        _ = ∑ ω, p ω * ∑ j, X ω j (gammaPP Γ α (X ω)) := by
            rw [Finset.sum_comm]; simp [Finset.mul_sum]
        _ = ((n : ℝ) + 1) * ∑ ω, p ω * meanLoss (X ω) (gammaPP Γ α (X ω)) := by
            rw [Finset.mul_sum]
            apply Finset.sum_congr rfl
            intro ω _
            unfold meanLoss
            field_simp
    exact mul_left_cancel₀ hpos.ne' hs
  -- 3. pointwise lower bound on the mean loss at γ''
  have h3 : ∀ ω, α - 1 / ((n : ℝ) + 1) - J ω < meanLoss (X ω) (gammaPP Γ α (X ω)) := fun ω =>
    grid_lower_bound_pointwise Γ hbot hα (X ω) (hX ω) top htopΓ htop (htopα ω) (J ω) (hJ ω)
  calc α - 1 / ((n : ℝ) + 1) - ∑ ω, p ω * J ω
      = ∑ ω, p ω * (α - 1 / ((n : ℝ) + 1) - J ω) := by
        simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp1, one_mul]
    _ ≤ ∑ ω, p ω * meanLoss (X ω) (gammaPP Γ α (X ω)) :=
        Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (h3 ω).le (hp0 ω)
    _ = ∑ ω, p ω * X ω (Fin.last n) (gammaPP Γ α (X ω)) := h2.symm
    _ ≤ ∑ ω, p ω * testLoss Γ α (Fin.last n) (X ω) :=
        Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (h1 ω) (hp0 ω)

end Exchangeable

end Cmr
