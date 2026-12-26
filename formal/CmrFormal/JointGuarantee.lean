/-
Bonferroni-free dual-label joint guarantee (Theorem 1 of the paper).

Purpose : prove that with γ̂_joint = min(γ̂_safe, γ̂_veh), where γ̂_safe is computed on all
          labeled units with budget α_safe and γ̂_veh only on the labeled units that
          contain a vehicle (flag E = 1) with budget α_veh, both
              E[ L^safe_{n+1}(γ̂_joint) ] <= α_safe   and
              E[ L^veh_{n+1}(γ̂_joint) · 1{E_{n+1}=1} ] <= α_veh · Pr{E_{n+1}=1}
          hold at the same time, without a union bound, for exchangeable units.
Input   : none (definitions and theorems only).
Output  : `leave_one_out_bound_finset`, `joint_guarantee`, `joint_guarantee_conditional`.
Run     : see formal/README.md (`formal/check.sh`).

A unit is a value `z : V` carrying two curves `cS z` (safe loss) and `cV z` (vehicle loss,
only required to be a loss curve when `flag z = true`). Units of the labeled set that have
no vehicle are simply not used by the vehicle rule.
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule

open Finset Classical

set_option linter.deprecated false

namespace Cmr

variable {ι T : Type*} [LinearOrder T] [OrderBot T]

/-- Leave-one-out bound on a sub-collection `K` of units (those with a vehicle): the
rule for the test unit `j ∈ K` uses only the other units of `K`. -/
theorem leave_one_out_bound_finset [DecidableEq ι] (K : Finset ι) {n : ℕ}
    (hK : K.card = n + 1) (L : ι → T → ℝ) (hL : ∀ i ∈ K, IsLossCurve (L i)) {α : ℝ}
    (hα : 0 ≤ α) (U : Finset T) (hU : ⊥ ∈ U) (Γ : ι → Finset T) (hΓ : ∀ j, Γ j ⊆ U) :
    ∑ j ∈ K, L j (rule (Γ j) L α (K.erase j)) ≤ α * (n + 1) := by
  have hcard : ∀ j ∈ K, (K.erase j).card = n := by
    intro j hj; rw [Finset.card_erase_of_mem hj, hK]; rfl
  set A := U.filter (fun γ => ∑ i ∈ K, L i γ ≤ α * (n + 1)) with hA
  have hbot : (⊥ : T) ∈ A := by
    rw [hA, Finset.mem_filter]
    refine ⟨hU, ?_⟩
    have : ∑ i ∈ K, L i ⊥ = 0 := Finset.sum_eq_zero fun i hi => (hL i hi).bot
    rw [this]; positivity
  obtain ⟨g, hgA, hg⟩ := Finset.exists_mem_eq_sup A ⟨_, hbot⟩ id
  have hgmem : A.sup id ∈ A := by rw [hg]; exact hgA
  have hgsum : ∑ i ∈ K, L i (A.sup id) ≤ α * (n + 1) := (Finset.mem_filter.mp hgmem).2
  have hle : ∀ j ∈ K, rule (Γ j) L α (K.erase j) ≤ A.sup id := by
    intro j hj
    apply rule_le
    intro γ hγ hfeas
    apply Finset.le_sup (f := id)
    rw [hA, Finset.mem_filter]
    refine ⟨hΓ j hγ, ?_⟩
    have h1 : L j γ + ∑ i ∈ K.erase j, L i γ = ∑ i ∈ K, L i γ := Finset.add_sum_erase _ _ hj
    have h2 := (hL j hj).le_one γ
    unfold Feasible at hfeas
    rw [hcard j hj] at hfeas
    linarith
  calc ∑ j ∈ K, L j (rule (Γ j) L α (K.erase j))
      ≤ ∑ j ∈ K, L j (A.sup id) := Finset.sum_le_sum fun j hj => (hL j hj).mono (hle j hj)
    _ ≤ α * (n + 1) := hgsum

section Joint

variable {Ω V : Type*} [Fintype Ω]

/-- Safe threshold of the last unit's calibration: all other units. -/
noncomputable def gammaSafe {n : ℕ} (cS : V → T → ℝ) (Γ : Finset T) (αS : ℝ)
    (z : Fin (n + 1) → V) : T :=
  rule Γ (fun i => cS (z i)) αS (univ.erase (Fin.last n))

/-- Vehicle threshold: only the other units that contain a vehicle. -/
noncomputable def gammaVeh {n : ℕ} (cV : V → T → ℝ) (flag : V → Bool) (Γ : Finset T)
    (αV : ℝ) (z : Fin (n + 1) → V) : T :=
  rule Γ (fun i => cV (z i)) αV ((univ.erase (Fin.last n)).filter fun i => flag (z i) = true)

/-- Vehicle test loss of unit `j` when the other vehicle units are labeled (`0` if unit
`j` has no vehicle). -/
noncomputable def vehLoss {n : ℕ} (cV : V → T → ℝ) (flag : V → Bool) (Γ : Finset T)
    (αV : ℝ) (j : Fin (n + 1)) (z : Fin (n + 1) → V) : ℝ :=
  if flag (z j) = true then
    cV (z j) (rule Γ (fun i => cV (z i)) αV ((univ.erase j).filter fun i => flag (z i) = true))
  else 0

theorem vehLoss_swap {n : ℕ} (cV : V → T → ℝ) (flag : V → Bool) (Γ : Finset T) (αV : ℝ)
    (j : Fin (n + 1)) (z : Fin (n + 1) → V) :
    vehLoss cV flag Γ αV (Fin.last n) (fun i => z (Equiv.swap j (Fin.last n) i))
      = vehLoss cV flag Γ αV j z := by
  unfold vehLoss
  simp only [Equiv.swap_apply_right]
  have hmem : ∀ i, (i ∈ (univ.erase (Fin.last n)).filter fun i => flag (z (Equiv.swap j (Fin.last n) i)) = true)
      ↔ (Equiv.swap j (Fin.last n) i ∈ (univ.erase j).filter fun i => flag (z i) = true) := by
    intro i
    simp only [Finset.mem_filter, Finset.mem_erase, Finset.mem_univ, and_true]
    rw [ne_eq, ne_eq, Equiv.swap_apply_eq_iff, Equiv.swap_apply_left]
  split_ifs with hf
  · congr 1
    unfold rule
    congr 1
    apply Finset.filter_congr
    intro γ _
    unfold Feasible
    have hsum : ∑ i ∈ (univ.erase (Fin.last n)).filter (fun i => flag (z (Equiv.swap j (Fin.last n) i)) = true),
          cV (z (Equiv.swap j (Fin.last n) i)) γ
        = ∑ i ∈ (univ.erase j).filter (fun i => flag (z i) = true), cV (z i) γ :=
      Finset.sum_equiv (Equiv.swap j (Fin.last n)) hmem (fun i _ => rfl)
    have hc : ((univ.erase (Fin.last n)).filter fun i => flag (z (Equiv.swap j (Fin.last n) i)) = true).card
        = ((univ.erase j).filter fun i => flag (z i) = true).card :=
      Finset.card_equiv (Equiv.swap j (Fin.last n)) hmem
    rw [hsum, hc]
  · rfl

/-- **Theorem 1 (Bonferroni-free dual-label joint CRC).** `Z` is an exchangeable
tuple of `n+1` units (finite probability space `p`, invariance under every
permutation). With `γ̂_joint = min(γ̂_safe, γ̂_veh)`:
(1) `E[L^safe_{n+1}(γ̂_joint)] ≤ α_safe`;
(2) `E[1{E_{n+1}=1} L^veh_{n+1}(γ̂_joint)] ≤ α_veh · Pr{E_{n+1}=1}`.
Both hold for the same threshold; no union bound is used. -/
theorem joint_guarantee
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ} (Z : Ω → Fin (n + 1) → V)
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → V) → ℝ),
      ∑ ω, p ω * f (fun i => Z ω (σ i)) = ∑ ω, p ω * f (Z ω))
    (cS cV : V → T → ℝ) (flag : V → Bool)
    (hS : ∀ ω i, IsLossCurve (cS (Z ω i)))
    (hV : ∀ ω i, flag (Z ω i) = true → IsLossCurve (cV (Z ω i)))
    (Γ : Finset T) {αS αV : ℝ} (hαS : 0 ≤ αS) (hαV : 0 ≤ αV) :
    (∑ ω, p ω * cS (Z ω (Fin.last n))
        (min (gammaSafe cS Γ αS (Z ω)) (gammaVeh cV flag Γ αV (Z ω))) ≤ αS) ∧
    (∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then
        cV (Z ω (Fin.last n)) (min (gammaSafe cS Γ αS (Z ω)) (gammaVeh cV flag Γ αV (Z ω)))
        else 0)
      ≤ αV * ∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then 1 else 0)) := by
  constructor
  · -- (1): the safe guarantee, then monotonicity in the threshold
    have h1 := crc_guarantee_exchangeable p hp0 hp1 (fun ω i => cS (Z ω i)) hS
      (fun σ f => hexch σ (fun z => f (fun i => cS (z i)))) Γ hαS
    refine le_trans (Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (hp0 ω)) h1
    exact (hS ω _).mono (min_le_left _ _)
  · -- (2): leave one out among the units with a vehicle
    have hpt : ∀ ω, ∑ j, vehLoss cV flag Γ αV j (Z ω)
        ≤ αV * ∑ j, (if flag (Z ω j) = true then (1 : ℝ) else 0) := by
      intro ω
      set K := (univ : Finset (Fin (n + 1))).filter (fun i => flag (Z ω i) = true) with hK
      have hsumG : ∑ j, vehLoss cV flag Γ αV j (Z ω)
          = ∑ j ∈ K, cV (Z ω j) (rule Γ (fun i => cV (Z ω i)) αV (K.erase j)) := by
        rw [hK, Finset.sum_filter]
        apply Finset.sum_congr rfl
        intro j _
        unfold vehLoss
        split_ifs with hf
        · congr 2
          ext i
          simp [hK, Finset.mem_erase, Finset.mem_filter]
        · rfl
      have hsumF : ∑ j, (if flag (Z ω j) = true then (1 : ℝ) else 0) = K.card := by
        rw [hK, Finset.card_filter]; simp
      rw [hsumG, hsumF]
      by_cases h0 : K.card = 0
      · rw [Finset.card_eq_zero] at h0; simp [h0]
      · obtain ⟨m, hm⟩ := Nat.exists_eq_succ_of_ne_zero h0
        have hL : ∀ i ∈ K, IsLossCurve (cV (Z ω i)) := fun i hi =>
          hV ω i (Finset.mem_filter.mp hi).2
        have := leave_one_out_bound_finset K hm (fun i => cV (Z ω i)) hL hαV
          (insert ⊥ Γ) (Finset.mem_insert_self _ _) (fun _ => Γ)
          (fun _ => Finset.subset_insert _ _)
        rw [hm]; push_cast; exact this
    -- every unit has the same expected vehicle loss and the same expected flag
    have hsame : ∀ j, ∑ ω, p ω * vehLoss cV flag Γ αV j (Z ω)
        = ∑ ω, p ω * vehLoss cV flag Γ αV (Fin.last n) (Z ω) := by
      intro j
      have := hexch (Equiv.swap j (Fin.last n)) (vehLoss cV flag Γ αV (Fin.last n))
      simpa only [vehLoss_swap] using this
    have hsameF : ∀ j, ∑ ω, p ω * (if flag (Z ω j) = true then (1 : ℝ) else 0)
        = ∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then (1 : ℝ) else 0) := by
      intro j
      have := hexch (Equiv.swap j (Fin.last n))
        (fun z => if flag (z (Fin.last n)) = true then (1 : ℝ) else 0)
      simpa only [Equiv.swap_apply_right] using this
    have hpos : (0 : ℝ) < (n : ℝ) + 1 := by positivity
    have hmain : ((n : ℝ) + 1) * ∑ ω, p ω * vehLoss cV flag Γ αV (Fin.last n) (Z ω)
        ≤ ((n : ℝ) + 1) * (αV * ∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then (1 : ℝ) else 0)) := by
      calc ((n : ℝ) + 1) * ∑ ω, p ω * vehLoss cV flag Γ αV (Fin.last n) (Z ω)
          = ∑ j : Fin (n + 1), ∑ ω, p ω * vehLoss cV flag Γ αV j (Z ω) := by
            rw [Finset.sum_congr rfl fun j _ => hsame j]; simp
        _ = ∑ ω, p ω * ∑ j, vehLoss cV flag Γ αV j (Z ω) := by
            rw [Finset.sum_comm]; simp [Finset.mul_sum]
        _ ≤ ∑ ω, p ω * (αV * ∑ j, (if flag (Z ω j) = true then (1 : ℝ) else 0)) :=
            Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpt ω) (hp0 ω)
        _ = αV * ∑ j : Fin (n + 1), ∑ ω, p ω * (if flag (Z ω j) = true then (1 : ℝ) else 0) := by
            simp only [Finset.mul_sum]
            rw [Finset.sum_comm]
            apply Finset.sum_congr rfl; intro j _
            apply Finset.sum_congr rfl; intro ω _; ring
        _ = ((n : ℝ) + 1) * (αV * ∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then (1 : ℝ) else 0)) := by
            rw [Finset.sum_congr rfl fun j _ => hsameF j]; simp; ring
    have hcancel := le_of_mul_le_mul_left hmain hpos
    refine le_trans (Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (hp0 ω)) hcancel
    -- pointwise: the joint threshold is at most the vehicle threshold
    unfold vehLoss
    split_ifs with hf
    · exact (hV ω _ hf).mono (min_le_right _ _)
    · exact le_rfl

/-- Conditional form of (2): when `Pr{E_{n+1}=1} > 0`, the expected vehicle loss
given a vehicle in the new unit is at most `α_veh`. -/
theorem joint_guarantee_conditional
    (p : Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω) (hp1 : ∑ ω, p ω = 1) {n : ℕ} (Z : Ω → Fin (n + 1) → V)
    (hexch : ∀ (σ : Equiv.Perm (Fin (n + 1))) (f : (Fin (n + 1) → V) → ℝ),
      ∑ ω, p ω * f (fun i => Z ω (σ i)) = ∑ ω, p ω * f (Z ω))
    (cS cV : V → T → ℝ) (flag : V → Bool)
    (hS : ∀ ω i, IsLossCurve (cS (Z ω i)))
    (hV : ∀ ω i, flag (Z ω i) = true → IsLossCurve (cV (Z ω i)))
    (Γ : Finset T) {αS αV : ℝ} (hαS : 0 ≤ αS) (hαV : 0 ≤ αV)
    (hpos : 0 < ∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then (1 : ℝ) else 0)) :
    (∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then
        cV (Z ω (Fin.last n)) (min (gammaSafe cS Γ αS (Z ω)) (gammaVeh cV flag Γ αV (Z ω)))
        else 0))
      / (∑ ω, p ω * (if flag (Z ω (Fin.last n)) = true then (1 : ℝ) else 0)) ≤ αV := by
  rw [div_le_iff₀ hpos]
  exact (joint_guarantee p hp0 hp1 Z hexch cS cV flag hS hV Γ hαS hαV).2

end Joint

end Cmr
