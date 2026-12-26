/-
Rank invariance (Remark 1) and invariance of the threshold to calibration
(Proposition 1).

Purpose : prove that a strictly increasing calibrator h, identical for all cells,
          leaves the obstacle mask, the realized P_M and P_FA unchanged when the
          threshold is set by the rule of Eq. (2).
Input   : none (definitions and theorems only).
Output  : `rank_invariance` (Remark 1), `missProb_map`, `falseAlarm_map`,
          `rule_map` and `mask_iff` (Proposition 1), `orderStats_map`
          (candidates built from order statistics commute with h).
Run     : see formal/README.md (`formal/check.sh`).

Calibrators act on scores in ℝ; thresholds live in `WithBot ℝ` (⊥ = -∞) and a
calibrator acts on a threshold by `WithBot.map h`.
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule
import CmrFormal.PathCollision

open Finset Classical

set_option linter.deprecated false

namespace Cmr

/-! ### Remark 1 (rank invariance) -/

/-- **Remark 1.** For a continuous non-decreasing map `h` (strictly increasing is
a special case) and any threshold `γ` on the calibrated score, either there is a
logit threshold `γ'` with `γ ≤ h z ↔ γ' ≤ z` for all `z`, or every cell passes
the test, or no cell does (the three cases of the proof in the paper). -/
theorem rank_invariance {h : ℝ → ℝ} (hc : Continuous h) (hm : Monotone h) (γ : ℝ) :
    (∃ γ' : ℝ, ∀ z, γ ≤ h z ↔ γ' ≤ z) ∨ (∀ z, γ ≤ h z) ∨ (∀ z, ¬ γ ≤ h z) := by
  by_cases hne : ∃ z, γ ≤ h z
  · by_cases hall : ∀ z, γ ≤ h z
    · exact Or.inr (Or.inl hall)
    · left
      set S : Set ℝ := {z | γ ≤ h z} with hS
      have hclosed : IsClosed S := isClosed_Ici.preimage hc
      have hup : ∀ a b, a ∈ S → a ≤ b → b ∈ S := fun a b ha hab => le_trans ha (hm hab)
      have hbdd : BddBelow S := by
        by_contra hnb
        apply hall
        intro z
        rw [not_bddBelow_iff] at hnb
        obtain ⟨y, hy, hyz⟩ := hnb z
        exact hup y z hy hyz.le
      obtain ⟨z0, hz0⟩ := hne
      have hmem : sInf S ∈ S := hclosed.csInf_mem ⟨z0, hz0⟩ hbdd
      refine ⟨sInf S, fun z => ⟨fun hz => csInf_le hbdd hz, fun hz => hup _ _ hmem hz⟩⟩
  · exact Or.inr (Or.inr (by simpa using hne))

/-! ### Proposition 1 (calibration invariance) -/

section Invariance

variable {C ι : Type*} {h : ℝ → ℝ}

/-- A calibrator acts on a threshold (`⊥` is fixed). -/
def calT (h : ℝ → ℝ) : WithBot ℝ → WithBot ℝ := WithBot.map h

theorem lt_calT_iff (hs : StrictMono h) (a : ℝ) (γ : WithBot ℝ) :
    ((h a : ℝ) : WithBot ℝ) < calT h γ ↔ ((a : ℝ) : WithBot ℝ) < γ := by
  induction γ using WithBot.recBotCoe with
  | bot => simp [calT]
  | coe g => simp [calT, hs.lt_iff_lt]

theorem calT_le_iff (hs : StrictMono h) (a : ℝ) (γ : WithBot ℝ) :
    calT h γ ≤ ((h a : ℝ) : WithBot ℝ) ↔ γ ≤ ((a : ℝ) : WithBot ℝ) := by
  rw [← not_lt, ← not_lt, lt_calT_iff hs]

/-- The same increasing map on scores and thresholds does not change P_M. -/
theorem missProb_map (hs : StrictMono h) (O : Finset C) (s : C → ℝ) (γ : WithBot ℝ) :
    missProb O (h ∘ s) (calT h γ) = missProb O s γ := by
  unfold missProb
  simp only [Function.comp_apply, lt_calT_iff hs]

/-- ... nor P_FA. -/
theorem falseAlarm_map (hs : StrictMono h) (F : Finset C) (s : C → ℝ) (γ : WithBot ℝ) :
    falseAlarm F (h ∘ s) (calT h γ) = falseAlarm F s γ := by
  unfold falseAlarm
  simp only [Function.comp_apply, ← not_lt, lt_calT_iff hs, ← not_lt]

/-- Feasibility of Eq. (2) is preserved when scores and thresholds are mapped. -/
theorem feasible_map (hs : StrictMono h) (O : ι → Finset C) (s : ι → C → ℝ) (α : ℝ)
    (S : Finset ι) (γ : WithBot ℝ) :
    Feasible (fun i => missProb (O i) (h ∘ s i)) α S (calT h γ)
      ↔ Feasible (fun i => missProb (O i) (s i)) α S γ := by
  unfold Feasible
  simp only [missProb_map hs]

/-- **Proposition 1 (rule level).** If the candidate set of the calibrated scores
is the image of the candidate set of the raw scores, then the calibrated
threshold is the image of the raw one: `γ̂(h∘s) = h(γ̂(s))`. -/
theorem rule_map (hs : StrictMono h) (O : ι → Finset C) (s : ι → C → ℝ) (α : ℝ)
    (Γ : Finset (WithBot ℝ)) (S : Finset ι) :
    rule (Γ.image (calT h)) (fun i => missProb (O i) (h ∘ s i)) α S
      = calT h (rule Γ (fun i => missProb (O i) (s i)) α S) := by
  have hinj : Function.Injective (calT h) := by
    intro a b hab
    induction a using WithBot.recBotCoe <;> induction b using WithBot.recBotCoe <;>
      simp_all [calT, hs.injective.eq_iff]
  have hmono : Monotone (calT h) := by
    intro a b hab
    induction a using WithBot.recBotCoe <;> induction b using WithBot.recBotCoe <;>
      simp_all [calT, hs.le_iff_le]
  unfold rule
  have himg : (Γ.image (calT h)).filter (Feasible (fun i => missProb (O i) (h ∘ s i)) α S)
      = (Γ.filter (Feasible (fun i => missProb (O i) (s i)) α S)).image (calT h) := by
    ext x
    simp only [Finset.mem_filter, Finset.mem_image]
    constructor
    · rintro ⟨⟨g, hg, rfl⟩, hf⟩
      exact ⟨g, ⟨hg, (feasible_map hs O s α S g).1 hf⟩, rfl⟩
    · rintro ⟨g, ⟨hg, hf⟩, rfl⟩
      exact ⟨⟨g, hg, rfl⟩, (feasible_map hs O s α S g).2 hf⟩
  rw [himg, Finset.sup_image]
  exact (Finset.apply_sup_eq_sup_comp_of_linearOrder (calT h) hmono (by simp [calT])
    (s := Finset.filter (Feasible (fun i => missProb (O i) (s i)) α S) Γ) (f := id)).symm

/-- **Proposition 1 (mask level).** A cell is declared blocked by the calibrated
detector iff it is declared blocked by the raw detector. -/
theorem mask_iff (hs : StrictMono h) (a : ℝ) (γ : WithBot ℝ) :
    calT h γ ≤ ((h a : ℝ) : WithBot ℝ) ↔ γ ≤ ((a : ℝ) : WithBot ℝ) :=
  calT_le_iff hs a γ

/-- The `r`-th smallest element (rank counted from 0) of a list of scores, if any.
Candidate thresholds of the paper are order statistics of the pooled occupied
scores. -/
noncomputable def kth (l : List ℝ) (r : ℕ) : Option ℝ := (l.insertionSort (· ≤ ·))[r]?

/-- Order statistics commute with a strictly increasing map: the `r`-th smallest
calibrated score is `h` of the `r`-th smallest raw score. This is the step
`Γ(h∘s) = h(Γ(s))` of the proof of Proposition 1. -/
theorem kth_map (hs : StrictMono h) (l : List ℝ) (r : ℕ) :
    kth (l.map h) r = (kth l r).map h := by
  unfold kth
  rw [← List.map_insertionSort (· ≤ ·) (· ≤ ·) h l (fun a _ b _ => (hs.le_iff_le).symm)]
  simp [List.getElem?_map]

/-- `kth` as a threshold: a rank beyond the list gives `⊥` (= -∞). -/
noncomputable def kthT (l : List ℝ) (r : ℕ) : WithBot ℝ :=
  match kth l r with
  | none => ⊥
  | some a => (a : WithBot ℝ)

theorem kthT_map (hs : StrictMono h) (l : List ℝ) (r : ℕ) :
    kthT (l.map h) r = calT h (kthT l r) := by
  unfold kthT
  rw [kth_map hs]
  cases kth l r <;> simp [calT]

/-- The quantile grid of the paper: `⊥` (= -∞) and the order statistics of ranks
`R` of the pooled list `l` of occupied scores. -/
noncomputable def quantileGrid (R : Finset ℕ) (l : List ℝ) : Finset (WithBot ℝ) :=
  insert ⊥ (R.image (kthT l))

/-- The grid of the calibrated pooled scores is the image of the raw grid:
`Γ(h∘s) = h(Γ(s))`. -/
theorem quantileGrid_map (hs : StrictMono h) (R : Finset ℕ) (l : List ℝ) :
    quantileGrid R (l.map h) = (quantileGrid R l).image (calT h) := by
  unfold quantileGrid
  rw [Finset.image_insert, Finset.image_image]
  have hb : calT h (⊥ : WithBot ℝ) = ⊥ := by simp [calT]
  rw [hb]
  congr 1
  apply Finset.image_congr
  intro r _
  exact kthT_map hs l r

/-- **Proposition 1 for the quantile grid.** With candidates built as order
statistics of the pooled occupied scores, the threshold computed on the
calibrated scores is the calibrated raw threshold, `γ̂(h∘s) = h(γ̂(s))`; the
hypothesis `hpool` says that the pooled calibrated scores are `h` of the pooled
raw scores. -/
theorem rule_quantileGrid_map (hs : StrictMono h) (R : Finset ℕ) (l l' : List ℝ)
    (hpool : l' = l.map h) (O : ι → Finset C) (s : ι → C → ℝ) (α : ℝ) (S : Finset ι) :
    rule (quantileGrid R l') (fun i => missProb (O i) (h ∘ s i)) α S
      = calT h (rule (quantileGrid R l) (fun i => missProb (O i) (s i)) α S) := by
  rw [hpool, quantileGrid_map hs]
  exact rule_map hs O s α _ S

end Invariance

/-! ### Remark 1: the calibrated and the raw detector have the same DET curve -/

section DetCurve

variable {C : Type*} {h : ℝ → ℝ}

/-- The set of obstacle masks produced by sweeping the threshold. -/
def maskFamily (z : C → ℝ) : Set (Set C) := {M | ∃ γ : WithBot ℝ, M = mask z γ}

/-- **Remark 1, mask level.** For a continuous strictly increasing `h` and
finitely many cells, thresholding `h ∘ z` produces exactly the same masks as
thresholding `z`. -/
theorem maskFamily_comp [Finite C] (hc : Continuous h) (hs : StrictMono h) (z : C → ℝ) :
    maskFamily (h ∘ z) = maskFamily z := by
  ext M
  constructor
  · rintro ⟨γ, rfl⟩
    induction γ using WithBot.recBotCoe with
    | bot => exact ⟨⊥, by ext u; simp [mask]⟩
    | coe g =>
      rcases rank_invariance hc hs.monotone g with ⟨g', hg'⟩ | hall | hnone
      · exact ⟨(g' : WithBot ℝ), by ext u; simp [mask, hg']⟩
      · exact ⟨⊥, by ext u; simp [mask, hall]⟩
      · obtain ⟨B, hB⟩ := (Set.finite_range z).bddAbove
        refine ⟨((B + 1 : ℝ) : WithBot ℝ), ?_⟩
        ext u
        have h1 : z u ≤ B := hB ⟨u, rfl⟩
        simp only [mask, Set.mem_setOf_eq, Function.comp_apply, WithBot.coe_le_coe]
        constructor
        · intro hh; exact absurd hh (hnone _)
        · intro hh; linarith
  · rintro ⟨γ, rfl⟩
    refine ⟨calT h γ, ?_⟩
    ext u
    simp only [mask, Set.mem_setOf_eq, Function.comp_apply]
    exact (calT_le_iff hs (z u) γ).trans Iff.rfl |>.symm

/-- **Remark 1: same DET curve.** The set of operating points `(P_FA, P_M)`
reached by sweeping the threshold is the same for `h ∘ z` and for `z`. -/
theorem det_curve_eq [Finite C] (hc : Continuous h) (hs : StrictMono h) (O F : Finset C)
    (z : C → ℝ) :
    {pt : ℝ × ℝ | ∃ γ : WithBot ℝ, pt = (falseAlarm F (h ∘ z) γ, missProb O (h ∘ z) γ)}
      = {pt : ℝ × ℝ | ∃ γ : WithBot ℝ, pt = (falseAlarm F z γ, missProb O z γ)} := by
  have hfam := maskFamily_comp hc hs z
  ext pt
  constructor
  · rintro ⟨γ, rfl⟩
    have : mask (h ∘ z) γ ∈ maskFamily z := hfam ▸ ⟨γ, rfl⟩
    obtain ⟨γ', hγ'⟩ := this
    refine ⟨γ', ?_⟩
    -- the point of the calibrated detector at γ equals the raw point at γ'
    have e1 : falseAlarm F (h ∘ z) γ = falseAlarm F z γ' := by
      unfold falseAlarm
      have : ∀ u, γ ≤ ((h (z u) : ℝ) : WithBot ℝ) ↔ γ' ≤ ((z u : ℝ) : WithBot ℝ) := by
        intro u; simpa [mask] using Set.ext_iff.mp hγ' u
      simp only [Function.comp_apply, this]
    have e2 : missProb O (h ∘ z) γ = missProb O z γ' := by
      unfold missProb
      have : ∀ u, ((h (z u) : ℝ) : WithBot ℝ) < γ ↔ ((z u : ℝ) : WithBot ℝ) < γ' := by
        intro u; simpa [mask, not_le] using not_congr (Set.ext_iff.mp hγ' u)
      simp only [Function.comp_apply, this]
    rw [e1, e2]
  · rintro ⟨γ', rfl⟩
    refine ⟨calT h γ', ?_⟩
    rw [falseAlarm_map hs, missProb_map hs]

end DetCurve

end Cmr
