/-
Unclipped delayed counterfactual ACI (Theorem 3 of the paper).

Purpose : prove, for arbitrary (adversarial) losses, that the virtual-queue update
              q_{t+1} = q_t + η (α − e_{t−Δ})        (feedback delayed by Δ frames,
          frames failing the sensor-health gate are skipped)
          keeps the average loss of the clean, already fed-back frames at most
              α + 1/(η N) + (Δ+1)(1−α)/N ,
          provided q is NOT clipped and q_0 ∈ [0,1].
Input   : none (definitions and theorems only).
Output  : `queue_lower_bound`, `queue_upper_bound`, `delayed_aci_bound`,
          `delayed_aci_lower`, `delayed_aci_bound_out`.
Run     : see formal/README.md (`formal/check.sh`).

Conventions: frames are numbered from 0; the feedback of frame s is applied at step
t = s + Δ (it produces q_{t+1}); `clean s` is the sensor-health gate. `e s` is the
loss of the internal threshold of the branch at frame s. The only property of the
losses used is `e s = 0` when the threshold is -∞ (q_s ≤ 0) and `0 ≤ e s ≤ 1`.
Here U_T is the set of clean frames whose feedback has arrived by step T, i.e. clean
frames s < T − Δ. The paper "flushes" the pending feedback up to step T + Δ, which
amounts to applying the theorem at horizon T + Δ: its U covers all clean frames s < T.
-/
import Mathlib

open Finset Classical

set_option linter.deprecated false

namespace Cmr

section Aci

variable {η α : ℝ} {Δ : ℕ} {q e : ℕ → ℝ} {clean : ℕ → Prop}

/-- Increment applied at step `t`: the delayed counterfactual feedback of frame
`t − Δ` if it exists and passed the gate, otherwise nothing. -/
noncomputable def incr (α : ℝ) (Δ : ℕ) (e : ℕ → ℝ) (clean : ℕ → Prop) (t : ℕ) : ℝ := if Δ ≤ t ∧ clean (t - Δ) then α - e (t - Δ) else 0

/-- Telescoping of the queue between two steps. -/
theorem queue_sum (hq : ∀ t, q (t + 1) = q t + η * incr α Δ e clean t) :
    ∀ a b, a ≤ b → q b = q a + η * ∑ t ∈ Finset.Ico a b, incr α Δ e clean t := by
  intro a b hab
  induction b, hab using Nat.le_induction with
  | base => simp
  | succ b hb ih => rw [hq, ih, Finset.sum_Ico_succ_top hb]; ring

/-- Re-indexing of the increments by frame: the sum over steps `t < T` is the sum
over clean frames `s < T − Δ` of `α − e s`. -/
theorem incr_sum (α : ℝ) (Δ : ℕ) (e : ℕ → ℝ) (clean : ℕ → Prop) (T : ℕ) :
    ∑ t ∈ Finset.range T, incr α Δ e clean t
      = ∑ s ∈ (Finset.range (T - Δ)).filter clean, (α - e s) := by
  rw [Finset.sum_filter]
  induction T with
  | zero => simp
  | succ T ih =>
    rw [Finset.sum_range_succ, ih]
    by_cases h : Δ ≤ T
    · have : T + 1 - Δ = (T - Δ) + 1 := by omega
      rw [this, Finset.sum_range_succ]
      unfold incr
      by_cases hc : clean (T - Δ) <;> simp [h, hc]
    · have h1 : T + 1 - Δ = 0 := by omega
      have h2 : T - Δ = 0 := by omega
      rw [h1, h2]
      unfold incr
      simp [h]


/-- **No overshoot below `−η(1−α)(Δ+1)`.** Without clipping, delayed feedback can push
the queue below `0`, but never below `−η(1−α)(Δ+1)`: once `q ≤ 0` the loss is `0`, so
only the at most `Δ+1` feedbacks of frames that arrived before the queue crossed `0`
can still decrease it. -/
theorem queue_lower_bound (hη : 0 < η) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq : ∀ t, q (t + 1) = q t + η * incr α Δ e clean t)
    (he1 : ∀ s, e s ≤ 1) (he0 : ∀ s, q s ≤ 0 → e s = 0) (hq0 : 0 ≤ q 0) :
    ∀ t, -(η * (1 - α) * (Δ + 1)) ≤ q t := by
  intro t
  -- t0: the last step ≤ t at which the queue is positive (or 0)
  obtain ⟨t0, ht0t, hq0', hneg⟩ : ∃ t0, t0 ≤ t ∧ 0 ≤ q t0 ∧ ∀ s, t0 < s → s ≤ t → q s ≤ 0 := by
    by_cases h : ∃ s, s ≤ t ∧ 0 < q s
    · obtain ⟨s, hs, hpos⟩ := h
      have hspec := Nat.findGreatest_spec (P := fun s => 0 < q s) hs hpos
      refine ⟨Nat.findGreatest (fun s => 0 < q s) t, Nat.findGreatest_le t, hspec.le, ?_⟩
      intro s h1 h2
      exact not_lt.mp (Nat.findGreatest_is_greatest h1 h2)
    · push Not at h
      exact ⟨0, Nat.zero_le _, hq0, fun s _ h2 => h s h2⟩
  have hsum := queue_sum hq t0 t ht0t
  -- every increment after the crossing is non-negative; the first Δ+1 are bounded below
  have hterm : ∀ τ ∈ Finset.Ico t0 t,
      -(1 - α) * (if τ < t0 + Δ + 1 then (1 : ℝ) else 0) ≤ incr α Δ e clean τ := by
    intro τ hτ
    rw [Finset.mem_Ico] at hτ
    unfold incr
    by_cases hu : Δ ≤ τ ∧ clean (τ - Δ)
    · rw [if_pos hu]
      by_cases hlt : τ < t0 + Δ + 1
      · rw [if_pos hlt]; have := he1 (τ - Δ); linarith
      · rw [if_neg hlt]
        have hs : t0 < τ - Δ := by omega
        have := he0 (τ - Δ) (hneg _ hs (by omega))
        rw [this]; linarith
    · rw [if_neg hu]
      by_cases hlt : τ < t0 + Δ + 1
      · rw [if_pos hlt]; linarith
      · rw [if_neg hlt]; linarith
  have hlow : -(1 - α) * ((Finset.Ico t0 t).filter (fun τ => τ < t0 + Δ + 1)).card
      ≤ ∑ τ ∈ Finset.Ico t0 t, incr α Δ e clean τ := by
    calc -(1 - α) * ((Finset.Ico t0 t).filter (fun τ => τ < t0 + Δ + 1)).card
        = ∑ τ ∈ Finset.Ico t0 t, -(1 - α) * (if τ < t0 + Δ + 1 then (1 : ℝ) else 0) := by
          rw [← Finset.mul_sum, Finset.sum_boole]
      _ ≤ _ := Finset.sum_le_sum hterm
  have hcard : (((Finset.Ico t0 t).filter (fun τ => τ < t0 + Δ + 1)).card : ℝ) ≤ Δ + 1 := by
    have : ((Finset.Ico t0 t).filter (fun τ => τ < t0 + Δ + 1)).card ≤ Δ + 1 := by
      calc _ ≤ (Finset.Ico t0 (t0 + Δ + 1)).card :=
            Finset.card_le_card (fun x hx => by
              simp only [Finset.mem_filter, Finset.mem_Ico] at hx ⊢; omega)
        _ = Δ + 1 := by rw [Nat.card_Ico]; omega
    exact_mod_cast this
  have h1 : 0 ≤ 1 - α := by linarith
  have h2 : -(1 - α) * (Δ + 1) ≤ -(1 - α) * ((Finset.Ico t0 t).filter (fun τ => τ < t0 + Δ + 1)).card := by
    nlinarith
  rw [hsum]
  nlinarith [mul_le_mul_of_nonneg_left (h2.trans hlow) hη.le]

/-- **Theorem 3 (unclipped delayed counterfactual ACI).** For any losses, any shift,
`q_0 ∈ [0,1]` and no clipping: over the clean frames whose feedback has arrived by
step `T`, with `N = |U_T|`,
`Σ_{s∈U_T} e_s ≤ α N + 1/η + (Δ+1)(1−α)`, i.e. the average is at most
`α + 1/(η N) + (Δ+1)(1−α)/N`. -/
theorem delayed_aci_bound (hη : 0 < η) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq : ∀ t, q (t + 1) = q t + η * incr α Δ e clean t)
    (he1 : ∀ s, e s ≤ 1) (he0 : ∀ s, q s ≤ 0 → e s = 0) (hq0 : 0 ≤ q 0) (hq1 : q 0 ≤ 1)
    (T : ℕ) :
    ∑ s ∈ (Finset.range (T - Δ)).filter clean, e s
      ≤ α * ((Finset.range (T - Δ)).filter clean).card + 1 / η + (Δ + 1) * (1 - α) := by
  have hT := queue_sum hq 0 T (Nat.zero_le _)
  rw [← Finset.range_eq_Ico, incr_sum α Δ e clean T] at hT
  have hlow := queue_lower_bound hη hα0 hα1 hq he1 he0 hq0 T
  set U := (Finset.range (T - Δ)).filter clean
  have hsum : ∑ s ∈ U, (α - e s) = α * U.card - ∑ s ∈ U, e s := by
    rw [Finset.sum_sub_distrib]; simp; ring
  rw [hsum] at hT
  -- η (α N − Σ e) = q_T − q_0 ≥ −η(1−α)(Δ+1) − 1
  have key : η * (∑ s ∈ U, e s) ≤ η * (α * U.card) + 1 + η * ((Δ + 1) * (1 - α)) := by
    nlinarith
  have : ∑ s ∈ U, e s ≤ α * U.card + 1 / η + (Δ + 1) * (1 - α) := by
    have h := (mul_le_mul_iff_of_pos_left hη).mp
      (show η * (∑ s ∈ U, e s) ≤ η * (α * U.card + 1 / η + (Δ + 1) * (1 - α)) by
        rw [mul_add, mul_add, mul_one_div_cancel hη.ne']; nlinarith)
    exact h
  exact this

/-- **Simultaneous guarantee for the output threshold.** If the output threshold of a
branch is never above its internal one (the joint threshold is a minimum; the fallback
is lower), then, losses being non-decreasing in the threshold, the output losses obey
the same bound. -/
theorem delayed_aci_bound_out {eOut : ℕ → ℝ} (hle : ∀ s, eOut s ≤ e s) (hη : 0 < η)
    (hα0 : 0 ≤ α) (hα1 : α ≤ 1) (hq : ∀ t, q (t + 1) = q t + η * incr α Δ e clean t)
    (he1 : ∀ s, e s ≤ 1) (he0 : ∀ s, q s ≤ 0 → e s = 0) (hq0 : 0 ≤ q 0) (hq1 : q 0 ≤ 1)
    (T : ℕ) :
    ∑ s ∈ (Finset.range (T - Δ)).filter clean, eOut s
      ≤ α * ((Finset.range (T - Δ)).filter clean).card + 1 / η + (Δ + 1) * (1 - α) :=
  (Finset.sum_le_sum fun s _ => hle s).trans (delayed_aci_bound hη hα0 hα1 hq he1 he0 hq0 hq1 T)

/-- **Upper bound of the queue** (needs `L(+∞) = 1`, i.e. `e s = 1` for a clean frame whose
queue is at least `1`): `q_t ≤ 1 + η α (Δ+1)`. The overshoot above `1` comes only from the
at most `Δ+1` feedbacks of frames that arrived before the queue crossed `1`. -/
theorem queue_upper_bound (hη : 0 < η) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq : ∀ t, q (t + 1) = q t + η * incr α Δ e clean t)
    (he0 : ∀ s, 0 ≤ e s) (he1 : ∀ s, clean s → 1 ≤ q s → e s = 1) (hq1 : q 0 ≤ 1) :
    ∀ t, q t ≤ 1 + η * α * (Δ + 1) := by
  intro t
  have hP0 : (fun s => q s ≤ 1) 0 := hq1
  have hspec := Nat.findGreatest_spec (P := fun s => q s ≤ 1) (Nat.zero_le t) hP0
  set t0 := Nat.findGreatest (fun s => q s ≤ 1) t with ht0
  have ht0t : t0 ≤ t := Nat.findGreatest_le t
  have hbig : ∀ s, t0 < s → s ≤ t → 1 < q s := fun s h1 h2 =>
    not_le.mp (Nat.findGreatest_is_greatest h1 h2)
  have hsum := queue_sum hq t0 t ht0t
  have hterm : ∀ τ ∈ Finset.Ico t0 t,
      incr α Δ e clean τ ≤ α * (if τ < t0 + Δ + 1 then (1 : ℝ) else 0) := by
    intro τ hτ
    rw [Finset.mem_Ico] at hτ
    unfold incr
    by_cases hu : Δ ≤ τ ∧ clean (τ - Δ)
    · rw [if_pos hu]
      by_cases hlt : τ < t0 + Δ + 1
      · rw [if_pos hlt]; have := he0 (τ - Δ); linarith
      · rw [if_neg hlt]
        have hs : t0 < τ - Δ := by omega
        have := he1 (τ - Δ) hu.2 (hbig _ hs (by omega)).le
        rw [this]; linarith
    · rw [if_neg hu]
      split_ifs <;> linarith
  have hup : ∑ τ ∈ Finset.Ico t0 t, incr α Δ e clean τ
      ≤ α * (((Finset.Ico t0 t).filter (fun τ => τ < t0 + Δ + 1)).card : ℝ) := by
    calc _ ≤ ∑ τ ∈ Finset.Ico t0 t, α * (if τ < t0 + Δ + 1 then (1 : ℝ) else 0) :=
          Finset.sum_le_sum hterm
      _ = α * (((Finset.Ico t0 t).filter (fun τ => τ < t0 + Δ + 1)).card : ℝ) := by
          rw [← Finset.mul_sum, Finset.sum_boole]
  have hcard : (((Finset.Ico t0 t).filter (fun τ => τ < t0 + Δ + 1)).card : ℝ) ≤ Δ + 1 := by
    have : ((Finset.Ico t0 t).filter (fun τ => τ < t0 + Δ + 1)).card ≤ Δ + 1 := by
      calc _ ≤ (Finset.Ico t0 (t0 + Δ + 1)).card :=
            Finset.card_le_card (fun x hx => by
              simp only [Finset.mem_filter, Finset.mem_Ico] at hx ⊢; omega)
        _ = Δ + 1 := by rw [Nat.card_Ico]; omega
    exact_mod_cast this
  rw [hsum]
  have h1 : α * (((Finset.Ico t0 t).filter (fun τ => τ < t0 + Δ + 1)).card : ℝ) ≤ α * (Δ + 1) :=
    mul_le_mul_of_nonneg_left hcard hα0
  nlinarith [mul_le_mul_of_nonneg_left (hup.trans h1) hη.le, hspec]

/-- **Lower side of Theorem 3.** Over the same clean frames,
`Σ e_s ≥ α N − 1/η − (Δ+1) α`, i.e. the average is at least `α − (1+(Δ+1)ηα)/(ηN)`:
the tracker is not over-conservative either. -/
theorem delayed_aci_lower (hη : 0 < η) (hα0 : 0 ≤ α) (hα1 : α ≤ 1)
    (hq : ∀ t, q (t + 1) = q t + η * incr α Δ e clean t)
    (he0 : ∀ s, 0 ≤ e s) (he1 : ∀ s, clean s → 1 ≤ q s → e s = 1)
    (hq0 : 0 ≤ q 0) (hq1 : q 0 ≤ 1) (T : ℕ) :
    α * ((Finset.range (T - Δ)).filter clean).card - 1 / η - (Δ + 1) * α
      ≤ ∑ s ∈ (Finset.range (T - Δ)).filter clean, e s := by
  have hT := queue_sum hq 0 T (Nat.zero_le _)
  rw [← Finset.range_eq_Ico, incr_sum α Δ e clean T] at hT
  have hup := queue_upper_bound hη hα0 hα1 hq he0 he1 hq1 T
  set U := (Finset.range (T - Δ)).filter clean
  have hsum : ∑ s ∈ U, (α - e s) = α * U.card - ∑ s ∈ U, e s := by
    rw [Finset.sum_sub_distrib]; simp; ring
  rw [hsum] at hT
  have key : η * (α * U.card - ∑ s ∈ U, e s) ≤ 1 + η * α * (Δ + 1) := by nlinarith
  have h2 : α * U.card - ∑ s ∈ U, e s ≤ 1 / η + α * (Δ + 1) := by
    have := (mul_le_mul_iff_of_pos_left hη).mp
      (show η * (α * U.card - ∑ s ∈ U, e s) ≤ η * (1 / η + α * (Δ + 1)) by
        rw [mul_add, mul_one_div_cancel hη.ne']; nlinarith)
    exact this
  linarith

end Aci

end Cmr
