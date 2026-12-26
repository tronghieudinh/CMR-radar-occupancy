/-
Necessity of the hypotheses, and arithmetic checks of numbers quoted in the paper.

Purpose : show that the guarantee and the invariance fail when a hypothesis of
          the paper is dropped (so the machine-checked theorems are not
          vacuous), and verify the feasibility arithmetic quoted in the text.
Input   : none.
Output  : `plugin_violates_bound` (the "+1" margin is necessary),
          `nonstrict_changes_mask` (strictly increasing is necessary),
          `feasibility_numbers` (numbers of Sections IV-A and V-B).
Run     : see formal/README.md (`formal/check.sh`).
-/
import Mathlib
import CmrFormal.LossCurve
import CmrFormal.ThresholdRule
import CmrFormal.CalibrationInvariance

open Finset Classical

namespace Cmr

/-! ### The margin of Eq. (2) is necessary -/

/-- The plug-in rule: Eq. (2) without the margin term (the largest threshold at
which the labeled mean is at most `α`). -/
noncomputable def pluginRule {ι T : Type*} [LinearOrder T] [OrderBot T] (Γ : Finset T)
    (L : ι → T → ℝ) (α : ℝ) (S : Finset ι) : T :=
  (Γ.filter fun γ => ∑ i ∈ S, L i γ ≤ α * S.card).sup id

/-- Two units on thresholds `{⊥, ⊤}` (`Bool`): unit 0 never misses, unit 1 misses
at the upper threshold. -/
def twoUnits : Fin 2 → Bool → ℝ := ![fun _ => 0, fun t => if t then 1 else 0]

theorem twoUnits_isLossCurve (i : Fin 2) : IsLossCurve (twoUnits i) := by
  fin_cases i
  · exact ⟨fun _ _ _ => le_rfl, fun _ => le_rfl, fun _ => zero_le_one, rfl⟩
  · refine ⟨?_, ?_, ?_, ?_⟩
    · intro a b hab; cases a <;> cases b <;> first | exact absurd hab (by decide) | simp [twoUnits]
    · intro t; cases t <;> simp [twoUnits]
    · intro t; cases t <;> simp [twoUnits]
    · simp [twoUnits]

/-- With `α = 2/5` the leave-one-out losses of the plug-in rule sum to `1`, above
`α (n+1) = 4/5`: without the `+1` margin the guarantee fails, although both units
are valid loss curves. Theorem `leave_one_out_bound` shows that the rule of the
paper satisfies the bound on every such input. -/
theorem plugin_violates_bound :
    (2 / 5 : ℝ) * (1 + 1) <
      ∑ j : Fin 2, twoUnits j (pluginRule (Finset.univ : Finset Bool) twoUnits (2 / 5)
        (Finset.univ.erase j)) := by
  have e0 : (Finset.univ : Finset (Fin 2)).erase 0 = {1} := by decide
  have e1 : (Finset.univ : Finset (Fin 2)).erase 1 = {0} := by decide
  have r0 : pluginRule (Finset.univ : Finset Bool) twoUnits (2 / 5) {1} = false := by
    unfold pluginRule
    have : (Finset.univ : Finset Bool).filter (fun γ => ∑ i ∈ ({1} : Finset (Fin 2)), twoUnits i γ
        ≤ (2 / 5 : ℝ) * (({1} : Finset (Fin 2)).card : ℝ)) = {false} := by
      ext γ; cases γ <;> simp [twoUnits] <;> norm_num
    rw [this]; rfl
  have r1 : pluginRule (Finset.univ : Finset Bool) twoUnits (2 / 5) {0} = true := by
    unfold pluginRule
    have : (Finset.univ : Finset Bool).filter (fun γ => ∑ i ∈ ({0} : Finset (Fin 2)), twoUnits i γ
        ≤ (2 / 5 : ℝ) * (({0} : Finset (Fin 2)).card : ℝ)) = {false, true} := by
      ext γ; cases γ <;> simp [twoUnits] <;> norm_num
    rw [this]; rfl
  rw [Fin.sum_univ_two, e0, e1, r0, r1]
  simp [twoUnits]; norm_num

/-! ### "Strictly" increasing is necessary -/

/-- A constant (non-strict) calibrator makes a cell with score `0.2` pass a test
whose raw threshold is `0.5`: the masks differ. -/
theorem nonstrict_changes_mask :
    ∃ h : ℝ → ℝ, Monotone h ∧ ∃ (a g : ℝ),
      ¬ (h g ≤ h a ↔ g ≤ a) := by
  refine ⟨fun _ => 0, fun _ _ _ => le_rfl, 1 / 5, 1 / 2, ?_⟩
  norm_num

/-! ### Feasibility arithmetic quoted in the paper -/

/-- Numbers of the paper. RADIal: `α = 20.20e-3`; with `n` recordings the
block-level rule is feasible iff `1/(n+1) ≤ α`, i.e. from `n = 49`. Section V-B says it
needs about `50` recordings and that a half (`8`) is too few; Boreas has `52` blocks and
`α = 0.083`; the entropy rule has groups of `266` frames. -/
theorem feasibility_numbers :
    ¬ (1 / (8 + 1 : ℝ) ≤ 0.0202) ∧ ¬ (1 / (48 + 1 : ℝ) ≤ 0.0202) ∧
    (1 / (49 + 1 : ℝ) ≤ 0.0202) ∧
    (1 / (52 + 1 : ℝ) ≤ 0.083) ∧ (1 / (266 + 1 : ℝ) ≤ 0.0202) := by
  refine ⟨?_, ?_, ?_, ?_, ?_⟩ <;> norm_num

/-! ### Clipping the queue breaks the delayed-feedback guarantee (Theorem 3) -/

/-- Clip to `[0,1]`: the queue of the *clipped* ACI of the baselines. -/
def clampQ (x : ℚ) : ℚ := max 0 (min 1 x)

/-- One step of the clipped delayed ACI with `η = 9/10`, `α = 1/4`, `Δ = 3`, loss
`e = clamp(q)` (a loss that is `0` at `q ≤ 0` and `1` at `q ≥ 1`). The state is
`(t, q_t, e_{t-3}, e_{t-2}, e_{t-1}, S)`, where `S` is the sum of the losses of the
frames whose feedback has arrived. Before step `Δ` the placeholder history `α` gives a
zero increment (no feedback yet). -/
def clipStep : ℕ × ℚ × ℚ × ℚ × ℚ × ℚ → ℕ × ℚ × ℚ × ℚ × ℚ × ℚ
  | (t, q, a, b, c, S) =>
    (t + 1, clampQ (q + 9 / 10 * (1 / 4 - a)), b, c, clampQ q, if 3 ≤ t then S + a else S)

/-- **The clipped dynamics violates the bound of Theorem 3.** After `T = 38` steps the
`N = 35` fed-back frames have total loss `13.053`, above
`α N + 1/η + (Δ+1)(1−α) = 12.861`, which the unclipped dynamics always respects
(`delayed_aci_bound`). -/
theorem clipped_aci_violates_bound :
    (1 / 4 : ℚ) * 35 + 1 / (9 / 10) + 4 * (1 - 1 / 4)
      < ((clipStep^[38]) (0, 1 / 2, 1 / 4, 1 / 4, 1 / 4, 0)).2.2.2.2.2 := by
  decide +kernel

/-- The two-line counterexample of the paper (`α = 0.02`, `η = 0.05`, `Δ = 0`, hard
frames with loss `0` at `-∞` and `1` at every finite threshold, `q_1 = 0`): the clipped
queue cycles `0, 0.001, 0, 0.001, …`. Step on `(q, S)`, `S` the sum of the losses. -/
def clipStep2 : ℚ × ℚ → ℚ × ℚ
  | (q, S) => (clampQ (q + 1 / 20 * (1 / 50 - (if q ≤ 0 then 0 else 1))),
               S + (if q ≤ 0 then 0 else 1))

/-- After `50` frames the clipped tracker has total loss `25` (average `0.5`), above
`α N + 1/η + (Δ+1)(1−α) = 1 + 20 + 0.98`, which the unclipped one respects. -/
theorem clipped_two_frame_cycle :
    (1 / 50 : ℚ) * 50 + 1 / (1 / 20) + 1 * (1 - 1 / 50) < ((clipStep2^[50]) (0, 0)).2 := by
  decide +kernel

end Cmr
