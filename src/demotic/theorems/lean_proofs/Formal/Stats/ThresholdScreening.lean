import Formal.Stats.Divergence
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Convex.Jensen

/-!
# Adaptive Threshold Screening and Cohort Classification Complexity

Lean formalization of `results/cohort-classification-cost/PROOF.md` (finite outcome spaces):

1. **Adaptive KL decomposition and transportation lemma** (Kaufmann–Cappé–Garivier 2016) for
   finite-horizon adaptive protocols `AdaptiveProtocol K Ω T`.
2. **Single-arm lower bound**: a valid protocol that errs with probability at most `δ` under `ν`
   and at most `δ` under `ν'` (differing only on arm `i`) has `E_ν[N_i] · KL(ν_i ‖ ν'_i) ≥
   symKL(δ)`.
3. **Product-separable cost bound**: `symKL` is strictly convex and antitone on `(0, 1/2]`;
   `symKL_sum_lower_of_prod_error` is the Jensen step (conditional on its per-arm and FWER
   hypotheses); `product_separable_cost_lower` derives those hypotheses from a family of
   single-arm protocols, with independence across arms taken as the modelling assumption that
   the joint correct-decision probability is the product of the per-arm ones.
4. **Union bound and comparison**: `union_bound_equal_allocation` is conditional on a per-arm
   tail bound (the sub-Gaussian tail is an assumption, not derived here); `symKL_star_lt_log_ratio`
   compares `ε*(N, δ)` with `δ/N` and `symKL(ε*)` with `ln(N/δ)`. No matching-constant claim is
   made.
-/

open scoped BigOperators

namespace Solved.Stats.Screening

/-! ### Part 1: Adaptive Sequential Protocols and the Transportation Lemma -/

/-- A finite-horizon adaptive sequential screening protocol over `K` arms with finite outcome
space `Ω`. At each step, depending on the entire realized history, the protocol either stops
early and outputs a randomized decision probability `d ∈ [0, 1]`, or selects an arm `a : Fin K`
to sample next and branches on the observed outcome `ω : Ω`. -/
inductive AdaptiveProtocol (K : ℕ) (Ω : Type*) : ℕ → Type _
  | stop (decision : ℝ) : AdaptiveProtocol K Ω 0
  | stopEarly {T : ℕ} (decision : ℝ) : AdaptiveProtocol K Ω (T + 1)
  | step {T : ℕ} (arm : Fin K) (next : Ω → AdaptiveProtocol K Ω T) :
      AdaptiveProtocol K Ω (T + 1)

/-- Validity: every terminal decision probability lies in `[0, 1]`. -/
def ValidProtocol {K : ℕ} {Ω : Type*} : {T : ℕ} → AdaptiveProtocol K Ω T → Prop
  | _, .stop d => 0 ≤ d ∧ d ≤ 1
  | _, .stopEarly d => 0 ≤ d ∧ d ≤ 1
  | _, .step _ next => ∀ ω, ValidProtocol (next ω)

/-- Expected number of pulls of arm `a` under environment `ν : Fin K → Ω → ℝ`. -/
noncomputable def expectedPulls {K : ℕ} {Ω : Type*} [Fintype Ω] :
    {T : ℕ} → AdaptiveProtocol K Ω T → (Fin K → Ω → ℝ) → Fin K → ℝ
  | _, .stop _, _, _ => 0
  | _, .stopEarly _, _, _ => 0
  | _, .step arm next, ν, a =>
      (if a = arm then (1 : ℝ) else 0) + ∑ ω, ν arm ω * expectedPulls (next ω) ν a

/-- Expected terminal decision probability under environment `ν`. -/
noncomputable def expectedDecision {K : ℕ} {Ω : Type*} [Fintype Ω] :
    {T : ℕ} → AdaptiveProtocol K Ω T → (Fin K → Ω → ℝ) → ℝ
  | _, .stop d, _ => d
  | _, .stopEarly d, _ => d
  | _, .step arm next, ν => ∑ ω, ν arm ω * expectedDecision (next ω) ν

/-- Full trajectory KL divergence between environments `ν` and `ν'` under adaptive protocol `π`. -/
noncomputable def protocolKL {K : ℕ} {Ω : Type*} [Fintype Ω] :
    {T : ℕ} → AdaptiveProtocol K Ω T → (Fin K → Ω → ℝ) → (Fin K → Ω → ℝ) → ℝ
  | _, .stop _, _, _ => 0
  | _, .stopEarly _, _, _ => 0
  | _, .step arm next, ν, ν' =>
      finKL (ν arm) (ν' arm) + ∑ ω, ν arm ω * protocolKL (next ω) ν ν'

lemma expectedPulls_nonneg {K : ℕ} {Ω : Type*} [Fintype Ω] {T : ℕ}
    (π : AdaptiveProtocol K Ω T) {ν : Fin K → Ω → ℝ} (hnn : ∀ a ω, 0 ≤ ν a ω) (a : Fin K) :
    0 ≤ expectedPulls π ν a := by
  induction π with
  | stop _ => simp [expectedPulls]
  | stopEarly _ => simp [expectedPulls]
  | step arm next ih =>
    simp only [expectedPulls]
    refine add_nonneg (by split_ifs <;> norm_num) ?_
    exact Finset.sum_nonneg fun ω _ => mul_nonneg (hnn arm ω) (ih ω)

lemma expectedDecision_bounds {K : ℕ} {Ω : Type*} [Fintype Ω] {T : ℕ}
    (π : AdaptiveProtocol K Ω T) (hvalid : ValidProtocol π)
    {ν : Fin K → Ω → ℝ} (hnn : ∀ a ω, 0 ≤ ν a ω) (hsum : ∀ a, ∑ ω, ν a ω = 1) :
    0 ≤ expectedDecision π ν ∧ expectedDecision π ν ≤ 1 := by
  induction π with
  | stop d => exact hvalid
  | stopEarly d => exact hvalid
  | step arm next ih =>
    simp only [expectedDecision]
    constructor
    · exact Finset.sum_nonneg fun ω _ =>
        mul_nonneg (hnn arm ω) (ih ω (hvalid ω)).1
    · calc
        ∑ ω, ν arm ω * expectedDecision (next ω) ν
            ≤ ∑ ω, ν arm ω * 1 := Finset.sum_le_sum fun ω _ =>
              mul_le_mul_of_nonneg_left (ih ω (hvalid ω)).2 (hnn arm ω)
        _ = 1 := by simp [hsum arm]

/-- If `expectedDecision π ν' = 0` under a strictly positive environment `ν'`, then every
reachable leaf has decision `0`, so `expectedDecision π ν = 0` under any environment `ν`. -/
lemma expectedDecision_eq_zero_of_pos {K : ℕ} {Ω : Type*} [Fintype Ω] {T : ℕ}
    (π : AdaptiveProtocol K Ω T) (hvalid : ValidProtocol π)
    {ν ν' : Fin K → Ω → ℝ}
    (hpos' : ∀ a ω, 0 < ν' a ω) (hsum' : ∀ a, ∑ ω, ν' a ω = 1)
    (h0 : expectedDecision π ν' = 0) :
    expectedDecision π ν = 0 := by
  induction π with
  | stop d => exact h0
  | stopEarly d => exact h0
  | step arm next ih =>
    simp only [expectedDecision] at h0 ⊢
    have hterm0 : ∀ ω, ν' arm ω * expectedDecision (next ω) ν' = 0 := by
      have hnn' : ∀ ω ∈ Finset.univ, 0 ≤ ν' arm ω * expectedDecision (next ω) ν' := fun ω _ =>
        mul_nonneg (le_of_lt (hpos' arm ω))
          (expectedDecision_bounds (next ω) (hvalid ω) (fun a x => le_of_lt (hpos' a x)) hsum').1
      exact fun ω => (Finset.sum_eq_zero_iff_of_nonneg hnn').mp h0 ω (Finset.mem_univ ω)
    refine Finset.sum_eq_zero fun ω _ => ?_
    have hd0 : expectedDecision (next ω) ν' = 0 := by
      rcases mul_eq_zero.mp (hterm0 ω) with h | h
      · exact absurd h (ne_of_gt (hpos' arm ω))
      · exact h
    rw [ih ω (hvalid ω) hd0, mul_zero]

/-- Symmetric boundary lemma: if `expectedDecision π ν' = 1` under strictly positive `ν'`,
then `expectedDecision π ν = 1` under any environment `ν`. -/
lemma expectedDecision_eq_one_of_pos {K : ℕ} {Ω : Type*} [Fintype Ω] {T : ℕ}
    (π : AdaptiveProtocol K Ω T) (hvalid : ValidProtocol π)
    {ν ν' : Fin K → Ω → ℝ} (hsum : ∀ a, ∑ ω, ν a ω = 1)
    (hpos' : ∀ a ω, 0 < ν' a ω) (hsum' : ∀ a, ∑ ω, ν' a ω = 1)
    (h1 : expectedDecision π ν' = 1) :
    expectedDecision π ν = 1 := by
  induction π with
  | stop d => exact h1
  | stopEarly d => exact h1
  | step arm next ih =>
    simp only [expectedDecision] at h1 ⊢
    have hsub0 : ∑ ω, ν' arm ω * (1 - expectedDecision (next ω) ν') = 0 := by
      have : ∑ ω, ν' arm ω * (1 - expectedDecision (next ω) ν')
          = ∑ ω, ν' arm ω - ∑ ω, ν' arm ω * expectedDecision (next ω) ν' := by
        rw [← Finset.sum_sub_distrib]; congr 1; ext ω; ring
      rw [this, hsum' arm, h1, sub_self]
    have hterm0 : ∀ ω, ν' arm ω * (1 - expectedDecision (next ω) ν') = 0 := by
      have hnn' : ∀ ω ∈ Finset.univ, 0 ≤ ν' arm ω * (1 - expectedDecision (next ω) ν') := fun ω _ =>
        mul_nonneg (le_of_lt (hpos' arm ω))
          (sub_nonneg.mpr (expectedDecision_bounds (next ω) (hvalid ω)
            (fun a x => le_of_lt (hpos' a x)) hsum').2)
      exact fun ω => (Finset.sum_eq_zero_iff_of_nonneg hnn').mp hsub0 ω (Finset.mem_univ ω)
    have hall1 : ∀ ω, expectedDecision (next ω) ν = 1 := fun ω => by
      have hd1 : expectedDecision (next ω) ν' = 1 := by
        rcases mul_eq_zero.mp (hterm0 ω) with h | h
        · exact absurd h (ne_of_gt (hpos' arm ω))
        · linarith
      exact ih ω (hvalid ω) hd1
    simp_rw [hall1, mul_one, hsum arm]

/-- **Theorem 1a (Adaptive KL Decomposition)**: For every finite-horizon adaptive protocol `π`,
the trajectory KL divergence decomposes exactly as the sum over arms of expected pulls times
per-arm KL divergence. -/
theorem protocolKL_eq_sum_expectedPulls {K : ℕ} {Ω : Type*} [Fintype Ω] {T : ℕ}
    (π : AdaptiveProtocol K Ω T) (ν ν' : Fin K → Ω → ℝ) :
    protocolKL π ν ν' = ∑ a : Fin K, expectedPulls π ν a * finKL (ν a) (ν' a) := by
  induction π with
  | stop _ => simp [protocolKL, expectedPulls]
  | stopEarly _ => simp [protocolKL, expectedPulls]
  | step arm next ih =>
    simp only [protocolKL, expectedPulls]
    simp_rw [ih, Finset.mul_sum]
    rw [Finset.sum_comm]
    have hind : ∑ a : Fin K, (if a = arm then (1 : ℝ) else 0) * finKL (ν a) (ν' a)
        = finKL (ν arm) (ν' arm) := by
      simp
    calc
      finKL (ν arm) (ν' arm) + ∑ a : Fin K, ∑ ω, ν arm ω * (expectedPulls (next ω) ν a * finKL (ν a) (ν' a))
          = ∑ a : Fin K, (if a = arm then (1 : ℝ) else 0) * finKL (ν a) (ν' a)
            + ∑ a : Fin K, (∑ ω, ν arm ω * expectedPulls (next ω) ν a) * finKL (ν a) (ν' a) := by
              rw [hind]
              congr 1
              refine Finset.sum_congr rfl fun a _ => ?_
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl fun ω _ => by ring
      _ = ∑ a : Fin K, ((if a = arm then (1 : ℝ) else 0) + ∑ ω, ν arm ω * expectedPulls (next ω) ν a)
            * finKL (ν a) (ν' a) := by
              rw [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun a _ => by ring

/-- **Theorem 1b (Kaufmann–Cappé–Garivier Adaptive Transportation Lemma)**: For every valid
finite-horizon adaptive protocol `π` and strictly positive alternative `ν'`,
`kl(E_ν[dec] ‖ E_{ν'}[dec]) ≤ ∑_a E_ν[N_a] · KL(ν_a ‖ ν'_a)`. -/
theorem adaptive_transportation_lemma {K : ℕ} {Ω : Type*} [Fintype Ω] {T : ℕ}
    (π : AdaptiveProtocol K Ω T) (hvalid : ValidProtocol π)
    {ν ν' : Fin K → Ω → ℝ}
    (hnn : ∀ a ω, 0 ≤ ν a ω) (hsum : ∀ a, ∑ ω, ν a ω = 1)
    (hpos' : ∀ a ω, 0 < ν' a ω) (hsum' : ∀ a, ∑ ω, ν' a ω = 1)
    (hd0 : 0 < expectedDecision π ν') (hd1 : expectedDecision π ν' < 1) :
    binKL (expectedDecision π ν) (expectedDecision π ν')
      ≤ ∑ a : Fin K, expectedPulls π ν a * finKL (ν a) (ν' a) := by
  rw [← protocolKL_eq_sum_expectedPulls]
  induction π with
  | stop d =>
    simp [expectedDecision, protocolKL, binKL]
  | stopEarly d =>
    simp [expectedDecision, protocolKL, binKL]
  | step arm next ih =>
    simp only [expectedDecision, protocolKL] at hd0 hd1 ⊢
    let u : Ω → ℝ := fun ω => expectedDecision (next ω) ν
    let v : Ω → ℝ := fun ω => expectedDecision (next ω) ν'
    have hu_b : ∀ ω, 0 ≤ u ω ∧ u ω ≤ 1 := fun ω =>
      expectedDecision_bounds (next ω) (hvalid ω) hnn hsum
    have hv_b : ∀ ω, 0 ≤ v ω ∧ v ω ≤ 1 := fun ω =>
      expectedDecision_bounds (next ω) (hvalid ω) (fun a x => le_of_lt (hpos' a x)) hsum'
    have hls1 := log_sum_ineq
      (u := fun ω => ν arm ω * u ω) (v := fun ω => ν' arm ω * v ω)
      (fun ω => mul_nonneg (hnn arm ω) (hu_b ω).1)
      (fun ω => mul_nonneg (le_of_lt (hpos' arm ω)) (hv_b ω).1)
      (fun ω hne => by
        have hvpos : 0 < v ω := by
          rcases eq_or_lt_of_le (hv_b ω).1 with hv0 | hvp
          · exfalso
            have hu0 : u ω = 0 :=
              expectedDecision_eq_zero_of_pos (next ω) (hvalid ω) hpos' hsum' hv0.symm
            exact hne (by simp [hu0])
          · exact hvp
        exact mul_pos (hpos' arm ω) hvpos)
      hd0
    have hcomp_p : ∑ ω, ν arm ω * (1 - u ω) = 1 - ∑ ω, ν arm ω * u ω := by
      have : ∑ ω, ν arm ω * (1 - u ω) = ∑ ω, ν arm ω - ∑ ω, ν arm ω * u ω := by
        rw [← Finset.sum_sub_distrib]; congr 1; ext ω; ring
      rw [this, hsum arm]
    have hcomp_q : ∑ ω, ν' arm ω * (1 - v ω) = 1 - ∑ ω, ν' arm ω * v ω := by
      have : ∑ ω, ν' arm ω * (1 - v ω) = ∑ ω, ν' arm ω - ∑ ω, ν' arm ω * v ω := by
        rw [← Finset.sum_sub_distrib]; congr 1; ext ω; ring
      rw [this, hsum' arm]
    have hls2 := log_sum_ineq
      (u := fun ω => ν arm ω * (1 - u ω)) (v := fun ω => ν' arm ω * (1 - v ω))
      (fun ω => mul_nonneg (hnn arm ω) (sub_nonneg.mpr (hu_b ω).2))
      (fun ω => mul_nonneg (le_of_lt (hpos' arm ω)) (sub_nonneg.mpr (hv_b ω).2))
      (fun ω hne => by
        have h1mv : 0 < 1 - v ω := by
          rcases eq_or_lt_of_le (hv_b ω).2 with hv1 | hvp
          · exfalso
            have hu1 : u ω = 1 :=
              expectedDecision_eq_one_of_pos (next ω) (hvalid ω) hsum hpos' hsum' hv1
            exact hne (by simp [hu1])
          · exact sub_pos.mpr hvp
        exact mul_pos (hpos' arm ω) h1mv)
      (by linarith)
    have hsplit : ∀ ω,
        (ν arm ω * u ω) * Real.log ((ν arm ω * u ω) / (ν' arm ω * v ω))
          + (ν arm ω * (1 - u ω)) * Real.log ((ν arm ω * (1 - u ω)) / (ν' arm ω * (1 - v ω)))
        = ν arm ω * Real.log (ν arm ω / ν' arm ω) + ν arm ω * binKL (u ω) (v ω) := by
      intro ω
      by_cases hp0 : ν arm ω = 0
      · simp [hp0]
      · have hp_pos : 0 < ν arm ω := lt_of_le_of_ne (hnn arm ω) (Ne.symm hp0)
        have hq_pos : 0 < ν' arm ω := hpos' arm ω
        have hterm1 : (ν arm ω * u ω) * Real.log ((ν arm ω * u ω) / (ν' arm ω * v ω))
            = ν arm ω * u ω * Real.log (ν arm ω / ν' arm ω)
              + ν arm ω * (u ω * Real.log (u ω / v ω)) := by
          by_cases hu0 : u ω = 0
          · simp [hu0]
          · have hu_pos : 0 < u ω := lt_of_le_of_ne (hu_b ω).1 (Ne.symm hu0)
            have hv_pos : 0 < v ω := by
              rcases eq_or_lt_of_le (hv_b ω).1 with hv0 | hvp
              · exfalso
                exact hu0 (expectedDecision_eq_zero_of_pos (next ω) (hvalid ω) hpos' hsum' hv0.symm)
              · exact hvp
            rw [mul_div_mul_comm, Real.log_mul (ne_of_gt (div_pos hp_pos hq_pos))
              (ne_of_gt (div_pos hu_pos hv_pos))]
            ring
        have hterm2 : (ν arm ω * (1 - u ω)) * Real.log ((ν arm ω * (1 - u ω)) / (ν' arm ω * (1 - v ω)))
            = ν arm ω * (1 - u ω) * Real.log (ν arm ω / ν' arm ω)
              + ν arm ω * ((1 - u ω) * Real.log ((1 - u ω) / (1 - v ω))) := by
          by_cases hu1 : 1 - u ω = 0
          · simp [hu1]
          · have h1mu_pos : 0 < 1 - u ω := lt_of_le_of_ne (sub_nonneg.mpr (hu_b ω).2) (Ne.symm hu1)
            have h1mv_pos : 0 < 1 - v ω := by
              rcases eq_or_lt_of_le (hv_b ω).2 with hv1 | hvp
              · exfalso
                have := expectedDecision_eq_one_of_pos (next ω) (hvalid ω) hsum hpos' hsum' hv1
                exact hu1 (by linarith)
              · exact sub_pos.mpr hvp
            rw [mul_div_mul_comm, Real.log_mul (ne_of_gt (div_pos hp_pos hq_pos))
              (ne_of_gt (div_pos h1mu_pos h1mv_pos))]
            ring
        unfold binKL
        linarith
    have hstep : ∀ ω, ν arm ω * binKL (u ω) (v ω) ≤ ν arm ω * protocolKL (next ω) ν ν' := by
      intro ω
      refine mul_le_mul_of_nonneg_left ?_ (hnn arm ω)
      rcases eq_or_lt_of_le (hv_b ω).1 with hv0 | hv_pos
      · have hu0 : u ω = 0 :=
          expectedDecision_eq_zero_of_pos (next ω) (hvalid ω) hpos' hsum' hv0.symm
        have hb0 : binKL (u ω) (v ω) = 0 := by simp [binKL, hu0, ← hv0]
        rw [hb0, protocolKL_eq_sum_expectedPulls]
        refine Finset.sum_nonneg fun a _ => mul_nonneg (expectedPulls_nonneg (next ω) hnn a)
          (finKL_nonneg (hnn a) (fun x => le_of_lt (hpos' a x)) (hsum a) (hsum' a) (fun x _ => hpos' a x))
      · rcases eq_or_lt_of_le (hv_b ω).2 with hv1 | hv_lt1
        · have hu1 : u ω = 1 :=
            expectedDecision_eq_one_of_pos (next ω) (hvalid ω) hsum hpos' hsum' hv1
          have hb0 : binKL (u ω) (v ω) = 0 := by simp [binKL, hu1, hv1]
          rw [hb0, protocolKL_eq_sum_expectedPulls]
          refine Finset.sum_nonneg fun a _ => mul_nonneg (expectedPulls_nonneg (next ω) hnn a)
            (finKL_nonneg (hnn a) (fun x => le_of_lt (hpos' a x)) (hsum a) (hsum' a) (fun x _ => hpos' a x))
        · exact ih ω (hvalid ω) hv_pos hv_lt1
    have hsum_ineq :
        binKL (∑ ω, ν arm ω * u ω) (∑ ω, ν' arm ω * v ω)
          ≤ finKL (ν arm) (ν' arm) + ∑ ω, ν arm ω * binKL (u ω) (v ω) := by
      unfold binKL finKL
      rw [← hcomp_p, ← hcomp_q]
      calc
        (∑ ω, ν arm ω * u ω) * Real.log ((∑ ω, ν arm ω * u ω) / (∑ ω, ν' arm ω * v ω))
            + (∑ ω, ν arm ω * (1 - u ω)) * Real.log ((∑ ω, ν arm ω * (1 - u ω)) / (∑ ω, ν' arm ω * (1 - v ω)))
            ≤ ∑ ω, (ν arm ω * u ω) * Real.log ((ν arm ω * u ω) / (ν' arm ω * v ω))
              + ∑ ω, (ν arm ω * (1 - u ω)) * Real.log ((ν arm ω * (1 - u ω)) / (ν' arm ω * (1 - v ω))) :=
              add_le_add hls1 hls2
        _ = ∑ ω, ((ν arm ω * u ω) * Real.log ((ν arm ω * u ω) / (ν' arm ω * v ω))
              + (ν arm ω * (1 - u ω)) * Real.log ((ν arm ω * (1 - u ω)) / (ν' arm ω * (1 - v ω)))) :=
              Finset.sum_add_distrib.symm
        _ = ∑ ω, (ν arm ω * Real.log (ν arm ω / ν' arm ω) + ν arm ω * binKL (u ω) (v ω)) :=
              Finset.sum_congr rfl fun ω _ => hsplit ω
        _ = ∑ ω, ν arm ω * Real.log (ν arm ω / ν' arm ω) + ∑ ω, ν arm ω * binKL (u ω) (v ω) :=
              Finset.sum_add_distrib
    have hsum_step : ∑ ω, ν arm ω * binKL (u ω) (v ω) ≤ ∑ ω, ν arm ω * protocolKL (next ω) ν ν' :=
      Finset.sum_le_sum fun ω _ => hstep ω
    linarith

/-! ### Part 2: Symmetric Binary KL, Monotonicity, Strict Convexity, and Lower Bounds -/

/-- Symmetric binary KL `symKL(ε) = kl(ε ‖ 1 - ε) = (1 - 2 ε) ln((1 - ε) / ε)`. -/
noncomputable def symKL (ε : ℝ) : ℝ :=
  (1 - 2 * ε) * Real.log ((1 - ε) / ε)

lemma binKL_symm_eq_symKL {ε : ℝ} (hε0 : 0 < ε) (hε1 : ε < 1) :
    binKL ε (1 - ε) = symKL ε := by
  unfold binKL symKL
  have h1m : 0 < 1 - ε := sub_pos.mpr hε1
  have hsub : 1 - (1 - ε) = ε := by ring
  rw [hsub, Real.log_div (ne_of_gt hε0) (ne_of_gt h1m),
    Real.log_div (ne_of_gt h1m) (ne_of_gt hε0)]
  ring

/-- Monotonicity of `binKL`: if `0 ≤ a ≤ δ < 1/2` and `1 - δ ≤ b < 1`, then
`symKL δ ≤ binKL a b`. -/
theorem symKL_le_binKL_of_errors {a b δ : ℝ}
    (ha0 : 0 ≤ a) (haδ : a ≤ δ) (hδ0 : 0 < δ) (hδhalf : δ < 1 / 2)
    (hδb : 1 - δ ≤ b) (hb1 : b < 1) :
    symKL δ ≤ binKL a b := by
  have hb0 : 0 < b := by linarith
  have h1mδ : 0 < 1 - δ := by linarith
  have h1mb : 0 < 1 - b := sub_pos.mpr hb1
  have hderiv_y : ∀ y ∈ Set.Ioo (0 : ℝ) 1,
      HasDerivAt (fun t => binKL δ t) (-δ / y + (1 - δ) / (1 - y)) y := by
    intro y ⟨hy0, hy1⟩
    have h1my : 0 < 1 - y := sub_pos.mpr hy1
    have d1 : HasDerivAt (fun t => δ * Real.log (δ / t)) (-δ / y) y := by
      have hd : HasDerivAt (fun t : ℝ => δ / t) (-δ / y ^ 2) y := by
        have := (hasDerivAt_const y δ).fun_div (hasDerivAt_id' y) (ne_of_gt hy0)
        convert this using 1; ring
      have hmul := (hd.log (ne_of_gt (div_pos hδ0 hy0))).const_mul δ
      convert hmul using 1
      field_simp
    have d2 : HasDerivAt (fun t => (1 - δ) * Real.log ((1 - δ) / (1 - t))) ((1 - δ) / (1 - y)) y := by
      have h1mt : HasDerivAt (fun t : ℝ => 1 - t) (-1) y := by
        simpa using (hasDerivAt_const y (1 : ℝ)).fun_sub (hasDerivAt_id' y)
      have hd : HasDerivAt (fun t : ℝ => (1 - δ) / (1 - t)) ((1 - δ) / (1 - y) ^ 2) y := by
        have := (hasDerivAt_const y (1 - δ)).fun_div h1mt (ne_of_gt h1my)
        convert this using 1; ring
      have hmul := (hd.log (ne_of_gt (div_pos h1mδ h1my))).const_mul (1 - δ)
      convert hmul using 1
      field_simp
    exact d1.fun_add d2
  have hstep1 : binKL δ (1 - δ) ≤ binKL δ b := by
    have hmono : MonotoneOn (fun y => binKL δ y) (Set.Icc (1 - δ) b) := by
      apply monotoneOn_of_deriv_nonneg (convex_Icc (1 - δ) b)
      · intro y hy
        exact (hderiv_y y ⟨lt_of_lt_of_le h1mδ hy.1, lt_of_le_of_lt hy.2 hb1⟩).continuousAt.continuousWithinAt
      · intro y hy
        rw [interior_Icc] at hy
        exact (hderiv_y y ⟨lt_trans h1mδ hy.1, lt_trans hy.2 hb1⟩).differentiableAt.differentiableWithinAt
      · intro y hy
        rw [interior_Icc] at hy
        have hy0 : 0 < y := lt_trans h1mδ hy.1
        have hy1 : y < 1 := lt_trans hy.2 hb1
        have h1my : 0 < 1 - y := sub_pos.mpr hy1
        rw [(hderiv_y y ⟨hy0, hy1⟩).deriv]
        have hident : -δ / y + (1 - δ) / (1 - y) = (y - δ) / (y * (1 - y)) := by
          field_simp; ring
        rw [hident]
        exact div_nonneg (by linarith [hy.1]) (mul_nonneg (le_of_lt hy0) (le_of_lt h1my))
    exact hmono (Set.left_mem_Icc.mpr hδb) (Set.right_mem_Icc.mpr hδb) hδb
  have hderiv_x : ∀ x ∈ Set.Ioo (0 : ℝ) 1,
      HasDerivAt (fun t => binKL t b) (Real.log (x / b) - Real.log ((1 - x) / (1 - b))) x := by
    intro x ⟨hx0, hx1⟩
    have h1mx : 0 < 1 - x := sub_pos.mpr hx1
    have d1 : HasDerivAt (fun t => t * Real.log (t / b)) (Real.log (x / b) + 1) x := by
      have hdlog : HasDerivAt (fun t => Real.log (t / b)) (1 / x) x := by
        have := ((hasDerivAt_id' x).div_const b).log (ne_of_gt (div_pos hx0 hb0))
        convert this using 1; field_simp
      have := (hasDerivAt_id' x).fun_mul hdlog
      convert this using 1; field_simp
    have d2 : HasDerivAt (fun t => (1 - t) * Real.log ((1 - t) / (1 - b)))
        (-Real.log ((1 - x) / (1 - b)) - 1) x := by
      have h1mt : HasDerivAt (fun t : ℝ => 1 - t) (-1) x := by
        simpa using (hasDerivAt_const x (1 : ℝ)).fun_sub (hasDerivAt_id' x)
      have hdlog : HasDerivAt (fun t => Real.log ((1 - t) / (1 - b))) (-1 / (1 - x)) x := by
        have := (h1mt.div_const (1 - b)).log (ne_of_gt (div_pos h1mx h1mb))
        convert this using 1; field_simp
      have := h1mt.fun_mul hdlog
      convert this using 1; field_simp; ring
    have hcomb := d1.fun_add d2
    convert hcomb using 1
    · ext t; rfl
    · ring
  have hstep2 : binKL δ b ≤ binKL a b := by
    have hanti : AntitoneOn (fun x => binKL x b) (Set.Icc a δ) := by
      apply antitoneOn_of_deriv_nonpos (convex_Icc a δ)
      · have h1 : ContinuousOn (fun x : ℝ => x * Real.log (x / b)) (Set.Icc a δ) := by
          have hrew : (fun x : ℝ => x * Real.log (x / b)) = fun x => x * Real.log x - x * Real.log b := by
            ext x
            by_cases hx : x = 0
            · simp [hx]
            · rw [Real.log_div hx (ne_of_gt hb0)]; ring
          rw [hrew]
          exact (Real.continuous_mul_log.sub (continuous_id.mul continuous_const)).continuousOn
        have h2 : ContinuousOn (fun x : ℝ => (1 - x) * Real.log ((1 - x) / (1 - b))) (Set.Icc a δ) := by
          intro x hx
          have h1mx : 0 < 1 - x := by linarith [hx.2, hδhalf]
          exact ((continuousAt_const.sub continuousAt_id).mul
            (((continuousAt_const.sub continuousAt_id).div_const (1 - b)).log
              (ne_of_gt (div_pos h1mx h1mb)))).continuousWithinAt
        exact h1.add h2
      · intro x hx
        rw [interior_Icc] at hx
        exact (hderiv_x x ⟨lt_of_le_of_lt ha0 hx.1, by linarith [hx.2, hδhalf]⟩).differentiableAt.differentiableWithinAt
      · intro x hx
        rw [interior_Icc] at hx
        have hx0 : 0 < x := lt_of_le_of_lt ha0 hx.1
        have hx1 : x < 1 := by linarith [hx.2, hδhalf]
        rw [(hderiv_x x ⟨hx0, hx1⟩).deriv]
        have hlt_log1 : Real.log (x / b) ≤ 0 :=
          Real.log_nonpos (le_of_lt (div_pos hx0 hb0)) ((div_le_one hb0).mpr (by linarith [hx.2]))
        have hge_log2 : 0 ≤ Real.log ((1 - x) / (1 - b)) :=
          Real.log_nonneg ((one_le_div h1mb).mpr (by linarith [hx.2]))
        linarith
    exact hanti (Set.left_mem_Icc.mpr haδ) (Set.right_mem_Icc.mpr haδ) haδ
  rw [← binKL_symm_eq_symKL hδ0 (by linarith)]
  exact le_trans hstep1 hstep2

/-- **Theorem 2 (Adaptive single-arm screening lower bound)**: If a valid adaptive protocol `π`
switches its decision from `≤ δ` under `ν` to `≥ 1 - δ` under an alternative `ν'` that differs
from `ν` only on arm `i`, then `symKL(δ) ≤ E_ν[N_i] · KL(ν_i ‖ ν'_i)`. -/
theorem adaptive_arm_pulls_lower {K : ℕ} {Ω : Type*} [Fintype Ω] {T : ℕ}
    (π : AdaptiveProtocol K Ω T) (hvalid : ValidProtocol π)
    {ν ν' : Fin K → Ω → ℝ} {i : Fin K} {δ : ℝ}
    (hnn : ∀ a ω, 0 ≤ ν a ω) (hsum : ∀ a, ∑ ω, ν a ω = 1)
    (hpos' : ∀ a ω, 0 < ν' a ω) (hsum' : ∀ a, ∑ ω, ν' a ω = 1)
    (hsame : ∀ a ≠ i, ν' a = ν a)
    (hδ0 : 0 < δ) (hδhalf : δ < 1 / 2)
    (herr1 : expectedDecision π ν ≤ δ)
    (herr2 : 1 - δ ≤ expectedDecision π ν') (herr2_lt : expectedDecision π ν' < 1) :
    symKL δ ≤ expectedPulls π ν i * finKL (ν i) (ν' i) := by
  have hdec_nn : 0 ≤ expectedDecision π ν := (expectedDecision_bounds π hvalid hnn hsum).1
  have hdec'_pos : 0 < expectedDecision π ν' := by linarith
  have htr := adaptive_transportation_lemma π hvalid hnn hsum hpos' hsum' hdec'_pos herr2_lt
  have hsym := symKL_le_binKL_of_errors hdec_nn herr1 hδ0 hδhalf herr2 herr2_lt
  have hsingle : ∑ a : Fin K, expectedPulls π ν a * finKL (ν a) (ν' a)
      = expectedPulls π ν i * finKL (ν i) (ν' i) := by
    refine Finset.sum_eq_single i (fun a _ hai => ?_) (fun hi => absurd (Finset.mem_univ i) hi)
    rw [hsame a hai]
    have hkl0 : finKL (ν a) (ν a) = 0 := by
      unfold finKL
      refine Finset.sum_eq_zero fun ω _ => ?_
      by_cases h : ν a ω = 0
      · simp [h]
      · simp [div_self h]
    rw [hkl0, mul_zero]
  linarith

/-! ### Part 3: Strict Convexity of `symKL` and Product-Separable FWER Lower Bound -/

/-- `symKL` is antitone and convex on `(0, 1/2]` (with second derivative
`symKL''(ε) = 1 / (ε (1 - ε))^2 > 0`). -/
theorem symKL_antitone_and_convex :
    AntitoneOn symKL (Set.Ioc (0 : ℝ) (1 / 2)) ∧
      ConvexOn ℝ (Set.Ioc (0 : ℝ) (1 / 2)) symKL := by
  let f' : ℝ → ℝ := fun x => -2 * Real.log ((1 - x) / x) - (1 - 2 * x) / (x * (1 - x))
  have hf_deriv : ∀ x ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt symKL (f' x) x := by
    intro x ⟨hx0, hx1⟩
    have h1mx : 0 < 1 - x := sub_pos.mpr hx1
    have dlin : HasDerivAt (fun t : ℝ => 1 - 2 * t) (-2) x := by
      have := (hasDerivAt_const x (1 : ℝ)).fun_sub ((hasDerivAt_id' x).const_mul 2)
      convert this using 1; ring
    have dlog : HasDerivAt (fun t : ℝ => Real.log ((1 - t) / t)) (-1 / (x * (1 - x))) x := by
      have h1mt : HasDerivAt (fun t : ℝ => 1 - t) (-1) x := by
        simpa using (hasDerivAt_const x (1 : ℝ)).fun_sub (hasDerivAt_id' x)
      have hq : HasDerivAt (fun t : ℝ => (1 - t) / t) (-1 / x ^ 2) x := by
        have := h1mt.fun_div (hasDerivAt_id' x) (ne_of_gt hx0)
        convert this using 1; field_simp; ring
      have := hq.log (ne_of_gt (div_pos h1mx hx0))
      convert this using 1; field_simp
    have hmul := dlin.fun_mul dlog
    convert hmul using 1
    · ext t; rfl
    · dsimp only [f']; field_simp; ring
  have hf'_deriv : ∀ x ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt f' (1 / (x * (1 - x)) ^ 2) x := by
    intro x ⟨hx0, hx1⟩
    have h1mx : 0 < 1 - x := sub_pos.mpr hx1
    have dlog : HasDerivAt (fun t : ℝ => Real.log ((1 - t) / t)) (-1 / (x * (1 - x))) x := by
      have h1mt : HasDerivAt (fun t : ℝ => 1 - t) (-1) x := by
        simpa using (hasDerivAt_const x (1 : ℝ)).fun_sub (hasDerivAt_id' x)
      have hq : HasDerivAt (fun t : ℝ => (1 - t) / t) (-1 / x ^ 2) x := by
        have := h1mt.fun_div (hasDerivAt_id' x) (ne_of_gt hx0)
        convert this using 1; field_simp; ring
      have := hq.log (ne_of_gt (div_pos h1mx hx0))
      convert this using 1; field_simp
    have d1 : HasDerivAt (fun t : ℝ => -2 * Real.log ((1 - t) / t)) (2 / (x * (1 - x))) x := by
      have := dlog.const_mul (-2)
      convert this using 1; ring
    have dnum : HasDerivAt (fun t : ℝ => 1 - 2 * t) (-2) x := by
      have := (hasDerivAt_const x (1 : ℝ)).fun_sub ((hasDerivAt_id' x).const_mul 2)
      convert this using 1; ring
    have dden : HasDerivAt (fun t : ℝ => t * (1 - t)) (1 - 2 * x) x := by
      have h1mt : HasDerivAt (fun t : ℝ => 1 - t) (-1) x := by
        simpa using (hasDerivAt_const x (1 : ℝ)).fun_sub (hasDerivAt_id' x)
      have := (hasDerivAt_id' x).fun_mul h1mt
      convert this using 1; ring
    have d2 := dnum.fun_div dden (ne_of_gt (mul_pos hx0 h1mx))
    have hsub := d1.fun_sub d2
    convert hsub using 1
    field_simp; ring
  have hcont : ContinuousOn symKL (Set.Ioc (0 : ℝ) (1 / 2)) := fun x hx =>
    (hf_deriv x ⟨hx.1, by linarith [hx.2]⟩).continuousAt.continuousWithinAt
  have hmono_f' : MonotoneOn (deriv symKL) (Set.Ioo (0 : ℝ) (1 / 2)) := by
    have heq : Set.EqOn (deriv symKL) f' (Set.Ioo (0 : ℝ) (1 / 2)) := fun x hx =>
      (hf_deriv x ⟨hx.1, by linarith [hx.2]⟩).deriv
    refine MonotoneOn.congr ?_ heq.symm
    apply monotoneOn_of_deriv_nonneg (convex_Ioo 0 (1 / 2))
    · exact fun x hx => (hf'_deriv x ⟨hx.1, by linarith [hx.2]⟩).continuousAt.continuousWithinAt
    · intro x hx
      rw [interior_Ioo] at hx
      exact (hf'_deriv x ⟨hx.1, by linarith [hx.2]⟩).differentiableAt.differentiableWithinAt
    · intro x hx
      rw [interior_Ioo] at hx
      rw [(hf'_deriv x ⟨hx.1, by linarith [hx.2]⟩).deriv]
      positivity
  constructor
  · apply antitoneOn_of_deriv_nonpos (convex_Ioc 0 (1 / 2)) hcont
    · intro x hx
      rw [interior_Ioc] at hx
      exact (hf_deriv x ⟨hx.1, by linarith [hx.2]⟩).differentiableAt.differentiableWithinAt
    · intro x hx
      rw [interior_Ioc] at hx
      rw [(hf_deriv x ⟨hx.1, by linarith [hx.2]⟩).deriv]
      dsimp only [f']
      have h1mx : 0 < 1 - x := by linarith [hx.2]
      have hge1 : 1 ≤ (1 - x) / x := (one_le_div hx.1).mpr (by linarith [hx.2])
      have hlog_nn : 0 ≤ Real.log ((1 - x) / x) := Real.log_nonneg hge1
      have hfrac_nn : 0 ≤ (1 - 2 * x) / (x * (1 - x)) :=
        div_nonneg (by linarith [hx.2]) (mul_nonneg (le_of_lt hx.1) (le_of_lt h1mx))
      linarith
  · exact convexOn_of_hasDerivWithinAt2_nonneg (convex_Ioc 0 (1 / 2)) hcont
      (fun x hx => by
        rw [interior_Ioc] at hx
        exact (hf_deriv x ⟨hx.1, by linarith [hx.2]⟩).hasDerivWithinAt)
      (fun x hx => by
        rw [interior_Ioc] at hx
        exact (hf'_deriv x ⟨hx.1, by linarith [hx.2]⟩).hasDerivWithinAt)
      (fun x hx => by
        rw [interior_Ioc] at hx
        have h1mx : 0 < 1 - x := by linarith [hx.2]
        positivity)

/-- **Jensen step (conditional)**: this is an arithmetic lemma, not a statement about protocols.
Given `N ≥ 1` numbers with error rates `ε_i ∈ (0, 1/2]` achieving simultaneous FWER `≤ δ`
(`1 - δ ≤ ∏ i, (1 - ε_i)`, `0 < δ < 1/2`) and `m_i ≥ symKL(ε_i) / d` (both taken as hypotheses;
see `product_separable_cost_lower` for their derivation from protocols), the sum satisfies
`∑ i, m_i ≥ (N / d) · symKL(1 - (1 - δ)^(1 / N))`. -/
theorem symKL_sum_lower_of_prod_error {N : ℕ} (hN : 0 < N) {δ d : ℝ}
    (hδ0 : 0 < δ) (hδhalf : δ < 1 / 2) (hd : 0 < d)
    {ε m : Fin N → ℝ}
    (hε0 : ∀ i, 0 < ε i) (hεhalf : ∀ i, ε i ≤ 1 / 2)
    (hfwer : 1 - δ ≤ ∏ i : Fin N, (1 - ε i))
    (hm : ∀ i, symKL (ε i) / d ≤ m i) :
    ((N : ℝ) / d) * symKL (1 - (1 - δ) ^ ((1 : ℝ) / N)) ≤ ∑ i : Fin N, m i := by
  have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  set εbar := (∑ i : Fin N, ε i) / N
  have hεbar_pos : 0 < εbar := div_pos (Finset.sum_pos (fun i _ => hε0 i)
    (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hN))) hNpos
  have hεbar_half : εbar ≤ 1 / 2 := by
    dsimp only [εbar]
    rw [div_le_iff₀ hNpos]
    calc
      ∑ i : Fin N, ε i ≤ ∑ _i : Fin N, (1 / 2 : ℝ) := Finset.sum_le_sum fun i _ => hεhalf i
      _ = (N : ℝ) * (1 / 2) := by simp
      _ = 1 / 2 * N := by ring
  -- Step 1: Log-concavity (via log u ≤ u - 1) gives εbar ≤ 1 - (1 - δ)^(1/N).
  have h1mδ : 0 < 1 - δ := by linarith
  have hpow_pos : 0 < (1 - δ) ^ ((1 : ℝ) / N) := Real.rpow_pos_of_pos h1mδ _
  have hpow_lt1 : (1 - δ) ^ ((1 : ℝ) / N) < 1 := by
    have := Real.rpow_lt_rpow (le_of_lt h1mδ) (show 1 - δ < 1 by linarith) (div_pos one_pos hNpos)
    rwa [Real.one_rpow] at this
  have hεstar_pos : 0 < 1 - (1 - δ) ^ ((1 : ℝ) / N) := sub_pos.mpr hpow_lt1
  have hεstar_le : 1 - (1 - δ) ^ ((1 : ℝ) / N) ≤ 1 / 2 := by
    have hge : 1 - δ ≤ (1 - δ) ^ ((1 : ℝ) / N) := by
      have h1N : (1 : ℝ) / N ≤ 1 := (div_le_one hNpos).mpr (by exact_mod_cast hN)
      simpa using Real.rpow_le_rpow_of_exponent_ge h1mδ (by linarith) h1N
    linarith
  have hεbar_le_star : εbar ≤ 1 - (1 - δ) ^ ((1 : ℝ) / N) := by
    have h1m_bar : 0 < 1 - εbar := by linarith
    have hterm : ∀ i : Fin N, Real.log (1 - ε i) - Real.log (1 - εbar) ≤ (1 - ε i) / (1 - εbar) - 1 := by
      intro i
      have h1mi : 0 < 1 - ε i := by linarith [hεhalf i]
      rw [← Real.log_div (ne_of_gt h1mi) (ne_of_gt h1m_bar)]
      exact Real.log_le_sub_one_of_pos (div_pos h1mi h1m_bar)
    have hsum_le : ∑ i : Fin N, Real.log (1 - ε i) ≤ (N : ℝ) * Real.log (1 - εbar) := by
      have h1 : ∑ i : Fin N, (Real.log (1 - ε i) - Real.log (1 - εbar))
          ≤ ∑ i : Fin N, ((1 - ε i) / (1 - εbar) - 1) :=
        Finset.sum_le_sum fun i _ => hterm i
      have hrhs0 : ∑ i : Fin N, ((1 - ε i) / (1 - εbar) - 1) = 0 := by
        rw [Finset.sum_sub_distrib, ← Finset.sum_div, Finset.sum_sub_distrib]
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
        have hsum_ε : ∑ i : Fin N, ε i = (N : ℝ) * εbar := by
          dsimp only [εbar]; rw [mul_div_cancel₀ _ (ne_of_gt hNpos)]
        rw [hsum_ε]
        have hfac : (N : ℝ) - (N : ℝ) * εbar = (N : ℝ) * (1 - εbar) := by ring
        rw [hfac, mul_div_cancel_right₀ _ (ne_of_gt h1m_bar), sub_self]
      rw [Finset.sum_sub_distrib, hrhs0] at h1
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h1
      linarith
    have hlog_prod : Real.log (∏ i : Fin N, (1 - ε i)) = ∑ i : Fin N, Real.log (1 - ε i) :=
      Real.log_prod fun i _ => ne_of_gt (by linarith [hεhalf i])
    have hlog_le : Real.log (1 - δ) ≤ (N : ℝ) * Real.log (1 - εbar) := by
      have h := Real.log_le_log h1mδ hfwer
      rw [hlog_prod] at h
      linarith
    have hlog_pow : Real.log ((1 - δ) ^ ((1 : ℝ) / N)) ≤ Real.log (1 - εbar) := by
      rw [Real.log_rpow h1mδ]
      have h1 := mul_le_mul_of_nonneg_left hlog_le (div_nonneg zero_le_one (le_of_lt hNpos))
      have hr : (1 : ℝ) / N * ((N : ℝ) * Real.log (1 - εbar)) = Real.log (1 - εbar) := by
        field_simp [ne_of_gt hNpos]
      linarith
    have hle := (Real.log_le_log_iff hpow_pos h1m_bar).mp hlog_pow
    linarith
  -- Step 2: Jensen on convex symKL + antitone monotonicity of symKL
  have ⟨hanti, hconv⟩ := symKL_antitone_and_convex
  have hw_sum : ∑ _i : Fin N, ((1 : ℝ) / N) = 1 := by
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    exact mul_one_div_cancel (ne_of_gt hNpos)
  have hjen_sym := hconv.map_sum_le
    (t := Finset.univ) (w := fun _ : Fin N => (1 : ℝ) / N) (p := ε)
    (fun _ _ => div_nonneg zero_le_one (le_of_lt hNpos))
    hw_sum
    (fun i _ => ⟨hε0 i, hεhalf i⟩)
  simp only [smul_eq_mul] at hjen_sym
  have harg : ∑ i : Fin N, (1 / (N : ℝ)) * ε i = εbar := by
    rw [← Finset.mul_sum]; dsimp only [εbar]; ring
  rw [harg, ← Finset.mul_sum] at hjen_sym
  have hmono_sym : symKL (1 - (1 - δ) ^ ((1 : ℝ) / N)) ≤ symKL εbar :=
    hanti ⟨hεbar_pos, hεbar_half⟩ ⟨hεstar_pos, hεstar_le⟩ hεbar_le_star
  have hsum_sym : (N : ℝ) * symKL (1 - (1 - δ) ^ ((1 : ℝ) / N)) ≤ ∑ i : Fin N, symKL (ε i) := by
    have h1 : symKL (1 - (1 - δ) ^ ((1 : ℝ) / N)) ≤ (1 / (N : ℝ)) * ∑ i : Fin N, symKL (ε i) :=
      le_trans hmono_sym hjen_sym
    have h2 := mul_le_mul_of_nonneg_left h1 (le_of_lt hNpos)
    rwa [← mul_assoc, mul_one_div_cancel (ne_of_gt hNpos), one_mul] at h2
  calc
    ((N : ℝ) / d) * symKL (1 - (1 - δ) ^ ((1 : ℝ) / N))
        = ((N : ℝ) * symKL (1 - (1 - δ) ^ ((1 : ℝ) / N))) / d := by ring
    _ ≤ (∑ i : Fin N, symKL (ε i)) / d := div_le_div_of_nonneg_right hsum_sym (le_of_lt hd)
    _ = ∑ i : Fin N, (symKL (ε i) / d) := Finset.sum_div _ _ _
    _ ≤ ∑ i : Fin N, m i := Finset.sum_le_sum fun i _ => hm i

/-- `symKL ε > 0` for `0 < ε < 1/2`. -/
lemma symKL_pos {ε : ℝ} (hε0 : 0 < ε) (hε : ε < 1 / 2) : 0 < symKL ε := by
  unfold symKL
  have h1 : 0 < 1 - 2 * ε := by linarith
  have h2 : 1 < (1 - ε) / ε := by
    rw [one_lt_div hε0]; linarith
  exact mul_pos h1 (Real.log_pos h2)

/-- Product of factors in `[0, 1]` is at most each factor. -/
lemma prod_le_factor {N : ℕ} {f : Fin N → ℝ} (h0 : ∀ i, 0 ≤ f i) (h1 : ∀ i, f i ≤ 1)
    (i : Fin N) : ∏ j, f j ≤ f i := by
  rw [← Finset.mul_prod_erase Finset.univ f (Finset.mem_univ i)]
  have hr : ∏ j ∈ Finset.univ.erase i, f j ≤ 1 :=
    Finset.prod_le_one₀ (fun j _ => h0 j) (fun j _ => h1 j)
  calc f i * ∏ j ∈ Finset.univ.erase i, f j ≤ f i * 1 :=
        mul_le_mul_of_nonneg_left hr (h0 i)
    _ = f i := mul_one _

/-- **Cost lower bound for product-separable screening protocols.** A *product-separable*
protocol is a family of `N` single-arm adaptive protocols `π i` (arm `i` uses only its own
samples, with laws `ν i` under the "null" side and `ν' i` under the "alternative" side).
Modelling assumption (independence across arms): in the joint configuration `c : Fin N → Bool`
(`c i = true` means arm `i` is on the alternative side) the probability that *all* decisions are
correct is the product of the per-arm correct-decision probabilities; this product is the
hypothesis `hfwer`, required for **every** configuration `c`, i.e. a simultaneous
family-wise-error guarantee `≤ δ` over all `2^N` configurations.

If every arm's two laws satisfy `KL(ν i ‖ ν' i) ≤ d`, `ν' i` is strictly positive, and no arm
always declares the alternative (`E_{ν' i}[dec] < 1`; this is redundant given `hfwer`, since `E_{ν'}[dec] = 1` with `ν' > 0` forces `E_ν[dec] = 1`, but redundancy is not proved here), then the total expected number of pulls
under the all-null configuration is at least `(N/d) · symKL(1 - (1-δ)^(1/N))`.

The per-arm error rates `ε i = max(1 - E_{ν'}[dec], E_ν[dec])` and the facts
`0 < ε i < 1/2` are derived, not assumed. -/
theorem product_separable_cost_lower {N : ℕ} (hN : 0 < N) {Ω : Type*} [Fintype Ω]
    {T : Fin N → ℕ} (π : (i : Fin N) → AdaptiveProtocol 1 Ω (T i))
    (hvalid : ∀ i, ValidProtocol (π i))
    {ν ν' : Fin N → Ω → ℝ}
    (hnn : ∀ i ω, 0 ≤ ν i ω) (hsum : ∀ i, ∑ ω, ν i ω = 1)
    (hpos' : ∀ i ω, 0 < ν' i ω) (hsum' : ∀ i, ∑ ω, ν' i ω = 1)
    {δ d : ℝ} (hδ0 : 0 < δ) (hδhalf : δ < 1 / 2) (hd : 0 < d)
    (hKL : ∀ i, finKL (ν i) (ν' i) ≤ d)
    (hlt : ∀ i, expectedDecision (π i) (fun _ => ν' i) < 1)
    (hfwer : ∀ c : Fin N → Bool, 1 - δ ≤
      ∏ i, (if c i then expectedDecision (π i) (fun _ => ν' i)
            else 1 - expectedDecision (π i) (fun _ => ν i))) :
    ((N : ℝ) / d) * symKL (1 - (1 - δ) ^ ((1 : ℝ) / N))
      ≤ ∑ i : Fin N, expectedPulls (π i) (fun _ => ν i) 0 := by
  classical
  set e : Fin N → ℝ := fun i => expectedDecision (π i) (fun _ => ν i) with he
  set e' : Fin N → ℝ := fun i => expectedDecision (π i) (fun _ => ν' i) with he'
  have hb : ∀ i, 0 ≤ e i ∧ e i ≤ 1 := fun i =>
    expectedDecision_bounds (π i) (hvalid i) (fun _ ω => hnn i ω) (fun _ => hsum i)
  have hb' : ∀ i, 0 ≤ e' i ∧ e' i ≤ 1 := fun i =>
    expectedDecision_bounds (π i) (hvalid i) (fun _ ω => (hpos' i ω).le) (fun _ => hsum' i)
  set ε : Fin N → ℝ := fun i => max (e i) (1 - e' i) with hε
  -- the worst-case configuration realises the product of (1 - ε i)
  let c : Fin N → Bool := fun i => decide (e' i ≤ 1 - e i)
  have hfac : ∀ i, (if c i then e' i else 1 - e i) = 1 - ε i := by
    intro i
    by_cases h : e' i ≤ 1 - e i
    · have hc : c i = true := by simp [c, h]
      rw [hc]
      simp only [ite_true, ε]
      rw [show max (e i) (1 - e' i) = 1 - e' i from max_eq_right (by linarith)]
      ring
    · have hc : c i = false := by simp [c, h]
      rw [hc]
      simp only [ε]
      rw [show max (e i) (1 - e' i) = e i from max_eq_left (by linarith)]
      simp
  have hprod : 1 - δ ≤ ∏ i, (1 - ε i) := by
    have := hfwer c
    rw [show (∏ i, (if c i then expectedDecision (π i) (fun _ => ν' i)
            else 1 - expectedDecision (π i) (fun _ => ν i))) = ∏ i, (1 - ε i) from
      Finset.prod_congr rfl fun i _ => hfac i] at this
    exact this
  have hε_nonneg : ∀ i, 0 ≤ 1 - ε i := by
    intro i
    have : ε i ≤ 1 := max_le (hb i).2 (by linarith [(hb' i).1])
    linarith
  have hε_le1 : ∀ i, 1 - ε i ≤ 1 := by
    intro i
    have : 0 ≤ ε i := le_trans (hb i).1 (le_max_left _ _)
    linarith
  have hε_pos : ∀ i, 0 < ε i := by
    intro i
    have : 0 < 1 - e' i := by linarith [hlt i]
    exact lt_of_lt_of_le this (le_max_right _ _)
  have hε_half : ∀ i, ε i < 1 / 2 := by
    intro i
    have h1 := prod_le_factor hε_nonneg hε_le1 i
    linarith
  -- per-arm lower bound from the transportation lemma
  have hpull : ∀ i, symKL (ε i) / d ≤ expectedPulls (π i) (fun _ => ν i) 0 := by
    intro i
    have hsame : ∀ a : Fin 1, a ≠ 0 → (fun _ : Fin 1 => ν' i) a = (fun _ : Fin 1 => ν i) a :=
      fun a ha => absurd (Subsingleton.elim a 0) ha
    have hmain := adaptive_arm_pulls_lower (π i) (hvalid i)
      (ν := fun _ => ν i) (ν' := fun _ => ν' i) (i := 0) (δ := ε i)
      (fun _ ω => hnn i ω) (fun _ => hsum i) (fun _ ω => hpos' i ω) (fun _ => hsum' i)
      hsame (hε_pos i) (hε_half i)
      (le_max_left _ _) (by
        have : 1 - e' i ≤ ε i := le_max_right _ _
        show 1 - ε i ≤ e' i
        linarith)
      (hlt i)
    have hP : 0 ≤ expectedPulls (π i) (fun _ => ν i) 0 :=
      expectedPulls_nonneg (π i) (fun _ ω => hnn i ω) 0
    rw [div_le_iff₀ hd]
    calc symKL (ε i) ≤ expectedPulls (π i) (fun _ => ν i) 0 * finKL (ν i) (ν' i) := hmain
      _ ≤ expectedPulls (π i) (fun _ => ν i) 0 * d := mul_le_mul_of_nonneg_left (hKL i) hP
  exact symKL_sum_lower_of_prod_error hN hδ0 hδhalf hd hε_pos (fun i => (hε_half i).le)
    hprod hpull

/-! ### Part 4: Union bound under an assumed tail, and comparison -/

/-- **Union bound for equal allocation (conditional)**: *assuming* each of `N ≥ 1` arms has
per-arm misclassification probability at most `exp(-n Δ^2 / (8 σ^2))` at sample size `n`,
then `n ≥ (8 σ^2 / Δ^2) ln(N / δ)` guarantees simultaneous FWER `≤ δ`. -/
theorem union_bound_equal_allocation {N : ℕ} (hN : 0 < N) {σ Δ δ n : ℝ}
    (hσ : 0 < σ) (hΔ : 0 < Δ) (hδ0 : 0 < δ)
    (hn : (8 * σ ^ 2 / Δ ^ 2) * Real.log ((N : ℝ) / δ) ≤ n)
    {err : Fin N → ℝ}
    (herr : ∀ i, err i ≤ Real.exp (-n * Δ ^ 2 / (8 * σ ^ 2))) :
    ∑ i : Fin N, err i ≤ δ := by
  have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have h8σ : 0 < 8 * σ ^ 2 := by positivity
  have hΔ2 : 0 < Δ ^ 2 := by positivity
  have hexp_arg : -n * Δ ^ 2 / (8 * σ ^ 2) ≤ Real.log (δ / (N : ℝ)) := by
    have hmul : Real.log ((N : ℝ) / δ) ≤ n * Δ ^ 2 / (8 * σ ^ 2) := by
      have h1 := mul_le_mul_of_nonneg_left hn (div_nonneg (le_of_lt hΔ2) (le_of_lt h8σ))
      have hlhs : (Δ ^ 2 / (8 * σ ^ 2)) * ((8 * σ ^ 2 / Δ ^ 2) * Real.log ((N : ℝ) / δ))
          = Real.log ((N : ℝ) / δ) := by field_simp
      have hrhs : (Δ ^ 2 / (8 * σ ^ 2)) * n = n * Δ ^ 2 / (8 * σ ^ 2) := by ring
      linarith
    have hinv : Real.log (δ / (N : ℝ)) = -Real.log ((N : ℝ) / δ) := by
      rw [← Real.log_inv, inv_div]
    have hneg : -n * Δ ^ 2 / (8 * σ ^ 2) = -(n * Δ ^ 2 / (8 * σ ^ 2)) := by ring
    linarith
  have htail : Real.exp (-n * Δ ^ 2 / (8 * σ ^ 2)) ≤ δ / (N : ℝ) := by
    calc
      Real.exp (-n * Δ ^ 2 / (8 * σ ^ 2)) ≤ Real.exp (Real.log (δ / (N : ℝ))) :=
        Real.exp_le_exp.mpr hexp_arg
      _ = δ / (N : ℝ) := Real.exp_log (div_pos hδ0 hNpos)
  calc
    ∑ i : Fin N, err i ≤ ∑ _i : Fin N, (δ / (N : ℝ)) :=
      Finset.sum_le_sum fun i _ => le_trans (herr i) htail
    _ = (N : ℝ) * (δ / (N : ℝ)) := by simp
    _ = δ := mul_div_cancel₀ δ (ne_of_gt hNpos)

/-- **Theorem 4b (Tightness comparison)**: For every `N ≥ 1` and `0 < δ < 1/2`, the boundary
error rate `ε*(N, δ) = 1 - (1 - δ)^(1/N)` satisfies `δ / N ≤ ε*(N, δ) ≤ (-ln(1 - δ)) / N`,
and `symKL(ε*(N, δ)) < ln(N / δ)`. -/
theorem symKL_star_lt_log_ratio {N : ℕ} (hN : 0 < N) {δ : ℝ}
    (hδ0 : 0 < δ) (hδhalf : δ < 1 / 2) :
    δ / (N : ℝ) ≤ 1 - (1 - δ) ^ ((1 : ℝ) / N) ∧
      1 - (1 - δ) ^ ((1 : ℝ) / N) ≤ -Real.log (1 - δ) / (N : ℝ) ∧
      symKL (1 - (1 - δ) ^ ((1 : ℝ) / N)) < Real.log ((N : ℝ) / δ) := by
  have hNpos : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  have h1mδ : 0 < 1 - δ := by linarith
  have hpow_pos : 0 < (1 - δ) ^ ((1 : ℝ) / N) := Real.rpow_pos_of_pos h1mδ _
  have hlo : δ / (N : ℝ) ≤ 1 - (1 - δ) ^ ((1 : ℝ) / N) := by
    have h1m_nn : 0 ≤ 1 - δ / (N : ℝ) := by
      have : δ / (N : ℝ) ≤ δ := div_le_self (le_of_lt hδ0) (by exact_mod_cast hN)
      linarith
    have hbern : 1 - (N : ℝ) * (δ / (N : ℝ)) ≤ (1 - δ / (N : ℝ)) ^ N := by
      have h := one_add_mul_le_pow (a := -(δ / (N : ℝ))) (by linarith) N
      have heq1 : 1 + -(δ / (N : ℝ)) = 1 - δ / (N : ℝ) := by ring
      have heq2 : 1 + (N : ℝ) * -(δ / (N : ℝ)) = 1 - (N : ℝ) * (δ / (N : ℝ)) := by ring
      rw [heq1, heq2] at h
      exact h
    rw [mul_div_cancel₀ _ (ne_of_gt hNpos)] at hbern
    have hrpow := Real.rpow_le_rpow (le_of_lt h1mδ) hbern (div_nonneg zero_le_one (le_of_lt hNpos))
    have hcancel : ((1 - δ / (N : ℝ)) ^ N) ^ ((1 : ℝ) / N) = 1 - δ / (N : ℝ) := by
      rw [← Real.rpow_natCast, ← Real.rpow_mul h1m_nn, mul_one_div_cancel (ne_of_gt hNpos),
        Real.rpow_one]
    linarith
  have hhi : 1 - (1 - δ) ^ ((1 : ℝ) / N) ≤ -Real.log (1 - δ) / (N : ℝ) := by
    have hlog := Real.log_le_sub_one_of_pos hpow_pos
    rw [Real.log_rpow h1mδ] at hlog
    have hrew : (1 : ℝ) / N * Real.log (1 - δ) = -(-Real.log (1 - δ) / N) := by ring
    linarith
  refine ⟨hlo, hhi, ?_⟩
  set εs := 1 - (1 - δ) ^ ((1 : ℝ) / N)
  have hεs_pos : 0 < εs := lt_of_lt_of_le (div_pos hδ0 hNpos) hlo
  have hεs_lt1 : εs < 1 := by dsimp only [εs]; linarith
  have h1mεs : 0 < 1 - εs := sub_pos.mpr hεs_lt1
  have h1m2 : 1 - 2 * εs < 1 := by linarith
  have hratio_lt : (1 - εs) / εs < (N : ℝ) / δ := by
    rw [div_lt_div_iff₀ hεs_pos hδ0]
    have h1 : δ ≤ εs * (N : ℝ) := (div_le_iff₀ hNpos).mp hlo
    have h2 : (1 - εs) * δ < δ := by nlinarith
    linarith
  have hlog_lt : Real.log ((1 - εs) / εs) < Real.log ((N : ℝ) / δ) :=
    Real.log_lt_log (div_pos h1mεs hεs_pos) hratio_lt
  have hlog_pos : 0 < Real.log ((N : ℝ) / δ) := by
    apply Real.log_pos
    rw [one_lt_div hδ0]
    have h1le : (1 : ℝ) ≤ N := by exact_mod_cast hN
    linarith
  have hεs_le_half : εs ≤ 1 / 2 := by
    have h1N : (1 : ℝ) / N ≤ 1 := (div_le_one hNpos).mpr (by exact_mod_cast hN)
    have hge : 1 - δ ≤ (1 - δ) ^ ((1 : ℝ) / N) := by
      simpa using Real.rpow_le_rpow_of_exponent_ge h1mδ (by linarith) h1N
    dsimp only [εs]; linarith
  have hlog_nn : 0 ≤ Real.log ((1 - εs) / εs) := by
    apply Real.log_nonneg
    rw [one_le_div hεs_pos]
    linarith
  unfold symKL
  nlinarith

end Solved.Stats.Screening
