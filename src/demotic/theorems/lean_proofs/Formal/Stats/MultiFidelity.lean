import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.List.Perm.Basic
import Mathlib.Tactic

/-!
# Screening Cascades, Multi-Fidelity Control Variates, Right-Censoring, and Scarf/Lo VoI Bound

Lean 4 / Mathlib formalization of five statements. Attributions and honest scope:

1. `mitten_cascade_ordering`: the cost-ratio ordering rule `c_k / (1 - r_k)` for independent
   sequential filters (Mitten 1960; Smith 1956 rule for sequencing; Simon & Kadane 1975), proved for
   lists via an adjacent-swap exchange argument: a sorted list is no worse than every permutation.
2. `multifidelity_cv_threshold` and `multifidelity_cv_constrained`: the two-model control-variate
   (MFMC) allocation of Peherstorfer, Willcox & Gunzburger (2016). The variance model
   `σ²((1-ρ²)/n₁ + ρ²/n₂)` for `n₁` high-fidelity and `n₂ ≥ n₁` low-fidelity samples is *taken as the
   model* (derived in the paper, not re-derived in Lean). The first theorem minimizes it over all
   positive allocations; the second imposes the constraint `n₂ ≥ n₁` of the estimator and proves that
   the beat-high-fidelity threshold is unchanged.
3. `right_censoring_distortion`: elementary bias identity and variance contraction of `min(Y, c)`.
4. `scarf_lo_expected_improvement_bound`: Scarf (1958) / Lo (1987) distribution-free upper bound
   `E[(Z-Δ)⁺] ≤ (√(Δ²+v) - Δ)/2` for mean-zero `Z` of variance `v`, with `v = σ⁴/(σ²+τ²)` the
   variance of the posterior mean in a Normal-Normal model. `scarf_bound_attained` proves the bound is
   attained by a two-point law; `gaussian_preposterior_variance` derives `v` from precision additivity
   (Normal-Normal conjugacy is cited, not formalized).
5. `cascade_yield_compounding`: Bernoulli's inequality, `1 - x ≤ e^{-x}` and bottleneck bounds.
-/

namespace Formal.Stats.MultiFidelity

open Real
open scoped BigOperators

/-! ## Section 1: Optimal Sequential Screening Cascade (Mitten 1960) -/

/-- A screening cascade stage with positive evaluation cost `cost` and pass probability `pass`. -/
structure Stage where
  cost : ℝ
  pass : ℝ

/-- Validity of a screening stage: positive cost and pass rate strictly in `(0, 1)`. -/
def Stage.Valid (s : Stage) : Prop :=
  0 < s.cost ∧ 0 < s.pass ∧ s.pass < 1

/-- Cost-per-elimination ratio `c / (1 - r)` governing the optimal ordering. -/
noncomputable def Stage.ratio (s : Stage) : ℝ :=
  s.cost / (1 - s.pass)

/-- Expected total screening cost of a sequential filter cascade. -/
def cascadeCost : List Stage → ℝ
  | [] => 0
  | s :: rest => s.cost + s.pass * cascadeCost rest

/-- Cumulative pass probability of a list of stages. -/
def cascadePass : List Stage → ℝ
  | [] => 1
  | s :: rest => s.pass * cascadePass rest

lemma cascadePass_pos : ∀ l : List Stage, (∀ s ∈ l, s.Valid) → 0 < cascadePass l
  | [], _ => one_pos
  | s :: rest, h =>
      mul_pos (h s (List.mem_cons_self ..)).2.1
        (cascadePass_pos rest (fun x hx => h x (List.mem_cons_of_mem _ hx)))

lemma cascadeCost_append (l₁ l₂ : List Stage) :
    cascadeCost (l₁ ++ l₂) = cascadeCost l₁ + cascadePass l₁ * cascadeCost l₂ := by
  induction l₁ with
  | nil => simp [cascadeCost, cascadePass]
  | cons s rest ih =>
      simp only [List.cons_append, cascadeCost, cascadePass, ih]
      ring

lemma cascadeCost_swap_gap (l₁ l₂ : List Stage) (a b : Stage) :
    cascadeCost (l₁ ++ b :: a :: l₂) - cascadeCost (l₁ ++ a :: b :: l₂) =
      cascadePass l₁ * (b.cost * (1 - a.pass) - a.cost * (1 - b.pass)) := by
  rw [cascadeCost_append, cascadeCost_append]
  simp only [cascadeCost]
  ring

lemma cascadeCost_pull_front (a : Stage) (u v : List Stage) (ha : a.Valid)
    (hu : ∀ x ∈ u, x.Valid ∧ a.ratio ≤ x.ratio) :
    cascadeCost (a :: (u ++ v)) ≤ cascadeCost (u ++ a :: v) := by
  induction u with
  | nil => simp
  | cons x rest ih =>
      have hx_valid := (hu x (List.mem_cons_self ..)).1
      have hx_le := (hu x (List.mem_cons_self ..)).2
      have hrest : ∀ y ∈ rest, y.Valid ∧ a.ratio ≤ y.ratio :=
        fun y hy => hu y (List.mem_cons_of_mem _ hy)
      have h1 : cascadeCost (a :: (rest ++ v)) ≤ cascadeCost (rest ++ a :: v) := ih hrest
      have hstep1 : cascadeCost (x :: a :: (rest ++ v)) ≤ cascadeCost (x :: (rest ++ a :: v)) := by
        change x.cost + x.pass * cascadeCost (a :: (rest ++ v)) ≤
          x.cost + x.pass * cascadeCost (rest ++ a :: v)
        have hx_pos : 0 < x.pass := hx_valid.2.1
        linarith [mul_le_mul_of_nonneg_left h1 (le_of_lt hx_pos)]
      have hswap : cascadeCost (a :: x :: (rest ++ v)) ≤ cascadeCost (x :: a :: (rest ++ v)) := by
        have hgap := cascadeCost_swap_gap [] (rest ++ v) a x
        simp only [List.nil_append, cascadePass, one_mul] at hgap
        have ha_rem : 0 < 1 - a.pass := by linarith [ha.2.2]
        have hx_rem : 0 < 1 - x.pass := by linarith [hx_valid.2.2]
        unfold Stage.ratio at hx_le
        rw [div_le_div_iff₀ ha_rem hx_rem] at hx_le
        linarith
      exact le_trans hswap hstep1

/-- Cost-ratio rule (Mitten 1960): for independent sequential filters with valid stages, a list sorted by
increasing `c / (1 - r)` costs no more than any permutation of it, and the adjacent-swap cost
difference is `P_prefix (c_b (1 - r_a) - c_a (1 - r_b))`. -/
theorem mitten_cascade_ordering :
    -- (1) adjacent-swap cost-difference identity
    (∀ (l₁ l₂ : List Stage) (a b : Stage),
      cascadeCost (l₁ ++ b :: a :: l₂) - cascadeCost (l₁ ++ a :: b :: l₂) =
        cascadePass l₁ * (b.cost * (1 - a.pass) - a.cost * (1 - b.pass))) ∧
    -- (2) Global optimality across ALL permutations of a valid stage list
    (∀ (l l' : List Stage),
      (∀ s ∈ l, s.Valid) →
      l.Pairwise (fun a b => a.ratio ≤ b.ratio) →
      l.Perm l' →
      cascadeCost l ≤ cascadeCost l') := by
  refine ⟨cascadeCost_swap_gap, ?_⟩
  intro l
  induction l with
  | nil =>
      intro l' _ _ hperm
      rw [List.Perm.nil_eq hperm]
  | cons a rest ih =>
      intro l' hvalid hsorted hperm
      have ha_valid : a.Valid := hvalid a (List.mem_cons_self ..)
      have hrest_valid : ∀ s ∈ rest, s.Valid :=
        fun s hs => hvalid s (List.mem_cons_of_mem _ hs)
      rw [List.pairwise_cons] at hsorted
      obtain ⟨ha_le_rest, hrest_sorted⟩ := hsorted
      have ha_mem : a ∈ l' := hperm.subset (List.mem_cons_self ..)
      obtain ⟨u, v, hl'_eq⟩ := List.append_of_mem ha_mem
      have hu_prop : ∀ x ∈ u, x.Valid ∧ a.ratio ≤ x.ratio := by
        intro x hx
        have hperm_uv : rest.Perm (u ++ v) := by
          have h1 : (a :: rest).Perm (a :: (u ++ v)) := by
            rw [hl'_eq] at hperm
            exact hperm.trans List.perm_middle
          exact h1.cons_inv
        have hx_rest : x ∈ rest := hperm_uv.symm.subset (List.mem_append_left v hx)
        exact ⟨hrest_valid x hx_rest, ha_le_rest x hx_rest⟩
      have hpull : cascadeCost (a :: (u ++ v)) ≤ cascadeCost l' := by
        rw [hl'_eq]
        exact cascadeCost_pull_front a u v ha_valid hu_prop
      have hperm_rest : rest.Perm (u ++ v) := by
        have h1 : (a :: rest).Perm (a :: (u ++ v)) := by
          rw [hl'_eq] at hperm
          exact hperm.trans List.perm_middle
        exact h1.cons_inv
      have hih : cascadeCost rest ≤ cascadeCost (u ++ v) :=
        ih (u ++ v) hrest_valid hrest_sorted hperm_rest
      have hcons_le : cascadeCost (a :: rest) ≤ cascadeCost (a :: (u ++ v)) := by
        simp only [cascadeCost]
        linarith [mul_le_mul_of_nonneg_left hih (le_of_lt ha_valid.2.1)]
      exact le_trans hcons_le hpull

/-! ## Section 2: Multi-Fidelity Control-Variate Variance & Cost-Ratio Threshold -/

/-- Two-model control-variate allocation (Peherstorfer–Willcox–Gunzburger 2016). *Model*: the variance
of the estimator with `n₁` high-fidelity and `n₂` low-fidelity samples is `σ²((1-ρ²)/n₁ + ρ²/n₂)` and
the cost is `n₁ c_X + n₂ c_Y = B`. Clause (1) minimizes over *all* positive allocations by
Cauchy-Schwarz (without the estimator's constraint `n₂ ≥ n₁`, see `multifidelity_cv_constrained`),
(2) shows the minimum is attained, (3) gives the beat-high-fidelity threshold for that minimum. -/
theorem multifidelity_cv_threshold (σXsq cX cY B ρ : ℝ)
    (hσ : 0 < σXsq) (hcX : 0 < cX) (hcY : 0 < cY) (hB : 0 < B)
    (hρ_ne : ρ ≠ 0) (hρ_lt : ρ ^ 2 < 1) :
    let s := √(1 - ρ ^ 2)
    let mfMinVar := (σXsq / B) * (√(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2)) ^ 2
    let hfVar := σXsq * cX / B
    -- (1) Cauchy-Schwarz lower bound over ALL positive allocations (n₁, n₂) with n₁ cX + n₂ cY = B
    (∀ n₁ n₂ : ℝ, 0 < n₁ → 0 < n₂ → n₁ * cX + n₂ * cY = B →
      mfMinVar ≤ σXsq * ((1 - ρ ^ 2) / n₁ + ρ ^ 2 / n₂)) ∧
    -- (2) attainment by optimal allocation n₁*, n₂* with ratio √((cX/cY) ρ² / (1 - ρ²))
    (let D := √(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2)
     let n₁Star := B * √((1 - ρ ^ 2) / cX) / D
     let n₂Star := B * √(ρ ^ 2 / cY) / D
     0 < n₁Star ∧ 0 < n₂Star ∧
     n₁Star * cX + n₂Star * cY = B ∧
     σXsq * ((1 - ρ ^ 2) / n₁Star + ρ ^ 2 / n₂Star) = mfMinVar) ∧
    -- (3) threshold: MFMC beats pure HF iff c_Y / c_X < (1 - s) / (1 + s)
    (mfMinVar < hfVar ↔ cY / cX < (1 - s) / (1 + s)) := by
  intro s mfMinVar hfVar
  have h1ρ : 0 < 1 - ρ ^ 2 := by linarith
  have hρ2 : 0 < ρ ^ 2 := sq_pos_of_ne_zero hρ_ne
  have hs_pos : 0 < s := Real.sqrt_pos.mpr h1ρ
  have hs_sq : s ^ 2 = 1 - ρ ^ 2 := Real.sq_sqrt (le_of_lt h1ρ)
  have hs_lt1 : s < 1 := by nlinarith [hs_sq, hρ2, hs_pos]
  refine ⟨?_, ?_, ?_⟩
  · intro n₁ n₂ hn₁ hn₂ hbud
    unfold mfMinVar
    -- Cauchy-Schwarz: (√(cX (1-ρ²)) + √(cY ρ²))² ≤ (n₁ cX + n₂ cY) * ((1-ρ²)/n₁ + ρ²/n₂)
    set a₁ := √(n₁ * cX)
    set a₂ := √(n₂ * cY)
    set b₁ := √((1 - ρ ^ 2) / n₁)
    set b₂ := √(ρ ^ 2 / n₂)
    have hcs : (a₁ * b₁ + a₂ * b₂) ^ 2 ≤ (a₁ ^ 2 + a₂ ^ 2) * (b₁ ^ 2 + b₂ ^ 2) := by
      nlinarith [sq_nonneg (a₁ * b₂ - a₂ * b₁)]
    have ha1_sq : a₁ ^ 2 = n₁ * cX := Real.sq_sqrt (by positivity)
    have ha2_sq : a₂ ^ 2 = n₂ * cY := Real.sq_sqrt (by positivity)
    have hb1_sq : b₁ ^ 2 = (1 - ρ ^ 2) / n₁ := Real.sq_sqrt (by positivity)
    have hb2_sq : b₂ ^ 2 = ρ ^ 2 / n₂ := Real.sq_sqrt (by positivity)
    have hprod1 : a₁ * b₁ = √(cX * (1 - ρ ^ 2)) := by
      unfold a₁ b₁
      rw [← Real.sqrt_mul (by positivity)]
      congr 1; field_simp [ne_of_gt hn₁]
    have hprod2 : a₂ * b₂ = √(cY * ρ ^ 2) := by
      unfold a₂ b₂
      rw [← Real.sqrt_mul (by positivity)]
      congr 1; field_simp [ne_of_gt hn₂]
    rw [hprod1, hprod2, ha1_sq, ha2_sq, hb1_sq, hb2_sq, hbud] at hcs
    have hdiv : (√(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2)) ^ 2 / B ≤ (1 - ρ ^ 2) / n₁ + ρ ^ 2 / n₂ :=
      (div_le_iff₀' hB).mpr hcs
    have hmul := mul_le_mul_of_nonneg_left hdiv (le_of_lt hσ)
    linarith [mul_div_assoc σXsq ((√(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2)) ^ 2) B,
      div_mul_eq_mul_div σXsq B ((√(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2)) ^ 2)]
  · dsimp only
    set D := √(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2)
    have hD_pos : 0 < D := add_pos (Real.sqrt_pos.mpr (mul_pos hcX h1ρ))
      (Real.sqrt_pos.mpr (mul_pos hcY hρ2))
    have hrt1 : 0 < √((1 - ρ ^ 2) / cX) := Real.sqrt_pos.mpr (div_pos h1ρ hcX)
    have hrt2 : 0 < √(ρ ^ 2 / cY) := Real.sqrt_pos.mpr (div_pos hρ2 hcY)
    have hmul1 : √((1 - ρ ^ 2) / cX) * cX = √(cX * (1 - ρ ^ 2)) := by
      rw [Real.sqrt_div (le_of_lt h1ρ), Real.sqrt_mul (le_of_lt hcX)]
      have hsq : (√cX) ^ 2 = cX := Real.sq_sqrt (le_of_lt hcX)
      field_simp [ne_of_gt (Real.sqrt_pos.mpr hcX)]
      nlinarith [hsq]
    have hmul2 : √(ρ ^ 2 / cY) * cY = √(cY * ρ ^ 2) := by
      rw [Real.sqrt_div (le_of_lt hρ2), Real.sqrt_mul (le_of_lt hcY)]
      have hsq : (√cY) ^ 2 = cY := Real.sq_sqrt (le_of_lt hcY)
      field_simp [ne_of_gt (Real.sqrt_pos.mpr hcY)]
      nlinarith [hsq]
    have hdiv1 : (1 - ρ ^ 2) / √((1 - ρ ^ 2) / cX) = √(cX * (1 - ρ ^ 2)) := by
      rw [div_eq_iff (ne_of_gt hrt1)]
      rw [← Real.sqrt_mul (by positivity)]
      have hrew : cX * (1 - ρ ^ 2) * ((1 - ρ ^ 2) / cX) = (1 - ρ ^ 2) ^ 2 := by
        field_simp [ne_of_gt hcX]
      rw [hrew, Real.sqrt_sq (le_of_lt h1ρ)]
    have hdiv2 : ρ ^ 2 / √(ρ ^ 2 / cY) = √(cY * ρ ^ 2) := by
      rw [div_eq_iff (ne_of_gt hrt2)]
      rw [← Real.sqrt_mul (by positivity)]
      have hrew : cY * ρ ^ 2 * (ρ ^ 2 / cY) = (ρ ^ 2) ^ 2 := by
        field_simp [ne_of_gt hcY]
      rw [hrew, Real.sqrt_sq (le_of_lt hρ2)]
    refine ⟨div_pos (mul_pos hB hrt1) hD_pos, div_pos (mul_pos hB hrt2) hD_pos, ?_, ?_⟩
    · calc B * √((1 - ρ ^ 2) / cX) / D * cX + B * √(ρ ^ 2 / cY) / D * cY
          = B * (√((1 - ρ ^ 2) / cX) * cX + √(ρ ^ 2 / cY) * cY) / D := by ring
        _ = B * D / D := by rw [hmul1, hmul2]
        _ = B := mul_div_cancel_right₀ B (ne_of_gt hD_pos)
    · unfold mfMinVar
      have h1 : (1 - ρ ^ 2) / (B * √((1 - ρ ^ 2) / cX) / D) = D * √(cX * (1 - ρ ^ 2)) / B := by
        rw [← hdiv1]
        field_simp [ne_of_gt hB, ne_of_gt hrt1, ne_of_gt hD_pos]
      have h2 : ρ ^ 2 / (B * √(ρ ^ 2 / cY) / D) = D * √(cY * ρ ^ 2) / B := by
        rw [← hdiv2]
        field_simp [ne_of_gt hB, ne_of_gt hrt2, ne_of_gt hD_pos]
      rw [h1, h2]
      have hsum : D * √(cX * (1 - ρ ^ 2)) / B + D * √(cY * ρ ^ 2) / B = D ^ 2 / B := by
        unfold D; ring
      rw [hsum]
      ring
  · unfold mfMinVar hfVar
    have hcoef : 0 < σXsq / B := div_pos hσ hB
    have hiff1 : (σXsq / B) * (√(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2)) ^ 2 < σXsq * cX / B ↔
        (√(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2)) ^ 2 < cX := by
      have hrhs : σXsq * cX / B = (σXsq / B) * cX := by ring
      rw [hrhs, mul_lt_mul_iff_right₀ hcoef]
    rw [hiff1]
    have hrtX_pos : 0 < √cX := Real.sqrt_pos.mpr hcX
    have hrtY_pos : 0 < √cY := Real.sqrt_pos.mpr hcY
    have hsum_pos : 0 < √(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2) := by positivity
    have hiff2 : (√(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2)) ^ 2 < cX ↔
        √(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2) < √cX := by
      have hcX_sq : (√cX) ^ 2 = cX := Real.sq_sqrt (le_of_lt hcX)
      constructor
      · intro h; nlinarith [hcX_sq, hsum_pos, hrtX_pos]
      · intro h; nlinarith [hcX_sq, hsum_pos, hrtX_pos]
    rw [hiff2, Real.sqrt_mul (le_of_lt hcX), Real.sqrt_mul (le_of_lt hcY)]
    have hrt_ρ2 : √(ρ ^ 2) = |ρ| := Real.sqrt_sq_eq_abs ρ
    rw [hrt_ρ2]
    have habs_pos : 0 < |ρ| := abs_pos.mpr hρ_ne
    have h1s_pos : 0 < 1 - s := by linarith
    have h1ps_pos : 0 < 1 + s := by linarith
    have hρsq_fact : (1 - s) * (1 + s) = ρ ^ 2 := by nlinarith [hs_sq]
    constructor
    · intro hlt
      have h1 : √cY * |ρ| < √cX * (1 - s) := by linarith
      have hsq : (√cY * |ρ|) ^ 2 < (√cX * (1 - s)) ^ 2 := by
        nlinarith [mul_pos hrtY_pos habs_pos, mul_pos hrtX_pos h1s_pos]
      rw [mul_pow, mul_pow, Real.sq_sqrt (le_of_lt hcY), Real.sq_sqrt (le_of_lt hcX), sq_abs] at hsq
      rw [div_lt_div_iff₀ hcX h1ps_pos]
      nlinarith [hsq, hρsq_fact, h1s_pos]
    · intro hlt
      rw [div_lt_div_iff₀ hcX h1ps_pos] at hlt
      have hsq : cY * ρ ^ 2 < cX * (1 - s) ^ 2 := by nlinarith [hlt, hρsq_fact, h1s_pos]
      have hsq' : (√cY * |ρ|) ^ 2 < (√cX * (1 - s)) ^ 2 := by
        rw [mul_pow, mul_pow, Real.sq_sqrt (le_of_lt hcY), Real.sq_sqrt (le_of_lt hcX), sq_abs]
        exact hsq
      have hlin : √cY * |ρ| < √cX * (1 - s) := by
        nlinarith [hsq', mul_pos hrtY_pos habs_pos, mul_pos hrtX_pos h1s_pos]
      linarith

/-- Constrained MFMC (the estimator of Peherstorfer–Willcox–Gunzburger 2016 needs `n₂ ≥ n₁`).
A feasible allocation `0 < n₁ ≤ n₂` on the budget beats pure high-fidelity Monte Carlo
(`σ² c_X / B`, no low-fidelity samples) iff `c_Y / c_X < (1 - s)/(1 + s)`: the constraint is inactive
in the region where multi-fidelity wins, so the threshold of `multifidelity_cv_threshold` is
unchanged. -/
theorem multifidelity_cv_constrained (σXsq cX cY B ρ : ℝ)
    (hσ : 0 < σXsq) (hcX : 0 < cX) (hcY : 0 < cY) (hB : 0 < B)
    (hρ_ne : ρ ≠ 0) (hρ_lt : ρ ^ 2 < 1) :
    let s := √(1 - ρ ^ 2)
    (∃ n₁ n₂ : ℝ, 0 < n₁ ∧ n₁ ≤ n₂ ∧ n₁ * cX + n₂ * cY = B ∧
        σXsq * ((1 - ρ ^ 2) / n₁ + ρ ^ 2 / n₂) < σXsq * cX / B) ↔
      cY / cX < (1 - s) / (1 + s) := by
  intro s
  obtain ⟨hlb, hatt, hiff⟩ := multifidelity_cv_threshold σXsq cX cY B ρ hσ hcX hcY hB hρ_ne hρ_lt
  have h1ρ : 0 < 1 - ρ ^ 2 := by linarith
  have hρ2 : 0 < ρ ^ 2 := sq_pos_of_ne_zero hρ_ne
  have hs_pos : 0 < s := Real.sqrt_pos.mpr h1ρ
  have hs_sq : s ^ 2 = 1 - ρ ^ 2 := Real.sq_sqrt (le_of_lt h1ρ)
  have hs_lt1 : s < 1 := by nlinarith [hs_sq, hρ2, hs_pos]
  constructor
  · rintro ⟨n₁, n₂, hn₁, hn12, hbud, hlt⟩
    have hn₂ : 0 < n₂ := lt_of_lt_of_le hn₁ hn12
    have h := hlb n₁ n₂ hn₁ hn₂ hbud
    exact hiff.mp (lt_of_le_of_lt h hlt)
  · intro hthr
    have hmf := hiff.mpr hthr
    obtain ⟨hp1, hp2, hbud, hval⟩ := hatt
    refine ⟨_, _, hp1, ?_, hbud, by rw [hval]; exact hmf⟩
    -- feasibility n₁* ≤ n₂*: (1 - ρ²) c_Y ≤ ρ² c_X follows from the threshold
    have h1ps : 0 < 1 + s := by linarith
    have h1ms : 0 < 1 - s := by linarith
    rw [div_lt_div_iff₀ hcX h1ps] at hthr
    have hkey : (1 - ρ ^ 2) * cY ≤ ρ ^ 2 * cX := by
      have hρ' : ρ ^ 2 = (1 - s) * (1 + s) := by nlinarith [hs_sq]
      have h2 : cY * (1 + s) ^ 2 < (1 - s) * (1 + s) * cX := by nlinarith [hthr, h1ps]
      have h3 : s ^ 2 * cY ≤ (1 + s) ^ 2 * cY := by
        apply mul_le_mul_of_nonneg_right _ hcY.le
        nlinarith
      rw [← hs_sq, hρ']
      nlinarith [h2, h3]
    have hrt : √((1 - ρ ^ 2) / cX) ≤ √(ρ ^ 2 / cY) := by
      apply Real.sqrt_le_sqrt
      rw [div_le_div_iff₀ hcX hcY]
      nlinarith [hkey]
    have hD : 0 < √(cX * (1 - ρ ^ 2)) + √(cY * ρ ^ 2) :=
      add_pos (Real.sqrt_pos.mpr (mul_pos hcX h1ρ)) (Real.sqrt_pos.mpr (mul_pos hcY hρ2))
    exact div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left hrt hB.le) hD.le

/-! ## Section 3: Right-Censoring Bias & 1-Lipschitz Variance Contraction -/

/-- Right-censoring at `c`: `E[Y] - E[min(Y,c)] = E[(Y-c)⁺] ≥ 0` and `Var(min(Y,c)) ≤ Var(Y)`, strictly when two
positive-weight points straddle `c`. Elementary. -/
theorem right_censoring_distortion {ι : Type*} (s : Finset ι)
    (w y : ι → ℝ) (c : ℝ) (hw_nn : ∀ i ∈ s, 0 ≤ w i) (hw_sum : ∑ i ∈ s, w i = 1) :
    let yc : ι → ℝ := fun i => min (y i) c
    let μ := ∑ i ∈ s, w i * y i
    let μc := ∑ i ∈ s, w i * yc i
    let varY := ∑ i ∈ s, w i * (y i - μ) ^ 2
    let varYc := ∑ i ∈ s, w i * (yc i - μc) ^ 2
    -- (1) bias identity: E[Y] - E[min(Y, c)] = E[max(Y - c, 0)] ≥ 0
    (μ - μc = ∑ i ∈ s, w i * max (y i - c) 0 ∧ 0 ≤ μ - μc) ∧
    -- (2) pairwise variance identity and 1-Lipschitz contraction: Var(min(Y, c)) ≤ Var(Y)
    (varYc ≤ varY) ∧
    -- (3) Strict contraction whenever two supported points straddle the censoring threshold c
    ((∃ i ∈ s, ∃ j ∈ s, 0 < w i ∧ 0 < w j ∧ y i < c ∧ c < y j) → varYc < varY) := by
  intro yc μ μc varY varYc
  have hbias_term : ∀ i : ι, y i - yc i = max (y i - c) 0 := by
    intro i; unfold yc
    rcases le_total (y i) c with h | h
    · rw [min_eq_left h, max_eq_right (by linarith)]; ring
    · rw [min_eq_right h, max_eq_left (by linarith)]
  have hbias : μ - μc = ∑ i ∈ s, w i * max (y i - c) 0 := by
    unfold μ μc
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [← mul_sub, hbias_term i]
  have hbias_nn : 0 ≤ μ - μc := by
    rw [hbias]
    exact Finset.sum_nonneg (fun i hi => mul_nonneg (hw_nn i hi) (le_max_right _ _))
  -- pairwise variance identity: 2 * Var(f) = ∑_{i,j} w_i w_j (f_i - f_j)²
  have hpair_var : ∀ f : ι → ℝ,
      2 * (∑ i ∈ s, w i * (f i - ∑ k ∈ s, w k * f k) ^ 2) =
        ∑ i ∈ s, ∑ j ∈ s, w i * w j * (f i - f j) ^ 2 := by
    intro f
    set mf := ∑ k ∈ s, w k * f k
    have hzero : ∑ i ∈ s, w i * (f i - mf) = 0 := by
      have h1 : ∑ i ∈ s, w i * (f i - mf) = (∑ i ∈ s, w i * f i) - (∑ i ∈ s, w i) * mf := by
        rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl (fun i _ => by ring)
      rw [h1, hw_sum, one_mul]; ring
    have hexp : ∑ i ∈ s, ∑ j ∈ s, w i * w j * (f i - f j) ^ 2 =
        ∑ i ∈ s, ∑ j ∈ s,
          (w i * w j * (f i - mf) ^ 2 + w i * w j * (f j - mf) ^ 2 -
            2 * (w i * (f i - mf)) * (w j * (f j - mf))) := by
      refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => by ring))
    rw [hexp]
    have hsplit : ∑ i ∈ s, ∑ j ∈ s,
        (w i * w j * (f i - mf) ^ 2 + w i * w j * (f j - mf) ^ 2 -
          2 * (w i * (f i - mf)) * (w j * (f j - mf))) =
        (∑ i ∈ s, ∑ j ∈ s, w i * w j * (f i - mf) ^ 2) +
        (∑ i ∈ s, ∑ j ∈ s, w i * w j * (f j - mf) ^ 2) -
        2 * (∑ i ∈ s, w i * (f i - mf)) * (∑ j ∈ s, w j * (f j - mf)) := by
      simp_rw [Finset.sum_sub_distrib, Finset.sum_add_distrib]
      congr 1
      have hcross : ∑ i ∈ s, ∑ j ∈ s, 2 * (w i * (f i - mf)) * (w j * (f j - mf)) =
          2 * (∑ i ∈ s, w i * (f i - mf)) * (∑ j ∈ s, w j * (f j - mf)) := by
        rw [mul_assoc, Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        rw [Finset.mul_sum, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun j _ => by ring)
      exact hcross
    rw [hsplit, hzero, mul_zero, sub_zero]
    have hs1 : ∑ i ∈ s, ∑ j ∈ s, w i * w j * (f i - mf) ^ 2 =
        ∑ i ∈ s, w i * (f i - mf) ^ 2 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      calc ∑ j ∈ s, w i * w j * (f i - mf) ^ 2
          = (∑ j ∈ s, w j) * (w i * (f i - mf) ^ 2) := by
              rw [Finset.sum_mul]; exact Finset.sum_congr rfl (fun j _ => by ring)
        _ = w i * (f i - mf) ^ 2 := by rw [hw_sum, one_mul]
    have hs2 : ∑ i ∈ s, ∑ j ∈ s, w i * w j * (f j - mf) ^ 2 =
        ∑ j ∈ s, w j * (f j - mf) ^ 2 := by
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun j _ => ?_)
      calc ∑ i ∈ s, w i * w j * (f j - mf) ^ 2
          = (∑ i ∈ s, w i) * (w j * (f j - mf) ^ 2) := by
              rw [Finset.sum_mul]; exact Finset.sum_congr rfl (fun i _ => by ring)
        _ = w j * (f j - mf) ^ 2 := by rw [hw_sum, one_mul]
    rw [hs1, hs2]
    ring
  -- 1-Lipschitz property of min(·, c): (min a c - min b c)² ≤ (a - b)²
  have hlip : ∀ a b : ℝ, (min a c - min b c) ^ 2 ≤ (a - b) ^ 2 := by
    intro a b
    rcases le_total a c with ha | ha <;> rcases le_total b c with hb | hb
    · rw [min_eq_left ha, min_eq_left hb]
    · rw [min_eq_left ha, min_eq_right hb]; nlinarith
    · rw [min_eq_right ha, min_eq_left hb]; nlinarith
    · rw [min_eq_right ha, min_eq_right hb, sub_self, zero_pow two_ne_zero]; exact sq_nonneg _
  have hle_sum : ∑ i ∈ s, ∑ j ∈ s, w i * w j * (yc i - yc j) ^ 2 ≤
      ∑ i ∈ s, ∑ j ∈ s, w i * w j * (y i - y j) ^ 2 := by
    refine Finset.sum_le_sum (fun i hi => Finset.sum_le_sum (fun j hj => ?_))
    exact mul_le_mul_of_nonneg_left (hlip (y i) (y j)) (mul_nonneg (hw_nn i hi) (hw_nn j hj))
  refine ⟨⟨hbias, hbias_nn⟩, ?_, ?_⟩
  · have h1 := hpair_var yc
    have h2 := hpair_var y
    linarith [h1, h2, hle_sum]
  · rintro ⟨i₀, hi₀, j₀, hj₀, hwi₀, hwj₀, hyi₀, hyj₀⟩
    have hstrict_pair : w i₀ * w j₀ * (yc i₀ - yc j₀) ^ 2 < w i₀ * w j₀ * (y i₀ - y j₀) ^ 2 := by
      have hsq_lt : (yc i₀ - yc j₀) ^ 2 < (y i₀ - y j₀) ^ 2 := by
        unfold yc
        rw [min_eq_left (le_of_lt hyi₀), min_eq_right (le_of_lt hyj₀)]
        nlinarith
      exact mul_lt_mul_of_pos_left hsq_lt (mul_pos hwi₀ hwj₀)
    have hinner_lt : ∑ j ∈ s, w i₀ * w j * (yc i₀ - yc j) ^ 2 <
        ∑ j ∈ s, w i₀ * w j * (y i₀ - y j) ^ 2 :=
      Finset.sum_lt_sum (fun j hj => mul_le_mul_of_nonneg_left (hlip (y i₀) (y j))
        (mul_nonneg (hw_nn i₀ hi₀) (hw_nn j hj))) ⟨j₀, hj₀, hstrict_pair⟩
    have houter_lt : ∑ i ∈ s, ∑ j ∈ s, w i * w j * (yc i - yc j) ^ 2 <
        ∑ i ∈ s, ∑ j ∈ s, w i * w j * (y i - y j) ^ 2 :=
      Finset.sum_lt_sum (fun i hi => Finset.sum_le_sum (fun j hj =>
        mul_le_mul_of_nonneg_left (hlip (y i) (y j)) (mul_nonneg (hw_nn i hi) (hw_nn j hj))))
        ⟨i₀, hi₀, hinner_lt⟩
    have h1 := hpair_var yc
    have h2 := hpair_var y
    linarith

/-! ## Section 4: Bayesian VoI Variance Reduction & Distribution-Free Scarf/Lo Bound -/

/-- Scarf (1958) / Lo (1987) distribution-free bound. For a finite law with mean `0` and variance
`σ̃² = σ⁴/(σ²+τ²)` (the Normal-Normal variance reduction, see `gaussian_preposterior_variance`),
`E[(Z-Δ)⁺] ≤ (√(Δ²+σ̃²) - Δ)/2 ≤ σ̃/2`. Attainment: `scarf_bound_attained`. Clause (1) is algebra
about the defined quantities `σpostSq`, `σtildeSq`. -/
theorem scarf_lo_expected_improvement_bound {ι : Type*} (s : Finset ι)
    (σsq τsq Δ : ℝ) (hσ : 0 < σsq) (hτ : 0 < τsq) (hΔ : 0 ≤ Δ)
    (w Z : ι → ℝ) (hw_nn : ∀ i ∈ s, 0 ≤ w i) (hw_sum : ∑ i ∈ s, w i = 1)
    (hmean : ∑ i ∈ s, w i * Z i = 0)
    (hvar : ∑ i ∈ s, w i * (Z i) ^ 2 = σsq ^ 2 / (σsq + τsq)) :
    let σpostSq := σsq * τsq / (σsq + τsq)
    let σtildeSq := σsq ^ 2 / (σsq + τsq)
    -- (1) posterior variance reduction identity and strict bounds
    (σsq - σpostSq = σtildeSq ∧ 0 < σtildeSq ∧ σtildeSq < σsq ∧ σtildeSq < σsq ^ 2 / τsq) ∧
    -- (2) distribution-free VoI / expected-improvement upper ceiling
    (∑ i ∈ s, w i * max (Z i - Δ) 0 ≤ (√(Δ ^ 2 + σtildeSq) - Δ) / 2) ∧
    -- (3) Rationalized ceiling and σ̃ / 2 bound
    ((√(Δ ^ 2 + σtildeSq) - Δ) / 2 = σtildeSq / (2 * (√(Δ ^ 2 + σtildeSq) + Δ)) ∧
     ∑ i ∈ s, w i * max (Z i - Δ) 0 ≤ √σtildeSq / 2) := by
  intro σpostSq σtildeSq
  have hden : 0 < σsq + τsq := by positivity
  have hred : σsq - σpostSq = σtildeSq := by
    unfold σpostSq σtildeSq
    field_simp [ne_of_gt hden]
    ring
  have hst_pos : 0 < σtildeSq := div_pos (sq_pos_of_pos hσ) hden
  have hst_lt_σ : σtildeSq < σsq := by
    unfold σtildeSq; rw [div_lt_iff₀ hden]; nlinarith
  have hst_lt_τ : σtildeSq < σsq ^ 2 / τsq := by
    unfold σtildeSq
    exact div_lt_div_of_pos_left (sq_pos_of_pos hσ) hτ (by linarith)
  -- Key identity: max(x, 0) = (x + |x|) / 2
  have hmax_id : ∀ x : ℝ, max x 0 = (x + |x|) / 2 := by
    intro x
    rcases le_total x 0 with h | h
    · rw [max_eq_right h, abs_of_nonpos h]; ring
    · rw [max_eq_left h, abs_of_nonneg h]; ring
  have hvoi_split : ∑ i ∈ s, w i * max (Z i - Δ) 0 =
      ((∑ i ∈ s, w i * |Z i - Δ|) - Δ) / 2 := by
    have h1 : ∑ i ∈ s, w i * max (Z i - Δ) 0 =
        ((∑ i ∈ s, w i * (Z i - Δ)) + ∑ i ∈ s, w i * |Z i - Δ|) / 2 := by
      rw [← Finset.sum_add_distrib, Finset.sum_div]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [hmax_id]; ring
    have h2 : ∑ i ∈ s, w i * (Z i - Δ) = -Δ := by
      have ha : ∑ i ∈ s, w i * (Z i - Δ) = (∑ i ∈ s, w i * Z i) - (∑ i ∈ s, w i) * Δ := by
        rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl (fun i _ => by ring)
      rw [ha, hmean, hw_sum, one_mul]; ring
    rw [h1, h2]; ring
  -- Second moment of Z - Δ equals Δ² + σtildeSq
  have hsec : ∑ i ∈ s, w i * (Z i - Δ) ^ 2 = Δ ^ 2 + σtildeSq := by
    have h1 : ∑ i ∈ s, w i * (Z i - Δ) ^ 2 =
        (∑ i ∈ s, w i * (Z i) ^ 2) - 2 * Δ * (∑ i ∈ s, w i * Z i) + Δ ^ 2 * (∑ i ∈ s, w i) := by
      calc ∑ i ∈ s, w i * (Z i - Δ) ^ 2
          = ∑ i ∈ s, (w i * (Z i) ^ 2 - 2 * Δ * (w i * Z i) + Δ ^ 2 * w i) :=
              Finset.sum_congr rfl (fun i _ => by ring)
        _ = (∑ i ∈ s, w i * (Z i) ^ 2) - 2 * Δ * (∑ i ∈ s, w i * Z i) + Δ ^ 2 * (∑ i ∈ s, w i) := by
              rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    rw [h1, hvar, hmean, hw_sum]
    ring
  -- Cauchy-Schwarz: (∑ w_i |Z_i - Δ|)² ≤ (∑ w_i) * (∑ w_i (Z_i - Δ)²) = Δ² + σtildeSq
  have habs_le : ∑ i ∈ s, w i * |Z i - Δ| ≤ √(Δ ^ 2 + σtildeSq) := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq s (fun i => √(w i)) (fun i => √(w i) * |Z i - Δ|)
    have hlhs : ∑ i ∈ s, √(w i) * (√(w i) * |Z i - Δ|) = ∑ i ∈ s, w i * |Z i - Δ| := by
      refine Finset.sum_congr rfl (fun i hi => ?_)
      rw [← mul_assoc, Real.mul_self_sqrt (hw_nn i hi)]
    have hr1 : ∑ i ∈ s, (√(w i)) ^ 2 = 1 := by
      calc ∑ i ∈ s, (√(w i)) ^ 2 = ∑ i ∈ s, w i :=
              Finset.sum_congr rfl (fun i hi => Real.sq_sqrt (hw_nn i hi))
        _ = 1 := hw_sum
    have hr2 : ∑ i ∈ s, (√(w i) * |Z i - Δ|) ^ 2 = Δ ^ 2 + σtildeSq := by
      rw [← hsec]
      refine Finset.sum_congr rfl (fun i hi => ?_)
      rw [mul_pow, Real.sq_sqrt (hw_nn i hi), sq_abs]
    rw [hlhs, hr1, hr2, one_mul] at hcs
    have hsq_rt : (√(Δ ^ 2 + σtildeSq)) ^ 2 = Δ ^ 2 + σtildeSq := Real.sq_sqrt (by positivity)
    have hsum_nn : 0 ≤ ∑ i ∈ s, w i * |Z i - Δ| :=
      Finset.sum_nonneg (fun i hi => mul_nonneg (hw_nn i hi) (abs_nonneg _))
    nlinarith [hcs, hsq_rt, hsum_nn, Real.sqrt_nonneg (Δ ^ 2 + σtildeSq)]
  have hvoi_ub : ∑ i ∈ s, w i * max (Z i - Δ) 0 ≤ (√(Δ ^ 2 + σtildeSq) - Δ) / 2 := by
    rw [hvoi_split]; linarith
  have hrat : (√(Δ ^ 2 + σtildeSq) - Δ) / 2 = σtildeSq / (2 * (√(Δ ^ 2 + σtildeSq) + Δ)) := by
    have hden_pos : 0 < √(Δ ^ 2 + σtildeSq) + Δ := by
      have : 0 < √(Δ ^ 2 + σtildeSq) := Real.sqrt_pos.mpr (by positivity)
      linarith
    have hsq : (√(Δ ^ 2 + σtildeSq)) ^ 2 = Δ ^ 2 + σtildeSq := Real.sq_sqrt (by positivity)
    field_simp [ne_of_gt hden_pos]
    nlinarith [hsq]
  have hsubadd : √(Δ ^ 2 + σtildeSq) - Δ ≤ √σtildeSq := by
    have h1 : (√(Δ ^ 2 + σtildeSq)) ^ 2 ≤ (Δ + √σtildeSq) ^ 2 := by
      rw [Real.sq_sqrt (by positivity)]
      have h2 : (√σtildeSq) ^ 2 = σtildeSq := Real.sq_sqrt (le_of_lt hst_pos)
      nlinarith [mul_nonneg hΔ (Real.sqrt_nonneg σtildeSq), h2]
    nlinarith [Real.sqrt_nonneg (Δ ^ 2 + σtildeSq), hΔ, Real.sqrt_nonneg σtildeSq]
  exact ⟨⟨hred, hst_pos, hst_lt_σ, hst_lt_τ⟩, hvoi_ub, hrat, by linarith⟩

/-- Preposterior variance in a Normal-Normal model, from precision additivity (Normal-Normal
conjugacy, cited, not formalized): the posterior precision of `θ ~ N(μ, σ²)` observed through noise
`τ²` is `1/σ² + 1/τ²`, so the posterior variance is `σ²τ²/(σ²+τ²)`, and the variance of the posterior
mean (the variance reduction) is `σ² - σ²τ²/(σ²+τ²) = σ⁴/(σ²+τ²)`. -/
theorem gaussian_preposterior_variance (σsq τsq : ℝ) (hσ : 0 < σsq) (hτ : 0 < τsq) :
    let σpostSq := 1 / (1 / σsq + 1 / τsq)
    σpostSq = σsq * τsq / (σsq + τsq) ∧ σsq - σpostSq = σsq ^ 2 / (σsq + τsq) := by
  intro σpostSq
  have hden : 0 < σsq + τsq := by positivity
  have h1 : σpostSq = σsq * τsq / (σsq + τsq) := by
    unfold σpostSq
    field_simp
    ring
  refine ⟨h1, ?_⟩
  rw [h1]
  field_simp
  ring

/-- The Scarf/Lo bound is attained: for `v > 0`, `Δ ≥ 0` there is a law on two points with mean `0`,
variance `v` and `E[(Z - Δ)⁺] = (√(Δ² + v) - Δ)/2` (the proof uses atoms `Δ ± √(Δ² + v)`). -/
theorem scarf_bound_attained (v Δ : ℝ) (hv : 0 < v) (hΔ : 0 ≤ Δ) :
    ∃ w Z : Fin 2 → ℝ, (∀ i, 0 ≤ w i) ∧ ∑ i, w i = 1 ∧ ∑ i, w i * Z i = 0 ∧
      ∑ i, w i * (Z i) ^ 2 = v ∧
      ∑ i, w i * max (Z i - Δ) 0 = (√(Δ ^ 2 + v) - Δ) / 2 := by
  set r := √(Δ ^ 2 + v) with hr
  have hr_sq : r ^ 2 = Δ ^ 2 + v := Real.sq_sqrt (by positivity)
  have hr_pos : 0 < r := Real.sqrt_pos.mpr (by positivity)
  have hrΔ : Δ < r := by nlinarith [hr_sq, hr_pos]
  refine ⟨![(r - Δ) / (2 * r), 1 - (r - Δ) / (2 * r)], ![Δ + r, Δ - r], ?_, ?_, ?_, ?_, ?_⟩
  · intro i
    fin_cases i
    · simp only [Fin.zero_eta, Matrix.cons_val_zero]
      exact div_nonneg (by linarith) (by linarith)
    · show 0 ≤ 1 - (r - Δ) / (2 * r)
      rw [sub_nonneg, div_le_one (by linarith)]
      linarith
  · simp [Fin.sum_univ_two]
  · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp
    ring
  · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    field_simp
    nlinarith [hr_sq]
  · simp only [Fin.sum_univ_two, Matrix.cons_val_zero, Matrix.cons_val_one]
    have h1 : Δ + r - Δ = r := by ring
    have h2 : max (Δ - r - Δ) 0 = 0 := by
      apply max_eq_right; linarith
    rw [h1, h2, max_eq_left hr_pos.le]
    field_simp
    ring

/-! ## Section 5: Multi-Stage Cascade Yield Compounding & Bottleneck Ceilings -/

lemma finset_prod_le_prod_nn {ι : Type*} [DecidableEq ι] (s : Finset ι) (f g : ι → ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f i) (hfg : ∀ i ∈ s, f i ≤ g i) :
    ∏ i ∈ s, f i ≤ ∏ i ∈ s, g i := by
  revert hf hfg
  refine Finset.induction_on s (fun _ _ => by simp) ?_
  intro a t ha ih hf hfg
  rw [Finset.prod_insert ha, Finset.prod_insert ha]
  have hfa := hf a (Finset.mem_insert_self a t)
  have hfga := hfg a (Finset.mem_insert_self a t)
  have hft : ∀ i ∈ t, 0 ≤ f i := fun i hi => hf i (Finset.mem_insert_of_mem hi)
  have hfgt : ∀ i ∈ t, f i ≤ g i := fun i hi => hfg i (Finset.mem_insert_of_mem hi)
  have hprod_nn : 0 ≤ ∏ i ∈ t, f i := Finset.prod_nonneg hft
  exact mul_le_mul hfga (ih hft hfgt) hprod_nn (le_trans hfa hfga)

/-- Elementary: product ratio identity, bottleneck bound `∏ p_i ≤ p_j`, Bernoulli
`1 - ∑(1-p_i) ≤ ∏ p_i` and `∏ p_i ≤ exp(-∑(1-p_i))` for `p_i ∈ (0, 1]`. -/
theorem cascade_yield_compounding {ι : Type*} (s : Finset ι) (p q : ι → ℝ)
    (hp : ∀ i ∈ s, 0 < p i ∧ p i ≤ 1) (hq : ∀ i ∈ s, 0 < q i) :
    -- (1) enrichment factorization: (∏ p_i) / (∏ q_i) = ∏ (p_i / q_i)
    ((∏ i ∈ s, p i) / (∏ i ∈ s, q i) = ∏ i ∈ s, (p i / q i)) ∧
    -- (2) Single-stage bottleneck ceiling: ∀ j ∈ s, ∏ p_i ≤ p_j
    (∀ j ∈ s, ∏ i ∈ s, p i ≤ p j) ∧
    -- (3) Bernoulli / Weierstrass yield-loss lower bound: 1 - ∑ (1 - p_i) ≤ ∏ p_i
    (1 - ∑ i ∈ s, (1 - p i) ≤ ∏ i ∈ s, p i) ∧
    -- (4) exponential compounding upper ceiling: ∏ p_i ≤ exp(-∑ (1 - p_i))
    (∏ i ∈ s, p i ≤ exp (-∑ i ∈ s, (1 - p i))) := by
  classical
  have _ := hq
  refine ⟨?_, ?_, ?_, ?_⟩
  · exact (Finset.prod_div_distrib _ _).symm
  · intro j hj
    rw [← Finset.mul_prod_erase s p hj]
    have hrest_le : ∏ i ∈ s.erase j, p i ≤ 1 := by
      have h1 := finset_prod_le_prod_nn (s.erase j) p (fun _ => 1)
        (fun i hi => le_of_lt (hp i (Finset.mem_of_mem_erase hi)).1)
        (fun i hi => (hp i (Finset.mem_of_mem_erase hi)).2)
      simpa using h1
    have hpj_nn : 0 ≤ p j := le_of_lt (hp j hj).1
    nlinarith
  · -- Induction on s for Weierstrass / Bernoulli lower bound
    revert hp
    refine Finset.induction_on s ?_ ?_
    · intro _; simp
    · intro a t ha ih hp
      rw [Finset.sum_insert ha, Finset.prod_insert ha]
      have hpa := hp a (Finset.mem_insert_self a t)
      have ht_hp : ∀ i ∈ t, 0 < p i ∧ p i ≤ 1 :=
        fun i hi => hp i (Finset.mem_insert_of_mem hi)
      have hih := ih ht_hp
      have hprod_le1 : ∏ i ∈ t, p i ≤ 1 := by
        have h1 := finset_prod_le_prod_nn t p (fun _ => 1)
          (fun i hi => le_of_lt (ht_hp i hi).1) (fun i hi => (ht_hp i hi).2)
        simpa using h1
      nlinarith [hpa.1, hpa.2, hprod_le1, hih]
  · -- Exponential upper bound: p_i ≤ exp(-(1 - p_i)) for each i, then multiply
    have hexp_sum : exp (-∑ i ∈ s, (1 - p i)) = ∏ i ∈ s, exp (-(1 - p i)) := by
      rw [← Finset.sum_neg_distrib, Real.exp_sum]
    rw [hexp_sum]
    exact finset_prod_le_prod_nn s p (fun i => exp (-(1 - p i)))
      (fun i hi => le_of_lt (hp i hi).1) (fun i _ => by linarith [add_one_le_exp (-(1 - p i))])

end Formal.Stats.MultiFidelity
