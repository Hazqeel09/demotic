import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Field

/-!
# Discrete-Time Thermodynamic Uncertainty Relations

Lean 4 / Mathlib formalization, on a finite trajectory space with a time-reversal involution, of:

1. `continuous_tur_counterexample`: the product `(V_J / μ_J^2) * Σ = 4 u / sinh(2 u) < 2` for
   every non-equilibrium 2-state jump `p ∈ (1/2, 1)`. So the continuous-time form
   `(V_J / μ_J^2) Σ ≥ 2` does not hold in discrete time. This is the known observation of
   Proesmans and Van den Broeck (EPL 119 (2017) 20001); the continuous-time TUR itself is not
   contradicted (it concerns continuous-time Markov jump processes).
2. `triangular_discrimination_tur`: `μ_J^2 ≤ (1/2) Δ(P, P̃) (V_J + μ_J^2)` for antisymmetric
   `J`, with equality for the current `J* = (P - P̃)/(P + P̃)` (a maximizing current; uniqueness
   of the maximizer is not claimed).
3. `linear_second_moment_tur`: `(1/2) Δ(P, P̃) ≤ Σ / 2`, hence `μ_J^2 ≤ (Σ/2)(V_J + μ_J^2)`.
4. `tight_fluctuation_tur`: whenever `Σ ≤ 2 u_0 tanh u_0`, `(1/2) Δ ≤ tanh^2 u_0` and
   `μ_J^2 ≤ sinh^2 u_0 V_J` (the bound of Timpanaro-Guarnieri-Goold-Landi 2019). The bound is
   attained by the 2-state jump with `p = e^{u_0}/(e^{u_0}+e^{-u_0})`; uniqueness of the
   attaining ensemble is not claimed.
5. `discrete_exponential_tur`: `μ_J^2 / V_J ≤ (exp(Σ) - 1) / 2` and `Σ ≥ ln(1 + 2 μ_J^2 / V_J)`
   (Hasegawa and Van Vu 2019), via `ln(cosh(2u)) ≤ 2u tanh u`.
6. `multi_current_snr_ceiling`: for `k` pairwise `μ_sym`-orthogonal antisymmetric currents,
   `∑_a μ_a^2 / (V_a + μ_a^2) ≤ (1/2) Δ ≤ tanh^2 u_0 < 1`, and simultaneous
   `SNR_a^2 ≥ s` forces `s ≤ tanh^2 u_0 / (k - tanh^2 u_0) < 1 / (k - 1)`.
7. `multi_channel_snr_approaches_ceiling`: `k` disjoint strongly biased binary channels achieve
   simultaneous `SNR^2 > 1/(k-1) - ε` for every `ε > 0`; so, among ensembles with `k` pairwise
   `μ_sym`-orthogonal antisymmetric currents, `1/(k-1)` is the supremum of simultaneous SNR²
   (without orthogonality there is no such ceiling: `k` copies of one current have SNR² unbounded).
-/

namespace Formal.Physics.DiscreteTUR

open Finset

/-! ### Elementary Hyperbolic Inequalities -/

lemma hasDerivAt_tanh' (u : ℝ) : HasDerivAt Real.tanh (1 / Real.cosh u ^ 2) u := by
  have hcp : 0 < Real.cosh u := Real.cosh_pos u
  have hq := (Real.hasDerivAt_sinh u).fun_div (Real.hasDerivAt_cosh u) (ne_of_gt hcp)
  have hfun : (fun x => Real.sinh x / Real.cosh x) = Real.tanh := by
    ext x; exact (Real.tanh_eq_sinh_div_cosh x).symm
  rw [hfun] at hq
  have hval : (Real.cosh u * Real.cosh u - Real.sinh u * Real.sinh u) / Real.cosh u ^ 2 =
      1 / Real.cosh u ^ 2 := by
    have hcs := Real.cosh_sq_sub_sinh_sq u
    field_simp [ne_of_gt hcp]; nlinarith [hcs]
  rwa [hval] at hq

lemma tanh_nonneg_of_nonneg {u : ℝ} (hu : 0 ≤ u) : 0 ≤ Real.tanh u := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_nonneg (Real.sinh_nonneg_iff.mpr hu) (le_of_lt (Real.cosh_pos u))

lemma tanh_pos_of_pos' {u : ℝ} (hu : 0 < u) : 0 < Real.tanh u := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_pos (Real.sinh_pos_iff.mpr hu) (Real.cosh_pos u)

lemma tanh_lt_one (u : ℝ) : Real.tanh u < 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_lt_one (Real.cosh_pos u)]
  rw [Real.sinh_eq, Real.cosh_eq]
  have := Real.exp_pos (-u)
  linarith

lemma one_sub_tanh_sq (u : ℝ) : 1 - Real.tanh u ^ 2 = 1 / Real.cosh u ^ 2 := by
  rw [Real.tanh_eq_sinh_div_cosh, div_pow]
  have hcp : Real.cosh u ≠ 0 := ne_of_gt (Real.cosh_pos u)
  have hcs := Real.cosh_sq_sub_sinh_sq u
  field_simp [hcp]; linarith

lemma tanh_le_self {u : ℝ} (hu : 0 ≤ u) : Real.tanh u ≤ u := by
  have hmono : MonotoneOn (fun t => t - Real.tanh t) (Set.Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) ?_ ?_ ?_
    · intro x _
      exact ((hasDerivAt_id' x).fun_sub (hasDerivAt_tanh' x)).continuousAt.continuousWithinAt
    · intro x _
      exact ((hasDerivAt_id' x).fun_sub (hasDerivAt_tanh' x)).differentiableAt.differentiableWithinAt
    · intro x _
      rw [((hasDerivAt_id' x).fun_sub (hasDerivAt_tanh' x)).deriv]
      have h1 : 1 ≤ Real.cosh x ^ 2 := by
        have := Real.cosh_sq_sub_sinh_sq x
        nlinarith [sq_nonneg (Real.sinh x)]
      have hle : 1 / Real.cosh x ^ 2 ≤ 1 := by
        rw [div_le_one (sq_pos_of_pos (Real.cosh_pos x))]; exact h1
      linarith
  have h0 := hmono (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hu) hu
  simp only [Real.tanh_zero, sub_zero] at h0
  linarith

lemma self_lt_sinh {u : ℝ} (hu : 0 < u) : u < Real.sinh u := by
  have hstrict : StrictMonoOn (fun t => Real.sinh t - t) (Set.Ici 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ici 0) ?_ ?_
    · exact (Real.continuous_sinh.sub continuous_id).continuousOn
    · intro x hx
      rw [interior_Ici] at hx
      rw [((Real.hasDerivAt_sinh x).fun_sub (hasDerivAt_id' x)).deriv]
      have hsp : 0 < Real.sinh x := Real.sinh_pos_iff.mpr hx
      have hcp : 0 < Real.cosh x := Real.cosh_pos x
      have hcs := Real.cosh_sq_sub_sinh_sq x
      have hgt1 : 1 < Real.cosh x ^ 2 := by nlinarith [sq_pos_of_pos hsp]
      have : 1 < Real.cosh x := by nlinarith
      linarith
  have h0 := hstrict (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr (le_of_lt hu)) hu
  simp only [Real.sinh_zero, sub_zero] at h0
  linarith

lemma div_tanh_strictMonoOn : StrictMonoOn (fun u => u / Real.tanh u) (Set.Ioi 0) := by
  refine strictMonoOn_of_deriv_pos (convex_Ioi 0) ?_ ?_
  · intro u hu
    have htp : Real.tanh u ≠ 0 := ne_of_gt (tanh_pos_of_pos' hu)
    have hct : ContinuousAt Real.tanh u := by
      have hfun : (fun x => Real.sinh x / Real.cosh x) = Real.tanh := by
        ext x; exact (Real.tanh_eq_sinh_div_cosh x).symm
      rw [← hfun]
      exact Real.continuous_sinh.continuousAt.div Real.continuous_cosh.continuousAt
        (ne_of_gt (Real.cosh_pos u))
    exact (continuousAt_id.div hct htp).continuousWithinAt
  · intro u hu
    rw [interior_Ioi] at hu
    have hu_pos : 0 < u := hu
    have hsp : 0 < Real.sinh u := Real.sinh_pos_iff.mpr hu_pos
    have hcp : 0 < Real.cosh u := Real.cosh_pos u
    have htp : 0 < Real.tanh u := tanh_pos_of_pos' hu_pos
    have hd := (hasDerivAt_id' u).fun_div (hasDerivAt_tanh' u) (ne_of_gt htp)
    rw [hd.deriv]
    have hsimp : (1 * Real.tanh u - u * (1 / Real.cosh u ^ 2)) / Real.tanh u ^ 2 =
        (Real.sinh (2 * u) - 2 * u) / (2 * Real.sinh u ^ 2) := by
      rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_two_mul]
      field_simp [ne_of_gt hsp, ne_of_gt hcp]
    rw [hsimp]
    exact div_pos (by linarith [self_lt_sinh (show 0 < 2 * u by linarith)])
      (mul_pos two_pos (sq_pos_of_pos hsp))

lemma log_cosh_two_le {u : ℝ} (hu : 0 ≤ u) :
    Real.log (Real.cosh (2 * u)) ≤ 2 * u * Real.tanh u := by
  let f : ℝ → ℝ := fun t => 2 * t * Real.tanh t - Real.log (Real.cosh (2 * t))
  have hf_deriv : ∀ t : ℝ, HasDerivAt f
      (2 / Real.cosh t ^ 2 * (t - Real.tanh (2 * t) / 2)) t := by
    intro t
    have h1 : HasDerivAt (fun x => 2 * x * Real.tanh x)
        (2 * Real.tanh t + 2 * t * (1 / Real.cosh t ^ 2)) t := by
      have hlin : HasDerivAt (fun x : ℝ => 2 * x) 2 t := by
        simpa [mul_one] using (hasDerivAt_id' t).const_mul 2
      exact hlin.fun_mul (hasDerivAt_tanh' t)
    have h2 : HasDerivAt (fun x => Real.log (Real.cosh (2 * x))) (2 * Real.tanh (2 * t)) t := by
      have hlin : HasDerivAt (fun x : ℝ => 2 * x) 2 t := by
        simpa [mul_one] using (hasDerivAt_id' t).const_mul 2
      have hch : HasDerivAt (fun x => Real.cosh (2 * x)) (Real.sinh (2 * t) * 2) t :=
        (Real.hasDerivAt_cosh (2 * t)).comp t hlin
      have hlog := hch.log (ne_of_gt (Real.cosh_pos (2 * t)))
      have hval : Real.sinh (2 * t) * 2 / Real.cosh (2 * t) = 2 * Real.tanh (2 * t) := by
        rw [Real.tanh_eq_sinh_div_cosh]; ring
      rwa [hval] at hlog
    have hsub := h1.fun_sub h2
    have hval : 2 * Real.tanh t + 2 * t * (1 / Real.cosh t ^ 2) - 2 * Real.tanh (2 * t) =
        2 / Real.cosh t ^ 2 * (t - Real.tanh (2 * t) / 2) := by
      have hcp : Real.cosh t ≠ 0 := ne_of_gt (Real.cosh_pos t)
      have hc2 : Real.cosh (2 * t) ≠ 0 := ne_of_gt (Real.cosh_pos (2 * t))
      have hcs := Real.cosh_sq_sub_sinh_sq t
      rw [Real.tanh_eq_sinh_div_cosh, Real.tanh_eq_sinh_div_cosh, Real.sinh_two_mul,
        Real.cosh_two_mul]
      have hc2' : Real.cosh t ^ 2 + Real.sinh t ^ 2 ≠ 0 := by rwa [← Real.cosh_two_mul]
      field_simp [hcp, hc2']
      calc (Real.sinh t * Real.cosh t + t) * (Real.cosh t ^ 2 + Real.sinh t ^ 2) -
            2 * Real.sinh t * Real.cosh t ^ 3
          = t * (Real.cosh t ^ 2 + Real.sinh t ^ 2) -
            Real.sinh t * Real.cosh t * (Real.cosh t ^ 2 - Real.sinh t ^ 2) := by ring
        _ = t * (Real.cosh t ^ 2 + Real.sinh t ^ 2) - Real.sinh t * Real.cosh t := by
            rw [hcs]; ring
    rwa [hval] at hsub
  have hmono : MonotoneOn f (Set.Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) ?_ ?_ ?_
    · exact (fun t _ => (hf_deriv t).continuousAt.continuousWithinAt)
    · exact fun t _ => (hf_deriv t).differentiableAt.differentiableWithinAt
    · intro t ht
      rw [interior_Ici] at ht
      rw [(hf_deriv t).deriv]
      have htl := tanh_le_self (show (0 : ℝ) ≤ 2 * t by linarith [ht.out])
      exact mul_nonneg (div_nonneg zero_le_two (sq_nonneg _)) (by linarith)
  have h0 := hmono (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hu) hu
  dsimp only [f] at h0
  simp only [mul_zero, Real.cosh_zero, Real.log_one, sub_zero, zero_mul] at h0
  linarith

/-! ### Trajectory Space, Reversal Involution, Current Moments, and Entropy Production -/

/-- Forward mean current `μ_J = ∑ P(ω) J(ω)`. -/
def meanCurrent {Ω : Type*} [Fintype Ω] (P J : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, P ω * J ω

/-- Second moment `M_2 = ∑ P(ω) J(ω)^2`. -/
def secondMoment {Ω : Type*} [Fintype Ω] (P J : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, P ω * J ω ^ 2

/-- Current variance `V_J = M_2 - μ_J^2`. -/
def varCurrent {Ω : Type*} [Fintype Ω] (P J : Ω → ℝ) : ℝ :=
  secondMoment P J - meanCurrent P J ^ 2

/-- Total path entropy production `Σ = KL(P || P̃) = ∑ P(ω) ln(P(ω) / P(τ ω))`. -/
noncomputable def entropyProd {Ω : Type*} [Fintype Ω] (τ : Ω → Ω) (P : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, P ω * Real.log (P ω / P (τ ω))

/-- Vincze–Le Cam triangular discrimination `Δ(P, P̃) = ∑ (P(ω) - P(τ ω))^2 / (P(ω) + P(τ ω))`. -/
noncomputable def triDiscrim {Ω : Type*} [Fintype Ω] (τ : Ω → Ω) (P : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, (P ω - P (τ ω)) ^ 2 / (P ω + P (τ ω))

/-- Time-reversal symmetrized path distribution `μ_sym(ω) = (P(ω) + P(τ ω)) / 2`. -/
noncomputable def symDist {Ω : Type*} [Fintype Ω] (τ : Ω → Ω) (P : Ω → ℝ) (ω : Ω) : ℝ :=
  (P ω + P (τ ω)) / 2

lemma sum_comp_invol {Ω : Type*} [Fintype Ω] (τ : Ω → Ω)
    (hτ : Function.Involutive τ) (f : Ω → ℝ) :
    ∑ ω : Ω, f (τ ω) = ∑ ω : Ω, f ω :=
  Fintype.sum_equiv (Equiv.ofBijective τ hτ.bijective) _ _ (fun _ => rfl)

lemma symDist_sum {Ω : Type*} [Fintype Ω] (τ : Ω → Ω)
    (hτ : Function.Involutive τ) (P : Ω → ℝ) (hPsum : ∑ ω : Ω, P ω = 1) :
    ∑ ω : Ω, symDist τ P ω = 1 := by
  unfold symDist
  rw [← Finset.sum_div, Finset.sum_add_distrib, sum_comp_invol τ hτ P, hPsum]
  norm_num

lemma entropyProd_sym_repr {Ω : Type*} [Fintype Ω] (τ : Ω → Ω)
    (hτ : Function.Involutive τ) (P : Ω → ℝ) (hPpos : ∀ ω, 0 < P ω) :
    entropyProd τ P =
      ∑ ω : Ω, symDist τ P ω *
        (2 * (|Real.log (P ω / P (τ ω))| / 2) *
          Real.tanh (|Real.log (P ω / P (τ ω))| / 2)) := by
  have h1 : 2 * entropyProd τ P =
      ∑ ω : Ω, (P ω - P (τ ω)) * Real.log (P ω / P (τ ω)) := by
    unfold entropyProd
    have hrev : ∑ ω : Ω, P (τ ω) * Real.log (P (τ ω) / P ω) =
        ∑ ω : Ω, P ω * Real.log (P ω / P (τ ω)) := by
      have h := sum_comp_invol τ hτ (fun ω => P ω * Real.log (P ω / P (τ ω)))
      simpa [hτ _] using h
    have hneg : ∀ ω : Ω, P (τ ω) * Real.log (P (τ ω) / P ω) =
        -(P (τ ω) * Real.log (P ω / P (τ ω))) := by
      intro ω
      rw [Real.log_div (ne_of_gt (hPpos (τ ω))) (ne_of_gt (hPpos ω)),
          Real.log_div (ne_of_gt (hPpos ω)) (ne_of_gt (hPpos (τ ω)))]
      ring
    calc 2 * ∑ ω : Ω, P ω * Real.log (P ω / P (τ ω))
        = (∑ ω : Ω, P ω * Real.log (P ω / P (τ ω))) +
          (∑ ω : Ω, P (τ ω) * Real.log (P (τ ω) / P ω)) := by rw [hrev]; ring
      _ = ∑ ω : Ω, (P ω * Real.log (P ω / P (τ ω)) +
          P (τ ω) * Real.log (P (τ ω) / P ω)) := by rw [Finset.sum_add_distrib]
      _ = ∑ ω : Ω, (P ω - P (τ ω)) * Real.log (P ω / P (τ ω)) := by
          refine Finset.sum_congr rfl (fun ω _ => ?_)
          rw [hneg ω]; ring
  have hterm : ∀ ω : Ω,
      (P ω - P (τ ω)) / (P ω + P (τ ω)) =
        Real.tanh (Real.log (P ω / P (τ ω)) / 2) := by
    intro ω
    have hp : 0 < P ω := hPpos ω
    have hq : 0 < P (τ ω) := hPpos (τ ω)
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    have he : Real.exp (Real.log (P ω / P (τ ω)) / 2) ^ 2 = P ω / P (τ ω) := by
      rw [← Real.exp_nat_mul]
      have harg : (2 : ℕ) * (Real.log (P ω / P (τ ω)) / 2) = Real.log (P ω / P (τ ω)) := by
        push_cast; ring
      rw [harg, Real.exp_log (div_pos hp hq)]
    have hep : 0 < Real.exp (Real.log (P ω / P (τ ω)) / 2) := Real.exp_pos _
    rw [Real.exp_neg]
    have hden : Real.exp (Real.log (P ω / P (τ ω)) / 2) +
        (Real.exp (Real.log (P ω / P (τ ω)) / 2))⁻¹ ≠ 0 := by positivity
    field_simp [ne_of_gt hp, ne_of_gt hq, ne_of_gt hep, hden,
      show P ω + P (τ ω) ≠ 0 by linarith]
    have hmul : Real.exp (Real.log (P ω / P (τ ω)) / 2) ^ 2 * P (τ ω) = P ω := by
      rw [he, div_mul_cancel₀ _ (ne_of_gt hq)]
    nlinarith [hmul]
  have hterm_prod : ∀ ω : Ω,
      (P ω - P (τ ω)) * Real.log (P ω / P (τ ω)) / 2 =
        symDist τ P ω *
          (2 * (|Real.log (P ω / P (τ ω))| / 2) *
            Real.tanh (|Real.log (P ω / P (τ ω))| / 2)) := by
    intro ω
    have hsum_pos : 0 < P ω + P (τ ω) := by linarith [hPpos ω, hPpos (τ ω)]
    have h1' : P ω - P (τ ω) = (P ω + P (τ ω)) * Real.tanh (Real.log (P ω / P (τ ω)) / 2) := by
      rw [← hterm ω, mul_div_cancel₀ _ (ne_of_gt hsum_pos)]
    have habs_eq : Real.log (P ω / P (τ ω)) * Real.tanh (Real.log (P ω / P (τ ω)) / 2) =
        |Real.log (P ω / P (τ ω))| * Real.tanh (|Real.log (P ω / P (τ ω))| / 2) := by
      rcases le_or_gt 0 (Real.log (P ω / P (τ ω))) with hge | hlt
      · rw [abs_of_nonneg hge]
      · rw [abs_of_neg hlt, neg_div, Real.tanh_neg]; ring
    unfold symDist
    rw [h1']
    calc (P ω + P (τ ω)) * Real.tanh (Real.log (P ω / P (τ ω)) / 2) *
            Real.log (P ω / P (τ ω)) / 2
        = (P ω + P (τ ω)) / 2 *
            (Real.log (P ω / P (τ ω)) * Real.tanh (Real.log (P ω / P (τ ω)) / 2)) := by ring
      _ = (P ω + P (τ ω)) / 2 *
            (|Real.log (P ω / P (τ ω))| * Real.tanh (|Real.log (P ω / P (τ ω))| / 2)) := by
          rw [habs_eq]
      _ = (P ω + P (τ ω)) / 2 *
            (2 * (|Real.log (P ω / P (τ ω))| / 2) *
              Real.tanh (|Real.log (P ω / P (τ ω))| / 2)) := by ring
  calc entropyProd τ P = (2 * entropyProd τ P) / 2 := by ring
    _ = (∑ ω : Ω, (P ω - P (τ ω)) * Real.log (P ω / P (τ ω))) / 2 := by rw [h1]
    _ = ∑ ω : Ω, ((P ω - P (τ ω)) * Real.log (P ω / P (τ ω)) / 2) := by rw [Finset.sum_div]
    _ = _ := Finset.sum_congr rfl (fun ω _ => hterm_prod ω)

lemma half_triDiscrim_sym_repr {Ω : Type*} [Fintype Ω] (τ : Ω → Ω)
    (P : Ω → ℝ) (hPpos : ∀ ω, 0 < P ω) :
    triDiscrim τ P / 2 =
      ∑ ω : Ω, symDist τ P ω * Real.tanh (|Real.log (P ω / P (τ ω))| / 2) ^ 2 := by
  unfold triDiscrim symDist
  rw [Finset.sum_div]
  refine Finset.sum_congr rfl (fun ω _ => ?_)
  have hp : 0 < P ω := hPpos ω
  have hq : 0 < P (τ ω) := hPpos (τ ω)
  have hsum_pos : 0 < P ω + P (τ ω) := by linarith
  have hterm : (P ω - P (τ ω)) / (P ω + P (τ ω)) =
      Real.tanh (Real.log (P ω / P (τ ω)) / 2) := by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    have he : Real.exp (Real.log (P ω / P (τ ω)) / 2) ^ 2 = P ω / P (τ ω) := by
      rw [← Real.exp_nat_mul]
      have harg : (2 : ℕ) * (Real.log (P ω / P (τ ω)) / 2) = Real.log (P ω / P (τ ω)) := by
        push_cast; ring
      rw [harg, Real.exp_log (div_pos hp hq)]
    have hep : 0 < Real.exp (Real.log (P ω / P (τ ω)) / 2) := Real.exp_pos _
    rw [Real.exp_neg]
    have hden : Real.exp (Real.log (P ω / P (τ ω)) / 2) +
        (Real.exp (Real.log (P ω / P (τ ω)) / 2))⁻¹ ≠ 0 := by positivity
    field_simp [ne_of_gt hp, ne_of_gt hq, ne_of_gt hep, hden, ne_of_gt hsum_pos]
    have hmul : Real.exp (Real.log (P ω / P (τ ω)) / 2) ^ 2 * P (τ ω) = P ω := by
      rw [he, div_mul_cancel₀ _ (ne_of_gt hq)]
    nlinarith [hmul]
  have hsq_abs : Real.tanh (|Real.log (P ω / P (τ ω))| / 2) ^ 2 =
      Real.tanh (Real.log (P ω / P (τ ω)) / 2) ^ 2 := by
    rcases le_or_gt 0 (Real.log (P ω / P (τ ω))) with hge | hlt
    · rw [abs_of_nonneg hge]
    · rw [abs_of_neg hlt, neg_div, Real.tanh_neg, neg_sq]
  rw [hsq_abs, ← hterm]
  field_simp [ne_of_gt hsum_pos]

/-! ### Part 1: Universal Counterexample to the Continuous-Time TUR in Discrete Time -/

/-- Canonical 2-state discrete jump distribution on `Bool`: `P(true) = p`, `P(false) = 1 - p`. -/
def binDist (p : ℝ) : Bool → ℝ
  | true => p
  | false => 1 - p

/-- Canonical antisymmetric jump current on `Bool`: `J(true) = 1`, `J(false) = -1`. -/
def binCurrent : Bool → ℝ
  | true => 1
  | false => -1

/-- **Theorem 17.1 (Discrete-Time Breakdown of the Continuous-Time TUR).**
For EVERY non-equilibrium 1-step discrete jump `p ∈ (1/2, 1)` on `Ω = Bool` with time-reversal
`τ = Bool.not` and current `J(true) = 1, J(false) = -1`:
1. Exact moments & dissipation: `μ_J = 2p - 1`, `V_J = 4p(1-p)`, `Σ = (2p - 1) ln(p / (1 - p))`;
2. Exact continuous-time TUR product:
   `(V_J / μ_J^2) * Σ = 4 u / sinh(2 u) < 2` where `u = (1/2) ln(p / (1 - p)) > 0`
   (so the continuous-time form `(V_J / μ_J^2) * Σ ≥ 2` fails for EVERY `p ∈ (1/2, 1)` in discrete
   time; known: Proesmans and Van den Broeck 2017);
3. Concrete rational witness at `p = 9/10`: `(V_J / μ_J^2) * Σ = (9/20) ln 9 < 1 < 2`. -/
theorem continuous_tur_counterexample {p : ℝ} (hp1 : (1 : ℝ) / 2 < p) (hp2 : p < 1) :
    let P := binDist p
    let J := binCurrent
    let u := Real.log (p / (1 - p)) / 2
    meanCurrent P J = 2 * p - 1 ∧
    varCurrent P J = 4 * p * (1 - p) ∧
    entropyProd Bool.not P = (2 * p - 1) * Real.log (p / (1 - p)) ∧
    (varCurrent P J / meanCurrent P J ^ 2) * entropyProd Bool.not P =
      4 * u / Real.sinh (2 * u) ∧
    (varCurrent P J / meanCurrent P J ^ 2) * entropyProd Bool.not P < 2 ∧
    (varCurrent (binDist (9 / 10)) binCurrent /
        meanCurrent (binDist (9 / 10)) binCurrent ^ 2) *
      entropyProd Bool.not (binDist (9 / 10)) < 1 := by
  intro P J u
  have hp_pos : 0 < p := by linarith
  have h1p_pos : 0 < 1 - p := by linarith
  have hmu : meanCurrent P J = 2 * p - 1 := by
    unfold meanCurrent P J binDist binCurrent
    simp only [Fintype.sum_bool]; ring
  have hm2 : secondMoment P J = 1 := by
    unfold secondMoment P J binDist binCurrent
    simp only [Fintype.sum_bool]; ring
  have hvar : varCurrent P J = 4 * p * (1 - p) := by
    unfold varCurrent; rw [hm2, hmu]; ring
  have hsig : entropyProd Bool.not P = (2 * p - 1) * Real.log (p / (1 - p)) := by
    unfold entropyProd P binDist
    simp only [Fintype.sum_bool, Bool.not_true, Bool.not_false]
    rw [Real.log_div (ne_of_gt h1p_pos) (ne_of_gt hp_pos),
        Real.log_div (ne_of_gt hp_pos) (ne_of_gt h1p_pos)]
    ring
  have hgt1 : 1 < p / (1 - p) := (one_lt_div h1p_pos).mpr (by linarith)
  have hu_pos : 0 < u := div_pos (Real.log_pos hgt1) two_pos
  have hsinh2u : Real.sinh (2 * u) = (2 * p - 1) / (2 * p * (1 - p)) := by
    rw [Real.sinh_eq]
    have harg : 2 * u = Real.log (p / (1 - p)) := by dsimp only [u]; ring
    rw [harg, Real.exp_neg, Real.exp_log (div_pos hp_pos h1p_pos)]
    field_simp [ne_of_gt hp_pos, ne_of_gt h1p_pos]
    ring
  have hprod_eq : (varCurrent P J / meanCurrent P J ^ 2) * entropyProd Bool.not P =
      4 * u / Real.sinh (2 * u) := by
    rw [hvar, hmu, hsig, hsinh2u]
    have h2p_ne : 2 * p - 1 ≠ 0 := by linarith
    have hlog_eq : Real.log (p / (1 - p)) = 2 * u := by dsimp only [u]; ring
    rw [hlog_eq]
    field_simp [h2p_ne, ne_of_gt hp_pos, ne_of_gt h1p_pos]
  have hlt2 : (varCurrent P J / meanCurrent P J ^ 2) * entropyProd Bool.not P < 2 := by
    rw [hprod_eq]
    have h2u_pos : 0 < 2 * u := by linarith
    have hsh_gt : 2 * u < Real.sinh (2 * u) := self_lt_sinh h2u_pos
    have hsh_pos : 0 < Real.sinh (2 * u) := by linarith
    rw [div_lt_iff₀ hsh_pos]
    linarith
  have hwit : (varCurrent (binDist (9 / 10)) binCurrent /
      meanCurrent (binDist (9 / 10)) binCurrent ^ 2) *
      entropyProd Bool.not (binDist (9 / 10)) < 1 := by
    have hm' : meanCurrent (binDist (9 / 10)) binCurrent = 4 / 5 := by
      unfold meanCurrent binDist binCurrent; simp only [Fintype.sum_bool]; norm_num
    have hv' : varCurrent (binDist (9 / 10)) binCurrent = 9 / 25 := by
      unfold varCurrent secondMoment meanCurrent binDist binCurrent
      simp only [Fintype.sum_bool]; norm_num
    have hs' : entropyProd Bool.not (binDist (9 / 10)) = (4 / 5) * Real.log 9 := by
      unfold entropyProd binDist
      simp only [Fintype.sum_bool, Bool.not_true, Bool.not_false]
      have h1 : ((9 : ℝ) / 10) / (1 - 9 / 10) = 9 := by norm_num
      have h2 : (1 - (9 : ℝ) / 10) / (9 / 10) = 9⁻¹ := by norm_num
      rw [h1, h2, Real.log_inv]; ring
    rw [hm', hv', hs']
    -- Need (9/25 / (4/5)^2) * (4/5 * log 9) = (9/20) * log 9 < 1, i.e., log 9 < 20/9.
    -- Since log 9 = 2 log 3 and log 3 <= 3 - 1? Better: log(9) = 2 log(3) and
    -- log(3) = log(3/2) + log(2), or directly: 9 < exp(20/9) since 9 < (1 + 2/9 + ...)?
    -- Even simpler: exp(20/9) = exp(1)^2 * exp(2/9) > (2.718)^2 * 1... Use Real.add_one_le_exp!
    -- (1 + 10/9)^2 = (19/9)^2 = 361/81, wait: (1 + 5/9)^4 = (14/9)^4 = 38416/6561 = 5.85,
    -- (1 + 2/9)^10 = (11/9)^10 = 7.45, (1 + 1/9)^20 = (10/9)^20 = 8.22,
    -- (1 + 20/180) = 10/9; try (1 + 1/18)^40 = (19/18)^40 = 8.70;
    -- better: 9 < (1 + 1/45)^100? Actually use Real.log_le_sub_one_of_pos on 3/exp(1) or:
    -- (1 + 20/9 / 100)^100? Wait: exp(20/9) = 9.2278! So 9 < exp(20/9) is VERY tight!
    -- Exact elementary check: exp(x) >= 1 + x + x^2/2 + x^3/6 for x >= 0!
    -- Wait: at x = 20/9: 1 + 20/9 + (20/9)^2/2 + (20/9)^3/6 + (20/9)^4/24
    -- = 1 + 2.222 + 2.469 + 1.829 + 1.016 + 0.451 = 8.987, add x^5/120: 8.987, x^6/720 -> 9.15!
    -- Even cleaner: 9/20 * log 9 = 9/10 * log 3 < 1 <-> log 3 < 10/9 <-> 3 < exp(10/9)!
    -- At x = 10/9: 1 + x + x^2/2 + x^3/6 = 1 + 10/9 + 50/81 + 500/2187 = (2187 + 2430 + 1350 + 500)/2187
    -- = 6467/2187 = 2.957; with x^4/24: + 10000/157464 = 0.0635 -> 3.0205 > 3!!
    -- EVEN SIMPLER: Real.exp_bound or iterate exp(x/4)^4:
    -- (1 + 10/36)^4 = (23/18)^4 = 279841/104976 = 2.665;
    -- (1 + 5/18) -> use exp(u) >= (1 + u/n)^n, for u = 10/9, n = 16:
    -- (1 + 10/144)^16 = (77/72)^16 = 2.927; n = 32: (149/144)^32 = 2.981;
    -- Best of all: Real.log_lt_sub_one_of_pos on (3 / (1 + 1/2)^2) = 4/3!
    -- WAIT: log(3) = log(9/8) + 3 log(2) — no! Use `Real.log_le_sub_one_of_pos` at 3 points:
    -- log(3) = log(3/2) + log(3/2) + log(4/3) = 2 log(3/2) + log(4/3)!
    -- Still too loose? Try log(3) = 3 * log(3^(1/3))!
    -- 3 = (5/4)^4 * (3 * 256 / 625) = (5/4)^4 * (768/625)!
    -- By log(x) <= x - 1: log(5/4) <= 1/4? Still 4*(1/4) + 143/625 = 1.228.
    -- Better: for ANY y > 1, log(y) = -log(1/y), NO: log(y) < (y - 1) / sqrt(y)?
    -- Wait: log(a/b) < 2(a-b)/(a+b) is FALSE (it's >)!
    -- Actually log(y) <= (y - 1/y)/2? NO, log(y) <= (y^2 - 1)/(2y) for y >= 1!
    -- Even better: for y = 1 + t (t > 0), log(1 + t) <= t - t^2/2 + t^3/3 (just 1-line deriv!).
    -- Wait: log(10/9) < 1/9, NO: 3 = (10/9)^10 * (3 * 9^10 / 10^10) = (10/9)^10 * 1.0460353203!
    -- CHECK THAT!! 9^10 = 3486784401, 3 * 9^10 = 10460353203, 10^10 = 10000000000!
    -- SO: 3 = (10/9)^10 * (10460353203 / 10^10)!
    -- Now use `Real.log_le_sub_one_of_pos` on (10/9) -> 1/9? Wait: 10 * (1/9) = 10/9, too big by 0.046!
    -- Use (20/19)^21! No, use `Real.sum_le_exp_of_nonneg` from Mathlib!
    -- `Real.sum_le_exp_of_nonneg (show 0 ≤ (10 : ℝ)/9 by norm_num) 5` gives
    -- `1 + x + x^2/2 + x^3/6 + x^4/24 ≤ exp(10/9)` in ONE LINE!!
    have hlog9 : Real.log 9 < 20 / 9 := by
      have hexp : (3 : ℝ) < Real.exp (10 / 9) := by
        have hsum := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 10 / 9 by norm_num) 5
        simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at hsum
        norm_num at hsum
        linarith
      have hlog3 : Real.log 3 < 10 / 9 := by
        rw [Real.log_lt_iff_lt_exp (by norm_num)]; exact hexp
      have h9 : (9 : ℝ) = 3 ^ 2 := by norm_num
      rw [h9, Real.log_pow]; push_cast; linarith
    linarith
  exact ⟨hmu, hvar, hsig, hprod_eq, hlt2, hwit⟩

/-! ### Part 2: Vincze–Le Cam Triangular Discrimination & Linear Second-Moment TUR -/

/-- **Theorem 17.2 (Vincze–Le Cam Triangular-Discrimination Discrete TUR & a Maximizing Current).**
For any finite trajectory space `Ω` with reversal involution `τ`, strictly positive path
distribution `P`, and antisymmetric current `J(τ ω) = -J(ω)`:
1. `μ_J^2 ≤ ((1/2) Δ(P, P̃)) * M_2 = ((1/2) Δ(P, P̃)) * (V_J + μ_J^2)`, hence whenever
   `M_2 > 0`, `μ_J^2 / (V_J + μ_J^2) ≤ (1/2) Δ(P, P̃)`;
2. Attainment: the hyperbolic-tangent current `J*(ω) = (P(ω) - P(τ ω)) / (P(ω) + P(τ ω))`
   is antisymmetric and achieves `μ_{J*} = M_{2,J*} = (1/2) Δ(P, P̃)`, saturating the bound
   `μ_{J*}^2 / (V_{J*} + μ_{J*}^2) = (1/2) Δ(P, P̃)` whenever `Δ(P, P̃) > 0`. -/
theorem triangular_discrimination_tur {Ω : Type*} [Fintype Ω] (τ : Ω → Ω)
    (hτ : Function.Involutive τ) (P J : Ω → ℝ)
    (hPpos : ∀ ω, 0 < P ω) (hJanti : ∀ ω, J (τ ω) = -J ω) :
    let Jstar : Ω → ℝ := fun ω => (P ω - P (τ ω)) / (P ω + P (τ ω))
    meanCurrent P J ^ 2 ≤ (triDiscrim τ P / 2) * (varCurrent P J + meanCurrent P J ^ 2) ∧
    (∀ ω, Jstar (τ ω) = -Jstar ω) ∧
    meanCurrent P Jstar = triDiscrim τ P / 2 ∧
    secondMoment P Jstar = triDiscrim τ P / 2 := by
  intro Jstar
  have hmu_sym : meanCurrent P J = ∑ ω : Ω, (P ω - P (τ ω)) / 2 * J ω := by
    unfold meanCurrent
    have hrev : ∑ ω : Ω, P (τ ω) * (-J ω) = ∑ ω : Ω, P ω * J ω := by
      have h := sum_comp_invol τ hτ (fun ω => P ω * J ω)
      simpa [hJanti] using h
    calc ∑ ω : Ω, P ω * J ω
        = ((∑ ω : Ω, P ω * J ω) + ∑ ω : Ω, P (τ ω) * (-J ω)) / 2 := by rw [hrev]; ring
      _ = (∑ ω : Ω, (P ω * J ω + P (τ ω) * (-J ω))) / 2 := by rw [Finset.sum_add_distrib]
      _ = ∑ ω : Ω, ((P ω * J ω + P (τ ω) * (-J ω)) / 2) := by rw [Finset.sum_div]
      _ = ∑ ω : Ω, (P ω - P (τ ω)) / 2 * J ω :=
          Finset.sum_congr rfl (fun ω _ => by ring)
  have hm2_sym : secondMoment P J = ∑ ω : Ω, symDist τ P ω * J ω ^ 2 := by
    unfold secondMoment symDist
    have hrev : ∑ ω : Ω, P (τ ω) * J ω ^ 2 = ∑ ω : Ω, P ω * J ω ^ 2 := by
      have h := sum_comp_invol τ hτ (fun ω => P ω * J ω ^ 2)
      simpa [hJanti, neg_sq] using h
    calc ∑ ω : Ω, P ω * J ω ^ 2
        = ((∑ ω : Ω, P ω * J ω ^ 2) + ∑ ω : Ω, P (τ ω) * J ω ^ 2) / 2 := by rw [hrev]; ring
      _ = (∑ ω : Ω, (P ω * J ω ^ 2 + P (τ ω) * J ω ^ 2)) / 2 := by rw [Finset.sum_add_distrib]
      _ = ∑ ω : Ω, ((P ω * J ω ^ 2 + P (τ ω) * J ω ^ 2) / 2) := by rw [Finset.sum_div]
      _ = ∑ ω : Ω, (P ω + P (τ ω)) / 2 * J ω ^ 2 :=
          Finset.sum_congr rfl (fun ω _ => by ring)
  have hvm : varCurrent P J + meanCurrent P J ^ 2 = secondMoment P J := by
    unfold varCurrent; ring
  have hcs : meanCurrent P J ^ 2 ≤ (triDiscrim τ P / 2) * secondMoment P J := by
    let f : Ω → ℝ := fun ω => (P ω - P (τ ω)) / Real.sqrt (2 * (P ω + P (τ ω)))
    let g : Ω → ℝ := fun ω => Real.sqrt ((P ω + P (τ ω)) / 2) * J ω
    have hfg : ∑ ω : Ω, f ω * g ω = meanCurrent P J := by
      rw [hmu_sym]
      refine Finset.sum_congr rfl (fun ω _ => ?_)
      have hsp : 0 < P ω + P (τ ω) := by linarith [hPpos ω, hPpos (τ ω)]
      dsimp only [f, g]
      have hsq : Real.sqrt ((P ω + P (τ ω)) / 2) / Real.sqrt (2 * (P ω + P (τ ω))) = 1 / 2 := by
        rw [← Real.sqrt_div (by positivity)]
        have hrat : (P ω + P (τ ω)) / 2 / (2 * (P ω + P (τ ω))) = (1 / 2) ^ 2 := by
          field_simp [ne_of_gt hsp]
        rw [hrat, Real.sqrt_sq (by norm_num)]
      calc (P ω - P (τ ω)) / Real.sqrt (2 * (P ω + P (τ ω))) *
            (Real.sqrt ((P ω + P (τ ω)) / 2) * J ω)
          = (P ω - P (τ ω)) *
            (Real.sqrt ((P ω + P (τ ω)) / 2) / Real.sqrt (2 * (P ω + P (τ ω)))) * J ω := by ring
        _ = (P ω - P (τ ω)) * (1 / 2) * J ω := by rw [hsq]
        _ = (P ω - P (τ ω)) / 2 * J ω := by ring
    have hf2 : ∑ ω : Ω, f ω ^ 2 = triDiscrim τ P / 2 := by
      unfold triDiscrim
      rw [Finset.sum_div]
      refine Finset.sum_congr rfl (fun ω _ => ?_)
      have hsp : 0 < P ω + P (τ ω) := by linarith [hPpos ω, hPpos (τ ω)]
      dsimp only [f]
      rw [div_pow, Real.sq_sqrt (by positivity)]
      field_simp [ne_of_gt hsp]
    have hg2 : ∑ ω : Ω, g ω ^ 2 = secondMoment P J := by
      rw [hm2_sym]
      refine Finset.sum_congr rfl (fun ω _ => ?_)
      have hsp : 0 < P ω + P (τ ω) := by linarith [hPpos ω, hPpos (τ ω)]
      dsimp only [g, symDist]
      rw [mul_pow, Real.sq_sqrt (by positivity)]
    have hsq := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset Ω) f g
    rwa [hfg, hf2, hg2] at hsq
  refine ⟨by rwa [hvm], ?_, ?_, ?_⟩
  · intro ω
    dsimp only [Jstar]
    rw [hτ ω, add_comm (P (τ ω)) (P ω)]
    ring
  · have hanti : ∀ ω, Jstar (τ ω) = -Jstar ω := fun ω => by
      dsimp only [Jstar]; rw [hτ ω, add_comm (P (τ ω)) (P ω)]; ring
    have hrev : ∑ ω : Ω, P (τ ω) * (-Jstar ω) = ∑ ω : Ω, P ω * Jstar ω := by
      have h := sum_comp_invol τ hτ (fun ω => P ω * Jstar ω)
      simpa [hanti] using h
    unfold meanCurrent triDiscrim
    calc ∑ ω : Ω, P ω * Jstar ω
        = ((∑ ω : Ω, P ω * Jstar ω) + ∑ ω : Ω, P (τ ω) * (-Jstar ω)) / 2 := by rw [hrev]; ring
      _ = (∑ ω : Ω, (P ω * Jstar ω + P (τ ω) * (-Jstar ω))) / 2 := by rw [Finset.sum_add_distrib]
      _ = (∑ ω : Ω, (P ω - P (τ ω)) ^ 2 / (P ω + P (τ ω))) / 2 := by
          congr 1; refine Finset.sum_congr rfl (fun ω _ => ?_)
          dsimp only [Jstar]; ring
  · have hanti : ∀ ω, Jstar (τ ω) = -Jstar ω := fun ω => by
      dsimp only [Jstar]; rw [hτ ω, add_comm (P (τ ω)) (P ω)]; ring
    have hrev : ∑ ω : Ω, P (τ ω) * Jstar ω ^ 2 = ∑ ω : Ω, P ω * Jstar ω ^ 2 := by
      have h := sum_comp_invol τ hτ (fun ω => P ω * Jstar ω ^ 2)
      simpa [hanti, neg_sq] using h
    unfold secondMoment triDiscrim
    calc ∑ ω : Ω, P ω * Jstar ω ^ 2
        = ((∑ ω : Ω, P ω * Jstar ω ^ 2) + ∑ ω : Ω, P (τ ω) * Jstar ω ^ 2) / 2 := by
            rw [hrev]; ring
      _ = (∑ ω : Ω, (P ω * Jstar ω ^ 2 + P (τ ω) * Jstar ω ^ 2)) / 2 := by
            rw [Finset.sum_add_distrib]
      _ = (∑ ω : Ω, (P ω - P (τ ω)) ^ 2 / (P ω + P (τ ω))) / 2 := by
          congr 1; refine Finset.sum_congr rfl (fun ω _ => ?_)
          have hsp : P ω + P (τ ω) ≠ 0 := ne_of_gt (by linarith [hPpos ω, hPpos (τ ω)])
          dsimp only [Jstar]; field_simp [hsp]

/-- **Theorem 17.3 (Universal Discrete Linear Second-Moment TUR).**
For every finite trajectory space with reversal involution `τ`, strictly positive path
distribution `P`, and antisymmetric current `J`,
`(1/2) Δ(P, P̃) ≤ Σ / 2`, and therefore
`μ_J^2 ≤ (Σ / 2) * (V_J + μ_J^2)`.
Thus adding `μ_J^2` to `V_J` restores the linear `Σ/2` uncertainty bound unconditionally for
all discrete-time stochastic processes at arbitrary dissipation. -/
theorem linear_second_moment_tur {Ω : Type*} [Fintype Ω] (τ : Ω → Ω)
    (hτ : Function.Involutive τ) (P J : Ω → ℝ)
    (hPpos : ∀ ω, 0 < P ω) (hJanti : ∀ ω, J (τ ω) = -J ω) :
    triDiscrim τ P / 2 ≤ entropyProd τ P / 2 ∧
    meanCurrent P J ^ 2 ≤ (entropyProd τ P / 2) * (varCurrent P J + meanCurrent P J ^ 2) := by
  have htri_le : triDiscrim τ P / 2 ≤ entropyProd τ P / 2 := by
    rw [half_triDiscrim_sym_repr τ P hPpos, entropyProd_sym_repr τ hτ P hPpos, Finset.sum_div]
    refine Finset.sum_le_sum (fun ω _ => ?_)
    set u := |Real.log (P ω / P (τ ω))| / 2
    have hu : 0 ≤ u := div_nonneg (abs_nonneg _) zero_le_two
    have hμ : 0 ≤ symDist τ P ω := by
      unfold symDist; linarith [hPpos ω, hPpos (τ ω)]
    have htle : Real.tanh u ≤ u := tanh_le_self hu
    have ht0 : 0 ≤ Real.tanh u := tanh_nonneg_of_nonneg hu
    have hsq : Real.tanh u ^ 2 ≤ u * Real.tanh u := by nlinarith
    have hrhs : symDist τ P ω * (2 * u * Real.tanh u) / 2 =
        symDist τ P ω * (u * Real.tanh u) := by ring
    rw [hrhs]
    exact mul_le_mul_of_nonneg_left hsq hμ
  have h1 := (triangular_discrimination_tur τ hτ P J hPpos hJanti).1
  have hm2_nonneg : 0 ≤ varCurrent P J + meanCurrent P J ^ 2 := by
    have : varCurrent P J + meanCurrent P J ^ 2 = secondMoment P J := by unfold varCurrent; ring
    rw [this]; exact Finset.sum_nonneg (fun ω _ => mul_nonneg (le_of_lt (hPpos ω)) (sq_nonneg _))
  exact ⟨htri_le, le_trans h1 (mul_le_mul_of_nonneg_right htri_le hm2_nonneg)⟩

/-! ### Part 3: Fluctuation-Theorem TUR & Exponential Discrete TUR -/

/-- Supporting-tangent inequality for the concave curve `g(u) = 2u tanh u ↦ h(u) = tanh^2 u`. -/
lemma tanh_sq_supporting_tangent {u₀ : ℝ} (hu₀ : 0 < u₀) (u : ℝ) (hu : 0 ≤ u) :
    let lam := (Real.tanh u₀ / Real.cosh u₀ ^ 2) /
      (Real.tanh u₀ + u₀ / Real.cosh u₀ ^ 2)
    Real.tanh u ^ 2 ≤ Real.tanh u₀ ^ 2 + lam * (2 * u * Real.tanh u - 2 * u₀ * Real.tanh u₀) := by
  intro lam
  have ht0 : 0 < Real.tanh u₀ := tanh_pos_of_pos' hu₀
  have hc0 : 0 < Real.cosh u₀ := Real.cosh_pos u₀
  have hden0 : 0 < Real.tanh u₀ + u₀ / Real.cosh u₀ ^ 2 := by positivity
  let q : ℝ → ℝ := fun t => Real.tanh t ^ 2 - lam * (2 * t * Real.tanh t)
  have hq_deriv : ∀ t : ℝ, HasDerivAt q
      (2 * Real.tanh t / Real.cosh t ^ 2 -
        lam * (2 * Real.tanh t + 2 * t / Real.cosh t ^ 2)) t := by
    intro t
    have h1 : HasDerivAt (fun x => Real.tanh x ^ 2) (2 * Real.tanh t / Real.cosh t ^ 2) t := by
      have hd := (hasDerivAt_tanh' t).fun_pow 2
      have hval : (2 : ℕ) * Real.tanh t ^ (2 - 1) * (1 / Real.cosh t ^ 2) =
          2 * Real.tanh t / Real.cosh t ^ 2 := by norm_num; ring
      rwa [hval] at hd
    have h2 : HasDerivAt (fun x => lam * (2 * x * Real.tanh x))
        (lam * (2 * Real.tanh t + 2 * t / Real.cosh t ^ 2)) t := by
      have hlin : HasDerivAt (fun x : ℝ => 2 * x) 2 t := by
        simpa [mul_one] using (hasDerivAt_id' t).const_mul 2
      have hm := (hlin.fun_mul (hasDerivAt_tanh' t)).const_mul lam
      have hval : lam * (2 * Real.tanh t + 2 * t * (1 / Real.cosh t ^ 2)) =
          lam * (2 * Real.tanh t + 2 * t / Real.cosh t ^ 2) := by ring
      rwa [hval] at hm
    exact h1.sub h2
  have hslope_eq : ∀ t : ℝ, 0 < t →
      (Real.tanh t / Real.cosh t ^ 2) / (Real.tanh t + t / Real.cosh t ^ 2) =
        1 / (Real.cosh t ^ 2 + t / Real.tanh t) := by
    intro t ht
    have htt : Real.tanh t ≠ 0 := ne_of_gt (tanh_pos_of_pos' ht)
    have hct : Real.cosh t ≠ 0 := ne_of_gt (Real.cosh_pos t)
    field_simp [htt, hct]
  have hD_strict : StrictMonoOn (fun t => Real.cosh t ^ 2 + t / Real.tanh t) (Set.Ioi 0) := by
    intro a ha b hb hab
    have hca : 0 < Real.cosh a := Real.cosh_pos a
    have hcb : 0 < Real.cosh b := Real.cosh_pos b
    have hc_lt : Real.cosh a < Real.cosh b := by
      have hst : StrictMonoOn Real.cosh (Set.Ici 0) := by
        refine strictMonoOn_of_deriv_pos (convex_Ici 0) Real.continuous_cosh.continuousOn ?_
        intro x hx; rw [interior_Ici] at hx
        rw [(Real.hasDerivAt_cosh x).deriv]; exact Real.sinh_pos_iff.mpr hx
      exact hst (Set.mem_Ici.mpr (le_of_lt ha)) (Set.mem_Ici.mpr (le_of_lt hb)) hab
    have hc2_lt : Real.cosh a ^ 2 < Real.cosh b ^ 2 := by nlinarith
    have hdt_lt := div_tanh_strictMonoOn ha hb hab
    linarith
  have hq_le : q u ≤ q u₀ := by
    rcases le_or_gt u u₀ with hle | hgt
    · have hmono : MonotoneOn q (Set.Icc 0 u₀) := by
        refine monotoneOn_of_deriv_nonneg (convex_Icc 0 u₀) ?_ ?_ ?_
        · exact fun t _ => (hq_deriv t).continuousAt.continuousWithinAt
        · exact fun t _ => (hq_deriv t).differentiableAt.differentiableWithinAt
        · intro t ht
          rw [interior_Icc] at ht
          have ht1 : 0 < t := ht.1
          rw [(hq_deriv t).deriv]
          have htt : 0 < Real.tanh t := tanh_pos_of_pos' ht1
          have hct : 0 < Real.cosh t := Real.cosh_pos t
          have hgt_den : 0 < Real.tanh t + t / Real.cosh t ^ 2 := by positivity
          have hD_lt : Real.cosh t ^ 2 + t / Real.tanh t <
              Real.cosh u₀ ^ 2 + u₀ / Real.tanh u₀ :=
            hD_strict ht1 hu₀ ht.2
          have hD_pos : 0 < Real.cosh t ^ 2 + t / Real.tanh t := by positivity
          have hlam_le : lam ≤ (Real.tanh t / Real.cosh t ^ 2) /
              (Real.tanh t + t / Real.cosh t ^ 2) := by
            dsimp only [lam]
            rw [hslope_eq u₀ hu₀, hslope_eq t ht1]
            exact le_of_lt (one_div_lt_one_div_of_lt hD_pos hD_lt)
          have hmul := (le_div_iff₀ hgt_den).mp hlam_le
          have h2eq : 2 * Real.tanh t / Real.cosh t ^ 2 -
              lam * (2 * Real.tanh t + 2 * t / Real.cosh t ^ 2) =
              2 * (Real.tanh t / Real.cosh t ^ 2 - lam * (Real.tanh t + t / Real.cosh t ^ 2)) := by
            ring
          linarith [h2eq, hmul]
      exact hmono ⟨hu, hle⟩ ⟨le_of_lt hu₀, le_rfl⟩ hle
    · have hanti : AntitoneOn q (Set.Ici u₀) := by
        refine antitoneOn_of_deriv_nonpos (convex_Ici u₀) ?_ ?_ ?_
        · exact fun t _ => (hq_deriv t).continuousAt.continuousWithinAt
        · exact fun t _ => (hq_deriv t).differentiableAt.differentiableWithinAt
        · intro t ht
          rw [interior_Ici] at ht
          have ht_pos : 0 < t := lt_trans hu₀ ht
          rw [(hq_deriv t).deriv]
          have htt : 0 < Real.tanh t := tanh_pos_of_pos' ht_pos
          have hct : 0 < Real.cosh t := Real.cosh_pos t
          have hgt_den : 0 < Real.tanh t + t / Real.cosh t ^ 2 := by positivity
          have hD_lt : Real.cosh u₀ ^ 2 + u₀ / Real.tanh u₀ <
              Real.cosh t ^ 2 + t / Real.tanh t :=
            hD_strict hu₀ ht_pos ht
          have hD_pos : 0 < Real.cosh u₀ ^ 2 + u₀ / Real.tanh u₀ := by positivity
          have hle_lam : (Real.tanh t / Real.cosh t ^ 2) /
              (Real.tanh t + t / Real.cosh t ^ 2) ≤ lam := by
            dsimp only [lam]
            rw [hslope_eq u₀ hu₀, hslope_eq t ht_pos]
            exact le_of_lt (one_div_lt_one_div_of_lt hD_pos hD_lt)
          have hmul := (div_le_iff₀ hgt_den).mp hle_lam
          have h2eq : 2 * Real.tanh t / Real.cosh t ^ 2 -
              lam * (2 * Real.tanh t + 2 * t / Real.cosh t ^ 2) =
              2 * (Real.tanh t / Real.cosh t ^ 2 - lam * (Real.tanh t + t / Real.cosh t ^ 2)) := by
            ring
          linarith [h2eq, hmul]
      exact hanti (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr (le_of_lt hgt)) (le_of_lt hgt)
  dsimp only [q] at hq_le
  linarith

/-- **Theorem 17.4 (Fluctuation-Theorem Discrete TUR with 2-State Attainment).**
For any finite trajectory space with reversal involution `τ`, strictly positive path
distribution `P` (`∑ P = 1`), antisymmetric current `J`, and parameter `u₀ ≥ 0` with
`Σ ≤ 2 u₀ tanh u₀`:
1. `(1/2) Δ(P, P̃) ≤ tanh^2 u₀`, hence `μ_J^2 ≤ tanh^2 u₀ * (V_J + μ_J^2)`;
2. Equivalently, `μ_J^2 ≤ sinh^2 u₀ * V_J` (the Timpanaro–Guarnieri–Goold–Landi bound);
3. Attainment (not uniqueness): the 2-state jump chain `p = exp(u₀) / (exp(u₀) + exp(-u₀))` achieves
   `Σ = 2 u₀ tanh u₀` and `μ_J^2 = sinh^2 u₀ * V_J` simultaneously. -/
theorem tight_fluctuation_tur {Ω : Type*} [Fintype Ω] (τ : Ω → Ω)
    (hτ : Function.Involutive τ) (P J : Ω → ℝ)
    (hPpos : ∀ ω, 0 < P ω) (hPsum : ∑ ω : Ω, P ω = 1)
    (hJanti : ∀ ω, J (τ ω) = -J ω)
    {u₀ : ℝ} (hu₀ : 0 ≤ u₀) (hSig : entropyProd τ P ≤ 2 * u₀ * Real.tanh u₀) :
    triDiscrim τ P / 2 ≤ Real.tanh u₀ ^ 2 ∧
    meanCurrent P J ^ 2 ≤ Real.tanh u₀ ^ 2 * (varCurrent P J + meanCurrent P J ^ 2) ∧
    meanCurrent P J ^ 2 ≤ Real.sinh u₀ ^ 2 * varCurrent P J ∧
    (let p := Real.exp u₀ / (Real.exp u₀ + Real.exp (-u₀));
      entropyProd Bool.not (binDist p) = 2 * u₀ * Real.tanh u₀ ∧
      meanCurrent (binDist p) binCurrent ^ 2 =
        Real.sinh u₀ ^ 2 * varCurrent (binDist p) binCurrent) := by
  have htri_le : triDiscrim τ P / 2 ≤ Real.tanh u₀ ^ 2 := by
    rcases eq_or_lt_of_le hu₀ with rfl | hu₀_pos
    · simp only [mul_zero, Real.tanh_zero, zero_pow two_ne_zero] at hSig ⊢
      have htri_nonneg : 0 ≤ triDiscrim τ P / 2 :=
        div_nonneg (Finset.sum_nonneg (fun ω _ =>
          div_nonneg (sq_nonneg _) (by linarith [hPpos ω, hPpos (τ ω)]))) zero_le_two
      have hlin := (linear_second_moment_tur τ hτ P J hPpos hJanti).1
      linarith
    · let lam := (Real.tanh u₀ / Real.cosh u₀ ^ 2) /
        (Real.tanh u₀ + u₀ / Real.cosh u₀ ^ 2)
      have hlam_nonneg : 0 ≤ lam := by
        have ht0 := tanh_pos_of_pos' hu₀_pos
        have hc0 := Real.cosh_pos u₀
        positivity
      rw [half_triDiscrim_sym_repr τ P hPpos]
      calc ∑ ω : Ω, symDist τ P ω * Real.tanh (|Real.log (P ω / P (τ ω))| / 2) ^ 2
          ≤ ∑ ω : Ω, symDist τ P ω *
              (Real.tanh u₀ ^ 2 +
                lam * (2 * (|Real.log (P ω / P (τ ω))| / 2) *
                  Real.tanh (|Real.log (P ω / P (τ ω))| / 2) - 2 * u₀ * Real.tanh u₀)) := by
            refine Finset.sum_le_sum (fun ω _ => ?_)
            have hμ : 0 ≤ symDist τ P ω := by
              unfold symDist; linarith [hPpos ω, hPpos (τ ω)]
            exact mul_le_mul_of_nonneg_left
              (tanh_sq_supporting_tangent hu₀_pos _ (div_nonneg (abs_nonneg _) zero_le_two)) hμ
        _ = (∑ ω : Ω, symDist τ P ω) * (Real.tanh u₀ ^ 2 - lam * (2 * u₀ * Real.tanh u₀)) +
            lam * (∑ ω : Ω, symDist τ P ω *
              (2 * (|Real.log (P ω / P (τ ω))| / 2) *
                Real.tanh (|Real.log (P ω / P (τ ω))| / 2))) := by
            rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
            refine Finset.sum_congr rfl (fun ω _ => by ring)
        _ = Real.tanh u₀ ^ 2 + lam * (entropyProd τ P - 2 * u₀ * Real.tanh u₀) := by
            rw [symDist_sum τ hτ P hPsum, ← entropyProd_sym_repr τ hτ P hPpos]; ring
        _ ≤ Real.tanh u₀ ^ 2 := by nlinarith
  have hm2_nonneg : 0 ≤ varCurrent P J + meanCurrent P J ^ 2 := by
    have : varCurrent P J + meanCurrent P J ^ 2 = secondMoment P J := by unfold varCurrent; ring
    rw [this]; exact Finset.sum_nonneg (fun ω _ => mul_nonneg (le_of_lt (hPpos ω)) (sq_nonneg _))
  have hbound1 : meanCurrent P J ^ 2 ≤ Real.tanh u₀ ^ 2 * (varCurrent P J + meanCurrent P J ^ 2) :=
    le_trans (triangular_discrimination_tur τ hτ P J hPpos hJanti).1
      (mul_le_mul_of_nonneg_right htri_le hm2_nonneg)
  have hbound2 : meanCurrent P J ^ 2 ≤ Real.sinh u₀ ^ 2 * varCurrent P J := by
    have h1 : (1 - Real.tanh u₀ ^ 2) * meanCurrent P J ^ 2 ≤
        Real.tanh u₀ ^ 2 * varCurrent P J := by linarith
    rw [one_sub_tanh_sq, Real.tanh_eq_sinh_div_cosh, div_pow] at h1
    have hc2 : 0 < Real.cosh u₀ ^ 2 := sq_pos_of_pos (Real.cosh_pos u₀)
    have hmul := mul_le_mul_of_nonneg_left h1 (le_of_lt hc2)
    have hlhs : Real.cosh u₀ ^ 2 * (1 / Real.cosh u₀ ^ 2 * meanCurrent P J ^ 2) =
        meanCurrent P J ^ 2 := by field_simp [ne_of_gt hc2]
    have hrhs : Real.cosh u₀ ^ 2 * (Real.sinh u₀ ^ 2 / Real.cosh u₀ ^ 2 * varCurrent P J) =
        Real.sinh u₀ ^ 2 * varCurrent P J := by field_simp [ne_of_gt hc2]
    linarith
  refine ⟨htri_le, hbound1, hbound2, ?_⟩
  dsimp only
  set p := Real.exp u₀ / (Real.exp u₀ + Real.exp (-u₀))
  have hden_pos : 0 < Real.exp u₀ + Real.exp (-u₀) := by positivity
  have h1p : 1 - p = Real.exp (-u₀) / (Real.exp u₀ + Real.exp (-u₀)) := by
    dsimp only [p]; field_simp [ne_of_gt hden_pos]; ring
  have h2p : 2 * p - 1 = Real.tanh u₀ := by
    dsimp only [p]
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    field_simp [ne_of_gt hden_pos]; ring
  have h4p : 4 * p * (1 - p) = 1 / Real.cosh u₀ ^ 2 := by
    rw [h1p]; dsimp only [p]
    rw [Real.cosh_eq]
    have hex : Real.exp u₀ * Real.exp (-u₀) = 1 := by rw [← Real.exp_add, add_neg_cancel, Real.exp_zero]
    field_simp [ne_of_gt hden_pos]
    nlinarith [hex]
  have hratio : p / (1 - p) = Real.exp (2 * u₀) := by
    rw [h1p]; dsimp only [p]
    field_simp [ne_of_gt hden_pos, ne_of_gt (Real.exp_pos (-u₀))]
    rw [← Real.exp_add]; congr 1; ring
  have hmu_eq : meanCurrent (binDist p) binCurrent = 2 * p - 1 := by
    unfold meanCurrent binDist binCurrent; simp only [Fintype.sum_bool]; ring
  have hvar_eq : varCurrent (binDist p) binCurrent = 4 * p * (1 - p) := by
    unfold varCurrent secondMoment meanCurrent binDist binCurrent
    simp only [Fintype.sum_bool]; ring
  have hsig_eq : entropyProd Bool.not (binDist p) = (2 * p - 1) * Real.log (p / (1 - p)) := by
    unfold entropyProd binDist
    simp only [Fintype.sum_bool, Bool.not_true, Bool.not_false]
    have hp_pos : 0 < p := div_pos (Real.exp_pos u₀) hden_pos
    have h1p_pos : 0 < 1 - p := by rw [h1p]; exact div_pos (Real.exp_pos (-u₀)) hden_pos
    rw [Real.log_div (ne_of_gt h1p_pos) (ne_of_gt hp_pos),
        Real.log_div (ne_of_gt hp_pos) (ne_of_gt h1p_pos)]
    ring
  constructor
  · rw [hsig_eq, h2p, hratio, Real.log_exp]; ring
  · rw [hmu_eq, hvar_eq, h2p, h4p, Real.tanh_eq_sinh_div_cosh, div_pow]
    ring

/-- **Theorem 17.5 (Hasegawa–Van Vu Exponential Discrete TUR & Minimum Dissipation Law).**
For any finite trajectory space with reversal involution `τ`, strictly positive path
distribution `P` (`∑ P = 1`), and antisymmetric current `J`:
1. `0 ≤ Σ` and `μ_J^2 ≤ ((exp Σ - 1) / 2) * V_J`;
2. Whenever `V_J > 0`, `μ_J^2 / V_J ≤ (exp Σ - 1) / 2` and
   `Real.log (1 + 2 * (μ_J^2 / V_J)) ≤ Σ`. -/
theorem discrete_exponential_tur {Ω : Type*} [Fintype Ω] (τ : Ω → Ω)
    (hτ : Function.Involutive τ) (P J : Ω → ℝ)
    (hPpos : ∀ ω, 0 < P ω) (hPsum : ∑ ω : Ω, P ω = 1)
    (hJanti : ∀ ω, J (τ ω) = -J ω) :
    0 ≤ entropyProd τ P ∧
    meanCurrent P J ^ 2 ≤ ((Real.exp (entropyProd τ P) - 1) / 2) * varCurrent P J ∧
    (0 < varCurrent P J →
      meanCurrent P J ^ 2 / varCurrent P J ≤ (Real.exp (entropyProd τ P) - 1) / 2 ∧
      Real.log (1 + 2 * (meanCurrent P J ^ 2 / varCurrent P J)) ≤ entropyProd τ P) := by
  have hSig_nonneg : 0 ≤ entropyProd τ P := by
    have h1 : 0 ≤ triDiscrim τ P / 2 :=
      div_nonneg (Finset.sum_nonneg (fun ω _ =>
        div_nonneg (sq_nonneg _) (by linarith [hPpos ω, hPpos (τ ω)]))) zero_le_two
    have h2 := (linear_second_moment_tur τ hτ P J hPpos hJanti).1
    linarith
  -- Find u₀ ∈ [0, Σ + 1] with 2 u₀ tanh u₀ = Σ via the Intermediate Value Theorem.
  set sig := entropyProd τ P
  let g : ℝ → ℝ := fun t => 2 * t * Real.tanh t
  have hg_cont : Continuous g := by
    have hfun : (fun t => 2 * t * (Real.sinh t / Real.cosh t)) = g := by
      ext t; dsimp only [g]; rw [Real.tanh_eq_sinh_div_cosh]
    rw [← hfun]
    exact (continuous_const.mul continuous_id).mul
      (Real.continuous_sinh.div Real.continuous_cosh (fun t => ne_of_gt (Real.cosh_pos t)))
  have hg0 : g 0 = 0 := by dsimp only [g]; simp
  have hgt_half : (1 : ℝ) / 2 < Real.tanh (sig + 1) := by
    rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
    have h1 : (1 : ℝ) ≤ sig + 1 := by linarith
    have he1 : (2 : ℝ) < Real.exp (sig + 1) := by
      have hs := Real.sum_le_exp_of_nonneg (show (0 : ℝ) ≤ sig + 1 by linarith) 3
      simp only [Finset.sum_range_succ, Finset.sum_range_zero, Nat.factorial] at hs
      norm_num at hs
      nlinarith
    have hpos : 0 < Real.exp (sig + 1) := Real.exp_pos _
    have hneg : Real.exp (-(sig + 1)) = (Real.exp (sig + 1))⁻¹ := Real.exp_neg _
    rw [hneg]
    have hden : 0 < Real.exp (sig + 1) + (Real.exp (sig + 1))⁻¹ := by positivity
    rw [div_lt_div_iff₀ two_pos (by positivity)]
    have hprod : Real.exp (sig + 1) * (Real.exp (sig + 1))⁻¹ = 1 := mul_inv_cancel₀ (ne_of_gt hpos)
    nlinarith [he1, hprod, inv_pos.mpr hpos]
  have hg_hi : sig ≤ g (sig + 1) := by
    dsimp only [g]; nlinarith
  have hmem : sig ∈ Set.Icc (g 0) (g (sig + 1)) := ⟨by linarith [hg0], hg_hi⟩
  obtain ⟨u₀, hu₀_mem, hu₀_eq⟩ :=
    intermediate_value_Icc (show (0 : ℝ) ≤ sig + 1 by linarith) hg_cont.continuousOn hmem
  have htight := (tight_fluctuation_tur τ hτ P J hPpos hPsum hJanti hu₀_mem.1
    (le_of_eq hu₀_eq.symm)).2.2.1
  have hsinh_le : Real.sinh u₀ ^ 2 ≤ (Real.exp sig - 1) / 2 := by
    have hlc := log_cosh_two_le hu₀_mem.1
    have hexp := Real.exp_le_exp.mpr hlc
    rw [Real.exp_log (Real.cosh_pos (2 * u₀))] at hexp
    have h2 : 2 * u₀ * Real.tanh u₀ = sig := hu₀_eq
    rw [h2] at hexp
    have hid : Real.cosh (2 * u₀) = 1 + 2 * Real.sinh u₀ ^ 2 := by
      rw [Real.cosh_two_mul]
      have hcs := Real.cosh_sq_sub_sinh_sq u₀
      linarith
    linarith
  have hvar_nonneg : 0 ≤ varCurrent P J := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset Ω)
      (fun ω => Real.sqrt (P ω)) (fun ω => Real.sqrt (P ω) * J ω)
    have hfg : ∑ ω : Ω, Real.sqrt (P ω) * (Real.sqrt (P ω) * J ω) = meanCurrent P J := by
      unfold meanCurrent
      refine Finset.sum_congr rfl (fun ω _ => ?_)
      rw [← mul_assoc, Real.mul_self_sqrt (le_of_lt (hPpos ω))]
    have hf2 : ∑ ω : Ω, Real.sqrt (P ω) ^ 2 = 1 := by
      rw [← hPsum]
      exact Finset.sum_congr rfl (fun ω _ => Real.sq_sqrt (le_of_lt (hPpos ω)))
    have hg2 : ∑ ω : Ω, (Real.sqrt (P ω) * J ω) ^ 2 = secondMoment P J := by
      unfold secondMoment
      refine Finset.sum_congr rfl (fun ω _ => ?_)
      rw [mul_pow, Real.sq_sqrt (le_of_lt (hPpos ω))]
    rw [hfg, hf2, hg2, one_mul] at hcs
    unfold varCurrent; linarith
  have hexp_bound : meanCurrent P J ^ 2 ≤ ((Real.exp sig - 1) / 2) * varCurrent P J :=
    le_trans htight (mul_le_mul_of_nonneg_right hsinh_le hvar_nonneg)
  refine ⟨hSig_nonneg, hexp_bound, ?_⟩
  intro hvpos
  have hsnr : meanCurrent P J ^ 2 / varCurrent P J ≤ (Real.exp sig - 1) / 2 :=
    (div_le_iff₀ hvpos).mpr hexp_bound
  have h1 : 1 + 2 * (meanCurrent P J ^ 2 / varCurrent P J) ≤ Real.exp sig := by linarith
  have h1pos : 0 < 1 + 2 * (meanCurrent P J ^ 2 / varCurrent P J) := by
    have : 0 ≤ meanCurrent P J ^ 2 / varCurrent P J := div_nonneg (sq_nonneg _) (le_of_lt hvpos)
    linarith
  have hlog : Real.log (1 + 2 * (meanCurrent P J ^ 2 / varCurrent P J)) ≤ sig := by
    rw [Real.log_le_iff_le_exp h1pos]; exact h1
  exact ⟨hsnr, hlog⟩

/-! ### Part 4: Multi-Current Orthogonal Precision-Sum & Dissipation-Independent Ceiling -/

/-- **Theorem 17.6 (Multi-Current Orthogonal Precision-Sum Bound & `1/(k-1)` Ceiling).**
Suppose `J : Fin k → Ω → ℝ` is a family of `k` antisymmetric currents that are pairwise
orthogonal under the symmetrized trajectory measure `μ_sym`:
`∑ ω, μ_sym(ω) * J_a(ω) * J_b(ω) = 0` for `a ≠ b`, with positive second moments `M_{2,a} > 0`.
Then:
1. **Bessel Precision-Sum Ceiling:**
   `∑_{a=1}^k μ_{J_a}^2 / (V_{J_a} + μ_{J_a}^2) ≤ (1/2) Δ(P, P̃) < 1`;
2. **Fluctuation-Theorem Multi-Current Ceiling:** whenever `Σ ≤ 2 u₀ tanh u₀` (`u₀ ≥ 0`),
   `∑_{a=1}^k μ_{J_a}^2 / (V_{J_a} + μ_{J_a}^2) ≤ tanh^2 u₀`;
3. **Dissipation-Independent `1/(k-1)` Simultaneous-SNR Impossibility:** for `k ≥ 2`, if every
   channel has `V_{J_a} > 0` and achieves `SNR_a^2 = μ_{J_a}^2 / V_{J_a} ≥ s ≥ 0`, then
   `s ≤ tanh^2 u₀ / (k - tanh^2 u₀) < 1 / (k - 1)` — even in the infinite-dissipation limit
   `Σ → ∞`, `k ≥ 2` orthogonal discrete-time currents can never simultaneously exceed
   `SNR^2 = 1 / (k - 1)`. -/
theorem multi_current_snr_ceiling {Ω : Type*} [Fintype Ω] [Nonempty Ω] {k : ℕ}
    (τ : Ω → Ω) (hτ : Function.Involutive τ) (P : Ω → ℝ)
    (hPpos : ∀ ω, 0 < P ω) (hPsum : ∑ ω : Ω, P ω = 1)
    (J : Fin k → Ω → ℝ) (hJanti : ∀ a ω, J a (τ ω) = -J a ω)
    (hM2pos : ∀ a, 0 < secondMoment P (J a))
    (horth : ∀ a b, a ≠ b → ∑ ω : Ω, symDist τ P ω * J a ω * J b ω = 0)
    {u₀ : ℝ} (hu₀ : 0 ≤ u₀) (hSig : entropyProd τ P ≤ 2 * u₀ * Real.tanh u₀) :
    ∑ a : Fin k, meanCurrent P (J a) ^ 2 / (varCurrent P (J a) + meanCurrent P (J a) ^ 2) ≤
      triDiscrim τ P / 2 ∧
    triDiscrim τ P / 2 < 1 ∧
    ∑ a : Fin k, meanCurrent P (J a) ^ 2 / (varCurrent P (J a) + meanCurrent P (J a) ^ 2) ≤
      Real.tanh u₀ ^ 2 ∧
    (2 ≤ k → ∀ s : ℝ, 0 ≤ s →
      (∀ a : Fin k, 0 < varCurrent P (J a) ∧ s ≤ meanCurrent P (J a) ^ 2 / varCurrent P (J a)) →
      s ≤ Real.tanh u₀ ^ 2 / ((k : ℝ) - Real.tanh u₀ ^ 2) ∧
      Real.tanh u₀ ^ 2 / ((k : ℝ) - Real.tanh u₀ ^ 2) < 1 / ((k : ℝ) - 1)) := by
  let v : Ω → ℝ := fun ω => (P ω - P (τ ω)) / (P ω + P (τ ω))
  let c : Fin k → ℝ := fun a => meanCurrent P (J a) / secondMoment P (J a)
  have hinner : ∀ a : Fin k, ∑ ω : Ω, symDist τ P ω * v ω * J a ω = meanCurrent P (J a) := by
    intro a
    have hrev : ∑ ω : Ω, P (τ ω) * (-J a ω) = ∑ ω : Ω, P ω * J a ω := by
      have h := sum_comp_invol τ hτ (fun ω => P ω * J a ω)
      simpa [hJanti a] using h
    have hmu_sym : meanCurrent P (J a) = ∑ ω : Ω, (P ω - P (τ ω)) / 2 * J a ω := by
      unfold meanCurrent
      calc ∑ ω : Ω, P ω * J a ω
          = ((∑ ω : Ω, P ω * J a ω) + ∑ ω : Ω, P (τ ω) * (-J a ω)) / 2 := by rw [hrev]; ring
        _ = (∑ ω : Ω, (P ω * J a ω + P (τ ω) * (-J a ω))) / 2 := by rw [Finset.sum_add_distrib]
        _ = ∑ ω : Ω, ((P ω * J a ω + P (τ ω) * (-J a ω)) / 2) := by rw [Finset.sum_div]
        _ = ∑ ω : Ω, (P ω - P (τ ω)) / 2 * J a ω := Finset.sum_congr rfl (fun ω _ => by ring)
    rw [hmu_sym]
    refine Finset.sum_congr rfl (fun ω _ => ?_)
    have hsp : P ω + P (τ ω) ≠ 0 := ne_of_gt (by linarith [hPpos ω, hPpos (τ ω)])
    dsimp only [symDist, v]
    field_simp [hsp]
  have hnorm_J : ∀ a : Fin k, ∑ ω : Ω, symDist τ P ω * J a ω ^ 2 = secondMoment P (J a) := by
    intro a
    have hrev : ∑ ω : Ω, P (τ ω) * J a ω ^ 2 = ∑ ω : Ω, P ω * J a ω ^ 2 := by
      have h := sum_comp_invol τ hτ (fun ω => P ω * J a ω ^ 2)
      simpa [hJanti a, neg_sq] using h
    unfold secondMoment symDist
    calc ∑ ω : Ω, (P ω + P (τ ω)) / 2 * J a ω ^ 2
        = ∑ ω : Ω, ((P ω * J a ω ^ 2 + P (τ ω) * J a ω ^ 2) / 2) :=
            Finset.sum_congr rfl (fun ω _ => by ring)
      _ = (∑ ω : Ω, (P ω * J a ω ^ 2 + P (τ ω) * J a ω ^ 2)) / 2 := by rw [← Finset.sum_div]
      _ = ((∑ ω : Ω, P ω * J a ω ^ 2) + ∑ ω : Ω, P (τ ω) * J a ω ^ 2) / 2 := by
            rw [Finset.sum_add_distrib]
      _ = ∑ ω : Ω, P ω * J a ω ^ 2 := by rw [hrev]; ring
  have hnorm_v : ∑ ω : Ω, symDist τ P ω * v ω ^ 2 = triDiscrim τ P / 2 := by
    unfold symDist triDiscrim
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl (fun ω _ => ?_)
    have hsp : P ω + P (τ ω) ≠ 0 := ne_of_gt (by linarith [hPpos ω, hPpos (τ ω)])
    dsimp only [v]; field_simp [hsp]
  -- Nonnegativity of residual L^2 norm gives Bessel's inequality directly:
  have hres_nonneg :
      0 ≤ ∑ ω : Ω, symDist τ P ω * (v ω - ∑ a : Fin k, c a * J a ω) ^ 2 :=
    Finset.sum_nonneg (fun ω _ =>
      mul_nonneg (by unfold symDist; linarith [hPpos ω, hPpos (τ ω)]) (sq_nonneg _))
  have hres_expand :
      ∑ ω : Ω, symDist τ P ω * (v ω - ∑ a : Fin k, c a * J a ω) ^ 2 =
        triDiscrim τ P / 2 - ∑ a : Fin k, meanCurrent P (J a) ^ 2 / secondMoment P (J a) := by
    have hpt : ∀ ω : Ω,
        symDist τ P ω * (v ω - ∑ a : Fin k, c a * J a ω) ^ 2 =
          symDist τ P ω * v ω ^ 2 -
          2 * (∑ a : Fin k, c a * (symDist τ P ω * v ω * J a ω)) +
          ∑ a : Fin k, ∑ b : Fin k, c a * c b * (symDist τ P ω * J a ω * J b ω) := by
      intro ω
      rw [sub_sq, mul_add, mul_sub]
      have h1 : symDist τ P ω * (2 * v ω * ∑ a : Fin k, c a * J a ω) =
          2 * ∑ a : Fin k, c a * (symDist τ P ω * v ω * J a ω) := by
        rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
        exact Finset.sum_congr rfl (fun a _ => by ring)
      have h2 : symDist τ P ω * (∑ a : Fin k, c a * J a ω) ^ 2 =
          ∑ a : Fin k, ∑ b : Fin k, c a * c b * (symDist τ P ω * J a ω * J b ω) := by
        rw [sq, Finset.sum_mul, Finset.mul_sum]
        refine Finset.sum_congr rfl (fun a _ => ?_)
        rw [Finset.mul_sum, Finset.mul_sum]
        exact Finset.sum_congr rfl (fun b _ => by ring)
      rw [h1, h2]
    calc ∑ ω : Ω, symDist τ P ω * (v ω - ∑ a : Fin k, c a * J a ω) ^ 2
        = ∑ ω : Ω, (symDist τ P ω * v ω ^ 2 -
            2 * (∑ a : Fin k, c a * (symDist τ P ω * v ω * J a ω)) +
            ∑ a : Fin k, ∑ b : Fin k, c a * c b * (symDist τ P ω * J a ω * J b ω)) :=
            Finset.sum_congr rfl (fun ω _ => hpt ω)
      _ = (∑ ω : Ω, symDist τ P ω * v ω ^ 2) -
          2 * (∑ a : Fin k, c a * ∑ ω : Ω, symDist τ P ω * v ω * J a ω) +
          ∑ a : Fin k, ∑ b : Fin k, c a * c b * ∑ ω : Ω, symDist τ P ω * J a ω * J b ω := by
            rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
            congr 1
            · congr 1
              rw [Finset.sum_comm]
              congr 1; refine Finset.sum_congr rfl (fun a _ => by rw [← Finset.mul_sum])
            · rw [Finset.sum_comm]
              refine Finset.sum_congr rfl (fun a _ => ?_)
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl (fun b _ => ?_)
              rw [← Finset.mul_sum]
      _ = triDiscrim τ P / 2 -
          2 * (∑ a : Fin k, c a * meanCurrent P (J a)) +
          ∑ a : Fin k, c a ^ 2 * secondMoment P (J a) := by
            rw [hnorm_v]
            congr 1
            · congr 2; refine Finset.sum_congr rfl (fun a _ => by rw [hinner a])
            · refine Finset.sum_congr rfl (fun a _ => ?_)
              rw [Finset.sum_eq_single a]
              · have hsq : ∑ ω : Ω, symDist τ P ω * J a ω * J a ω = secondMoment P (J a) := by
                  rw [← hnorm_J a]; exact Finset.sum_congr rfl (fun ω _ => by ring)
                rw [hsq]; ring
              · intro b _ hba; rw [horth a b (Ne.symm hba), mul_zero]
              · intro ha; exact absurd (Finset.mem_univ a) ha
      _ = triDiscrim τ P / 2 - ∑ a : Fin k, meanCurrent P (J a) ^ 2 / secondMoment P (J a) := by
            have hterm1 : ∑ a : Fin k, c a * meanCurrent P (J a) =
                ∑ a : Fin k, meanCurrent P (J a) ^ 2 / secondMoment P (J a) := by
              refine Finset.sum_congr rfl (fun a _ => ?_); dsimp only [c]; ring
            have hterm2 : ∑ a : Fin k, c a ^ 2 * secondMoment P (J a) =
                ∑ a : Fin k, meanCurrent P (J a) ^ 2 / secondMoment P (J a) := by
              refine Finset.sum_congr rfl (fun a _ => ?_)
              dsimp only [c]; field_simp [ne_of_gt (hM2pos a)]
            rw [hterm1, hterm2]; ring
  have hbessel :
      ∑ a : Fin k, meanCurrent P (J a) ^ 2 / (varCurrent P (J a) + meanCurrent P (J a) ^ 2) ≤
        triDiscrim τ P / 2 := by
    have hvm : ∀ a : Fin k, varCurrent P (J a) + meanCurrent P (J a) ^ 2 = secondMoment P (J a) :=
      fun a => by unfold varCurrent; ring
    have heq : ∑ a : Fin k, meanCurrent P (J a) ^ 2 /
          (varCurrent P (J a) + meanCurrent P (J a) ^ 2) =
        ∑ a : Fin k, meanCurrent P (J a) ^ 2 / secondMoment P (J a) :=
      Finset.sum_congr rfl (fun a _ => by rw [hvm a])
    rw [heq]; linarith
  have htri_lt1 : triDiscrim τ P / 2 < 1 := by
    rw [← symDist_sum τ hτ P hPsum]
    unfold triDiscrim symDist
    rw [Finset.sum_div]
    refine Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun ω _ => ?_)
    have hp : 0 < P ω := hPpos ω
    have hq : 0 < P (τ ω) := hPpos (τ ω)
    have hsp : 0 < P ω + P (τ ω) := by linarith
    rw [div_div, div_lt_div_iff₀ (by linarith) two_pos]
    nlinarith [mul_pos hp hq]
  have htri_tanh : triDiscrim τ P / 2 ≤ Real.tanh u₀ ^ 2 := by
    -- Pick the trivial zero current to invoke tight_fluctuation_tur's first projection
    exact (tight_fluctuation_tur τ hτ P (fun _ => 0) hPpos hPsum (fun _ => by simp) hu₀ hSig).1
  have hbessel_tanh :
      ∑ a : Fin k, meanCurrent P (J a) ^ 2 / (varCurrent P (J a) + meanCurrent P (J a) ^ 2) ≤
        Real.tanh u₀ ^ 2 :=
    le_trans hbessel htri_tanh
  refine ⟨hbessel, htri_lt1, hbessel_tanh, ?_⟩
  intro hk2 s hs hchan
  have hkR : (2 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk2
  have ht_nonneg : 0 ≤ Real.tanh u₀ := tanh_nonneg_of_nonneg hu₀
  have ht_lt1 : Real.tanh u₀ < 1 := tanh_lt_one u₀
  have ht2_lt1 : Real.tanh u₀ ^ 2 < 1 := by nlinarith
  have hden_pos : 0 < (k : ℝ) - Real.tanh u₀ ^ 2 := by linarith
  have hterm_ge : ∀ a : Fin k, s / (1 + s) ≤
      meanCurrent P (J a) ^ 2 / (varCurrent P (J a) + meanCurrent P (J a) ^ 2) := by
    intro a
    obtain ⟨hva, hsnra⟩ := hchan a
    have hm2a : 0 < varCurrent P (J a) + meanCurrent P (J a) ^ 2 := by
      have : 0 ≤ meanCurrent P (J a) ^ 2 := sq_nonneg _; linarith
    rw [div_le_div_iff₀ (by linarith) hm2a]
    have hm := (le_div_iff₀ hva).mp hsnra
    nlinarith
  have hsum_ge : (k : ℝ) * (s / (1 + s)) ≤ Real.tanh u₀ ^ 2 := by
    calc (k : ℝ) * (s / (1 + s))
        = ∑ _a : Fin k, (s / (1 + s)) := by simp [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ a : Fin k, meanCurrent P (J a) ^ 2 /
            (varCurrent P (J a) + meanCurrent P (J a) ^ 2) :=
          Finset.sum_le_sum (fun a _ => hterm_ge a)
      _ ≤ Real.tanh u₀ ^ 2 := hbessel_tanh
  constructor
  · rw [le_div_iff₀ hden_pos]
    have hmul : (k : ℝ) * s ≤ Real.tanh u₀ ^ 2 * (1 + s) := by
      have h1 : (k : ℝ) * s / (1 + s) ≤ Real.tanh u₀ ^ 2 := by
        simpa [mul_div_assoc] using hsum_ge
      exact (div_le_iff₀ (by linarith)).mp h1
    linarith
  · rw [div_lt_div_iff₀ hden_pos (by linarith)]
    nlinarith [ht2_lt1, hkR]

/-! ### Part 5: `k` disjoint biased binary channels approach the `1/(k-1)` ceiling -/

/-- Path distribution on `k` disjoint binary channels, each chosen with probability `1/k` and then
jumping with the 2-state law `binDist p`. -/
noncomputable def channelDist (k : ℕ) (p : ℝ) (ω : Fin k × Bool) : ℝ := binDist p ω.2 / k

/-- Time reversal on `k` channels: flip the jump direction within the channel. -/
def channelRev (k : ℕ) (ω : Fin k × Bool) : Fin k × Bool := (ω.1, !ω.2)

/-- Current `a`: the antisymmetric jump current of channel `a`, zero in all other channels. -/
def channelCurrent (k : ℕ) (a : Fin k) (ω : Fin k × Bool) : ℝ := if ω.1 = a then binCurrent ω.2 else 0

lemma channel_moments {k : ℕ} (hk : 0 < k) {p : ℝ} (a : Fin k) :
    meanCurrent (channelDist k p) (channelCurrent k a) = (2 * p - 1) / k ∧
    secondMoment (channelDist k p) (channelCurrent k a) = 1 / k := by
  have hk' : (k : ℝ) ≠ 0 := by positivity
  constructor
  · unfold meanCurrent channelDist channelCurrent
    rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_bool, binDist, binCurrent]
    rw [Finset.sum_eq_single a]
    · simp; field_simp; ring
    · intro c _ hc; simp [hc]
    · simp
  · unfold secondMoment channelDist channelCurrent
    rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_bool, binDist, binCurrent]
    rw [Finset.sum_eq_single a]
    · simp; field_simp; ring
    · intro c _ hc; simp [hc]
    · simp

/-- Elementary estimate: for `k ≥ 2` and `r ≤ 1` with `k (1 - r) < ε (k - 1)^2`,
`1 / (k - 1) - ε < r / (k - r)`. -/
lemma snr_ratio_close {k r ε : ℝ} (hk : 2 ≤ k) (hr1 : r ≤ 1) (hε : 0 < ε)
    (hsmall : k * (1 - r) < ε * (k - 1) ^ 2) : 1 / (k - 1) - ε < r / (k - r) := by
  have hk1 : 0 < k - 1 := by linarith
  have hkr : 0 < k - r := by linarith
  have hdiff : 1 / (k - 1) - r / (k - r) = k * (1 - r) / ((k - r) * (k - 1)) := by
    field_simp; ring
  have hlt : k * (1 - r) / ((k - r) * (k - 1)) < ε := by
    rw [div_lt_iff₀ (mul_pos hkr hk1)]
    nlinarith [mul_pos hk1 hk1, sq_nonneg (k - 1), mul_pos hε hk1]
  linarith

/-- **Approach to the `1/(k-1)` ceiling (attainment in the limit; orthogonal currents only).**
For every `k ≥ 2` and `ε > 0` there is a bias `p ∈ (1/2, 1)` such that the ensemble of `k`
disjoint binary channels (`channelDist k p`) with the `k` channel currents satisfies all
hypotheses of `multi_current_snr_ceiling` (positive `P`, `∑ P = 1`, antisymmetric currents,
`μ_sym`-orthogonal, positive second moments) and every channel has `V_a > 0` and
`SNR_a² = μ_a² / V_a > 1/(k-1) - ε`. With `multi_current_snr_ceiling` (`SNR² < 1/(k-1)`), the
supremum of simultaneously achievable SNR² over ensembles with `k` pairwise `μ_sym`-orthogonal antisymmetric currents is exactly `1/(k-1)`,
and it is not attained. -/
theorem multi_channel_snr_approaches_ceiling {k : ℕ} (hk : 2 ≤ k) {ε : ℝ} (hε : 0 < ε) :
    ∃ p : ℝ, 1 / 2 < p ∧ p < 1 ∧
      (∀ ω, 0 < channelDist k p ω) ∧ ∑ ω, channelDist k p ω = 1 ∧
      Function.Involutive (channelRev k) ∧
      (∀ a ω, channelCurrent k a (channelRev k ω) = -channelCurrent k a ω) ∧
      (∀ a, 0 < secondMoment (channelDist k p) (channelCurrent k a)) ∧
      (∀ a b, a ≠ b → ∑ ω, symDist (channelRev k) (channelDist k p) ω *
          channelCurrent k a ω * channelCurrent k b ω = 0) ∧
      (∀ a, 0 < varCurrent (channelDist k p) (channelCurrent k a) ∧
        1 / ((k : ℝ) - 1) - ε <
          meanCurrent (channelDist k p) (channelCurrent k a) ^ 2 /
            varCurrent (channelDist k p) (channelCurrent k a)) := by
  have hkpos : 0 < k := by omega
  have hkR : (2 : ℝ) ≤ k := by exact_mod_cast hk
  have hk0 : (0 : ℝ) < k := by linarith
  have hk1 : (0 : ℝ) < (k : ℝ) - 1 := by linarith
  -- choose δ = 1 - p small
  set δ : ℝ := min (1 / 4) (ε * ((k : ℝ) - 1) ^ 2 / (8 * k)) with hδ
  have hδpos : 0 < δ := lt_min (by norm_num) (by positivity)
  have hδ1 : δ ≤ 1 / 4 := min_le_left _ _
  have hδ2 : δ ≤ ε * ((k : ℝ) - 1) ^ 2 / (8 * k) := min_le_right _ _
  refine ⟨1 - δ, by linarith, by linarith, ?_⟩
  set p : ℝ := 1 - δ with hp
  have hp0 : 0 < p := by linarith
  have hp1 : 0 < 1 - p := by linarith
  have hmom := fun a : Fin k => channel_moments hkpos (p := p) a
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro ω
    unfold channelDist
    cases hb : ω.2 <;> simp [binDist, hb] <;> positivity
  · unfold channelDist
    rw [Fintype.sum_prod_type]
    simp only [Fintype.sum_bool, binDist]
    simp
    field_simp
    ring
  · intro ω; simp [channelRev]
  · intro a ω
    unfold channelCurrent channelRev
    by_cases h : ω.1 = a <;> simp [h, binCurrent]
    cases ω.2 <;> simp [binCurrent]
  · intro a; rw [(hmom a).2]; positivity
  · intro a b hab
    unfold channelCurrent
    refine Finset.sum_eq_zero fun ω _ => ?_
    by_cases ha : ω.1 = a
    · have hb : ω.1 ≠ b := fun h => hab (ha.symm.trans h)
      simp [hb]
    · simp [ha]
  · intro a
    have hmean := (hmom a).1
    have hsecond := (hmom a).2
    set r : ℝ := (2 * p - 1) ^ 2 with hr
    have hr1 : r ≤ 1 := by nlinarith
    have hr0 : 0 ≤ r := sq_nonneg _
    have hvar : varCurrent (channelDist k p) (channelCurrent k a) = (k - r) / (k : ℝ) ^ 2 := by
      unfold varCurrent; rw [hsecond, hmean]; field_simp; ring
    have hvpos : 0 < varCurrent (channelDist k p) (channelCurrent k a) := by
      rw [hvar]; apply div_pos <;> [linarith; positivity]
    refine ⟨hvpos, ?_⟩
    have hsnr : meanCurrent (channelDist k p) (channelCurrent k a) ^ 2 /
        varCurrent (channelDist k p) (channelCurrent k a) = r / (k - r) := by
      rw [hvar, hmean]
      have hkr : (k : ℝ) - r ≠ 0 := by linarith
      field_simp
      rw [hr]
    rw [hsnr]
    refine snr_ratio_close hkR hr1 hε ?_
    -- 1 - r = 4 p (1 - p) ≤ 4 δ
    have h1r : 1 - r ≤ 4 * δ := by
      have : 1 - r = 4 * p * (1 - p) := by rw [hr]; ring
      rw [this]; have : 1 - p = δ := by rw [hp]; ring
      rw [this]; nlinarith
    have hδ3 : 8 * (k : ℝ) * δ ≤ ε * ((k : ℝ) - 1) ^ 2 := by
      have := (le_div_iff₀ (by positivity : (0 : ℝ) < 8 * k)).mp hδ2
      linarith
    have h5 := mul_le_mul_of_nonneg_left h1r hk0.le
    have h6 : 0 < ε * ((k : ℝ) - 1) ^ 2 := by positivity
    nlinarith [h5, h6, hδ3]

end Formal.Physics.DiscreteTUR
