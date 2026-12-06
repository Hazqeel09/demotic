import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.MeanInequalities
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Hessian-weighted quantization error bounds, two-variable compensation, bit allocation optimum

Finite, real-valued statements. Modelling assumptions are labelled in each docstring.
1. `diag_hess_quant_ceil`: for round-to-nearest errors `|δ_i| ≤ s_i/2` and diagonal Hessian
   `h_i ≥ 0`, `(1/2) ∑ h_i δ_i² ≤ (1/8) ∑ h_i s_i²`; halving all steps divides the bound by 4.
2. `two_variable_compensation`: for the quadratic `Q(δ₂) = (1/2)(h₁₁δ₁² + 2h₁₂δ₁δ₂ + h₂₂δ₂²)`
   with positive-definite Hessian, `δ₂* = -(h₁₂/h₂₂) δ₁` is the unique minimizer, the minimum is
   the Schur-complement value, and it is below `Q(0)` iff `h₁₂ δ₁ ≠ 0` (the two-variable case of
   the OBS/OBQ update; the full GPTQ algorithm is not formalized).
3. `amgm_sum_floor`, `bit_alloc_lower_bound`, `bit_alloc_attained`, `bit_alloc_unique`:
   high-resolution model `D_i = h_i 4^{-b_i}` with real bit allocations `b` and `∑ b_i = B`:
   `∑ D_i ≥ d (∏ h_i)^{1/d} 4^{-B/d}`, attained exactly at `b_i = B/d + log₄(h_i/G)`
   (`G` = geometric mean of `h`) and only there. No sign constraint `b_i ≥ 0`, no integrality.
4. `outlier_step_inflation`, 5. `group_bound_drop`: scaling consequences of the stated grid model.
-/

namespace Formal.Stats.HessianQuant

open scoped BigOperators

/-- **Theorem 1 (diagonal Hessian rounding-loss bound).**
For nonnegative Hessian diagonals `h : Fin d → ℝ`, quantization steps `s : Fin d → ℝ` (`0 ≤ s i`),
and rounding errors `|δ i| ≤ s i / 2`:
(a) `(1 / 2) * ∑ i, h i * (δ i)^2 ≤ (1 / 8) * ∑ i, h i * (s i)^2`;
(b) Halving every step (`s i ↦ s i / 2`, +1 bit) reduces the distortion ceiling by exact factor `1 / 4`. -/
theorem diag_hess_quant_ceil {d : ℕ} (h s δ : Fin d → ℝ)
    (hh : ∀ i : Fin d, 0 ≤ h i) (hδ : ∀ i : Fin d, |δ i| ≤ s i / 2) :
    (1 / 2 : ℝ) * (∑ i : Fin d, h i * (δ i) ^ 2) ≤ (1 / 8 : ℝ) * (∑ i : Fin d, h i * (s i) ^ 2) ∧
      (1 / 8 : ℝ) * (∑ i : Fin d, h i * (s i / 2) ^ 2) =
        (1 / 4 : ℝ) * ((1 / 8 : ℝ) * (∑ i : Fin d, h i * (s i) ^ 2)) := by
  refine ⟨?_, ?_⟩
  · have hpt : ∀ i : Fin d, (1 / 2 : ℝ) * (h i * (δ i) ^ 2) ≤ (1 / 8 : ℝ) * (h i * (s i) ^ 2) := by
      intro i
      have hsq : (δ i) ^ 2 ≤ (s i / 2) ^ 2 := by
        have h1 : |δ i| ^ 2 ≤ (s i / 2) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (hδ i) 2
        rwa [sq_abs] at h1
      have hhi := hh i
      nlinarith
    rw [Finset.mul_sum, Finset.mul_sum]
    exact Finset.sum_le_sum fun i _ => hpt i
  · rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => by ring

/-- **Theorem 2 (two-variable OBS/OBQ compensation).**
For `h₂₂ > 0`, `h₁₂² < h₁₁ h₂₂` and `Q t = (1/2)(h₁₁ δ₁² + 2 h₁₂ δ₁ t + h₂₂ t²)`, with
`δ₂* = -(h₁₂/h₂₂) δ₁`:
(a) `Q t = (1/2)(h₁₁ - h₁₂²/h₂₂) δ₁² + (1/2) h₂₂ (t - δ₂*)²` for all `t`;
(b) `0 ≤ Q δ₂* ≤ Q t` for all `t`, and `Q t = Q δ₂* → t = δ₂*` (unique minimizer);
(c) `Q δ₂* ≤ Q 0`, and `Q δ₂* < Q 0 ↔ h₁₂ δ₁ ≠ 0`. -/
theorem two_variable_compensation {h₁₁ h₁₂ h₂₂ δ₁ : ℝ}
    (h22 : 0 < h₂₂) (hpd : h₁₂ ^ 2 < h₁₁ * h₂₂) :
    let δ2Star : ℝ := -(h₁₂ / h₂₂) * δ₁
    let Q : ℝ → ℝ := fun t => (1 / 2 : ℝ) * (h₁₁ * δ₁ ^ 2 + 2 * h₁₂ * δ₁ * t + h₂₂ * t ^ 2)
    (∀ t, Q t = (1 / 2 : ℝ) * (h₁₁ - h₁₂ ^ 2 / h₂₂) * δ₁ ^ 2 +
        (1 / 2 : ℝ) * h₂₂ * (t - δ2Star) ^ 2) ∧
      0 ≤ Q δ2Star ∧ (∀ t, Q δ2Star ≤ Q t) ∧ (∀ t, Q t = Q δ2Star → t = δ2Star) ∧
      Q δ2Star ≤ Q 0 ∧ (Q δ2Star < Q 0 ↔ h₁₂ * δ₁ ≠ 0) := by
  intro δ2Star Q
  have h22_ne : h₂₂ ≠ 0 := ne_of_gt h22
  have hid : ∀ t : ℝ,
      Q t = (1 / 2 : ℝ) * (h₁₁ - h₁₂ ^ 2 / h₂₂) * δ₁ ^ 2 + (1 / 2 : ℝ) * h₂₂ * (t - δ2Star) ^ 2 := by
    intro t
    dsimp [Q, δ2Star]
    field_simp [h22_ne]; ring
  have hQstar : Q δ2Star = (1 / 2 : ℝ) * (h₁₁ - h₁₂ ^ 2 / h₂₂) * δ₁ ^ 2 := by
    rw [hid δ2Star]; ring
  have hschur_pos : 0 < h₁₁ - h₁₂ ^ 2 / h₂₂ := by
    have : h₁₂ ^ 2 / h₂₂ < h₁₁ := (div_lt_iff₀ h22).mpr hpd
    linarith
  have hQ0 : Q 0 = (1 / 2 : ℝ) * h₁₁ * δ₁ ^ 2 := by dsimp [Q]; ring
  have hdiff : Q 0 - Q δ2Star = (1 / 2 : ℝ) * (h₁₂ * δ₁) ^ 2 / h₂₂ := by
    rw [hQ0, hQstar]; field_simp [h22_ne]; ring
  refine ⟨hid, ?_, ?_, ?_, ?_, ?_⟩
  · rw [hQstar]; positivity
  · intro t
    rw [hid t, hQstar]
    have : 0 ≤ (1 / 2 : ℝ) * h₂₂ * (t - δ2Star) ^ 2 := by positivity
    linarith
  · intro t ht
    rw [hid t, hQstar] at ht
    have h0 : (1 / 2 : ℝ) * h₂₂ * (t - δ2Star) ^ 2 = 0 := by linarith
    have h1 : (t - δ2Star) ^ 2 = 0 := by
      rcases mul_eq_zero.mp h0 with h | h
      · exact absurd h (by positivity)
      · exact h
    exact sub_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp h1)
  · have : 0 ≤ (1 / 2 : ℝ) * (h₁₂ * δ₁) ^ 2 / h₂₂ := by positivity
    linarith
  · constructor
    · intro hlt hz
      rw [hz] at hdiff
      simp at hdiff
      linarith
    · intro hne
      have hpos : 0 < (1 / 2 : ℝ) * (h₁₂ * δ₁) ^ 2 / h₂₂ := by
        have : 0 < (h₁₂ * δ₁) ^ 2 := sq_pos_of_ne_zero hne
        positivity
      linarith

/-- **Lemma (AM-GM).** For `d ≥ 1` and `D i ≥ 0`, `d * (∏ D i)^(1/d) ≤ ∑ D i`
(weighted AM-GM from Mathlib, `Real.geom_mean_le_arith_mean_weighted`). -/
theorem amgm_sum_floor {d : ℕ} (hd : 0 < d) (D : Fin d → ℝ) (hD : ∀ i : Fin d, 0 ≤ D i) :
    (d : ℝ) * (∏ i : Fin d, D i) ^ ((d : ℝ)⁻¹) ≤ ∑ i : Fin d, D i := by
  have hdpos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have hdne : (d : ℝ) ≠ 0 := ne_of_gt hdpos
  have hw_nn : ∀ i ∈ (Finset.univ : Finset (Fin d)), (0 : ℝ) ≤ (d : ℝ)⁻¹ := fun _ _ =>
    le_of_lt (inv_pos.mpr hdpos)
  have hw_sum : ∑ _i ∈ (Finset.univ : Finset (Fin d)), (d : ℝ)⁻¹ = 1 := by
    simp [Finset.sum_const, nsmul_eq_mul, mul_inv_cancel₀ hdne]
  have hamgm := Real.geom_mean_le_arith_mean_weighted Finset.univ (fun _ => (d : ℝ)⁻¹) D
    hw_nn hw_sum (fun i _ => hD i)
  have hprod : (∏ i : Fin d, D i ^ ((d : ℝ)⁻¹)) = (∏ i : Fin d, D i) ^ ((d : ℝ)⁻¹) :=
    Real.finsetProd_rpow Finset.univ D (fun i _ => hD i) ((d : ℝ)⁻¹)
  rw [hprod, ← Finset.mul_sum] at hamgm
  have hmul := mul_le_mul_of_nonneg_left hamgm (le_of_lt hdpos)
  have hrhs : (d : ℝ) * ((d : ℝ)⁻¹ * ∑ i : Fin d, D i) = ∑ i : Fin d, D i := by
    rw [← mul_assoc, mul_inv_cancel₀ hdne, one_mul]
  linarith


/-- Layer distortion model (high-resolution quantization): layer `i` with `b i` bits has
distortion `h i * 4^(-b i)`; this is a modelling assumption, not derived here. -/
noncomputable def bitLoss {d : ℕ} (h b : Fin d → ℝ) : ℝ :=
  ∑ i : Fin d, h i * Real.exp (-(b i * Real.log 4))

/-- Closed-form optimum value `d (∏ h)^(1/d) 4^(-B/d)` of `bitLoss` under `∑ b = B`
(proved to be the minimum in `bit_alloc_lower_bound` and `bit_alloc_attained`). -/
noncomputable def bitOpt {d : ℕ} (h : Fin d → ℝ) (B : ℝ) : ℝ :=
  (d : ℝ) * (∏ i : Fin d, h i) ^ ((d : ℝ)⁻¹) * Real.exp (-(B * Real.log 4 / (d : ℝ)))

/-- The candidate minimizer `b* i = B/d + (log (h i) - log G) / log 4`, `G = (∏ h)^(1/d)`. -/
noncomputable def bitStar {d : ℕ} (h : Fin d → ℝ) (B : ℝ) : Fin d → ℝ := fun i =>
  B / (d : ℝ) + (Real.log (h i) - Real.log ((∏ j : Fin d, h j) ^ ((d : ℝ)⁻¹))) / Real.log 4

theorem bitOpt_eq_amgm {d : ℕ} (hd : 0 < d) (h b : Fin d → ℝ) (hh : ∀ i, 0 < h i) :
    bitOpt h (∑ i, b i) =
      (d : ℝ) * (∏ i : Fin d, (h i * Real.exp (-(b i * Real.log 4)))) ^ ((d : ℝ)⁻¹) := by
  have hprod : ∏ i : Fin d, (h i * Real.exp (-(b i * Real.log 4))) =
      (∏ i : Fin d, h i) * Real.exp (-((∑ i, b i) * Real.log 4)) := by
    rw [Finset.prod_mul_distrib, ← Real.exp_sum]
    congr 2
    rw [Finset.sum_mul, ← Finset.sum_neg_distrib]
  have hP : 0 ≤ ∏ i : Fin d, h i := Finset.prod_nonneg fun i _ => (hh i).le
  rw [hprod, Real.mul_rpow hP (Real.exp_pos _).le, ← Real.exp_mul]
  unfold bitOpt
  have : -((∑ i, b i) * Real.log 4 / (d : ℝ)) = -((∑ i, b i) * Real.log 4) * (d : ℝ)⁻¹ := by
    ring
  rw [this]; ring

/-- **Theorem 3a (lower bound).** If `h i > 0` and `∑ b i = B` (real `b`), then
`bitOpt h B ≤ bitLoss h b`, i.e. `∑ h_i 4^{-b_i} ≥ d (∏ h)^{1/d} 4^{-B/d}`. -/
theorem bit_alloc_lower_bound {d : ℕ} (hd : 0 < d) (h b : Fin d → ℝ) (hh : ∀ i, 0 < h i)
    {B : ℝ} (hB : ∑ i, b i = B) : bitOpt h B ≤ bitLoss h b := by
  subst hB
  rw [bitOpt_eq_amgm hd h b hh]
  exact amgm_sum_floor hd _ fun i => (mul_pos (hh i) (Real.exp_pos _)).le

/-- **Theorem 3b (attainment).** `bitStar h B` satisfies `∑ b* = B` and attains `bitOpt h B`. -/
theorem bit_alloc_attained {d : ℕ} (hd : 0 < d) (h : Fin d → ℝ) (hh : ∀ i, 0 < h i) (B : ℝ) :
    (∑ i, bitStar h B i = B) ∧ bitLoss h (bitStar h B) = bitOpt h B := by
  have hdpos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have hL : 0 < Real.log 4 := Real.log_pos (by norm_num)
  have hPpos : 0 < ∏ i : Fin d, h i := Finset.prod_pos fun i _ => hh i
  set G : ℝ := (∏ j : Fin d, h j) ^ ((d : ℝ)⁻¹) with hG
  have hGpos : 0 < G := Real.rpow_pos_of_pos hPpos _
  have hlogG : (d : ℝ) * Real.log G = ∑ i, Real.log (h i) := by
    rw [hG, Real.log_rpow hPpos, Real.log_prod (fun i _ => (hh i).ne')]
    field_simp
  have hsum : ∑ i, bitStar h B i = B := by
    unfold bitStar
    rw [← hG, Finset.sum_add_distrib, ← Finset.sum_div, ← Finset.sum_div, Finset.sum_sub_distrib]
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    rw [← hlogG]
    field_simp
    ring
  refine ⟨hsum, ?_⟩
  have hterm : ∀ i, h i * Real.exp (-(bitStar h B i * Real.log 4)) =
      G * Real.exp (-(B * Real.log 4 / (d : ℝ))) := by
    intro i
    have hx : bitStar h B i * Real.log 4 =
        B * Real.log 4 / (d : ℝ) + (Real.log (h i) - Real.log G) := by
      unfold bitStar
      rw [← hG]
      field_simp
    rw [hx, neg_add, Real.exp_add, neg_sub, Real.exp_sub, Real.exp_log (hh i),
      Real.exp_log hGpos]
    field_simp [(hh i).ne']
  unfold bitLoss bitOpt
  rw [Finset.sum_congr rfl fun i _ => hterm i, Finset.sum_const, Finset.card_univ,
    Fintype.card_fin, nsmul_eq_mul, ← hG]
  ring

/-- **Theorem 3c (uniqueness).** If `h i > 0`, `∑ b i = B` and `bitLoss h b = bitOpt h B`,
then `b = bitStar h B`. -/
theorem bit_alloc_unique {d : ℕ} (hd : 0 < d) (h b : Fin d → ℝ) (hh : ∀ i, 0 < h i)
    {B : ℝ} (hB : ∑ i, b i = B) (hmin : bitLoss h b = bitOpt h B) : b = bitStar h B := by
  have hdpos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have hdne : (d : ℝ) ≠ 0 := hdpos.ne'
  have hL : 0 < Real.log 4 := Real.log_pos (by norm_num)
  set D : Fin d → ℝ := fun i => h i * Real.exp (-(b i * Real.log 4)) with hD
  have hDpos : ∀ i, 0 < D i := fun i => mul_pos (hh i) (Real.exp_pos _)
  have heq := bitOpt_eq_amgm hd h b hh
  rw [hB] at heq
  have hw : ∀ i ∈ (Finset.univ : Finset (Fin d)), (0 : ℝ) < (d : ℝ)⁻¹ := fun _ _ =>
    inv_pos.mpr hdpos
  have hw1 : ∑ _i ∈ (Finset.univ : Finset (Fin d)), (d : ℝ)⁻¹ = 1 := by
    simp [Finset.sum_const, nsmul_eq_mul, mul_inv_cancel₀ hdne]
  have hAG : ∏ i ∈ (Finset.univ : Finset (Fin d)), D i ^ ((d : ℝ)⁻¹) =
      ∑ i ∈ (Finset.univ : Finset (Fin d)), (d : ℝ)⁻¹ * D i := by
    rw [Real.finsetProd_rpow _ _ (fun i _ => (hDpos i).le), ← Finset.mul_sum]
    have h1 : (∑ i, D i) = bitLoss h b := rfl
    rw [h1, hmin, heq]
    field_simp
    rfl
  have hall := (Real.geom_mean_eq_arith_mean_weighted_iff_of_pos Finset.univ
    (fun _ => (d : ℝ)⁻¹) D hw hw1 (fun i _ => (hDpos i).le)).mp hAG
  set c : ℝ := D ⟨0, hd⟩ with hc
  have hDc : ∀ i, D i = c := fun i => hall i (Finset.mem_univ _) ⟨0, hd⟩ (Finset.mem_univ _)
  have hbi : ∀ i, b i = (Real.log (h i) - Real.log c) / Real.log 4 := by
    intro i
    have h1 : h i * Real.exp (-(b i * Real.log 4)) = c := hDc i
    have h2 := congrArg Real.log h1
    rw [Real.log_mul (hh i).ne' (Real.exp_pos _).ne', Real.log_exp] at h2
    field_simp
    linarith
  set G : ℝ := (∏ j : Fin d, h j) ^ ((d : ℝ)⁻¹) with hG
  set κ : ℝ := (Real.log G - Real.log c) / Real.log 4 - B / (d : ℝ) with hκ
  have hdiff : ∀ i, b i - bitStar h B i = κ := by
    intro i
    rw [hbi i]
    unfold bitStar
    rw [← hG, hκ]
    field_simp
    ring
  have hsumzero : ∑ i, (b i - bitStar h B i) = 0 := by
    rw [Finset.sum_sub_distrib, hB, (bit_alloc_attained hd h hh B).1]; ring
  have hκ0 : κ = 0 := by
    rw [Finset.sum_congr rfl fun i _ => hdiff i, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul] at hsumzero
    rcases mul_eq_zero.mp hsumzero with h0 | h0
    · exact absurd h0 hdne
    · exact h0
  funext i
  have := hdiff i
  rw [hκ0] at this
  linarith

/-- **Theorem 4 (outlier step inflation; grid-model scaling).**
Quantizing a tensor with outlier magnitude `M > σ > 0` on a uniform `Q > 0` grid inflates step
size `(M / Q) / (σ / Q) = M / σ > 1` and squared error `((M / Q)^2) / ((σ / Q)^2) = (M / σ)^2 > 1`. -/
theorem outlier_step_inflation {M σ Q : ℝ} (hσ : 0 < σ) (hM : σ < M) (hQ : 0 < Q) :
    (M / Q) / (σ / Q) = M / σ ∧
      (M / Q) ^ 2 / (σ / Q) ^ 2 = (M / σ) ^ 2 ∧
      1 < (M / σ) ^ 2 := by
  have hMσ : 1 < M / σ := (one_lt_div hσ).mpr hM
  refine ⟨by field_simp [ne_of_gt hQ, ne_of_gt hσ], by field_simp [ne_of_gt hQ, ne_of_gt hσ], ?_⟩
  nlinarith

/-- **Theorem 5 (group-wise worst-case bound; scaling).**
Partitioning weights into `G` groups of nonnegative sizes `w g ≥ 0` and per-group maxima
`0 ≤ M g ≤ M_glob` on a `Q > 0` grid obeys
`∑ g, w g * (M g)^2 / (4 * Q^2) ≤ (∑ g, w g) * M_glob^2 / (4 * Q^2)`,
with strict reduction whenever any group satisfies `0 < w g` and `M g < M_glob`. -/
theorem group_bound_drop {G : ℕ} (w M : Fin G → ℝ) {Mglob Q : ℝ}
    (hw : ∀ g : Fin G, 0 ≤ w g) (hM0 : ∀ g : Fin G, 0 ≤ M g) (hMle : ∀ g : Fin G, M g ≤ Mglob)
    (hQ : 0 < Q) :
    (∑ g : Fin G, w g * (M g) ^ 2 / (4 * Q ^ 2)) ≤ (∑ g : Fin G, w g) * Mglob ^ 2 / (4 * Q ^ 2) ∧
      ((∃ g₀ : Fin G, 0 < w g₀ ∧ M g₀ < Mglob) →
        (∑ g : Fin G, w g * (M g) ^ 2 / (4 * Q ^ 2)) <
          (∑ g : Fin G, w g) * Mglob ^ 2 / (4 * Q ^ 2)) := by
  have h4Q : 0 < 4 * Q ^ 2 := by positivity
  have hrhs_eq : (∑ g : Fin G, w g) * Mglob ^ 2 / (4 * Q ^ 2) =
      ∑ g : Fin G, w g * Mglob ^ 2 / (4 * Q ^ 2) := by
    rw [Finset.sum_mul, Finset.sum_div]
  have hle_pt : ∀ g : Fin G, w g * (M g) ^ 2 / (4 * Q ^ 2) ≤ w g * Mglob ^ 2 / (4 * Q ^ 2) := by
    intro g
    apply div_le_div_of_nonneg_right _ (le_of_lt h4Q)
    exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (hM0 g) (hMle g) 2) (hw g)
  refine ⟨?_, ?_⟩
  · rw [hrhs_eq]; exact Finset.sum_le_sum fun g _ => hle_pt g
  · rintro ⟨g₀, hwg0, hMlt⟩
    rw [hrhs_eq]
    apply Finset.sum_lt_sum (fun g _ => hle_pt g)
    refine ⟨g₀, Finset.mem_univ g₀, ?_⟩
    apply div_lt_div_of_pos_right _ h4Q
    have hsq : (M g₀) ^ 2 < Mglob ^ 2 := by nlinarith [hM0 g₀]
    exact mul_lt_mul_of_pos_left hsq hwg0

end Formal.Stats.HessianQuant
