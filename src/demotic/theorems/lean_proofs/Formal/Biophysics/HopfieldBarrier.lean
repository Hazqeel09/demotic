import Mathlib.Analysis.Calculus.Deriv.Pow
import Mathlib.Analysis.Calculus.Deriv.Add
import Mathlib.Analysis.Calculus.Deriv.Mul
import Mathlib.Analysis.Calculus.Deriv.Inv
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.Basic
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Fintype.Pi

/-!
# Multi-Species Equilibrium Hopfield Barriers and Occupancy-Threshold Limits

Formalization of `results/equilibrium-hopfield-barrier/PROOF.md`.

For thermodynamic-equilibrium input-output response functions of `n`-site (or multi-species
`m`-ligand) biochemical binding/allosteric networks
`r(x) = (∑ α_i x^i) / (∑ β_i x^i)` with `0 ≤ α_i ≤ β_i`, we prove:

1. **Exact double-sum semilog derivative identity**:
   `D(x)² * (x r'(x)) = ∑_{i,j} (i - j) α_i (β_j - α_j) x^{i+j}`.
2. **Pointwise occupancy–sharpness Hopfield barrier**:
   `-n r(x)(1 - r(x)) ≤ x r'(x) ≤ n r(x)(1 - r(x))` for all `x > 0`. It implies the global bound
   `|x r'(x)| ≤ n / 4` (Stephan 2026, Corollary 3.3) and is stronger than the pointwise bound
   `(n/2) √(r(1-r))` of Stephan (2026), Remark 3.4. "Hopfield barrier" is the name used by Estrada
   et al. (2016); Hopfield (1974) is the kinetic-proofreading paper and does not state this bound.
3. **Single-point Hill rigidity**: equality `x₀ r'(x₀) = n r(x₀)(1 - r(x₀))` at a single point
   `x₀ > 0` with `0 < r(x₀) < 1` forces `r(x) = β_n x^n / (β_0 + β_n x^n)` identically on `(0, ∞)`.
4. **Superselectivity–occupancy inequality**:
   `x r'(x) / r(x) + n r(x) ≤ n` whenever `r(x) > 0`.
5. **Multi-species finite-fold odds-ratio Hopfield barrier** across arbitrary `m` ligands
   (simultaneously handling activating `x'_k > x_k` and repressing `x'_k < x_k` inputs):
   `r(x')(1 - r(x)) ≤ C * r(x)(1 - r(x'))` with `C = ∏_k max(x'_k/x_k, x_k/x'_k)^{cap k}`,
   together with 1D finite-fold Hill rigidity.
6. **Sharp multi-species occupancy-separation ceiling**:
   `|r(x') - r(x)| ≤ (√C - 1) / (√C + 1) = tanh((1/4) ∑_k cap_k |ln(x'_k / x_k)|)`,
   attained simultaneously with the odds-ratio barrier by an explicit two-corner equilibrium
   logic-gate Hill witness.
7. **minimum-valency lower bound for an occupancy threshold pair**:
   achieving `r(x_on) ≥ θ_on` and `r(x_off) ≤ θ_off` at equilibrium forces
   `ln((θ_on (1 - θ_off)) / (θ_off (1 - θ_on))) ≤ ∑_k cap_k |ln(x_on_k / x_off_k)|`.
-/

open scoped BigOperators

namespace Solved.Biophysics.Hopfield

/-! ### Part 1: 1D Equilibrium Rational Response, Pointwise Sharpness, and Single-Point Rigidity -/

/-- Weighted polynomial `∑_{i=0}^n c_i x^i`. -/
noncomputable def polyNum (n : ℕ) (c : Fin (n + 1) → ℝ) (x : ℝ) : ℝ :=
  ∑ i : Fin (n + 1), c i * x ^ (i : ℕ)

/-- Formal derivative `∑_{i=0}^n c_i * i * x^(i - 1)`. -/
noncomputable def polyDeriv (n : ℕ) (c : Fin (n + 1) → ℝ) (x : ℝ) : ℝ :=
  ∑ i : Fin (n + 1), c i * (((i : ℕ) : ℝ) * x ^ ((i : ℕ) - 1))

/-- Equilibrium rational input-output response `r(x) = N(x) / D(x)`. -/
noncomputable def polyResp (n : ℕ) (α β : Fin (n + 1) → ℝ) (x : ℝ) : ℝ :=
  polyNum n α x / polyNum n β x

/-- Quotient-rule derivative `r'(x)`. -/
noncomputable def respDeriv (n : ℕ) (α β : Fin (n + 1) → ℝ) (x : ℝ) : ℝ :=
  (polyDeriv n α x * polyNum n β x - polyNum n α x * polyDeriv n β x) / (polyNum n β x) ^ 2

lemma polyNum_hasDerivAt (n : ℕ) (c : Fin (n + 1) → ℝ) (x : ℝ) :
    HasDerivAt (polyNum n c) (polyDeriv n c x) x := by
  unfold polyNum polyDeriv
  have h : ∀ i ∈ (Finset.univ : Finset (Fin (n + 1))),
      HasDerivAt (fun t : ℝ => c i * t ^ (i : ℕ))
        (c i * (((i : ℕ) : ℝ) * x ^ ((i : ℕ) - 1))) x := fun i _ =>
    (hasDerivAt_pow (i : ℕ) x).const_mul (c i)
  simpa using HasDerivAt.fun_sum h

/-- **Theorem 1a (Analytic derivative of equilibrium rational response)**. -/
theorem polyResp_hasDerivAt (n : ℕ) (α β : Fin (n + 1) → ℝ) {x : ℝ}
    (hD : polyNum n β x ≠ 0) :
    HasDerivAt (polyResp n α β) (respDeriv n α β x) x :=
  (polyNum_hasDerivAt n α x).div (polyNum_hasDerivAt n β x) hD

lemma x_mul_polyDeriv (n : ℕ) (c : Fin (n + 1) → ℝ) (x : ℝ) :
    x * polyDeriv n c x = ∑ i : Fin (n + 1), ((i : ℕ) : ℝ) * c i * x ^ (i : ℕ) := by
  unfold polyDeriv
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  cases hi : (i : ℕ) with
  | zero => simp
  | succ k =>
    simp only [Nat.add_sub_cancel]
    rw [pow_succ']
    ring

/-- **Theorem 1b (Exact double-sum semilog derivative identity)**:
`D(x)² * (x r'(x)) = ∑_{i,j} (i - j) α_i (β_j - α_j) x^{i+j}`. -/
theorem semilog_deriv_double_sum (n : ℕ) (α β : Fin (n + 1) → ℝ) {x : ℝ}
    (hD : polyNum n β x ≠ 0) :
    (polyNum n β x) ^ 2 * (x * respDeriv n α β x)
      = ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
          (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ)) := by
  have hcancel : (polyNum n β x) ^ 2 * (x * respDeriv n α β x)
      = (x * polyDeriv n α x) * polyNum n β x - polyNum n α x * (x * polyDeriv n β x) := by
    unfold respDeriv
    have hD2 : (polyNum n β x) ^ 2 ≠ 0 := pow_ne_zero 2 hD
    field_simp [hD2]
  rw [hcancel, x_mul_polyDeriv, x_mul_polyDeriv]
  unfold polyNum
  rw [Finset.sum_mul, Finset.sum_mul]
  simp_rw [Finset.mul_sum]
  rw [← Finset.sum_sub_distrib]
  have hskew : ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
      (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * α j * x ^ ((i : ℕ) + (j : ℕ)) = 0 := by
    have hswap : ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
          (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * α j * x ^ ((i : ℕ) + (j : ℕ))
        = - ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
          (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * α j * x ^ ((i : ℕ) + (j : ℕ)) := by
      calc
        ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
            (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * α j * x ^ ((i : ℕ) + (j : ℕ))
            = ∑ j : Fin (n + 1), ∑ i : Fin (n + 1),
              (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * α j * x ^ ((i : ℕ) + (j : ℕ)) :=
              Finset.sum_comm
        _ = ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
              -((((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * α j * x ^ ((i : ℕ) + (j : ℕ))) := by
              refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
              rw [Nat.add_comm (j : ℕ) (i : ℕ)]
              ring
        _ = - ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
              (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * α j * x ^ ((i : ℕ) + (j : ℕ)) := by
              simp_rw [Finset.sum_neg_distrib]
    linarith
  have hmain : ∑ i : Fin (n + 1),
        ((∑ j : Fin (n + 1), ((i : ℕ) : ℝ) * α i * x ^ (i : ℕ) * (β j * x ^ (j : ℕ)))
          - ∑ j : Fin (n + 1), α i * x ^ (i : ℕ) * (((j : ℕ) : ℝ) * β j * x ^ (j : ℕ)))
      = ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
          (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * β j * x ^ ((i : ℕ) + (j : ℕ)) := by
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [pow_add]; ring
  rw [hmain]
  have hdiff : (∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
        (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * β j * x ^ ((i : ℕ) + (j : ℕ)))
      - (∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
        (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * α j * x ^ ((i : ℕ) + (j : ℕ)))
      = ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
        (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ)) := by
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  linarith

lemma r_mul_one_sub_r_double_sum (n : ℕ) (α β : Fin (n + 1) → ℝ) {x : ℝ}
    (hD : polyNum n β x ≠ 0) :
    (polyNum n β x) ^ 2 * (polyResp n α β x * (1 - polyResp n α β x))
      = ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
          α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ)) := by
  have hlhs : (polyNum n β x) ^ 2 * (polyResp n α β x * (1 - polyResp n α β x))
      = polyNum n α x * (polyNum n β x - polyNum n α x) := by
    unfold polyResp
    field_simp [hD]
  rw [hlhs]
  have hsub : polyNum n β x - polyNum n α x
      = ∑ j : Fin (n + 1), (β j - α j) * x ^ (j : ℕ) := by
    unfold polyNum
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  rw [hsub]
  unfold polyNum
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [pow_add]; ring

/-- **Theorem 1c (Pointwise occupancy–sharpness Hopfield barrier)**:
For every `x > 0` and equilibrium rational response `0 ≤ α_i ≤ β_i`,
`|x r'(x)| ≤ n r(x)(1 - r(x))`. -/
theorem pointwise_sharpness_bound {n : ℕ} {α β : Fin (n + 1) → ℝ}
    (hα : ∀ i, 0 ≤ α i) (hαβ : ∀ i, α i ≤ β i) {x : ℝ} (hx : 0 < x)
    (hD : 0 < polyNum n β x) :
    |x * respDeriv n α β x|
      ≤ (n : ℝ) * (polyResp n α β x * (1 - polyResp n α β x)) := by
  have hDne : polyNum n β x ≠ 0 := ne_of_gt hD
  have hD2 : 0 < (polyNum n β x) ^ 2 := pow_pos hD 2
  rw [abs_le]
  have hupper : (polyNum n β x) ^ 2 * (x * respDeriv n α β x)
      ≤ (polyNum n β x) ^ 2 * ((n : ℝ) * (polyResp n α β x * (1 - polyResp n α β x))) := by
    rw [semilog_deriv_double_sum n α β hDne,
      show (polyNum n β x) ^ 2 * ((n : ℝ) * (polyResp n α β x * (1 - polyResp n α β x)))
        = (n : ℝ) * ((polyNum n β x) ^ 2 * (polyResp n α β x * (1 - polyResp n α β x))) by ring,
      r_mul_one_sub_r_double_sum n α β hDne, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    have hcoeff : ((i : ℕ) : ℝ) - ((j : ℕ) : ℝ) ≤ (n : ℝ) := by
      have hi : (i : ℕ) ≤ n := Nat.lt_succ_iff.mp i.isLt
      have hiR : ((i : ℕ) : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hi
      have hjR : (0 : ℝ) ≤ ((j : ℕ) : ℝ) := Nat.cast_nonneg _
      linarith
    have hnn : 0 ≤ α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ)) :=
      mul_nonneg (mul_nonneg (hα i) (sub_nonneg.mpr (hαβ j))) (pow_nonneg (le_of_lt hx) _)
    calc
      (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ))
          = (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * (α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ))) := by ring
      _ ≤ (n : ℝ) * (α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ))) :=
          mul_le_mul_of_nonneg_right hcoeff hnn
  have hlower : (polyNum n β x) ^ 2 * (-((n : ℝ) * (polyResp n α β x * (1 - polyResp n α β x))))
      ≤ (polyNum n β x) ^ 2 * (x * respDeriv n α β x) := by
    rw [semilog_deriv_double_sum n α β hDne,
      show (polyNum n β x) ^ 2 * (-((n : ℝ) * (polyResp n α β x * (1 - polyResp n α β x))))
        = (-(n : ℝ)) * ((polyNum n β x) ^ 2 * (polyResp n α β x * (1 - polyResp n α β x))) by ring,
      r_mul_one_sub_r_double_sum n α β hDne, Finset.mul_sum]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    have hcoeff : -(n : ℝ) ≤ ((i : ℕ) : ℝ) - ((j : ℕ) : ℝ) := by
      have hj : (j : ℕ) ≤ n := Nat.lt_succ_iff.mp j.isLt
      have hjR : ((j : ℕ) : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr hj
      have hiR : (0 : ℝ) ≤ ((i : ℕ) : ℝ) := Nat.cast_nonneg _
      linarith
    have hnn : 0 ≤ α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ)) :=
      mul_nonneg (mul_nonneg (hα i) (sub_nonneg.mpr (hαβ j))) (pow_nonneg (le_of_lt hx) _)
    calc
      (-(n : ℝ)) * (α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ)))
          ≤ (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * (α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ))) :=
            mul_le_mul_of_nonneg_right hcoeff hnn
      _ = (((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)) * α i * (β j - α j) * x ^ ((i : ℕ) + (j : ℕ)) := by ring
  exact ⟨le_of_mul_le_mul_left hlower hD2, le_of_mul_le_mul_left hupper hD2⟩

/-- **Theorem 1d (Single-point Hill rigidity)**:
For `n ≥ 1`, if `x₀ > 0` satisfies `0 < r(x₀) < 1` and achieves equality
`x₀ r'(x₀) = n r(x₀)(1 - r(x₀))`, then `β₀ > 0`, `βₙ > 0`, and `r` is identically the degree-`n`
Hill function `r(x) = βₙ x^n / (β₀ + βₙ x^n)` for every `x > 0`. -/
theorem pointwise_sharpness_rigidity {n : ℕ} (hn : 0 < n) {α β : Fin (n + 1) → ℝ}
    (hα : ∀ i, 0 ≤ α i) (hαβ : ∀ i, α i ≤ β i) {x₀ : ℝ} (hx₀ : 0 < x₀)
    (hD₀ : 0 < polyNum n β x₀)
    (hr0 : 0 < polyResp n α β x₀) (hr1 : polyResp n α β x₀ < 1)
    (heq : x₀ * respDeriv n α β x₀ = (n : ℝ) * (polyResp n α β x₀ * (1 - polyResp n α β x₀))) :
    0 < β 0 ∧ 0 < β (Fin.last n) ∧
      ∀ x : ℝ, 0 < x →
        polyResp n α β x = (β (Fin.last n) * x ^ n) / (β 0 + β (Fin.last n) * x ^ n) := by
  have hDne : polyNum n β x₀ ≠ 0 := ne_of_gt hD₀
  have hslack : ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
      ((n : ℝ) - ((i : ℕ) : ℝ) + ((j : ℕ) : ℝ)) * α i * (β j - α j) * x₀ ^ ((i : ℕ) + (j : ℕ)) = 0 := by
    have h1 := semilog_deriv_double_sum n α β hDne
    have h2 := r_mul_one_sub_r_double_sum n α β hDne
    have h0 : (n : ℝ) * ((polyNum n β x₀) ^ 2 * (polyResp n α β x₀ * (1 - polyResp n α β x₀)))
        - (polyNum n β x₀) ^ 2 * (x₀ * respDeriv n α β x₀) = 0 := by
      rw [heq]; ring
    rw [h1, h2, Finset.mul_sum, ← Finset.sum_sub_distrib] at h0
    refine (Eq.trans ?_ h0)
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  have hterm_nn : ∀ i j : Fin (n + 1),
      0 ≤ ((n : ℝ) - ((i : ℕ) : ℝ) + ((j : ℕ) : ℝ)) * α i * (β j - α j) * x₀ ^ ((i : ℕ) + (j : ℕ)) := by
    intro i j
    have hi : ((i : ℕ) : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr (Nat.lt_succ_iff.mp i.isLt)
    have hj : (0 : ℝ) ≤ ((j : ℕ) : ℝ) := Nat.cast_nonneg _
    have hc : 0 ≤ (n : ℝ) - ((i : ℕ) : ℝ) + ((j : ℕ) : ℝ) := by linarith
    exact mul_nonneg (mul_nonneg (mul_nonneg hc (hα i)) (sub_nonneg.mpr (hαβ j)))
      (pow_nonneg (le_of_lt hx₀) _)
  have hterm0 : ∀ i j : Fin (n + 1),
      ((n : ℝ) - ((i : ℕ) : ℝ) + ((j : ℕ) : ℝ)) * α i * (β j - α j) * x₀ ^ ((i : ℕ) + (j : ℕ)) = 0 := by
    intro i j
    have hrow : ∑ j' : Fin (n + 1),
        ((n : ℝ) - ((i : ℕ) : ℝ) + ((j' : ℕ) : ℝ)) * α i * (β j' - α j') * x₀ ^ ((i : ℕ) + (j' : ℕ)) = 0 :=
      (Finset.sum_eq_zero_iff_of_nonneg (fun i' _ => Finset.sum_nonneg fun j' _ => hterm_nn i' j')).mp
        hslack i (Finset.mem_univ i)
    exact (Finset.sum_eq_zero_iff_of_nonneg (fun j' _ => hterm_nn i j')).mp hrow j (Finset.mem_univ j)
  have hprod0 : ∀ i j : Fin (n + 1), (i ≠ Fin.last n ∨ j ≠ 0) → α i * (β j - α j) = 0 := by
    intro i j hij
    have hpos_coeff : 0 < (n : ℝ) - ((i : ℕ) : ℝ) + ((j : ℕ) : ℝ) := by
      rcases hij with hi | hj
      · have hilt : (i : ℕ) < n := lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) (fun h => hi (Fin.ext h))
        have hiR : ((i : ℕ) : ℝ) < (n : ℝ) := Nat.cast_lt.mpr hilt
        have hjR : (0 : ℝ) ≤ ((j : ℕ) : ℝ) := Nat.cast_nonneg _
        linarith
      · have hjpos : 0 < (j : ℕ) := Nat.pos_of_ne_zero (fun h => hj (Fin.ext h))
        have hjR : (0 : ℝ) < ((j : ℕ) : ℝ) := Nat.cast_pos.mpr hjpos
        have hiR : ((i : ℕ) : ℝ) ≤ (n : ℝ) := Nat.cast_le.mpr (Nat.lt_succ_iff.mp i.isLt)
        linarith
    have hxpow : 0 < x₀ ^ ((i : ℕ) + (j : ℕ)) := pow_pos hx₀ _
    have ht := hterm0 i j
    have hfac : (((n : ℝ) - ((i : ℕ) : ℝ) + ((j : ℕ) : ℝ)) * x₀ ^ ((i : ℕ) + (j : ℕ))) * (α i * (β j - α j)) = 0 := by
      linarith
    exact (mul_eq_zero.mp hfac).resolve_left (ne_of_gt (mul_pos hpos_coeff hxpow))
  -- From 0 < r(x₀) < 1, there exist i* with α i* > 0 and j* with β j* - α j* > 0
  have hex_i : ∃ i : Fin (n + 1), 0 < α i := by
    by_contra hall
    push Not at hall
    have hN0 : polyNum n α x₀ ≤ 0 := by
      unfold polyNum
      exact Finset.sum_nonpos fun i _ => mul_nonpos_of_nonpos_of_nonneg (hall i) (pow_nonneg (le_of_lt hx₀) _)
    have hNpos : 0 < polyNum n α x₀ := by
      unfold polyResp at hr0
      exact (div_pos_iff_of_pos_right hD₀).mp hr0
    linarith
  have hex_j : ∃ j : Fin (n + 1), 0 < β j - α j := by
    by_contra hall
    push Not at hall
    have hsub0 : polyNum n β x₀ - polyNum n α x₀ ≤ 0 := by
      unfold polyNum
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_nonpos fun j _ => by
        have hle : β j - α j ≤ 0 := hall j
        calc
          β j * x₀ ^ (j : ℕ) - α j * x₀ ^ (j : ℕ) = (β j - α j) * x₀ ^ (j : ℕ) := by ring
          _ ≤ 0 := mul_nonpos_of_nonpos_of_nonneg hle (pow_nonneg (le_of_lt hx₀) _)
    have hlt : polyNum n α x₀ < polyNum n β x₀ := by
      unfold polyResp at hr1
      exact (div_lt_one hD₀).mp hr1
    linarith
  obtain ⟨iStar, hiStar⟩ := hex_i
  obtain ⟨jStar, hjStar⟩ := hex_j
  have hprod_pos : 0 < α iStar * (β jStar - α jStar) := mul_pos hiStar hjStar
  have hi_eq : iStar = Fin.last n := by
    by_contra hne
    linarith [hprod0 iStar jStar (Or.inl hne)]
  have hj_eq : jStar = 0 := by
    by_contra hne
    linarith [hprod0 iStar jStar (Or.inr hne)]
  subst hi_eq; subst hj_eq
  have hα_zero : ∀ i : Fin (n + 1), i ≠ Fin.last n → α i = 0 := fun i hi =>
    (mul_eq_zero.mp (hprod0 i 0 (Or.inl hi))).resolve_right (ne_of_gt hjStar)
  have hβα_eq : ∀ j : Fin (n + 1), j ≠ 0 → β j = α j := fun j hj =>
    sub_eq_zero.mp ((mul_eq_zero.mp (hprod0 (Fin.last n) j (Or.inr hj))).resolve_left (ne_of_gt hiStar))
  have hlast_ne_zero : (Fin.last n : Fin (n + 1)) ≠ 0 := by
    intro h
    have : n = 0 := congrArg Fin.val h
    omega
  have hβ0_pos : 0 < β 0 := by
    have hα0 : α 0 = 0 := hα_zero 0 hlast_ne_zero.symm
    linarith
  have hβn_pos : 0 < β (Fin.last n) := by
    rw [hβα_eq (Fin.last n) hlast_ne_zero]
    exact hiStar
  refine ⟨hβ0_pos, hβn_pos, fun x hx => ?_⟩
  have hN_eq : polyNum n α x = β (Fin.last n) * x ^ n := by
    unfold polyNum
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (Fin.last n))]
    have hrest : ∑ i ∈ (Finset.univ : Finset (Fin (n + 1))).erase (Fin.last n), α i * x ^ (i : ℕ) = 0 :=
      Finset.sum_eq_zero fun i hi => by rw [hα_zero i (Finset.mem_erase.mp hi).1, zero_mul]
    rw [hrest, add_zero, hβα_eq (Fin.last n) hlast_ne_zero]
    simp
  have hD_eq : polyNum n β x = β 0 + β (Fin.last n) * x ^ n := by
    unfold polyNum
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (0 : Fin (n + 1)))]
    have hmem_last : Fin.last n ∈ (Finset.univ : Finset (Fin (n + 1))).erase 0 :=
      Finset.mem_erase.mpr ⟨hlast_ne_zero, Finset.mem_univ _⟩
    rw [← Finset.add_sum_erase _ _ hmem_last]
    have hrest : ∑ i ∈ ((Finset.univ : Finset (Fin (n + 1))).erase 0).erase (Fin.last n),
        β i * x ^ (i : ℕ) = 0 := by
      refine Finset.sum_eq_zero fun i hi => ?_
      have hne_last : i ≠ Fin.last n := (Finset.mem_erase.mp hi).1
      have hne_zero : i ≠ 0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
      rw [hβα_eq i hne_zero, hα_zero i hne_last, zero_mul]
    rw [hrest, add_zero]
    simp
  unfold polyResp
  rw [hN_eq, hD_eq]

/-- **Theorem 1e (Global Hopfield barrier `|x r'(x)| ≤ n / 4`)**:
Immediate corollary of `pointwise_sharpness_bound` and `pointwise_sharpness_rigidity`. -/
theorem global_hopfield_barrier {n : ℕ} {α β : Fin (n + 1) → ℝ}
    (hα : ∀ i, 0 ≤ α i) (hαβ : ∀ i, α i ≤ β i) {x : ℝ} (hx : 0 < x)
    (hD : 0 < polyNum n β x) :
    |x * respDeriv n α β x| ≤ (n : ℝ) / 4 := by
  have hpt := pointwise_sharpness_bound hα hαβ hx hD
  have hquad : polyResp n α β x * (1 - polyResp n α β x) ≤ 1 / 4 := by
    nlinarith [sq_nonneg (polyResp n α β x - 1 / 2)]
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  calc
    |x * respDeriv n α β x| ≤ (n : ℝ) * (polyResp n α β x * (1 - polyResp n α β x)) := hpt
    _ ≤ (n : ℝ) * (1 / 4) := mul_le_mul_of_nonneg_left hquad hn0
    _ = (n : ℝ) / 4 := by ring

/-- **Theorem 2 (Superselectivity–occupancy inequality)**:
For every equilibrium `n`-site response with `r(x) > 0`, the Martinez-Veracoechea–Frenkel
superselectivity `α_sel(x) = x r'(x) / r(x)` obeys `α_sel(x) + n r(x) ≤ n`. -/
theorem superselectivity_tradeoff {n : ℕ} {α β : Fin (n + 1) → ℝ}
    (hα : ∀ i, 0 ≤ α i) (hαβ : ∀ i, α i ≤ β i) {x : ℝ} (hx : 0 < x)
    (hD : 0 < polyNum n β x) (hr : 0 < polyResp n α β x) :
    (x * respDeriv n α β x) / polyResp n α β x + (n : ℝ) * polyResp n α β x ≤ (n : ℝ) := by
  have hle : x * respDeriv n α β x ≤ (n : ℝ) * (polyResp n α β x * (1 - polyResp n α β x)) :=
    (abs_le.mp (pointwise_sharpness_bound hα hαβ hx hD)).2
  have hdiv : (x * respDeriv n α β x) / polyResp n α β x ≤ (n : ℝ) * (1 - polyResp n α β x) := by
    rw [div_le_iff₀ hr]
    linarith
  linarith

/-! ### Part 2: Multi-Species Finite-Fold Odds-Ratio Barrier and Occupancy-Threshold Limits -/

/-- Multi-species equilibrium polynomial `∑_{i ≤ cap} c_i ∏_k x_k^{i_k}`. -/
noncomputable def multiPoly {m : ℕ} (cap : Fin m → ℕ)
    (c : (∀ k : Fin m, Fin (cap k + 1)) → ℝ) (x : Fin m → ℝ) : ℝ :=
  ∑ idx : (∀ k : Fin m, Fin (cap k + 1)), c idx * ∏ k : Fin m, x k ^ (idx k : ℕ)

/-- Multi-species equilibrium rational input-output response `r(x) = N(x) / D(x)`. -/
noncomputable def multiResp {m : ℕ} (cap : Fin m → ℕ)
    (α β : (∀ k : Fin m, Fin (cap k + 1)) → ℝ) (x : Fin m → ℝ) : ℝ :=
  multiPoly cap α x / multiPoly cap β x

/-- Multi-species fold-change thermodynamic capacity `C(x, x'; cap) = ∏_k max(x'_k/x_k, x_k/x'_k)^{cap_k}`. -/
noncomputable def foldCapacity {m : ℕ} (cap : Fin m → ℕ) (x x' : Fin m → ℝ) : ℝ :=
  ∏ k : Fin m, (max (x' k / x k) (x k / x' k)) ^ (cap k)

lemma one_le_max_ratio {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    1 ≤ max (b / a) (a / b) := by
  rcases le_total a b with h | h
  · exact le_trans ((one_le_div ha).mpr h) (le_max_left _ _)
  · exact le_trans ((one_le_div hb).mpr h) (le_max_right _ _)

lemma prod_le_prod_nonneg {ι : Type*} [DecidableEq ι] (s : Finset ι) (f g : ι → ℝ)
    (hf : ∀ i ∈ s, 0 ≤ f i) (hfg : ∀ i ∈ s, f i ≤ g i) :
    ∏ i ∈ s, f i ≤ ∏ i ∈ s, g i := by
  induction s using Finset.induction with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.prod_insert ha]
    have hfa : 0 ≤ f a := hf a (Finset.mem_insert_self a s)
    have hga : 0 ≤ g a := le_trans hfa (hfg a (Finset.mem_insert_self a s))
    have hfs : 0 ≤ ∏ i ∈ s, f i :=
      Finset.prod_nonneg fun i hi => hf i (Finset.mem_insert_of_mem hi)
    exact mul_le_mul (hfg a (Finset.mem_insert_self a s))
      (ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))
          (fun i hi => hfg i (Finset.mem_insert_of_mem hi)))
      hfs hga

lemma one_le_foldCapacity {m : ℕ} (cap : Fin m → ℕ) {x x' : Fin m → ℝ}
    (hx : ∀ k, 0 < x k) (hx' : ∀ k, 0 < x' k) :
    1 ≤ foldCapacity cap x x' := by
  unfold foldCapacity
  calc
    (1 : ℝ) = ∏ _k : Fin m, (1 : ℝ) := by simp
    _ ≤ ∏ k : Fin m, (max (x' k / x k) (x k / x' k)) ^ (cap k) :=
      prod_le_prod_nonneg Finset.univ _ _ (fun _ _ => zero_le_one) fun k _ =>
        one_le_pow₀ (one_le_max_ratio (hx k) (hx' k))

lemma foldCapacity_symm {m : ℕ} (cap : Fin m → ℕ) (x x' : Fin m → ℝ) :
    foldCapacity cap x x' = foldCapacity cap x' x := by
  unfold foldCapacity
  refine Finset.prod_congr rfl fun k _ => ?_
  rw [max_comm]

lemma multiResp_mem_Icc {m : ℕ} (cap : Fin m → ℕ)
    {α β : (∀ k : Fin m, Fin (cap k + 1)) → ℝ}
    (hα : ∀ i, 0 ≤ α i) (hαβ : ∀ i, α i ≤ β i)
    {x : Fin m → ℝ} (hx : ∀ k, 0 < x k) (hD : 0 < multiPoly cap β x) :
    0 ≤ multiResp cap α β x ∧ multiResp cap α β x ≤ 1 := by
  have hN0 : 0 ≤ multiPoly cap α x := by
    unfold multiPoly
    exact Finset.sum_nonneg fun i _ =>
      mul_nonneg (hα i) (Finset.prod_nonneg fun k _ => pow_nonneg (le_of_lt (hx k)) _)
  have hND : multiPoly cap α x ≤ multiPoly cap β x := by
    unfold multiPoly
    exact Finset.sum_le_sum fun i _ =>
      mul_le_mul_of_nonneg_right (hαβ i)
        (Finset.prod_nonneg fun k _ => pow_nonneg (le_of_lt (hx k)) _)
  unfold multiResp
  exact ⟨div_nonneg hN0 (le_of_lt hD), (div_le_one hD).mpr hND⟩

/-- **Theorem 3a (Multi-species finite-fold odds-ratio Hopfield barrier)**:
For any `m`-species equilibrium network (`0 ≤ α ≤ β`) and any two positive environments `x, x'`,
`r(x')(1 - r(x)) ≤ C(x, x'; cap) * r(x)(1 - r(x'))`. -/
theorem multi_odds_ratio_barrier {m : ℕ} (cap : Fin m → ℕ)
    {α β : (∀ k : Fin m, Fin (cap k + 1)) → ℝ}
    (hα : ∀ i, 0 ≤ α i) (hαβ : ∀ i, α i ≤ β i)
    {x x' : Fin m → ℝ} (hx : ∀ k, 0 < x k) (hx' : ∀ k, 0 < x' k)
    (hD : 0 < multiPoly cap β x) (hD' : 0 < multiPoly cap β x') :
    multiResp cap α β x' * (1 - multiResp cap α β x)
      ≤ foldCapacity cap x x' * (multiResp cap α β x * (1 - multiResp cap α β x')) := by
  have hDD : 0 < multiPoly cap β x * multiPoly cap β x' := mul_pos hD hD'
  suffices hnum :
      0 ≤ foldCapacity cap x x' * (multiPoly cap α x * (multiPoly cap β x' - multiPoly cap α x'))
          - multiPoly cap α x' * (multiPoly cap β x - multiPoly cap α x) by
    have hmul : multiPoly cap β x * multiPoly cap β x' *
          (multiResp cap α β x' * (1 - multiResp cap α β x))
        ≤ multiPoly cap β x * multiPoly cap β x' *
          (foldCapacity cap x x' * (multiResp cap α β x * (1 - multiResp cap α β x'))) := by
      have hl : multiPoly cap β x * multiPoly cap β x' *
            (multiResp cap α β x' * (1 - multiResp cap α β x))
          = multiPoly cap α x' * (multiPoly cap β x - multiPoly cap α x) := by
        unfold multiResp
        field_simp [ne_of_gt hD, ne_of_gt hD']
      have hr : multiPoly cap β x * multiPoly cap β x' *
            (foldCapacity cap x x' * (multiResp cap α β x * (1 - multiResp cap α β x')))
          = foldCapacity cap x x' * (multiPoly cap α x * (multiPoly cap β x' - multiPoly cap α x')) := by
        unfold multiResp
        field_simp [ne_of_gt hD, ne_of_gt hD']
      linarith
    exact le_of_mul_le_mul_left hmul hDD
  have hsub : ∀ y : Fin m → ℝ,
      multiPoly cap β y - multiPoly cap α y
        = ∑ j : (∀ k : Fin m, Fin (cap k + 1)), (β j - α j) * ∏ k : Fin m, y k ^ (j k : ℕ) := by
    intro y
    unfold multiPoly
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => by ring
  rw [hsub x', hsub x]
  unfold multiPoly
  rw [Finset.sum_mul, Finset.sum_mul]
  simp_rw [Finset.mul_sum]
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_nonneg fun i _ => ?_
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_nonneg fun j _ => ?_
  have hcoef_nn : 0 ≤ α i * (β j - α j) := mul_nonneg (hα i) (sub_nonneg.mpr (hαβ j))
  have hprod_le : (∏ k : Fin m, x' k ^ (i k : ℕ)) * (∏ k : Fin m, x k ^ (j k : ℕ))
      ≤ foldCapacity cap x x' * ((∏ k : Fin m, x k ^ (i k : ℕ)) * (∏ k : Fin m, x' k ^ (j k : ℕ))) := by
    unfold foldCapacity
    rw [← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
    refine prod_le_prod_nonneg Finset.univ _ _ (fun k _ => mul_nonneg (pow_nonneg (le_of_lt (hx' k)) _)
        (pow_nonneg (le_of_lt (hx k)) _)) fun k _ => ?_
    have hxk : 0 < x k := hx k
    have hx'k : 0 < x' k := hx' k
    have hi : (i k : ℕ) ≤ cap k := Nat.lt_succ_iff.mp (i k).isLt
    have hj : (j k : ℕ) ≤ cap k := Nat.lt_succ_iff.mp (j k).isLt
    rcases le_total (x k) (x' k) with hle | hle
    · -- x k ≤ x' k: max ratio = x' k / x k ≥ 1
      have hr_ge : 1 ≤ x' k / x k := (one_le_div hxk).mpr hle
      have hmax : x' k / x k ≤ max (x' k / x k) (x k / x' k) := le_max_left _ _
      have hpow_le : (x' k / x k) ^ (i k : ℕ) ≤ (x' k / x k) ^ (cap k + (j k : ℕ)) :=
        pow_le_pow_right₀ hr_ge (by omega)
      have hpow_cap : (x' k / x k) ^ cap k ≤ (max (x' k / x k) (x k / x' k)) ^ cap k :=
        pow_le_pow_left₀ (by positivity) hmax _
      have h1 : (x' k / x k) ^ (i k : ℕ) ≤ (max (x' k / x k) (x k / x' k)) ^ cap k * (x' k / x k) ^ (j k : ℕ) := by
        calc
          (x' k / x k) ^ (i k : ℕ) ≤ (x' k / x k) ^ (cap k + (j k : ℕ)) := hpow_le
          _ = (x' k / x k) ^ cap k * (x' k / x k) ^ (j k : ℕ) := pow_add _ _ _
          _ ≤ (max (x' k / x k) (x k / x' k)) ^ cap k * (x' k / x k) ^ (j k : ℕ) :=
              mul_le_mul_of_nonneg_right hpow_cap (by positivity)
      have hpos_mul : 0 < x k ^ (i k : ℕ) * x k ^ (j k : ℕ) := mul_pos (pow_pos hxk _) (pow_pos hxk _)
      have h2 := mul_le_mul_of_nonneg_right h1 (le_of_lt hpos_mul)
      have hl : (x' k / x k) ^ (i k : ℕ) * (x k ^ (i k : ℕ) * x k ^ (j k : ℕ))
          = x' k ^ (i k : ℕ) * x k ^ (j k : ℕ) := by
        rw [div_pow]; field_simp [ne_of_gt hxk]
      have hr : (max (x' k / x k) (x k / x' k)) ^ cap k * (x' k / x k) ^ (j k : ℕ) *
            (x k ^ (i k : ℕ) * x k ^ (j k : ℕ))
          = (max (x' k / x k) (x k / x' k)) ^ cap k * (x k ^ (i k : ℕ) * x' k ^ (j k : ℕ)) := by
        rw [div_pow]; field_simp [ne_of_gt hxk]
      linarith
    · -- x' k ≤ x k: max ratio = x k / x' k ≥ 1
      have hr_ge : 1 ≤ x k / x' k := (one_le_div hx'k).mpr hle
      have hmax : x k / x' k ≤ max (x' k / x k) (x k / x' k) := le_max_right _ _
      have hpow_le : (x k / x' k) ^ (j k : ℕ) ≤ (x k / x' k) ^ (cap k + (i k : ℕ)) :=
        pow_le_pow_right₀ hr_ge (by omega)
      have hpow_cap : (x k / x' k) ^ cap k ≤ (max (x' k / x k) (x k / x' k)) ^ cap k :=
        pow_le_pow_left₀ (by positivity) hmax _
      have h1 : (x k / x' k) ^ (j k : ℕ) ≤ (max (x' k / x k) (x k / x' k)) ^ cap k * (x k / x' k) ^ (i k : ℕ) := by
        calc
          (x k / x' k) ^ (j k : ℕ) ≤ (x k / x' k) ^ (cap k + (i k : ℕ)) := hpow_le
          _ = (x k / x' k) ^ cap k * (x k / x' k) ^ (i k : ℕ) := pow_add _ _ _
          _ ≤ (max (x' k / x k) (x k / x' k)) ^ cap k * (x k / x' k) ^ (i k : ℕ) :=
              mul_le_mul_of_nonneg_right hpow_cap (by positivity)
      have hpos_mul : 0 < x' k ^ (i k : ℕ) * x' k ^ (j k : ℕ) := mul_pos (pow_pos hx'k _) (pow_pos hx'k _)
      have h2 := mul_le_mul_of_nonneg_right h1 (le_of_lt hpos_mul)
      have hl : (x k / x' k) ^ (j k : ℕ) * (x' k ^ (i k : ℕ) * x' k ^ (j k : ℕ))
          = x' k ^ (i k : ℕ) * x k ^ (j k : ℕ) := by
        rw [div_pow]; field_simp [ne_of_gt hx'k]
      have hr : (max (x' k / x k) (x k / x' k)) ^ cap k * (x k / x' k) ^ (i k : ℕ) *
            (x' k ^ (i k : ℕ) * x' k ^ (j k : ℕ))
          = (max (x' k / x k) (x k / x' k)) ^ cap k * (x k ^ (i k : ℕ) * x' k ^ (j k : ℕ)) := by
        rw [div_pow]; field_simp [ne_of_gt hx'k]
      linarith
  have hmul_term := mul_le_mul_of_nonneg_left hprod_le hcoef_nn
  linarith

/-- **Theorem 3b (1D finite-fold Hill rigidity)**:
For `n ≥ 1` and `0 < x₁ < x₂`, if `0 < r(x₁), r(x₂) < 1` and `r` achieves exact odds-ratio
amplification `(x₂ / x₁)^n`, then `r` is identically the degree-`n` Hill function on `(0, ∞)`. -/
theorem finite_fold_hill_rigidity {n : ℕ} (hn : 0 < n) {α β : Fin (n + 1) → ℝ}
    (hα : ∀ i, 0 ≤ α i) (hαβ : ∀ i, α i ≤ β i)
    {x₁ x₂ : ℝ} (hx₁ : 0 < x₁) (h12 : x₁ < x₂)
    (hD₁ : 0 < polyNum n β x₁) (hD₂ : 0 < polyNum n β x₂)
    (hr₁0 : 0 < polyResp n α β x₁) (hr₁1 : polyResp n α β x₁ < 1)
    (heq : polyResp n α β x₂ * (1 - polyResp n α β x₁)
      = (x₂ / x₁) ^ n * (polyResp n α β x₁ * (1 - polyResp n α β x₂))) :
    0 < β 0 ∧ 0 < β (Fin.last n) ∧
      ∀ x : ℝ, 0 < x →
        polyResp n α β x = (β (Fin.last n) * x ^ n) / (β 0 + β (Fin.last n) * x ^ n) := by
  set c := x₂ / x₁
  have hc1 : 1 < c := (one_lt_div hx₁).mpr h12
  have hx₂_eq : x₂ = c * x₁ := by dsimp only [c]; field_simp [ne_of_gt hx₁]
  have hnum0 : c ^ n * (polyNum n α x₁ * (polyNum n β x₂ - polyNum n α x₂))
      - polyNum n α x₂ * (polyNum n β x₁ - polyNum n α x₁) = 0 := by
    have hmul := congrArg (fun z => polyNum n β x₁ * polyNum n β x₂ * z) heq
    have hl : polyNum n β x₁ * polyNum n β x₂ * (polyResp n α β x₂ * (1 - polyResp n α β x₁))
        = polyNum n α x₂ * (polyNum n β x₁ - polyNum n α x₁) := by
      unfold polyResp; field_simp [ne_of_gt hD₁, ne_of_gt hD₂]
    have hr : polyNum n β x₁ * polyNum n β x₂ *
          (c ^ n * (polyResp n α β x₁ * (1 - polyResp n α β x₂)))
        = c ^ n * (polyNum n α x₁ * (polyNum n β x₂ - polyNum n α x₂)) := by
      unfold polyResp; field_simp [ne_of_gt hD₁, ne_of_gt hD₂]
    linarith
  have hslack : ∑ i : Fin (n + 1), ∑ j : Fin (n + 1),
      α i * (β j - α j) * x₁ ^ ((i : ℕ) + (j : ℕ)) * (c ^ (n + (j : ℕ)) - c ^ (i : ℕ)) = 0 := by
    have hsub : ∀ y : ℝ,
        polyNum n β y - polyNum n α y = ∑ j : Fin (n + 1), (β j - α j) * y ^ (j : ℕ) := by
      intro y; unfold polyNum; rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun j _ => by ring
    rw [hsub x₂, hsub x₁] at hnum0
    unfold polyNum at hnum0
    rw [Finset.sum_mul, Finset.sum_mul] at hnum0
    simp_rw [Finset.mul_sum] at hnum0
    rw [← Finset.sum_sub_distrib] at hnum0
    refine Eq.trans ?_ hnum0
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    rw [hx₂_eq, mul_pow, mul_pow, pow_add, pow_add]
    ring
  have hterm_nn : ∀ i j : Fin (n + 1),
      0 ≤ α i * (β j - α j) * x₁ ^ ((i : ℕ) + (j : ℕ)) * (c ^ (n + (j : ℕ)) - c ^ (i : ℕ)) := by
    intro i j
    have hij : (i : ℕ) ≤ n + (j : ℕ) := by have := Nat.lt_succ_iff.mp i.isLt; omega
    have hc_le : c ^ (i : ℕ) ≤ c ^ (n + (j : ℕ)) := pow_le_pow_right₀ (le_of_lt hc1) hij
    exact mul_nonneg (mul_nonneg (mul_nonneg (hα i) (sub_nonneg.mpr (hαβ j)))
      (pow_nonneg (le_of_lt hx₁) _)) (sub_nonneg.mpr hc_le)
  have hterm0 : ∀ i j : Fin (n + 1),
      α i * (β j - α j) * x₁ ^ ((i : ℕ) + (j : ℕ)) * (c ^ (n + (j : ℕ)) - c ^ (i : ℕ)) = 0 := by
    intro i j
    have hrow := (Finset.sum_eq_zero_iff_of_nonneg (fun i' _ => Finset.sum_nonneg fun j' _ => hterm_nn i' j')).mp
      hslack i (Finset.mem_univ i)
    exact (Finset.sum_eq_zero_iff_of_nonneg (fun j' _ => hterm_nn i j')).mp hrow j (Finset.mem_univ j)
  have hprod0 : ∀ i j : Fin (n + 1), (i ≠ Fin.last n ∨ j ≠ 0) → α i * (β j - α j) = 0 := by
    intro i j hij
    have hlt_exp : (i : ℕ) < n + (j : ℕ) := by
      rcases hij with hi | hj
      · have hilt : (i : ℕ) < n := lt_of_le_of_ne (Nat.lt_succ_iff.mp i.isLt) (fun h => hi (Fin.ext h))
        omega
      · have hjpos : 0 < (j : ℕ) := Nat.pos_of_ne_zero (fun h => hj (Fin.ext h))
        have hile : (i : ℕ) ≤ n := Nat.lt_succ_iff.mp i.isLt
        omega
    have hcdiff : 0 < c ^ (n + (j : ℕ)) - c ^ (i : ℕ) :=
      sub_pos.mpr (pow_lt_pow_right₀ hc1 hlt_exp)
    have hxpow : 0 < x₁ ^ ((i : ℕ) + (j : ℕ)) := pow_pos hx₁ _
    have ht := hterm0 i j
    have hfac : (x₁ ^ ((i : ℕ) + (j : ℕ)) * (c ^ (n + (j : ℕ)) - c ^ (i : ℕ))) * (α i * (β j - α j)) = 0 := by
      linarith
    exact (mul_eq_zero.mp hfac).resolve_left (ne_of_gt (mul_pos hxpow hcdiff))
  -- Identical finish as pointwise_sharpness_rigidity
  have hex_i : ∃ i : Fin (n + 1), 0 < α i := by
    by_contra hall
    push Not at hall
    have hN0 : polyNum n α x₁ ≤ 0 := by
      unfold polyNum
      exact Finset.sum_nonpos fun i _ => mul_nonpos_of_nonpos_of_nonneg (hall i) (pow_nonneg (le_of_lt hx₁) _)
    have hNpos : 0 < polyNum n α x₁ := (div_pos_iff_of_pos_right hD₁).mp hr₁0
    linarith
  have hex_j : ∃ j : Fin (n + 1), 0 < β j - α j := by
    by_contra hall
    push Not at hall
    have hsub0 : polyNum n β x₁ - polyNum n α x₁ ≤ 0 := by
      unfold polyNum
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_nonpos fun j _ => by
        calc
          β j * x₁ ^ (j : ℕ) - α j * x₁ ^ (j : ℕ) = (β j - α j) * x₁ ^ (j : ℕ) := by ring
          _ ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (hall j) (pow_nonneg (le_of_lt hx₁) _)
    have hlt : polyNum n α x₁ < polyNum n β x₁ := (div_lt_one hD₁).mp hr₁1
    linarith
  obtain ⟨iStar, hiStar⟩ := hex_i
  obtain ⟨jStar, hjStar⟩ := hex_j
  have hprod_pos : 0 < α iStar * (β jStar - α jStar) := mul_pos hiStar hjStar
  have hi_eq : iStar = Fin.last n := by
    by_contra hne; linarith [hprod0 iStar jStar (Or.inl hne)]
  have hj_eq : jStar = 0 := by
    by_contra hne; linarith [hprod0 iStar jStar (Or.inr hne)]
  subst hi_eq; subst hj_eq
  have hα_zero : ∀ i : Fin (n + 1), i ≠ Fin.last n → α i = 0 := fun i hi =>
    (mul_eq_zero.mp (hprod0 i 0 (Or.inl hi))).resolve_right (ne_of_gt hjStar)
  have hβα_eq : ∀ j : Fin (n + 1), j ≠ 0 → β j = α j := fun j hj =>
    sub_eq_zero.mp ((mul_eq_zero.mp (hprod0 (Fin.last n) j (Or.inr hj))).resolve_left (ne_of_gt hiStar))
  have hlast_ne_zero : (Fin.last n : Fin (n + 1)) ≠ 0 := fun h => by
    have : n = 0 := congrArg Fin.val h; omega
  have hβ0_pos : 0 < β 0 := by have := hα_zero 0 hlast_ne_zero.symm; linarith
  have hβn_pos : 0 < β (Fin.last n) := by rw [hβα_eq (Fin.last n) hlast_ne_zero]; exact hiStar
  refine ⟨hβ0_pos, hβn_pos, fun x hx => ?_⟩
  have hN_eq : polyNum n α x = β (Fin.last n) * x ^ n := by
    unfold polyNum
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (Fin.last n))]
    have hrest : ∑ i ∈ (Finset.univ : Finset (Fin (n + 1))).erase (Fin.last n), α i * x ^ (i : ℕ) = 0 :=
      Finset.sum_eq_zero fun i hi => by rw [hα_zero i (Finset.mem_erase.mp hi).1, zero_mul]
    rw [hrest, add_zero, hβα_eq (Fin.last n) hlast_ne_zero]; simp
  have hD_eq : polyNum n β x = β 0 + β (Fin.last n) * x ^ n := by
    unfold polyNum
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ (0 : Fin (n + 1)))]
    have hmem_last : Fin.last n ∈ (Finset.univ : Finset (Fin (n + 1))).erase 0 :=
      Finset.mem_erase.mpr ⟨hlast_ne_zero, Finset.mem_univ _⟩
    rw [← Finset.add_sum_erase _ _ hmem_last]
    have hrest : ∑ i ∈ ((Finset.univ : Finset (Fin (n + 1))).erase 0).erase (Fin.last n),
        β i * x ^ (i : ℕ) = 0 := by
      refine Finset.sum_eq_zero fun i hi => ?_
      have hne_last : i ≠ Fin.last n := (Finset.mem_erase.mp hi).1
      have hne_zero : i ≠ 0 := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
      rw [hβα_eq i hne_zero, hα_zero i hne_last, zero_mul]
    rw [hrest, add_zero]; simp
  unfold polyResp
  rw [hN_eq, hD_eq]

/-! ### Part 3: Exact Occupancy-Separation Ceiling, `tanh` Identity, Attainment, and Valency Bound -/

/-- Pure algebraic lemma: `b(1 - a) ≤ t² a(1 - b)` with `a, b ∈ [0, 1]` and `t ≥ 1` implies
`b - a ≤ (t - 1) / (t + 1)` via the exact square `(1 - (t + 1)a)² ≥ 0`. -/
lemma diff_le_of_odds_ratio {a b t : ℝ} (ha0 : 0 ≤ a)
    (ht : 1 ≤ t) (hodds : b * (1 - a) ≤ t ^ 2 * (a * (1 - b))) :
    b - a ≤ (t - 1) / (t + 1) := by
  have ht1 : 0 < t + 1 := by linarith
  have hden : 0 < 1 + (t ^ 2 - 1) * a := by
    have hnn : 0 ≤ (t ^ 2 - 1) * a := mul_nonneg (by nlinarith) ha0
    linarith
  have hb_le : b * (1 + (t ^ 2 - 1) * a) ≤ t ^ 2 * a := by linarith
  have hba : (b - a) * (1 + (t ^ 2 - 1) * a) ≤ (t ^ 2 - 1) * a * (1 - a) := by nlinarith
  have hsq : 0 ≤ (1 - (t + 1) * a) ^ 2 := sq_nonneg _
  have hident : (t - 1) * (1 + (t ^ 2 - 1) * a) - (t + 1) * ((t ^ 2 - 1) * a * (1 - a))
      = (t - 1) * (1 - (t + 1) * a) ^ 2 := by ring
  have hprod : (t + 1) * ((b - a) * (1 + (t ^ 2 - 1) * a))
      ≤ (t - 1) * (1 + (t ^ 2 - 1) * a) := by nlinarith
  have hba_t : (t + 1) * (b - a) ≤ t - 1 := by
    have : (1 + (t ^ 2 - 1) * a) * ((t + 1) * (b - a)) ≤ (1 + (t ^ 2 - 1) * a) * (t - 1) := by
      linarith
    exact le_of_mul_le_mul_left this hden
  rw [le_div_iff₀ ht1]
  linarith

/-- **Theorem 4a (Sharp multi-species occupancy-separation ceiling)**:
For every `m`-species equilibrium network and any two positive environments `x, x'`,
`|r(x') - r(x)| ≤ (√C - 1) / (√C + 1)` where `C = foldCapacity cap x x'`. -/
theorem multi_occupancy_separation {m : ℕ} (cap : Fin m → ℕ)
    {α β : (∀ k : Fin m, Fin (cap k + 1)) → ℝ}
    (hα : ∀ i, 0 ≤ α i) (hαβ : ∀ i, α i ≤ β i)
    {x x' : Fin m → ℝ} (hx : ∀ k, 0 < x k) (hx' : ∀ k, 0 < x' k)
    (hD : 0 < multiPoly cap β x) (hD' : 0 < multiPoly cap β x') :
    |multiResp cap α β x' - multiResp cap α β x|
      ≤ (Real.sqrt (foldCapacity cap x x') - 1) / (Real.sqrt (foldCapacity cap x x') + 1) := by
  have hC1 : 1 ≤ foldCapacity cap x x' := one_le_foldCapacity cap hx hx'
  have ht1 : 1 ≤ Real.sqrt (foldCapacity cap x x') := by
    rw [Real.le_sqrt zero_le_one (by linarith)]
    simpa using hC1
  have htsq : Real.sqrt (foldCapacity cap x x') ^ 2 = foldCapacity cap x x' :=
    Real.sq_sqrt (by linarith)
  have hr := multiResp_mem_Icc cap hα hαβ hx hD
  have hr' := multiResp_mem_Icc cap hα hαβ hx' hD'
  have h1 := multi_odds_ratio_barrier cap hα hαβ hx hx' hD hD'
  have h2 := multi_odds_ratio_barrier cap hα hαβ hx' hx hD' hD
  rw [foldCapacity_symm] at h2
  rw [← htsq] at h1 h2
  have hup := diff_le_of_odds_ratio hr.1 ht1 h1
  have hlo := diff_le_of_odds_ratio hr'.1 ht1 h2
  rw [abs_le]
  exact ⟨by linarith, hup⟩

lemma log_foldCapacity {m : ℕ} (cap : Fin m → ℕ)
    {x x' : Fin m → ℝ} (hx : ∀ k, 0 < x k) (hx' : ∀ k, 0 < x' k) :
    Real.log (foldCapacity cap x x')
      = ∑ k : Fin m, (cap k : ℝ) * |Real.log (x' k / x k)| := by
  unfold foldCapacity
  rw [Real.log_prod (fun k _ => ne_of_gt (pow_pos (lt_of_lt_of_le zero_lt_one
    (one_le_max_ratio (hx k) (hx' k))) _))]
  refine Finset.sum_congr rfl fun k _ => ?_
  rw [Real.log_pow]
  congr 1
  rcases le_total (x k) (x' k) with hle | hle
  · have hge1 : 1 ≤ x' k / x k := (one_le_div (hx k)).mpr hle
    have hle1 : x k / x' k ≤ 1 := (div_le_one (hx' k)).mpr hle
    rw [max_eq_left (le_trans hle1 hge1), abs_of_nonneg (Real.log_nonneg hge1)]
  · have hge1 : 1 ≤ x k / x' k := (one_le_div (hx' k)).mpr hle
    have hle1 : x' k / x k ≤ 1 := (div_le_one (hx k)).mpr hle
    rw [max_eq_right (le_trans hle1 hge1)]
    have hinv : x k / x' k = (x' k / x k)⁻¹ := by field_simp [ne_of_gt (hx k), ne_of_gt (hx' k)]
    rw [hinv, Real.log_inv, abs_of_nonpos (Real.log_nonpos (le_of_lt (div_pos (hx' k) (hx k))) hle1)]

/-- **Theorem 4b (Exact `tanh` thermodynamic representation)**:
`(√C - 1) / (√C + 1) = tanh((1/4) ∑_k cap_k |ln(x'_k / x_k)|)`. -/
theorem separation_ceiling_eq_tanh {m : ℕ} (cap : Fin m → ℕ)
    {x x' : Fin m → ℝ} (hx : ∀ k, 0 < x k) (hx' : ∀ k, 0 < x' k) :
    (Real.sqrt (foldCapacity cap x x') - 1) / (Real.sqrt (foldCapacity cap x x') + 1)
      = Real.tanh ((1 / 4 : ℝ) * ∑ k : Fin m, (cap k : ℝ) * |Real.log (x' k / x k)|) := by
  have hlogC := log_foldCapacity cap hx hx'
  set L := ∑ k : Fin m, (cap k : ℝ) * |Real.log (x' k / x k)|
  have hCpos : 0 < foldCapacity cap x x' := lt_of_lt_of_le zero_lt_one (one_le_foldCapacity cap hx hx')
  have hsqrtC : Real.sqrt (foldCapacity cap x x') = Real.exp (L / 2) := by
    rw [Real.sqrt_eq_iff_eq_sq (le_of_lt hCpos) (le_of_lt (Real.exp_pos _))]
    rw [sq, ← Real.exp_add, show L / 2 + L / 2 = L by ring, ← hlogC, Real.exp_log hCpos]
  rw [hsqrtC, Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have he_pos : 0 < Real.exp (L / 4) := Real.exp_pos _
  have h1 : Real.exp (L / 2) = Real.exp (L / 4) * Real.exp (L / 4) := by
    rw [← Real.exp_add]; congr 1; ring
  have h3 : (1 / 4 : ℝ) * L = L / 4 := by ring
  rw [h3, Real.exp_neg, h1]
  have hne1 : Real.exp (L / 4) ≠ 0 := ne_of_gt he_pos
  have hne2 : Real.exp (L / 4) * Real.exp (L / 4) + 1 ≠ 0 := by positivity
  have hne3 : (Real.exp (L / 4) + (Real.exp (L / 4))⁻¹) / 2 ≠ 0 := by positivity
  field_simp [hne1, hne2, hne3]

/-- **Theorem 4c (Exact multi-species attainment witness)**:
For every `m`, every `cap : Fin m → ℕ`, and any two positive environments `x, x'`, there exist
explicit equilibrium coefficients `0 ≤ α ≤ β` (a two-corner logic-gate Hill witness) attaining
BOTH the odds-ratio barrier `C` and the occupancy-separation ceiling `(√C - 1) / (√C + 1)`. -/
theorem multi_hopfield_attained {m : ℕ} (cap : Fin m → ℕ)
    {x x' : Fin m → ℝ} (hx : ∀ k, 0 < x k) (hx' : ∀ k, 0 < x' k) :
    ∃ (α β : (∀ k : Fin m, Fin (cap k + 1)) → ℝ),
      (∀ i, 0 ≤ α i) ∧ (∀ i, α i ≤ β i) ∧
      0 < multiPoly cap β x ∧ 0 < multiPoly cap β x' ∧
      multiResp cap α β x' * (1 - multiResp cap α β x)
        = foldCapacity cap x x' * (multiResp cap α β x * (1 - multiResp cap α β x')) ∧
      multiResp cap α β x' - multiResp cap α β x
        = (Real.sqrt (foldCapacity cap x x') - 1) / (Real.sqrt (foldCapacity cap x x') + 1) := by
  classical
  -- Activating corner iOn: cap k if x k ≤ x' k, else 0; complementary corner iOff: 0 if x k ≤ x' k, else cap k.
  let iOn : ∀ k : Fin m, Fin (cap k + 1) := fun k =>
    if x k ≤ x' k then Fin.last (cap k) else 0
  let iOff : ∀ k : Fin m, Fin (cap k + 1) := fun k =>
    if x k ≤ x' k then 0 else Fin.last (cap k)
  let monOn : (Fin m → ℝ) → ℝ := fun y => ∏ k : Fin m, y k ^ (iOn k : ℕ)
  let monOff : (Fin m → ℝ) → ℝ := fun y => ∏ k : Fin m, y k ^ (iOff k : ℕ)
  have hmonOn_pos : ∀ y : Fin m → ℝ, (∀ k, 0 < y k) → 0 < monOn y := fun y hy =>
    Finset.prod_pos fun k _ => pow_pos (hy k) _
  have hmonOff_pos : ∀ y : Fin m → ℝ, (∀ k, 0 < y k) → 0 < monOff y := fun y hy =>
    Finset.prod_pos fun k _ => pow_pos (hy k) _
  -- Check ratio (monOn x' / monOff x') / (monOn x / monOff x) = foldCapacity cap x x'
  have hratio : (monOn x' * monOff x) = foldCapacity cap x x' * (monOn x * monOff x') := by
    dsimp only [monOn, monOff, foldCapacity]
    rw [← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib, ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun k _ => ?_
    by_cases hle : x k ≤ x' k
    · simp only [iOn, iOff, hle, ↓reduceIte, Fin.val_last, Fin.val_zero, pow_zero, mul_one]
      have hmax : max (x' k / x k) (x k / x' k) = x' k / x k :=
        max_eq_left (le_trans ((div_le_one (hx' k)).mpr hle) ((one_le_div (hx k)).mpr hle))
      rw [hmax, div_pow]
      field_simp [ne_of_gt (hx k)]
    · simp only [iOn, iOff, hle, ↓reduceIte, Fin.val_last, Fin.val_zero, pow_zero, one_mul]
      have hge : x' k ≤ x k := le_of_not_ge hle
      have hmax : max (x' k / x k) (x k / x' k) = x k / x' k :=
        max_eq_right (le_trans ((div_le_one (hx k)).mpr hge) ((one_le_div (hx' k)).mpr hge))
      rw [hmax, div_pow]
      field_simp [ne_of_gt (hx' k)]
  by_cases hsame : iOn = iOff
  · -- Degenerate case: every cap k = 0, so foldCapacity = 1 and any constant response works!
    have hC1 : foldCapacity cap x x' = 1 := by
      have hmul : monOn x' * monOff x = monOn x * monOff x' := by
        have : monOn = monOff := by dsimp only [monOn, monOff]; rw [hsame]
        rw [this]; ring
      have hpos : 0 < monOn x * monOff x' := mul_pos (hmonOn_pos x hx) (hmonOff_pos x' hx')
      nlinarith
    let α : (∀ k : Fin m, Fin (cap k + 1)) → ℝ := fun _ => 1
    let β : (∀ k : Fin m, Fin (cap k + 1)) → ℝ := fun _ => 2
    refine ⟨α, β, fun _ => by norm_num, fun _ => by norm_num, ?_, ?_, ?_, ?_⟩
    · unfold multiPoly
      exact Finset.sum_pos (fun i _ => mul_pos (by norm_num) (Finset.prod_pos fun k _ => pow_pos (hx k) _))
        ⟨iOn, Finset.mem_univ _⟩
    · unfold multiPoly
      exact Finset.sum_pos (fun i _ => mul_pos (by norm_num) (Finset.prod_pos fun k _ => pow_pos (hx' k) _))
        ⟨iOn, Finset.mem_univ _⟩
    · have hr_eq : ∀ y : Fin m → ℝ, (∀ k, 0 < y k) → multiResp cap α β y = 1 / 2 := by
        intro y hy
        unfold multiResp multiPoly
        have h2 : ∑ i : (∀ k : Fin m, Fin (cap k + 1)), β i * ∏ k, y k ^ (i k : ℕ)
            = 2 * ∑ i : (∀ k : Fin m, Fin (cap k + 1)), α i * ∏ k, y k ^ (i k : ℕ) := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by simp [α, β]
        have hpos : 0 < ∑ i : (∀ k : Fin m, Fin (cap k + 1)), α i * ∏ k, y k ^ (i k : ℕ) :=
          Finset.sum_pos (fun i _ => mul_pos (by norm_num) (Finset.prod_pos fun k _ => pow_pos (hy k) _))
            ⟨iOn, Finset.mem_univ _⟩
        rw [h2]; field_simp [ne_of_gt hpos]
      rw [hr_eq x hx, hr_eq x' hx', hC1]; norm_num
    · have hr_eq : ∀ y : Fin m → ℝ, (∀ k, 0 < y k) → multiResp cap α β y = 1 / 2 := by
        intro y hy
        unfold multiResp multiPoly
        have h2 : ∑ i : (∀ k : Fin m, Fin (cap k + 1)), β i * ∏ k, y k ^ (i k : ℕ)
            = 2 * ∑ i : (∀ k : Fin m, Fin (cap k + 1)), α i * ∏ k, y k ^ (i k : ℕ) := by
          rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by simp [α, β]
        have hpos : 0 < ∑ i : (∀ k : Fin m, Fin (cap k + 1)), α i * ∏ k, y k ^ (i k : ℕ) :=
          Finset.sum_pos (fun i _ => mul_pos (by norm_num) (Finset.prod_pos fun k _ => pow_pos (hy k) _))
            ⟨iOn, Finset.mem_univ _⟩
        rw [h2]; field_simp [ne_of_gt hpos]
      rw [hr_eq x hx, hr_eq x' hx', hC1]; norm_num
  · -- Non-degenerate case: iOn ≠ iOff! Choose weights cOn = 1, cOff = √(monOn x * monOn x' / (monOff x * monOff x'))
    -- so that r(x) = 1 / (√C + 1) and r(x') = √C / (√C + 1)!
    set t := Real.sqrt (foldCapacity cap x x')
    have hC1 : 1 ≤ foldCapacity cap x x' := one_le_foldCapacity cap hx hx'
    have ht_pos : 0 < t := Real.sqrt_pos.mpr (by linarith)
    have htsq : t ^ 2 = foldCapacity cap x x' := Real.sq_sqrt (by linarith)
    let cOn : ℝ := 1 / (monOn x * t)
    let cOff : ℝ := 1 / monOff x
    have hcOn_pos : 0 < cOn := div_pos zero_lt_one (mul_pos (hmonOn_pos x hx) ht_pos)
    have hcOff_pos : 0 < cOff := div_pos zero_lt_one (hmonOff_pos x hx)
    let α : (∀ k : Fin m, Fin (cap k + 1)) → ℝ := fun i => if i = iOn then cOn else 0
    let β : (∀ k : Fin m, Fin (cap k + 1)) → ℝ := fun i =>
      if i = iOn then cOn else if i = iOff then cOff else 0
    have hN_eval : ∀ y : Fin m → ℝ, multiPoly cap α y = cOn * monOn y := by
      intro y; unfold multiPoly
      rw [Finset.sum_eq_single iOn]
      · simp [α, monOn]
      · intro i _ hi; simp [α, hi]
      · intro h; exact (h (Finset.mem_univ _)).elim
    have hD_eval : ∀ y : Fin m → ℝ, multiPoly cap β y = cOn * monOn y + cOff * monOff y := by
      intro y; unfold multiPoly
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ iOn)]
      have hoff_mem : iOff ∈ (Finset.univ : Finset (∀ k : Fin m, Fin (cap k + 1))).erase iOn :=
        Finset.mem_erase.mpr ⟨Ne.symm hsame, Finset.mem_univ _⟩
      rw [← Finset.add_sum_erase _ _ hoff_mem]
      have hrest : ∑ i ∈ ((Finset.univ : Finset (∀ k : Fin m, Fin (cap k + 1))).erase iOn).erase iOff,
          β i * ∏ k, y k ^ (i k : ℕ) = 0 := by
        refine Finset.sum_eq_zero fun i hi => ?_
        have h1 : i ≠ iOff := (Finset.mem_erase.mp hi).1
        have h2 : i ≠ iOn := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
        simp [β, h1, h2]
      rw [hrest, add_zero]
      simp [β, monOn, monOff, Ne.symm hsame]
    have hD_pos : 0 < multiPoly cap β x := by
      rw [hD_eval]; positivity [hmonOn_pos x hx, hmonOff_pos x hx]
    have hD'_pos : 0 < multiPoly cap β x' := by
      rw [hD_eval]; positivity [hmonOn_pos x' hx', hmonOff_pos x' hx']
    have hrx : multiResp cap α β x = 1 / (t + 1) := by
      unfold multiResp
      rw [hN_eval, hD_eval]
      dsimp only [cOn, cOff]
      have h1 : 1 / (monOn x * t) * monOn x = 1 / t := by
        field_simp [ne_of_gt (hmonOn_pos x hx), ne_of_gt ht_pos]
      have h2 : 1 / monOff x * monOff x = 1 := by
        field_simp [ne_of_gt (hmonOff_pos x hx)]
      rw [h1, h2]
      field_simp [ne_of_gt ht_pos, show t + 1 ≠ 0 by linarith]
      ring
    have hrx' : multiResp cap α β x' = t / (t + 1) := by
      unfold multiResp
      rw [hN_eval, hD_eval]
      dsimp only [cOn, cOff]
      have hstep : (1 / (monOn x * t) * monOn x') = t * (1 / monOff x * monOff x') := by
        have h1 : monOn x' * monOff x = t ^ 2 * (monOn x * monOff x') := by rw [htsq]; exact hratio
        field_simp [ne_of_gt (hmonOn_pos x hx), ne_of_gt (hmonOff_pos x hx), ne_of_gt ht_pos]
        linarith
      rw [hstep]
      have hpos_rhs : 0 < 1 / monOff x * monOff x' :=
        mul_pos hcOff_pos (hmonOff_pos x' hx')
      field_simp [ne_of_gt hpos_rhs, show t + 1 ≠ 0 by linarith]
      field_simp [ne_of_gt (hmonOff_pos x hx), ne_of_gt (hmonOff_pos x' hx')]
    refine ⟨α, β, ?_, ?_, hD_pos, hD'_pos, ?_, ?_⟩
    · intro i; dsimp only [α]; split_ifs <;> linarith
    · intro i; dsimp only [α, β]; split_ifs <;> linarith
    · rw [hrx, hrx', ← htsq]
      field_simp [show t + 1 ≠ 0 by linarith]
      ring
    · rw [hrx, hrx']
      ring

/-- **Theorem 5 (minimum-valency lower bound for an occupancy threshold pair)**:
If an `m`-species equilibrium network achieves on-target occupancy `r(x_on) ≥ θ_on` and off-target
occupancy `r(x_off) ≤ θ_off` (`0 < θ_off < 1`, `0 < θ_on < 1`), then
`ln((θ_on (1 - θ_off)) / (θ_off (1 - θ_on))) ≤ ∑_k cap_k |ln(x_on_k / x_off_k)|`. -/
theorem occupancy_threshold_valency {m : ℕ} (cap : Fin m → ℕ)
    {α β : (∀ k : Fin m, Fin (cap k + 1)) → ℝ}
    (hα : ∀ i, 0 ≤ α i) (hαβ : ∀ i, α i ≤ β i)
    {x_off x_on : Fin m → ℝ} (hoff : ∀ k, 0 < x_off k) (hon : ∀ k, 0 < x_on k)
    (hD_off : 0 < multiPoly cap β x_off) (hD_on : 0 < multiPoly cap β x_on)
    {θ_off θ_on : ℝ} (hθ_off0 : 0 < θ_off) (hθ_off1 : θ_off < 1)
    (hθ_on0 : 0 < θ_on) (hθ_on1 : θ_on < 1)
    (h_on : θ_on ≤ multiResp cap α β x_on) (h_off : multiResp cap α β x_off ≤ θ_off) :
    Real.log ((θ_on * (1 - θ_off)) / (θ_off * (1 - θ_on)))
      ≤ ∑ k : Fin m, (cap k : ℝ) * |Real.log (x_on k / x_off k)| := by
  have hr_off := multiResp_mem_Icc cap hα hαβ hoff hD_off
  have hr_on := multiResp_mem_Icc cap hα hαβ hon hD_on
  have hbar := multi_odds_ratio_barrier cap hα hαβ hoff hon hD_off hD_on
  have hC_pos : 0 < foldCapacity cap x_off x_on :=
    lt_of_lt_of_le zero_lt_one (one_le_foldCapacity cap hoff hon)
  have hnum_le : θ_on * (1 - θ_off) ≤ multiResp cap α β x_on * (1 - multiResp cap α β x_off) :=
    mul_le_mul h_on (by linarith) (by linarith) (le_trans (le_of_lt hθ_on0) h_on)
  have hden_le : multiResp cap α β x_off * (1 - multiResp cap α β x_on) ≤ θ_off * (1 - θ_on) :=
    mul_le_mul h_off (by linarith) (by linarith [hr_on.2]) (le_of_lt hθ_off0)
  have hden_pos : 0 < θ_off * (1 - θ_on) := mul_pos hθ_off0 (by linarith)
  have hratio_le : (θ_on * (1 - θ_off)) / (θ_off * (1 - θ_on)) ≤ foldCapacity cap x_off x_on := by
    rw [div_le_iff₀ hden_pos]
    calc
      θ_on * (1 - θ_off) ≤ multiResp cap α β x_on * (1 - multiResp cap α β x_off) := hnum_le
      _ ≤ foldCapacity cap x_off x_on * (multiResp cap α β x_off * (1 - multiResp cap α β x_on)) := hbar
      _ ≤ foldCapacity cap x_off x_on * (θ_off * (1 - θ_on)) :=
          mul_le_mul_of_nonneg_left hden_le (le_of_lt hC_pos)
  have hratio_pos : 0 < (θ_on * (1 - θ_off)) / (θ_off * (1 - θ_on)) :=
    div_pos (mul_pos hθ_on0 (by linarith)) hden_pos
  rw [← log_foldCapacity cap hoff hon]
  exact Real.log_le_log hratio_pos hratio_le

end Solved.Biophysics.Hopfield
