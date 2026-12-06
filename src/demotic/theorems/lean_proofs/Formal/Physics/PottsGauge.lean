import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic

/-!
# Potts Zero-Sum Gauge Optimality, Multi-Information Floor, and Chow–Liu Optimisation over Trees

Lean 4 / Mathlib formalization (finite alphabets, strictly positive distributions) of:
1. `zero_sum_gauge_optimality` (two sites): the zero-sum projection `J̃(a, b) = J(a, b) - J̄(a, ·)
   - J̄(·, b) + J̄(·, ·)` has zero row and column sums, and for every gauge shift
   `J' = J + f(a) + g(b)`: `∑ J'² = ∑ J̃² + ∑ (J' - J̃)²`, `∑ J̃² ≤ ∑ J'²`, with equality iff
   `J' = J̃`. `zero_sum_gauge_optimality_L` is the blockwise statement for `L` sites.
2. `gauge_invariant_boltzmann` (two sites, zero-sum fields) and `gauge_invariant_energy_L`,
   `gauge_invariant_boltzmann_L` (`L` sites): the gauge shift with compensating site fields leaves
   the energy and the Boltzmann law unchanged. Uniqueness of the zero-sum gauge is not claimed.
3. `multi_info_indep_floor`: `KL(p ‖ r₁ ⊗ r₂) = I(X₁; X₂) + KL(p₁ ‖ r₁) + KL(p₂ ‖ r₂)`, hence
   `≥ I(X₁; X₂) ≥ 0`. (No equality case or uniqueness of the minimiser is proved.)
4. `chow_liu_tree_optimality`: for a parent function with `par i ≠ i` (`i ≠ r`),
   `KL(p ‖ p_T) = TC(p) - ∑_{i ≠ r} I(X_i; X_{par i})` and `KL(p ‖ p_T) ≤ KL(p ‖ q_T)` for every
   tree model `q_T` on the same parent function. `chow_liu_max_weight_tree` (rooted spanning trees,
   `IsRootedTree`): a maximum-weight rooted tree exists, and its `KL(p ‖ p_T)` is at most the KL of
   every tree model on every rooted tree; strictly smaller weight gives strictly larger KL.
   Uniqueness of the optimal tree or of the minimising conditionals is not claimed (ties occur).
5. `potts_logz_convexity`: `ln Z(θ₂) - ln Z(θ₁) - (θ₂ - θ₁) E_{θ₁}[φ] = KL(p_{θ₁} ‖ p_{θ₂}) ≥ 0`
   and the Jensen gap identity for `θ ↦ ln Z(θ)`.
-/

namespace Formal.Physics.PottsGauge

open Real
open scoped BigOperators

/-! ## Section 1: Zero-Sum (Ising) Gauge Projection & Pythagorean Frobenius Optimality -/

/-- Zero-sum (Ising) gauge projection of a pairwise coupling matrix `J : Fin q₁ → Fin q₂ → ℝ`. -/
noncomputable def zeroSumGauge {q₁ q₂ : ℕ} (J : Fin q₁ → Fin q₂ → ℝ) (a : Fin q₁) (b : Fin q₂) : ℝ :=
  J a b - (∑ b' : Fin q₂, J a b') / (q₂ : ℝ) - (∑ a' : Fin q₁, J a' b) / (q₁ : ℝ) +
    (∑ a' : Fin q₁, ∑ b' : Fin q₂, J a' b') / ((q₁ : ℝ) * (q₂ : ℝ))

/-- Exact zero-sum gauge conditions and unique Pythagorean Frobenius-norm optimality across all
gauge-equivalent pairwise coupling matrices `J'(a, b) = J(a, b) + f(a) + g(b)`. -/
theorem zero_sum_gauge_optimality {q₁ q₂ : ℕ} (hq₁ : 0 < q₁) (hq₂ : 0 < q₂)
    (J : Fin q₁ → Fin q₂ → ℝ) :
    let Jt := zeroSumGauge J
    -- (1) Exact zero row sums and zero column sums
    (∀ a : Fin q₁, ∑ b : Fin q₂, Jt a b = 0) ∧
    (∀ b : Fin q₂, ∑ a : Fin q₁, Jt a b = 0) ∧
    -- (2) Exact Pythagorean Frobenius-norm decomposition for EVERY gauge-equivalent J' = J + f + g
    (∀ (f : Fin q₁ → ℝ) (g : Fin q₂ → ℝ),
      let J' : Fin q₁ → Fin q₂ → ℝ := fun a b => J a b + f a + g b
      (∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b) ^ 2 =
        (∑ a : Fin q₁, ∑ b : Fin q₂, (Jt a b) ^ 2) +
        (∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b - Jt a b) ^ 2)) ∧
      (∑ a : Fin q₁, ∑ b : Fin q₂, (Jt a b) ^ 2 ≤ ∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b) ^ 2) ∧
      (∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b) ^ 2 = ∑ a : Fin q₁, ∑ b : Fin q₂, (Jt a b) ^ 2 ↔
        ∀ a b, J' a b = Jt a b)) := by
  intro Jt
  have hq₁_ne : (q₁ : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hq₁)
  have hq₂_ne : (q₂ : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hq₂)
  have hrow : ∀ a : Fin q₁, ∑ b : Fin q₂, Jt a b = 0 := by
    intro a
    unfold Jt zeroSumGauge
    simp_rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, ← Finset.sum_div]
    rw [Finset.sum_comm]
    field_simp [hq₁_ne, hq₂_ne]
    ring
  have hcol : ∀ b : Fin q₂, ∑ a : Fin q₁, Jt a b = 0 := by
    intro b
    unfold Jt zeroSumGauge
    simp_rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul, ← Finset.sum_div]
    field_simp [hq₁_ne, hq₂_ne]
    ring
  refine ⟨hrow, hcol, ?_⟩
  intro f g J'
  -- Notice J'(a, b) - Jt(a, b) = α(a) + β(b) is purely separable!
  let α : Fin q₁ → ℝ := fun a => f a + (∑ b' : Fin q₂, J a b') / (q₂ : ℝ) -
    (∑ a' : Fin q₁, ∑ b' : Fin q₂, J a' b') / ((q₁ : ℝ) * (q₂ : ℝ))
  let β : Fin q₂ → ℝ := fun b => g b + (∑ a' : Fin q₁, J a' b) / (q₁ : ℝ)
  have hdiff_sep : ∀ a b, J' a b - Jt a b = α a + β b := by
    intro a b; unfold J' Jt zeroSumGauge α β; ring
  have horth : ∑ a : Fin q₁, ∑ b : Fin q₂, Jt a b * (J' a b - Jt a b) = 0 := by
    calc ∑ a : Fin q₁, ∑ b : Fin q₂, Jt a b * (J' a b - Jt a b)
        = ∑ a : Fin q₁, ∑ b : Fin q₂, (Jt a b * α a + Jt a b * β b) :=
            Finset.sum_congr rfl (fun a _ => Finset.sum_congr rfl (fun b _ => by rw [hdiff_sep a b]; ring))
      _ = (∑ a : Fin q₁, (∑ b : Fin q₂, Jt a b) * α a) +
          (∑ b : Fin q₂, (∑ a : Fin q₁, Jt a b) * β b) := by
            simp_rw [Finset.sum_add_distrib]
            congr 1
            · refine Finset.sum_congr rfl (fun a _ => (Finset.sum_mul _ _ _).symm)
            · rw [Finset.sum_comm]
              refine Finset.sum_congr rfl (fun b _ => (Finset.sum_mul _ _ _).symm)
      _ = 0 := by simp [hrow, hcol]
  have hpyth : ∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b) ^ 2 =
      (∑ a : Fin q₁, ∑ b : Fin q₂, (Jt a b) ^ 2) +
      (∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b - Jt a b) ^ 2) := by
    have h1 : ∀ a b, (J' a b) ^ 2 = (Jt a b) ^ 2 + (J' a b - Jt a b) ^ 2 +
        2 * (Jt a b * (J' a b - Jt a b)) := fun a b => by ring
    calc ∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b) ^ 2
        = ∑ a : Fin q₁, ∑ b : Fin q₂, ((Jt a b) ^ 2 + (J' a b - Jt a b) ^ 2 +
            2 * (Jt a b * (J' a b - Jt a b))) :=
            Finset.sum_congr rfl (fun a _ => Finset.sum_congr rfl (fun b _ => h1 a b))
      _ = (∑ a : Fin q₁, ∑ b : Fin q₂, (Jt a b) ^ 2) +
          (∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b - Jt a b) ^ 2) +
          2 * (∑ a : Fin q₁, ∑ b : Fin q₂, Jt a b * (J' a b - Jt a b)) := by
            simp_rw [Finset.sum_add_distrib, ← Finset.mul_sum]
      _ = (∑ a : Fin q₁, ∑ b : Fin q₂, (Jt a b) ^ 2) +
          (∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b - Jt a b) ^ 2) := by
            rw [horth, mul_zero, add_zero]
  have hdiff_nn : 0 ≤ ∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b - Jt a b) ^ 2 :=
    Finset.sum_nonneg (fun a _ => Finset.sum_nonneg (fun b _ => sq_nonneg _))
  refine ⟨hpyth, by linarith, ?_⟩
  constructor
  · intro heq
    have hzero : ∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b - Jt a b) ^ 2 = 0 := by linarith
    have hall1 := (Finset.sum_eq_zero_iff_of_nonneg
      (fun a _ => Finset.sum_nonneg (fun b _ => sq_nonneg (J' a b - Jt a b)))).mp hzero
    intro a b
    have hall2 := (Finset.sum_eq_zero_iff_of_nonneg (fun b _ => sq_nonneg (J' a b - Jt a b))).mp
      (hall1 a (Finset.mem_univ a))
    exact sub_eq_zero.mp (sq_eq_zero_iff.mp (hall2 b (Finset.mem_univ b)))
  · intro hall
    have hzero : ∑ a : Fin q₁, ∑ b : Fin q₂, (J' a b - Jt a b) ^ 2 = 0 :=
      Finset.sum_eq_zero (fun a _ => Finset.sum_eq_zero (fun b _ => by rw [hall a b]; simp))
    linarith

/-! ## Section 2: Gauge Invariance of the Pairwise Potts Boltzmann Distribution -/

/-- Shifting a pairwise Potts Hamiltonian `(h₁, h₂, J)` to the zero-sum gauge `(h̃₁, h̃₂, J̃)`
leaves the Boltzmann probability distribution identically invariant on every configuration `(a, b)`. -/
theorem gauge_invariant_boltzmann {q₁ q₂ : ℕ} (hq₁ : 0 < q₁) (hq₂ : 0 < q₂)
    (h₁ : Fin q₁ → ℝ) (h₂ : Fin q₂ → ℝ) (J : Fin q₁ → Fin q₂ → ℝ) :
    let Jt := zeroSumGauge J
    let h₁t : Fin q₁ → ℝ := fun a => h₁ a + (∑ b' : Fin q₂, J a b') / (q₂ : ℝ) -
      (∑ a' : Fin q₁, (h₁ a' + (∑ b' : Fin q₂, J a' b') / (q₂ : ℝ))) / (q₁ : ℝ)
    let h₂t : Fin q₂ → ℝ := fun b => h₂ b + (∑ a' : Fin q₁, J a' b) / (q₁ : ℝ) -
      (∑ b' : Fin q₂, (h₂ b' + (∑ a' : Fin q₁, J a' b') / (q₁ : ℝ))) / (q₂ : ℝ)
    -- (1) Transformed fields also satisfy zero-sum gauge
    (∑ a : Fin q₁, h₁t a = 0 ∧ ∑ b : Fin q₂, h₂t b = 0) ∧
    -- (2) Exact Boltzmann distribution invariance for all (a, b)
    (let Z := ∑ a : Fin q₁, ∑ b : Fin q₂, exp (h₁ a + h₂ b + J a b)
     let Zt := ∑ a : Fin q₁, ∑ b : Fin q₂, exp (h₁t a + h₂t b + Jt a b)
     ∀ a b, exp (h₁t a + h₂t b + Jt a b) / Zt = exp (h₁ a + h₂ b + J a b) / Z) := by
  intro Jt h₁t h₂t
  have hq₁_ne : (q₁ : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hq₁)
  have hq₂_ne : (q₂ : ℝ) ≠ 0 := by exact_mod_cast (ne_of_gt hq₂)
  have hh1 : ∑ a : Fin q₁, h₁t a = 0 := by
    unfold h₁t
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      mul_div_cancel₀ _ hq₁_ne, sub_self]
  have hh2 : ∑ b : Fin q₂, h₂t b = 0 := by
    unfold h₂t
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      mul_div_cancel₀ _ hq₂_ne, sub_self]
  refine ⟨⟨hh1, hh2⟩, ?_⟩
  -- Constant shift c such that h₁t a + h₂t b + Jt a b = h₁ a + h₂ b + J a b + c
  set c : ℝ :=
    (∑ a' : Fin q₁, ∑ b' : Fin q₂, J a' b') / ((q₁ : ℝ) * (q₂ : ℝ)) -
    (∑ a' : Fin q₁, (h₁ a' + (∑ b' : Fin q₂, J a' b') / (q₂ : ℝ))) / (q₁ : ℝ) -
    (∑ b' : Fin q₂, (h₂ b' + (∑ a' : Fin q₁, J a' b') / (q₁ : ℝ))) / (q₂ : ℝ)
  have hshift : ∀ a b, h₁t a + h₂t b + Jt a b = h₁ a + h₂ b + J a b + c := by
    intro a b; unfold h₁t h₂t Jt zeroSumGauge c; ring
  have hZ_scale : ∑ a : Fin q₁, ∑ b : Fin q₂, exp (h₁t a + h₂t b + Jt a b) =
      exp c * (∑ a : Fin q₁, ∑ b : Fin q₂, exp (h₁ a + h₂ b + J a b)) := by
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun a _ => ?_)
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl (fun b _ => ?_)
    rw [hshift a b, exp_add, mul_comm]
  intro Z Zt a b
  unfold Z Zt
  rw [hZ_scale, hshift a b, exp_add]
  have hexp_ne : exp c ≠ 0 := ne_of_gt (exp_pos c)
  field_simp [hexp_ne]

/-! ## Section 3: Multi-Information Floor for Independent-Site Models -/

lemma kl_nonneg_aux {ι : Type*} (s : Finset ι) (p q : ι → ℝ)
    (hp : ∀ i ∈ s, 0 < p i) (hq : ∀ i ∈ s, 0 < q i)
    (hpsum : ∑ i ∈ s, p i = 1) (hqsum : ∑ i ∈ s, q i = 1) :
    0 ≤ ∑ i ∈ s, p i * Real.log (p i / q i) := by
  have hterm : ∀ i ∈ s, p i - q i ≤ p i * Real.log (p i / q i) := by
    intro i hi
    have hlog := Real.log_le_sub_one_of_pos (div_pos (hq i hi) (hp i hi))
    have hneg : Real.log (q i / p i) = -Real.log (p i / q i) := by
      rw [Real.log_div (ne_of_gt (hq i hi)) (ne_of_gt (hp i hi)),
        Real.log_div (ne_of_gt (hp i hi)) (ne_of_gt (hq i hi))]
      ring
    have hmul := mul_le_mul_of_nonneg_left (by linarith [hlog, hneg] : 1 - q i / p i ≤ Real.log (p i / q i))
      (le_of_lt (hp i hi))
    have hsimp : p i * (1 - q i / p i) = p i - q i := by field_simp [ne_of_gt (hp i hi)]
    linarith
  have hsum := Finset.sum_le_sum hterm
  rw [Finset.sum_sub_distrib, hpsum, hqsum, sub_self] at hsum
  exact hsum

/-- Pythagorean KL projection onto independent-site (product) models:
`KL(p ‖ r₁ ⊗ r₂) = I(X₁; X₂) + KL(p₁ ‖ r₁) + KL(p₂ ‖ r₂) ≥ I(X₁; X₂) ≥ 0`. -/
theorem multi_info_indep_floor {q₁ q₂ : ℕ} (hq₁ : 0 < q₁) (hq₂ : 0 < q₂)
    (p : Fin q₁ → Fin q₂ → ℝ) (r₁ : Fin q₁ → ℝ) (r₂ : Fin q₂ → ℝ)
    (hp : ∀ a b, 0 < p a b) (hp_sum : ∑ a : Fin q₁, ∑ b : Fin q₂, p a b = 1)
    (hr₁ : ∀ a, 0 < r₁ a) (hr₁_sum : ∑ a : Fin q₁, r₁ a = 1)
    (hr₂ : ∀ b, 0 < r₂ b) (hr₂_sum : ∑ b : Fin q₂, r₂ b = 1) :
    let p₁ : Fin q₁ → ℝ := fun a => ∑ b : Fin q₂, p a b
    let p₂ : Fin q₂ → ℝ := fun b => ∑ a : Fin q₁, p a b
    let MI : ℝ := ∑ a : Fin q₁, ∑ b : Fin q₂, p a b * Real.log (p a b / (p₁ a * p₂ b))
    let KLprod : ℝ := ∑ a : Fin q₁, ∑ b : Fin q₂, p a b * Real.log (p a b / (r₁ a * r₂ b))
    let KL1 : ℝ := ∑ a : Fin q₁, p₁ a * Real.log (p₁ a / r₁ a)
    let KL2 : ℝ := ∑ b : Fin q₂, p₂ b * Real.log (p₂ b / r₂ b)
    (KLprod = MI + KL1 + KL2) ∧ (0 ≤ MI) ∧ (MI ≤ KLprod) := by
  intro p₁ p₂ MI KLprod KL1 KL2
  have : Nonempty (Fin q₁) := ⟨⟨0, hq₁⟩⟩
  have : Nonempty (Fin q₂) := ⟨⟨0, hq₂⟩⟩
  have hp₁_pos : ∀ a : Fin q₁, 0 < p₁ a := fun a => Finset.sum_pos (fun b _ => hp a b) Finset.univ_nonempty
  have hp₂_pos : ∀ b : Fin q₂, 0 < p₂ b := fun b => Finset.sum_pos (fun a _ => hp a b) Finset.univ_nonempty
  have hp₁_sum : ∑ a : Fin q₁, p₁ a = 1 := hp_sum
  have hp₂_sum : ∑ b : Fin q₂, p₂ b = 1 := by unfold p₂; rw [Finset.sum_comm]; exact hp_sum
  have hlog_split : ∀ a b,
      Real.log (p a b / (r₁ a * r₂ b)) =
        Real.log (p a b / (p₁ a * p₂ b)) + Real.log (p₁ a / r₁ a) + Real.log (p₂ b / r₂ b) := by
    intro a b
    rw [Real.log_div (ne_of_gt (hp a b)) (ne_of_gt (mul_pos (hr₁ a) (hr₂ b))),
      Real.log_div (ne_of_gt (hp a b)) (ne_of_gt (mul_pos (hp₁_pos a) (hp₂_pos b))),
      Real.log_div (ne_of_gt (hp₁_pos a)) (ne_of_gt (hr₁ a)),
      Real.log_div (ne_of_gt (hp₂_pos b)) (ne_of_gt (hr₂ b)),
      Real.log_mul (ne_of_gt (hr₁ a)) (ne_of_gt (hr₂ b)),
      Real.log_mul (ne_of_gt (hp₁_pos a)) (ne_of_gt (hp₂_pos b))]
    ring
  have hdecomp : KLprod = MI + KL1 + KL2 := by
    unfold KLprod MI KL1 KL2
    calc ∑ a : Fin q₁, ∑ b : Fin q₂, p a b * Real.log (p a b / (r₁ a * r₂ b))
        = ∑ a : Fin q₁, ∑ b : Fin q₂,
            (p a b * Real.log (p a b / (p₁ a * p₂ b)) +
             p a b * Real.log (p₁ a / r₁ a) +
             p a b * Real.log (p₂ b / r₂ b)) :=
            Finset.sum_congr rfl (fun a _ => Finset.sum_congr rfl (fun b _ => by rw [hlog_split a b]; ring))
      _ = (∑ a : Fin q₁, ∑ b : Fin q₂, p a b * Real.log (p a b / (p₁ a * p₂ b))) +
          (∑ a : Fin q₁, (∑ b : Fin q₂, p a b) * Real.log (p₁ a / r₁ a)) +
          (∑ b : Fin q₂, (∑ a : Fin q₁, p a b) * Real.log (p₂ b / r₂ b)) := by
            simp_rw [Finset.sum_add_distrib]
            congr 1
            · congr 1
              refine Finset.sum_congr rfl (fun a _ => (Finset.sum_mul _ _ _).symm)
            · rw [Finset.sum_comm]
              refine Finset.sum_congr rfl (fun b _ => (Finset.sum_mul _ _ _).symm)
      _ = (∑ a : Fin q₁, ∑ b : Fin q₂, p a b * Real.log (p a b / (p₁ a * p₂ b))) +
          (∑ a : Fin q₁, p₁ a * Real.log (p₁ a / r₁ a)) +
          (∑ b : Fin q₂, p₂ b * Real.log (p₂ b / r₂ b)) := rfl
  have hkl1_nn : 0 ≤ KL1 := kl_nonneg_aux Finset.univ p₁ r₁ (fun a _ => hp₁_pos a) (fun a _ => hr₁ a) hp₁_sum hr₁_sum
  have hkl2_nn : 0 ≤ KL2 := kl_nonneg_aux Finset.univ p₂ r₂ (fun b _ => hp₂_pos b) (fun b _ => hr₂ b) hp₂_sum hr₂_sum
  have hmi_nn : 0 ≤ MI := by
    have hprod_sum : ∑ x : Fin q₁ × Fin q₂, p₁ x.1 * p₂ x.2 = 1 := by
      rw [Fintype.sum_prod_type]
      calc ∑ a : Fin q₁, ∑ b : Fin q₂, p₁ a * p₂ b
          = (∑ a : Fin q₁, p₁ a) * (∑ b : Fin q₂, p₂ b) := by
              rw [Finset.sum_mul]; exact Finset.sum_congr rfl (fun a _ => (Finset.mul_sum _ _ _).symm)
        _ = 1 := by rw [hp₁_sum, hp₂_sum, mul_one]
    have hp_prod_sum : ∑ x : Fin q₁ × Fin q₂, p x.1 x.2 = 1 := by
      rw [Fintype.sum_prod_type]; exact hp_sum
    have hkl := kl_nonneg_aux (Finset.univ : Finset (Fin q₁ × Fin q₂))
      (fun x => p x.1 x.2) (fun x => p₁ x.1 * p₂ x.2)
      (fun x _ => hp x.1 x.2) (fun x _ => mul_pos (hp₁_pos x.1) (hp₂_pos x.2))
      hp_prod_sum hprod_sum
    unfold MI
    rw [Fintype.sum_prod_type] at hkl
    exact hkl
  exact ⟨hdecomp, hmi_nn, by linarith⟩

/-! ## Section 4: Chow–Liu Tree-Structured KL Optimality Theorem -/

/-- Chow–Liu (1968) KL decomposition for a parent function `par` (`par i ≠ i` for `i ≠ r`; no
acyclicity is used here): `KL(p ‖ p_T) = TC(p) - ∑_{i ≠ r} I(X_i; X_{par(i)})`, and
`KL(p ‖ p_T) ≤ KL(p ‖ q_T)` for every tree model `q_T` on the same `par` (only the inequality is
proved, not an equality case). -/
theorem chow_liu_tree_optimality {L q : ℕ} (_hL : 0 < L) (_hq : 0 < q)
    (r : Fin L) (par : Fin L → Fin L) (hpar_ne : ∀ i ≠ r, par i ≠ i)
    (p : (Fin L → Fin q) → ℝ) (hp : ∀ x, 0 < p x) (hp_sum : ∑ x : Fin L → Fin q, p x = 1)
    (qr : Fin q → ℝ) (hqr : ∀ a, 0 < qr a) (hqr_sum : ∑ a : Fin q, qr a = 1)
    (qcond : Fin L → Fin q → Fin q → ℝ)
    (hqcond : ∀ i a b, 0 < qcond i a b)
    (hqcond_sum : ∀ i b, ∑ a : Fin q, qcond i a b = 1) :
    let pi : Fin L → Fin q → ℝ :=
      fun i a => ∑ x ∈ Finset.univ.filter (fun x : Fin L → Fin q => x i = a), p x
    let pij : Fin L → Fin L → Fin q → Fin q → ℝ :=
      fun i j a b => ∑ x ∈ Finset.univ.filter (fun x : Fin L → Fin q => x i = a ∧ x j = b), p x
    let pT : (Fin L → Fin q) → ℝ :=
      fun x => pi r (x r) * ∏ i ∈ Finset.univ.erase r, (pij i (par i) (x i) (x (par i)) / pi (par i) (x (par i)))
    let qT : (Fin L → Fin q) → ℝ :=
      fun x => qr (x r) * ∏ i ∈ Finset.univ.erase r, qcond i (x i) (x (par i))
    let totCorr : ℝ := ∑ x : Fin L → Fin q, p x * Real.log (p x / ∏ i : Fin L, pi i (x i))
    let edgeMI : Fin L → ℝ := fun i =>
      ∑ a : Fin q, ∑ b : Fin q, pij i (par i) a b * Real.log (pij i (par i) a b / (pi i a * pi (par i) b))
    let klPT : ℝ := ∑ x : Fin L → Fin q, p x * Real.log (p x / pT x)
    let klQT : ℝ := ∑ x : Fin L → Fin q, p x * Real.log (p x / qT x)
    -- (1) Exact Chow-Liu tree KL identity: KL(p ‖ p_T) = TotalCorrelation(p) - ∑_{i ≠ r} I(X_i; X_{par(i)})
    (klPT = totCorr - ∑ i ∈ Finset.univ.erase r, edgeMI i) ∧
    -- (2) Empirical tree conditionals dominate arbitrary conditionals q_T on the same tree
    (klPT ≤ klQT) := by
  intro pi pij pT qT totCorr edgeMI klPT klQT
  have hpi_pos : ∀ i a, 0 < pi i a := by
    intro i a
    unfold pi
    refine Finset.sum_pos (fun x _ => hp x) ?_
    exact ⟨fun _ => a, Finset.mem_filter.mpr ⟨Finset.mem_univ _, rfl⟩⟩
  have hpij_pos : ∀ i j a b, i ≠ j → 0 < pij i j a b := by
    intro i j a b hij
    unfold pij
    refine Finset.sum_pos (fun x _ => hp x) ?_
    refine ⟨fun k => if k = i then a else b, Finset.mem_filter.mpr ⟨Finset.mem_univ _, ?_, ?_⟩⟩
    · simp
    · simp [hij.symm]
  have hpi_sum : ∀ i, ∑ a : Fin q, pi i a = 1 := by
    intro i
    unfold pi
    rw [← hp_sum]
    simpa [Finset.mem_univ] using (Finset.sum_fiberwise_of_maps_to
      (s := (Finset.univ : Finset (Fin L → Fin q))) (t := (Finset.univ : Finset (Fin q)))
      (g := fun x => x i) (fun _ _ => Finset.mem_univ _) p)
  have hpij_marg : ∀ i j b, ∑ a : Fin q, pij i j a b = pi j b := by
    intro i j b
    unfold pij pi
    have hfib := Finset.sum_fiberwise_of_maps_to
      (s := Finset.univ.filter (fun x : Fin L → Fin q => x j = b))
      (t := (Finset.univ : Finset (Fin q)))
      (g := fun x => x i) (fun _ _ => Finset.mem_univ _) p
    rw [← hfib]
    refine Finset.sum_congr rfl (fun a _ => ?_)
    congr 1
    ext x
    simp [and_comm]
  have hsum_single : ∀ (i : Fin L) (g : Fin q → ℝ),
      ∑ x : Fin L → Fin q, p x * g (x i) = ∑ a : Fin q, pi i a * g a := by
    intro i g
    have hfib := Finset.sum_fiberwise_of_maps_to
      (s := (Finset.univ : Finset (Fin L → Fin q)))
      (t := (Finset.univ : Finset (Fin q)))
      (g := fun x => x i) (fun _ _ => Finset.mem_univ _) (fun x => p x * g (x i))
    rw [← hfib]
    refine Finset.sum_congr rfl (fun a _ => ?_)
    unfold pi
    rw [Finset.sum_mul]
    refine Finset.sum_congr rfl (fun x hx => ?_)
    have hxi : x i = a := (Finset.mem_filter.mp hx).2
    rw [hxi]
  have hsum_pair : ∀ (i j : Fin L) (g : Fin q → Fin q → ℝ),
      ∑ x : Fin L → Fin q, p x * g (x i) (x j) = ∑ a : Fin q, ∑ b : Fin q, pij i j a b * g a b := by
    intro i j g
    have hfib := Finset.sum_fiberwise_of_maps_to
      (s := (Finset.univ : Finset (Fin L → Fin q)))
      (t := (Finset.univ : Finset (Fin q × Fin q)))
      (g := fun x => (x i, x j)) (fun _ _ => Finset.mem_univ _) (fun x => p x * g (x i) (x j))
    rw [← hfib, Fintype.sum_prod_type]
    refine Finset.sum_congr rfl (fun a _ => Finset.sum_congr rfl (fun b _ => ?_))
    unfold pij
    rw [Finset.sum_mul]
    have hfilt : Finset.univ.filter (fun x : Fin L → Fin q => (x i, x j) = (a, b)) =
        Finset.univ.filter (fun x : Fin L → Fin q => x i = a ∧ x j = b) := by
      ext x; simp [Prod.mk.injEq]
    rw [hfilt]
    refine Finset.sum_congr rfl (fun x hx => ?_)
    obtain ⟨hxi, hxj⟩ := (Finset.mem_filter.mp hx).2
    rw [hxi, hxj]
  have hpT_pos : ∀ x, 0 < pT x := by
    intro x
    unfold pT
    refine mul_pos (hpi_pos r (x r)) (Finset.prod_pos (fun i hi => ?_))
    have hne : i ≠ par i := (hpar_ne i (Finset.ne_of_mem_erase hi)).symm
    exact div_pos (hpij_pos i (par i) (x i) (x (par i)) hne) (hpi_pos (par i) (x (par i)))
  have hqT_pos : ∀ x, 0 < qT x := by
    intro x
    unfold qT
    exact mul_pos (hqr (x r)) (Finset.prod_pos (fun i _ => hqcond i (x i) (x (par i))))
  have hprod_pi_pos : ∀ x : Fin L → Fin q, 0 < ∏ i : Fin L, pi i (x i) :=
    fun x => Finset.prod_pos (fun i _ => hpi_pos i (x i))
  have hratio_pt : ∀ x, pT x / (∏ i : Fin L, pi i (x i)) =
      ∏ i ∈ Finset.univ.erase r,
        (pij i (par i) (x i) (x (par i)) / (pi i (x i) * pi (par i) (x (par i)))) := by
    intro x
    unfold pT
    rw [← Finset.mul_prod_erase Finset.univ (fun i => pi i (x i)) (Finset.mem_univ r)]
    have hr_ne : pi r (x r) ≠ 0 := ne_of_gt (hpi_pos r (x r))
    rw [mul_div_mul_left _ _ hr_ne, ← Finset.prod_div_distrib]
    refine Finset.prod_congr rfl (fun i _ => ?_)
    rw [div_div, mul_comm (pi (par i) (x (par i))) (pi i (x i))]
  have hklPT_eq : klPT = totCorr - ∑ i ∈ Finset.univ.erase r, edgeMI i := by
    have hlog_pt : ∀ x, Real.log (p x / pT x) =
        Real.log (p x / ∏ i : Fin L, pi i (x i)) -
        ∑ i ∈ Finset.univ.erase r,
          Real.log (pij i (par i) (x i) (x (par i)) / (pi i (x i) * pi (par i) (x (par i)))) := by
      intro x
      have hprod_log : ∑ i ∈ Finset.univ.erase r,
            Real.log (pij i (par i) (x i) (x (par i)) / (pi i (x i) * pi (par i) (x (par i)))) =
          Real.log (pT x / ∏ i : Fin L, pi i (x i)) := by
        rw [hratio_pt x, Real.log_prod]
        intro i hi
        have hne : i ≠ par i := (hpar_ne i (Finset.ne_of_mem_erase hi)).symm
        exact ne_of_gt (div_pos (hpij_pos i (par i) (x i) (x (par i)) hne)
          (mul_pos (hpi_pos i (x i)) (hpi_pos (par i) (x (par i)))))
      rw [hprod_log,
        Real.log_div (ne_of_gt (hp x)) (ne_of_gt (hpT_pos x)),
        Real.log_div (ne_of_gt (hp x)) (ne_of_gt (hprod_pi_pos x)),
        Real.log_div (ne_of_gt (hpT_pos x)) (ne_of_gt (hprod_pi_pos x))]
      ring
    unfold klPT totCorr
    calc ∑ x : Fin L → Fin q, p x * Real.log (p x / pT x)
        = ∑ x : Fin L → Fin q,
            (p x * Real.log (p x / ∏ i : Fin L, pi i (x i)) -
             ∑ i ∈ Finset.univ.erase r,
               p x * Real.log (pij i (par i) (x i) (x (par i)) / (pi i (x i) * pi (par i) (x (par i))))) := by
            refine Finset.sum_congr rfl (fun x _ => ?_)
            rw [hlog_pt x, mul_sub, Finset.mul_sum]
      _ = (∑ x : Fin L → Fin q, p x * Real.log (p x / ∏ i : Fin L, pi i (x i))) -
          ∑ i ∈ Finset.univ.erase r, ∑ x : Fin L → Fin q,
            p x * Real.log (pij i (par i) (x i) (x (par i)) / (pi i (x i) * pi (par i) (x (par i)))) := by
            rw [Finset.sum_sub_distrib, Finset.sum_comm]
      _ = (∑ x : Fin L → Fin q, p x * Real.log (p x / ∏ i : Fin L, pi i (x i))) -
          ∑ i ∈ Finset.univ.erase r, edgeMI i := by
            congr 1
            refine Finset.sum_congr rfl (fun i _ => ?_)
            exact hsum_pair i (par i) (fun a b => Real.log (pij i (par i) a b / (pi i a * pi (par i) b)))
  have hkl_diff : klQT - klPT =
      (∑ a : Fin q, pi r a * Real.log (pi r a / qr a)) +
      ∑ i ∈ Finset.univ.erase r, ∑ b : Fin q, pi (par i) b *
        ∑ a : Fin q, (pij i (par i) a b / pi (par i) b) *
          Real.log ((pij i (par i) a b / pi (par i) b) / qcond i a b) := by
    have hlog_diff : ∀ x, Real.log (p x / qT x) - Real.log (p x / pT x) =
        Real.log (pi r (x r) / qr (x r)) +
        ∑ i ∈ Finset.univ.erase r,
          Real.log ((pij i (par i) (x i) (x (par i)) / pi (par i) (x (par i))) / qcond i (x i) (x (par i))) := by
      intro x
      have h1 : Real.log (p x / qT x) - Real.log (p x / pT x) = Real.log (pT x / qT x) := by
        rw [Real.log_div (ne_of_gt (hp x)) (ne_of_gt (hqT_pos x)),
          Real.log_div (ne_of_gt (hp x)) (ne_of_gt (hpT_pos x)),
          Real.log_div (ne_of_gt (hpT_pos x)) (ne_of_gt (hqT_pos x))]
        ring
      rw [h1]
      unfold pT qT
      rw [mul_div_mul_comm, Real.log_mul (ne_of_gt (div_pos (hpi_pos r (x r)) (hqr (x r))))
        (ne_of_gt (div_pos (Finset.prod_pos (fun i hi =>
          div_pos (hpij_pos i (par i) (x i) (x (par i)) (hpar_ne i (Finset.ne_of_mem_erase hi)).symm)
            (hpi_pos (par i) (x (par i)))))
          (Finset.prod_pos (fun i _ => hqcond i (x i) (x (par i)))))),
        ← Finset.prod_div_distrib, Real.log_prod]
      intro i hi
      exact ne_of_gt (div_pos
        (div_pos (hpij_pos i (par i) (x i) (x (par i)) (hpar_ne i (Finset.ne_of_mem_erase hi)).symm)
          (hpi_pos (par i) (x (par i))))
        (hqcond i (x i) (x (par i))))
    unfold klQT klPT
    calc (∑ x : Fin L → Fin q, p x * Real.log (p x / qT x)) -
         (∑ x : Fin L → Fin q, p x * Real.log (p x / pT x))
        = ∑ x : Fin L → Fin q,
            (p x * Real.log (pi r (x r) / qr (x r)) +
             ∑ i ∈ Finset.univ.erase r,
               p x * Real.log ((pij i (par i) (x i) (x (par i)) / pi (par i) (x (par i))) /
                 qcond i (x i) (x (par i)))) := by
            rw [← Finset.sum_sub_distrib]
            refine Finset.sum_congr rfl (fun x _ => ?_)
            rw [← mul_sub, hlog_diff x, mul_add, Finset.mul_sum]
      _ = (∑ x : Fin L → Fin q, p x * Real.log (pi r (x r) / qr (x r))) +
          ∑ i ∈ Finset.univ.erase r, ∑ x : Fin L → Fin q,
            p x * Real.log ((pij i (par i) (x i) (x (par i)) / pi (par i) (x (par i))) /
              qcond i (x i) (x (par i))) := by
            rw [Finset.sum_add_distrib, Finset.sum_comm]
      _ = (∑ a : Fin q, pi r a * Real.log (pi r a / qr a)) +
          ∑ i ∈ Finset.univ.erase r, ∑ b : Fin q, pi (par i) b *
            ∑ a : Fin q, (pij i (par i) a b / pi (par i) b) *
              Real.log ((pij i (par i) a b / pi (par i) b) / qcond i a b) := by
            congr 1
            · exact hsum_single r (fun a => Real.log (pi r a / qr a))
            · refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [hsum_pair i (par i) (fun a b =>
                Real.log ((pij i (par i) a b / pi (par i) b) / qcond i a b)), Finset.sum_comm]
              refine Finset.sum_congr rfl (fun b _ => ?_)
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl (fun a _ => ?_)
              have hb_ne : pi (par i) b ≠ 0 := ne_of_gt (hpi_pos (par i) b)
              field_simp [hb_ne]
  have hroot_nn : 0 ≤ ∑ a : Fin q, pi r a * Real.log (pi r a / qr a) :=
    kl_nonneg_aux Finset.univ (pi r) qr (fun a _ => hpi_pos r a) (fun a _ => hqr a) (hpi_sum r) hqr_sum
  have hedges_nn : 0 ≤ ∑ i ∈ Finset.univ.erase r, ∑ b : Fin q, pi (par i) b *
      ∑ a : Fin q, (pij i (par i) a b / pi (par i) b) *
        Real.log ((pij i (par i) a b / pi (par i) b) / qcond i a b) := by
    refine Finset.sum_nonneg (fun i hi => Finset.sum_nonneg (fun b _ => ?_))
    have hcond_sum : ∑ a : Fin q, pij i (par i) a b / pi (par i) b = 1 := by
      rw [← Finset.sum_div, hpij_marg i (par i) b, div_self (ne_of_gt (hpi_pos (par i) b))]
    have hkl_cond : 0 ≤ ∑ a : Fin q, (pij i (par i) a b / pi (par i) b) *
        Real.log ((pij i (par i) a b / pi (par i) b) / qcond i a b) :=
      kl_nonneg_aux Finset.univ (fun a => pij i (par i) a b / pi (par i) b) (fun a => qcond i a b)
        (fun a _ => div_pos (hpij_pos i (par i) a b (hpar_ne i (Finset.ne_of_mem_erase hi)).symm)
          (hpi_pos (par i) b))
        (fun a _ => hqcond i a b) hcond_sum (hqcond_sum i b)
    exact mul_nonneg (le_of_lt (hpi_pos (par i) b)) hkl_cond
  exact ⟨hklPT_eq, by linarith⟩

/-! ## Section 5: Exponential-Family Log-Partition Bregman-KL Convexity -/

/-- Exponential-family Bregman–KL identity `ln Z(θ₂) - ln Z(θ₁) - (θ₂ - θ₁) E_{θ₁}[φ] = KL(p_{θ₁} ‖ p_{θ₂})`
and the Jensen–Bregman convexity gap for the log-partition function `θ ↦ ln Z(θ)`. -/
theorem potts_logz_convexity {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (φ : ι → ℝ) (θ₁ θ₂ lam : ℝ) (hlam0 : 0 ≤ lam) (hlam1 : lam ≤ 1) :
    let Z : ℝ → ℝ := fun θ => ∑ x ∈ s, exp (θ * φ x)
    let prob : ℝ → ι → ℝ := fun θ x => exp (θ * φ x) / Z θ
    let meanΦ : ℝ → ℝ := fun θ => ∑ x ∈ s, prob θ x * φ x
    let kl : ℝ → ℝ → ℝ := fun a b => ∑ x ∈ s, prob a x * Real.log (prob a x / prob b x)
    let θm := lam * θ₁ + (1 - lam) * θ₂
    -- (1) Exact Bregman-KL identity for log-partition function
    (Real.log (Z θ₂) - Real.log (Z θ₁) - (θ₂ - θ₁) * meanΦ θ₁ = kl θ₁ θ₂ ∧ 0 ≤ kl θ₁ θ₂) ∧
    -- (2) Exact Jensen-Bregman convexity gap: λ ln Z(θ₁) + (1 - λ) ln Z(θ₂) - ln Z(θ_λ) ≥ 0
    (lam * Real.log (Z θ₁) + (1 - lam) * Real.log (Z θ₂) - Real.log (Z θm) =
      lam * kl θm θ₁ + (1 - lam) * kl θm θ₂ ∧
     Real.log (Z θm) ≤ lam * Real.log (Z θ₁) + (1 - lam) * Real.log (Z θ₂)) := by
  intro Z prob meanΦ kl θm
  have hZ_pos : ∀ θ, 0 < Z θ := fun θ => Finset.sum_pos (fun x _ => exp_pos _) hs
  have hp_pos : ∀ θ x, 0 < prob θ x := fun θ x => div_pos (exp_pos _) (hZ_pos θ)
  have hp_sum : ∀ θ, ∑ x ∈ s, prob θ x = 1 := fun θ => by
    unfold prob; rw [← Finset.sum_div, div_self (ne_of_gt (hZ_pos θ))]
  have hbreg : ∀ a b : ℝ, Real.log (Z b) - Real.log (Z a) - (b - a) * meanΦ a = kl a b := by
    intro a b
    have hlog : ∀ x, Real.log (prob a x / prob b x) = (a - b) * φ x + Real.log (Z b) - Real.log (Z a) := by
      intro x
      unfold prob
      rw [div_div_div_eq,
        Real.log_div (ne_of_gt (mul_pos (exp_pos _) (hZ_pos b)))
          (ne_of_gt (mul_pos (hZ_pos a) (exp_pos _))),
        Real.log_mul (ne_of_gt (exp_pos _)) (ne_of_gt (hZ_pos b)),
        Real.log_mul (ne_of_gt (hZ_pos a)) (ne_of_gt (exp_pos _)),
        Real.log_exp, Real.log_exp]
      ring
    unfold kl meanΦ
    symm
    calc ∑ x ∈ s, prob a x * Real.log (prob a x / prob b x)
        = ∑ x ∈ s, ((a - b) * (prob a x * φ x) + prob a x * (Real.log (Z b) - Real.log (Z a))) :=
            Finset.sum_congr rfl (fun x _ => by rw [hlog x]; ring)
      _ = (a - b) * (∑ x ∈ s, prob a x * φ x) + (∑ x ∈ s, prob a x) * (Real.log (Z b) - Real.log (Z a)) := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul]
      _ = Real.log (Z b) - Real.log (Z a) - (b - a) * (∑ x ∈ s, prob a x * φ x) := by
            rw [hp_sum a, one_mul]; ring
  have hkl_nn : ∀ a b : ℝ, 0 ≤ kl a b := fun a b =>
    kl_nonneg_aux s (prob a) (prob b) (fun x _ => hp_pos a x) (fun x _ => hp_pos b x) (hp_sum a) (hp_sum b)
  have hgap : lam * Real.log (Z θ₁) + (1 - lam) * Real.log (Z θ₂) - Real.log (Z θm) =
      lam * kl θm θ₁ + (1 - lam) * kl θm θ₂ := by
    have h1 := hbreg θm θ₁
    have h2 := hbreg θm θ₂
    have hlin : lam * (θ₁ - θm) + (1 - lam) * (θ₂ - θm) = 0 := by unfold θm; ring
    nlinarith [h1, h2, hlin]
  refine ⟨⟨hbreg θ₁ θ₂, hkl_nn θ₁ θ₂⟩, hgap, ?_⟩
  have hnn : 0 ≤ lam * kl θm θ₁ + (1 - lam) * kl θm θ₂ :=
    add_nonneg (mul_nonneg hlam0 (hkl_nn θm θ₁)) (mul_nonneg (by linarith) (hkl_nn θm θ₂))
  linarith


/-! ## Section 6: L-site pairwise models (gauge optimality and Boltzmann invariance) -/

/-- Pairwise Potts energy on `L` sites with alphabet `Fin q`: single-site fields `h i` plus
couplings `J i j` counted once for each pair `i < j`. -/
noncomputable def pottsEnergy {L q : ℕ} (h : Fin L → Fin q → ℝ)
    (J : Fin L → Fin L → Fin q → Fin q → ℝ) (x : Fin L → Fin q) : ℝ :=
  ∑ i, h i (x i) + ∑ i, ∑ j, if i < j then J i j (x i) (x j) else 0

/-- Single-site field generated by the gauge shifts `J i j a b ↦ J i j a b + f i j a + g i j b`
(`i < j`): `f i j` acts on site `i`, `g i j` on site `j`. -/
def gaugeField {L q : ℕ} (f g : Fin L → Fin L → Fin q → ℝ) (i : Fin L) (a : Fin q) : ℝ :=
  (∑ j, if i < j then f i j a else 0) + ∑ j, if j < i then g j i a else 0

/-- **Gauge invariance of the `L`-site energy.** Shifting every pair coupling by
`f i j a + g i j b` and subtracting the induced single-site field `gaugeField f g` leaves the
energy of every configuration unchanged. -/
theorem gauge_invariant_energy_L {L q : ℕ} (h : Fin L → Fin q → ℝ)
    (J : Fin L → Fin L → Fin q → Fin q → ℝ) (f g : Fin L → Fin L → Fin q → ℝ)
    (x : Fin L → Fin q) :
    pottsEnergy (fun i a => h i a - gaugeField f g i a)
        (fun i j a b => J i j a b + f i j a + g i j b) x = pottsEnergy h J x := by
  unfold pottsEnergy gaugeField
  have hJ : ∑ i, ∑ j, (if i < j then J i j (x i) (x j) + f i j (x i) + g i j (x j) else 0) =
      (∑ i, ∑ j, if i < j then J i j (x i) (x j) else 0) +
      (∑ i, ∑ j, if i < j then f i j (x i) else 0) +
      (∑ i, ∑ j, if i < j then g i j (x j) else 0) := by
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun j _ => ?_
    split_ifs <;> simp
  have hg : ∑ i, (∑ j, if j < i then g j i (x i) else 0) =
      ∑ i, ∑ j, if i < j then g i j (x j) else 0 := by
    rw [Finset.sum_comm]
  simp only [Finset.sum_sub_distrib, Finset.sum_add_distrib]
  rw [hJ, hg]
  ring

/-- Boltzmann distribution `exp(-E)/Z` of the `L`-site energy. -/
noncomputable def pottsBoltzmann {L q : ℕ} (h : Fin L → Fin q → ℝ)
    (J : Fin L → Fin L → Fin q → Fin q → ℝ) (x : Fin L → Fin q) : ℝ :=
  Real.exp (-pottsEnergy h J x) / ∑ y : Fin L → Fin q, Real.exp (-pottsEnergy h J y)

/-- **Boltzmann gauge invariance for `L` sites.** The gauge-shifted model has the same Boltzmann
distribution on every configuration. -/
theorem gauge_invariant_boltzmann_L {L q : ℕ} (h : Fin L → Fin q → ℝ)
    (J : Fin L → Fin L → Fin q → Fin q → ℝ) (f g : Fin L → Fin L → Fin q → ℝ)
    (x : Fin L → Fin q) :
    pottsBoltzmann (fun i a => h i a - gaugeField f g i a)
        (fun i j a b => J i j a b + f i j a + g i j b) x = pottsBoltzmann h J x := by
  unfold pottsBoltzmann
  simp only [gauge_invariant_energy_L]

/-- **Zero-sum gauge optimality for `L` sites.** For couplings `J i j` and arbitrary pairwise
gauge shifts `f i j a + g i j b`, the zero-sum projection of every pair block is the
blockwise Frobenius minimiser (unique by the equality case):
`∑_{i,j,a,b} J'² = ∑ J̃² + ∑ (J' - J̃)²`, hence `∑ J̃² ≤ ∑ J'²`, with equality iff `J' = J̃`
in every block. -/
theorem zero_sum_gauge_optimality_L {L q : ℕ} (hq : 0 < q)
    (J : Fin L → Fin L → Fin q → Fin q → ℝ) (f g : Fin L → Fin L → Fin q → ℝ) :
    let Jt : Fin L → Fin L → Fin q → Fin q → ℝ := fun i j => zeroSumGauge (J i j)
    let J' : Fin L → Fin L → Fin q → Fin q → ℝ := fun i j a b => J i j a b + f i j a + g i j b
    (∑ i, ∑ j, ∑ a, ∑ b, (J' i j a b) ^ 2 =
        (∑ i, ∑ j, ∑ a, ∑ b, (Jt i j a b) ^ 2) +
        (∑ i, ∑ j, ∑ a, ∑ b, (J' i j a b - Jt i j a b) ^ 2)) ∧
    (∑ i, ∑ j, ∑ a, ∑ b, (Jt i j a b) ^ 2 ≤ ∑ i, ∑ j, ∑ a, ∑ b, (J' i j a b) ^ 2) ∧
    (∑ i, ∑ j, ∑ a, ∑ b, (J' i j a b) ^ 2 = ∑ i, ∑ j, ∑ a, ∑ b, (Jt i j a b) ^ 2 ↔
        ∀ i j a b, J' i j a b = Jt i j a b) := by
  intro Jt J'
  have hblock : ∀ i j, (∑ a, ∑ b, (J' i j a b) ^ 2 =
        (∑ a, ∑ b, (Jt i j a b) ^ 2) + (∑ a, ∑ b, (J' i j a b - Jt i j a b) ^ 2)) ∧
      (∑ a, ∑ b, (J' i j a b) ^ 2 = ∑ a, ∑ b, (Jt i j a b) ^ 2 ↔
        ∀ a b, J' i j a b = Jt i j a b) := fun i j => by
    obtain ⟨-, -, h⟩ := zero_sum_gauge_optimality hq hq (J i j)
    obtain ⟨h1, -, h3⟩ := h (f i j) (g i j)
    exact ⟨h1, h3⟩
  have hpy : ∑ i, ∑ j, ∑ a, ∑ b, (J' i j a b) ^ 2 =
      (∑ i, ∑ j, ∑ a, ∑ b, (Jt i j a b) ^ 2) +
      (∑ i, ∑ j, ∑ a, ∑ b, (J' i j a b - Jt i j a b) ^ 2) := by
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun j _ => (hblock i j).1
  have hnn : ∀ i j, 0 ≤ ∑ a, ∑ b, (J' i j a b - Jt i j a b) ^ 2 := fun i j =>
    Finset.sum_nonneg fun a _ => Finset.sum_nonneg fun b _ => sq_nonneg _
  have hres_nn : 0 ≤ ∑ i, ∑ j, ∑ a, ∑ b, (J' i j a b - Jt i j a b) ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => hnn i j
  refine ⟨hpy, by linarith, ⟨fun heq => ?_, fun hall => ?_⟩⟩
  · have hres0 : ∑ i, ∑ j, ∑ a, ∑ b, (J' i j a b - Jt i j a b) ^ 2 = 0 := by linarith
    have hi := (Finset.sum_eq_zero_iff_of_nonneg fun i _ =>
      Finset.sum_nonneg fun j _ => hnn i j).mp hres0
    intro i j a b
    have hj := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => hnn i j).mp (hi i (Finset.mem_univ i))
      j (Finset.mem_univ j)
    have hblk : ∑ a, ∑ b, (J' i j a b) ^ 2 = ∑ a, ∑ b, (Jt i j a b) ^ 2 := by
      have := (hblock i j).1
      linarith
    exact (hblock i j).2.mp hblk a b
  · rw [hpy]
    have : ∑ i, ∑ j, ∑ a, ∑ b, (J' i j a b - Jt i j a b) ^ 2 = 0 :=
      Finset.sum_eq_zero fun i _ => Finset.sum_eq_zero fun j _ => Finset.sum_eq_zero fun a _ =>
        Finset.sum_eq_zero fun b _ => by rw [hall i j a b]; simp
    rw [this, add_zero]

/-! ## Section 7: Chow–Liu optimisation over rooted spanning trees -/

/-- `par` encodes a spanning tree on `Fin L` rooted at `r` as a parent function: `r` is its own
parent and iterating `par` from any node reaches `r` (so there is no cycle other than the
root's loop). Edges are `{i, par i}`, `i ≠ r`. -/
def IsRootedTree {L : ℕ} (r : Fin L) (par : Fin L → Fin L) : Prop :=
  par r = r ∧ ∀ i, ∃ n : ℕ, par^[n] i = r

lemma IsRootedTree.par_ne {L : ℕ} {r : Fin L} {par : Fin L → Fin L}
    (h : IsRootedTree r par) {i : Fin L} (hi : i ≠ r) : par i ≠ i := by
  intro hpi
  obtain ⟨n, hn⟩ := h.2 i
  have hfix : ∀ m : ℕ, par^[m] i = i := by
    intro m
    induction m with
    | zero => rfl
    | succ m ih => rw [Function.iterate_succ_apply, hpi]; exact ih
  exact hi ((hfix n).symm.trans hn)

/-- One-site marginal of `p`. -/
noncomputable def marg1 {L q : ℕ} (p : (Fin L → Fin q) → ℝ) (i : Fin L) (a : Fin q) : ℝ :=
  ∑ x ∈ Finset.univ.filter (fun x : Fin L → Fin q => x i = a), p x

/-- Two-site marginal of `p`. -/
noncomputable def marg2 {L q : ℕ} (p : (Fin L → Fin q) → ℝ) (i j : Fin L) (a b : Fin q) : ℝ :=
  ∑ x ∈ Finset.univ.filter (fun x : Fin L → Fin q => x i = a ∧ x j = b), p x

/-- Mutual information `I(X_i; X_j)` under `p`. -/
noncomputable def edgeMI {L q : ℕ} (p : (Fin L → Fin q) → ℝ) (i j : Fin L) : ℝ :=
  ∑ a : Fin q, ∑ b : Fin q,
    marg2 p i j a b * Real.log (marg2 p i j a b / (marg1 p i a * marg1 p j b))

/-- Mutual-information weight of the rooted tree `(r, par)`. -/
noncomputable def treeWeight {L q : ℕ} (p : (Fin L → Fin q) → ℝ) (r : Fin L)
    (par : Fin L → Fin L) : ℝ :=
  ∑ i ∈ Finset.univ.erase r, edgeMI p i (par i)

/-- Total correlation (multi-information) `KL(p ‖ ∏ p_i)`. -/
noncomputable def totalCorrelation {L q : ℕ} (p : (Fin L → Fin q) → ℝ) : ℝ :=
  ∑ x : Fin L → Fin q, p x * Real.log (p x / ∏ i : Fin L, marg1 p i (x i))

/-- Kullback–Leibler divergence `KL(p ‖ s)` on the finite configuration space. -/
noncomputable def klDiv {L q : ℕ} (p s : (Fin L → Fin q) → ℝ) : ℝ :=
  ∑ x : Fin L → Fin q, p x * Real.log (p x / s x)

/-- Tree-structured model on the rooted tree `(r, par)`: root marginal `qr` times conditionals
`qcond i (x i) (x (par i))`. -/
noncomputable def treeModel {L q : ℕ} (qr : Fin q → ℝ) (qcond : Fin L → Fin q → Fin q → ℝ)
    (r : Fin L) (par : Fin L → Fin L) (x : Fin L → Fin q) : ℝ :=
  qr (x r) * ∏ i ∈ Finset.univ.erase r, qcond i (x i) (x (par i))

/-- The tree-structured model whose root marginal and conditionals are those of `p`. -/
noncomputable def empiricalTree {L q : ℕ} (p : (Fin L → Fin q) → ℝ) (r : Fin L)
    (par : Fin L → Fin L) (x : Fin L → Fin q) : ℝ :=
  marg1 p r (x r) * ∏ i ∈ Finset.univ.erase r,
    (marg2 p i (par i) (x i) (x (par i)) / marg1 p (par i) (x (par i)))

/-- **Chow–Liu (1968) over rooted spanning trees, finite alphabet.** Let `p` be a strictly
positive probability on `(Fin q)^L` and `r` a root.
1. For every rooted tree `par`, `KL(p ‖ p_T) = TC(p) - W(T)` with `W(T) = ∑_{i ≠ r} I(X_i; X_{par i})`.
2. For every rooted tree and every tree-structured model `q_T` (root marginal `qr`, positive
   normalised conditionals), `KL(p ‖ p_T) ≤ KL(p ‖ q_T)`.
3. A maximum-weight rooted tree exists (finitely many parent functions).
4. Every maximum-weight rooted tree `T*` satisfies `KL(p ‖ p_{T*}) ≤ KL(p ‖ q_T)` for every
   rooted tree `T` and every tree-structured model `q_T` on it.
5. If `W(T') < W(T)` then `KL(p ‖ p_T) < KL(p ‖ p_{T'})`.
Normalisation of `q_T` (it is a probability for rooted trees) is not used and not formalized. -/
theorem chow_liu_max_weight_tree {L q : ℕ} (hL : 0 < L) (hq : 0 < q) (r : Fin L)
    (p : (Fin L → Fin q) → ℝ) (hp : ∀ x, 0 < p x) (hp_sum : ∑ x, p x = 1) :
    (∀ par, IsRootedTree r par →
      klDiv p (empiricalTree p r par) = totalCorrelation p - treeWeight p r par) ∧
    (∀ par, IsRootedTree r par → ∀ (qr : Fin q → ℝ) (qcond : Fin L → Fin q → Fin q → ℝ),
      (∀ a, 0 < qr a) → ∑ a, qr a = 1 → (∀ i a b, 0 < qcond i a b) →
      (∀ i b, ∑ a, qcond i a b = 1) →
      klDiv p (empiricalTree p r par) ≤ klDiv p (treeModel qr qcond r par)) ∧
    (∃ par, IsRootedTree r par ∧ ∀ par', IsRootedTree r par' →
      treeWeight p r par' ≤ treeWeight p r par) ∧
    (∀ par, IsRootedTree r par → (∀ par', IsRootedTree r par' →
        treeWeight p r par' ≤ treeWeight p r par) →
      ∀ par', IsRootedTree r par' → ∀ (qr : Fin q → ℝ) (qcond : Fin L → Fin q → Fin q → ℝ),
      (∀ a, 0 < qr a) → ∑ a, qr a = 1 → (∀ i a b, 0 < qcond i a b) →
      (∀ i b, ∑ a, qcond i a b = 1) →
      klDiv p (empiricalTree p r par) ≤ klDiv p (treeModel qr qcond r par')) ∧
    (∀ par par', IsRootedTree r par → IsRootedTree r par' →
      treeWeight p r par' < treeWeight p r par →
      klDiv p (empiricalTree p r par) < klDiv p (empiricalTree p r par')) := by
  classical
  have hq' : (0 : ℝ) < q := by exact_mod_cast hq
  have hdummy : ∀ par, IsRootedTree r par →
      klDiv p (empiricalTree p r par) = totalCorrelation p - treeWeight p r par := by
    intro par hpar
    have h := (chow_liu_tree_optimality hL hq r par (fun i hi => hpar.par_ne hi) p hp hp_sum
      (fun _ => 1 / (q : ℝ)) (fun _ => by positivity)
      (by simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, hq'.ne'])
      (fun _ _ _ => 1 / (q : ℝ)) (fun _ _ _ => by positivity)
      (fun _ _ => by simp [Finset.sum_const, Finset.card_univ, Fintype.card_fin, hq'.ne'])).1
    exact h
  have hmodel : ∀ par, IsRootedTree r par → ∀ (qr : Fin q → ℝ) (qcond : Fin L → Fin q → Fin q → ℝ),
      (∀ a, 0 < qr a) → ∑ a, qr a = 1 → (∀ i a b, 0 < qcond i a b) →
      (∀ i b, ∑ a, qcond i a b = 1) →
      klDiv p (empiricalTree p r par) ≤ klDiv p (treeModel qr qcond r par) := by
    intro par hpar qr qcond hqr hqs hqc hqcs
    exact (chow_liu_tree_optimality hL hq r par (fun i hi => hpar.par_ne hi) p hp hp_sum
      qr hqr hqs qcond hqc hqcs).2
  have hroot : IsRootedTree r (fun _ => r) :=
    ⟨rfl, fun i => ⟨1, rfl⟩⟩
  have hexists : ∃ par, IsRootedTree r par ∧ ∀ par', IsRootedTree r par' →
      treeWeight p r par' ≤ treeWeight p r par := by
    obtain ⟨par, hpar, hmax⟩ := Finset.exists_max_image
      (Finset.univ.filter (fun par : Fin L → Fin L => IsRootedTree r par))
      (fun par => treeWeight p r par) ⟨fun _ => r, Finset.mem_filter.mpr ⟨Finset.mem_univ _, hroot⟩⟩
    exact ⟨par, (Finset.mem_filter.mp hpar).2, fun par' h' =>
      hmax par' (Finset.mem_filter.mpr ⟨Finset.mem_univ _, h'⟩)⟩
  refine ⟨hdummy, hmodel, hexists, ?_, ?_⟩
  · intro par hpar hmax par' hpar' qr qcond hqr hqs hqc hqcs
    have h1 : klDiv p (empiricalTree p r par) ≤ klDiv p (empiricalTree p r par') := by
      rw [hdummy par hpar, hdummy par' hpar']
      linarith [hmax par' hpar']
    exact h1.trans (hmodel par' hpar' qr qcond hqr hqs hqc hqcs)
  · intro par par' hpar hpar' hlt
    rw [hdummy par hpar, hdummy par' hpar']
    linarith

end Formal.Physics.PottsGauge
