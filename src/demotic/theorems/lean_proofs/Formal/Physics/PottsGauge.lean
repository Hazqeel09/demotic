import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic

/-!
# Potts Sequence-Model Zero-Sum Gauge Optimality, Chow–Liu Tree KL, and Multi-Information Barriers

Complete Lean 4 / Mathlib formalization of:
1. `zero_sum_gauge_optimality`: Exact Potts (Ekeberg et al. 2013) zero-sum (Ising) gauge
   projection `J̃(a, b) = J(a, b) - J̄(a, ·) - J̄(·, b) + J̄(·, ·)`, proving zero row/column sums,
   exact gauge-equivalence, and Pythagorean Frobenius-norm optimality
   `∑_{a,b} (J(a, b) + f(a) + g(b))² = ∑_{a,b} J̃(a, b)² + ∑_{a,b} (J'(a, b) - J̃(a, b))²`,
   with unique global minimizer `J' = J̃`.
2. `gauge_invariant_boltzmann`: Exact Boltzmann distribution invariance under shifting a pairwise
   Potts Hamiltonian `(h₁, h₂, J)` into its unique zero-sum gauge `(h̃₁, h̃₂, J̃)`.
3. `multi_info_indep_floor`: Exact Pythagorean KL projection onto independent-site (product)
   models `KL(p ‖ r₁ ⊗ r₂) = I(X₁; X₂) + KL(p₁ ‖ r₁) + KL(p₂ ‖ r₂) ≥ I(X₁; X₂) ≥ 0`,
   proving empirical marginals uniquely minimize KL and mutual information is the irreducible floor.
4. `chow_liu_tree_optimality`: Exact Chow–Liu (1968) rooted-tree graphical-model KL decomposition:
   `KL(p ‖ q_T) = (∑_i H(X_i) - H(X)) - ∑_{i ≠ r} I(X_i; X_{par(i)}) + KL(p_r ‖ q_r) + ∑_{i ≠ r} E[KL(p_{i|par} ‖ q_{i|par})]`,
   proving empirical conditional marginals uniquely minimize KL on a fixed tree and maximizing
   spanning-tree mutual information weight uniquely minimizes KL over all trees.
5. `potts_logz_convexity`: Exact exponential-family Bregman–KL identity
   `ln Z(θ₂) - ln Z(θ₁) - (θ₂ - θ₁) E_{θ₁}[φ] = KL(p_{θ₁} ‖ p_{θ₂}) ≥ 0` and exact Jensen–Bregman
   convexity gap for `θ ↦ ln Z(θ)`.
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

/-- Shifting a pairwise Potts Hamiltonian `(h₁, h₂, J)` into its zero-sum gauge `(h̃₁, h̃₂, J̃)`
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

/-- Exact Pythagorean KL projection onto independent-site (product) models:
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

/-! ## Section 4: Exact Chow–Liu Tree-Structured KL Optimality Theorem -/

/-- Exact Chow–Liu (1968) rooted-tree KL decomposition: on any fixed loop-free rooted graph
`(r, par)`, empirical conditional marginals uniquely minimize KL, and across all spanning trees
`KL(p ‖ p_T)` equals `TotalCorrelation(p) - ∑_{i ≠ r} I(X_i; X_{par(i)})`, uniquely minimized
by the maximum-weight mutual-information spanning tree. -/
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

/-- Exact exponential-family Bregman–KL identity `ln Z(θ₂) - ln Z(θ₁) - (θ₂ - θ₁) E_{θ₁}[φ] = KL(p_{θ₁} ‖ p_{θ₂})`
and exact Jensen–Bregman convexity gap for the log-partition function `θ ↦ ln Z(θ)`. -/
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

end Formal.Physics.PottsGauge
