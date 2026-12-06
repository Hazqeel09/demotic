import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Log.NegMulLog
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset

/-!
# Finite Information-Theoretic Divergences and Inequalities

Self-contained Mathlib formalization of total variation distance, Kullback–Leibler divergence,
binary relative entropy, Gibbs' inequality, the log-sum inequality, the data processing inequality
for randomized tests, Le Cam's two-point inequality, Pinsker's inequality, and the
Bretagnolle–Huber inequality `exp(-KL) ≤ 1 - TV²` (no attainment is claimed) on finite probability spaces.
-/

open scoped BigOperators

namespace Solved.Stats

/-- A finite probability mass function on a `Fintype`. -/
structure FinPMF (α : Type*) [Fintype α] where
  prob : α → ℝ
  nonneg : ∀ x, 0 ≤ prob x
  sum_eq_one : ∑ x, prob x = 1

/-- Total variation distance between two distributions on a finite type. -/
noncomputable def finTV {α : Type*} [Fintype α] (p q : α → ℝ) : ℝ :=
  (1 / 2 : ℝ) * ∑ x, |p x - q x|

/-- Kullback–Leibler divergence `KL(p ‖ q)` on a finite type.
Since `Real.log 0 = 0` in Mathlib, terms with `p x = 0` contribute `0`. -/
noncomputable def finKL {α : Type*} [Fintype α] (p q : α → ℝ) : ℝ :=
  ∑ x, p x * Real.log (p x / q x)

/-- Binary Kullback–Leibler divergence `kl(a ‖ b)` between `Bernoulli(a)` and `Bernoulli(b)`. -/
noncomputable def binKL (a b : ℝ) : ℝ :=
  a * Real.log (a / b) + (1 - a) * Real.log ((1 - a) / (1 - b))

/-- Law of `n` independent identically distributed draws from `p`. -/
noncomputable def iidLaw {α : Type*} [Fintype α] (n : ℕ) (p : α → ℝ) : (Fin n → α) → ℝ :=
  fun xs => ∏ i, p (xs i)

/-- The `Bernoulli(p)` mass function on `Bool` (`true ↦ p`, `false ↦ 1 - p`). -/
def bernPMF (p : ℝ) : Bool → ℝ :=
  fun b => if b then p else 1 - p

lemma bernPMF_nonneg {p : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) : ∀ b, 0 ≤ bernPMF p b := by
  intro b; cases b <;> simp [bernPMF] <;> linarith

lemma bernPMF_pos {p : ℝ} (hp0 : 0 < p) (hp1 : p < 1) : ∀ b, 0 < bernPMF p b := by
  intro b; cases b <;> simp [bernPMF] <;> linarith

lemma bernPMF_sum (p : ℝ) : ∑ b : Bool, bernPMF p b = 1 := by
  simp [bernPMF]

lemma finKL_bern (a b : ℝ) : finKL (bernPMF a) (bernPMF b) = binKL a b := by
  simp [finKL, binKL, bernPMF]

lemma iidLaw_nonneg {α : Type*} [Fintype α] (n : ℕ) {p : α → ℝ} (hp : ∀ x, 0 ≤ p x) :
    ∀ xs : Fin n → α, 0 ≤ iidLaw n p xs := by
  intro xs
  exact Finset.prod_nonneg fun i _ => hp (xs i)

lemma iidLaw_pos {α : Type*} [Fintype α] (n : ℕ) {p : α → ℝ} (hp : ∀ x, 0 < p x) :
    ∀ xs : Fin n → α, 0 < iidLaw n p xs := by
  intro xs
  exact Finset.prod_pos fun i _ => hp (xs i)

lemma iidLaw_sum_eq_one {α : Type*} [Fintype α] (n : ℕ) {p : α → ℝ} (hsum : ∑ x, p x = 1) :
    ∑ xs : Fin n → α, iidLaw n p xs = 1 := by
  simp only [iidLaw]
  rw [← Fintype.prod_sum]
  simp [hsum]

/-! ### Total variation identities and Le Cam's two-point inequality -/

lemma finTV_nonneg {α : Type*} [Fintype α] (p q : α → ℝ) : 0 ≤ finTV p q := by
  unfold finTV
  positivity

lemma finTV_eq_one_sub_sum_min {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1) :
    finTV p q = 1 - ∑ x, min (p x) (q x) := by
  have hpoint : ∀ x, |p x - q x| = p x + q x - 2 * min (p x) (q x) := by
    intro x
    rcases le_total (p x) (q x) with h | h
    · rw [abs_of_nonpos (sub_nonpos.mpr h), min_eq_left h]; ring
    · rw [abs_of_nonneg (sub_nonneg.mpr h), min_eq_right h]; ring
  unfold finTV
  simp_rw [hpoint, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, hp, hq]
  ring

lemma sum_max_eq_one_add_finTV {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1) :
    ∑ x, max (p x) (q x) = 1 + finTV p q := by
  have hpoint : ∀ x, max (p x) (q x) + min (p x) (q x) = p x + q x := fun x => max_add_min _ _
  have hsum : ∑ x, max (p x) (q x) + ∑ x, min (p x) (q x) = 2 := by
    rw [← Finset.sum_add_distrib]
    simp_rw [hpoint, Finset.sum_add_distrib]
    linarith
  have htv := finTV_eq_one_sub_sum_min hp hq
  linarith

lemma finTV_le_one {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1) :
    finTV p q ≤ 1 := by
  rw [finTV_eq_one_sub_sum_min hp hq]
  have hmin : 0 ≤ ∑ x, min (p x) (q x) :=
    Finset.sum_nonneg fun x _ => le_min (hp0 x) (hq0 x)
  linarith

lemma sum_sub_le_finTV {α : Type*} [Fintype α] {p q φ : α → ℝ}
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1) :
    ∑ x, φ x * p x - ∑ x, φ x * q x ≤ finTV p q := by
  have hsub : ∑ x, φ x * p x - ∑ x, φ x * q x = ∑ x, (φ x - 1 / 2) * (p x - q x) := by
    have h0 : ∑ x, (1 / 2 : ℝ) * (p x - q x) = 0 := by
      rw [← Finset.mul_sum, Finset.sum_sub_distrib, hp, hq]; ring
    calc
      ∑ x, φ x * p x - ∑ x, φ x * q x
          = ∑ x, φ x * (p x - q x) := by
            rw [← Finset.sum_sub_distrib]; congr 1; ext x; ring
      _ = ∑ x, φ x * (p x - q x) - ∑ x, (1 / 2 : ℝ) * (p x - q x) := by rw [h0, sub_zero]
      _ = ∑ x, (φ x - 1 / 2) * (p x - q x) := by
            rw [← Finset.sum_sub_distrib]; congr 1; ext x; ring
  rw [hsub]
  unfold finTV
  rw [Finset.mul_sum]
  refine Finset.sum_le_sum fun x _ => ?_
  have habs : |φ x - 1 / 2| ≤ 1 / 2 := by
    rw [abs_le]; constructor <;> linarith [hφ0 x, hφ1 x]
  calc
    (φ x - 1 / 2) * (p x - q x)
        ≤ |(φ x - 1 / 2) * (p x - q x)| := le_abs_self _
    _ = |φ x - 1 / 2| * |p x - q x| := abs_mul _ _
    _ ≤ (1 / 2) * |p x - q x| := mul_le_mul_of_nonneg_right habs (abs_nonneg _)

/-- **Le Cam's two-point inequality** for any randomized test `φ : α → [0, 1]`. -/
theorem le_cam_two_point {α : Type*} [Fintype α] {p q φ : α → ℝ}
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1) :
    1 - finTV p q ≤ ∑ x, (1 - φ x) * p x + ∑ x, φ x * q x := by
  have h1 : ∑ x, (1 - φ x) * p x = 1 - ∑ x, φ x * p x := by
    have : ∑ x, (1 - φ x) * p x = ∑ x, p x - ∑ x, φ x * p x := by
      rw [← Finset.sum_sub_distrib]; congr 1; ext x; ring
    rw [this, hp]
  have h2 := sum_sub_le_finTV hp hq hφ0 hφ1
  linarith

/-! ### Gibbs' inequality, log-sum inequality, and KL additivity -/

/-- **Gibbs' inequality**: `KL(p ‖ q) ≥ 0` when `q > 0` on the support of `p`. -/
theorem finKL_nonneg {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (habs : ∀ x, p x ≠ 0 → 0 < q x) :
    0 ≤ finKL p q := by
  have hterm : ∀ x, p x - q x ≤ p x * Real.log (p x / q x) := by
    intro x
    by_cases hpx : p x = 0
    · simp [hpx, hq0 x]
    · have hpx_pos : 0 < p x := lt_of_le_of_ne (hp0 x) (Ne.symm hpx)
      have hqx_pos : 0 < q x := habs x hpx
      have hlog : Real.log (q x / p x) ≤ q x / p x - 1 :=
        Real.log_le_sub_one_of_pos (div_pos hqx_pos hpx_pos)
      have hinv : Real.log (p x / q x) = -Real.log (q x / p x) := by
        rw [← Real.log_inv, inv_div]
      rw [hinv]
      have hmul := mul_le_mul_of_nonneg_left hlog (le_of_lt hpx_pos)
      have hsimp : p x * (q x / p x - 1) = q x - p x := by field_simp
      linarith
  calc
    0 = ∑ x, p x - ∑ x, q x := by rw [hp, hq, sub_self]
    _ = ∑ x, (p x - q x) := (Finset.sum_sub_distrib _ _).symm
    _ ≤ ∑ x, p x * Real.log (p x / q x) := Finset.sum_le_sum fun x _ => hterm x

/-- **Log-sum inequality** on a finite index set. -/
theorem log_sum_ineq {α : Type*} [Fintype α] {u v : α → ℝ}
    (hu : ∀ x, 0 ≤ u x) (hv : ∀ x, 0 ≤ v x)
    (habs : ∀ x, u x ≠ 0 → 0 < v x)
    (hV : 0 < ∑ x, v x) :
    (∑ x, u x) * Real.log ((∑ x, u x) / (∑ x, v x)) ≤ ∑ x, u x * Real.log (u x / v x) := by
  set U := ∑ x, u x
  set V := ∑ x, v x
  by_cases hU : U = 0
  · have hu0 : ∀ x, u x = 0 := fun x =>
      le_antisymm (by
        have := Finset.single_le_sum (fun y _ => hu y) (Finset.mem_univ x)
        linarith) (hu x)
    simp [U, hU, hu0]
  · have hU_pos : 0 < U := lt_of_le_of_ne (Finset.sum_nonneg fun x _ => hu x) (Ne.symm hU)
    have hp0 : ∀ x, 0 ≤ u x / U := fun x => div_nonneg (hu x) (le_of_lt hU_pos)
    have hq0 : ∀ x, 0 ≤ v x / V := fun x => div_nonneg (hv x) (le_of_lt hV)
    have hp1 : ∑ x, u x / U = 1 := by
      rw [← Finset.sum_div, div_self (ne_of_gt hU_pos)]
    have hq1 : ∑ x, v x / V = 1 := by
      rw [← Finset.sum_div, div_self (ne_of_gt hV)]
    have habs' : ∀ x, u x / U ≠ 0 → 0 < v x / V := by
      intro x hx
      have hux : u x ≠ 0 := fun h => hx (by simp [h])
      exact div_pos (habs x hux) hV
    have hgibbs := finKL_nonneg hp0 hq0 hp1 hq1 habs'
    have hscale := mul_nonneg (le_of_lt hU_pos) hgibbs
    have hrewrite :
        U * finKL (fun x => u x / U) (fun x => v x / V)
          = ∑ x, u x * Real.log (u x / v x) - U * Real.log (U / V) := by
      unfold finKL
      rw [Finset.mul_sum]
      have hterm : ∀ x, U * ((u x / U) * Real.log ((u x / U) / (v x / V)))
          = u x * Real.log (u x / v x) - u x * Real.log (U / V) := by
        intro x
        by_cases hux : u x = 0
        · simp [hux]
        · have hux_pos : 0 < u x := lt_of_le_of_ne (hu x) (Ne.symm hux)
          have hvx_pos : 0 < v x := habs x hux
          have h1 : (u x / U) / (v x / V) = (u x / v x) / (U / V) := by field_simp
          rw [h1, Real.log_div (ne_of_gt (div_pos hux_pos hvx_pos))
            (ne_of_gt (div_pos hU_pos hV))]
          field_simp
      simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.sum_mul]; rfl
    linarith

/-- **Data processing inequality** for binary events / randomized tests `φ : α → [0, 1]`. -/
theorem binKL_le_finKL {α : Type*} [Fintype α] {p q φ : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (habs : ∀ x, p x ≠ 0 → 0 < q x)
    (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1)
    (hb0 : 0 < ∑ x, φ x * q x) (hb1 : ∑ x, φ x * q x < 1) :
    binKL (∑ x, φ x * p x) (∑ x, φ x * q x) ≤ finKL p q := by
  have h1 := log_sum_ineq
    (u := fun x => φ x * p x) (v := fun x => φ x * q x)
    (fun x => mul_nonneg (hφ0 x) (hp0 x))
    (fun x => mul_nonneg (hφ0 x) (hq0 x))
    (fun x hx => by
      have hφpos : 0 < φ x := lt_of_le_of_ne (hφ0 x) (fun h => hx (by simp [← h]))
      have hpne : p x ≠ 0 := fun h => hx (by simp [h])
      exact mul_pos hφpos (habs x hpne))
    hb0
  have hcomp_p : ∑ x, (1 - φ x) * p x = 1 - ∑ x, φ x * p x := by
    have : ∑ x, (1 - φ x) * p x = ∑ x, p x - ∑ x, φ x * p x := by
      rw [← Finset.sum_sub_distrib]; congr 1; ext x; ring
    rw [this, hp]
  have hcomp_q : ∑ x, (1 - φ x) * q x = 1 - ∑ x, φ x * q x := by
    have : ∑ x, (1 - φ x) * q x = ∑ x, q x - ∑ x, φ x * q x := by
      rw [← Finset.sum_sub_distrib]; congr 1; ext x; ring
    rw [this, hq]
  have h2 := log_sum_ineq
    (u := fun x => (1 - φ x) * p x) (v := fun x => (1 - φ x) * q x)
    (fun x => mul_nonneg (sub_nonneg.mpr (hφ1 x)) (hp0 x))
    (fun x => mul_nonneg (sub_nonneg.mpr (hφ1 x)) (hq0 x))
    (fun x hx => by
      have hpos : 0 < 1 - φ x := lt_of_le_of_ne (sub_nonneg.mpr (hφ1 x)) (fun h => hx (by simp [← h]))
      have hpne : p x ≠ 0 := fun h => hx (by simp [h])
      exact mul_pos hpos (habs x hpne))
    (by linarith)
  have hsum :
      ∑ x, (φ x * p x) * Real.log ((φ x * p x) / (φ x * q x))
        + ∑ x, ((1 - φ x) * p x) * Real.log (((1 - φ x) * p x) / ((1 - φ x) * q x))
      = finKL p q := by
    rw [← Finset.sum_add_distrib]
    unfold finKL
    refine Finset.sum_congr rfl fun x _ => ?_
    by_cases hφ : φ x = 0
    · simp [hφ]
    · by_cases hφ' : φ x = 1
      · simp [hφ']
      · have h1m : 1 - φ x ≠ 0 := sub_ne_zero.mpr (Ne.symm hφ')
        rw [mul_div_mul_left _ _ hφ, mul_div_mul_left _ _ h1m]
        ring
  unfold binKL
  rw [← hcomp_p, ← hcomp_q]
  linarith

/-- Additivity of `finKL` on product distributions. -/
theorem finKL_prod {α β : Type*} [Fintype α] [Fintype β]
    {p₁ q₁ : α → ℝ} {p₂ q₂ : β → ℝ}
    (hp₁ : ∑ x, p₁ x = 1) (hp₂ : ∑ y, p₂ y = 1)
    (hp₁0 : ∀ x, 0 ≤ p₁ x) (hp₂0 : ∀ y, 0 ≤ p₂ y)
    (hq₁ : ∀ x, p₁ x ≠ 0 → 0 < q₁ x) (hq₂ : ∀ y, p₂ y ≠ 0 → 0 < q₂ y) :
    finKL (fun xy : α × β => p₁ xy.1 * p₂ xy.2) (fun xy : α × β => q₁ xy.1 * q₂ xy.2)
      = finKL p₁ q₁ + finKL p₂ q₂ := by
  unfold finKL
  rw [Fintype.sum_prod_type]
  have hterm : ∀ x y,
      (p₁ x * p₂ y) * Real.log ((p₁ x * p₂ y) / (q₁ x * q₂ y))
        = (p₁ x * Real.log (p₁ x / q₁ x)) * p₂ y + p₁ x * (p₂ y * Real.log (p₂ y / q₂ y)) := by
    intro x y
    by_cases hx : p₁ x = 0
    · simp [hx]
    · by_cases hy : p₂ y = 0
      · simp [hy]
      · have hx' : 0 < p₁ x / q₁ x :=
          div_pos (lt_of_le_of_ne (hp₁0 x) (Ne.symm hx)) (hq₁ x hx)
        have hy' : 0 < p₂ y / q₂ y :=
          div_pos (lt_of_le_of_ne (hp₂0 y) (Ne.symm hy)) (hq₂ y hy)
        rw [mul_div_mul_comm, Real.log_mul (ne_of_gt hx') (ne_of_gt hy')]
        ring
  simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hp₂, hp₁,
    mul_one, one_mul]

/-- Tensorization: `KL(p^{\otimes n} ‖ q^{\otimes n}) = n · KL(p ‖ q)`. -/
theorem finKL_iid {α : Type*} [Fintype α] (n : ℕ) {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hp : ∑ x, p x = 1)
    (hq : ∀ x, p x ≠ 0 → 0 < q x) :
    finKL (iidLaw n p) (iidLaw n q) = (n : ℝ) * finKL p q := by
  induction n with
  | zero =>
    unfold finKL iidLaw
    simp
  | succ k ih =>
    let e : (Fin (k + 1) → α) ≃ α × (Fin k → α) :=
      { toFun := fun f => (f 0, fun i => f i.succ)
        invFun := fun xy => Fin.cons xy.1 xy.2
        left_inv := fun f => by
          ext i
          refine Fin.cases ?_ ?_ i <;> simp
        right_inv := fun ⟨a, g⟩ => by simp }
    have hrew : finKL (iidLaw (k + 1) p) (iidLaw (k + 1) q)
        = finKL (fun xy : α × (Fin k → α) => p xy.1 * iidLaw k p xy.2)
                (fun xy : α × (Fin k → α) => q xy.1 * iidLaw k q xy.2) := by
      unfold finKL
      rw [← Equiv.sum_comp e.symm]
      refine Finset.sum_congr rfl fun ⟨a, g⟩ _ => ?_
      simp [e, iidLaw, Fin.prod_univ_succ]
    rw [hrew, finKL_prod hp (iidLaw_sum_eq_one k hp) hp0 (iidLaw_nonneg k hp0) hq]
    · rw [ih]; push_cast; ring
    · intro g hg
      exact Finset.prod_pos fun i _ => hq (g i) fun h0 =>
        hg (by unfold iidLaw; exact Finset.prod_eq_zero (Finset.mem_univ i) h0)

/-! ### Pinsker's inequality (binary and general finite) -/

/-- **Binary Pinsker's inequality**: `2 (a - b)^2 ≤ kl(a ‖ b)` for `a ∈ [0, 1]` and `b ∈ (0, 1)`. -/
theorem two_mul_sq_le_binKL {a b : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (hb0 : 0 < b) (hb1 : b < 1) :
    2 * (a - b) ^ 2 ≤ binKL a b := by
  let g : ℝ → ℝ := fun x => binKL x b - 2 * (x - b) ^ 2
  let g' : ℝ → ℝ := fun x => Real.log (x / b) - Real.log ((1 - x) / (1 - b)) - 4 * (x - b)
  have hgb : g b = 0 := by simp [g, binKL]
  have hg'b : g' b = 0 := by
    simp [g', div_self (ne_of_gt hb0), div_self (ne_of_gt (sub_pos.mpr hb1))]
  have hderiv_log1 : ∀ x, 0 < x → HasDerivAt (fun t => Real.log (t / b)) (1 / x) x := by
    intro x hx0
    have hd : HasDerivAt (fun t : ℝ => t / b) (1 / b) x := (hasDerivAt_id' x).div_const b
    have hlog := hd.log (ne_of_gt (div_pos hx0 hb0))
    convert hlog using 1
    field_simp
  have hderiv_log2 : ∀ x, x < 1 →
      HasDerivAt (fun t => Real.log ((1 - t) / (1 - b))) (-1 / (1 - x)) x := by
    intro x hx1
    have hx1' : 0 < 1 - x := sub_pos.mpr hx1
    have hb1' : 0 < 1 - b := sub_pos.mpr hb1
    have h1mt : HasDerivAt (fun t : ℝ => 1 - t) (-1) x := by
      simpa using (hasDerivAt_const x (1 : ℝ)).fun_sub (hasDerivAt_id' x)
    have hlog := (h1mt.div_const (1 - b)).log (ne_of_gt (div_pos hx1' hb1'))
    convert hlog using 1
    field_simp
  have hderiv_g : ∀ x ∈ Set.Ioo (0 : ℝ) 1, HasDerivAt g (g' x) x := by
    intro x ⟨hx0, hx1⟩
    have hx1' : 0 < 1 - x := sub_pos.mpr hx1
    have h1 : HasDerivAt (fun t : ℝ => t * Real.log (t / b)) (Real.log (x / b) + 1) x := by
      have := (hasDerivAt_id' x).fun_mul (hderiv_log1 x hx0)
      convert this using 1
      field_simp
    have h2 : HasDerivAt (fun t : ℝ => (1 - t) * Real.log ((1 - t) / (1 - b)))
        (-Real.log ((1 - x) / (1 - b)) - 1) x := by
      have h1mt : HasDerivAt (fun t : ℝ => 1 - t) (-1) x := by
        simpa using (hasDerivAt_const x (1 : ℝ)).fun_sub (hasDerivAt_id' x)
      have := h1mt.fun_mul (hderiv_log2 x hx1)
      convert this using 1
      field_simp
      ring
    have h3 : HasDerivAt (fun t : ℝ => 2 * (t - b) ^ 2) (4 * (x - b)) x := by
      have hsub : HasDerivAt (fun t : ℝ => t - b) 1 x := (hasDerivAt_id' x).sub_const b
      have hsq : HasDerivAt (fun t : ℝ => (t - b) ^ 2) (2 * (x - b)) x := by
        simpa using hsub.fun_pow 2
      have := hsq.const_mul 2
      convert this using 1
      ring
    have hcomb := (h1.fun_add h2).fun_sub h3
    convert hcomb using 1
    · ext t; rfl
    · dsimp only [g']; ring
  have hderiv_g' : ∀ x ∈ Set.Ioo (0 : ℝ) 1,
      HasDerivAt g' (1 / x - (-1 / (1 - x)) - 4) x := by
    intro x ⟨hx0, hx1⟩
    have d3 : HasDerivAt (fun t : ℝ => 4 * (t - b)) 4 x := by
      have := ((hasDerivAt_id' x).sub_const b).const_mul 4
      convert this using 1
      ring
    exact ((hderiv_log1 x hx0).fun_sub (hderiv_log2 x hx1)).fun_sub d3
  have hg'_mono : MonotoneOn g' (Set.Ioo (0 : ℝ) 1) := by
    apply monotoneOn_of_deriv_nonneg (convex_Ioo 0 1)
    · intro x hx
      exact (hderiv_g' x hx).continuousAt.continuousWithinAt
    · intro x hx
      rw [interior_Ioo] at hx
      exact (hderiv_g' x hx).differentiableAt.differentiableWithinAt
    · intro x hx
      rw [interior_Ioo] at hx
      rw [(hderiv_g' x hx).deriv]
      have hx0 : 0 < x := hx.1
      have hx1 : 0 < 1 - x := sub_pos.mpr hx.2
      have hident : 1 / x - (-1 / (1 - x)) - 4 = (1 - 2 * x) ^ 2 / (x * (1 - x)) := by
        field_simp; ring
      rw [hident]
      positivity
  have hge_Ioo : ∀ x ∈ Set.Ioo (0 : ℝ) 1, 0 ≤ g x := by
    intro x hx
    rcases le_total b x with hbx | hxb
    · have hmono : MonotoneOn g (Set.Icc b x) := by
        apply monotoneOn_of_deriv_nonneg (convex_Icc b x)
        · intro t ht
          exact (hderiv_g t ⟨lt_of_lt_of_le hb0 ht.1, lt_of_le_of_lt ht.2 hx.2⟩).continuousAt.continuousWithinAt
        · intro t ht
          rw [interior_Icc] at ht
          exact (hderiv_g t ⟨lt_trans hb0 ht.1, lt_trans ht.2 hx.2⟩).differentiableAt.differentiableWithinAt
        · intro t ht
          rw [interior_Icc] at ht
          have htI : t ∈ Set.Ioo (0 : ℝ) 1 := ⟨lt_trans hb0 ht.1, lt_trans ht.2 hx.2⟩
          rw [(hderiv_g t htI).deriv, ← hg'b]
          exact hg'_mono ⟨hb0, hb1⟩ htI (le_of_lt ht.1)
      have := hmono (Set.left_mem_Icc.mpr hbx) (Set.right_mem_Icc.mpr hbx) hbx
      linarith
    · have hanti : AntitoneOn g (Set.Icc x b) := by
        apply antitoneOn_of_deriv_nonpos (convex_Icc x b)
        · intro t ht
          exact (hderiv_g t ⟨lt_of_lt_of_le hx.1 ht.1, lt_of_le_of_lt ht.2 hb1⟩).continuousAt.continuousWithinAt
        · intro t ht
          rw [interior_Icc] at ht
          exact (hderiv_g t ⟨lt_trans hx.1 ht.1, lt_trans ht.2 hb1⟩).differentiableAt.differentiableWithinAt
        · intro t ht
          rw [interior_Icc] at ht
          have htI : t ∈ Set.Ioo (0 : ℝ) 1 := ⟨lt_trans hx.1 ht.1, lt_trans ht.2 hb1⟩
          rw [(hderiv_g t htI).deriv, ← hg'b]
          exact hg'_mono htI ⟨hb0, hb1⟩ (le_of_lt ht.2)
      have := hanti (Set.left_mem_Icc.mpr hxb) (Set.right_mem_Icc.mpr hxb) hxb
      linarith
  rcases eq_or_lt_of_le ha0 with rfl | ha0'
  · have hcont : ContinuousOn g (Set.Icc (0 : ℝ) b) := by
      have h1 : ContinuousOn (fun t : ℝ => t * Real.log (t / b)) (Set.Icc 0 b) := by
        have hcomp : (fun t : ℝ => t * Real.log (t / b))
            = fun t => t * Real.log t - t * Real.log b := by
          ext t
          by_cases ht : t = 0
          · simp [ht]
          · rw [Real.log_div ht (ne_of_gt hb0)]; ring
        rw [hcomp]
        exact (Real.continuous_mul_log.sub (continuous_id.mul continuous_const)).continuousOn
      have h2 : ContinuousOn (fun t : ℝ => (1 - t) * Real.log ((1 - t) / (1 - b))) (Set.Icc 0 b) := by
        intro t ht
        have h1mt : 0 < 1 - t := by linarith [ht.2, hb1]
        have h1mb : 0 < 1 - b := sub_pos.mpr hb1
        exact ((continuousAt_const.sub continuousAt_id).mul
          (((continuousAt_const.sub continuousAt_id).div_const (1 - b)).log
            (ne_of_gt (div_pos h1mt h1mb)))).continuousWithinAt
      have h3 : ContinuousOn (fun t : ℝ => 2 * (t - b) ^ 2) (Set.Icc 0 b) :=
        (continuous_const.mul ((continuous_id.sub continuous_const).pow 2)).continuousOn
      exact (h1.add h2).sub h3
    have hcl : (0 : ℝ) ∈ closure (Set.Ioo (0 : ℝ) b) := by
      rw [closure_Ioo (ne_of_lt hb0)]; exact Set.left_mem_Icc.mpr (le_of_lt hb0)
    have hne : (nhdsWithin (0 : ℝ) (Set.Ioo 0 b)).NeBot := mem_closure_iff_nhdsWithin_neBot.mp hcl
    have hge_sub : ∀ x ∈ Set.Ioo (0 : ℝ) b, 0 ≤ g x := fun x hx =>
      hge_Ioo x ⟨hx.1, lt_trans hx.2 hb1⟩
    have h0 : 0 ≤ g 0 := ge_of_tendsto
      ((hcont.continuousWithinAt (Set.left_mem_Icc.mpr (le_of_lt hb0))).mono Set.Ioo_subset_Icc_self)
      (Filter.eventually_of_mem self_mem_nhdsWithin hge_sub)
    dsimp only [g] at h0; linarith
  · rcases eq_or_lt_of_le ha1 with rfl | ha1'
    · have hcont : ContinuousOn g (Set.Icc b 1) := by
        have h1 : ContinuousOn (fun t : ℝ => t * Real.log (t / b)) (Set.Icc b 1) := by
          intro t ht
          have ht0 : 0 < t := lt_of_lt_of_le hb0 ht.1
          exact (continuousAt_id.mul ((continuousAt_id.div_const b).log
            (ne_of_gt (div_pos ht0 hb0)))).continuousWithinAt
        have h2 : ContinuousOn (fun t : ℝ => (1 - t) * Real.log ((1 - t) / (1 - b))) (Set.Icc b 1) := by
          have hcomp : (fun t : ℝ => (1 - t) * Real.log ((1 - t) / (1 - b)))
              = fun t => (1 - t) * Real.log (1 - t) - (1 - t) * Real.log (1 - b) := by
            ext t
            by_cases ht : 1 - t = 0
            · simp [ht]
            · rw [Real.log_div ht (ne_of_gt (sub_pos.mpr hb1))]; ring
          rw [hcomp]
          exact ((Real.continuous_mul_log.comp (continuous_const.sub continuous_id)).sub
            ((continuous_const.sub continuous_id).mul continuous_const)).continuousOn
        have h3 : ContinuousOn (fun t : ℝ => 2 * (t - b) ^ 2) (Set.Icc b 1) :=
          (continuous_const.mul ((continuous_id.sub continuous_const).pow 2)).continuousOn
        exact (h1.add h2).sub h3
      have hcl : (1 : ℝ) ∈ closure (Set.Ioo b 1) := by
        rw [closure_Ioo (ne_of_lt hb1)]; exact Set.right_mem_Icc.mpr (le_of_lt hb1)
      have hne : (nhdsWithin (1 : ℝ) (Set.Ioo b 1)).NeBot := mem_closure_iff_nhdsWithin_neBot.mp hcl
      have hge_sub : ∀ x ∈ Set.Ioo b 1, 0 ≤ g x := fun x hx =>
        hge_Ioo x ⟨lt_trans hb0 hx.1, hx.2⟩
      have h1 : 0 ≤ g 1 := ge_of_tendsto
        ((hcont.continuousWithinAt (Set.right_mem_Icc.mpr (le_of_lt hb1))).mono Set.Ioo_subset_Icc_self)
        (Filter.eventually_of_mem self_mem_nhdsWithin hge_sub)
      dsimp only [g] at h1; linarith
    · have h := hge_Ioo a ⟨ha0', ha1'⟩
      dsimp only [g] at h; linarith

/-- **Finite Pinsker's inequality**: `2 · TV(p, q)^2 ≤ KL(p ‖ q)`. -/
theorem two_mul_finTV_sq_le_finKL {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (habs : ∀ x, p x ≠ 0 → 0 < q x) :
    2 * (finTV p q) ^ 2 ≤ finKL p q := by
  classical
  let φ : α → ℝ := fun x => if q x ≤ p x then 1 else 0
  have hφ0 : ∀ x, 0 ≤ φ x := fun x => by dsimp [φ]; split_ifs <;> norm_num
  have hφ1 : ∀ x, φ x ≤ 1 := fun x => by dsimp [φ]; split_ifs <;> norm_num
  set a := ∑ x, φ x * p x
  set b := ∑ x, φ x * q x
  have hdiff : a - b = finTV p q := by
    have hpos : a - b = ∑ x, max (p x - q x) 0 := by
      simp only [a, b, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun x _ => ?_
      dsimp [φ]
      split_ifs with h
      · rw [max_eq_left (sub_nonneg.mpr h)]; ring
      · rw [max_eq_right (le_of_lt (sub_neg.mpr (lt_of_not_ge h)))]; ring
    have hpoint : ∀ x, max (p x - q x) 0 = (|p x - q x| + (p x - q x)) / 2 := by
      intro x
      rcases le_total (q x) (p x) with h | h
      · rw [max_eq_left (sub_nonneg.mpr h), abs_of_nonneg (sub_nonneg.mpr h)]; ring
      · rw [max_eq_right (sub_nonpos.mpr h), abs_of_nonpos (sub_nonpos.mpr h)]; ring
    rw [hpos]
    simp_rw [hpoint, ← Finset.sum_div, Finset.sum_add_distrib, Finset.sum_sub_distrib, hp, hq]
    unfold finTV; ring
  have ha0 : 0 ≤ a := Finset.sum_nonneg fun x _ => mul_nonneg (hφ0 x) (hp0 x)
  have ha1 : a ≤ 1 := by
    calc a ≤ ∑ x, p x := Finset.sum_le_sum fun x _ => by
            nlinarith [hφ1 x, hp0 x]
      _ = 1 := hp
  have hb0 : 0 ≤ b := Finset.sum_nonneg fun x _ => mul_nonneg (hφ0 x) (hq0 x)
  have hb1 : b ≤ 1 := by
    calc b ≤ ∑ x, q x := Finset.sum_le_sum fun x _ => by
            nlinarith [hφ1 x, hq0 x]
      _ = 1 := hq
  by_cases hbe0 : b = 0
  · have ha_zero : a = 0 := by
      apply le_antisymm _ ha0
      refine Finset.sum_nonpos fun x _ => ?_
      dsimp [φ]
      split_ifs with h
      · have hqx0 : q x = 0 := by
          have := Finset.single_le_sum (fun y _ => mul_nonneg (hφ0 y) (hq0 y)) (Finset.mem_univ x)
          simp only [φ, h, ↓reduceIte, one_mul] at this
          linarith [hq0 x]
        have hpx0 : p x = 0 := by
          by_contra hne
          linarith [habs x hne]
        simp [hpx0]
      · simp
    have htv0 : finTV p q = 0 := by linarith
    rw [htv0]
    simpa using finKL_nonneg hp0 hq0 hp hq habs
  · by_cases hbe1 : b = 1
    · have htv0 : finTV p q = 0 := le_antisymm (by linarith) (finTV_nonneg p q)
      rw [htv0]
      simpa using finKL_nonneg hp0 hq0 hp hq habs
    · have hbp : 0 < b := lt_of_le_of_ne hb0 (Ne.symm hbe0)
      have hbl : b < 1 := lt_of_le_of_ne hb1 hbe1
      calc
        2 * (finTV p q) ^ 2 = 2 * (a - b) ^ 2 := by rw [hdiff]
        _ ≤ binKL a b := two_mul_sq_le_binKL ha0 ha1 hbp hbl
        _ ≤ finKL p q := binKL_le_finKL hp0 hq0 hp hq habs hφ0 hφ1 hbp hbl

/-! ### Bretagnolle–Huber / Bhattacharyya inequality -/

/-- **Bretagnolle–Huber inequality**: `exp(-KL(p ‖ q)) ≤ 1 - TV(p, q)^2`. -/
theorem exp_neg_finKL_le_one_sub_finTV_sq {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (habs : ∀ x, p x ≠ 0 → 0 < q x) :
    Real.exp (-finKL p q) ≤ 1 - (finTV p q) ^ 2 := by
  set S := ∑ x, Real.sqrt (p x * q x)
  have hS_pos : 0 < S := by
    have hex : ∃ x, 0 < p x := by
      by_contra hall
      push Not at hall
      have h0 : ∑ x, p x ≤ 0 := Finset.sum_nonpos fun x _ => hall x
      linarith
    rcases hex with ⟨x₀, hx₀⟩
    have hqpos : 0 < q x₀ := habs x₀ (ne_of_gt hx₀)
    have hterm : 0 < Real.sqrt (p x₀ * q x₀) := Real.sqrt_pos.mpr (mul_pos hx₀ hqpos)
    have hle : Real.sqrt (p x₀ * q x₀) ≤ ∑ x, Real.sqrt (p x * q x) :=
      Finset.single_le_sum (f := fun x => Real.sqrt (p x * q x))
        (fun x _ => Real.sqrt_nonneg _) (Finset.mem_univ x₀)
    exact lt_of_lt_of_le hterm hle
  have hgibbs_r : 0 ≤ finKL p (fun x => Real.sqrt (p x * q x) / S) := by
    apply finKL_nonneg hp0 (fun x => div_nonneg (Real.sqrt_nonneg _) (le_of_lt hS_pos)) hp
    · rw [← Finset.sum_div, div_self (ne_of_gt hS_pos)]
    · intro x hpx
      exact div_pos (Real.sqrt_pos.mpr (mul_pos (lt_of_le_of_ne (hp0 x) (Ne.symm hpx)) (habs x hpx)))
        hS_pos
  have hkl_r : finKL p (fun x => Real.sqrt (p x * q x) / S) = (1 / 2) * finKL p q + Real.log S := by
    unfold finKL
    have hterm : ∀ x, p x * Real.log (p x / (Real.sqrt (p x * q x) / S))
        = (1 / 2) * (p x * Real.log (p x / q x)) + p x * Real.log S := by
      intro x
      by_cases hpx : p x = 0
      · simp [hpx]
      · have hpx_pos : 0 < p x := lt_of_le_of_ne (hp0 x) (Ne.symm hpx)
        have hqx_pos : 0 < q x := habs x hpx
        have hsq : Real.sqrt (p x * q x) = Real.sqrt (p x) * Real.sqrt (q x) :=
          Real.sqrt_mul (le_of_lt hpx_pos) (q x)
        have hfrac : p x / (Real.sqrt (p x * q x) / S) = Real.sqrt (p x / q x) * S := by
          rw [hsq, Real.sqrt_div (le_of_lt hpx_pos)]
          have hsp : Real.sqrt (p x) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hpx_pos)
          have hsq' : Real.sqrt (q x) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr hqx_pos)
          have hS' : S ≠ 0 := ne_of_gt hS_pos
          field_simp [hsp, hsq', hS']
          linarith [Real.mul_self_sqrt (le_of_lt hpx_pos)]
        rw [hfrac, Real.log_mul (ne_of_gt (Real.sqrt_pos.mpr (div_pos hpx_pos hqx_pos))) (ne_of_gt hS_pos),
          Real.log_sqrt (le_of_lt (div_pos hpx_pos hqx_pos))]
        ring
    simp_rw [hterm, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul, hp, one_mul]
  have hlogS : -(1 / 2) * finKL p q ≤ Real.log S := by linarith
  have hexp_le_Ssq : Real.exp (-finKL p q) ≤ S ^ 2 := by
    have h1 := Real.exp_le_exp.mpr hlogS
    rw [Real.exp_log hS_pos] at h1
    have h2 : Real.exp (-finKL p q) = (Real.exp (-(1 / 2) * finKL p q)) ^ 2 := by
      rw [sq, ← Real.exp_add]; congr 1; ring
    rw [h2]
    exact pow_le_pow_left₀ (le_of_lt (Real.exp_pos _)) h1 2
  have hSsq_le : S ^ 2 ≤ 1 - (finTV p q) ^ 2 := by
    have hmin_max : ∀ x, Real.sqrt (p x * q x) = Real.sqrt (min (p x) (q x)) * Real.sqrt (max (p x) (q x)) := by
      intro x
      have hprod : p x * q x = min (p x) (q x) * max (p x) (q x) := by
        rcases le_total (p x) (q x) with h | h
        · rw [min_eq_left h, max_eq_right h]
        · rw [min_eq_right h, max_eq_left h, mul_comm]
      rw [hprod, Real.sqrt_mul (le_min (hp0 x) (hq0 x))]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq Finset.univ
      (fun x => Real.sqrt (min (p x) (q x)))
      (fun x => Real.sqrt (max (p x) (q x)))
    have hS_eq : S = ∑ x, Real.sqrt (min (p x) (q x)) * Real.sqrt (max (p x) (q x)) := by
      exact Finset.sum_congr rfl fun x _ => hmin_max x
    have hsq1 : ∑ x, Real.sqrt (min (p x) (q x)) ^ 2 = ∑ x, min (p x) (q x) :=
      Finset.sum_congr rfl fun x _ => Real.sq_sqrt (le_min (hp0 x) (hq0 x))
    have hsq2 : ∑ x, Real.sqrt (max (p x) (q x)) ^ 2 = ∑ x, max (p x) (q x) :=
      Finset.sum_congr rfl fun x _ => Real.sq_sqrt (le_max_of_le_left (hp0 x))
    rw [← hS_eq, hsq1, hsq2] at hcs
    have hmin_eq : ∑ x, min (p x) (q x) = 1 - finTV p q := by
      linarith [finTV_eq_one_sub_sum_min hp hq]
    have hmax_eq : ∑ x, max (p x) (q x) = 1 + finTV p q := sum_max_eq_one_add_finTV hp hq
    rw [hmin_eq, hmax_eq] at hcs
    nlinarith
  exact le_trans hexp_le_Ssq hSsq_le

/-- Logarithmic form of Bretagnolle–Huber: `-log(1 - TV(p, q)^2) ≤ KL(p ‖ q)` when `TV < 1`. -/
theorem neg_log_one_sub_finTV_sq_le_finKL {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (habs : ∀ x, p x ≠ 0 → 0 < q x)
    (htv : finTV p q < 1) :
    -Real.log (1 - (finTV p q) ^ 2) ≤ finKL p q := by
  have hpos : 0 < 1 - (finTV p q) ^ 2 := by
    have hnn := finTV_nonneg p q
    nlinarith
  have h := exp_neg_finKL_le_one_sub_finTV_sq hp0 hq0 hp hq habs
  have hlog := Real.log_le_log (Real.exp_pos _) h
  rw [Real.log_exp] at hlog
  linarith

end Solved.Stats
