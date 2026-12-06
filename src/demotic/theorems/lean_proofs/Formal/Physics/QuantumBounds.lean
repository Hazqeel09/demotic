import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Schrodinger-Robertson Uncertainty, Fuchs-van de Graaf, Heisenberg Limit, and No-Cloning

Kernel-checked Lean 4.34.1 / Mathlib theorems for the complex Schrodinger-Robertson
uncertainty inequality, exact two-sided Fuchs-van de Graaf fidelity-TV bounds,
Heisenberg 1/N vs. Standard Quantum Limit 1/sqrt(N) metrology scaling,
Wootters-Zurek No-Cloning inner-product obstruction, and depolarizing contraction.
-/

namespace Formal.Physics.QuantumBounds

open scoped BigOperators

/-- Theorem 1 (Complex Schrodinger-Robertson Uncertainty Relation):
For complex state-operator vectors `u = a + i b`, `v = c + i d` (`a, b, c, d : ι → ℝ`),
the covariance part `α = ∑ (a_i c_i + b_i d_i)` and commutator part
`β = ∑ (a_i d_i - b_i c_i)` satisfy the exact complex Cauchy-Schwarz /
Schrodinger-Robertson bound `α^2 + β^2 ≤ (∑ (a_i^2 + b_i^2)) * (∑ (c_i^2 + d_i^2))`. -/
theorem schrodinger_robertson {ι : Type*} [Fintype ι] (a b c d : ι → ℝ) :
    (∑ i, (a i * c i + b i * d i)) ^ 2 + (∑ i, (a i * d i - b i * c i)) ^ 2 ≤
      (∑ i, (a i ^ 2 + b i ^ 2)) * (∑ i, (c i ^ 2 + d i ^ 2)) := by
  set A := ∑ i, (a i ^ 2 + b i ^ 2)
  set B := ∑ i, (c i ^ 2 + d i ^ 2)
  set α := ∑ i, (a i * c i + b i * d i)
  set β := ∑ i, (a i * d i - b i * c i)
  have hAnn : 0 ≤ A := Finset.sum_nonneg (fun i _ => by positivity)
  by_cases hA0 : A = 0
  · have hab0 : ∀ i : ι, a i = 0 ∧ b i = 0 := by
      intro i
      have hterm0 : a i ^ 2 + b i ^ 2 = 0 := by
        have hle := Finset.single_le_sum (f := fun j => a j ^ 2 + b j ^ 2)
          (fun j _ => by positivity) (Finset.mem_univ i)
        have hnn : 0 ≤ a i ^ 2 + b i ^ 2 := by positivity
        linarith
      exact ⟨sq_eq_zero_iff.mp (by nlinarith [sq_nonneg (a i), sq_nonneg (b i)]),
             sq_eq_zero_iff.mp (by nlinarith [sq_nonneg (a i), sq_nonneg (b i)])⟩
    have hα0 : α = 0 := by
      dsimp only [α]
      apply Finset.sum_eq_zero
      intro i _
      rcases hab0 i with ⟨ha, hb⟩
      simp [ha, hb]
    have hβ0 : β = 0 := by
      dsimp only [β]
      apply Finset.sum_eq_zero
      intro i _
      rcases hab0 i with ⟨ha, hb⟩
      simp [ha, hb]
    rw [hα0, hβ0, hA0]
    norm_num
  · have hApos : 0 < A := lt_of_le_of_ne hAnn (Ne.symm hA0)
    have hsum_nn : 0 ≤ ∑ i : ι,
        ((A * c i - α * a i + β * b i) ^ 2 + (A * d i - α * b i - β * a i) ^ 2) :=
      Finset.sum_nonneg (fun i _ => by positivity)
    have hexp : ∑ i : ι,
        ((A * c i - α * a i + β * b i) ^ 2 + (A * d i - α * b i - β * a i) ^ 2) =
        A * (A * B - (α ^ 2 + β ^ 2)) := by
      have hpt : ∀ i : ι,
          (A * c i - α * a i + β * b i) ^ 2 + (A * d i - α * b i - β * a i) ^ 2 =
          A ^ 2 * (c i ^ 2 + d i ^ 2) - 2 * A * α * (a i * c i + b i * d i) -
          2 * A * β * (a i * d i - b i * c i) + (α ^ 2 + β ^ 2) * (a i ^ 2 + b i ^ 2) := by
        intro i
        ring
      simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      change A ^ 2 * B - 2 * A * α * α - 2 * A * β * β + (α ^ 2 + β ^ 2) * A =
        A * (A * B - (α ^ 2 + β ^ 2))
      ring
    rw [hexp] at hsum_nn
    nlinarith

/-- Theorem 2 (Exact Two-Sided Fuchs-van de Graaf Fidelity-TV Inequalities):
For finite probability distributions `p, q : ι → ℝ` (`p, q ≥ 0`, `∑ p = 1`,
`∑ q = 1`), with root-fidelity `sF = ∑ √(p_i q_i)` and total variation
`TV = (1/2) ∑ |p_i - q_i|`, exact two-sided bounds hold:
`1 - sF ≤ TV` and `TV^2 ≤ 1 - sF^2` (hence `TV ≤ √(1 - sF^2)`). -/
theorem fuchs_van_de_graaf {ι : Type*} [Fintype ι]
    (p q : ι → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hp1 : ∑ i, p i = 1) (hq1 : ∑ i, q i = 1) :
    let sF := ∑ i, Real.sqrt (p i * q i)
    let tv := (1 / 2 : ℝ) * ∑ i, |p i - q i|
    (1 - sF ≤ tv) ∧
    (tv ^ 2 ≤ 1 - sF ^ 2) ∧
    (tv ≤ Real.sqrt (1 - sF ^ 2)) := by
  dsimp only
  set sF := ∑ i, Real.sqrt (p i * q i)
  set tv := (1 / 2 : ℝ) * ∑ i, |p i - q i|
  have hmin_le : ∀ i : ι, min (p i) (q i) ≤ Real.sqrt (p i * q i) := by
    intro i
    set m := min (p i) (q i)
    have hm0 : 0 ≤ m := le_min (hp i) (hq i)
    have hsq : m ^ 2 ≤ p i * q i := by
      have h1 : m ≤ p i := min_le_left _ _
      have h2 : m ≤ q i := min_le_right _ _
      nlinarith
    calc m = Real.sqrt (m ^ 2) := (Real.sqrt_sq hm0).symm
      _ ≤ Real.sqrt (p i * q i) := Real.sqrt_le_sqrt hsq
  have hsum_min : ∑ i, min (p i) (q i) = 1 - tv := by
    have hpt : ∀ i : ι, min (p i) (q i) = (p i + q i - |p i - q i|) / 2 := by
      intro i
      rw [min_eq_iff]
      by_cases h : p i ≤ q i
      · left; exact ⟨by rw [abs_of_nonpos (by linarith)]; ring, h⟩
      · right; push Not at h; exact ⟨by rw [abs_of_pos (by linarith)]; ring, le_of_lt h⟩
    simp_rw [hpt]
    have hsplit : ∑ i, (p i + q i - |p i - q i|) / 2 =
        (1 / 2 : ℝ) * (∑ i, p i + ∑ i, q i - ∑ i, |p i - q i|) := by
      simp_rw [div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_add_distrib]
      ring
    rw [hsplit, hp1, hq1]
    dsimp only [tv]
    ring
  have hlb : 1 - sF ≤ tv := by
    have hsum := Finset.sum_le_sum (s := Finset.univ) (fun i _ => hmin_le i)
    rw [hsum_min] at hsum
    linarith
  have hcs_ub : tv ^ 2 ≤ 1 - sF ^ 2 := by
    have hfac : ∀ i : ι, |p i - q i| =
        |Real.sqrt (p i) - Real.sqrt (q i)| * (Real.sqrt (p i) + Real.sqrt (q i)) := by
      intro i
      have hdiff : p i - q i =
          (Real.sqrt (p i) - Real.sqrt (q i)) * (Real.sqrt (p i) + Real.sqrt (q i)) := by
        have h1 : (Real.sqrt (p i) - Real.sqrt (q i)) * (Real.sqrt (p i) + Real.sqrt (q i)) =
            Real.sqrt (p i) ^ 2 - Real.sqrt (q i) ^ 2 := by ring
        rw [h1, Real.sq_sqrt (hp i), Real.sq_sqrt (hq i)]
      rw [hdiff, abs_mul]
      congr 1
      exact abs_of_nonneg (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (s := Finset.univ)
      (f := fun i => |Real.sqrt (p i) - Real.sqrt (q i)|)
      (g := fun i => Real.sqrt (p i) + Real.sqrt (q i))
    have hA : ∑ i : ι, |Real.sqrt (p i) - Real.sqrt (q i)| ^ 2 = 2 - 2 * sF := by
      have hpt : ∀ i : ι, |Real.sqrt (p i) - Real.sqrt (q i)| ^ 2 =
          p i + q i - 2 * Real.sqrt (p i * q i) := by
        intro i
        rw [sq_abs, sub_sq, Real.sq_sqrt (hp i), Real.sq_sqrt (hq i),
            Real.sqrt_mul (hp i)]
        ring
      simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [hp1, hq1]
      dsimp only [sF]
      ring
    have hB : ∑ i : ι, (Real.sqrt (p i) + Real.sqrt (q i)) ^ 2 = 2 + 2 * sF := by
      have hpt : ∀ i : ι, (Real.sqrt (p i) + Real.sqrt (q i)) ^ 2 =
          p i + q i + 2 * Real.sqrt (p i * q i) := by
        intro i
        rw [add_sq, Real.sq_sqrt (hp i), Real.sq_sqrt (hq i), Real.sqrt_mul (hp i)]
        ring
      simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [hp1, hq1]
      dsimp only [sF]
      ring
    have hlhs : ∑ i : ι, |p i - q i| =
        ∑ i : ι, |Real.sqrt (p i) - Real.sqrt (q i)| * (Real.sqrt (p i) + Real.sqrt (q i)) :=
      Finset.sum_congr rfl (fun i _ => hfac i)
    rw [← hlhs, hA, hB] at hcs
    have htv_sq : tv ^ 2 = (1 / 4 : ℝ) * (∑ i, |p i - q i|) ^ 2 := by
      dsimp only [tv]; ring
    nlinarith
  have hub_rt : tv ≤ Real.sqrt (1 - sF ^ 2) := by
    have htv_nn : 0 ≤ tv := mul_nonneg (by norm_num) (Finset.sum_nonneg (fun i _ => abs_nonneg _))
    calc tv = Real.sqrt (tv ^ 2) := (Real.sqrt_sq htv_nn).symm
      _ ≤ Real.sqrt (1 - sF ^ 2) := Real.sqrt_le_sqrt hcs_ub
  exact ⟨hlb, hcs_ub, hub_rt⟩

/-- Theorem 3 (Heisenberg 1 / N vs. Standard Quantum Limit 1 / sqrt(N)):
For probe count `N > 1`, Heisenberg phase precision `1 / N` strictly beats SQL
`1 / √N` by exact quantum enhancement factor `(1 / √N) / (1 / N) = √N > 1`. -/
theorem heisenberg_vs_sql (N : ℝ) (hN : 1 < N) :
    (1 / N < 1 / Real.sqrt N) ∧
    ((1 / Real.sqrt N) / (1 / N) = Real.sqrt N) ∧
    (1 < Real.sqrt N) := by
  have hNpos : 0 < N := lt_trans zero_lt_one hN
  have hsN : 0 < Real.sqrt N := Real.sqrt_pos.mpr hNpos
  have hs_gt1 : 1 < Real.sqrt N := by
    calc (1 : ℝ) = Real.sqrt 1 := Real.sqrt_one.symm
      _ < Real.sqrt N := Real.sqrt_lt_sqrt zero_le_one hN
  have hs_ltN : Real.sqrt N < N := by
    have hsq : Real.sqrt N ^ 2 = N := Real.sq_sqrt (le_of_lt hNpos)
    nlinarith
  have hratio : (1 / Real.sqrt N) / (1 / N) = Real.sqrt N := by
    have hsq : Real.sqrt N ^ 2 = N := Real.sq_sqrt (le_of_lt hNpos)
    field_simp [ne_of_gt hsN, ne_of_gt hNpos]
    nlinarith
  exact ⟨div_lt_div_of_pos_left one_pos hsN hs_ltN, hratio, hs_gt1⟩

/-- Theorem 4 (Wootters-Zurek No-Cloning Inner-Product Obstruction):
A unitary cloner requires inner product `c` to satisfy `c = c^2`, which holds
if and only if `c = 0 ∨ c = 1`, forbidding cloning of any non-orthogonal
distinct states (`0 < c < 1`). -/
theorem no_cloning_overlap (c : ℝ) :
    (c = c ^ 2 ↔ c = 0 ∨ c = 1) ∧
    (0 < c → c < 1 → c ≠ c ^ 2) := by
  have hiff : c = c ^ 2 ↔ c = 0 ∨ c = 1 := by
    constructor
    · intro h
      have hfac : c * (c - 1) = 0 := by linarith
      rcases mul_eq_zero.mp hfac with hc0 | hc1
      · exact Or.inl hc0
      · exact Or.inr (sub_eq_zero.mp hc1)
    · rintro (rfl | rfl) <;> norm_num
  refine ⟨hiff, ?_⟩
  intro h0 h1 heq
  rcases hiff.mp heq with rfl | rfl <;> linarith

/-- Theorem 5 (Pauli Depolarizing Channel Fidelity Contraction):
For depolarizing rate `p ∈ (0, 1)`, Hilbert dimension `d ≥ 2`, and input
fidelity `1 / d < F_in ≤ 1`, output fidelity `F_out = (1 - p) F_in + p / d`
strictly contracts into the open interval `(1 / d, F_in)`. -/
theorem depolar_fidelity (p d Fin : ℝ)
    (hp0 : 0 < p) (hp1 : p < 1) (hd : 2 ≤ d) (hF : 1 / d < Fin) :
    let Fout := (1 - p) * Fin + p / d
    (1 / d < Fout) ∧ (Fout < Fin) := by
  dsimp only
  have hd_pos : 0 < d := by linarith
  have h1 : 1 / d < (1 - p) * Fin + p / d := by
    have hmul : (1 - p) * (1 / d) < (1 - p) * Fin := mul_lt_mul_of_pos_left hF (by linarith)
    have hadd : (1 - p) * (1 / d) + p / d = 1 / d := by
      field_simp [ne_of_gt hd_pos]
      ring
    linarith
  have h2 : (1 - p) * Fin + p / d < Fin := by
    have hmul : p * (1 / d) < p * Fin := mul_lt_mul_of_pos_left hF hp0
    have hsimp : p * (1 / d) = p / d := by ring
    linarith
  exact ⟨h1, h2⟩

end Formal.Physics.QuantumBounds
