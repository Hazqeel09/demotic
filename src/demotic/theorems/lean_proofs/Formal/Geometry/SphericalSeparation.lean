import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Data.Finset.Card
import Mathlib.Analysis.Normed.Module.FiniteDimension
import Mathlib.Topology.Order.Compact

/-!
# Spherical Separation Obstructions, Minimum Enclosing Ball, and Bipartite Cover Weak Duality

Formalization of `results/spherical-epitope-separation/PROOF.md`. ("epitope" appears only in the
catalogue id; nothing here is specific to biology.)

In any real inner-product space `E` (including `ℝ³`), we prove:
1. **Weighted Huygens–Steiner & pairwise dispersion identities**:
   `∑ w_i ‖r_i - p‖² = ‖x_w - p‖² + V_w(R)` and `V_w(R) = (1/2) ∑_{i,j} w_i w_j ‖r_i - r_j‖²`.
2. **Arbitrary-radius spherical separation obstruction** (a barycentre/dispersion form of the
   Kirchberger-type lifting argument): if convex combinations on `R` and `F` share the same
   barycenter `x_R = x_F` with `V_F ≤ V_R`, no sphere of any radius has `R` inside and `F`
   strictly outside.
3. **Two-sided dispersion & forbidden-trap clearance obstructions**: any ball `B̄(p, ρ)` covering
   `R` while clearing `F` by `ρ_excl` obeys
   `√(ρ_excl² - V_F) ≤ ‖x_F - x_R‖ + √(ρ² - V_R)`, and for a single forbidden point `f`,
   `‖f - p‖ ≤ ‖f - x_R‖ + √(ρ² - V_R)`.
4. **Simplex pairwise-span bound (not Jung's theorem) and regular-simplex witness**:
   `m + 1` points at pairwise distance `≥ D` inside `B̄(p, ρ)` satisfy `D² ≤ (2(m+1)/m) ρ²`; the
   regular `m`-simplex in `ℝ^{m+1}` attains equality, has all `‖r_i - f‖ = ρ`, and has `p = f` as
   its only covering center of radius `ρ`. Jung's theorem (diameter versus enclosing radius) is
   NOT formalized.
5. **Minimum enclosing ball**: uniqueness of a minimiser of the covering radius, and (in finite
   dimension) its existence, i.e. a unique minimum enclosing ball center.
6. **Weak duality** for weighted bipartite vertex cover versus fractional edge packing, and the
   `k`-versus-`1` cost gap of one-sided dropping on the star `K_{1,k}`. Strong duality
   (König–Egerváry / LP duality) is NOT formalized.
-/

open scoped RealInnerProductSpace BigOperators

namespace Solved.Geometry.Spherical

/-! ### Part 1: Weighted Huygens–Steiner and Pairwise Dispersion Identities -/

/-- Weighted barycenter `x_w = ∑_{i ∈ S} w_i • r_i` in a real inner-product space. -/
noncomputable def barycenter {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (S : Finset ι) (w : ι → ℝ) (r : ι → E) : E :=
  ∑ i ∈ S, w i • r i

/-- Weighted squared dispersion `V_w(S, r) = ∑_{i ∈ S} w_i ‖r_i - x_w‖²`. -/
noncomputable def dispersion {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (S : Finset ι) (w : ι → ℝ) (r : ι → E) : ℝ :=
  ∑ i ∈ S, w i * ‖r i - barycenter S w r‖ ^ 2

/-- **Theorem 1a (Weighted Huygens–Steiner / parallel-axis identity)**: For any affine weights
`∑_{i ∈ S} w_i = 1` and any point `p : E`,
`∑_{i ∈ S} w_i ‖r_i - p‖² = ‖x_w - p‖² + V_w(S, r)`. -/
theorem huygens_steiner {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (S : Finset ι) (w : ι → ℝ) (hw : ∑ i ∈ S, w i = 1) (r : ι → E) (p : E) :
    ∑ i ∈ S, w i * ‖r i - p‖ ^ 2 = ‖barycenter S w r - p‖ ^ 2 + dispersion S w r := by
  set x := barycenter S w r
  have hexp : ∀ i ∈ S,
      w i * ‖r i - p‖ ^ 2
        = w i * ‖r i - x‖ ^ 2 + 2 * (w i * ⟪r i - x, x - p⟫) + w i * ‖x - p‖ ^ 2 := by
    intro i _
    have hsplit : r i - p = (r i - x) + (x - p) := by abel
    rw [hsplit, norm_add_sq_real]
    ring
  rw [Finset.sum_congr rfl hexp, Finset.sum_add_distrib, Finset.sum_add_distrib]
  have hconst : ∑ i ∈ S, w i * ‖x - p‖ ^ 2 = ‖x - p‖ ^ 2 := by
    rw [← Finset.sum_mul, hw, one_mul]
  have hcross : ∑ i ∈ S, 2 * (w i * ⟪r i - x, x - p⟫) = 0 := by
    rw [← Finset.mul_sum]
    have hinner : ∑ i ∈ S, w i * ⟪r i - x, x - p⟫ = ⟪∑ i ∈ S, w i • (r i - x), x - p⟫ := by
      rw [sum_inner]
      refine Finset.sum_congr rfl fun i _ => ?_
      rw [real_inner_smul_left]
    have hzero : ∑ i ∈ S, w i • (r i - x) = 0 := by
      simp_rw [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hw, one_smul]
      exact sub_self x
    rw [hinner, hzero, inner_zero_left, mul_zero]
  rw [hconst, hcross]
  dsimp only [dispersion, x]
  ring

/-- **Theorem 1b (Pairwise squared-distance dispersion identity)**: For any affine weights
`∑_{i ∈ S} w_i = 1`,
`V_w(S, r) = (1 / 2) ∑_{i ∈ S} ∑_{j ∈ S} w_i w_j ‖r_i - r_j‖²`. -/
theorem dispersion_eq_half_pairwise {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (S : Finset ι) (w : ι → ℝ) (hw : ∑ i ∈ S, w i = 1) (r : ι → E) :
    dispersion S w r = (1 / 2 : ℝ) * ∑ i ∈ S, ∑ j ∈ S, w i * w j * ‖r i - r j‖ ^ 2 := by
  have hsum : ∑ j ∈ S, ∑ i ∈ S, w i * w j * ‖r i - r j‖ ^ 2 = 2 * dispersion S w r := by
    have hinner : ∀ j ∈ S,
        ∑ i ∈ S, w i * w j * ‖r i - r j‖ ^ 2
          = w j * (‖r j - barycenter S w r‖ ^ 2 + dispersion S w r) := by
      intro j _
      have hfactor : ∑ i ∈ S, w i * w j * ‖r i - r j‖ ^ 2
          = w j * ∑ i ∈ S, w i * ‖r i - r j‖ ^ 2 := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [hfactor, huygens_steiner S w hw r (r j), norm_sub_rev]
    rw [Finset.sum_congr rfl hinner]
    simp_rw [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, hw, one_mul]
    dsimp only [dispersion]
    ring
  rw [Finset.sum_comm, hsum]
  ring

/-! ### Part 2: Spherical Separation and Forbidden-Trap Clearance Obstructions -/

/-- Any closed ball `B̄(p, ρ)` covering `R` obeys `‖x_w - p‖² + V_w(R) ≤ ρ²`. -/
theorem enclosing_ball_dispersion_bound {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (R : Finset ι) (w : ι → ℝ) (hw0 : ∀ i ∈ R, 0 ≤ w i) (hw1 : ∑ i ∈ R, w i = 1)
    (r : ι → E) (p : E) {ρ : ℝ} (hcov : ∀ i ∈ R, ‖r i - p‖ ≤ ρ) :
    ‖barycenter R w r - p‖ ^ 2 + dispersion R w r ≤ ρ ^ 2 := by
  rw [← huygens_steiner R w hw1 r p]
  calc
    ∑ i ∈ R, w i * ‖r i - p‖ ^ 2
        ≤ ∑ i ∈ R, w i * ρ ^ 2 := by
          refine Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left ?_ (hw0 i hi)
          exact pow_le_pow_left₀ (norm_nonneg _) (hcov i hi) 2
    _ = (∑ i ∈ R, w i) * ρ ^ 2 := (Finset.sum_mul _ _ _).symm
    _ = ρ ^ 2 := by rw [hw1, one_mul]

/-- **Theorem 2a (Arbitrary-radius spherical separation dual obstruction)**:
If convex combinations `wR` on `R` and `wF` on `F` share the same barycenter (`x_R = x_F`) and
satisfy `V_{wF}(F) ≤ V_{wR}(R)`, then **no** center `p : E` and **no** radius `ρ ≥ 0` can cover
`R` inside `B̄(p, ρ)` while strictly excluding `F` outside `B̄(p, ρ)`. -/
theorem barycenter_dispersion_obstruction {ι κ E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (R : Finset ι) (wR : ι → ℝ) (hwR0 : ∀ i ∈ R, 0 ≤ wR i) (hwR1 : ∑ i ∈ R, wR i = 1)
    (F : Finset κ) (wF : κ → ℝ) (hwF0 : ∀ j ∈ F, 0 ≤ wF j) (hwF1 : ∑ j ∈ F, wF j = 1)
    (r : ι → E) (f : κ → E)
    (hbary : barycenter R wR r = barycenter F wF f)
    (hdisp : dispersion F wF f ≤ dispersion R wR r) :
    ¬ ∃ (p : E) (ρ : ℝ), 0 ≤ ρ ∧ (∀ i ∈ R, ‖r i - p‖ ≤ ρ) ∧ (∀ j ∈ F, ρ < ‖f j - p‖) := by
  rintro ⟨p, ρ, hρ, hcov, hexcl⟩
  have hle := enclosing_ball_dispersion_bound R wR hwR0 hwR1 r p hcov
  have hlt : ρ ^ 2 < ‖barycenter F wF f - p‖ ^ 2 + dispersion F wF f := by
    rw [← huygens_steiner F wF hwF1 f p]
    have hex : ∃ j ∈ F, 0 < wF j := by
      by_contra hall
      push Not at hall
      have hsum0 : ∑ j ∈ F, wF j ≤ 0 := Finset.sum_nonpos hall
      linarith
    obtain ⟨j₀, hj₀, hwj₀⟩ := hex
    have hstrict : wF j₀ * ρ ^ 2 < wF j₀ * ‖f j₀ - p‖ ^ 2 := by
      refine mul_lt_mul_of_pos_left ?_ hwj₀
      exact pow_lt_pow_left₀ (hexcl j₀ hj₀) hρ (by norm_num)
    have hweak : ∀ j ∈ F, wF j * ρ ^ 2 ≤ wF j * ‖f j - p‖ ^ 2 := by
      intro j hj
      refine mul_le_mul_of_nonneg_left ?_ (hwF0 j hj)
      exact pow_le_pow_left₀ hρ (le_of_lt (hexcl j hj)) 2
    have hsum_lt : ∑ j ∈ F, wF j * ρ ^ 2 < ∑ j ∈ F, wF j * ‖f j - p‖ ^ 2 :=
      Finset.sum_lt_sum hweak ⟨j₀, hj₀, hstrict⟩
    rw [← Finset.sum_mul, hwF1, one_mul] at hsum_lt
    exact hsum_lt
  rw [hbary] at hle
  linarith

/-- **Theorem 2b (Two-sided dispersion obstruction for fixed-radius / asymmetric clearance)**:
If `B̄(p, ρ)` covers `R` (`‖r_i - p‖ ≤ ρ`) while maintaining clearance `ρ_excl` from `F`
(`ρ_excl ≤ ‖f_j - p‖`), then for every pair of convex weightings `wR` on `R` and `wF` on `F`,
`√(ρ_excl² - V_F) ≤ ‖x_F - x_R‖ + √(ρ² - V_R)`. -/
theorem two_sided_dispersion_obstruction {ι κ E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (R : Finset ι) (wR : ι → ℝ) (hwR0 : ∀ i ∈ R, 0 ≤ wR i) (hwR1 : ∑ i ∈ R, wR i = 1)
    (F : Finset κ) (wF : κ → ℝ) (hwF0 : ∀ j ∈ F, 0 ≤ wF j) (hwF1 : ∑ j ∈ F, wF j = 1)
    (r : ι → E) (f : κ → E) (p : E) {ρ ρ_excl : ℝ} (hρe : 0 ≤ ρ_excl)
    (hcov : ∀ i ∈ R, ‖r i - p‖ ≤ ρ) (hexcl : ∀ j ∈ F, ρ_excl ≤ ‖f j - p‖) :
    Real.sqrt (ρ_excl ^ 2 - dispersion F wF f)
      ≤ ‖barycenter F wF f - barycenter R wR r‖ + Real.sqrt (ρ ^ 2 - dispersion R wR r) := by
  have hR := enclosing_ball_dispersion_bound R wR hwR0 hwR1 r p hcov
  have hF : ρ_excl ^ 2 ≤ ‖barycenter F wF f - p‖ ^ 2 + dispersion F wF f := by
    rw [← huygens_steiner F wF hwF1 f p]
    calc
      ρ_excl ^ 2 = (∑ j ∈ F, wF j) * ρ_excl ^ 2 := by rw [hwF1, one_mul]
      _ = ∑ j ∈ F, wF j * ρ_excl ^ 2 := Finset.sum_mul _ _ _
      _ ≤ ∑ j ∈ F, wF j * ‖f j - p‖ ^ 2 := by
        refine Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left ?_ (hwF0 j hj)
        exact pow_le_pow_left₀ hρe (hexcl j hj) 2
  have hRp : ‖barycenter R wR r - p‖ ≤ Real.sqrt (ρ ^ 2 - dispersion R wR r) :=
    Real.le_sqrt_of_sq_le (by linarith)
  have hFp : Real.sqrt (ρ_excl ^ 2 - dispersion F wF f) ≤ ‖barycenter F wF f - p‖ := by
    rw [Real.sqrt_le_left (norm_nonneg _)]
    linarith
  have htri : ‖barycenter F wF f - p‖
      ≤ ‖barycenter F wF f - barycenter R wR r‖ + ‖barycenter R wR r - p‖ := by
    have hsplit : barycenter F wF f - p
        = (barycenter F wF f - barycenter R wR r) + (barycenter R wR r - p) := by abel
    rw [hsplit]
    exact norm_add_le _ _
  linarith

/-- **Theorem 2c (Single forbidden-point clearance trap bound)**:
For any ball `B̄(p, ρ)` covering `R`, any convex weighting `w` on `R`, and any forbidden point `f`,
`‖f - p‖ ≤ ‖f - x_w‖ + √(ρ² - V_w(R))`. -/
theorem forbidden_trap_clearance_bound {ι E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (R : Finset ι) (w : ι → ℝ) (hw0 : ∀ i ∈ R, 0 ≤ w i) (hw1 : ∑ i ∈ R, w i = 1)
    (r : ι → E) (f p : E) {ρ : ℝ} (hcov : ∀ i ∈ R, ‖r i - p‖ ≤ ρ) :
    ‖f - p‖ ≤ ‖f - barycenter R w r‖ + Real.sqrt (ρ ^ 2 - dispersion R w r) := by
  have hR := enclosing_ball_dispersion_bound R w hw0 hw1 r p hcov
  have hRp : ‖barycenter R w r - p‖ ≤ Real.sqrt (ρ ^ 2 - dispersion R w r) :=
    Real.le_sqrt_of_sq_le (by linarith)
  have htri : ‖f - p‖ ≤ ‖f - barycenter R w r‖ + ‖barycenter R w r - p‖ := by
    have hsplit : f - p = (f - barycenter R w r) + (barycenter R w r - p) := by abel
    rw [hsplit]
    exact norm_add_le _ _
  linarith

/-! ### Part 3: Simplex Pairwise-Span Bound (not Jung's theorem) and Attaining Witness -/

/-- **Theorem 3a (Simplex pairwise-span bound; not Jung's theorem)**:
If `m + 1` points (`m ≥ 1`) in a real inner-product space have pairwise distances `≥ D` and are
covered by `B̄(p, ρ)`, then `D² ≤ (2 (m + 1) / m) ρ²`. -/
theorem simplex_pairwise_span_bound {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {m : ℕ} (hm : 0 < m) (r : Fin (m + 1) → E) (p : E) {ρ D : ℝ} (hD : 0 ≤ D)
    (hcov : ∀ i, ‖r i - p‖ ≤ ρ) (hsep : ∀ i j, i ≠ j → D ≤ ‖r i - r j‖) :
    D ^ 2 ≤ (2 * ((m : ℝ) + 1) / (m : ℝ)) * ρ ^ 2 := by
  let w : Fin (m + 1) → ℝ := fun _ => 1 / ((m : ℝ) + 1)
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hm1_pos : (0 : ℝ) < (m : ℝ) + 1 := by linarith
  have hw0 : ∀ i ∈ (Finset.univ : Finset (Fin (m + 1))), 0 ≤ w i := fun _ _ =>
    div_nonneg zero_le_one (le_of_lt hm1_pos)
  have hw1 : ∑ i : Fin (m + 1), w i = 1 := by
    simp only [w, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    push_cast
    exact mul_one_div_cancel (ne_of_gt hm1_pos)
  have hdisp_le : dispersion Finset.univ w r ≤ ρ ^ 2 := by
    have h := enclosing_ball_dispersion_bound Finset.univ w hw0 hw1 r p (fun i _ => hcov i)
    linarith [sq_nonneg ‖barycenter Finset.univ w r - p‖]
  have hdisp_ge : ((m : ℝ) / (2 * ((m : ℝ) + 1))) * D ^ 2 ≤ dispersion Finset.univ w r := by
    rw [dispersion_eq_half_pairwise Finset.univ w hw1 r]
    have hinner : ∀ i : Fin (m + 1),
        (m : ℝ) * ((1 / ((m : ℝ) + 1)) * (1 / ((m : ℝ) + 1)) * D ^ 2)
          ≤ ∑ j : Fin (m + 1), w i * w j * ‖r i - r j‖ ^ 2 := by
      intro i
      have hterm : ∀ j ∈ (Finset.univ : Finset (Fin (m + 1))).erase i,
          (1 / ((m : ℝ) + 1)) * (1 / ((m : ℝ) + 1)) * D ^ 2 ≤ w i * w j * ‖r i - r j‖ ^ 2 := by
        intro j hj
        have hne : i ≠ j := (Finset.mem_erase.mp hj).1.symm
        have hw_nn : 0 ≤ (1 / ((m : ℝ) + 1)) * (1 / ((m : ℝ) + 1)) := by positivity
        exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hD (hsep i j hne) 2) hw_nn
      have hsub : ∑ j ∈ (Finset.univ : Finset (Fin (m + 1))).erase i,
            w i * w j * ‖r i - r j‖ ^ 2
          ≤ ∑ j : Fin (m + 1), w i * w j * ‖r i - r j‖ ^ 2 := by
        refine Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun j _ _ => ?_
        have : 0 ≤ w i * w j := mul_nonneg (hw0 i (Finset.mem_univ _)) (hw0 j (Finset.mem_univ _))
        exact mul_nonneg this (sq_nonneg _)
      have hcard : ((Finset.univ : Finset (Fin (m + 1))).erase i).card = m := by
        rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
        omega
      calc
        (m : ℝ) * ((1 / ((m : ℝ) + 1)) * (1 / ((m : ℝ) + 1)) * D ^ 2)
            = ∑ _j ∈ (Finset.univ : Finset (Fin (m + 1))).erase i,
                (1 / ((m : ℝ) + 1)) * (1 / ((m : ℝ) + 1)) * D ^ 2 := by
              rw [Finset.sum_const, hcard, nsmul_eq_mul]
        _ ≤ ∑ j ∈ (Finset.univ : Finset (Fin (m + 1))).erase i,
              w i * w j * ‖r i - r j‖ ^ 2 := Finset.sum_le_sum hterm
        _ ≤ ∑ j : Fin (m + 1), w i * w j * ‖r i - r j‖ ^ 2 := hsub
    have hsum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => hinner i
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at hsum
    have hcoeff : (1 / 2 : ℝ) * ((((m + 1 : ℕ) : ℝ)) *
        ((m : ℝ) * ((1 / ((m : ℝ) + 1)) * (1 / ((m : ℝ) + 1)) * D ^ 2)))
        = ((m : ℝ) / (2 * ((m : ℝ) + 1))) * D ^ 2 := by
      push_cast
      field_simp [ne_of_gt hm1_pos]
    linarith [mul_le_mul_of_nonneg_left hsum (by norm_num : (0 : ℝ) ≤ 1 / 2)]
  have hcomb : ((m : ℝ) / (2 * ((m : ℝ) + 1))) * D ^ 2 ≤ ρ ^ 2 := le_trans hdisp_ge hdisp_le
  have hmul := mul_le_mul_of_nonneg_left hcomb (by positivity : (0 : ℝ) ≤ 2 * ((m : ℝ) + 1) / (m : ℝ))
  have hlhs : (2 * ((m : ℝ) + 1) / (m : ℝ)) * (((m : ℝ) / (2 * ((m : ℝ) + 1))) * D ^ 2) = D ^ 2 := by
    field_simp [ne_of_gt hm_pos, ne_of_gt hm1_pos]
  linarith

/-- **Theorem 3b (Regular-simplex witness attaining Theorem 3a)**:
For every `m ≥ 1` and `ρ > 0`, there exist `m + 1` required points `r` and a forbidden point `f`
in `ℝ^{m+1}` such that:
1. every required point has distance exactly `ρ` from `f` (`‖r_i - f‖ = ρ`),
2. every distinct pair attains Theorem 3a with equality, `‖r_i - r_j‖² = (2(m+1)/m) ρ²`, and
3. every center `p` covering `r` within radius `ρ` must equal `f` (`‖f - p‖ = 0`). -/
theorem regular_simplex_sharp_witness {m : ℕ} (hm : 0 < m) {ρ : ℝ} (hρ : 0 < ρ) :
    ∃ (r : Fin (m + 1) → EuclideanSpace ℝ (Fin (m + 1)))
      (f : EuclideanSpace ℝ (Fin (m + 1))),
      (∀ i, ‖r i - f‖ = ρ) ∧
      (∀ i j, i ≠ j → ‖r i - r j‖ ^ 2 = (2 * ((m : ℝ) + 1) / (m : ℝ)) * ρ ^ 2) ∧
      (∀ p, (∀ i, ‖r i - p‖ ≤ ρ) → p = f) := by
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hm1_pos : (0 : ℝ) < (m : ℝ) + 1 := by linarith
  let s : ℝ := ρ * Real.sqrt (((m : ℝ) + 1) / (m : ℝ))
  have hs_sq : s ^ 2 = (((m : ℝ) + 1) / (m : ℝ)) * ρ ^ 2 := by
    dsimp only [s]
    rw [mul_pow, Real.sq_sqrt (by positivity)]
    ring
  let r : Fin (m + 1) → EuclideanSpace ℝ (Fin (m + 1)) := fun i =>
    WithLp.toLp 2 (fun k : Fin (m + 1) =>
      s * ((if k = i then (1 : ℝ) else 0) - 1 / ((m : ℝ) + 1)))
  let f : EuclideanSpace ℝ (Fin (m + 1)) := 0
  refine ⟨r, f, ?_, ?_, ?_⟩
  · -- 1. ‖r i - 0‖ = ρ for every i
    intro i
    rw [sub_zero]
    have hsq : ‖r i‖ ^ 2 = ρ ^ 2 := by
      rw [EuclideanSpace.norm_sq_eq]
      simp only [r, Real.norm_eq_abs, sq_abs]
      have hsplit : ∑ k : Fin (m + 1),
            (s * ((if k = i then (1 : ℝ) else 0) - 1 / ((m : ℝ) + 1))) ^ 2
          = (s * (1 - 1 / ((m : ℝ) + 1))) ^ 2
            + ∑ _k ∈ (Finset.univ : Finset (Fin (m + 1))).erase i,
                (s * (0 - 1 / ((m : ℝ) + 1))) ^ 2 := by
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
        simp only [↓reduceIte]
        congr 1
        refine Finset.sum_congr rfl fun k hk => ?_
        have hne : k ≠ i := (Finset.mem_erase.mp hk).1
        simp [hne]
      rw [hsplit, Finset.sum_const]
      have hcard : ((Finset.univ : Finset (Fin (m + 1))).erase i).card = m := by
        rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
        omega
      rw [hcard, nsmul_eq_mul]
      have halg : (s * (1 - 1 / ((m : ℝ) + 1))) ^ 2 + (m : ℝ) * (s * (0 - 1 / ((m : ℝ) + 1))) ^ 2
          = s ^ 2 * ((m : ℝ) / ((m : ℝ) + 1)) := by
        field_simp [ne_of_gt hm1_pos]; ring
      rw [halg, hs_sq]
      field_simp [ne_of_gt hm_pos, ne_of_gt hm1_pos]
    nlinarith [norm_nonneg (r i)]
  · -- 2. ‖r i - r j‖² = (2(m+1)/m) ρ² for i ≠ j
    intro i j hij
    rw [EuclideanSpace.norm_sq_eq]
    have hcoord : ∀ k : Fin (m + 1),
        ‖(r i - r j) k‖ ^ 2
          = (s * ((if k = i then (1 : ℝ) else 0) - (if k = j then (1 : ℝ) else 0))) ^ 2 := by
      intro k
      simp only [PiLp.sub_apply, r, Real.norm_eq_abs, sq_abs]
      ring
    rw [Finset.sum_congr rfl fun k _ => hcoord k]
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
    have hj_mem : j ∈ (Finset.univ : Finset (Fin (m + 1))).erase i :=
      Finset.mem_erase.mpr ⟨hij.symm, Finset.mem_univ j⟩
    rw [← Finset.add_sum_erase _ _ hj_mem]
    have hrest : ∑ k ∈ ((Finset.univ : Finset (Fin (m + 1))).erase i).erase j,
        (s * ((if k = i then (1 : ℝ) else 0) - (if k = j then (1 : ℝ) else 0))) ^ 2 = 0 := by
      refine Finset.sum_eq_zero fun k hk => ?_
      have hkj : k ≠ j := (Finset.mem_erase.mp hk).1
      have hki : k ≠ i := (Finset.mem_erase.mp (Finset.mem_erase.mp hk).2).1
      simp [hki, hkj]
    rw [hrest, add_zero]
    simp only [↓reduceIte, hij, hij.symm]
    have h2 : (s * (1 - 0)) ^ 2 + (s * (0 - 1)) ^ 2 = 2 * s ^ 2 := by ring
    rw [h2, hs_sq]
    ring
  · -- 3. Every covering center p with ∀ i, ‖r i - p‖ ≤ ρ must equal f = 0
    intro p hcov
    let w : Fin (m + 1) → ℝ := fun _ => 1 / ((m : ℝ) + 1)
    have hw0 : ∀ i ∈ (Finset.univ : Finset (Fin (m + 1))), 0 ≤ w i := fun _ _ =>
      div_nonneg zero_le_one (le_of_lt hm1_pos)
    have hw1 : ∑ i : Fin (m + 1), w i = 1 := by
      simp only [w, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      push_cast
      exact mul_one_div_cancel (ne_of_gt hm1_pos)
    have hbary0 : barycenter Finset.univ w r = 0 := by
      ext k
      simp only [barycenter, PiLp.zero_apply]
      change (WithLp.ofLp (∑ i : Fin (m + 1), w i • r i)) k = 0
      rw [WithLp.ofLp_sum, Finset.sum_apply]
      simp only [WithLp.ofLp_smul, Pi.smul_apply, smul_eq_mul, w, r]
      have hsum : ∑ i : Fin (m + 1),
            (1 / ((m : ℝ) + 1)) * (s * ((if k = i then (1 : ℝ) else 0) - 1 / ((m : ℝ) + 1)))
          = (1 / ((m : ℝ) + 1)) * s *
            ((∑ i : Fin (m + 1), if k = i then (1 : ℝ) else 0)
              - ∑ _i : Fin (m + 1), (1 / ((m : ℝ) + 1))) := by
        rw [← Finset.sum_sub_distrib, Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => by ring
      rw [hsum]
      have h1 : (∑ i : Fin (m + 1), if k = i then (1 : ℝ) else 0) = 1 := by
        simp
      have h2 : (∑ _i : Fin (m + 1), (1 / ((m : ℝ) + 1))) = 1 := by
        simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        push_cast
        exact mul_one_div_cancel (ne_of_gt hm1_pos)
      rw [h1, h2, sub_self, mul_zero]
    have hdisp_eq : dispersion Finset.univ w r = ρ ^ 2 := by
      dsimp only [dispersion]
      rw [hbary0]
      have hri : ∀ i : Fin (m + 1), ‖r i - 0‖ ^ 2 = ρ ^ 2 := by
        intro i
        rw [sub_zero, EuclideanSpace.norm_sq_eq]
        simp only [r, Real.norm_eq_abs, sq_abs]
        rw [← Finset.add_sum_erase _ _ (Finset.mem_univ i)]
        simp only [↓reduceIte]
        have hother : ∑ k ∈ (Finset.univ : Finset (Fin (m + 1))).erase i,
              (s * ((if k = i then (1 : ℝ) else 0) - 1 / ((m : ℝ) + 1))) ^ 2
            = (m : ℝ) * (s * (0 - 1 / ((m : ℝ) + 1))) ^ 2 := by
          have hc : ∀ k ∈ (Finset.univ : Finset (Fin (m + 1))).erase i,
              (s * ((if k = i then (1 : ℝ) else 0) - 1 / ((m : ℝ) + 1))) ^ 2
                = (s * (0 - 1 / ((m : ℝ) + 1))) ^ 2 := fun k hk => by
            simp [(Finset.mem_erase.mp hk).1]
          rw [Finset.sum_congr rfl hc, Finset.sum_const]
          have hcard : ((Finset.univ : Finset (Fin (m + 1))).erase i).card = m := by
            rw [Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ, Fintype.card_fin]
            omega
          rw [hcard, nsmul_eq_mul]
        rw [hother]
        have halg : (s * (1 - 1 / ((m : ℝ) + 1))) ^ 2 + (m : ℝ) * (s * (0 - 1 / ((m : ℝ) + 1))) ^ 2
            = s ^ 2 * ((m : ℝ) / ((m : ℝ) + 1)) := by
          field_simp [ne_of_gt hm1_pos]; ring
        rw [halg, hs_sq]
        field_simp [ne_of_gt hm_pos, ne_of_gt hm1_pos]
      simp_rw [hri, ← Finset.sum_mul, hw1, one_mul]
    have hbound := enclosing_ball_dispersion_bound Finset.univ w hw0 hw1 r p (fun i _ => hcov i)
    rw [hbary0, hdisp_eq, zero_sub, norm_neg] at hbound
    have hp0 : ‖p‖ = 0 := by nlinarith [norm_nonneg p]
    exact norm_eq_zero.mp hp0

/-! ### Part 4: Minimum Enclosing Ball Strict Convexity and Center Uniqueness -/

/-- **Theorem 4a (Parallelogram midpoint radius shrinkage)**:
If `p₁` and `p₂` both cover `R` with radius `ρ`, their midpoint `(1/2) • (p₁ + p₂)` covers `R`
with squared radius at most `ρ² - (1/4) ‖p₁ - p₂‖²`. -/
theorem enclosing_ball_midpoint_shrink {ι E : Type*}
    [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (R : Finset ι) (r : ι → E) (p₁ p₂ : E) {ρ : ℝ}
    (h1 : ∀ i ∈ R, ‖r i - p₁‖ ≤ ρ) (h2 : ∀ i ∈ R, ‖r i - p₂‖ ≤ ρ) :
    ∀ i ∈ R, ‖r i - ((1 / 2 : ℝ) • (p₁ + p₂))‖ ^ 2 ≤ ρ ^ 2 - (1 / 4 : ℝ) * ‖p₁ - p₂‖ ^ 2 := by
  intro i hi
  set u := r i - p₁
  set v := r i - p₂
  have hpara : ‖u + v‖ ^ 2 + ‖u - v‖ ^ 2 = 2 * (‖u‖ ^ 2 + ‖v‖ ^ 2) := by
    have hadd := norm_add_sq_real u v
    have hsub := norm_sub_sq_real u v
    linarith
  have hmid : r i - ((1 / 2 : ℝ) • (p₁ + p₂)) = (1 / 2 : ℝ) • (u + v) := by
    dsimp only [u, v]
    module
  have hdiff : u - v = p₂ - p₁ := by dsimp only [u, v]; abel
  have hmid_sq : ‖r i - ((1 / 2 : ℝ) • (p₁ + p₂))‖ ^ 2 = (1 / 4 : ℝ) * ‖u + v‖ ^ 2 := by
    rw [hmid, norm_smul, Real.norm_of_nonneg (by norm_num : (0 : ℝ) ≤ 1 / 2), mul_pow]
    ring
  have hu2 : ‖u‖ ^ 2 ≤ ρ ^ 2 := pow_le_pow_left₀ (norm_nonneg _) (h1 i hi) 2
  have hv2 : ‖v‖ ^ 2 ≤ ρ ^ 2 := pow_le_pow_left₀ (norm_nonneg _) (h2 i hi) 2
  rw [hdiff, norm_sub_rev] at hpara
  linarith

/-- **Theorem 4b (Uniqueness of the minimiser of the covering radius)**:
For any nonempty finite set `R`, if `p₁` and `p₂` both cover `R` within a radius `ρ*` that is `≤` every
covering radius (`hmin`, i.e. `ρ*` is the minimum), then `p₁ = p₂`. Existence of such a `ρ*` is `meb_exists_unique`. -/
theorem meb_center_unique {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (R : Finset ι) (hR : R.Nonempty) (r : ι → E) (p₁ p₂ : E) {ρ_star : ℝ}
    (h1 : ∀ i ∈ R, ‖r i - p₁‖ ≤ ρ_star)
    (h2 : ∀ i ∈ R, ‖r i - p₂‖ ≤ ρ_star)
    (hmin : ∀ (q : E) (ρ : ℝ), 0 ≤ ρ → (∀ i ∈ R, ‖r i - q‖ ≤ ρ) → ρ_star ≤ ρ) :
    p₁ = p₂ := by
  by_contra hne
  obtain ⟨i₀, hi₀⟩ := hR
  have hpos : 0 < ‖p₁ - p₂‖ := norm_pos_iff.mpr (sub_ne_zero.mpr hne)
  have htri : ‖p₁ - p₂‖ ≤ 2 * ρ_star := by
    have hsplit : p₁ - p₂ = (r i₀ - p₂) - (r i₀ - p₁) := by abel
    rw [hsplit]
    calc
      ‖(r i₀ - p₂) - (r i₀ - p₁)‖ ≤ ‖r i₀ - p₂‖ + ‖r i₀ - p₁‖ := norm_sub_le _ _
      _ ≤ ρ_star + ρ_star := add_le_add (h2 i₀ hi₀) (h1 i₀ hi₀)
      _ = 2 * ρ_star := by ring
  have hρ_pos : 0 < ρ_star := by linarith
  have hsq_pos : 0 < (1 / 4 : ℝ) * ‖p₁ - p₂‖ ^ 2 := by positivity
  let q := (1 / 2 : ℝ) • (p₁ + p₂)
  let ρ' := Real.sqrt (ρ_star ^ 2 - (1 / 4 : ℝ) * ‖p₁ - p₂‖ ^ 2)
  have hcov' : ∀ i ∈ R, ‖r i - q‖ ≤ ρ' := by
    intro i hi
    exact Real.le_sqrt_of_sq_le (enclosing_ball_midpoint_shrink R r p₁ p₂ h1 h2 i hi)
  have hge := hmin q ρ' (Real.sqrt_nonneg _) hcov'
  have hlt : ρ' < ρ_star := by
    dsimp only [ρ']
    rw [Real.sqrt_lt' hρ_pos]
    linarith
  linarith

/-- Covering radius `max_i ‖r_i - q‖` of a nonempty finite family about a center `q`. -/
noncomputable def coverRadius {ι E : Type*} [NormedAddCommGroup E]
    (R : Finset ι) (hR : R.Nonempty) (r : ι → E) (q : E) : ℝ :=
  R.sup' hR fun i => ‖r i - q‖

/-- **Theorem 4c (Existence and uniqueness of the minimum enclosing ball center)**:
In a finite-dimensional real inner-product space, for every nonempty finite family `r` over `R`
there is exactly one center `p` minimising the covering radius `q ↦ max_{i ∈ R} ‖r i - q‖`.
Existence is by continuity and coercivity; uniqueness is `meb_center_unique` (strict convexity
of the squared norm via the parallelogram law). -/
theorem meb_exists_unique {ι E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    [FiniteDimensional ℝ E] (R : Finset ι) (hR : R.Nonempty) (r : ι → E) :
    ∃! p : E, ∀ q : E, coverRadius R hR r p ≤ coverRadius R hR r q := by
  have hcont : Continuous (coverRadius R hR r) := by
    unfold coverRadius
    exact Continuous.finset_sup'_apply (f := fun i q => ‖r i - q‖) hR
      fun i _ => (continuous_const.sub continuous_id).norm
  obtain ⟨i₀, hi₀⟩ := hR
  have hlow : ∀ q : E, ‖q‖ + -‖r i₀‖ ≤ coverRadius R ⟨i₀, hi₀⟩ r q := by
    intro q
    have h1 : ‖r i₀ - q‖ ≤ coverRadius R ⟨i₀, hi₀⟩ r q :=
      Finset.le_sup' (fun i => ‖r i - q‖) hi₀
    have h2 : ‖q‖ ≤ ‖r i₀‖ + ‖r i₀ - q‖ := by
      calc ‖q‖ = ‖r i₀ - (r i₀ - q)‖ := by rw [sub_sub_cancel]
        _ ≤ ‖r i₀‖ + ‖r i₀ - q‖ := norm_sub_le _ _
    linarith
  have hlim : Filter.Tendsto (coverRadius R ⟨i₀, hi₀⟩ r) (Filter.cocompact E) Filter.atTop :=
    Filter.tendsto_atTop_mono hlow
      (Filter.tendsto_atTop_add_const_right _ _ tendsto_norm_cocompact_atTop)
  obtain ⟨p, hp⟩ := hcont.exists_forall_le hlim
  refine ⟨p, hp, fun p' hp' => ?_⟩
  have hgg : coverRadius R ⟨i₀, hi₀⟩ r p' ≤ coverRadius R ⟨i₀, hi₀⟩ r p := hp' p
  refine meb_center_unique R ⟨i₀, hi₀⟩ r p' p
    (ρ_star := coverRadius R ⟨i₀, hi₀⟩ r p) ?_ ?_ ?_
  · intro i hi
    exact le_trans (Finset.le_sup' (fun i => ‖r i - p'‖) hi) hgg
  · intro i hi
    exact Finset.le_sup' (fun i => ‖r i - p‖) hi
  · intro q ρ _ hcov
    exact le_trans (hp q) (Finset.sup'_le _ _ hcov)

/-! ### Part 5: Weighted Bipartite Cover Weak Duality and One-Sided Drop Gap -/

/-- **Theorem 5a (Weighted bipartite cover versus packing: weak duality only)**:
For any finite bipartite conflict graph `E_conf ⊆ R × F`, any non-negative constraint drop costs
`wR : α → ℝ`, `wF : β → ℝ`, any fractional conflict packing `y : α × β → ℝ` obeying
`∑_{b : (a,b) ∈ E_conf} y(a,b) ≤ wR(a)` and `∑_{a : (a,b) ∈ E_conf} y(a,b) ≤ wF(b)`,
and any valid reconciliation drop pair `(A, B)` covering every conflict edge (`(a,b) ∈ E_conf → a ∈ A ∨ b ∈ B`),
`∑_{e ∈ E_conf} y(e) ≤ ∑_{a ∈ A} wR(a) + ∑_{b ∈ B} wF(b)`. -/
theorem bipartite_cover_weak_duality {α β : Type*} [DecidableEq α] [DecidableEq β]
    (E_conf : Finset (α × β)) (y : α × β → ℝ) (hy0 : ∀ e ∈ E_conf, 0 ≤ y e)
    (wR : α → ℝ) (wF : β → ℝ)
    (A : Finset α) (B : Finset β)
    (hcapR : ∀ a ∈ A, ∑ e ∈ E_conf.filter (fun e => e.1 = a), y e ≤ wR a)
    (hcapF : ∀ b ∈ B, ∑ e ∈ E_conf.filter (fun e => e.2 = b), y e ≤ wF b)
    (hcover : ∀ e ∈ E_conf, e.1 ∈ A ∨ e.2 ∈ B) :
    ∑ e ∈ E_conf, y e ≤ ∑ a ∈ A, wR a + ∑ b ∈ B, wF b := by
  have hpoint : ∀ e ∈ E_conf,
      y e ≤ (if e.1 ∈ A then y e else 0) + (if e.2 ∈ B then y e else 0) := by
    intro e he
    rcases hcover e he with hA | hB
    · simp only [hA, ↓reduceIte]
      split_ifs <;> linarith [hy0 e he]
    · simp only [hB, ↓reduceIte]
      split_ifs <;> linarith [hy0 e he]
  have hsum1 : ∑ e ∈ E_conf, y e
      ≤ (∑ e ∈ E_conf, if e.1 ∈ A then y e else 0)
        + (∑ e ∈ E_conf, if e.2 ∈ B then y e else 0) := by
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_le_sum hpoint
  have hpartA : (∑ e ∈ E_conf, if e.1 ∈ A then y e else 0)
      = ∑ a ∈ A, ∑ e ∈ E_conf.filter (fun e => e.1 = a), y e := by
    rw [← Finset.sum_filter]
    symm
    rw [← Finset.sum_biUnion]
    · congr 1
      ext e
      simp only [Finset.mem_biUnion, Finset.mem_filter]
      constructor
      · rintro ⟨a, ha, he, rfl⟩; exact ⟨he, ha⟩
      · rintro ⟨he, ha⟩; exact ⟨e.1, ha, he, rfl⟩
    · intro a₁ _ a₂ _ hne
      dsimp only [Function.onFun]
      rw [Finset.disjoint_left]
      intro e he1 he2
      exact hne ((Finset.mem_filter.mp he1).2.symm.trans (Finset.mem_filter.mp he2).2)
  have hpartB : (∑ e ∈ E_conf, if e.2 ∈ B then y e else 0)
      = ∑ b ∈ B, ∑ e ∈ E_conf.filter (fun e => e.2 = b), y e := by
    rw [← Finset.sum_filter]
    symm
    rw [← Finset.sum_biUnion]
    · congr 1
      ext e
      simp only [Finset.mem_biUnion, Finset.mem_filter]
      constructor
      · rintro ⟨b, hb, he, rfl⟩; exact ⟨he, hb⟩
      · rintro ⟨he, hb⟩; exact ⟨e.2, hb, he, rfl⟩
    · intro b₁ _ b₂ _ hne
      dsimp only [Function.onFun]
      rw [Finset.disjoint_left]
      intro e he1 he2
      exact hne ((Finset.mem_filter.mp he1).2.symm.trans (Finset.mem_filter.mp he2).2)
  have hleA : ∑ a ∈ A, ∑ e ∈ E_conf.filter (fun e => e.1 = a), y e ≤ ∑ a ∈ A, wR a :=
    Finset.sum_le_sum hcapR
  have hleB : ∑ b ∈ B, ∑ e ∈ E_conf.filter (fun e => e.2 = b), y e ≤ ∑ b ∈ B, wF b :=
    Finset.sum_le_sum hcapF
  linarith

/-- **Theorem 5b (`k`-to-`1` cost gap of one-sided dropping on the star)**:
On the star conflict graph `K_{1, k}` (one required constraint conflicting with `k` forbidden
constraints, with unit weights `1 : ℝ`), dropping the single required constraint has cost `1`,
whereas every forbidden-only reconciliation (`A = ∅`) has cost at least `(k : ℝ)`. -/
theorem one_sided_drop_gap (k : ℕ) :
    let E_conf : Finset (Fin 1 × Fin k) := Finset.univ
    (∃ (A : Finset (Fin 1)) (B : Finset (Fin k)),
      (∀ e ∈ E_conf, e.1 ∈ A ∨ e.2 ∈ B) ∧
      (∑ _a ∈ A, (1 : ℝ)) + (∑ _b ∈ B, (1 : ℝ)) = 1) ∧
    (∀ (B : Finset (Fin k)),
      (∀ e ∈ E_conf, e.1 ∈ (∅ : Finset (Fin 1)) ∨ e.2 ∈ B) →
      (k : ℝ) ≤ (∑ _b ∈ B, (1 : ℝ))) := by
  intro E_conf
  constructor
  · refine ⟨{0}, ∅, ?_, ?_⟩
    · intro e _
      left
      exact Finset.mem_singleton.mpr (Fin.eq_zero e.1)
    · simp
  · intro B hcov
    have hB : B = Finset.univ := by
      ext j
      simp only [Finset.mem_univ, iff_true]
      have h := hcov (0, j) (Finset.mem_univ _)
      simpa using h
    rw [hB]
    simp

end Solved.Geometry.Spherical
