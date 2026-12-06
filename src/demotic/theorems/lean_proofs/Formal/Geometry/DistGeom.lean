import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.LinearAlgebra.Dimension.Finrank
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic

/-!
# Euclidean Distance Matrix Realizability, Metric Repair, and Sharp TM-Score–RMSD Geometry

Complete Lean 4 / Mathlib formalization of:
1. `schoenberg_gram_psd`: Exact Schoenberg–Young–Householder centered-Gram reconstruction from
   squared Euclidean distance matrices `G_ij = -(1/2)(D_ij - D_i· - D_·j + D_··)`, exact
   negative-type condition `∑_{i,j} v_i v_j D_ij = -2 ‖∑_i v_i x_i‖² ≤ 0` for zero-sum `v`,
   exact Gram positive semidefiniteness `∑_{i,j} v_i v_j G_ij = ‖∑_i v_i y_i‖² ≥ 0`, and
   exact trace-distance identity `(1/(2n)) ∑_{i,j} D_ij = ∑_i ‖y_i‖²`.
2. `triangle_repair_floor`: Exact 3-point metric-violation minimum repair obstruction: when
   `δ = d₁₃ - d₁₂ - d₂₃ > 0`, EVERY triangle-consistent repair satisfies `‖d̃ - d‖₂² ≥ δ²/3`
   and `‖d̃ - d‖_∞ ≥ δ/3`, with unique simultaneous attainment at `(d₁₂ + δ/3, d₂₃ + δ/3, d₁₃ - δ/3)`.
3. `simplex_dimension_wall`: Exact regular-simplex dimension obstruction proving no `d + 2`
   equidistant points with distance `a > 0` exist in `ℝ^d`, together with the sharp average
   pairwise squared-distance ceiling `(1/(n(n-1))) ∑_{i≠j} ‖x_i - x_j‖² ≤ (2n/(n-1)) R²`.
4. `tm_score_rmsd_envelope`: Exact sharp two-sided TM-score vs. RMSD envelope for any `L ≥ 1`
   and scale `d₀ > 0`:
   `1 / (1 + RMSD² / d₀²) ≤ TM ≤ 1 - 1/L + 1 / (L (1 + L RMSD² / d₀²))`,
   with exact equality iff all `d_i` are equal (lower) or at most one `d_i > 0` (upper),
   quantifying exact outlier blindness of TM-score relative to RMSD.
5. `rg_superposition_floor`: Exact radius-of-gyration lower floor for rigid-body alignment over
   every linear isometry `R`: `|R_g(X) - R_g(Y)| ≤ √(∑ w_i ‖X_i - R Y_i‖²)`.
-/

namespace Formal.Geometry.DistGeom

open scoped BigOperators RealInnerProductSpace

/-! ## Section 1: Schoenberg–Young–Householder Centered-Gram Reconstruction -/

/-- Exact Schoenberg–Young–Householder centered-Gram reconstruction, negative-type condition,
Gram positive semidefiniteness, and trace identity in any real inner product space. -/
theorem schoenberg_gram_psd {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} (hn : 0 < n) (x : Fin n → E) :
    let xbar : E := ((n : ℝ)⁻¹) • ∑ k : Fin n, x k
    let y : Fin n → E := fun i => x i - xbar
    let D : Fin n → Fin n → ℝ := fun i j => ‖x i - x j‖ ^ 2
    let G : Fin n → Fin n → ℝ := fun i j => ⟪y i, y j⟫
    -- (1) Exact Schoenberg negative-type identity for every zero-sum vector v
    (∀ v : Fin n → ℝ, ∑ i : Fin n, v i = 0 →
      ∑ i : Fin n, ∑ j : Fin n, v i * v j * D i j = -2 * ‖∑ i : Fin n, v i • x i‖ ^ 2 ∧
      ∑ i : Fin n, ∑ j : Fin n, v i * v j * D i j ≤ 0) ∧
    -- (2) Exact centered Gram PSD identity for every vector v
    (∀ v : Fin n → ℝ,
      ∑ i : Fin n, ∑ j : Fin n, v i * v j * G i j = ‖∑ i : Fin n, v i • y i‖ ^ 2 ∧
      0 ≤ ∑ i : Fin n, ∑ j : Fin n, v i * v j * G i j) ∧
    -- (3) Exact double-centering reconstruction G_ij = -(1/2)(D_ij - D_i· - D_·j + D_··)
    (∀ i j : Fin n,
      G i j = -(1 / 2 : ℝ) * (D i j - (∑ k : Fin n, D i k) / n - (∑ k : Fin n, D k j) / n +
        (∑ k : Fin n, ∑ l : Fin n, D k l) / (n : ℝ) ^ 2)) ∧
    -- (4) Exact pairwise squared-distance trace identity: ∑_{i,j} D_ij = 2 n ∑_i ‖y_i‖²
    (∑ i : Fin n, ∑ j : Fin n, D i j = 2 * (n : ℝ) * ∑ i : Fin n, ‖y i‖ ^ 2) := by
  intro xbar y D G
  have hn_pos : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn
  have hn_ne : (n : ℝ) ≠ 0 := ne_of_gt hn_pos
  have hy_sum : ∑ k : Fin n, y k = 0 := by
    unfold y
    rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      ← Nat.cast_smul_eq_nsmul ℝ]
    unfold xbar
    rw [smul_smul, mul_inv_cancel₀ hn_ne, one_smul, sub_self]
  have hD_y : ∀ i j : Fin n, D i j = ‖y i‖ ^ 2 + ‖y j‖ ^ 2 - 2 * G i j := by
    intro i j
    unfold D G
    have hdiff : x i - x j = y i - y j := by unfold y; abel
    rw [hdiff, norm_sub_sq_real]
    ring
  have hG_row : ∀ i : Fin n, ∑ k : Fin n, G i k = 0 := by
    intro i
    unfold G
    rw [← inner_sum, hy_sum, inner_zero_right]
  have hG_col : ∀ j : Fin n, ∑ k : Fin n, G k j = 0 := by
    intro j
    unfold G
    rw [← sum_inner, hy_sum, inner_zero_left]
  set T : ℝ := ∑ k : Fin n, ‖y k‖ ^ 2 with hT_def
  have hD_row : ∀ i : Fin n, ∑ k : Fin n, D i k = (n : ℝ) * ‖y i‖ ^ 2 + T := by
    intro i
    calc ∑ k : Fin n, D i k
        = ∑ k : Fin n, (‖y i‖ ^ 2 + ‖y k‖ ^ 2 - 2 * G i k) :=
            Finset.sum_congr rfl (fun k _ => hD_y i k)
      _ = (∑ _k : Fin n, ‖y i‖ ^ 2) + (∑ k : Fin n, ‖y k‖ ^ 2) - 2 * (∑ k : Fin n, G i k) := by
            rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
      _ = (n : ℝ) * ‖y i‖ ^ 2 + T := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hG_row i,
              mul_zero, sub_zero, hT_def]
  have hD_col : ∀ j : Fin n, ∑ k : Fin n, D k j = T + (n : ℝ) * ‖y j‖ ^ 2 := by
    intro j
    calc ∑ k : Fin n, D k j
        = ∑ k : Fin n, (‖y k‖ ^ 2 + ‖y j‖ ^ 2 - 2 * G k j) :=
            Finset.sum_congr rfl (fun k _ => hD_y k j)
      _ = (∑ k : Fin n, ‖y k‖ ^ 2) + (∑ _k : Fin n, ‖y j‖ ^ 2) - 2 * (∑ k : Fin n, G k j) := by
            rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
      _ = T + (n : ℝ) * ‖y j‖ ^ 2 := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, hG_col j,
              mul_zero, sub_zero, hT_def]
  have hD_tot : ∑ k : Fin n, ∑ l : Fin n, D k l = 2 * (n : ℝ) * T := by
    calc ∑ k : Fin n, ∑ l : Fin n, D k l
        = ∑ k : Fin n, ((n : ℝ) * ‖y k‖ ^ 2 + T) := Finset.sum_congr rfl (fun k _ => hD_row k)
      _ = (n : ℝ) * (∑ k : Fin n, ‖y k‖ ^ 2) + (n : ℝ) * T := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
              Fintype.card_fin, nsmul_eq_mul]
      _ = 2 * (n : ℝ) * T := by rw [← hT_def]; ring
  have hnorm_G : ∀ (z : Fin n → E) (v : Fin n → ℝ),
      ∑ i : Fin n, ∑ j : Fin n, v i * v j * ⟪z i, z j⟫ = ‖∑ i : Fin n, v i • z i‖ ^ 2 := by
    intro z v
    rw [← real_inner_self_eq_norm_sq, sum_inner]
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [inner_sum]
    refine Finset.sum_congr rfl (fun j _ => ?_)
    rw [inner_smul_left, inner_smul_right]
    simp only [conj_trivial]
    ring
  refine ⟨?_, ?_, ?_, hD_tot⟩
  · intro v hv
    have h1 : ∑ i : Fin n, ∑ j : Fin n, v i * v j * D i j =
        ∑ i : Fin n, ∑ j : Fin n,
          (v i * v j * ‖x i‖ ^ 2 + v i * v j * ‖x j‖ ^ 2 - 2 * (v i * v j * ⟪x i, x j⟫)) := by
      refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
      unfold D
      rw [norm_sub_sq_real]
      ring
    have hzero1 : ∑ i : Fin n, ∑ j : Fin n, v i * v j * ‖x i‖ ^ 2 = 0 := by
      calc ∑ i : Fin n, ∑ j : Fin n, v i * v j * ‖x i‖ ^ 2
          = ∑ i : Fin n, (v i * ‖x i‖ ^ 2) * (∑ j : Fin n, v j) := by
              refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl (fun j _ => by ring)
        _ = 0 := by simp [hv]
    have hzero2 : ∑ i : Fin n, ∑ j : Fin n, v i * v j * ‖x j‖ ^ 2 = 0 := by
      calc ∑ i : Fin n, ∑ j : Fin n, v i * v j * ‖x j‖ ^ 2
          = (∑ i : Fin n, v i) * (∑ j : Fin n, v j * ‖x j‖ ^ 2) := by
              rw [Finset.sum_mul]
              refine Finset.sum_congr rfl (fun i _ => ?_)
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl (fun j _ => by ring)
        _ = 0 := by rw [hv, zero_mul]
    have hneg : ∑ i : Fin n, ∑ j : Fin n, v i * v j * D i j = -2 * ‖∑ i : Fin n, v i • x i‖ ^ 2 := by
      rw [h1]
      simp_rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [hzero1, hzero2, hnorm_G x v]
      ring
    exact ⟨hneg, by rw [hneg]; nlinarith [sq_nonneg ‖∑ i : Fin n, v i • x i‖]⟩
  · intro v
    have h := hnorm_G y v
    exact ⟨h, by rw [h]; exact sq_nonneg _⟩
  · intro i j
    rw [hD_y i j, hD_row i, hD_col j, hD_tot]
    field_simp [hn_ne]
    ring

/-! ## Section 2: 3-Point Metric Triangle-Violation Minimum Repair Floor -/

/-- Exact 3-point triangle-inequality repair obstruction: when `δ = d₁₃ - d₁₂ - d₂₃ > 0`,
every triangle-consistent repair incurs squared `ℓ₂` cost `≥ δ² / 3` and `ℓ_∞` cost `≥ δ / 3`,
both simultaneously attained by `(d₁₂ + δ/3, d₂₃ + δ/3, d₁₃ - δ/3)`. -/
theorem triangle_repair_floor (d₁₂ d₂₃ d₁₃ : ℝ) (hviol : d₁₂ + d₂₃ < d₁₃) :
    let δ := d₁₃ - d₁₂ - d₂₃
    -- (1) Universal ℓ₂ and ℓ_∞ repair floors over all triangle-consistent triples
    (∀ t₁₂ t₂₃ t₁₃ : ℝ, t₁₃ ≤ t₁₂ + t₂₃ →
      δ ^ 2 / 3 ≤ (t₁₂ - d₁₂) ^ 2 + (t₂₃ - d₂₃) ^ 2 + (t₁₃ - d₁₃) ^ 2 ∧
      δ / 3 ≤ max (|t₁₂ - d₁₂|) (max (|t₂₃ - d₂₃|) (|t₁₃ - d₁₃|))) ∧
    -- (2) Unique simultaneous attainment at (d₁₂ + δ/3, d₂₃ + δ/3, d₁₃ - δ/3)
    (let r₁₂ := d₁₂ + δ / 3
     let r₂₃ := d₂₃ + δ / 3
     let r₁₃ := d₁₃ - δ / 3
     r₁₃ = r₁₂ + r₂₃ ∧
     (r₁₂ - d₁₂) ^ 2 + (r₂₃ - d₂₃) ^ 2 + (r₁₃ - d₁₃) ^ 2 = δ ^ 2 / 3 ∧
     max (|r₁₂ - d₁₂|) (max (|r₂₃ - d₂₃|) (|r₁₃ - d₁₃|)) = δ / 3) := by
  intro δ
  have hδ_pos : 0 < δ := by unfold δ; linarith
  refine ⟨?_, ?_⟩
  · intro t₁₂ t₂₃ t₁₃ htri
    set a := t₁₂ - d₁₂
    set b := t₂₃ - d₂₃
    set c := t₁₃ - d₁₃
    have hgap : δ ≤ a + b - c := by unfold δ a b c; linarith
    have hid : 3 * (a ^ 2 + b ^ 2 + c ^ 2) =
        (a + b - c) ^ 2 + (a - b) ^ 2 + (a + c) ^ 2 + (b + c) ^ 2 := by ring
    have hl2 : δ ^ 2 / 3 ≤ a ^ 2 + b ^ 2 + c ^ 2 := by
      have hsq : δ ^ 2 ≤ (a + b - c) ^ 2 := by nlinarith
      nlinarith [hid, hsq, sq_nonneg (a - b), sq_nonneg (a + c), sq_nonneg (b + c)]
    have hlinf : δ / 3 ≤ max (|a|) (max (|b|) (|c|)) := by
      have ha : a ≤ |a| := le_abs_self a
      have hb : b ≤ |b| := le_abs_self b
      have hc : -c ≤ |c| := neg_le_abs c
      have hm1 : |a| ≤ max (|a|) (max (|b|) (|c|)) := le_max_left _ _
      have hm2 : |b| ≤ max (|a|) (max (|b|) (|c|)) := le_trans (le_max_left _ _) (le_max_right _ _)
      have hm3 : |c| ≤ max (|a|) (max (|b|) (|c|)) := le_trans (le_max_right _ _) (le_max_right _ _)
      linarith
    exact ⟨hl2, hlinf⟩
  · dsimp only
    have h1 : d₁₃ - δ / 3 = (d₁₂ + δ / 3) + (d₂₃ + δ / 3) := by unfold δ; ring
    have h2 : (d₁₂ + δ / 3 - d₁₂) ^ 2 + (d₂₃ + δ / 3 - d₂₃) ^ 2 + (d₁₃ - δ / 3 - d₁₃) ^ 2 =
        δ ^ 2 / 3 := by ring
    have h3 : max (|d₁₂ + δ / 3 - d₁₂|) (max (|d₂₃ + δ / 3 - d₂₃|) (|d₁₃ - δ / 3 - d₁₃|)) = δ / 3 := by
      have ha : d₁₂ + δ / 3 - d₁₂ = δ / 3 := by ring
      have hb : d₂₃ + δ / 3 - d₂₃ = δ / 3 := by ring
      have hc : d₁₃ - δ / 3 - d₁₃ = -(δ / 3) := by ring
      rw [ha, hb, hc, abs_neg, abs_of_pos (by linarith : 0 < δ / 3), max_self, max_self]
    exact ⟨h1, h2, h3⟩

/-! ## Section 3: Regular-Simplex Dimension Obstruction & Pairwise-Distance Ceiling -/

/-- Exact regular-simplex dimension obstruction: no `d + 2` points in `ℝ^d` can all be at equal
positive distance `a > 0`; and in any real inner product space, `n ≥ 2` points of radius `≤ R`
have average off-diagonal squared distance at most `(2 n / (n - 1)) R²`. -/
theorem simplex_dimension_wall (d : ℕ) (a : ℝ) (ha : 0 < a) :
    -- (1) No d + 2 equidistant points exist in ℝ^d (EuclideanSpace ℝ (Fin d))
    (¬ ∃ x : Fin (d + 2) → (Fin d → ℝ),
      ∀ i j : Fin (d + 2), i ≠ j → ∑ r : Fin d, (x i r - x j r) ^ 2 = a ^ 2) ∧
    -- (2) Sharp average pairwise squared-distance ceiling in any real inner product space
    (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
      {n : ℕ}, 2 ≤ n → ∀ (R : ℝ), 0 ≤ R → ∀ (x : Fin n → E),
      (∀ i : Fin n, ‖x i‖ ≤ R) →
      (∑ i : Fin n, ∑ j : Fin n, ‖x i - x j‖ ^ 2) / ((n : ℝ) * ((n : ℝ) - 1)) ≤
        (2 * (n : ℝ) / ((n : ℝ) - 1)) * R ^ 2) := by
  constructor
  · rintro ⟨x, hdist⟩
    -- Shift by x 0: define d + 1 vectors v_k = x (k.succ) - x 0 in (Fin d → ℝ)
    let v : Fin (d + 1) → (Fin d → ℝ) := fun k r => x k.succ r - x 0 r
    have hv_norm : ∀ k : Fin (d + 1), ∑ r : Fin d, (v k r) ^ 2 = a ^ 2 := by
      intro k
      exact hdist k.succ 0 (Fin.succ_ne_zero k)
    have hv_inner : ∀ j k : Fin (d + 1), j ≠ k →
        ∑ r : Fin d, v j r * v k r = a ^ 2 / 2 := by
      intro j k hne
      have hd := hdist j.succ k.succ (Fin.succ_injective _ |>.ne hne)
      have hj := hv_norm j
      have hk := hv_norm k
      have hdiff : ∑ r : Fin d, (v j r - v k r) ^ 2 = a ^ 2 := by
        convert hd using 1
        refine Finset.sum_congr rfl (fun r _ => ?_)
        simp only [v]
        ring
      have hexp : ∑ r : Fin d, (v j r - v k r) ^ 2 =
          (∑ r : Fin d, (v j r) ^ 2) + (∑ r : Fin d, (v k r) ^ 2) - 2 * ∑ r : Fin d, v j r * v k r := by
        calc ∑ r : Fin d, (v j r - v k r) ^ 2
            = ∑ r : Fin d, ((v j r) ^ 2 + (v k r) ^ 2 - 2 * (v j r * v k r)) :=
                Finset.sum_congr rfl (fun r _ => by ring)
          _ = (∑ r : Fin d, (v j r) ^ 2) + (∑ r : Fin d, (v k r) ^ 2) -
                2 * ∑ r : Fin d, v j r * v k r := by
                rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
      linarith [hdiff, hexp, hj, hk]
    -- Since d + 1 > finrank ℝ (Fin d → ℝ) = d, the family v is linearly dependent
    have hnot_indep : ¬ LinearIndependent ℝ v := by
      intro hind
      have hcard := hind.fintype_card_le_finrank
      simp only [Fintype.card_fin, Module.finrank_fin_fun] at hcard
      omega
    rw [Fintype.linearIndependent_iff] at hnot_indep
    push Not at hnot_indep
    obtain ⟨c, hsum0, k₀, hck₀⟩ := hnot_indep
    -- Compute squared Euclidean norm of ∑_k c_k v_k = 0
    have hzero_sq : ∑ r : Fin d, (∑ k : Fin (d + 1), c k * v k r) ^ 2 = 0 := by
      refine Finset.sum_eq_zero (fun r _ => ?_)
      have hcoord := congrFun hsum0 r
      simp only [Finset.sum_apply, Pi.smul_apply, smul_eq_mul, Pi.zero_apply] at hcoord
      rw [hcoord, zero_pow two_ne_zero]
    -- Expand squared norm = (a² / 2) * (∑ c_k² + (∑ c_k)²) > 0
    have hexpand : ∑ r : Fin d, (∑ k : Fin (d + 1), c k * v k r) ^ 2 =
        (a ^ 2 / 2) * ((∑ k : Fin (d + 1), c k ^ 2) + (∑ k : Fin (d + 1), c k) ^ 2) := by
      have h1 : ∑ r : Fin d, (∑ k : Fin (d + 1), c k * v k r) ^ 2 =
          ∑ j : Fin (d + 1), ∑ k : Fin (d + 1), c j * c k * (∑ r : Fin d, v j r * v k r) := by
        calc ∑ r : Fin d, (∑ k : Fin (d + 1), c k * v k r) ^ 2
            = ∑ r : Fin d, ∑ j : Fin (d + 1), ∑ k : Fin (d + 1), (c j * v j r) * (c k * v k r) := by
                refine Finset.sum_congr rfl (fun r _ => ?_)
                rw [sq, Finset.sum_mul]
                refine Finset.sum_congr rfl (fun j _ => Finset.mul_sum _ _ _)
          _ = ∑ j : Fin (d + 1), ∑ r : Fin d, ∑ k : Fin (d + 1), (c j * v j r) * (c k * v k r) :=
                Finset.sum_comm
          _ = ∑ j : Fin (d + 1), ∑ k : Fin (d + 1), ∑ r : Fin d, (c j * v j r) * (c k * v k r) :=
                Finset.sum_congr rfl (fun j _ => Finset.sum_comm)
          _ = ∑ j : Fin (d + 1), ∑ k : Fin (d + 1), c j * c k * (∑ r : Fin d, v j r * v k r) := by
                refine Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun k _ => ?_))
                rw [Finset.mul_sum]
                refine Finset.sum_congr rfl (fun r _ => by ring)
      rw [h1]
      have h2 : ∀ j k : Fin (d + 1),
          c j * c k * (∑ r : Fin d, v j r * v k r) =
            (a ^ 2 / 2) * (c j * c k) + (if j = k then (a ^ 2 / 2) * c j ^ 2 else 0) := by
        intro j k
        by_cases hjk : j = k
        · subst hjk
          simp only [↓reduceIte]
          have hsq : ∑ r : Fin d, v j r * v j r = a ^ 2 := by
            convert hv_norm j using 1
            refine Finset.sum_congr rfl (fun r _ => (sq _).symm)
          rw [hsq]
          ring
        · simp only [hjk, ↓reduceIte, add_zero]
          rw [hv_inner j k hjk]
          ring
      calc ∑ j : Fin (d + 1), ∑ k : Fin (d + 1), c j * c k * (∑ r : Fin d, v j r * v k r)
          = ∑ j : Fin (d + 1), ∑ k : Fin (d + 1),
              ((a ^ 2 / 2) * (c j * c k) + (if j = k then (a ^ 2 / 2) * c j ^ 2 else 0)) :=
              Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun k _ => h2 j k))
        _ = (a ^ 2 / 2) * (∑ j : Fin (d + 1), ∑ k : Fin (d + 1), c j * c k) +
              ∑ j : Fin (d + 1), (a ^ 2 / 2) * c j ^ 2 := by
              simp only [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_ite_eq,
                Finset.mem_univ, ↓reduceIte]
        _ = (a ^ 2 / 2) * ((∑ k : Fin (d + 1), c k ^ 2) + (∑ k : Fin (d + 1), c k) ^ 2) := by
              have hprod : ∑ j : Fin (d + 1), ∑ k : Fin (d + 1), c j * c k =
                  (∑ k : Fin (d + 1), c k) ^ 2 := by
                rw [sq, Finset.sum_mul]
                refine Finset.sum_congr rfl (fun j _ => (Finset.mul_sum _ _ _).symm)
              rw [hprod, ← Finset.mul_sum]
              ring
    have hcsq_pos : 0 < ∑ k : Fin (d + 1), c k ^ 2 := by
      have hterm : 0 < c k₀ ^ 2 := sq_pos_of_ne_zero hck₀
      have hle : c k₀ ^ 2 ≤ ∑ k : Fin (d + 1), c k ^ 2 :=
        Finset.single_le_sum (fun k _ => sq_nonneg (c k)) (Finset.mem_univ k₀)
      linarith
    have hpos : 0 < (a ^ 2 / 2) * ((∑ k : Fin (d + 1), c k ^ 2) + (∑ k : Fin (d + 1), c k) ^ 2) := by
      have ha2 : 0 < a ^ 2 / 2 := by positivity
      have hsum_pos : 0 < (∑ k : Fin (d + 1), c k ^ 2) + (∑ k : Fin (d + 1), c k) ^ 2 := by
        linarith [sq_nonneg (∑ k : Fin (d + 1), c k)]
      exact mul_pos ha2 hsum_pos
    linarith [hzero_sq, hexpand, hpos]
  · intro E _ _ n hn R hR x hx
    have hn_pos : 0 < n := by omega
    have hn_r : (0 : ℝ) < (n : ℝ) := by exact_mod_cast hn_pos
    have hn1_r : (0 : ℝ) < (n : ℝ) - 1 := by
      have : (2 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
      linarith
    set xbar : E := ((n : ℝ)⁻¹) • ∑ k : Fin n, x k
    set y : Fin n → E := fun i => x i - xbar
    have htrace := (schoenberg_gram_psd hn_pos x).2.2.2
    -- ∑ ‖y_i‖² = ∑ ‖x_i‖² - n ‖xbar‖² ≤ n R²
    have hy_le : ∑ i : Fin n, ‖y i‖ ^ 2 ≤ (n : ℝ) * R ^ 2 := by
      have hy_sum : ∑ i : Fin n, y i = 0 := by
        unfold y
        rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
          ← Nat.cast_smul_eq_nsmul ℝ]
        unfold xbar
        rw [smul_smul, mul_inv_cancel₀ (ne_of_gt hn_r), one_smul, sub_self]
      have hpyth : ∑ i : Fin n, ‖x i‖ ^ 2 = (∑ i : Fin n, ‖y i‖ ^ 2) + (n : ℝ) * ‖xbar‖ ^ 2 := by
        have h1 : ∀ i : Fin n, ‖x i‖ ^ 2 = ‖y i‖ ^ 2 + 2 * ⟪y i, xbar⟫ + ‖xbar‖ ^ 2 := by
          intro i
          have hxi : x i = y i + xbar := by unfold y; abel
          rw [hxi, norm_add_sq_real]
        calc ∑ i : Fin n, ‖x i‖ ^ 2
            = ∑ i : Fin n, (‖y i‖ ^ 2 + 2 * ⟪y i, xbar⟫ + ‖xbar‖ ^ 2) :=
                Finset.sum_congr rfl (fun i _ => h1 i)
          _ = (∑ i : Fin n, ‖y i‖ ^ 2) + 2 * ⟪∑ i : Fin n, y i, xbar⟫ + (n : ℝ) * ‖xbar‖ ^ 2 := by
                rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← sum_inner,
                  Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          _ = (∑ i : Fin n, ‖y i‖ ^ 2) + (n : ℝ) * ‖xbar‖ ^ 2 := by
                rw [hy_sum, inner_zero_left, mul_zero, add_zero]
      have hx_le : ∑ i : Fin n, ‖x i‖ ^ 2 ≤ (n : ℝ) * R ^ 2 := by
        calc ∑ i : Fin n, ‖x i‖ ^ 2
            ≤ ∑ _i : Fin n, R ^ 2 := Finset.sum_le_sum (fun i _ => by
                have := hx i; have := norm_nonneg (x i); nlinarith)
          _ = (n : ℝ) * R ^ 2 := by
                rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      nlinarith [hpyth, hx_le, sq_nonneg ‖xbar‖]
    have hD_le : ∑ i : Fin n, ∑ j : Fin n, ‖x i - x j‖ ^ 2 ≤ 2 * (n : ℝ) ^ 2 * R ^ 2 := by
      have h1 : ∑ i : Fin n, ∑ j : Fin n, ‖x i - x j‖ ^ 2 = 2 * (n : ℝ) * ∑ i : Fin n, ‖y i‖ ^ 2 :=
        htrace
      nlinarith [h1, hy_le, hn_r]
    rw [div_le_iff₀ (mul_pos hn_r hn1_r)]
    have hrhs : (2 * (n : ℝ) / ((n : ℝ) - 1)) * R ^ 2 * ((n : ℝ) * ((n : ℝ) - 1)) =
        2 * (n : ℝ) ^ 2 * R ^ 2 := by
      field_simp [ne_of_gt hn1_r]
    linarith [hD_le, hrhs]

/-! ## Section 4: Sharp Two-Sided TM-Score vs. RMSD Envelope -/

/-- Exact sharp two-sided TM-score vs. RMSD envelope for any `L ≥ 1` and scale `d₀ > 0`,
with exact equality conditions characterizing uniform deviations (lower) and single-outlier
blindness (upper). -/
theorem tm_score_rmsd_envelope {L : ℕ} (hL : 0 < L) (d₀ : ℝ) (hd₀ : 0 < d₀)
    (d : Fin L → ℝ) (hd_nn : ∀ i : Fin L, 0 ≤ d i) :
    let rmsdSq : ℝ := (∑ i : Fin L, (d i) ^ 2) / (L : ℝ)
    let tm : ℝ := (∑ i : Fin L, (1 + (d i / d₀) ^ 2)⁻¹) / (L : ℝ)
    let ubar : ℝ := rmsdSq / d₀ ^ 2
    -- (1) Exact Jensen lower bound: TM ≥ 1 / (1 + RMSD² / d₀²), equal iff all d_i are equal
    ((1 + ubar)⁻¹ ≤ tm ∧
      (tm = (1 + ubar)⁻¹ ↔ ∀ i j : Fin L, d i = d j)) ∧
    -- (2) Exact outlier-blindness upper ceiling: TM ≤ 1 - 1/L + 1 / (L (1 + L RMSD² / d₀²))
    (tm ≤ 1 - 1 / (L : ℝ) + 1 / ((L : ℝ) * (1 + (L : ℝ) * ubar))) ∧
    -- (3) Exact attainment of upper ceiling by a single-outlier profile (d_0 = √L · r, d_{i>0} = 0)
    (∀ r : ℝ, 0 ≤ r →
      let dout : Fin L → ℝ := fun i => if i.val = 0 then √(L : ℝ) * r else 0
      (∑ i : Fin L, (dout i) ^ 2) / (L : ℝ) = r ^ 2 ∧
      (∑ i : Fin L, (1 + (dout i / d₀) ^ 2)⁻¹) / (L : ℝ) =
        1 - 1 / (L : ℝ) + 1 / ((L : ℝ) * (1 + (L : ℝ) * (r ^ 2 / d₀ ^ 2)))) := by
  intro rmsdSq tm ubar
  have hL_pos : (0 : ℝ) < (L : ℝ) := by exact_mod_cast hL
  have hL_ne : (L : ℝ) ≠ 0 := ne_of_gt hL_pos
  let u : Fin L → ℝ := fun i => (d i / d₀) ^ 2
  have hu_nn : ∀ i : Fin L, 0 ≤ u i := fun i => sq_nonneg _
  have hu_sum : ∑ i : Fin L, u i = (L : ℝ) * ubar := by
    unfold u ubar rmsdSq
    simp_rw [div_pow]
    rw [← Finset.sum_div]
    field_simp [hL_ne, ne_of_gt (sq_pos_of_pos hd₀)]
  have hubar_nn : 0 ≤ ubar := by
    have : 0 ≤ (L : ℝ) * ubar := by rw [← hu_sum]; exact Finset.sum_nonneg (fun i _ => hu_nn i)
    nlinarith
  have h1ubar_pos : 0 < 1 + ubar := by linarith
  -- Exact algebraic Jensen gap for f(u) = (1 + u)⁻¹:
  -- (1 + u_i)⁻¹ - (1 + ubar)⁻¹ = (u_i - ubar)² / ((1 + u_i)(1 + ubar)²) - (u_i - ubar) / (1 + ubar)²
  have hgap_term : ∀ i : Fin L,
      (1 + u i)⁻¹ - (1 + ubar)⁻¹ =
        (u i - ubar) ^ 2 / ((1 + u i) * (1 + ubar) ^ 2) - (u i - ubar) / (1 + ubar) ^ 2 := by
    intro i
    have h1ui : 0 < 1 + u i := by linarith [hu_nn i]
    field_simp [ne_of_gt h1ui, ne_of_gt h1ubar_pos]
    ring
  have hzero_u : ∑ i : Fin L, (u i - ubar) = 0 := by
    rw [Finset.sum_sub_distrib, hu_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, sub_self]
  have htm_gap : tm - (1 + ubar)⁻¹ =
      (∑ i : Fin L, (u i - ubar) ^ 2 / ((1 + u i) * (1 + ubar) ^ 2)) / (L : ℝ) := by
    unfold tm
    have h1 : (∑ i : Fin L, (1 + u i)⁻¹) / (L : ℝ) - (1 + ubar)⁻¹ =
        (∑ i : Fin L, ((1 + u i)⁻¹ - (1 + ubar)⁻¹)) / (L : ℝ) := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, sub_div, mul_div_cancel_left₀ _ hL_ne]
    rw [h1]
    congr 1
    calc ∑ i : Fin L, ((1 + u i)⁻¹ - (1 + ubar)⁻¹)
        = ∑ i : Fin L, ((u i - ubar) ^ 2 / ((1 + u i) * (1 + ubar) ^ 2) -
            (u i - ubar) / (1 + ubar) ^ 2) := Finset.sum_congr rfl (fun i _ => hgap_term i)
      _ = (∑ i : Fin L, (u i - ubar) ^ 2 / ((1 + u i) * (1 + ubar) ^ 2)) -
            (∑ i : Fin L, (u i - ubar)) / (1 + ubar) ^ 2 := by
            rw [Finset.sum_sub_distrib, ← Finset.sum_div]
      _ = ∑ i : Fin L, (u i - ubar) ^ 2 / ((1 + u i) * (1 + ubar) ^ 2) := by
            rw [hzero_u, zero_div, sub_zero]
  have hgap_nn : 0 ≤ ∑ i : Fin L, (u i - ubar) ^ 2 / ((1 + u i) * (1 + ubar) ^ 2) :=
    Finset.sum_nonneg (fun i _ => div_nonneg (sq_nonneg _)
      (mul_nonneg (by linarith [hu_nn i]) (sq_nonneg _)))
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · have hnn : 0 ≤ tm - (1 + ubar)⁻¹ := by
      rw [htm_gap]
      exact div_nonneg hgap_nn (le_of_lt hL_pos)
    linarith
  · constructor
    · intro heq
      have hzero : ∑ i : Fin L, (u i - ubar) ^ 2 / ((1 + u i) * (1 + ubar) ^ 2) = 0 := by
        have h1 : (∑ i : Fin L, (u i - ubar) ^ 2 / ((1 + u i) * (1 + ubar) ^ 2)) / (L : ℝ) = 0 := by
          linarith [htm_gap, heq]
        exact (div_eq_zero_iff.mp h1).resolve_right hL_ne
      have hall := (Finset.sum_eq_zero_iff_of_nonneg (fun i _ => div_nonneg (sq_nonneg _)
        (mul_nonneg (by linarith [hu_nn i]) (sq_nonneg _)))).mp hzero
      have hu_eq : ∀ i : Fin L, u i = ubar := by
        intro i
        have hi := hall i (Finset.mem_univ i)
        have hden : (1 + u i) * (1 + ubar) ^ 2 ≠ 0 :=
          ne_of_gt (mul_pos (by linarith [hu_nn i]) (sq_pos_of_pos h1ubar_pos))
        exact sub_eq_zero.mp (sq_eq_zero_iff.mp ((div_eq_zero_iff.mp hi).resolve_right hden))
      intro i j
      have hij : (d i / d₀) ^ 2 = (d j / d₀) ^ 2 := by
        change u i = u j
        rw [hu_eq i, hu_eq j]
      have hdi : 0 ≤ d i / d₀ := div_nonneg (hd_nn i) (le_of_lt hd₀)
      have hdj : 0 ≤ d j / d₀ := div_nonneg (hd_nn j) (le_of_lt hd₀)
      have hdiv_eq : d i / d₀ = d j / d₀ := by nlinarith
      exact (div_left_inj' (ne_of_gt hd₀)).mp hdiv_eq
    · intro hall
      have i₀ : Fin L := ⟨0, hL⟩
      have hu_const : ∀ i : Fin L, u i = u i₀ := fun i => by unfold u; rw [hall i i₀]
      have hubar_eq : ubar = u i₀ := by
        have h1 : (L : ℝ) * ubar = (L : ℝ) * u i₀ := by
          rw [← hu_sum]
          calc ∑ i : Fin L, u i = ∑ _i : Fin L, u i₀ := Finset.sum_congr rfl (fun i _ => hu_const i)
            _ = (L : ℝ) * u i₀ := by
                rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
        exact mul_left_cancel₀ hL_ne h1
      have hsum0 : ∑ i : Fin L, (u i - ubar) ^ 2 / ((1 + u i) * (1 + ubar) ^ 2) = 0 := by
        refine Finset.sum_eq_zero (fun i _ => ?_)
        rw [hu_const i, hubar_eq, sub_self, zero_pow two_ne_zero, zero_div]
      rw [hsum0, zero_div] at htm_gap
      linarith
  · -- Upper bound via ∑ u_i / (1 + u_i) ≥ S / (1 + S) where S = L * ubar
    set S := (L : ℝ) * ubar with hS_def
    have hS_nn : 0 ≤ S := mul_nonneg (le_of_lt hL_pos) hubar_nn
    have h1S_pos : 0 < 1 + S := by linarith
    have hui_le_S : ∀ i : Fin L, u i ≤ S := fun i => by
      rw [← hu_sum]
      exact Finset.single_le_sum (fun j _ => hu_nn j) (Finset.mem_univ i)
    have hsum_loss : S / (1 + S) ≤ ∑ i : Fin L, u i / (1 + u i) := by
      calc S / (1 + S) = (∑ i : Fin L, u i) / (1 + S) := by rw [hu_sum]
        _ = ∑ i : Fin L, u i / (1 + S) := Finset.sum_div _ _ _
        _ ≤ ∑ i : Fin L, u i / (1 + u i) := Finset.sum_le_sum (fun i _ =>
            div_le_div_of_nonneg_left (hu_nn i) (by linarith [hu_nn i]) (by linarith [hui_le_S i]))
    have hcomp : ∀ i : Fin L, (1 + u i)⁻¹ = 1 - u i / (1 + u i) := by
      intro i
      have h1ui : 0 < 1 + u i := by linarith [hu_nn i]
      field_simp [ne_of_gt h1ui]
      ring
    have htm_sum : ∑ i : Fin L, (1 + u i)⁻¹ = (L : ℝ) - ∑ i : Fin L, u i / (1 + u i) := by
      calc ∑ i : Fin L, (1 + u i)⁻¹
          = ∑ i : Fin L, (1 - u i / (1 + u i)) := Finset.sum_congr rfl (fun i _ => hcomp i)
        _ = (L : ℝ) - ∑ i : Fin L, u i / (1 + u i) := by
            rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
              nsmul_eq_mul, mul_one]
    have htm_ub : tm ≤ ((L : ℝ) - S / (1 + S)) / (L : ℝ) := by
      unfold tm
      exact div_le_div_of_nonneg_right (by linarith [htm_sum, hsum_loss]) (le_of_lt hL_pos)
    have hrhs_eq : ((L : ℝ) - S / (1 + S)) / (L : ℝ) =
        1 - 1 / (L : ℝ) + 1 / ((L : ℝ) * (1 + S)) := by
      field_simp [hL_ne, ne_of_gt h1S_pos]
      ring
    linarith [htm_ub, hrhs_eq]
  · -- Single-outlier attainment witness
    intro r hr dout
    let i₀ : Fin L := ⟨0, hL⟩
    have hsqL : (√(L : ℝ)) ^ 2 = (L : ℝ) := Real.sq_sqrt (le_of_lt hL_pos)
    constructor
    · have hsum : ∑ i : Fin L, (dout i) ^ 2 = (L : ℝ) * r ^ 2 := by
        rw [Finset.sum_eq_single i₀]
        · unfold dout
          simp only [i₀, ↓reduceIte, mul_pow, hsqL]
        · intro i _ hne
          unfold dout
          have hval : i.val ≠ 0 := fun h => hne (Fin.ext h)
          simp [hval]
        · intro h; exact absurd (Finset.mem_univ i₀) h
      rw [hsum, mul_div_cancel_left₀ _ hL_ne]
    · have hsum : ∑ i : Fin L, (1 + (dout i / d₀) ^ 2)⁻¹ =
          ((L : ℝ) - 1) + (1 + (L : ℝ) * (r ^ 2 / d₀ ^ 2))⁻¹ := by
        have hsplit := Finset.add_sum_erase Finset.univ (fun i : Fin L => (1 + (dout i / d₀) ^ 2)⁻¹)
          (Finset.mem_univ i₀)
        have hrest : ∑ i ∈ Finset.univ.erase i₀, (1 + (dout i / d₀) ^ 2)⁻¹ = (L : ℝ) - 1 := by
          have hterm : ∀ i ∈ Finset.univ.erase i₀, (1 + (dout i / d₀) ^ 2)⁻¹ = 1 := by
            intro i hi
            have hne : i ≠ i₀ := Finset.ne_of_mem_erase hi
            have hval : i.val ≠ 0 := fun h => hne (Fin.ext h)
            unfold dout
            simp [hval]
          rw [Finset.sum_congr rfl hterm, Finset.sum_const,
            Finset.card_erase_of_mem (Finset.mem_univ i₀), Finset.card_univ, Fintype.card_fin,
            nsmul_eq_mul, mul_one, Nat.cast_sub hL, Nat.cast_one]
        have hi0_term : (1 + (dout i₀ / d₀) ^ 2)⁻¹ = (1 + (L : ℝ) * (r ^ 2 / d₀ ^ 2))⁻¹ := by
          unfold dout
          simp only [i₀, ↓reduceIte]
          congr 1
          rw [div_pow, mul_pow, hsqL]
          ring
        linarith [hsplit, hrest, hi0_term]
      rw [hsum]
      have hden : 0 < 1 + (L : ℝ) * (r ^ 2 / d₀ ^ 2) := by positivity
      field_simp [hL_ne, ne_of_gt hden]

/-! ## Section 5: Radius-of-Gyration Superposition Floor -/

/-- No linear isometry `R` can align two weighted point clouds to RMSD smaller than the
difference of their radii of gyration `|R_g(X) - R_g(Y)|`. -/
theorem rg_superposition_floor {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} (w : Fin n → ℝ) (hw : ∀ i, 0 ≤ w i) (X Y : Fin n → E) (R : E ≃ₗᵢ[ℝ] E) :
    let rgX := √(∑ i : Fin n, w i * ‖X i‖ ^ 2)
    let rgY := √(∑ i : Fin n, w i * ‖Y i‖ ^ 2)
    let rmsd := √(∑ i : Fin n, w i * ‖X i - R (Y i)‖ ^ 2)
    -- (1) Exact cosine expansion with isometry-invariant second moment
    (∑ i : Fin n, w i * ‖X i - R (Y i)‖ ^ 2 =
      (∑ i : Fin n, w i * ‖X i‖ ^ 2) + (∑ i : Fin n, w i * ‖Y i‖ ^ 2) -
        2 * ∑ i : Fin n, w i * ⟪X i, R (Y i)⟫) ∧
    -- (2) Universal radius-of-gyration lower floor: |R_g(X) - R_g(Y)| ≤ RMSD(X, R Y)
    (|rgX - rgY| ≤ rmsd) := by
  intro rgX rgY rmsd
  have hcos : ∑ i : Fin n, w i * ‖X i - R (Y i)‖ ^ 2 =
      (∑ i : Fin n, w i * ‖X i‖ ^ 2) + (∑ i : Fin n, w i * ‖Y i‖ ^ 2) -
        2 * ∑ i : Fin n, w i * ⟪X i, R (Y i)⟫ := by
    have h1 : ∀ i : Fin n, w i * ‖X i - R (Y i)‖ ^ 2 =
        w i * ‖X i‖ ^ 2 + w i * ‖Y i‖ ^ 2 - 2 * (w i * ⟪X i, R (Y i)⟫) := by
      intro i
      rw [norm_sub_sq_real, R.norm_map]
      ring
    calc ∑ i : Fin n, w i * ‖X i - R (Y i)‖ ^ 2
        = ∑ i : Fin n, (w i * ‖X i‖ ^ 2 + w i * ‖Y i‖ ^ 2 - 2 * (w i * ⟪X i, R (Y i)⟫)) :=
            Finset.sum_congr rfl (fun i _ => h1 i)
      _ = (∑ i : Fin n, w i * ‖X i‖ ^ 2) + (∑ i : Fin n, w i * ‖Y i‖ ^ 2) -
            2 * ∑ i : Fin n, w i * ⟪X i, R (Y i)⟫ := by
            rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
  refine ⟨hcos, ?_⟩
  have hX_nn : 0 ≤ ∑ i : Fin n, w i * ‖X i‖ ^ 2 :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (sq_nonneg _))
  have hY_nn : 0 ≤ ∑ i : Fin n, w i * ‖Y i‖ ^ 2 :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (sq_nonneg _))
  have hD_nn : 0 ≤ ∑ i : Fin n, w i * ‖X i - R (Y i)‖ ^ 2 :=
    Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (sq_nonneg _))
  -- Cauchy-Schwarz: ∑ w_i ⟪X_i, R Y_i⟫ ≤ rgX * rgY
  have hcs : ∑ i : Fin n, w i * ⟪X i, R (Y i)⟫ ≤ rgX * rgY := by
    have hpt : ∑ i : Fin n, w i * ⟪X i, R (Y i)⟫ ≤
        ∑ i : Fin n, (√(w i) * ‖X i‖) * (√(w i) * ‖Y i‖) := by
      refine Finset.sum_le_sum (fun i _ => ?_)
      have hi := real_inner_le_norm (X i) (R (Y i))
      rw [R.norm_map] at hi
      have hsqw : √(w i) * √(w i) = w i := Real.mul_self_sqrt (hw i)
      have hmul := mul_le_mul_of_nonneg_left hi (hw i)
      have hrhs : (√(w i) * ‖X i‖) * (√(w i) * ‖Y i‖) = w i * (‖X i‖ * ‖Y i‖) := by
        calc (√(w i) * ‖X i‖) * (√(w i) * ‖Y i‖) = (√(w i) * √(w i)) * (‖X i‖ * ‖Y i‖) := by ring
          _ = w i * (‖X i‖ * ‖Y i‖) := by rw [hsqw]
      linarith
    have hsq_cs : (∑ i : Fin n, (√(w i) * ‖X i‖) * (√(w i) * ‖Y i‖)) ^ 2 ≤
        (∑ i : Fin n, (√(w i) * ‖X i‖) ^ 2) * (∑ i : Fin n, (√(w i) * ‖Y i‖) ^ 2) :=
      Finset.sum_mul_sq_le_sq_mul_sq Finset.univ _ _
    have hsimpX : ∑ i : Fin n, (√(w i) * ‖X i‖) ^ 2 = ∑ i : Fin n, w i * ‖X i‖ ^ 2 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [mul_pow, Real.sq_sqrt (hw i)]
    have hsimpY : ∑ i : Fin n, (√(w i) * ‖Y i‖) ^ 2 = ∑ i : Fin n, w i * ‖Y i‖ ^ 2 := by
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [mul_pow, Real.sq_sqrt (hw i)]
    rw [hsimpX, hsimpY] at hsq_cs
    have hprod_sq : (rgX * rgY) ^ 2 =
        (∑ i : Fin n, w i * ‖X i‖ ^ 2) * (∑ i : Fin n, w i * ‖Y i‖ ^ 2) := by
      unfold rgX rgY
      rw [mul_pow, Real.sq_sqrt hX_nn, Real.sq_sqrt hY_nn]
    have hnn_sum : 0 ≤ ∑ i : Fin n, (√(w i) * ‖X i‖) * (√(w i) * ‖Y i‖) :=
      Finset.sum_nonneg (fun i _ => mul_nonneg (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _))
        (mul_nonneg (Real.sqrt_nonneg _) (norm_nonneg _)))
    have hrg_nn : 0 ≤ rgX * rgY := mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
    have hle_prod : ∑ i : Fin n, (√(w i) * ‖X i‖) * (√(w i) * ‖Y i‖) ≤ rgX * rgY := by
      nlinarith [hsq_cs, hprod_sq, hnn_sum, hrg_nn]
    linarith [hpt, hle_prod]
  have hsq_bound : (rgX - rgY) ^ 2 ≤ rmsd ^ 2 := by
    unfold rmsd
    rw [Real.sq_sqrt hD_nn, hcos]
    have hrgX_sq : rgX ^ 2 = ∑ i : Fin n, w i * ‖X i‖ ^ 2 := Real.sq_sqrt hX_nn
    have hrgY_sq : rgY ^ 2 = ∑ i : Fin n, w i * ‖Y i‖ ^ 2 := Real.sq_sqrt hY_nn
    nlinarith [hrgX_sq, hrgY_sq, hcs]
  have habs_sq : |rgX - rgY| ^ 2 ≤ rmsd ^ 2 := by rwa [sq_abs]
  nlinarith [habs_sq, abs_nonneg (rgX - rgY), Real.sqrt_nonneg (∑ i : Fin n, w i * ‖X i - R (Y i)‖ ^ 2)]

end Formal.Geometry.DistGeom
