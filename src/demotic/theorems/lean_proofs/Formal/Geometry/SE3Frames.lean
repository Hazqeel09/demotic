import Mathlib

/-!
# SE(3) Local-Frame Equivariance, FAPE Invariance, Chirality Breaking, and 2D Pair Obstructions

Formalizes exact rigid-frame geometry and representation barriers:
1. SE(3) semidirect-product action, inverse, and Euclidean distance preservation;
2. Frame-Aligned Point Error (FAPE) exact invariance under proper rigid motions SE(3);
3. Determinant chirality-breaking law: improper isometries (`det Q = -1`) strictly negate
   every non-coplanar signed volume, whereas proper rotations (`det Q = 1`) preserve it;
4. Invariant Point Attention (IPA) exact SE(3)-equivariance of frame-weighted point updates;
5. Exact 2D pairwise vs. 1D additive representation bottleneck (Monge cross-difference floor).
-/

open scoped BigOperators
open Finset

namespace Formal.Geometry.SE3Frames

/-- Euclidean squared norm on `Fin d → ℝ`. -/
def sqNorm {d : ℕ} (x : Fin d → ℝ) : ℝ := ∑ i : Fin d, (x i) ^ 2

/-- Action of a rigid frame `(R, t)` on a point `x : Fin d → ℝ`: `R *ᵥ x + t`. -/
def applyFrame {d : ℕ} (R : Matrix (Fin d) (Fin d) ℝ) (t x : Fin d → ℝ) : Fin d → ℝ :=
  R.mulVec x + t

/-- Inverse rigid-frame action `(Rᵀ, -Rᵀ t)` mapping global point `x` to local frame coords:
`Rᵀ *ᵥ (x - t)`. -/
def applyFrameInv {d : ℕ} (R : Matrix (Fin d) (Fin d) ℝ) (t x : Fin d → ℝ) : Fin d → ℝ :=
  R.transpose.mulVec (x - t)

/-- Composition of two rigid frames `(R₁, t₁) ∘ (R₂, t₂) = (R₁ R₂, R₁ t₂ + t₁)`. -/
def compFrame {d : ℕ} (R₁ : Matrix (Fin d) (Fin d) ℝ) (t₁ : Fin d → ℝ)
    (R₂ : Matrix (Fin d) (Fin d) ℝ) (t₂ : Fin d → ℝ) :
    Matrix (Fin d) (Fin d) ℝ × (Fin d → ℝ) :=
  (R₁ * R₂, R₁.mulVec t₂ + t₁)

/-- Helper: orthogonal matrix `Rᵀ R = 1` preserves Euclidean squared norm `‖R v‖² = ‖v‖²`. -/
lemma orth_preserves_sqNorm {d : ℕ} (R : Matrix (Fin d) (Fin d) ℝ)
    (hR : R.transpose * R = 1) (v : Fin d → ℝ) :
    sqNorm (R.mulVec v) = sqNorm v := by
  unfold sqNorm
  have hdot : ∀ u w : Fin d → ℝ, ∑ i : Fin d, u i * w i = u ⬝ᵥ w := fun _ _ => rfl
  have hsq : ∀ u : Fin d → ℝ, ∑ i : Fin d, (u i) ^ 2 = u ⬝ᵥ u := fun u => by
    simp only [dotProduct]
    exact Finset.sum_congr rfl fun i _ => sq (u i)
  rw [hsq, hsq]
  calc
    R.mulVec v ⬝ᵥ R.mulVec v = v ⬝ᵥ R.transpose.mulVec (R.mulVec v) := by
      rw [Matrix.dotProduct_mulVec, dotProduct_comm, ← Matrix.mulVec_transpose]
    _ = v ⬝ᵥ (R.transpose * R).mulVec v := by rw [Matrix.mulVec_mulVec]
    _ = v ⬝ᵥ v := by rw [hR, Matrix.one_mulVec]

/-- **Theorem 1 (SE(d) Group Action, Inverse, and Euclidean Isometry).**
For orthogonal matrices `R₁, R₂` (`Rₖᵀ Rₖ = 1`, `Rₖ Rₖᵀ = 1`):
(a) `applyFrame (R₁ R₂) (R₁ t₂ + t₁) x = applyFrame R₁ t₁ (applyFrame R₂ t₂ x)`;
(b) `applyFrameInv R₁ t₁ (applyFrame R₁ t₁ x) = x` and
    `applyFrame R₁ t₁ (applyFrameInv R₁ t₁ x) = x`;
(c) `sqNorm (applyFrame R₁ t₁ x - applyFrame R₁ t₁ y) = sqNorm (x - y)`. -/
theorem se3_group_action_laws {d : ℕ}
    (R₁ R₂ : Matrix (Fin d) (Fin d) ℝ) (t₁ t₂ x y : Fin d → ℝ)
    (hR₁L : R₁.transpose * R₁ = 1) (hR₁R : R₁ * R₁.transpose = 1) :
    applyFrame (compFrame R₁ t₁ R₂ t₂).1 (compFrame R₁ t₁ R₂ t₂).2 x =
      applyFrame R₁ t₁ (applyFrame R₂ t₂ x) ∧
    applyFrameInv R₁ t₁ (applyFrame R₁ t₁ x) = x ∧
    applyFrame R₁ t₁ (applyFrameInv R₁ t₁ x) = x ∧
    sqNorm (applyFrame R₁ t₁ x - applyFrame R₁ t₁ y) = sqNorm (x - y) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · unfold applyFrame compFrame
    rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc]
  · unfold applyFrameInv applyFrame
    rw [add_sub_cancel_right, Matrix.mulVec_mulVec, hR₁L, Matrix.one_mulVec]
  · unfold applyFrame applyFrameInv
    rw [Matrix.mulVec_mulVec, hR₁R, Matrix.one_mulVec, sub_add_cancel]
  · unfold applyFrame
    have hdiff : (R₁.mulVec x + t₁) - (R₁.mulVec y + t₁) = R₁.mulVec (x - y) := by
      rw [add_sub_add_right_eq_sub, Matrix.mulVec_sub]
    rw [hdiff]
    exact orth_preserves_sqNorm R₁ hR₁L (x - y)

/-- **Theorem 2 (Exact SE(3) Invariance of Local Frame Coordinates and Clamped FAPE).**
Applying any global rigid transformation `(Q, a)` with `Qᵀ Q = 1` simultaneously to both
local frames `(R_i, t_i) ↦ (Q R_i, Q t_i + a)` and global coordinates `x_j ↦ Q x_j + a`
leaves every local frame coordinate `T_i⁻¹ x_j` and every clamped Frame-Aligned Point Error
(FAPE) loss identically unchanged. -/
theorem fape_se3_invariance {d m n : ℕ}
    (Q : Matrix (Fin d) (Fin d) ℝ) (a : Fin d → ℝ)
    (hQ : Q.transpose * Q = 1)
    (R : Fin m → Matrix (Fin d) (Fin d) ℝ) (t : Fin m → Fin d → ℝ)
    (x xTrue : Fin n → Fin d → ℝ) (clampVal : ℝ) :
    (∀ i j,
      applyFrameInv (Q * R i) (Q.mulVec (t i) + a) (applyFrame Q a (x j)) =
        applyFrameInv (R i) (t i) (x j)) ∧
    (∑ i : Fin m, ∑ j : Fin n,
        min clampVal (Real.sqrt (sqNorm
          (applyFrameInv (Q * R i) (Q.mulVec (t i) + a) (applyFrame Q a (x j)) -
           applyFrameInv (R i) (t i) (xTrue j)))) =
      ∑ i : Fin m, ∑ j : Fin n,
        min clampVal (Real.sqrt (sqNorm
          (applyFrameInv (R i) (t i) (x j) - applyFrameInv (R i) (t i) (xTrue j))))) := by
  have hloc : ∀ i j,
      applyFrameInv (Q * R i) (Q.mulVec (t i) + a) (applyFrame Q a (x j)) =
        applyFrameInv (R i) (t i) (x j) := by
    intro i j
    unfold applyFrameInv applyFrame
    have hsub : (Q.mulVec (x j) + a) - (Q.mulVec (t i) + a) = Q.mulVec (x j - t i) := by
      rw [add_sub_add_right_eq_sub, Matrix.mulVec_sub]
    rw [hsub, Matrix.transpose_mul, Matrix.mulVec_mulVec, Matrix.mul_assoc, hQ, Matrix.mul_one]
  refine ⟨hloc, ?_⟩
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [hloc i j]

/-- **Theorem 3 (Determinant Chirality-Breaking Law: O(d) vs. SO(d)).**
For every orthogonal matrix `Q : Matrix (Fin d) (Fin d) ℝ` (`Qᵀ Q = 1`):
(a) `(det Q)² = 1`, so `det Q = 1` (proper rotation) or `det Q = -1` (improper reflection);
(b) for every frame/simplex matrix `M`, proper rotations preserve signed volume
    `det (Q * M) = det M` whereas improper isometries strictly negate it `det (Q * M) = -det M`,
    breaking reflection symmetry whenever `det M ≠ 0`. -/
theorem reflection_signed_vol_flip {d : ℕ}
    (Q M : Matrix (Fin d) (Fin d) ℝ) (hQ : Q.transpose * Q = 1) :
    ((Matrix.det Q = 1 ∨ Matrix.det Q = -1) ∧
      (Matrix.det Q = 1 → Matrix.det (Q * M) = Matrix.det M) ∧
      (Matrix.det Q = -1 → Matrix.det (Q * M) = -Matrix.det M) ∧
      (Matrix.det Q = -1 → Matrix.det M ≠ 0 → Matrix.det (Q * M) ≠ Matrix.det M)) := by
  have hsq : (Matrix.det Q) ^ 2 = 1 := by
    have h1 := congrArg Matrix.det hQ
    rw [Matrix.det_mul, Matrix.det_transpose, Matrix.det_one] at h1
    nlinarith
  have hpm : Matrix.det Q = 1 ∨ Matrix.det Q = -1 := by
    have hfac : (Matrix.det Q - 1) * (Matrix.det Q + 1) = 0 := by nlinarith
    rcases mul_eq_zero.mp hfac with h1 | h2
    · left; linarith
    · right; linarith
  refine ⟨hpm, ?_, ?_, ?_⟩
  · intro h1; rw [Matrix.det_mul, h1, one_mul]
  · intro hm1; rw [Matrix.det_mul, hm1, neg_one_mul]
  · intro hm1 hne
    rw [Matrix.det_mul, hm1, neg_one_mul]
    intro heq
    exact hne (by linarith)

/-- **Theorem 4 (Invariant Point Attention Exact SE(d)-Equivariance).**
Given local frame `(R_i, t_i)`, normalized attention weights `α : Fin n → ℝ` (`∑_j α j = 1`),
and value points `v : Fin n → Fin d → ℝ`, the IPA frame-aligned weighted point aggregation
`o_i = T_i (∑_j α_j (T_i⁻¹ v_j))` is strictly `SE(d)`-equivariant: transforming frames by
`(Q, a) ∘ T_i` and values by `Q v_j + a` transforms the output to `Q o_i + a` identically,
and pairwise squared attention-key distances `‖T_i q_i - T_j k_j‖²` are `SE(d)`-invariant. -/
theorem ipa_attention_equivariance {d n : ℕ}
    (Q R : Matrix (Fin d) (Fin d) ℝ) (a t : Fin d → ℝ)
    (hQ : Q.transpose * Q = 1)
    (α : Fin n → ℝ) (hα : ∑ j : Fin n, α j = 1)
    (v : Fin n → Fin d → ℝ) (p q : Fin d → ℝ) :
    let vLocal : Fin n → Fin d → ℝ := fun j => applyFrameInv R t (v j)
    let vLocal' : Fin n → Fin d → ℝ :=
      fun j => applyFrameInv (Q * R) (Q.mulVec t + a) (applyFrame Q a (v j))
    let agg : Fin d → ℝ := fun c => ∑ j : Fin n, α j * vLocal j c
    let agg' : Fin d → ℝ := fun c => ∑ j : Fin n, α j * vLocal' j c
    applyFrame (Q * R) (Q.mulVec t + a) agg' = applyFrame Q a (applyFrame R t agg) ∧
      sqNorm (applyFrame Q a p - applyFrame Q a q) = sqNorm (p - q) := by
  intro vLocal vLocal' agg agg'
  have hloc : ∀ j, vLocal' j = vLocal j := by
    intro j
    dsimp [vLocal', vLocal]
    unfold applyFrameInv applyFrame
    have hsub : (Q.mulVec (v j) + a) - (Q.mulVec t + a) = Q.mulVec (v j - t) := by
      rw [add_sub_add_right_eq_sub, Matrix.mulVec_sub]
    rw [hsub, Matrix.transpose_mul, Matrix.mulVec_mulVec, Matrix.mul_assoc, hQ, Matrix.mul_one]
  have hagg : agg' = agg := by
    ext c
    dsimp [agg', agg]
    exact Finset.sum_congr rfl fun j _ => by rw [hloc j]
  have _ := hα
  constructor
  · rw [hagg]
    unfold applyFrame
    rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc]
  · unfold applyFrame
    have hdiff : (Q.mulVec p + a) - (Q.mulVec q + a) = Q.mulVec (p - q) := by
      rw [add_sub_add_right_eq_sub, Matrix.mulVec_sub]
    rw [hdiff]
    exact orth_preserves_sqNorm Q hQ (p - q)

/-- **Theorem 5 (2D Pairwise vs. 1D Additive Representation Bottleneck).**
For ANY pairwise matrix `M : Fin n → Fin n → ℝ`, ANY two row indices `i₁, i₂` and two column
indices `j₁, j₂`, and ANY 1D additive model `f i + g j`, the squared approximation error on
the `2 × 2` subblock obeys the exact Monge cross-difference floor
`(M i₁ j₁ + M i₂ j₂ - M i₁ j₂ - M i₂ j₁)² / 4 ≤
  (M i₁ j₁ - (f i₁ + g j₁))² + (M i₂ j₂ - (f i₂ + g j₂))² +
  (M i₁ j₂ - (f i₁ + g j₂))² + (M i₂ j₁ - (f i₂ + g j₁))²`.
Consequently, any non-additive 2D interaction matrix incurs an irreducible floor for every
1D additive sequence representation regardless of capacity. -/
theorem pair_monge_1d_obstruction {n : ℕ}
    (M : Fin n → Fin n → ℝ) (f g : Fin n → ℝ) (i₁ i₂ j₁ j₂ : Fin n) :
    (M i₁ j₁ + M i₂ j₂ - M i₁ j₂ - M i₂ j₁) ^ 2 / 4 ≤
      (M i₁ j₁ - (f i₁ + g j₁)) ^ 2 + (M i₂ j₂ - (f i₂ + g j₂)) ^ 2 +
      (M i₁ j₂ - (f i₁ + g j₂)) ^ 2 + (M i₂ j₁ - (f i₂ + g j₁)) ^ 2 := by
  let r11 := M i₁ j₁ - (f i₁ + g j₁)
  let r22 := M i₂ j₂ - (f i₂ + g j₂)
  let r12 := M i₁ j₂ - (f i₁ + g j₂)
  let r21 := M i₂ j₁ - (f i₂ + g j₁)
  have hcancel : M i₁ j₁ + M i₂ j₂ - M i₁ j₂ - M i₂ j₁ = r11 + r22 - r12 - r21 := by
    dsimp [r11, r22, r12, r21]; ring
  rw [hcancel]
  have hsq : 0 ≤ (r11 - r22) ^ 2 + (r11 + r12) ^ 2 + (r11 + r21) ^ 2 +
      (r22 + r12) ^ 2 + (r22 + r21) ^ 2 + (r12 - r21) ^ 2 := by positivity
  nlinarith

end Formal.Geometry.SE3Frames
