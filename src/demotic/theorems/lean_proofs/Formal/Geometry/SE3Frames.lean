import Mathlib

/-!
# SE(3) local frames, FAPE invariance, chirality, softmax Invariant Point Attention, 1D pair obstruction

Formalizes:
1. the SE(d) frame action, inverse and isometry property (`se3_group_action_laws`);
2. invariance of local coordinates `T_i⁻¹ x_j` and of the clamped Frame-Aligned Point Error under
   independent global rigid motions of prediction and ground truth (`fape_se3_invariance`);
3. the determinant sign flip of improper isometries (`reflection_signed_vol_flip`);
4. (a) fixed-weight frame aggregation (`frame_aggregation_equivariance`, an elementary lemma);
   (b) Invariant Point Attention with *softmax weights computed from invariant logits*
   (query/key dot products, pair bias and frame-transformed point distances), proving the logits
   and weights are invariant, the weights positive and normalised, the global output
   equivariant and the local output invariant (`ipa_softmax_equivariance`; AlphaFold 2,
   Supplementary Information §1.8, Algorithm 22);
5. the additive-versus-pairwise (Monge) obstruction: `ℓ₂²` floor `Δ²/4`, `ℓ∞` floor `|Δ|/4`, and
   attainment of both (`pair_monge_1d_obstruction`, `pair_monge_linf_floor`,
   `pair_monge_floor_attained`).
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

/-- Local coordinates are invariant: the frame `(Q R, Q t + a)` applied to the point `Q x + a`
gives the same local coordinates as `(R, t)` applied to `x`, for orthogonal `Q`. -/
lemma applyFrameInv_equivariant {d : ℕ} (Q R : Matrix (Fin d) (Fin d) ℝ) (a t x : Fin d → ℝ)
    (hQ : Q.transpose * Q = 1) :
    applyFrameInv (Q * R) (Q.mulVec t + a) (applyFrame Q a x) = applyFrameInv R t x := by
  unfold applyFrameInv applyFrame
  have hsub : (Q.mulVec x + a) - (Q.mulVec t + a) = Q.mulVec (x - t) := by
    rw [add_sub_add_right_eq_sub, Matrix.mulVec_sub]
  rw [hsub, Matrix.transpose_mul, Matrix.mulVec_mulVec, Matrix.mul_assoc, hQ, Matrix.mul_one]

/-- The transformed frame `(Q R, Q t + a)` acts as `x ↦ Q (R x + t) + a`. -/
lemma applyFrame_comp {d : ℕ} (Q R : Matrix (Fin d) (Fin d) ℝ) (a t x : Fin d → ℝ) :
    applyFrame (Q * R) (Q.mulVec t + a) x = applyFrame Q a (applyFrame R t x) := by
  unfold applyFrame
  rw [Matrix.mulVec_add, Matrix.mulVec_mulVec, add_assoc]

/-- **Theorem 2 (SE(d) invariance of local frame coordinates and of clamped FAPE).**
Let predicted frames `(R_i, t_i)` and points `x_j`, and true frames `(R̂_i, t̂_i)` and points
`x̂_j`, be given.  Apply an arbitrary global rigid motion `(Q, a)` (`Qᵀ Q = 1`) to the
prediction, `(R_i, t_i) ↦ (Q R_i, Q t_i + a)`, `x_j ↦ Q x_j + a`, and an independent one
`(Q', a')` to the ground truth.  Then (a) every predicted local coordinate `T_i⁻¹ x_j` is
unchanged, and likewise every true one, and (b) the FAPE sum
`∑_{i,j} min (c, √(‖T_i⁻¹ x_j - T̂_i⁻¹ x̂_j‖² + ε))` (clamp `c`, stabiliser `ε`) is unchanged.
(AlphaFold 2 normalises this sum by a constant; the normalisation does not affect invariance.) -/
theorem fape_se3_invariance {d m n : ℕ}
    (Q Q' : Matrix (Fin d) (Fin d) ℝ) (a a' : Fin d → ℝ)
    (hQ : Q.transpose * Q = 1) (hQ' : Q'.transpose * Q' = 1)
    (R R' : Fin m → Matrix (Fin d) (Fin d) ℝ) (t t' : Fin m → Fin d → ℝ)
    (x x' : Fin n → Fin d → ℝ) (clampVal eps : ℝ) :
    (∀ i j,
      applyFrameInv (Q * R i) (Q.mulVec (t i) + a) (applyFrame Q a (x j)) =
        applyFrameInv (R i) (t i) (x j)) ∧
    (∀ i j,
      applyFrameInv (Q' * R' i) (Q'.mulVec (t' i) + a') (applyFrame Q' a' (x' j)) =
        applyFrameInv (R' i) (t' i) (x' j)) ∧
    (∑ i : Fin m, ∑ j : Fin n,
        min clampVal (Real.sqrt (sqNorm
          (applyFrameInv (Q * R i) (Q.mulVec (t i) + a) (applyFrame Q a (x j)) -
           applyFrameInv (Q' * R' i) (Q'.mulVec (t' i) + a') (applyFrame Q' a' (x' j))) + eps)) =
      ∑ i : Fin m, ∑ j : Fin n,
        min clampVal (Real.sqrt (sqNorm
          (applyFrameInv (R i) (t i) (x j) - applyFrameInv (R' i) (t' i) (x' j)) + eps))) := by
  have h1 : ∀ i j, applyFrameInv (Q * R i) (Q.mulVec (t i) + a) (applyFrame Q a (x j)) =
      applyFrameInv (R i) (t i) (x j) := fun i j => applyFrameInv_equivariant Q _ a _ _ hQ
  have h2 : ∀ i j,
      applyFrameInv (Q' * R' i) (Q'.mulVec (t' i) + a') (applyFrame Q' a' (x' j)) =
        applyFrameInv (R' i) (t' i) (x' j) :=
    fun i j => applyFrameInv_equivariant Q' _ a' _ _ hQ'
  refine ⟨h1, h2, ?_⟩
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  rw [h1 i j, h2 i j]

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

/-- **Theorem 4a (fixed-weight frame aggregation is invariant).**  For *fixed* weights
`α` with `∑ α = 1` (not attention weights: they are not computed from the data), the local
aggregate of `v_j` in frame `(R, t)` is unchanged under a global motion, so the global point
`T (∑_j α_j T⁻¹ v_j)` transforms as `Q o + a`.  This is the elementary fact behind
Theorem 4b; it contains no softmax. -/
theorem frame_aggregation_equivariance {d n : ℕ}
    (Q R : Matrix (Fin d) (Fin d) ℝ) (a t : Fin d → ℝ)
    (hQ : Q.transpose * Q = 1)
    (α : Fin n → ℝ) (v : Fin n → Fin d → ℝ) :
    let agg : Fin d → ℝ := fun c => ∑ j : Fin n, α j * applyFrameInv R t (v j) c
    let agg' : Fin d → ℝ := fun c => ∑ j : Fin n, α j *
      applyFrameInv (Q * R) (Q.mulVec t + a) (applyFrame Q a (v j)) c
    agg' = agg ∧
      applyFrame (Q * R) (Q.mulVec t + a) agg' = applyFrame Q a (applyFrame R t agg) := by
  intro agg agg'
  have hagg : agg' = agg := by
    ext c
    exact Finset.sum_congr rfl fun j _ => by rw [applyFrameInv_equivariant Q R a t _ hQ]
  exact ⟨hagg, by rw [hagg, applyFrame_comp]⟩

/-! ### Invariant Point Attention with softmax weights (AlphaFold 2, supplementary §1.8)

For residues `j : Fin n` with frames `T_j = (R_j, t_j)`, per-residue invariant scalar features
`qs j, ks j ∈ ℝ^c`, an invariant pair bias `b i j`, local query/key points `qp i p, kp j p`
(`p : Fin P`) and local value points `vp j p` (`p : Fin P'`), IPA uses the logits

`ℓ_ij = α ⟨qs i, ks j⟩ + b i j - γ ∑_p ‖T_i qp_i^p - T_j kp_j^p‖²`

(AlphaFold 2, Algorithm 22, line 7, with `α = w_L/√c`, the same scalar `w_L` multiplying the
bias and `γ = w_L w_C γ_h / 2`; `α` and `γ` are free real parameters here), the weights
`a_ij = softmax_j ℓ_ij`, the global output points `o_i^p = ∑_j a_ij T_j vp_j^p` and the local
output points `õ_i^p = T_i⁻¹ o_i^p`. -/

/-- Softmax `softmax z j = exp (z j) / ∑ k, exp (z k)`. -/
noncomputable def softmax {n : ℕ} (z : Fin n → ℝ) (j : Fin n) : ℝ :=
  Real.exp (z j) / ∑ k : Fin n, Real.exp (z k)

lemma softmax_pos {n : ℕ} (z : Fin n → ℝ) (j : Fin n) : 0 < softmax z j := by
  unfold softmax
  have : 0 < ∑ k : Fin n, Real.exp (z k) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨j, Finset.mem_univ j⟩
  exact div_pos (Real.exp_pos _) this

lemma softmax_sum {n : ℕ} (hn : 0 < n) (z : Fin n → ℝ) : ∑ j, softmax z j = 1 := by
  unfold softmax
  have hpos : 0 < ∑ k : Fin n, Real.exp (z k) :=
    Finset.sum_pos (fun k _ => Real.exp_pos _) ⟨⟨0, hn⟩, Finset.mem_univ _⟩
  rw [← Finset.sum_div, div_self (ne_of_gt hpos)]

/-- IPA attention logit `ℓ_ij`. -/
noncomputable def ipaLogit {d n c P : ℕ} (α γ : ℝ)
    (R : Fin n → Matrix (Fin d) (Fin d) ℝ) (t : Fin n → Fin d → ℝ)
    (qs ks : Fin n → Fin c → ℝ) (b : Fin n → Fin n → ℝ)
    (qp kp : Fin n → Fin P → Fin d → ℝ) (i j : Fin n) : ℝ :=
  α * (qs i ⬝ᵥ ks j) + b i j -
    γ * ∑ p : Fin P, sqNorm (applyFrame (R i) (t i) (qp i p) - applyFrame (R j) (t j) (kp j p))

/-- IPA attention weights `a_ij = softmax_j ℓ_ij`. -/
noncomputable def ipaAttn {d n c P : ℕ} (α γ : ℝ)
    (R : Fin n → Matrix (Fin d) (Fin d) ℝ) (t : Fin n → Fin d → ℝ)
    (qs ks : Fin n → Fin c → ℝ) (b : Fin n → Fin n → ℝ)
    (qp kp : Fin n → Fin P → Fin d → ℝ) (i : Fin n) : Fin n → ℝ :=
  softmax (fun j => ipaLogit α γ R t qs ks b qp kp i j)

/-- Global output point `o_i^p = ∑_j a_ij T_j vp_j^p`. -/
noncomputable def ipaGlobalOut {d n c P P' : ℕ} (α γ : ℝ)
    (R : Fin n → Matrix (Fin d) (Fin d) ℝ) (t : Fin n → Fin d → ℝ)
    (qs ks : Fin n → Fin c → ℝ) (b : Fin n → Fin n → ℝ)
    (qp kp : Fin n → Fin P → Fin d → ℝ) (vp : Fin n → Fin P' → Fin d → ℝ)
    (i : Fin n) (p : Fin P') : Fin d → ℝ :=
  ∑ j : Fin n, ipaAttn α γ R t qs ks b qp kp i j • applyFrame (R j) (t j) (vp j p)

/-- **Theorem 4b (IPA with softmax attention: invariant weights, equivariant outputs).**
Let `n > 0` and `Q` orthogonal, `a` any translation, and replace every frame `(R_j, t_j)` by
`(Q R_j, Q t_j + a)`, leaving all local quantities (`qs, ks, b, qp, kp, vp`) unchanged.  Then for
all `i, j, p` and all real `α, γ`:
(a) the logits `ℓ_ij` are unchanged, hence so are the softmax weights `a_ij`;
(b) the weights are strictly positive and `∑_j a_ij = 1`;
(c) the global output is equivariant, `o_i^p ↦ Q o_i^p + a`;
(d) the local output `õ_i^p = T_i⁻¹ o_i^p` is unchanged. -/
theorem ipa_softmax_equivariance {d n c P P' : ℕ} (hn : 0 < n) (α γ : ℝ)
    (Q : Matrix (Fin d) (Fin d) ℝ) (a : Fin d → ℝ) (hQ : Q.transpose * Q = 1)
    (R : Fin n → Matrix (Fin d) (Fin d) ℝ) (t : Fin n → Fin d → ℝ)
    (qs ks : Fin n → Fin c → ℝ) (b : Fin n → Fin n → ℝ)
    (qp kp : Fin n → Fin P → Fin d → ℝ) (vp : Fin n → Fin P' → Fin d → ℝ) :
    let R' : Fin n → Matrix (Fin d) (Fin d) ℝ := fun j => Q * R j
    let t' : Fin n → Fin d → ℝ := fun j => Q.mulVec (t j) + a
    (∀ i j, ipaLogit α γ R' t' qs ks b qp kp i j = ipaLogit α γ R t qs ks b qp kp i j) ∧
    (∀ i, ipaAttn α γ R' t' qs ks b qp kp i = ipaAttn α γ R t qs ks b qp kp i) ∧
    (∀ i j, 0 < ipaAttn α γ R t qs ks b qp kp i j) ∧
    (∀ i, ∑ j, ipaAttn α γ R t qs ks b qp kp i j = 1) ∧
    (∀ i p, ipaGlobalOut α γ R' t' qs ks b qp kp vp i p =
        applyFrame Q a (ipaGlobalOut α γ R t qs ks b qp kp vp i p)) ∧
    (∀ i p, applyFrameInv (R' i) (t' i) (ipaGlobalOut α γ R' t' qs ks b qp kp vp i p) =
        applyFrameInv (R i) (t i) (ipaGlobalOut α γ R t qs ks b qp kp vp i p)) := by
  intro R' t'
  have hlogit : ∀ i j, ipaLogit α γ R' t' qs ks b qp kp i j =
      ipaLogit α γ R t qs ks b qp kp i j := by
    intro i j
    unfold ipaLogit
    have hterm : ∀ p : Fin P,
        sqNorm (applyFrame (R' i) (t' i) (qp i p) - applyFrame (R' j) (t' j) (kp j p)) =
          sqNorm (applyFrame (R i) (t i) (qp i p) - applyFrame (R j) (t j) (kp j p)) := by
      intro p
      simp only [R', t']
      rw [applyFrame_comp, applyFrame_comp]
      exact (se3_group_action_laws Q Q a a _ _ hQ (mul_eq_one_comm.mp hQ)).2.2.2
    simp only [hterm]
  have hattn : ∀ i, ipaAttn α γ R' t' qs ks b qp kp i = ipaAttn α γ R t qs ks b qp kp i := by
    intro i
    unfold ipaAttn
    simp only [hlogit]
  have hsum : ∀ i, ∑ j, ipaAttn α γ R t qs ks b qp kp i j = 1 := fun i => softmax_sum hn _
  have hout : ∀ i p, ipaGlobalOut α γ R' t' qs ks b qp kp vp i p =
      applyFrame Q a (ipaGlobalOut α γ R t qs ks b qp kp vp i p) := by
    intro i p
    unfold ipaGlobalOut
    rw [hattn i]
    simp only [R', t', applyFrame_comp]
    unfold applyFrame
    rw [Matrix.mulVec_sum]
    simp only [Matrix.mulVec_smul]
    have hs := hsum i
    simp only [smul_add, Finset.sum_add_distrib, Matrix.mulVec_sum, Matrix.mulVec_smul,
      ← Finset.sum_smul, hs, one_smul]
  refine ⟨hlogit, hattn, fun i j => softmax_pos _ _, hsum, hout, ?_⟩
  intro i p
  rw [hout i p]
  simp only [R', t']
  exact applyFrameInv_equivariant Q (R i) a (t i) _ hQ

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

/-- Additive potentials satisfy the Monge (four-point) identity. -/
theorem additive_monge_identity {n : ℕ} (f g : Fin n → ℝ) (i₁ i₂ j₁ j₂ : Fin n) :
    (f i₁ + g j₁) + (f i₂ + g j₂) = (f i₁ + g j₂) + (f i₂ + g j₁) := by ring

/-- **Theorem 5b (`ℓ∞` floor).**  For any `M`, `f`, `g`, and indices, the largest of the four
residuals on the `2 × 2` block is at least `|Δ| / 4`, where
`Δ = M i₁ j₁ + M i₂ j₂ - M i₁ j₂ - M i₂ j₁`. -/
theorem pair_monge_linf_floor {n : ℕ}
    (M : Fin n → Fin n → ℝ) (f g : Fin n → ℝ) (i₁ i₂ j₁ j₂ : Fin n) :
    |M i₁ j₁ + M i₂ j₂ - M i₁ j₂ - M i₂ j₁| / 4 ≤
      max (max |M i₁ j₁ - (f i₁ + g j₁)| |M i₂ j₂ - (f i₂ + g j₂)|)
        (max |M i₁ j₂ - (f i₁ + g j₂)| |M i₂ j₁ - (f i₂ + g j₁)|) := by
  set m := max (max |M i₁ j₁ - (f i₁ + g j₁)| |M i₂ j₂ - (f i₂ + g j₂)|)
    (max |M i₁ j₂ - (f i₁ + g j₂)| |M i₂ j₁ - (f i₂ + g j₁)|) with hm
  have h11 : |M i₁ j₁ - (f i₁ + g j₁)| ≤ m :=
    le_trans (le_max_left _ _) (le_trans (le_max_left _ _) le_rfl)
  have h22 : |M i₂ j₂ - (f i₂ + g j₂)| ≤ m :=
    le_trans (le_max_right _ _) (le_trans (le_max_left _ _) le_rfl)
  have h12 : |M i₁ j₂ - (f i₁ + g j₂)| ≤ m :=
    le_trans (le_max_left _ _) (le_trans (le_max_right _ _) le_rfl)
  have h21 : |M i₂ j₁ - (f i₂ + g j₁)| ≤ m :=
    le_trans (le_max_right _ _) (le_trans (le_max_right _ _) le_rfl)
  have hcancel : M i₁ j₁ + M i₂ j₂ - M i₁ j₂ - M i₂ j₁ =
      (M i₁ j₁ - (f i₁ + g j₁)) + (M i₂ j₂ - (f i₂ + g j₂)) -
        (M i₁ j₂ - (f i₁ + g j₂)) - (M i₂ j₁ - (f i₂ + g j₁)) := by ring
  rw [hcancel, div_le_iff₀ (by norm_num : (0 : ℝ) < 4)]
  obtain ⟨a1, a2⟩ := abs_le.mp h11
  obtain ⟨b1, b2⟩ := abs_le.mp h22
  obtain ⟨c1, c2⟩ := abs_le.mp h12
  obtain ⟨e1, e2⟩ := abs_le.mp h21
  rw [abs_le]
  constructor <;> linarith

/-- **Theorem 5c (both floors are attained).**  For every `2 × 2` matrix `M` there are `f, g`
for which all four residuals have absolute value exactly `|Δ| / 4` (so the `ℓ∞` residual is
`|Δ| / 4` and the `ℓ₂²` residual is `Δ² / 4`). -/
theorem pair_monge_floor_attained (M : Fin 2 → Fin 2 → ℝ) :
    ∃ f g : Fin 2 → ℝ,
      (∀ i j, |M i j - (f i + g j)| = |M 0 0 + M 1 1 - M 0 1 - M 1 0| / 4) ∧
      ∑ i : Fin 2, ∑ j : Fin 2, (M i j - (f i + g j)) ^ 2 =
        (M 0 0 + M 1 1 - M 0 1 - M 1 0) ^ 2 / 4 := by
  set Δ := M 0 0 + M 1 1 - M 0 1 - M 1 0 with hΔ
  refine ⟨![0, M 1 0 + Δ / 4 - (M 0 0 - Δ / 4)], ![M 0 0 - Δ / 4, M 0 1 + Δ / 4], ?_, ?_⟩
  · have hres : ∀ i j, M i j - (![0, M 1 0 + Δ / 4 - (M 0 0 - Δ / 4)] i +
        ![M 0 0 - Δ / 4, M 0 1 + Δ / 4] j) = Δ / 4 ∨
        M i j - (![0, M 1 0 + Δ / 4 - (M 0 0 - Δ / 4)] i +
          ![M 0 0 - Δ / 4, M 0 1 + Δ / 4] j) = -(Δ / 4) := by
      intro i j
      fin_cases i <;> fin_cases j <;> simp [hΔ] <;> first | (left; ring) | (right; ring)
    intro i j
    rcases hres i j with h | h
    · rw [h, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 4)]
    · rw [h, abs_neg, abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 4)]
  · simp only [Fin.sum_univ_two]
    simp [hΔ]
    ring

end Formal.Geometry.SE3Frames
