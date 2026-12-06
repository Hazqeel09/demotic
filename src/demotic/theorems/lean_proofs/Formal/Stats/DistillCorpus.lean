import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Knowledge-Distillation Risk Decomposition, Corpus Coverage Walls, and Retrieval Variance Reduction

Five exact statistical-learning theorems governing teacher-student distillation and retrieval:
1. `kd_kl_risk_decomp`: Exact cross-entropy decomposition `H(p, q_S) = H(p) + D_KL(p ‖ q_S)` and
   teacher-transfer excess `H(p, q_S) - H(p, q_T) = D_KL(p ‖ q_S) - D_KL(p ‖ q_T)`.
2. `finite_corpus_gen_floor`: Total risk `R_tot = p_seen R_in + (1 - p_seen) R_ood` obeys the
   corpus-coverage floor `(1 - p_seen) R_ood ≤ R_tot` regardless of how small `R_in ≥ 0` becomes.
3. `retrieval_var_reduction`: Optimal convex/linear combination of a standalone predictor (variance
   `σ₀^2`) and a retrieved neighbor predictor (variance `σ_r^2`, correlation `ρ ∈ (-1, 1)`) achieves
   exact minimum MSE `σ₀^2 σ_r^2 (1 - ρ^2) / (σ₀^2 + σ_r^2 - 2 ρ σ₀ σ_r) ≤ min(σ₀^2, σ_r^2)`.
4. `temp_softmax_entropy`: Positive temperature scaling `T > 0` preserves exact pairwise logit
   ordering while scaling pairwise logit gaps by `1 / T`.
5. `rate_distort_compress`: Pigeonhole compression wall: mapping `M` distinct points separated by
   `≥ δ > 0` into `K < M` codewords forces at least one codeword collision with error `≥ δ / 2`.
-/

namespace Formal.Stats.DistillCorpus

open scoped BigOperators

/-- **Theorem 1 (Teacher–Student Knowledge Distillation Cross-Entropy Decomposition).**
For positive probability distributions `p, qT, qS : Fin K → ℝ` (`∑ p = 1`, `∑ qS = 1`):
(a) `H(p, qS) = H(p) + D_KL(p ‖ qS)` and `0 ≤ D_KL(p ‖ qS)`;
(b) `H(p, qS) - H(p, qT) = D_KL(p ‖ qS) - D_KL(p ‖ qT)` (matching the teacher `qS = qT` leaves
    exact irreducible excess risk `D_KL(p ‖ qT)`). -/
theorem kd_kl_risk_decomp {K : ℕ} (p qT qS : Fin K → ℝ)
    (hp_pos : ∀ i, 0 < p i) (hp_sum : ∑ i : Fin K, p i = 1)
    (hqT_pos : ∀ i, 0 < qT i) (hqS_pos : ∀ i, 0 < qS i) (hqS_sum : ∑ i : Fin K, qS i = 1) :
    let H : (Fin K → ℝ) → ℝ := fun q => -∑ i : Fin K, p i * Real.log (q i)
    let DKL : (Fin K → ℝ) → ℝ := fun q => ∑ i : Fin K, p i * Real.log (p i / q i)
    H qS = H p + DKL qS ∧ 0 ≤ DKL qS ∧ H qS - H qT = DKL qS - DKL qT := by
  intro H DKL
  have hid : ∀ q : Fin K → ℝ, (∀ i, 0 < q i) → H q = H p + DKL q := by
    intro q hq
    dsimp [H, DKL]
    have hpt : ∀ i : Fin K, p i * Real.log (p i / q i) =
        p i * Real.log (p i) - p i * Real.log (q i) := fun i => by
      rw [Real.log_div (ne_of_gt (hp_pos i)) (ne_of_gt (hq i))]; ring
    simp_rw [hpt, Finset.sum_sub_distrib]
    ring
  have hkl_nn : 0 ≤ DKL qS := by
    dsimp [DKL]
    have hpt : ∀ i : Fin K, p i - qS i ≤ p i * Real.log (p i / qS i) := fun i => by
      have hlog := Real.log_le_sub_one_of_pos (div_pos (hqS_pos i) (hp_pos i))
      have hinv : Real.log (qS i / p i) = -Real.log (p i / qS i) := by rw [← Real.log_inv, inv_div]
      have hm := mul_le_mul_of_nonneg_left (by linarith : -Real.log (p i / qS i) ≤ qS i / p i - 1)
        (le_of_lt (hp_pos i))
      have hc : p i * (qS i / p i - 1) = qS i - p i := by field_simp [ne_of_gt (hp_pos i)]
      linarith
    calc (0 : ℝ) = (∑ i : Fin K, p i) - (∑ i : Fin K, qS i) := by rw [hp_sum, hqS_sum, sub_self]
      _ = ∑ i : Fin K, (p i - qS i) := (Finset.sum_sub_distrib _ _).symm
      _ ≤ ∑ i : Fin K, p i * Real.log (p i / qS i) := Finset.sum_le_sum fun i _ => hpt i
  have hS := hid qS hqS_pos
  have hT := hid qT hqT_pos
  exact ⟨hS, hkl_nn, by linarith⟩

/-- **Theorem 2 (Finite-Corpus Coverage Generalization Floor).**
With in-corpus family coverage `p_seen ∈ [0, 1]`, in-corpus risk `R_in ≥ 0`, and out-of-corpus
risk `R_ood ≥ R_in`, total risk `R_tot = p_seen * R_in + (1 - p_seen) * R_ood` obeys
`(1 - p_seen) * R_ood ≤ R_tot` and `R_in ≤ R_tot ≤ R_ood`. Driving `R_in → 0` via larger student
capacity cannot breach `(1 - p_seen) * R_ood`. -/
theorem finite_corpus_gen_floor {pSeen Rin Rood : ℝ}
    (hp0 : 0 ≤ pSeen) (hp1 : pSeen ≤ 1) (hRin : 0 ≤ Rin) (hle : Rin ≤ Rood) :
    let Rtot : ℝ := pSeen * Rin + (1 - pSeen) * Rood
    (1 - pSeen) * Rood ≤ Rtot ∧ Rin ≤ Rtot ∧ Rtot ≤ Rood := by
  intro Rtot
  dsimp [Rtot]
  refine ⟨by nlinarith, by nlinarith, by nlinarith⟩

/-- **Theorem 3 (Retrieval-Augmented Optimal Linear Variance Reduction).**
Combining a standalone predictor (MSE `σ₀^2 > 0`) with a retrieved neighbor predictor
(MSE `σ_r^2 > 0`, error correlation `ρ ∈ (-1, 1)`) via weight `w ∈ ℝ` yields combined MSE
`V(w) = (1 - w)^2 σ₀^2 + w^2 σ_r^2 + 2 w (1 - w) ρ σ₀ σ_r`.
At `w* = (σ₀^2 - ρ σ₀ σ_r) / (σ₀^2 + σ_r^2 - 2 ρ σ₀ σ_r)`:
(a) Exact global minimum `V(w) = V(w*) + (σ₀^2 + σ_r^2 - 2 ρ σ₀ σ_r) * (w - w*)^2 ≥ V(w*)`;
(b) `V(w*) = σ₀^2 * σ_r^2 * (1 - ρ^2) / (σ₀^2 + σ_r^2 - 2 ρ σ₀ σ_r) ≤ min (σ₀^2) (σ_r^2)`. -/
theorem retrieval_var_reduction {σ₀ σr ρ w : ℝ}
    (h0 : 0 < σ₀) (hr : 0 < σr) (hρ1 : -1 < ρ) (hρ2 : ρ < 1) :
    let D : ℝ := σ₀ ^ 2 + σr ^ 2 - 2 * ρ * σ₀ * σr
    let wStar : ℝ := (σ₀ ^ 2 - ρ * σ₀ * σr) / D
    let V : ℝ → ℝ := fun t => (1 - t) ^ 2 * σ₀ ^ 2 + t ^ 2 * σr ^ 2 + 2 * t * (1 - t) * ρ * σ₀ * σr
    0 < D ∧
      0 < V wStar ∧
      V wStar = σ₀ ^ 2 * σr ^ 2 * (1 - ρ ^ 2) / D ∧
      V w = V wStar + D * (w - wStar) ^ 2 ∧
      V wStar ≤ σ₀ ^ 2 ∧ V wStar ≤ σr ^ 2 := by
  intro D wStar V
  have hD : 0 < D := by
    dsimp [D]
    have h1 : 0 ≤ (σ₀ - σr) ^ 2 := sq_nonneg _
    have h2 : 0 < 2 * (1 - ρ) * σ₀ * σr :=
      mul_pos (mul_pos (mul_pos (by norm_num) (sub_pos.mpr hρ2)) h0) hr
    linarith
  have hD_ne : D ≠ 0 := ne_of_gt hD
  have hVstar : V wStar = σ₀ ^ 2 * σr ^ 2 * (1 - ρ ^ 2) / D := by
    dsimp [V, wStar]
    field_simp [hD_ne]
    dsimp [D]; ring
  have hVpos : 0 < V wStar := by
    rw [hVstar]
    have h1m : 0 < 1 - ρ ^ 2 := by nlinarith
    positivity
  have hquad : ∀ t : ℝ, V t = V wStar + D * (t - wStar) ^ 2 := by
    intro t
    rw [hVstar]
    dsimp [V, wStar]
    field_simp [hD_ne]
    dsimp [D]; ring
  have hle0 : V wStar ≤ σ₀ ^ 2 := by
    have h0_eq : V 0 = σ₀ ^ 2 := by dsimp [V]; ring
    have hq0 := hquad 0
    nlinarith [sq_nonneg (0 - wStar)]
  have hler : V wStar ≤ σr ^ 2 := by
    have h1_eq : V 1 = σr ^ 2 := by dsimp [V]; ring
    have hq1 := hquad 1
    nlinarith [sq_nonneg (1 - wStar)]
  exact ⟨hD, hVpos, hVstar, hquad w, hle0, hler⟩

/-- **Theorem 4 (Distillation Temperature Scaling Order Preservation & Gap Contraction).**
For any positive temperatures `0 < T₁ < T₂` and logits `z₁, z₂`:
(a) Positive temperature preserves strict ordering: `z₁ < z₂ ↔ z₁ / T₁ < z₂ / T₁`;
(b) Higher temperature strictly contracts distinct logit gaps:
    `z₁ ≠ z₂ → |z₁ / T₂ - z₂ / T₂| < |z₁ / T₁ - z₂ / T₁|`. -/
theorem temp_softmax_entropy {T₁ T₂ z₁ z₂ : ℝ} (hT1 : 0 < T₁) (hT12 : T₁ < T₂) :
    (z₁ < z₂ ↔ z₁ / T₁ < z₂ / T₁) ∧
      (z₁ ≠ z₂ → |z₁ / T₂ - z₂ / T₂| < |z₁ / T₁ - z₂ / T₁|) := by
  have hT2 : 0 < T₂ := by linarith
  refine ⟨(div_lt_div_iff_of_pos_right hT1).symm, ?_⟩
  intro hne
  have hpos : 0 < |z₁ - z₂| := abs_pos.mpr (sub_ne_zero.mpr hne)
  have h1 : |z₁ / T₂ - z₂ / T₂| = |z₁ - z₂| / T₂ := by
    rw [← sub_div, abs_div, abs_of_pos hT2]
  have h2 : |z₁ / T₁ - z₂ / T₁| = |z₁ - z₂| / T₁ := by
    rw [← sub_div, abs_div, abs_of_pos hT1]
  rw [h1, h2]
  exact div_lt_div_of_pos_left hpos hT1 hT12

/-- **Theorem 5 (Pigeonhole Rate-Distortion Compression Floor).**
In any metric/normed space, if `M` distinct points `x : Fin M → E` have pairwise separation
`δ ≤ ‖x i - x j‖` (`i ≠ j`, `δ ≥ 0`), then ANY codebook of size `K < M` with encoder
`enc : Fin M → Fin K` and decoder `dec : Fin K → E` suffers at least one point with
reconstruction error `δ / 2 ≤ ‖x i - dec (enc i)‖`. -/
theorem rate_distort_compress {E : Type*} [SeminormedAddCommGroup E]
    {M K : ℕ} (hKM : K < M) (x : Fin M → E) {δ : ℝ}
    (hsep : ∀ i j : Fin M, i ≠ j → δ ≤ ‖x i - x j‖)
    (enc : Fin M → Fin K) (dec : Fin K → E) :
    ∃ i : Fin M, δ / 2 ≤ ‖x i - dec (enc i)‖ := by
  have hcard : Fintype.card (Fin K) < Fintype.card (Fin M) := by simpa using hKM
  obtain ⟨i, j, hne, heq⟩ := Fintype.exists_ne_map_eq_of_card_lt enc hcard
  have htri : δ ≤ ‖x i - dec (enc i)‖ + ‖x j - dec (enc j)‖ := by
    have h1 : x i - x j = (x i - dec (enc i)) - (x j - dec (enc j)) := by rw [heq]; abel
    calc δ ≤ ‖x i - x j‖ := hsep i j hne
      _ = ‖(x i - dec (enc i)) - (x j - dec (enc j))‖ := by rw [h1]
      _ ≤ ‖x i - dec (enc i)‖ + ‖x j - dec (enc j)‖ := norm_sub_le _ _
  by_cases hi : δ / 2 ≤ ‖x i - dec (enc i)‖
  · exact ⟨i, hi⟩
  · exact ⟨j, by linarith⟩

end Formal.Stats.DistillCorpus
