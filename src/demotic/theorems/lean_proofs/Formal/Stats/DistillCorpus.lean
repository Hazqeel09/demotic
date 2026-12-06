import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Knowledge-distillation identities, corpus-coverage arithmetic, retrieval blending, softmax temperature

Textbook results, formalized (all `known`):
* `kd_kl_risk_decomp`: `H(p,q) = H(p) + KL(p‖q)`, `KL ≥ 0` (Cover–Thomas, Thm 2.6.3 and Gibbs).
* `finite_corpus_gen_floor`: convex-combination arithmetic `(1-p) R_ood ≤ p R_in + (1-p) R_ood`.
* `retrieval_var_reduction`: minimum-variance linear combination of two correlated unbiased
  predictors (Bates–Granger 1969).
* `softmax_log_odds`, `softmax_temperature_gap_contraction`: softmax log-odds equal logit gap over `T`
  and contract in absolute value as `T` increases.
* `pigeonhole_quantisation_error_floor`, `pigeonhole_floor_attained`: a pigeonhole plus
  triangle-inequality floor with an attaining instance.  This is NOT a Shannon rate-distortion theorem.
-/

namespace Formal.Stats.DistillCorpus

open scoped BigOperators

/-- **Theorem 1 (Teacher–Student Knowledge Distillation Cross-Entropy Decomposition).**
For positive probability distributions `p, qT, qS : Fin K → ℝ` (`∑ p = 1`, `∑ qS = 1`):
(a) `H(p, qS) = H(p) + D_KL(p ‖ qS)` and `0 ≤ D_KL(p ‖ qS)`;
(b) `H(p, qS) - H(p, qT) = D_KL(p ‖ qS) - D_KL(p ‖ qT)` (with `qS = qT` the difference is `0`). -/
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
`(1 - p_seen) * R_ood ≤ R_tot` and `R_in ≤ R_tot ≤ R_ood`. -/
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

/-- Softmax with temperature `T` over finitely many logits `z`. -/
noncomputable def softmaxT {K : ℕ} (T : ℝ) (z : Fin K → ℝ) (i : Fin K) : ℝ :=
  Real.exp (z i / T) / ∑ j : Fin K, Real.exp (z j / T)

/-- **Softmax is a probability vector with log-odds `(z i - z j)/T`** (Hinton–Vinyals–Dean 2015,
eq. 1).  For `K > 0` and `T ≠ 0`: every entry of `softmaxT T z` is positive, the entries sum to `1`,
and `log (softmaxT T z i / softmaxT T z j) = (z i - z j) / T`. -/
theorem softmax_log_odds {K : ℕ} [NeZero K] (z : Fin K → ℝ) (i j : Fin K) {T : ℝ} (_hT : T ≠ 0) :
    (∀ l, 0 < softmaxT T z l) ∧ ∑ l, softmaxT T z l = 1 ∧
    Real.log (softmaxT T z i / softmaxT T z j) = (z i - z j) / T := by
  have hZ : 0 < ∑ l : Fin K, Real.exp (z l / T) :=
    Finset.sum_pos (fun l _ => Real.exp_pos _) Finset.univ_nonempty
  refine ⟨fun l => div_pos (Real.exp_pos _) hZ, ?_, ?_⟩
  · unfold softmaxT; rw [← Finset.sum_div]; exact div_self hZ.ne'
  · unfold softmaxT
    generalize (∑ l : Fin K, Real.exp (z l / T)) = Z at hZ ⊢
    have h1 : Real.exp (z i / T) / Z / (Real.exp (z j / T) / Z) =
        Real.exp (z i / T) / Real.exp (z j / T) := by
      have := (Real.exp_pos (z j / T)).ne'
      field_simp
    rw [h1, Real.log_div (Real.exp_pos _).ne' (Real.exp_pos _).ne', Real.log_exp, Real.log_exp]
    ring

/-- **Temperature contracts the log-odds of actual softmax outputs.**  For `0 < T₁ < T₂` and
`z i ≠ z j`: `|log (p₂ i / p₂ j)| < |log (p₁ i / p₁ j)|` where `p_t = softmaxT T_t z`, and the
log-odds of both temperatures have the sign of `z i - z j`. -/
theorem softmax_temperature_gap_contraction {K : ℕ} [NeZero K] (z : Fin K → ℝ) (i j : Fin K)
    {T₁ T₂ : ℝ} (hT1 : 0 < T₁) (hT12 : T₁ < T₂) (hne : z i ≠ z j) :
    |Real.log (softmaxT T₂ z i / softmaxT T₂ z j)| < |Real.log (softmaxT T₁ z i / softmaxT T₁ z j)| ∧
    (0 < z i - z j → 0 < Real.log (softmaxT T₁ z i / softmaxT T₁ z j) ∧
      0 < Real.log (softmaxT T₂ z i / softmaxT T₂ z j)) ∧
    (z i - z j < 0 → Real.log (softmaxT T₁ z i / softmaxT T₁ z j) < 0 ∧
      Real.log (softmaxT T₂ z i / softmaxT T₂ z j) < 0) := by
  have hT2 : 0 < T₂ := by linarith
  rw [(softmax_log_odds z i j hT1.ne').2.2, (softmax_log_odds z i j hT2.ne').2.2]
  have hpos : 0 < |z i - z j| := abs_pos.mpr (sub_ne_zero.mpr hne)
  refine ⟨?_, fun h => ⟨div_pos h hT1, div_pos h hT2⟩,
    fun h => ⟨div_neg_of_neg_of_pos h hT1, div_neg_of_neg_of_pos h hT2⟩⟩
  rw [abs_div, abs_div, abs_of_pos hT2, abs_of_pos hT1]
  exact div_lt_div_of_pos_left hpos hT1 hT12

/-- **Pigeonhole quantisation-error floor** (not a Shannon rate-distortion theorem).
In a seminormed group, if `M` points have pairwise separation `≥ δ` and a quantiser uses only
`K < M` codewords (`enc : Fin M → Fin K`, `dec : Fin K → E`), some point has reconstruction error
`≥ δ/2`.  Proof: two points share a codeword; triangle inequality. -/
theorem pigeonhole_quantisation_error_floor {E : Type*} [SeminormedAddCommGroup E]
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

/-- **The `δ/2` floor is attained.**  For the three points `0, 1, 2 ∈ ℝ` (`δ = 1`) and `K = 2`
codewords, the quantiser `enc = (0 ↦ 0, 1 ↦ 0, 2 ↦ 1)`, `dec = (1/2, 2)` has maximal error
exactly `1/2 = δ/2`. -/
theorem pigeonhole_floor_attained :
    let x : Fin 3 → ℝ := fun i => (i : ℕ)
    let enc : Fin 3 → Fin 2 := fun i => if (i : ℕ) ≤ 1 then 0 else 1
    let dec : Fin 2 → ℝ := fun c => if c = 0 then 1 / 2 else 2
    (∀ i j, i ≠ j → 1 ≤ ‖x i - x j‖) ∧ (∀ i, ‖x i - dec (enc i)‖ ≤ 1 / 2) ∧
      ‖x 0 - dec (enc 0)‖ = 1 / 2 := by
  intro x enc dec
  refine ⟨?_, ?_, ?_⟩
  · intro i j hij
    fin_cases i <;> fin_cases j <;> simp_all [x] <;> try norm_num
  · intro i
    fin_cases i <;> simp [x, enc, dec, abs_le]
    all_goals norm_num
  · simp [x, enc, dec]; try norm_num

end Formal.Stats.DistillCorpus
