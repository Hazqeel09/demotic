import Mathlib.Analysis.MeanInequalities
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Formal.Stats.Divergence

/-!
# Probabilistic Consensus Scoring, Log-Odds Ambiguity, and Prior-Shift Calibration

Lean 4 / Mathlib formalization (finite outcome sets) of classical identities for
multi-predictor probability aggregation and calibration:

1. `brier_ambiguity_and_propriety`: Exact strict propriety of the Brier score and the
   exact Krogh–Vedelsby ensemble ambiguity decomposition for linear probability pooling.
2. `logpool_chernoff_ambiguity`: Exact generalized Chernoff affinity bound `Z_w ≤ 1`
   (`C_w(P) = -ln Z_w ≥ 0`), exact log-loss / KL ambiguity decomposition for logarithmic
   (log-odds) pooling `KL(Q ‖ P_log) = ∑ w_m KL(Q ‖ P_m) - C_w(P)`, and unique forward-KL
   centroid optimality of `P_log`.
3. `linpool_vs_logpool_exact_gap`: Exact comparison identity between linear and log-odds
   opinion pools under any ground truth `Q`:
   `KL(Q ‖ P_lin) - KL(Q ‖ P_log) = C_w(P) - E_Q[δ]`,
   where `δ(x) = ln(P_lin(x) / ∏ P_m(x)^{w_m}) ≥ 0` is the pointwise AM–GM disagreement,
   yielding `KL(P_log ‖ P_lin) ≤ C_w(P) ≤ E_{P_lin}[δ]` and the exact Jeffreys symmetry
   `KL(P_log ‖ P_lin) + KL(P_lin ‖ P_log) = E_{P_lin}[δ] - E_{P_log}[δ]`.
4. `linpool_jsd_centroid_ceiling`: Exact reverse-KL centroid optimality of linear pooling
   `∑ w_m KL(P_m ‖ R) = JSD_w(P) + KL(P_lin ‖ R)`, exact Shannon entropy-excess identity
   `JSD_w(P) = H(P_lin) - ∑ w_m H(P_m)`, and the ceiling `JSD_w(P) ≤ H(w) = -∑ w_m ln w_m`
   (attainment not claimed).
4b. `pool_centroid_unique`: `P_log` is the unique forward-KL minimiser and `P_lin` the unique
   reverse-KL minimiser of the weighted averages.
5. `bayes_prior_shift_logit_law`: Exact Bayes posterior recalibration under class-prevalence
   shift `π_0 → π_1`: `logit(p_1) = logit(p_0) + ln((π_1 (1 - π_0)) / (π_0 (1 - π_1)))`,
   together with strict monotonicity preserving pairwise score rankings (ROC-AUC invariance).
-/

namespace Formal.Stats.Consensus

open Finset Solved.Stats

/-! ### Core Definitions -/

/-- Expected Brier score `B(Q, R) = ∑_x Q(x) (1 - 2 R(x)) + ∑_x R(x)^2`. -/
def expectedBrier {α : Type*} [Fintype α] (Q R : α → ℝ) : ℝ :=
  (∑ x : α, Q x * (1 - 2 * R x)) + ∑ x : α, R x ^ 2

/-- Linear opinion pool (arithmetic consensus) `P_lin(x) = ∑_m w_m P_m(x)`. -/
def linPool {α : Type*} {M : ℕ} (w : Fin M → ℝ) (P : Fin M → α → ℝ) (x : α) : ℝ :=
  ∑ m : Fin M, w m * P m x

/-- Unnormalized geometric mean `g_w(x) = ∏_m P_m(x)^{w_m}`. -/
noncomputable def geomUnnorm {α : Type*} {M : ℕ} (w : Fin M → ℝ) (P : Fin M → α → ℝ) (x : α) : ℝ :=
  ∏ m : Fin M, P m x ^ w m

/-- Generalized Chernoff affinity `Z_w = ∑_x ∏_m P_m(x)^{w_m}`. -/
noncomputable def chernoffAffinity {α : Type*} [Fintype α] {M : ℕ}
    (w : Fin M → ℝ) (P : Fin M → α → ℝ) : ℝ :=
  ∑ x : α, geomUnnorm w P x

/-- Generalized Chernoff disagreement `C_w(P) = -ln Z_w`. -/
noncomputable def chernoffDisagree {α : Type*} [Fintype α] {M : ℕ}
    (w : Fin M → ℝ) (P : Fin M → α → ℝ) : ℝ :=
  -Real.log (chernoffAffinity w P)

/-- Logarithmic (log-odds) opinion pool `P_log(x) = g_w(x) / Z_w`. -/
noncomputable def logPool {α : Type*} [Fintype α] {M : ℕ}
    (w : Fin M → ℝ) (P : Fin M → α → ℝ) (x : α) : ℝ :=
  geomUnnorm w P x / chernoffAffinity w P

/-- Pointwise AM–GM log-ratio disagreement `δ(x) = ln(P_lin(x) / ∏_m P_m(x)^{w_m})`. -/
noncomputable def amgmDisagree {α : Type*} {M : ℕ}
    (w : Fin M → ℝ) (P : Fin M → α → ℝ) (x : α) : ℝ :=
  Real.log (linPool w P x / geomUnnorm w P x)

/-- Shannon entropy `H(p) = -∑_x p(x) ln p(x)`. -/
noncomputable def shannonEntropy {α : Type*} [Fintype α] (p : α → ℝ) : ℝ :=
  -∑ x : α, p x * Real.log (p x)

/-- Weighted Jensen–Shannon divergence `JSD_w(P) = ∑_m w_m KL(P_m ‖ P_lin)`. -/
noncomputable def weightedJSD {α : Type*} [Fintype α] {M : ℕ}
    (w : Fin M → ℝ) (P : Fin M → α → ℝ) : ℝ :=
  ∑ m : Fin M, w m * finKL (P m) (linPool w P)

/-- Binary log-odds `logit(p) = ln(p / (1 - p))`. -/
noncomputable def logit (p : ℝ) : ℝ := Real.log (p / (1 - p))

/-- Bayes posterior `p(π, L) = π L / (π L + (1 - π))` given prior `π` and likelihood ratio `L`. -/
noncomputable def bayesPost (π L : ℝ) : ℝ := π * L / (π * L + (1 - π))

/-! ### Part 1: Brier Score Strict Propriety & Ensemble Ambiguity Decomposition -/

/-- **Theorem 21.1 (Brier Strict Propriety & Krogh–Vedelsby Ambiguity Decomposition).**
1. Exact strict propriety: `B(Q, R) - B(Q, Q) = ∑_x (Q x - R x)^2 ≥ 0`, with equality iff `R = Q`.
2. Exact linear-pool ambiguity decomposition:
   `B(Q, P_lin) = ∑_m w_m B(Q, P_m) - ∑_m w_m ∑_x (P_m x - P_lin x)^2 ≤ ∑_m w_m B(Q, P_m)`. -/
theorem brier_ambiguity_and_propriety {α : Type*} [Fintype α] {M : ℕ}
    (Q R : α → ℝ) (w : Fin M → ℝ) (P : Fin M → α → ℝ)
    (hw0 : ∀ m, 0 ≤ w m) (hwsum : ∑ m : Fin M, w m = 1) :
    expectedBrier Q R - expectedBrier Q Q = ∑ x : α, (Q x - R x) ^ 2 ∧
    0 ≤ expectedBrier Q R - expectedBrier Q Q ∧
    (expectedBrier Q R = expectedBrier Q Q ↔ R = Q) ∧
    expectedBrier Q (linPool w P) =
      (∑ m : Fin M, w m * expectedBrier Q (P m)) -
      ∑ m : Fin M, w m * ∑ x : α, (P m x - linPool w P x) ^ 2 ∧
    expectedBrier Q (linPool w P) ≤ ∑ m : Fin M, w m * expectedBrier Q (P m) := by
  have hprop : expectedBrier Q R - expectedBrier Q Q = ∑ x : α, (Q x - R x) ^ 2 := by
    unfold expectedBrier
    calc ((∑ x : α, Q x * (1 - 2 * R x)) + ∑ x : α, R x ^ 2) -
          ((∑ x : α, Q x * (1 - 2 * Q x)) + ∑ x : α, Q x ^ 2)
        = (∑ x : α, (Q x * (1 - 2 * R x) - Q x * (1 - 2 * Q x))) +
          ∑ x : α, (R x ^ 2 - Q x ^ 2) := by
            rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib]; ring
      _ = ∑ x : α, ((Q x * (1 - 2 * R x) - Q x * (1 - 2 * Q x)) + (R x ^ 2 - Q x ^ 2)) :=
            (Finset.sum_add_distrib).symm
      _ = ∑ x : α, (Q x - R x) ^ 2 := Finset.sum_congr rfl (fun x _ => by ring)
  have hprop_nn : 0 ≤ expectedBrier Q R - expectedBrier Q Q := by
    rw [hprop]; exact Finset.sum_nonneg (fun _ _ => sq_nonneg _)
  have hprop_iff : expectedBrier Q R = expectedBrier Q Q ↔ R = Q := by
    rw [← sub_eq_zero, hprop, Finset.sum_eq_zero_iff_of_nonneg (fun _ _ => sq_nonneg _)]
    constructor
    · intro h; funext x
      have hx := h x (Finset.mem_univ x)
      linarith [sq_eq_zero_iff.mp hx]
    · intro h x _; rw [h]; ring
  have hamb : expectedBrier Q (linPool w P) =
      (∑ m : Fin M, w m * expectedBrier Q (P m)) -
      ∑ m : Fin M, w m * ∑ x : α, (P m x - linPool w P x) ^ 2 := by
    have hpt_var : ∀ x : α,
        (∑ m : Fin M, w m * P m x ^ 2) - linPool w P x ^ 2 =
          ∑ m : Fin M, w m * (P m x - linPool w P x) ^ 2 := by
      intro x
      have hexp : ∑ m : Fin M, w m * (P m x - linPool w P x) ^ 2 =
          (∑ m : Fin M, w m * P m x ^ 2) - 2 * linPool w P x * (∑ m : Fin M, w m * P m x) +
          linPool w P x ^ 2 * (∑ m : Fin M, w m) := by
        have h1 : ∀ m : Fin M, w m * (P m x - linPool w P x) ^ 2 =
            w m * P m x ^ 2 - 2 * linPool w P x * (w m * P m x) +
            linPool w P x ^ 2 * w m := fun m => by ring
        simp_rw [h1]
        rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
      rw [hexp, hwsum]
      change (∑ m : Fin M, w m * P m x ^ 2) - linPool w P x ^ 2 =
        (∑ m : Fin M, w m * P m x ^ 2) - 2 * linPool w P x * linPool w P x + linPool w P x ^ 2 * 1
      ring
    have hlin_term : ∑ m : Fin M, w m * ∑ x : α, Q x * (1 - 2 * P m x) =
        ∑ x : α, Q x * (1 - 2 * linPool w P x) := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl (fun x _ => ?_)
      have h1 : ∀ m : Fin M, w m * (Q x * (1 - 2 * P m x)) =
          Q x * w m - 2 * Q x * (w m * P m x) := fun m => by ring
      simp_rw [h1]
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hwsum]
      unfold linPool; ring
    have hsq_term : (∑ m : Fin M, w m * ∑ x : α, P m x ^ 2) -
        ∑ m : Fin M, w m * ∑ x : α, (P m x - linPool w P x) ^ 2 =
        ∑ x : α, linPool w P x ^ 2 := by
      have h1 : ∑ m : Fin M, w m * ∑ x : α, P m x ^ 2 =
          ∑ x : α, ∑ m : Fin M, w m * P m x ^ 2 := by
        simp_rw [Finset.mul_sum]; exact Finset.sum_comm
      have h2 : ∑ m : Fin M, w m * ∑ x : α, (P m x - linPool w P x) ^ 2 =
          ∑ x : α, ∑ m : Fin M, w m * (P m x - linPool w P x) ^ 2 := by
        simp_rw [Finset.mul_sum]; exact Finset.sum_comm
      rw [h1, h2, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun x _ => ?_)
      linarith [hpt_var x]
    unfold expectedBrier
    simp_rw [mul_add]
    rw [Finset.sum_add_distrib, hlin_term]
    linarith [hsq_term]
  have hamb_nn : 0 ≤ ∑ m : Fin M, w m * ∑ x : α, (P m x - linPool w P x) ^ 2 :=
    Finset.sum_nonneg (fun m _ => mul_nonneg (hw0 m) (Finset.sum_nonneg (fun _ _ => sq_nonneg _)))
  exact ⟨hprop, hprop_nn, hprop_iff, hamb, by linarith⟩

/-! ### Helper Lemmas on Geometric & Linear Pools -/

lemma geomUnnorm_pos {α : Type*} {M : ℕ} {w : Fin M → ℝ} {P : Fin M → α → ℝ}
    (hPpos : ∀ m x, 0 < P m x) (x : α) : 0 < geomUnnorm w P x :=
  Finset.prod_pos (fun m _ => Real.rpow_pos_of_pos (hPpos m x) (w m))

lemma geomUnnorm_le_linPool {α : Type*} {M : ℕ} {w : Fin M → ℝ} {P : Fin M → α → ℝ}
    (hw0 : ∀ m, 0 ≤ w m) (hwsum : ∑ m : Fin M, w m = 1)
    (hPpos : ∀ m x, 0 < P m x) (x : α) :
    geomUnnorm w P x ≤ linPool w P x :=
  Real.geom_mean_le_arith_mean_weighted Finset.univ w (fun m => P m x)
    (fun m _ => hw0 m) hwsum (fun m _ => le_of_lt (hPpos m x))

lemma chernoffAffinity_pos {α : Type*} [Fintype α] [Nonempty α] {M : ℕ}
    {w : Fin M → ℝ} {P : Fin M → α → ℝ} (hPpos : ∀ m x, 0 < P m x) :
    0 < chernoffAffinity w P :=
  Finset.sum_pos (fun x _ => geomUnnorm_pos hPpos x) Finset.univ_nonempty

lemma chernoffAffinity_le_one {α : Type*} [Fintype α] {M : ℕ}
    {w : Fin M → ℝ} {P : Fin M → α → ℝ}
    (hw0 : ∀ m, 0 ≤ w m) (hwsum : ∑ m : Fin M, w m = 1)
    (hPpos : ∀ m x, 0 < P m x) (hPsum : ∀ m, ∑ x : α, P m x = 1) :
    chernoffAffinity w P ≤ 1 := by
  calc chernoffAffinity w P
      = ∑ x : α, geomUnnorm w P x := rfl
    _ ≤ ∑ x : α, linPool w P x :=
        Finset.sum_le_sum (fun x _ => geomUnnorm_le_linPool hw0 hwsum hPpos x)
    _ = ∑ m : Fin M, w m * ∑ x : α, P m x := by
        unfold linPool; rw [Finset.sum_comm]
        exact Finset.sum_congr rfl (fun m _ => (Finset.mul_sum _ _ _).symm)
    _ = ∑ m : Fin M, w m := Finset.sum_congr rfl (fun m _ => by rw [hPsum m, mul_one])
    _ = 1 := hwsum

lemma log_geomUnnorm {α : Type*} {M : ℕ} {w : Fin M → ℝ} {P : Fin M → α → ℝ}
    (hPpos : ∀ m x, 0 < P m x) (x : α) :
    Real.log (geomUnnorm w P x) = ∑ m : Fin M, w m * Real.log (P m x) := by
  unfold geomUnnorm
  rw [Real.log_prod (fun m _ => ne_of_gt (Real.rpow_pos_of_pos (hPpos m x) (w m)))]
  exact Finset.sum_congr rfl (fun m _ => Real.log_rpow (hPpos m x) (w m))

/-! ### Part 2: Log-Odds Pooling Exact Chernoff Ambiguity Decomposition -/

/-- **Theorem 21.2 (Logarithmic Pooling Exact Chernoff Ambiguity & Forward-KL Centroid).**
For any ensemble of strictly positive distributions `P_m` (`∑_x P_m x = 1`) with weights
`w_m ≥ 0` (`∑ w_m = 1`) and ANY target distribution `Q` (`Q x ≥ 0`, `∑ Q x = 1`):
1. `0 < Z_w ≤ 1` and `0 ≤ C_w(P) = -ln Z_w`;
2. **Exact log-loss / KL ambiguity decomposition:**
   `KL(Q ‖ P_log) = ∑_m w_m KL(Q ‖ P_m) - C_w(P) ≤ ∑_m w_m KL(Q ‖ P_m)`;
3. **Forward-KL centroid:** `∑_m w_m KL(Q ‖ P_m) = KL(Q ‖ P_log) + C_w(P) ≥ C_w(P)`
   (uniqueness of the minimiser is `pool_centroid_unique`). -/
theorem logpool_chernoff_ambiguity {α : Type*} [Fintype α] [Nonempty α] {M : ℕ}
    (w : Fin M → ℝ) (P : Fin M → α → ℝ) (Q : α → ℝ)
    (hw0 : ∀ m, 0 ≤ w m) (hwsum : ∑ m : Fin M, w m = 1)
    (hPpos : ∀ m x, 0 < P m x) (hPsum : ∀ m, ∑ x : α, P m x = 1)
    (hQ0 : ∀ x, 0 ≤ Q x) (hQsum : ∑ x : α, Q x = 1) :
    0 < chernoffAffinity w P ∧
    chernoffAffinity w P ≤ 1 ∧
    0 ≤ chernoffDisagree w P ∧
    finKL Q (logPool w P) = (∑ m : Fin M, w m * finKL Q (P m)) - chernoffDisagree w P ∧
    finKL Q (logPool w P) ≤ ∑ m : Fin M, w m * finKL Q (P m) ∧
    chernoffDisagree w P ≤ ∑ m : Fin M, w m * finKL Q (P m) ∧
    ∑ m : Fin M, w m * finKL (logPool w P) (P m) = chernoffDisagree w P := by
  have hZpos : 0 < chernoffAffinity w P := chernoffAffinity_pos hPpos
  have hZle1 : chernoffAffinity w P ≤ 1 := chernoffAffinity_le_one hw0 hwsum hPpos hPsum
  have hCnn : 0 ≤ chernoffDisagree w P := by
    unfold chernoffDisagree
    have hlog : Real.log (chernoffAffinity w P) ≤ 0 := Real.log_nonpos (le_of_lt hZpos) hZle1
    linarith
  have hlogP_pos : ∀ x, 0 < logPool w P x := fun x => div_pos (geomUnnorm_pos hPpos x) hZpos
  have hlogP_sum : ∑ x : α, logPool w P x = 1 := by
    unfold logPool
    rw [← Finset.sum_div]
    exact div_self (ne_of_gt hZpos)
  have hkl_id : ∀ R : α → ℝ, (∑ x : α, R x = 1) →
      finKL R (logPool w P) = (∑ m : Fin M, w m * finKL R (P m)) - chernoffDisagree w P := by
    intro R hRsum
    unfold finKL logPool chernoffDisagree
    have hpt : ∀ x : α,
        R x * Real.log (R x / (geomUnnorm w P x / chernoffAffinity w P)) =
          (∑ m : Fin M, w m * (R x * Real.log (R x / P m x))) +
          R x * Real.log (chernoffAffinity w P) := by
      intro x
      by_cases hRx : R x = 0
      · simp [hRx]
      · have hgx : 0 < geomUnnorm w P x := geomUnnorm_pos hPpos x
        have h1 : Real.log (R x / (geomUnnorm w P x / chernoffAffinity w P)) =
            Real.log (R x) - Real.log (geomUnnorm w P x) + Real.log (chernoffAffinity w P) := by
          rw [Real.log_div hRx (ne_of_gt (div_pos hgx hZpos)),
              Real.log_div (ne_of_gt hgx) (ne_of_gt hZpos)]
          ring
        have h2 : ∑ m : Fin M, w m * (R x * Real.log (R x / P m x)) =
            R x * (Real.log (R x) - ∑ m : Fin M, w m * Real.log (P m x)) := by
          have hterm : ∀ m : Fin M, w m * (R x * Real.log (R x / P m x)) =
              R x * Real.log (R x) * w m - R x * (w m * Real.log (P m x)) := by
            intro m; rw [Real.log_div hRx (ne_of_gt (hPpos m x))]; ring
          simp_rw [hterm]
          rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hwsum, mul_one]
          ring
        rw [h1, h2, log_geomUnnorm hPpos x]; ring
    calc ∑ x : α, R x * Real.log (R x / (geomUnnorm w P x / chernoffAffinity w P))
        = ∑ x : α, ((∑ m : Fin M, w m * (R x * Real.log (R x / P m x))) +
            R x * Real.log (chernoffAffinity w P)) :=
            Finset.sum_congr rfl (fun x _ => hpt x)
      _ = (∑ x : α, ∑ m : Fin M, w m * (R x * Real.log (R x / P m x))) +
            ∑ x : α, R x * Real.log (chernoffAffinity w P) := Finset.sum_add_distrib
      _ = (∑ m : Fin M, w m * ∑ x : α, R x * Real.log (R x / P m x)) +
            Real.log (chernoffAffinity w P) := by
            rw [Finset.sum_comm, ← Finset.sum_mul, hRsum, one_mul]
            congr 1; exact Finset.sum_congr rfl (fun m _ => (Finset.mul_sum _ _ _).symm)
      _ = (∑ m : Fin M, w m * ∑ x : α, R x * Real.log (R x / P m x)) -
            -Real.log (chernoffAffinity w P) := by ring
  have hQ_id := hkl_id Q hQsum
  have hkl_nn : 0 ≤ finKL Q (logPool w P) :=
    finKL_nonneg hQ0 (fun x => le_of_lt (hlogP_pos x)) hQsum hlogP_sum (fun x _ => hlogP_pos x)
  have hself : finKL (logPool w P) (logPool w P) = 0 := by
    unfold finKL
    refine Finset.sum_eq_zero (fun x _ => ?_)
    rw [div_self (ne_of_gt (hlogP_pos x)), Real.log_one, mul_zero]
  have hlogP_id := hkl_id (logPool w P) hlogP_sum
  rw [hself] at hlogP_id
  exact ⟨hZpos, hZle1, hCnn, hQ_id, by linarith, by linarith, by linarith⟩

/-! ### Part 3: Exact Linear-Pool vs. Log-Pool Gap & Jeffreys Symmetry -/

/-- **Theorem 21.3 (Exact Linear-Pool vs. Log-Pool Comparison & Jeffreys Disagreement Law).**
For any ensemble of strictly positive distributions `P_m` (`∑_x P_m x = 1`), weights `w_m ≥ 0`
(`∑ w_m = 1`), and any target distribution `Q` (`∑ Q x = 1`):
1. Pointwise AM–GM nonnegativity: `0 ≤ δ(x) = ln(P_lin(x) / ∏ P_m(x)^{w_m})`;
2. **Exact pool comparison identity:**
   `KL(Q ‖ P_lin) - KL(Q ‖ P_log) = C_w(P) - ∑_x Q(x) δ(x)`
   (so `P_log` strictly beats `P_lin` iff `E_Q[δ] < C_w(P)`);
3. **Universal divergence bounds:** `KL(P_log ‖ P_lin) ≤ C_w(P) ≤ ∑_x P_lin(x) δ(x)`;
4. **Exact Jeffreys symmetry:**
   `KL(P_log ‖ P_lin) + KL(P_lin ‖ P_log) = (∑_x P_lin(x) δ(x)) - (∑_x P_log(x) δ(x))`. -/
theorem linpool_vs_logpool_exact_gap {α : Type*} [Fintype α] [Nonempty α] {M : ℕ}
    (w : Fin M → ℝ) (P : Fin M → α → ℝ) (Q : α → ℝ)
    (hw0 : ∀ m, 0 ≤ w m) (hwsum : ∑ m : Fin M, w m = 1)
    (hPpos : ∀ m x, 0 < P m x) (hPsum : ∀ m, ∑ x : α, P m x = 1)
    (hQsum : ∑ x : α, Q x = 1) :
    (∀ x : α, 0 ≤ amgmDisagree w P x) ∧
    finKL Q (linPool w P) - finKL Q (logPool w P) =
      chernoffDisagree w P - ∑ x : α, Q x * amgmDisagree w P x ∧
    finKL (logPool w P) (linPool w P) ≤ chernoffDisagree w P ∧
    chernoffDisagree w P ≤ ∑ x : α, linPool w P x * amgmDisagree w P x ∧
    finKL (logPool w P) (linPool w P) + finKL (linPool w P) (logPool w P) =
      (∑ x : α, linPool w P x * amgmDisagree w P x) -
      (∑ x : α, logPool w P x * amgmDisagree w P x) := by
  have hZpos : 0 < chernoffAffinity w P := chernoffAffinity_pos hPpos
  have hlin_pos : ∀ x, 0 < linPool w P x := fun x =>
    lt_of_lt_of_le (geomUnnorm_pos hPpos x) (geomUnnorm_le_linPool hw0 hwsum hPpos x)
  have hlogP_pos : ∀ x, 0 < logPool w P x := fun x => div_pos (geomUnnorm_pos hPpos x) hZpos
  have hlin_sum : ∑ x : α, linPool w P x = 1 := by
    unfold linPool; rw [Finset.sum_comm]
    calc ∑ m : Fin M, ∑ x : α, w m * P m x
        = ∑ m : Fin M, w m * ∑ x : α, P m x :=
          Finset.sum_congr rfl (fun m _ => (Finset.mul_sum _ _ _).symm)
      _ = ∑ m : Fin M, w m := Finset.sum_congr rfl (fun m _ => by rw [hPsum m, mul_one])
      _ = 1 := hwsum
  have hlogP_sum : ∑ x : α, logPool w P x = 1 := by
    unfold logPool; rw [← Finset.sum_div]; exact div_self (ne_of_gt hZpos)
  have hδ_nn : ∀ x : α, 0 ≤ amgmDisagree w P x := by
    intro x
    unfold amgmDisagree
    have hge1 : 1 ≤ linPool w P x / geomUnnorm w P x :=
      (one_le_div (geomUnnorm_pos hPpos x)).mpr (geomUnnorm_le_linPool hw0 hwsum hPpos x)
    exact Real.log_nonneg hge1
  have hgap_id : ∀ R : α → ℝ, (∑ x : α, R x = 1) →
      finKL R (linPool w P) - finKL R (logPool w P) =
        chernoffDisagree w P - ∑ x : α, R x * amgmDisagree w P x := by
    intro R hRsum
    unfold finKL logPool chernoffDisagree amgmDisagree
    rw [← Finset.sum_sub_distrib]
    have hpt : ∀ x : α,
        R x * Real.log (R x / linPool w P x) -
          R x * Real.log (R x / (geomUnnorm w P x / chernoffAffinity w P)) =
          R x * (-Real.log (chernoffAffinity w P)) -
            R x * Real.log (linPool w P x / geomUnnorm w P x) := by
      intro x
      by_cases hRx : R x = 0
      · simp [hRx]
      · have hgx : 0 < geomUnnorm w P x := geomUnnorm_pos hPpos x
        rw [Real.log_div hRx (ne_of_gt (hlin_pos x)),
            Real.log_div hRx (ne_of_gt (div_pos hgx hZpos)),
            Real.log_div (ne_of_gt hgx) (ne_of_gt hZpos),
            Real.log_div (ne_of_gt (hlin_pos x)) (ne_of_gt hgx)]
        ring
    calc ∑ x : α, (R x * Real.log (R x / linPool w P x) -
            R x * Real.log (R x / (geomUnnorm w P x / chernoffAffinity w P)))
        = ∑ x : α, (R x * (-Real.log (chernoffAffinity w P)) -
            R x * Real.log (linPool w P x / geomUnnorm w P x)) :=
            Finset.sum_congr rfl (fun x _ => hpt x)
      _ = (∑ x : α, R x * (-Real.log (chernoffAffinity w P))) -
            ∑ x : α, R x * Real.log (linPool w P x / geomUnnorm w P x) :=
            Finset.sum_sub_distrib _ _
      _ = -Real.log (chernoffAffinity w P) -
            ∑ x : α, R x * Real.log (linPool w P x / geomUnnorm w P x) := by
            rw [← Finset.sum_mul, hRsum, one_mul]
  have hQ_gap := hgap_id Q hQsum
  have hlog_gap := hgap_id (logPool w P) hlogP_sum
  have hlin_gap := hgap_id (linPool w P) hlin_sum
  have hself_log : finKL (logPool w P) (logPool w P) = 0 := by
    unfold finKL
    exact Finset.sum_eq_zero (fun x _ => by
      rw [div_self (ne_of_gt (hlogP_pos x)), Real.log_one, mul_zero])
  have hself_lin : finKL (linPool w P) (linPool w P) = 0 := by
    unfold finKL
    exact Finset.sum_eq_zero (fun x _ => by
      rw [div_self (ne_of_gt (hlin_pos x)), Real.log_one, mul_zero])
  rw [hself_log, sub_zero] at hlog_gap
  rw [hself_lin, zero_sub] at hlin_gap
  have hElog_nn : 0 ≤ ∑ x : α, logPool w P x * amgmDisagree w P x :=
    Finset.sum_nonneg (fun x _ => mul_nonneg (le_of_lt (hlogP_pos x)) (hδ_nn x))
  have hkl_lin_log_nn : 0 ≤ finKL (linPool w P) (logPool w P) :=
    finKL_nonneg (fun x => le_of_lt (hlin_pos x)) (fun x => le_of_lt (hlogP_pos x))
      hlin_sum hlogP_sum (fun x _ => hlogP_pos x)
  exact ⟨hδ_nn, hQ_gap, by linarith, by linarith, by linarith⟩

/-! ### Part 4: Linear-Pool Jensen–Shannon Centroid & Weight-Entropy Ceiling -/

/-- **Theorem 21.4 (Linear-Pool Jensen–Shannon Centroid & Weight-Entropy Ceiling).**
For any ensemble of strictly positive distributions `P_m` (`∑_x P_m x = 1`), strictly positive
weights `w_m > 0` (`∑ w_m = 1`), and any positive distribution `R`:
1. Exact reverse-KL centroid decomposition: `∑_m w_m KL(P_m ‖ R) = JSD_w(P) + KL(P_lin ‖ R)`;
2. Exact entropy-excess identity: `JSD_w(P) = H(P_lin) - ∑_m w_m H(P_m) ≥ 0`;
3. Universal ceiling (attainment is not claimed): `JSD_w(P) ≤ H(w) = -∑_m w_m ln w_m`. -/
theorem linpool_jsd_centroid_ceiling {α : Type*} [Fintype α] [Nonempty α] {M : ℕ}
    (w : Fin M → ℝ) (P : Fin M → α → ℝ) (R : α → ℝ)
    (hwpos : ∀ m, 0 < w m) (hwsum : ∑ m : Fin M, w m = 1)
    (hPpos : ∀ m x, 0 < P m x) (hPsum : ∀ m, ∑ x : α, P m x = 1)
    (hRpos : ∀ x, 0 < R x) :
    ∑ m : Fin M, w m * finKL (P m) R = weightedJSD w P + finKL (linPool w P) R ∧
    weightedJSD w P = shannonEntropy (linPool w P) - ∑ m : Fin M, w m * shannonEntropy (P m) ∧
    0 ≤ weightedJSD w P ∧
    weightedJSD w P ≤ shannonEntropy w := by
  have hlin_pos : ∀ x, 0 < linPool w P x := fun x =>
    lt_of_lt_of_le (geomUnnorm_pos hPpos x)
      (geomUnnorm_le_linPool (fun m => le_of_lt (hwpos m)) hwsum hPpos x)
  have hlin_sum : ∑ x : α, linPool w P x = 1 := by
    unfold linPool; rw [Finset.sum_comm]
    calc ∑ m : Fin M, ∑ x : α, w m * P m x
        = ∑ m : Fin M, w m * ∑ x : α, P m x :=
          Finset.sum_congr rfl (fun m _ => (Finset.mul_sum _ _ _).symm)
      _ = ∑ m : Fin M, w m := Finset.sum_congr rfl (fun m _ => by rw [hPsum m, mul_one])
      _ = 1 := hwsum
  have hcent : ∑ m : Fin M, w m * finKL (P m) R = weightedJSD w P + finKL (linPool w P) R := by
    unfold weightedJSD finKL
    have hsplit : ∀ m : Fin M,
        w m * ∑ x : α, P m x * Real.log (P m x / R x) =
          w m * ∑ x : α, P m x * Real.log (P m x / linPool w P x) +
          ∑ x : α, (w m * P m x) * Real.log (linPool w P x / R x) := by
      intro m
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl (fun x _ => ?_)
      rw [Real.log_div (ne_of_gt (hPpos m x)) (ne_of_gt (hRpos x)),
          Real.log_div (ne_of_gt (hPpos m x)) (ne_of_gt (hlin_pos x)),
          Real.log_div (ne_of_gt (hlin_pos x)) (ne_of_gt (hRpos x))]
      ring
    simp_rw [hsplit]
    rw [Finset.sum_add_distrib]
    congr 1
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun x _ => ?_)
    rw [← Finset.sum_mul]; rfl
  have hent : weightedJSD w P =
      shannonEntropy (linPool w P) - ∑ m : Fin M, w m * shannonEntropy (P m) := by
    unfold weightedJSD finKL shannonEntropy
    have h1 : ∀ m : Fin M,
        w m * ∑ x : α, P m x * Real.log (P m x / linPool w P x) =
          -(w m * (-∑ x : α, P m x * Real.log (P m x))) -
          ∑ x : α, (w m * P m x) * Real.log (linPool w P x) := by
      intro m
      rw [mul_neg, neg_neg, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl (fun x _ => ?_)
      rw [Real.log_div (ne_of_gt (hPpos m x)) (ne_of_gt (hlin_pos x))]; ring
    simp_rw [h1]
    rw [Finset.sum_sub_distrib, Finset.sum_neg_distrib, Finset.sum_comm]
    have h2 : ∑ x : α, ∑ m : Fin M, w m * P m x * Real.log (linPool w P x) =
        ∑ x : α, linPool w P x * Real.log (linPool w P x) :=
      Finset.sum_congr rfl (fun x _ => by rw [← Finset.sum_mul]; rfl)
    rw [h2]; ring
  have hjsd_nn : 0 ≤ weightedJSD w P := by
    unfold weightedJSD
    exact Finset.sum_nonneg (fun m _ =>
      mul_nonneg (le_of_lt (hwpos m))
        (finKL_nonneg (fun x => le_of_lt (hPpos m x)) (fun x => le_of_lt (hlin_pos x))
          (hPsum m) hlin_sum (fun x _ => hlin_pos x)))
  have hjsd_le : weightedJSD w P ≤ shannonEntropy w := by
    unfold weightedJSD finKL shannonEntropy
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_le_sum (fun m _ => ?_)
    have hkl_le : ∑ x : α, P m x * Real.log (P m x / linPool w P x) ≤ -Real.log (w m) := by
      calc ∑ x : α, P m x * Real.log (P m x / linPool w P x)
          ≤ ∑ x : α, P m x * (-Real.log (w m)) := by
            refine Finset.sum_le_sum (fun x _ => ?_)
            have hwm_le : w m * P m x ≤ linPool w P x := by
              unfold linPool
              exact Finset.single_le_sum (f := fun k => w k * P k x)
                (fun k _ => mul_nonneg (le_of_lt (hwpos k)) (le_of_lt (hPpos k x)))
                (Finset.mem_univ m)
            have hrat : P m x / linPool w P x ≤ (w m)⁻¹ := by
              rw [div_le_iff₀ (hlin_pos x)]
              have := mul_le_mul_of_nonneg_left hwm_le (le_of_lt (inv_pos.mpr (hwpos m)))
              rw [← mul_assoc, inv_mul_cancel₀ (ne_of_gt (hwpos m)), one_mul] at this
              linarith
            have hlog_le : Real.log (P m x / linPool w P x) ≤ -Real.log (w m) := by
              rw [← Real.log_inv]
              exact Real.log_le_log (div_pos (hPpos m x) (hlin_pos x)) hrat
            exact mul_le_mul_of_nonneg_left hlog_le (le_of_lt (hPpos m x))
        _ = (∑ x : α, P m x) * (-Real.log (w m)) := (Finset.sum_mul _ _ _).symm
        _ = -Real.log (w m) := by rw [hPsum m, one_mul]
    have hm := mul_le_mul_of_nonneg_left hkl_le (le_of_lt (hwpos m))
    linarith
  exact ⟨hcent, hent, hjsd_nn, hjsd_le⟩

/-! ### Part 5: Exact Bayes Prior-Shift Log-Odds Recalibration & Ranking Invariance -/

/-- **Theorem 21.5 (Bayes Prior-Shift Log-Odds Recalibration & Strict Ranking Invariance).**
For source prior `π₀ ∈ (0, 1)`, target prior `π₁ ∈ (0, 1)`, and positive likelihood ratios
`L, L' > 0`:
1. Exact additive logit shift:
   `logit (bayesPost π₁ L) = logit (bayesPost π₀ L) + Real.log ((π₁ * (1 - π₀)) / (π₀ * (1 - π₁)))`;
2. Exact strict order preservation (ROC-AUC invariance under arbitrary prior shift):
   `bayesPost π₀ L < bayesPost π₀ L' ↔ bayesPost π₁ L < bayesPost π₁ L'`. -/
theorem bayes_prior_shift_logit_law {π₀ π₁ L L' : ℝ}
    (hπ₀0 : 0 < π₀) (hπ₀1 : π₀ < 1) (hπ₁0 : 0 < π₁) (hπ₁1 : π₁ < 1)
    (hL : 0 < L) (hL' : 0 < L') :
    logit (bayesPost π₁ L) =
      logit (bayesPost π₀ L) + Real.log ((π₁ * (1 - π₀)) / (π₀ * (1 - π₁))) ∧
    (bayesPost π₀ L < bayesPost π₀ L' ↔ bayesPost π₁ L < bayesPost π₁ L') := by
  have hodds : ∀ π x : ℝ, 0 < π → π < 1 → 0 < x →
      bayesPost π x / (1 - bayesPost π x) = (π / (1 - π)) * x := by
    intro π x h0 h1 hx
    unfold bayesPost
    have hden : 0 < π * x + (1 - π) := by nlinarith
    field_simp [ne_of_gt hden, show 1 - π ≠ 0 by linarith]
    ring
  constructor
  · unfold logit
    rw [hodds π₁ L hπ₁0 hπ₁1 hL, hodds π₀ L hπ₀0 hπ₀1 hL,
        ← Real.log_mul (ne_of_gt (mul_pos (div_pos hπ₀0 (by linarith)) hL))
          (ne_of_gt (div_pos (mul_pos hπ₁0 (by linarith)) (mul_pos hπ₀0 (by linarith))))]
    congr 1
    field_simp [ne_of_gt hπ₀0, show 1 - π₀ ≠ 0 by linarith, show 1 - π₁ ≠ 0 by linarith]
  · have hmono : ∀ π : ℝ, 0 < π → π < 1 → (bayesPost π L < bayesPost π L' ↔ L < L') := by
      intro π h0 h1
      unfold bayesPost
      have hd1 : 0 < π * L + (1 - π) := by nlinarith
      have hd2 : 0 < π * L' + (1 - π) := by nlinarith
      rw [div_lt_div_iff₀ hd1 hd2]
      have hfactor : π * L * (π * L' + (1 - π)) < π * L' * (π * L + (1 - π)) ↔
          0 < π * (1 - π) * (L' - L) := by
        constructor <;> intro h <;> nlinarith
      rw [hfactor]
      have hcoeff : 0 < π * (1 - π) := mul_pos h0 (by linarith)
      constructor
      · intro hpos
        have : 0 < L' - L := (mul_pos_iff_of_pos_left hcoeff).mp hpos
        linarith
      · intro hlt
        exact mul_pos hcoeff (by linarith)
    rw [hmono π₀ hπ₀0 hπ₀1, hmono π₁ hπ₁0 hπ₁1]


/-! ### Part 6: Uniqueness of the forward-KL and reverse-KL centroids -/

/-- `KL(p ‖ q) = 0` iff `p = q` for probability vectors (`p ≪ q`). Gibbs' equality case,
obtained from finite Pinsker. -/
lemma finKL_eq_zero_iff {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (habs : ∀ x, p x ≠ 0 → 0 < q x) :
    finKL p q = 0 ↔ p = q := by
  constructor
  · intro h0
    have hP := two_mul_finTV_sq_le_finKL hp0 hq0 hp hq habs
    have htv0 : finTV p q = 0 := by
      have hnn := finTV_nonneg p q
      nlinarith
    unfold finTV at htv0
    have hsum0 : ∑ x, |p x - q x| = 0 := by linarith
    funext x
    have := (Finset.sum_eq_zero_iff_of_nonneg (fun y _ => abs_nonneg (p y - q y))).mp
      hsum0 x (Finset.mem_univ x)
    have := abs_eq_zero.mp this
    linarith
  · rintro rfl
    unfold finKL
    refine Finset.sum_eq_zero (fun x _ => ?_)
    by_cases hx : p x = 0
    · simp [hx]
    · rw [div_self hx, Real.log_one, mul_zero]

/-- **Uniqueness of the centroids.** Under the hypotheses of `logpool_chernoff_ambiguity`:
`∑_m w_m KL(Q ‖ P_m) = C_w(P)` iff `Q = P_log`, so the forward-KL average
`Q ↦ ∑_m w_m KL(Q ‖ P_m)` over probability vectors `Q` has the logarithmic pool as its unique
minimiser, with minimum value `C_w(P)`. Under the hypotheses of `linpool_jsd_centroid_ceiling`
and a probability vector `R`: `∑_m w_m KL(P_m ‖ R) = JSD_w(P)` iff `R = P_lin`, so the linear
pool is the unique minimiser of the reverse-KL average, with minimum value `JSD_w(P)`
(Abbas 2009, Section 3). -/
theorem pool_centroid_unique {α : Type*} [Fintype α] [Nonempty α] {M : ℕ}
    (w : Fin M → ℝ) (P : Fin M → α → ℝ)
    (hwpos : ∀ m, 0 < w m) (hwsum : ∑ m : Fin M, w m = 1)
    (hPpos : ∀ m x, 0 < P m x) (hPsum : ∀ m, ∑ x : α, P m x = 1) :
    (∀ Q : α → ℝ, (∀ x, 0 ≤ Q x) → ∑ x, Q x = 1 →
      ((∑ m : Fin M, w m * finKL Q (P m) = chernoffDisagree w P) ↔ Q = logPool w P)) ∧
    (∀ R : α → ℝ, (∀ x, 0 < R x) → ∑ x, R x = 1 →
      ((∑ m : Fin M, w m * finKL (P m) R = weightedJSD w P) ↔ R = linPool w P)) := by
  have hw0 : ∀ m, 0 ≤ w m := fun m => (hwpos m).le
  have hZpos : 0 < chernoffAffinity w P := chernoffAffinity_pos hPpos
  have hlogP_pos : ∀ x, 0 < logPool w P x := fun x => div_pos (geomUnnorm_pos hPpos x) hZpos
  have hlogP_sum : ∑ x : α, logPool w P x = 1 := by
    unfold logPool
    rw [← Finset.sum_div]
    exact div_self (ne_of_gt hZpos)
  have hlin_pos : ∀ x, 0 < linPool w P x := fun x =>
    lt_of_lt_of_le (geomUnnorm_pos hPpos x) (geomUnnorm_le_linPool hw0 hwsum hPpos x)
  have hlin_sum : ∑ x : α, linPool w P x = 1 := by
    unfold linPool; rw [Finset.sum_comm]
    calc ∑ m : Fin M, ∑ x : α, w m * P m x
        = ∑ m : Fin M, w m * ∑ x : α, P m x :=
          Finset.sum_congr rfl (fun m _ => (Finset.mul_sum _ _ _).symm)
      _ = 1 := by simp [hPsum, hwsum]
  refine ⟨fun Q hQ0 hQsum => ?_, fun R hRpos hRsum => ?_⟩
  · have h := logpool_chernoff_ambiguity w P Q hw0 hwsum hPpos hPsum hQ0 hQsum
    have hkl := h.2.2.2.1
    rw [← finKL_eq_zero_iff hQ0 (fun x => (hlogP_pos x).le) hQsum hlogP_sum
      (fun x _ => hlogP_pos x)]
    constructor <;> intro h' <;> linarith
  · have h := linpool_jsd_centroid_ceiling w P R hwpos hwsum hPpos hPsum hRpos
    have hcent := h.1
    rw [show (R = linPool w P) = (linPool w P = R) from propext eq_comm,
      ← finKL_eq_zero_iff (fun x => (hlin_pos x).le) (fun x => (hRpos x).le) hlin_sum hRsum
      (fun x _ => hRpos x)]
    constructor <;> intro h' <;> linarith

end Formal.Stats.Consensus
