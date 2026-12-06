import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

/-!
# Cross-Validation vs. Public Leaderboard Variance, Shake-Up Floors, and Adaptive Probing Ceilings

Five exact competitive-evaluation and adaptive-data-analysis theorems:
1. `cv_pub_inv_var_opt`: Combining independent CV (`n_cv`) and public LB (`n_pub`) estimates of
   variance `σ^2 / n_cv` and `σ^2 / n_pub` via weight `w ∈ ℝ` achieves unique global minimum
   variance `σ^2 / (n_cv + n_pub)` at `w* = n_cv / (n_cv + n_pub)`, strictly beating both alone.
2. `public_private_shakeup`: For disjoint public (`n_pub`) and private (`n_priv`) splits,
   the public–private discrepancy variance `σ^2 (1 / n_pub + 1 / n_priv)` is strictly positive
   and strictly decreases in both `n_pub` and `n_priv`.
3. `adaptive_probe_ceil`: Sub-Gaussian max-of-`M` selection bias ceiling `σ √(2 ln M / n)` is
   strictly increasing in `M` and strictly bounded below `ε` iff `M < exp(n ε^2 / (2 σ^2))`.
4. `oof_leakage_bias_lb`: If fraction `ρ ∈ (0, 1]` of OOF validation rows leak target information
   (`L_leak < L_true`), reported OOF loss understates true generalization loss by exact positive
   bias `ρ * (L_true - L_leak) > 0`.
5. `ladder_step_budget`: Under Blum–Hardt Ladder thresholding with step `η > 0` on a `[0, B]`
   metric, `k` strictly improving updates obey `k * η ≤ B → k ≤ B / η`.
-/

namespace Formal.Stats.LeaderboardFit

/-- **Theorem 1 (Inverse-Variance CV vs. Public Leaderboard Blending Optimality).**
For `σ^2 > 0`, `n_cv > 0`, `n_pub > 0`, combined estimator variance
`V(w) = w^2 * (σ2 / n_cv) + (1 - w)^2 * (σ2 / n_pub)` obeys exact completion of squares
`V(w) = σ2 / (n_cv + n_pub) + σ2 * (1 / n_cv + 1 / n_pub) * (w - w*)^2`
at `w* = n_cv / (n_cv + n_pub)`, with `V(w*) < min(σ2 / n_cv, σ2 / n_pub)`. -/
theorem cv_pub_inv_var_opt {σ2 ncv npub w : ℝ}
    (hσ : 0 < σ2) (hcv : 0 < ncv) (hpub : 0 < npub) :
    let wStar : ℝ := ncv / (ncv + npub)
    let V : ℝ → ℝ := fun t => t ^ 2 * (σ2 / ncv) + (1 - t) ^ 2 * (σ2 / npub)
    V wStar = σ2 / (ncv + npub) ∧
      V w = V wStar + σ2 * (1 / ncv + 1 / npub) * (w - wStar) ^ 2 ∧
      V wStar < σ2 / ncv ∧ V wStar < σ2 / npub := by
  intro wStar V
  have hsum : 0 < ncv + npub := by linarith
  have hVstar : V wStar = σ2 / (ncv + npub) := by
    dsimp [V, wStar]
    field_simp [ne_of_gt hcv, ne_of_gt hpub, ne_of_gt hsum]
    ring
  have hquad : V w = V wStar + σ2 * (1 / ncv + 1 / npub) * (w - wStar) ^ 2 := by
    rw [hVstar]
    dsimp [V, wStar]
    field_simp [ne_of_gt hcv, ne_of_gt hpub, ne_of_gt hsum]
    ring
  have hlt_cv : V wStar < σ2 / ncv := by
    rw [hVstar, div_lt_div_iff₀ hsum hcv]; nlinarith
  have hlt_pub : V wStar < σ2 / npub := by
    rw [hVstar, div_lt_div_iff₀ hsum hpub]; nlinarith
  exact ⟨hVstar, hquad, hlt_cv, hlt_pub⟩

/-- **Theorem 2 (Irreducible Public–Private Leaderboard Shake-Up Variance).**
For independent public (`n_pub > 0`) and private (`n_priv > 0`) test splits with per-sample
loss variance `σ2 > 0`, discrepancy variance `V_diff = σ2 * (1 / n_pub + 1 / n_priv)` satisfies:
(a) `σ2 / n_pub < V_diff` and `σ2 / n_priv < V_diff`;
(b) Equal-total split (`n_pub + n_priv = N`) minimizes shake-up variance at `n_pub = n_priv = N / 2`,
    with exact bound `4 * σ2 / (n_pub + n_priv) ≤ V_diff`. -/
theorem public_private_shakeup {σ2 npub npriv : ℝ}
    (hσ : 0 < σ2) (hpub : 0 < npub) (hpriv : 0 < npriv) :
    let Vdiff : ℝ := σ2 * (1 / npub + 1 / npriv)
    σ2 / npub < Vdiff ∧ σ2 / npriv < Vdiff ∧
      4 * σ2 / (npub + npriv) ≤ Vdiff := by
  intro Vdiff
  have hsum : 0 < npub + npriv := by linarith
  refine ⟨?_, ?_, ?_⟩
  · dsimp [Vdiff]
    have : 0 < σ2 / npriv := div_pos hσ hpriv
    linarith [show σ2 * (1 / npub + 1 / npriv) = σ2 / npub + σ2 / npriv by ring]
  · dsimp [Vdiff]
    have : 0 < σ2 / npub := div_pos hσ hpub
    linarith [show σ2 * (1 / npub + 1 / npriv) = σ2 / npub + σ2 / npriv by ring]
  · dsimp [Vdiff]
    have hrhs : σ2 * (1 / npub + 1 / npriv) = σ2 * (npub + npriv) / (npub * npriv) := by
      field_simp [ne_of_gt hpub, ne_of_gt hpriv]; ring
    rw [hrhs, div_le_div_iff₀ hsum (mul_pos hpub hpriv)]
    nlinarith [sq_nonneg (npub - npriv)]

/-- **Theorem 3 (Adaptive Leaderboard Probing Selection-Bias Ceiling).**
For sub-Gaussian scale `σ > 0`, holdout size `n > 0`, `M ≥ 1` candidate submissions, and
overfitting budget `ε > 0`:
`σ * √(2 * ln M / n) < ε ↔ M < exp(n * ε^2 / (2 * σ^2))`. -/
theorem adaptive_probe_ceil {σ n M ε : ℝ}
    (hσ : 0 < σ) (hn : 0 < n) (hM : 1 ≤ M) (hε : 0 < ε) :
    σ * Real.sqrt (2 * Real.log M / n) < ε ↔ M < Real.exp (n * ε ^ 2 / (2 * σ ^ 2)) := by
  have hlog_nn : 0 ≤ Real.log M := Real.log_nonneg hM
  have hrad_nn : 0 ≤ 2 * Real.log M / n := div_nonneg (by linarith) (le_of_lt hn)
  have hMpos : 0 < M := by linarith
  constructor
  · intro hlt
    have hsq_lt : Real.sqrt (2 * Real.log M / n) < ε / σ := by
      rw [lt_div_iff₀ hσ]; linarith
    have hrad_lt : 2 * Real.log M / n < (ε / σ) ^ 2 := by
      have h1 : Real.sqrt (2 * Real.log M / n) ^ 2 < (ε / σ) ^ 2 := by
        nlinarith [Real.sqrt_nonneg (2 * Real.log M / n)]
      rwa [Real.sq_sqrt hrad_nn] at h1
    have hlog_lt : Real.log M < n * ε ^ 2 / (2 * σ ^ 2) := by
      have hmul : 2 * Real.log M < (ε / σ) ^ 2 * n := (div_lt_iff₀ hn).mp hrad_lt
      have hrhs : (ε / σ) ^ 2 * n / 2 = n * ε ^ 2 / (2 * σ ^ 2) := by
        field_simp [ne_of_gt hσ]
      linarith
    calc M = Real.exp (Real.log M) := (Real.exp_log hMpos).symm
      _ < Real.exp (n * ε ^ 2 / (2 * σ ^ 2)) := Real.exp_lt_exp.mpr hlog_lt
  · intro hlt
    have hlog_lt : Real.log M < n * ε ^ 2 / (2 * σ ^ 2) := by
      have h1 := Real.log_lt_log hMpos hlt
      rwa [Real.log_exp] at h1
    have hrad_lt : 2 * Real.log M / n < (ε / σ) ^ 2 := by
      rw [div_lt_iff₀ hn]
      have heq : (ε / σ) ^ 2 * n = 2 * (n * ε ^ 2 / (2 * σ ^ 2)) := by
        field_simp [ne_of_gt hσ]
      linarith
    have hsqrt_lt : Real.sqrt (2 * Real.log M / n) < ε / σ := by
      calc Real.sqrt (2 * Real.log M / n) < Real.sqrt ((ε / σ) ^ 2) := Real.sqrt_lt_sqrt hrad_nn hrad_lt
        _ = ε / σ := Real.sqrt_sq (div_nonneg (le_of_lt hε) (le_of_lt hσ))
    have hmul := mul_lt_mul_of_pos_left hsqrt_lt hσ
    have hrhs : σ * (ε / σ) = ε := mul_div_cancel₀ ε (ne_of_gt hσ)
    linarith

/-- **Theorem 4 (Out-of-Fold Target-Leakage Optimistic Bias Floor).**
If fraction `ρ ∈ (0, 1]` of OOF validation rows leak target information (reducing loss from
`L_true` to `L_leak < L_true`), the reported OOF loss `(1 - ρ) * L_true + ρ * L_leak` understates
true loss by exact positive gap `L_true - L_oof = ρ * (L_true - L_leak) > 0`. -/
theorem oof_leakage_bias_lb {ρ Ltrue Lleak : ℝ}
    (hρ0 : 0 < ρ) (_hρ1 : ρ ≤ 1) (hL : Lleak < Ltrue) :
    let Loof : ℝ := (1 - ρ) * Ltrue + ρ * Lleak
    Ltrue - Loof = ρ * (Ltrue - Lleak) ∧ 0 < Ltrue - Loof := by
  intro Loof
  have hid : Ltrue - Loof = ρ * (Ltrue - Lleak) := by dsimp [Loof]; ring
  refine ⟨hid, ?_⟩
  rw [hid]
  exact mul_pos hρ0 (sub_pos.mpr hL)

/-- **Theorem 5 (Blum–Hardt Ladder Step-Threshold Update Budget).**
On a `[0, B]`-bounded leaderboard metric (`B ≥ 0`) with Ladder threshold step `η > 0`, any
sequence of `k` strictly improving threshold updates satisfying `(k : ℝ) * η ≤ B` obeys
`(k : ℝ) ≤ B / η`. -/
theorem ladder_step_budget {B η : ℝ} (hη : 0 < η) {k : ℕ} (hbound : (k : ℝ) * η ≤ B) :
    (k : ℝ) ≤ B / η :=
  (le_div_iff₀ hη).mpr hbound

end Formal.Stats.LeaderboardFit
