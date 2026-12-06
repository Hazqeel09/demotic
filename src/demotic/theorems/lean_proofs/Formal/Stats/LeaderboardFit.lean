import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic
import Mathlib.Analysis.SpecialFunctions.Exp
import Mathlib.Analysis.Convex.SpecificFunctions.Basic

/-!
# Holdout and leaderboard statistics: inverse-variance blending, split variance, sub-Gaussian selection bias

Statements (all classical; see PROOF.md for attributions):
1. `cv_pub_inv_var_opt`, `cv_pub_unique_min`: completion of squares for the variance of a blend of two
   independent unbiased estimates; the minimiser is `w* = n_cv/(n_cv+n_pub)` and it is unique.
2. `public_private_shakeup`, `shakeup_floor_attained`: `σ²(1/n_pub + 1/n_priv) ≥ 4σ²/(n_pub+n_priv)`,
   with equality when `n_pub = n_priv`.
3. `max_subgaussian_expectation`, `max_subgaussian_tail`, `selection_bias_lt`: maximal inequality for
   `M` sub-Gaussian variables on a finite probability space, and its instance with variance proxy
   `σ²/n`; `probe_ceiling_threshold_iff` is the algebraic equivalence
   `σ√(2 ln M/n) < ε ↔ M < exp(n ε²/(2σ²))`.
4. `oof_leakage_bias_lb`: arithmetic of a two-population mixture (leaked fraction `ρ`).
5. `ladder_update_count_le`: counting bound `k ≤ B/η` for a score sequence in `[0, B]` that drops by at
   least `η` at each update. Blum–Hardt's Ladder accuracy guarantee and Dwork et al.'s reusable
   holdout are not formalized.
-/

namespace Formal.Stats.LeaderboardFit

/-- **(Inverse-Variance CV vs. Public Leaderboard Blending Optimality).**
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

/-- **(Public–Private Difference Variance and Harmonic Lower Bound).**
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

/-- **Algebraic threshold for the sub-Gaussian maximum bound.**
For `σ > 0`, `n > 0`, `M ≥ 1`, `ε > 0`:
`σ * √(2 * ln M / n) < ε ↔ M < exp(n * ε^2 / (2 * σ^2))`.
This is pure algebra; the probabilistic content is `max_subgaussian_expectation`. -/
theorem probe_ceiling_threshold_iff {σ n M ε : ℝ}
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

/-- **(Out-of-Fold Leakage Bias in a Mixture Model).**
If fraction `ρ ∈ (0, 1]` of OOF validation rows leak target information (reducing loss from
`L_true` to `L_leak < L_true`), the reported OOF loss `(1 - ρ) * L_true + ρ * L_leak` understates
true loss by the positive gap `L_true - L_oof = ρ * (L_true - L_leak) > 0`. -/
theorem oof_leakage_bias_lb {ρ Ltrue Lleak : ℝ}
    (hρ0 : 0 < ρ) (_hρ1 : ρ ≤ 1) (hL : Lleak < Ltrue) :
    let Loof : ℝ := (1 - ρ) * Ltrue + ρ * Lleak
    Ltrue - Loof = ρ * (Ltrue - Lleak) ∧ 0 < Ltrue - Loof := by
  intro Loof
  have hid : Ltrue - Loof = ρ * (Ltrue - Lleak) := by dsimp [Loof]; ring
  refine ⟨hid, ?_⟩
  rw [hid]
  exact mul_pos hρ0 (sub_pos.mpr hL)


/-- Update count in a threshold ("ladder"-style) scheme. If the sequence of reported best scores
`f 0, f 1, ...` takes values in `[0, B]` and each of the first `k` steps lowers it by at least
`η > 0` (`f (i+1) ≤ f i - η` for `i < k`), then `k ≤ B / η`. This is only the counting argument
for a step-`η` update rule; it is not the accuracy guarantee of Blum and Hardt's Ladder. -/
theorem ladder_update_count_le {B η : ℝ} (hη : 0 < η) (f : ℕ → ℝ) (hf0 : ∀ i, 0 ≤ f i)
    (hfB : f 0 ≤ B) {k : ℕ} (hstep : ∀ i < k, f (i + 1) ≤ f i - η) :
    (k : ℝ) ≤ B / η := by
  rw [le_div_iff₀ hη]
  have : ∀ m ≤ k, f m ≤ f 0 - m * η := by
    intro m
    induction m with
    | zero => intro _; simp
    | succ m ih =>
      intro hm
      have := ih (by omega)
      have := hstep m (by omega)
      push_cast
      linarith
  have h := this k le_rfl
  linarith [hf0 k]

/-- Uniqueness of the minimiser in `cv_pub_inv_var_opt`: `V w = V w*` only at `w = w*`. -/
theorem cv_pub_unique_min {σ2 ncv npub w : ℝ}
    (hσ : 0 < σ2) (hcv : 0 < ncv) (hpub : 0 < npub) :
    let V : ℝ → ℝ := fun t => t ^ 2 * (σ2 / ncv) + (1 - t) ^ 2 * (σ2 / npub)
    V w = σ2 / (ncv + npub) → w = ncv / (ncv + npub) := by
  intro V hV
  obtain ⟨h1, h2, -, -⟩ := cv_pub_inv_var_opt (σ2 := σ2) (w := w) hσ hcv hpub
  have hcoef : 0 < σ2 * (1 / ncv + 1 / npub) := by positivity
  have hsq : σ2 * (1 / ncv + 1 / npub) * (w - ncv / (ncv + npub)) ^ 2 = 0 := by
    have := h2; simp only [V] at hV h1 this ⊢; linarith
  have : (w - ncv / (ncv + npub)) ^ 2 = 0 := by
    rcases mul_eq_zero.mp hsq with h | h
    · exact absurd h hcoef.ne'
    · exact h
  have := pow_eq_zero_iff (two_ne_zero) |>.mp this
  linarith

/-- Equality case of the harmonic floor in `public_private_shakeup`: for `npub = npriv`,
`σ2 (1/npub + 1/npriv) = 4 σ2 / (npub + npriv)`. -/
theorem shakeup_floor_attained {σ2 npub npriv : ℝ} (hpub : 0 < npub) (heq : npub = npriv) :
    σ2 * (1 / npub + 1 / npriv) = 4 * σ2 / (npub + npriv) := by
  subst heq
  field_simp
  ring

/-! ### Maximal inequality for `M` sub-Gaussian deviations on a finite probability space -/

section MaxSubGaussian

open scoped BigOperators

variable {Ω : Type*} [Fintype Ω] {M : ℕ} [NeZero M]

/-- Pointwise maximum of `M` real random variables. -/
noncomputable def maxOf (X : Fin M → Ω → ℝ) (ω : Ω) : ℝ :=
  Finset.univ.sup' Finset.univ_nonempty (fun j => X j ω)

omit [Fintype Ω] in
private lemma exp_max_le (X : Fin M → Ω → ℝ) (ω : Ω) {s : ℝ} (_hs : 0 ≤ s) :
    Real.exp (s * maxOf X ω) ≤ ∑ j, Real.exp (s * X j ω) := by
  obtain ⟨j, -, hj⟩ := Finset.exists_mem_eq_sup' (Finset.univ_nonempty (α := Fin M))
    (fun j => X j ω)
  have : maxOf X ω = X j ω := hj
  rw [this]
  exact Finset.single_le_sum (f := fun j => Real.exp (s * X j ω))
    (fun _ _ => (Real.exp_pos _).le) (Finset.mem_univ j)

private lemma sum_exp_max_le (w : Ω → ℝ) (hw0 : ∀ ω, 0 ≤ w ω) (X : Fin M → Ω → ℝ) {v s : ℝ}
    (hs : 0 ≤ s)
    (hmgf : ∀ j, ∀ r : ℝ, 0 ≤ r → ∑ ω, w ω * Real.exp (r * X j ω) ≤ Real.exp (r ^ 2 * v / 2)) :
    ∑ ω, w ω * Real.exp (s * maxOf X ω) ≤ M * Real.exp (s ^ 2 * v / 2) := by
  calc ∑ ω, w ω * Real.exp (s * maxOf X ω)
      ≤ ∑ ω, w ω * ∑ j, Real.exp (s * X j ω) :=
        Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (exp_max_le X ω hs) (hw0 ω)
    _ = ∑ j, ∑ ω, w ω * Real.exp (s * X j ω) := by
        simp_rw [Finset.mul_sum]; exact Finset.sum_comm
    _ ≤ ∑ _j : Fin M, Real.exp (s ^ 2 * v / 2) := Finset.sum_le_sum fun j _ => hmgf j s hs
    _ = M * Real.exp (s ^ 2 * v / 2) := by simp

/-- **Maximal inequality for sub-Gaussian variables (expectation form).**
Let `w` be a probability vector on a finite set `Ω`, and `X 0, ..., X (M-1)` real random variables
with `E exp (r X_j) ≤ exp (r² v / 2)` for all `r ≥ 0` (sub-Gaussian with variance proxy `v > 0`;
dependence between the `X_j` is allowed). Then `E max_j X_j ≤ √(2 v ln M)`.
(See Boucheron–Lugosi–Massart 2013, Ch. 2.) -/
theorem max_subgaussian_expectation (w : Ω → ℝ) (hw0 : ∀ ω, 0 ≤ w ω) (hw1 : ∑ ω, w ω = 1)
    (X : Fin M → Ω → ℝ) {v : ℝ} (hv : 0 < v)
    (hmgf : ∀ j, ∀ r : ℝ, 0 ≤ r → ∑ ω, w ω * Real.exp (r * X j ω) ≤ Real.exp (r ^ 2 * v / 2)) :
    ∑ ω, w ω * maxOf X ω ≤ Real.sqrt (2 * v * Real.log M) := by
  set E : ℝ := ∑ ω, w ω * maxOf X ω with hE
  have hMpos : (0 : ℝ) < M := Nat.cast_pos.mpr (Nat.pos_of_ne_zero (NeZero.ne M))
  have hM1 : (1 : ℝ) ≤ M := Nat.one_le_cast.mpr (Nat.one_le_iff_ne_zero.mpr (NeZero.ne M))
  have hL : 0 ≤ Real.log M := Real.log_nonneg hM1
  -- for every s > 0: s E ≤ ln M + s² v / 2
  have key : ∀ s : ℝ, 0 < s → s * E ≤ Real.log M + s ^ 2 * v / 2 := by
    intro s hs
    have hjen : Real.exp (s * E) ≤ ∑ ω, w ω * Real.exp (s * maxOf X ω) := by
      have h := convexOn_exp.map_sum_le (t := Finset.univ) (w := w)
        (p := fun ω => s * maxOf X ω) (fun ω _ => hw0 ω) (by simpa using hw1)
        (fun _ _ => Set.mem_univ _)
      simpa [hE, smul_eq_mul, Finset.mul_sum, mul_left_comm] using h
    have h2 := le_trans hjen (sum_exp_max_le w hw0 X hs.le hmgf)
    have h3 := Real.log_le_log (Real.exp_pos _) h2
    rw [Real.log_exp, Real.log_mul hMpos.ne' (Real.exp_pos _).ne', Real.log_exp] at h3
    exact h3
  by_cases hE0 : E ≤ 0
  · exact le_trans hE0 (Real.sqrt_nonneg _)
  · push Not at hE0
    have h := key (E / v) (div_pos hE0 hv)
    have hsq : E ^ 2 ≤ 2 * v * Real.log M := by
      have e1 : E / v * E = E ^ 2 / v := by ring
      have e2 : (E / v) ^ 2 * v / 2 = E ^ 2 / (2 * v) := by field_simp
      have e3 : E ^ 2 / v = 2 * (E ^ 2 / (2 * v)) := by field_simp
      have h4 : E ^ 2 / (2 * v) ≤ Real.log M := by rw [e1, e2, e3] at h; linarith
      have := (div_le_iff₀ (by positivity : 0 < 2 * v)).mp h4
      linarith
    exact Real.le_sqrt_of_sq_le hsq

/-- **Maximal inequality for sub-Gaussian variables (tail form).** Under the hypotheses of
`max_subgaussian_expectation`, for every `t ≥ 0`,
`P(max_j X_j ≥ t) ≤ M exp (-t² / (2 v))`. -/
theorem max_subgaussian_tail (w : Ω → ℝ) (hw0 : ∀ ω, 0 ≤ w ω)
    (X : Fin M → Ω → ℝ) {v : ℝ} (hv : 0 < v)
    (hmgf : ∀ j, ∀ r : ℝ, 0 ≤ r → ∑ ω, w ω * Real.exp (r * X j ω) ≤ Real.exp (r ^ 2 * v / 2))
    {t : ℝ} (ht : 0 ≤ t) :
    ∑ ω ∈ Finset.univ.filter (fun ω => t ≤ maxOf X ω), w ω ≤
      M * Real.exp (-t ^ 2 / (2 * v)) := by
  set s : ℝ := t / v with hs
  have hs0 : 0 ≤ s := div_nonneg ht hv.le
  calc ∑ ω ∈ Finset.univ.filter (fun ω => t ≤ maxOf X ω), w ω
      ≤ ∑ ω ∈ Finset.univ.filter (fun ω => t ≤ maxOf X ω),
          w ω * Real.exp (s * (maxOf X ω - t)) := by
        apply Finset.sum_le_sum
        intro ω hω
        have h1 : 1 ≤ Real.exp (s * (maxOf X ω - t)) :=
          Real.one_le_exp (mul_nonneg hs0 (by have := (Finset.mem_filter.mp hω).2; linarith))
        nlinarith [hw0 ω]
    _ ≤ ∑ ω, w ω * Real.exp (s * (maxOf X ω - t)) :=
        Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
          (fun ω _ _ => mul_nonneg (hw0 ω) (Real.exp_pos _).le)
    _ = Real.exp (-s * t) * ∑ ω, w ω * Real.exp (s * maxOf X ω) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ω _ => ?_
        rw [show s * (maxOf X ω - t) = -s * t + s * maxOf X ω by ring, Real.exp_add]; ring
    _ ≤ Real.exp (-s * t) * (M * Real.exp (s ^ 2 * v / 2)) :=
        mul_le_mul_of_nonneg_left (sum_exp_max_le w hw0 X hs0 hmgf) (Real.exp_pos _).le
    _ = M * Real.exp (-t ^ 2 / (2 * v)) := by
        have : -s * t + s ^ 2 * v / 2 = -t ^ 2 / (2 * v) := by
          rw [hs]; field_simp; ring
        rw [mul_left_comm, ← Real.exp_add, this]

/-- **Selection-bias bound for holdout scores.** Take `M` candidate submissions whose
holdout-minus-true deviations `X_j` are sub-Gaussian with variance proxy `σ²/n`
(modelling assumption, as a hypothesis). Then the expected maximum deviation is at most
`σ √(2 ln M / n)`, and it is `< ε` whenever `M < exp (n ε² / (2σ²))`. -/
theorem selection_bias_lt (w : Ω → ℝ) (hw0 : ∀ ω, 0 ≤ w ω) (hw1 : ∑ ω, w ω = 1)
    (X : Fin M → Ω → ℝ) {σ n ε : ℝ} (hσ : 0 < σ) (hn : 0 < n) (hε : 0 < ε)
    (hmgf : ∀ j, ∀ r : ℝ, 0 ≤ r →
      ∑ ω, w ω * Real.exp (r * X j ω) ≤ Real.exp (r ^ 2 * (σ ^ 2 / n) / 2)) :
    ∑ ω, w ω * maxOf X ω ≤ σ * Real.sqrt (2 * Real.log M / n) ∧
      ((M : ℝ) < Real.exp (n * ε ^ 2 / (2 * σ ^ 2)) →
        ∑ ω, w ω * maxOf X ω < ε) := by
  have hv : 0 < σ ^ 2 / n := by positivity
  have hb := max_subgaussian_expectation w hw0 hw1 X hv hmgf
  have heq : Real.sqrt (2 * (σ ^ 2 / n) * Real.log M) = σ * Real.sqrt (2 * Real.log M / n) := by
    rw [show 2 * (σ ^ 2 / n) * Real.log M = σ ^ 2 * (2 * Real.log M / n) by ring,
      Real.sqrt_mul (sq_nonneg σ), Real.sqrt_sq hσ.le]
  rw [heq] at hb
  refine ⟨hb, fun hM => lt_of_le_of_lt hb ?_⟩
  have hM1 : (1 : ℝ) ≤ M := Nat.one_le_cast.mpr (Nat.one_le_iff_ne_zero.mpr (NeZero.ne M))
  exact (probe_ceiling_threshold_iff hσ hn hM1 hε).mpr hM

end MaxSubGaussian

end Formal.Stats.LeaderboardFit
