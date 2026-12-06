import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Generator-vs-selector bookkeeping, Best-of-K thresholds, diminishing returns, scorer noise

Elementary statements about sample-and-rerank pipelines.
1. `gen_select_regret_decomp`: bookkeeping identity `1 - E[q_sel] = (1 - E[q_max]) + (E[q_max] - E[q_sel])`
   with both terms nonnegative (holds by `ring` plus monotonicity of weighted sums).
2. `best_of_k_hit_sample_wall`: with hit probability `1 - (1-p)^K` (modelling assumption:
   `K` independent draws), `≥ 1 - δ` iff `K ≥ K* = ln(1/δ)/(-ln(1-p))` for real `K`, and
   `((1-p)/p) ln(1/δ) ≤ K* ≤ (1/p) ln(1/δ)`. `best_of_k_nat_threshold` is the integer form `⌈K*⌉ ≤ n`.
3. `oracle_diminishing_returns`: for the layer-cake form `μ(K) = ∑_j Δ_j (1 - F_j^K)`
   (the discretized `E[max of K i.i.d. draws] = ∫(1 - F^K)`), gains are nonnegative, nonincreasing
   and `(K+1) g(K) ≤ μ(K+1) ≤ 1`. The identification of `μ` with an expected maximum is a
   modelling form here, checked by enumeration in the Python tests.
4. `capture_fraction_bounds`: algebra for `κ = (μ_sel - μ_rand)/(μ_oracle - μ_rand)`.
5. `scorer_noise_regret_bound`: uniform scorer error `ε` gives top-1 regret `≤ 2ε` for any argmax
   (any tie-breaking), identification when every gap exceeds `2ε`, and an instance with regret
   exactly `2ε` (so the factor 2 cannot be improved in general).
-/

namespace Formal.Stats.GenSelect

open scoped BigOperators

/-- **Theorem 1 (generator-ceiling / selector-regret bookkeeping identity).**
For any probability weights `w : Fin M → ℝ` (`0 ≤ w m`, `∑ w = 1`) and per-instance scores
`q_sel m ≤ q_max m ≤ 1`, the total shortfall from perfection decomposes into two nonnegative terms:
the irreducible generator ceiling gap `1 - ∑ w m * q_max m` and the selector regret
`∑ w m * q_max m - ∑ w m * q_sel m`. -/
theorem gen_select_regret_decomp {M : ℕ} (w q_sel q_max : Fin M → ℝ)
    (hw_nn : ∀ m, 0 ≤ w m) (hw_sum : ∑ m : Fin M, w m = 1)
    (hle : ∀ m, q_sel m ≤ q_max m) (hmax : ∀ m, q_max m ≤ 1) :
    let E_sel : ℝ := ∑ m : Fin M, w m * q_sel m
    let E_max : ℝ := ∑ m : Fin M, w m * q_max m
    1 - E_sel = (1 - E_max) + (E_max - E_sel) ∧
      0 ≤ 1 - E_max ∧ 0 ≤ E_max - E_sel := by
  intro E_sel E_max
  refine ⟨by ring, ?_, ?_⟩
  · have h1 : E_max ≤ ∑ m : Fin M, w m * 1 :=
      Finset.sum_le_sum fun m _ => mul_le_mul_of_nonneg_left (hmax m) (hw_nn m)
    simp only [mul_one, hw_sum] at h1
    linarith
  · have h2 : E_sel ≤ E_max :=
      Finset.sum_le_sum fun m _ => mul_le_mul_of_nonneg_left (hle m) (hw_nn m)
    linarith

/-- **Theorem 2 (Best-of-`K` hit-rate threshold and sandwich).**
For per-sample hit probability `p ∈ (0, 1)` and failure tolerance `δ ∈ (0, 1)`, achieving
hit probability `1 - (1 - p)^K ≥ 1 - δ` for real `K > 0` is equivalent to
`K ≥ K* := ln(1 / δ) / (-ln(1 - p))`, and `K*` obeys the two-sided sandwich
`((1 - p) / p) * ln(1 / δ) ≤ K* ≤ (1 / p) * ln(1 / δ)`. -/
theorem best_of_k_hit_sample_wall {p δ K : ℝ} (hp0 : 0 < p) (hp1 : p < 1)
    (hδ0 : 0 < δ) (hδ1 : δ < 1) :
    let Kstar : ℝ := Real.log (1 / δ) / (-Real.log (1 - p))
    (1 - (1 - p) ^ K ≥ 1 - δ ↔ K ≥ Kstar) ∧
      ((1 - p) / p) * Real.log (1 / δ) ≤ Kstar ∧
      Kstar ≤ (1 / p) * Real.log (1 / δ) := by
  intro Kstar
  have h1p : 0 < 1 - p := sub_pos.mpr hp1
  have hlog_neg : Real.log (1 - p) < 0 := Real.log_neg h1p (by linarith)
  have hmlog_pos : 0 < -Real.log (1 - p) := neg_pos.mpr hlog_neg
  have hlog_inv : 0 < Real.log (1 / δ) := Real.log_pos ((one_lt_div hδ0).mpr hδ1)
  have hlog_δ : Real.log (1 / δ) = -Real.log δ := by
    rw [one_div, Real.log_inv]
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · intro hhit
      have hpow : (1 - p) ^ K ≤ δ := by linarith
      have hlog : Real.log ((1 - p) ^ K) ≤ Real.log δ :=
        Real.log_le_log (Real.rpow_pos_of_pos h1p K) hpow
      rw [Real.log_rpow h1p] at hlog
      have hmul : Real.log (1 / δ) ≤ K * (-Real.log (1 - p)) := by linarith
      exact (div_le_iff₀ hmlog_pos).mpr hmul
    · intro hK
      have hmul : Real.log (1 / δ) ≤ K * (-Real.log (1 - p)) :=
        (div_le_iff₀ hmlog_pos).mp hK
      have hlog : Real.log ((1 - p) ^ K) ≤ Real.log δ := by
        rw [Real.log_rpow h1p]; linarith
      have hpow : (1 - p) ^ K ≤ δ :=
        (Real.log_le_log_iff (Real.rpow_pos_of_pos h1p K) hδ0).mp hlog
      linarith
  · have hup : -Real.log (1 - p) ≤ p / (1 - p) := by
      have h1 : Real.log (1 / (1 - p)) ≤ 1 / (1 - p) - 1 :=
        Real.log_le_sub_one_of_pos (by positivity)
      rw [one_div, Real.log_inv] at h1
      have h2 : (1 - p)⁻¹ - 1 = p / (1 - p) := by
        field_simp [ne_of_gt h1p]; ring
      linarith
    have hdiv : Real.log (1 / δ) / (p / (1 - p)) ≤ Real.log (1 / δ) / (-Real.log (1 - p)) :=
      div_le_div_of_nonneg_left (le_of_lt hlog_inv) hmlog_pos hup
    have halg : Real.log (1 / δ) / (p / (1 - p)) = ((1 - p) / p) * Real.log (1 / δ) := by
      field_simp [ne_of_gt hp0, ne_of_gt h1p]
    dsimp [Kstar]
    linarith
  · have hlo : p ≤ -Real.log (1 - p) := by
      have h1 : Real.log (1 - p) ≤ (1 - p) - 1 := Real.log_le_sub_one_of_pos h1p
      linarith
    have hdiv : Real.log (1 / δ) / (-Real.log (1 - p)) ≤ Real.log (1 / δ) / p :=
      div_le_div_of_nonneg_left (le_of_lt hlog_inv) hp0 hlo
    have halg : Real.log (1 / δ) / p = (1 / p) * Real.log (1 / δ) := by ring
    dsimp [Kstar]
    linarith

/-- **Theorem 3 (diminishing returns of the layer-cake form).**
For any discrete distribution on `[0, 1]` with layer-cake step heights `Δ j ≥ 0` (`∑ Δ ≤ 1`)
and CDF values `F j ∈ [0, 1]`, the Best-of-`K` expected maximum `μ K = ∑ j, Δ j * (1 - F j ^ K)`
has nonnegative, nonincreasing marginal gains `g K = μ (K + 1) - μ K`, obeying
`((K + 1 : ℕ) : ℝ) * g K ≤ μ (K + 1) ≤ 1` for every `K : ℕ`. -/
theorem oracle_diminishing_returns {J : ℕ} (Δ F : Fin J → ℝ)
    (hΔ_nn : ∀ j, 0 ≤ Δ j) (hΔ_sum : ∑ j : Fin J, Δ j ≤ 1)
    (hF0 : ∀ j, 0 ≤ F j) (hF1 : ∀ j, F j ≤ 1) (K : ℕ) :
    let μ : ℕ → ℝ := fun k => ∑ j : Fin J, Δ j * (1 - F j ^ k)
    let g : ℕ → ℝ := fun k => μ (k + 1) - μ k
    0 ≤ g K ∧ g (K + 1) ≤ g K ∧ ((K + 1 : ℕ) : ℝ) * g K ≤ μ (K + 1) ∧ μ (K + 1) ≤ 1 := by
  intro μ g
  have hg_form : ∀ k : ℕ, g k = ∑ j : Fin J, Δ j * (F j ^ k * (1 - F j)) := fun k => by
    dsimp [g, μ]
    rw [← Finset.sum_sub_distrib]
    apply Finset.sum_congr rfl
    intro j _
    rw [pow_succ]
    ring
  have hg_nn : ∀ k : ℕ, 0 ≤ g k := fun k => by
    rw [hg_form k]
    exact Finset.sum_nonneg fun j _ =>
      mul_nonneg (hΔ_nn j) (mul_nonneg (pow_nonneg (hF0 j) k) (sub_nonneg.mpr (hF1 j)))
  have hg_anti : ∀ k : ℕ, g (k + 1) ≤ g k := fun k => by
    rw [hg_form (k + 1), hg_form k]
    apply Finset.sum_le_sum
    intro j _
    have hpow : F j ^ (k + 1) ≤ F j ^ k := by
      rw [pow_succ]
      exact mul_le_of_le_one_right (pow_nonneg (hF0 j) k) (hF1 j)
    have h1 : F j ^ (k + 1) * (1 - F j) ≤ F j ^ k * (1 - F j) :=
      mul_le_mul_of_nonneg_right hpow (sub_nonneg.mpr (hF1 j))
    exact mul_le_mul_of_nonneg_left h1 (hΔ_nn j)
  have hmono_le : ∀ a b : ℕ, a ≤ b → g b ≤ g a := by
    intro a b hab
    induction hab with
    | refl => exact le_refl _
    | step _ ih => exact le_trans (hg_anti _) ih
  have hteles : ∀ m : ℕ, μ m = ∑ k ∈ Finset.range m, g k := by
    intro m
    induction m with
    | zero =>
      simp [μ]
    | succ m ih =>
      rw [Finset.sum_range_succ, ← ih]
      dsimp [g]; ring
  refine ⟨hg_nn K, hg_anti K, ?_, ?_⟩
  · rw [hteles (K + 1)]
    calc ((K + 1 : ℕ) : ℝ) * g K
        = ∑ _k ∈ Finset.range (K + 1), g K := by simp [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ k ∈ Finset.range (K + 1), g k := by
        apply Finset.sum_le_sum
        intro k hk
        exact hmono_le k K (Nat.le_of_lt_succ (Finset.mem_range.mp hk))
  · dsimp [μ]
    calc ∑ j : Fin J, Δ j * (1 - F j ^ (K + 1))
        ≤ ∑ j : Fin J, Δ j * 1 := by
          apply Finset.sum_le_sum
          intro j _
          have hpow_nn : 0 ≤ F j ^ (K + 1) := pow_nonneg (hF0 j) (K + 1)
          exact mul_le_mul_of_nonneg_left (by linarith) (hΔ_nn j)
      _ = ∑ j : Fin J, Δ j := by simp
      _ ≤ 1 := hΔ_sum

/-- **Theorem 4 (capture-fraction algebra).**
For any selector achieving mean quality `μ_rand ≤ μ_sel ≤ μ_oracle` with `μ_rand < μ_oracle`,
the capture fraction `κ = (μ_sel - μ_rand) / (μ_oracle - μ_rand)` lies in `[0, 1]`, reconstructs
`μ_sel = μ_rand + κ * (μ_oracle - μ_rand)`, and satisfies `μ_sel - μ_rand ≤ ε` whenever the
generator spread satisfies `μ_oracle - μ_rand ≤ ε`. -/
theorem capture_fraction_bounds {μ_rand μ_sel μ_oracle ε : ℝ}
    (h1 : μ_rand ≤ μ_sel) (h2 : μ_sel ≤ μ_oracle) (hspread : μ_rand < μ_oracle)
    (hε : μ_oracle - μ_rand ≤ ε) :
    let κ : ℝ := (μ_sel - μ_rand) / (μ_oracle - μ_rand)
    0 ≤ κ ∧ κ ≤ 1 ∧ μ_sel = μ_rand + κ * (μ_oracle - μ_rand) ∧ μ_sel - μ_rand ≤ ε := by
  intro κ
  have hpos : 0 < μ_oracle - μ_rand := sub_pos.mpr hspread
  refine ⟨div_nonneg (sub_nonneg.mpr h1) (le_of_lt hpos),
    (div_le_one hpos).mpr (by linarith), ?_, by linarith⟩
  dsimp [κ]
  field_simp [ne_of_gt hpos]
  ring

/-- **Theorem 5 (bounded-error scorer: top-1 regret, identification, attainment of `2ε`).**
(a) If a noisy scorer `s_hat` approximates true quality `q` uniformly within `|s_hat k - q k| ≤ ε`
    and selects `k_sel` maximizing `s_hat`, then `q k_opt - q k_sel ≤ 2 * ε`.
(b) If `q k_opt - q k > 2 * ε` for all `k ≠ k_opt`, then `k_sel = k_opt` uniquely.
(c) For any `ε ≥ 0`, there exists a 2-candidate instance attaining `q k_opt - q k_sel = 2 * ε`. -/
theorem scorer_noise_regret_bound :
    (∀ {K : ℕ} (q s_hat : Fin K → ℝ) (ε : ℝ) (k_sel k_opt : Fin K),
      (∀ k, |s_hat k - q k| ≤ ε) → (∀ k, s_hat k ≤ s_hat k_sel) →
      q k_opt - q k_sel ≤ 2 * ε) ∧
    (∀ {K : ℕ} (q s_hat : Fin K → ℝ) (ε : ℝ) (k_sel k_opt : Fin K),
      (∀ k, |s_hat k - q k| ≤ ε) → (∀ k, s_hat k ≤ s_hat k_sel) →
      (∀ k, k ≠ k_opt → 2 * ε < q k_opt - q k) → k_sel = k_opt) ∧
    (∀ ε : ℝ, 0 ≤ ε → ∃ q s_hat : Fin 2 → ℝ,
      (∀ k, |s_hat k - q k| ≤ ε) ∧ (∀ k, s_hat k ≤ s_hat 1) ∧ q 0 - q 1 = 2 * ε) := by
  refine ⟨?_, ?_, ?_⟩
  · intro K q s_hat ε k_sel k_opt herr hmax
    have h1 : s_hat k_sel - q k_sel ≤ ε := (abs_le.mp (herr k_sel)).2
    have h2 : q k_opt - s_hat k_opt ≤ ε := by linarith [(abs_le.mp (herr k_opt)).1]
    have h3 : s_hat k_opt ≤ s_hat k_sel := hmax k_opt
    linarith
  · intro K q s_hat ε k_sel k_opt herr hmax hgap
    by_contra hne
    have h1 : s_hat k_sel - q k_sel ≤ ε := (abs_le.mp (herr k_sel)).2
    have h2 : q k_opt - s_hat k_opt ≤ ε := by linarith [(abs_le.mp (herr k_opt)).1]
    have h3 : s_hat k_opt ≤ s_hat k_sel := hmax k_opt
    have h4 : 2 * ε < q k_opt - q k_sel := hgap k_sel hne
    linarith
  · intro ε hε
    refine ⟨![2 * ε, 0], ![ε, ε], ?_, ?_, ?_⟩
    · intro k
      fin_cases k
      · simp only [Fin.zero_eta, Fin.isValue, Matrix.cons_val_zero]
        have hsub : ε - 2 * ε = -ε := by ring
        rw [hsub, abs_neg, abs_of_nonneg hε]
      · simp [abs_of_nonneg hε]
    · intro k
      fin_cases k <;> simp
    · simp


/-- **Integer Best-of-`K` threshold.** Under the modelling assumption that each of `n` independent
draws hits with probability `p`, the hit probability is `1 - (1 - p)^n`; for natural `n` it is at
least `1 - δ` iff `⌈K*⌉ ≤ n` where `K* = ln(1/δ)/(-ln(1-p))`. So the least sufficient integer
number of samples is `⌈K*⌉` (this is the integer form of the real-`K` equivalence in
`best_of_k_hit_sample_wall`). -/
theorem best_of_k_nat_threshold {p δ : ℝ} (hp0 : 0 < p) (hp1 : p < 1)
    (hδ0 : 0 < δ) (hδ1 : δ < 1) (n : ℕ) :
    (1 - (1 - p) ^ n ≥ 1 - δ ↔
      ⌈Real.log (1 / δ) / (-Real.log (1 - p))⌉₊ ≤ n) := by
  obtain ⟨h, -, -⟩ := best_of_k_hit_sample_wall hp0 hp1 hδ0 hδ1 (K := (n : ℝ))
  rw [Real.rpow_natCast] at h
  rw [Nat.ceil_le]
  exact h

end Formal.Stats.GenSelect
