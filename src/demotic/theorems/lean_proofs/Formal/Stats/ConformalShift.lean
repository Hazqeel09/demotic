import Mathlib.Data.Finset.Max
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Formal.Stats.Divergence

/-!
# Weighted Conformal Prediction under Covariate Shift: Coverage Sandwiches and ESS Barriers

Complete Lean 4 / Mathlib formalization of exact finite-sample combinatorial and
information-theoretic laws for exchangeable and weighted conformal prediction (WCP):

1. `wcp_coverage_sandwich`: Exact finite-sample WCP calibration-quantile equivalence
   (`s_k ≤ t* ↔ ∑_{j ≠ k, s_j < s_k} p_j < 1 - α`), exact target coverage lower bound
   `1 - α ≤ Cov_p`, exact distinct-score overcoverage sandwich `Cov_p < 1 - α + max_i p_i`,
   and exchangeable specialization `1 - α ≤ Cov < 1 - α + 1 / (n + 1)`.
2. `wcp_triviality_iff`: Exact characterization of trivial infinite prediction sets:
   for test index `k`, WCP accepts every score `r ∈ ℝ` iff `p_k > α`.
3. `wcp_ess_triviality_barrier`: Sharp Kish effective-sample-size (`n_eff = 1 / ∑ p_i^2`)
   impossibility and triviality-mass theorem:
   - Peak-weight sandwich `1 / n_eff ≤ max_i p_i ≤ 1 / √n_eff`;
   - Whenever `n_eff < 1 / α`, the shifted target probability of outputting a trivial
     infinite prediction set obeys `∑_{i : p_i > α} p_i ≥ (1 - α * n_eff) / ((1 - α) * n_eff) > 0`;
   - Whenever `n_eff ≥ 1 / α^2`, zero indices trigger trivial infinite sets (`∀ i, p_i ≤ α`)
     and distinct-score overcoverage is bounded by `1 / √n_eff`.
4. `wcp_weight_misspec_tv_kl`: Exact finite-sample coverage stability under estimated
   importance weights `p̂`: `Cov_p(t̂*) ≥ 1 - α - finTV p p̂`, together with Pinsker
   `1 - α - √(finKL p p̂ / 2)` and non-vacuous Bretagnolle–Huber
   `1 - α - √(1 - exp(-finKL p p̂))` coverage floors.
5. `wcp_ess_chi2_identity`: Exact Kish-ESS vs. Pearson `χ^2` divergence identity
   `n_eff(p) = (n + 1) / (1 + χ^2(p ‖ u))`, proving `1 ≤ n_eff(p) ≤ n + 1` with rigidity
   `n_eff(p) = n + 1 ↔ ∀ i, p_i = 1 / (n + 1)`.
-/

namespace Formal.Stats.ConformalShift

open Finset Solved.Stats

/-! ### Weighted Empirical Quantile & Conformal Coverage Predicates -/

/-- Weighted cumulative mass at threshold `t`: `F_{p, s}(t) = ∑_{i : s i ≤ t} p i`. -/
noncomputable def weightedCDF {n : ℕ} (p s : Fin (n + 1) → ℝ) (t : ℝ) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin (n + 1) => s i ≤ t), p i

/-- Weighted strict-left cumulative mass at `t`: `F_{p, s}(t⁻) = ∑_{i : s i < t} p i`. -/
noncomputable def weightedStrictCDF {n : ℕ} (p s : Fin (n + 1) → ℝ) (t : ℝ) : ℝ :=
  ∑ i ∈ Finset.univ.filter (fun i : Fin (n + 1) => s i < t), p i

/-- Leave-one-out calibration strict-left mass when index `k` is held out as the test point. -/
noncomputable def calibStrictMass {n : ℕ} (p s : Fin (n + 1) → ℝ) (k : Fin (n + 1)) (r : ℝ) : ℝ :=
  ∑ j ∈ Finset.univ.filter (fun j : Fin (n + 1) => j ≠ k ∧ s j < r), p j

/-- Weighted conformal quantile `t*` = minimum score `s_m` with `weightedCDF p s (s_m) ≥ 1 - α`. -/
noncomputable def wcpQuantile {n : ℕ} (p s : Fin (n + 1) → ℝ) (α : ℝ)
    (_hp0 : ∀ i, 0 ≤ p i) (hpsum : ∑ i : Fin (n + 1), p i = 1) (hα : 0 ≤ α) : ℝ :=
  let cand := Finset.univ.image s |>.filter (fun t => 1 - α ≤ weightedCDF p s t)
  cand.min' (by
    have hne : (Finset.univ.image s).Nonempty := Finset.univ_nonempty.image s
    let smax := (Finset.univ.image s).max' hne
    refine ⟨smax, Finset.mem_filter.mpr ⟨Finset.max'_mem _ hne, ?_⟩⟩
    have hall : Finset.univ.filter (fun i : Fin (n + 1) => s i ≤ smax) = Finset.univ := by
      ext i
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      exact Finset.le_max' _ (s i) (Finset.mem_image_of_mem s (Finset.mem_univ i))
    unfold weightedCDF
    rw [hall, hpsum]
    linarith)

/-- Kish's effective sample size `n_eff(p) = 1 / ∑_i p_i^2`. -/
noncomputable def kishESS {n : ℕ} (p : Fin (n + 1) → ℝ) : ℝ :=
  1 / ∑ i : Fin (n + 1), p i ^ 2

/-- Pearson `χ^2` divergence from uniform `u_i = 1 / (n + 1)`:
`χ^2(p ‖ u) = (n + 1) ∑_i (p_i - 1/(n+1))^2`. -/
noncomputable def chi2FromUnif {n : ℕ} (p : Fin (n + 1) → ℝ) : ℝ :=
  ((n + 1 : ℕ) : ℝ) * ∑ i : Fin (n + 1), (p i - 1 / ((n + 1 : ℕ) : ℝ)) ^ 2

/-! ### Part 1: Exact Finite-Sample WCP Coverage Sandwich & Quantile Equivalence -/

/-- **Theorem 20.1 (Finite-Sample Weighted & Exchangeable Conformal Coverage Sandwich).**
For any scores `s : Fin (n + 1) → ℝ`, nonnegative weights `p` (`∑ p_i = 1`), and `α ∈ (0, 1)`:
1. **Calibration-set equivalence (even with ties):** holding out index `k` as test point,
   `s k ≤ t* ↔ calibStrictMass p s k (s k) < 1 - α`;
2. **Exact finite-sample validity:** `1 - α ≤ ∑_{k : s k ≤ t*} p k`;
3. **Distinct-score overcoverage ceiling:** if `s` is injective, then
   `∑_{k : s k ≤ t*} p k < 1 - α + max_i p_i`;
4. **Exchangeable specialization:** for uniform weights `p_i = 1 / (n + 1)` and injective `s`,
   `1 - α ≤ ∑_{k : s k ≤ t*} p k < 1 - α + 1 / (n + 1)`. -/
theorem wcp_coverage_sandwich {n : ℕ} (p s : Fin (n + 1) → ℝ) {α : ℝ}
    (hp0 : ∀ i, 0 ≤ p i) (hpsum : ∑ i : Fin (n + 1), p i = 1)
    (hα0 : 0 ≤ α) (hα1 : α < 1) :
    let tstar := wcpQuantile p s α hp0 hpsum hα0
    let pmax := (Finset.univ.image p).max' (Finset.univ_nonempty.image p)
    (∀ k : Fin (n + 1), s k ≤ tstar ↔ calibStrictMass p s k (s k) < 1 - α) ∧
    1 - α ≤ ∑ k ∈ Finset.univ.filter (fun k : Fin (n + 1) => s k ≤ tstar), p k ∧
    (Function.Injective s →
      ∑ k ∈ Finset.univ.filter (fun k : Fin (n + 1) => s k ≤ tstar), p k < 1 - α + pmax) ∧
    (Function.Injective s → (∀ i, p i = 1 / ((n + 1 : ℕ) : ℝ)) →
      ∑ k ∈ Finset.univ.filter (fun k : Fin (n + 1) => s k ≤ tstar), p k <
        1 - α + 1 / ((n + 1 : ℕ) : ℝ)) := by
  intro tstar pmax
  let cand := (Finset.univ.image s).filter (fun t => 1 - α ≤ weightedCDF p s t)
  have hcand_ne : cand.Nonempty := by
    have hne : (Finset.univ.image s).Nonempty := Finset.univ_nonempty.image s
    let smax := (Finset.univ.image s).max' hne
    refine ⟨smax, Finset.mem_filter.mpr ⟨Finset.max'_mem _ hne, ?_⟩⟩
    have hall : Finset.univ.filter (fun i : Fin (n + 1) => s i ≤ smax) = Finset.univ := by
      ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      exact Finset.le_max' _ (s i) (Finset.mem_image_of_mem s (Finset.mem_univ i))
    unfold weightedCDF; rw [hall, hpsum]; linarith
  have htstar_mem : tstar ∈ cand := Finset.min'_mem cand hcand_ne
  have htstar_ge : 1 - α ≤ weightedCDF p s tstar := (Finset.mem_filter.mp htstar_mem).2
  have htstar_img : tstar ∈ Finset.univ.image s := (Finset.mem_filter.mp htstar_mem).1
  have hbelow_lt : ∀ t ∈ Finset.univ.image s, t < tstar → weightedCDF p s t < 1 - α := by
    intro t ht hlt
    by_contra hge
    push Not at hge
    have hmem : t ∈ cand := Finset.mem_filter.mpr ⟨ht, hge⟩
    have hle : tstar ≤ t := Finset.min'_le cand t hmem
    linarith
  have hstrict_lt : weightedStrictCDF p s tstar < 1 - α := by
    let ltSet := (Finset.univ.image s).filter (fun t => t < tstar)
    by_cases hne : ltSet.Nonempty
    · let tprev := ltSet.max' hne
      have htprev_mem : tprev ∈ ltSet := Finset.max'_mem ltSet hne
      have htprev_img : tprev ∈ Finset.univ.image s := (Finset.mem_filter.mp htprev_mem).1
      have htprev_lt : tprev < tstar := (Finset.mem_filter.mp htprev_mem).2
      have hsub : Finset.univ.filter (fun i : Fin (n + 1) => s i < tstar) ⊆
          Finset.univ.filter (fun i : Fin (n + 1) => s i ≤ tprev) := by
        intro i hi
        have hlt : s i < tstar := (Finset.mem_filter.mp hi).2
        have hmem : s i ∈ ltSet :=
          Finset.mem_filter.mpr ⟨Finset.mem_image_of_mem s (Finset.mem_univ i), hlt⟩
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ i, Finset.le_max' ltSet (s i) hmem⟩
      have hle : weightedStrictCDF p s tstar ≤ weightedCDF p s tprev :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub (fun i _ _ => hp0 i)
      exact lt_of_le_of_lt hle (hbelow_lt tprev htprev_img htprev_lt)
    · have hemp : Finset.univ.filter (fun i : Fin (n + 1) => s i < tstar) = ∅ := by
        rw [Finset.eq_empty_iff_forall_notMem]
        intro i hi
        have hlt : s i < tstar := (Finset.mem_filter.mp hi).2
        exact hne ⟨s i, Finset.mem_filter.mpr ⟨Finset.mem_image_of_mem s (Finset.mem_univ i), hlt⟩⟩
      unfold weightedStrictCDF
      rw [hemp, Finset.sum_empty]
      linarith
  have hequiv : ∀ k : Fin (n + 1), s k ≤ tstar ↔ calibStrictMass p s k (s k) < 1 - α := by
    intro k
    constructor
    · intro hle
      have hsub : Finset.univ.filter (fun j : Fin (n + 1) => j ≠ k ∧ s j < s k) ⊆
          Finset.univ.filter (fun j : Fin (n + 1) => s j < tstar) := by
        intro j hj
        have hlt : s j < s k := (Finset.mem_filter.mp hj).2.2
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ j, lt_of_lt_of_le hlt hle⟩
      have hsum_le : calibStrictMass p s k (s k) ≤ weightedStrictCDF p s tstar :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub (fun i _ _ => hp0 i)
      exact lt_of_le_of_lt hsum_le hstrict_lt
    · intro hlt
      by_contra hgt
      push Not at hgt
      have hsub : Finset.univ.filter (fun j : Fin (n + 1) => s j ≤ tstar) ⊆
          Finset.univ.filter (fun j : Fin (n + 1) => j ≠ k ∧ s j < s k) := by
        intro j hj
        have hjle : s j ≤ tstar := (Finset.mem_filter.mp hj).2
        have hjlt : s j < s k := lt_of_le_of_lt hjle hgt
        have hjne : j ≠ k := fun heq => lt_irrefl (s k) (heq ▸ hjlt)
        exact Finset.mem_filter.mpr ⟨Finset.mem_univ j, hjne, hjlt⟩
      have hge : weightedCDF p s tstar ≤ calibStrictMass p s k (s k) :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub (fun i _ _ => hp0 i)
      linarith
  have hupper : Function.Injective s →
      ∑ k ∈ Finset.univ.filter (fun k : Fin (n + 1) => s k ≤ tstar), p k < 1 - α + pmax := by
    intro hinj
    obtain ⟨kstar, _, hkstar⟩ := Finset.mem_image.mp htstar_img
    have hsplit : Finset.univ.filter (fun k : Fin (n + 1) => s k ≤ tstar) =
        insert kstar (Finset.univ.filter (fun k : Fin (n + 1) => s k < tstar)) := by
      ext k
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert]
      constructor
      · intro hle
        rcases eq_or_lt_of_le hle with heq | hlt
        · left; exact hinj (heq.trans hkstar.symm)
        · right; exact hlt
      · rintro (rfl | hlt)
        · exact le_of_eq hkstar
        · exact le_of_lt hlt
    have hnotmem : kstar ∉ Finset.univ.filter (fun k : Fin (n + 1) => s k < tstar) := by
      simp [hkstar]
    rw [hsplit, Finset.sum_insert hnotmem]
    have hpk_le : p kstar ≤ pmax :=
      Finset.le_max' _ (p kstar) (Finset.mem_image_of_mem p (Finset.mem_univ kstar))
    change p kstar + weightedStrictCDF p s tstar < 1 - α + pmax
    linarith
  refine ⟨hequiv, htstar_ge, hupper, ?_⟩
  intro hinj hunif
  have hpmax_eq : pmax = 1 / ((n + 1 : ℕ) : ℝ) := by
    apply le_antisymm
    · refine Finset.max'_le _ _ _ (fun y hy => ?_)
      obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hy
      exact le_of_eq (hunif i)
    · have h0 : p 0 = 1 / ((n + 1 : ℕ) : ℝ) := hunif 0
      rw [← h0]
      exact Finset.le_max' _ (p 0) (Finset.mem_image_of_mem p (Finset.mem_univ 0))
  have hu := hupper hinj
  rwa [hpmax_eq] at hu

/-! ### Part 2: Exact WCP Trivial-Set (Infinite Interval) Characterization -/

/-- **Theorem 20.2 (Exact WCP Trivial-Set Impossibility Characterization).**
For a held-out test index `k` with nonnegative normalized weights `p` (`∑ p_i = 1`),
WCP outputs the trivial full prediction set `ℝ` (i.e., `calibStrictMass p s k r < 1 - α`
for EVERY candidate test score `r ∈ ℝ`) **if and only if** `p k > α`. -/
theorem wcp_triviality_iff {n : ℕ} (p s : Fin (n + 1) → ℝ) (k : Fin (n + 1)) {α : ℝ}
    (hp0 : ∀ i, 0 ≤ p i) (hpsum : ∑ i : Fin (n + 1), p i = 1) :
    (∀ r : ℝ, calibStrictMass p s k r < 1 - α) ↔ α < p k := by
  have hcalib_sum : ∑ j ∈ Finset.univ.filter (fun j : Fin (n + 1) => j ≠ k), p j = 1 - p k := by
    have hpart : Finset.univ.filter (fun j : Fin (n + 1) => j ≠ k) = Finset.univ.erase k := by
      ext j; simp [Finset.mem_erase]
    rw [hpart, Finset.sum_erase_eq_sub (Finset.mem_univ k), hpsum]
  constructor
  · intro hall
    let rmax : ℝ := (Finset.univ.image s).max' (Finset.univ_nonempty.image s) + 1
    have hlt := hall rmax
    have heq : Finset.univ.filter (fun j : Fin (n + 1) => j ≠ k ∧ s j < rmax) =
        Finset.univ.filter (fun j : Fin (n + 1) => j ≠ k) := by
      ext j
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, and_iff_left_iff_imp]
      intro _
      have hle : s j ≤ (Finset.univ.image s).max' (Finset.univ_nonempty.image s) :=
        Finset.le_max' _ (s j) (Finset.mem_image_of_mem s (Finset.mem_univ j))
      linarith
    unfold calibStrictMass at hlt
    rw [heq, hcalib_sum] at hlt
    linarith
  · intro hpk r
    have hsub : Finset.univ.filter (fun j : Fin (n + 1) => j ≠ k ∧ s j < r) ⊆
        Finset.univ.filter (fun j : Fin (n + 1) => j ≠ k) :=
      fun j hj => Finset.mem_filter.mpr ⟨Finset.mem_univ j, (Finset.mem_filter.mp hj).2.1⟩
    have hle : calibStrictMass p s k r ≤ 1 - p k := by
      rw [← hcalib_sum]
      exact Finset.sum_le_sum_of_subset_of_nonneg hsub (fun j _ _ => hp0 j)
    linarith

/-! ### Part 3: Sharp Kish-ESS Triviality Probability Barrier -/

/-- **Theorem 20.3 (Kish Effective Sample Size Triviality-Mass & Non-Triviality Barrier).**
For any normalized nonnegative weight vector `p : Fin (n + 1) → ℝ` (`∑ p_i = 1`),
`α ∈ (0, 1)`, `p_max = max_i p_i`, and Kish effective sample size `n_eff = 1 / ∑ p_i^2`:
1. **Peak-weight sandwich:** `1 / n_eff ≤ p_max ≤ 1 / √n_eff`;
2. **Exact unavoidable trivial-set probability floor (when `n_eff < 1 / α`):**
   `∑_{i : α < p_i} p_i ≥ (1 - α * n_eff) / ((1 - α) * n_eff) > 0`;
3. **Quadratic non-triviality sufficiency (when `1 / α^2 ≤ n_eff`):**
   every index satisfies `p_i ≤ α` (zero trivial infinite prediction sets) and
   `p_max ≤ 1 / √n_eff`. -/
theorem wcp_ess_triviality_barrier {n : ℕ} (p : Fin (n + 1) → ℝ) {α : ℝ}
    (hp0 : ∀ i, 0 ≤ p i) (hpsum : ∑ i : Fin (n + 1), p i = 1)
    (hα0 : 0 < α) (hα1 : α < 1) :
    let pmax := (Finset.univ.image p).max' (Finset.univ_nonempty.image p)
    let neff := kishESS p
    0 < neff ∧
    1 / neff ≤ pmax ∧
    pmax ≤ 1 / Real.sqrt neff ∧
    (neff < 1 / α →
      0 < (1 - α * neff) / ((1 - α) * neff) ∧
      (1 - α * neff) / ((1 - α) * neff) ≤
        ∑ i ∈ Finset.univ.filter (fun i : Fin (n + 1) => α < p i), p i) ∧
    (1 / α ^ 2 ≤ neff → ∀ i : Fin (n + 1), p i ≤ α) := by
  intro pmax neff
  have hsum2_pos : 0 < ∑ i : Fin (n + 1), p i ^ 2 := by
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin (n + 1)))
      (fun _ => (1 : ℝ)) p
    have h1 : (∑ i : Fin (n + 1), (1 : ℝ) * p i) ^ 2 = 1 := by simp [hpsum]
    have h2 : ∑ _i : Fin (n + 1), (1 : ℝ) ^ 2 = ((n + 1 : ℕ) : ℝ) := by simp
    rw [h1, h2] at hcs
    have hn1 : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
    nlinarith
  have hneff_pos : 0 < neff := div_pos one_pos hsum2_pos
  have hinv_neff : 1 / neff = ∑ i : Fin (n + 1), p i ^ 2 := by
    dsimp only [neff, kishESS]; field_simp [ne_of_gt hsum2_pos]
  have hp_le_max : ∀ i : Fin (n + 1), p i ≤ pmax := fun i =>
    Finset.le_max' _ (p i) (Finset.mem_image_of_mem p (Finset.mem_univ i))
  have hlower_max : 1 / neff ≤ pmax := by
    rw [hinv_neff]
    calc ∑ i : Fin (n + 1), p i ^ 2
        ≤ ∑ i : Fin (n + 1), pmax * p i := by
            refine Finset.sum_le_sum (fun i _ => ?_)
            rw [sq]
            exact mul_le_mul_of_nonneg_right (hp_le_max i) (hp0 i)
      _ = pmax * ∑ i : Fin (n + 1), p i := (Finset.mul_sum _ _ _).symm
      _ = pmax := by rw [hpsum, mul_one]
  have hpi_le_sqrt : ∀ i : Fin (n + 1), p i ≤ 1 / Real.sqrt neff := by
    intro i
    have hsq_le : p i ^ 2 ≤ ∑ j : Fin (n + 1), p j ^ 2 :=
      Finset.single_le_sum (f := fun j => p j ^ 2) (fun j _ => sq_nonneg (p j)) (Finset.mem_univ i)
    have hsqrt_inv : 1 / Real.sqrt neff = Real.sqrt (∑ j : Fin (n + 1), p j ^ 2) := by
      dsimp only [neff, kishESS]
      rw [Real.sqrt_div zero_le_one, Real.sqrt_one, one_div_one_div]
    rw [hsqrt_inv]
    exact Real.le_sqrt_of_sq_le hsq_le
  have hupper_max : pmax ≤ 1 / Real.sqrt neff := by
    refine Finset.max'_le _ _ _ (fun y hy => ?_)
    obtain ⟨i, _, rfl⟩ := Finset.mem_image.mp hy
    exact hpi_le_sqrt i
  refine ⟨hneff_pos, hlower_max, hupper_max, ?_, ?_⟩
  · intro hneff_lt
    have hαneff : α * neff < 1 := by
      have h := (lt_div_iff₀ hα0).mp hneff_lt
      linarith
    have hden : 0 < (1 - α) * neff := mul_pos (by linarith) hneff_pos
    refine ⟨div_pos (by linarith) hden, ?_⟩
    let T := Finset.univ.filter (fun i : Fin (n + 1) => α < p i)
    let Tc := Finset.univ.filter (fun i : Fin (n + 1) => ¬(α < p i))
    have hpart : (Finset.univ : Finset (Fin (n + 1))) = T ∪ Tc := by
      ext i; simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_filter, true_and, true_iff,
        T, Tc]; exact em (α < p i)
    have hdisj : Disjoint T Tc := by
      rw [Finset.disjoint_left]; intro i hi1 hi2
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, T, Tc] at hi1 hi2
      exact hi2 hi1
    have hPsum : (∑ i ∈ T, p i) + ∑ i ∈ Tc, p i = 1 := by
      rw [← Finset.sum_union hdisj, ← hpart, hpsum]
    have hpi_le1 : ∀ i : Fin (n + 1), p i ≤ 1 := fun i => by
      rw [← hpsum]
      exact Finset.single_le_sum (f := p) (fun j _ => hp0 j) (Finset.mem_univ i)
    have hT_sq : ∑ i ∈ T, p i ^ 2 ≤ ∑ i ∈ T, p i := by
      refine Finset.sum_le_sum (fun i _ => ?_)
      rw [sq]; nlinarith [hp0 i, hpi_le1 i]
    have hTc_sq : ∑ i ∈ Tc, p i ^ 2 ≤ α * ∑ i ∈ Tc, p i := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun i hi => ?_)
      have hle : p i ≤ α := not_lt.mp (Finset.mem_filter.mp hi).2
      rw [sq]; exact mul_le_mul_of_nonneg_right hle (hp0 i)
    have htot_sq : 1 / neff ≤ (∑ i ∈ T, p i) + α * (1 - ∑ i ∈ T, p i) := by
      rw [hinv_neff]
      calc ∑ i : Fin (n + 1), p i ^ 2
          = (∑ i ∈ T, p i ^ 2) + ∑ i ∈ Tc, p i ^ 2 := by rw [← Finset.sum_union hdisj, ← hpart]
        _ ≤ (∑ i ∈ T, p i) + α * ∑ i ∈ Tc, p i := add_le_add hT_sq hTc_sq
        _ = (∑ i ∈ T, p i) + α * (1 - ∑ i ∈ T, p i) := by
            have hTc : ∑ i ∈ Tc, p i = 1 - ∑ i ∈ T, p i := by linarith [hPsum]
            rw [hTc]
    rw [div_le_iff₀ hden]
    have hmul := mul_le_mul_of_nonneg_right htot_sq (le_of_lt hneff_pos)
    rw [one_div_mul_cancel (ne_of_gt hneff_pos)] at hmul
    nlinarith
  · intro hneff_ge i
    have hsqrt_ge : 1 / α ≤ Real.sqrt neff := by
      have hsq : (1 / α) ^ 2 ≤ neff := by simpa [div_pow, one_pow] using hneff_ge
      exact Real.le_sqrt_of_sq_le hsq
    have hinv_le : 1 / Real.sqrt neff ≤ α := by
      have h1 := one_div_le_one_div_of_le (div_pos one_pos hα0) hsqrt_ge
      simpa [one_div_one_div] using h1
    exact le_trans (hpi_le_sqrt i) hinv_le

/-! ### Part 4: Finite-Sample Weight-Misspecification TV, Pinsker & Bretagnolle–Huber Stability -/

/-- **Theorem 20.4 (Weight-Misspecification TV, Pinsker & Bretagnolle–Huber Coverage Floors).**
When WCP computes its quantile `t̂*` using estimated weights `p̂` instead of the true shifted
weights `p` (`p_i, p̂_i ≥ 0`, `∑ p_i = ∑ p̂_i = 1`, `∀ i, p_i ≠ 0 → 0 < p̂_i`), the true
target coverage `Cov_p(t̂*) = ∑_{k : s_k ≤ t̂*} p_k` satisfies:
1. Exact TV floor: `1 - α - finTV p p̂ ≤ Cov_p(t̂*)`;
2. Pinsker KL floor: `1 - α - √(finKL p p̂ / 2) ≤ Cov_p(t̂*)`;
3. Non-vacuous Bretagnolle–Huber floor: `1 - α - √(1 - exp(-finKL p p̂)) ≤ Cov_p(t̂*)`. -/
theorem wcp_weight_misspec_tv_kl {n : ℕ} (p phat s : Fin (n + 1) → ℝ) {α : ℝ}
    (hp0 : ∀ i, 0 ≤ p i) (hph0 : ∀ i, 0 ≤ phat i)
    (hpsum : ∑ i : Fin (n + 1), p i = 1) (hphsum : ∑ i : Fin (n + 1), phat i = 1)
    (habs : ∀ i, p i ≠ 0 → 0 < phat i) (hα0 : 0 ≤ α) :
    let that := wcpQuantile phat s α hph0 hphsum hα0
    let cov := ∑ k ∈ Finset.univ.filter (fun k : Fin (n + 1) => s k ≤ that), p k
    1 - α - finTV p phat ≤ cov ∧
    1 - α - Real.sqrt (finKL p phat / 2) ≤ cov ∧
    1 - α - Real.sqrt (1 - Real.exp (-finKL p phat)) ≤ cov := by
  intro that cov
  let A := Finset.univ.filter (fun k : Fin (n + 1) => s k ≤ that)
  have hcov_hat : 1 - α ≤ ∑ k ∈ A, phat k := by
    let cand := (Finset.univ.image s).filter (fun t => 1 - α ≤ weightedCDF phat s t)
    have hcand_ne : cand.Nonempty := by
      have hne : (Finset.univ.image s).Nonempty := Finset.univ_nonempty.image s
      let smax := (Finset.univ.image s).max' hne
      refine ⟨smax, Finset.mem_filter.mpr ⟨Finset.max'_mem _ hne, ?_⟩⟩
      have hall : Finset.univ.filter (fun i : Fin (n + 1) => s i ≤ smax) = Finset.univ := by
        ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
        exact Finset.le_max' _ (s i) (Finset.mem_image_of_mem s (Finset.mem_univ i))
      unfold weightedCDF; rw [hall, hphsum]; linarith
    exact (Finset.mem_filter.mp (Finset.min'_mem cand hcand_ne)).2
  -- For any event A, ∑_{k ∈ A} (phat k - p k) ≤ finTV p phat
  have htv_gap : (∑ k ∈ A, phat k) - (∑ k ∈ A, p k) ≤ finTV p phat := by
    have hdiff_sum : (∑ k ∈ A, phat k) - (∑ k ∈ A, p k) = ∑ k ∈ A, (phat k - p k) :=
      (Finset.sum_sub_distrib _ _).symm
    have hpos_sum : ∑ k : Fin (n + 1), max (phat k - p k) 0 = finTV p phat := by
      have hzero : ∑ k : Fin (n + 1), (phat k - p k) = 0 := by
        rw [Finset.sum_sub_distrib, hphsum, hpsum, sub_self]
      have hpt : ∀ k : Fin (n + 1), 2 * max (phat k - p k) 0 =
          |p k - phat k| + (phat k - p k) := by
        intro k
        rcases le_or_gt (p k) (phat k) with hle | hgt
        · rw [max_eq_left (by linarith), abs_of_nonpos (by linarith)]; ring
        · rw [max_eq_right (by linarith), abs_of_pos (by linarith)]; ring
      have h2 : 2 * ∑ k : Fin (n + 1), max (phat k - p k) 0 =
          ∑ k : Fin (n + 1), |p k - phat k| := by
        rw [Finset.mul_sum]
        calc ∑ k : Fin (n + 1), 2 * max (phat k - p k) 0
            = ∑ k : Fin (n + 1), (|p k - phat k| + (phat k - p k)) :=
                Finset.sum_congr rfl (fun k _ => hpt k)
          _ = (∑ k : Fin (n + 1), |p k - phat k|) + ∑ k : Fin (n + 1), (phat k - p k) :=
                Finset.sum_add_distrib
          _ = ∑ k : Fin (n + 1), |p k - phat k| := by rw [hzero, add_zero]
      unfold finTV
      linarith
    rw [hdiff_sum, ← hpos_sum]
    calc ∑ k ∈ A, (phat k - p k)
        ≤ ∑ k ∈ A, max (phat k - p k) 0 :=
            Finset.sum_le_sum (fun k _ => le_max_left _ _)
      _ ≤ ∑ k : Fin (n + 1), max (phat k - p k) 0 :=
            Finset.sum_le_univ_sum_of_nonneg (fun k => le_max_right _ _)
  have htv_floor : 1 - α - finTV p phat ≤ cov := by linarith
  have htv_nonneg : 0 ≤ finTV p phat := by
    unfold finTV
    exact mul_nonneg (by norm_num) (Finset.sum_nonneg (fun _ _ => abs_nonneg _))
  have hpinsker : finTV p phat ≤ Real.sqrt (finKL p phat / 2) := by
    have h2 := two_mul_finTV_sq_le_finKL hp0 hph0 hpsum hphsum habs
    exact Real.le_sqrt_of_sq_le (by linarith)
  have hbh : finTV p phat ≤ Real.sqrt (1 - Real.exp (-finKL p phat)) := by
    have h1 := exp_neg_finKL_le_one_sub_finTV_sq hp0 hph0 hpsum hphsum habs
    exact Real.le_sqrt_of_sq_le (by linarith)
  exact ⟨htv_floor, by linarith, by linarith⟩

/-! ### Part 5: Exact Kish-ESS vs. Pearson χ^2 Identity & Uniform-Weight Rigidity -/

/-- **Theorem 20.5 (Kish-ESS vs. Pearson `χ^2` Identity & Uniform-Weight Rigidity).**
For any normalized nonnegative weight vector `p : Fin (n + 1) → ℝ` (`∑ p_i = 1`):
1. Exact identity: `kishESS p = (n + 1) / (1 + chi2FromUnif p)`;
2. Global bounds: `1 ≤ kishESS p ≤ n + 1`;
3. Rigidity: `kishESS p = n + 1 ↔ ∀ i, p i = 1 / (n + 1)` (zero covariate shift). -/
theorem wcp_ess_chi2_identity {n : ℕ} (p : Fin (n + 1) → ℝ)
    (hp0 : ∀ i, 0 ≤ p i) (hpsum : ∑ i : Fin (n + 1), p i = 1) :
    kishESS p = ((n + 1 : ℕ) : ℝ) / (1 + chi2FromUnif p) ∧
    1 ≤ kishESS p ∧
    kishESS p ≤ ((n + 1 : ℕ) : ℝ) ∧
    (kishESS p = ((n + 1 : ℕ) : ℝ) ↔ ∀ i : Fin (n + 1), p i = 1 / ((n + 1 : ℕ) : ℝ)) := by
  have hn1 : (0 : ℝ) < ((n + 1 : ℕ) : ℝ) := by positivity
  have hchi2_eq : 1 + chi2FromUnif p = ((n + 1 : ℕ) : ℝ) * ∑ i : Fin (n + 1), p i ^ 2 := by
    unfold chi2FromUnif
    have hexp : ∑ i : Fin (n + 1), (p i - 1 / ((n + 1 : ℕ) : ℝ)) ^ 2 =
        (∑ i : Fin (n + 1), p i ^ 2) - 1 / ((n + 1 : ℕ) : ℝ) := by
      have hpt : ∀ i : Fin (n + 1), (p i - 1 / ((n + 1 : ℕ) : ℝ)) ^ 2 =
          p i ^ 2 - (2 / ((n + 1 : ℕ) : ℝ)) * p i + (1 / ((n + 1 : ℕ) : ℝ)) ^ 2 := fun i => by ring
      simp_rw [hpt]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hpsum,
          Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      field_simp [ne_of_gt hn1]; ring
    rw [hexp]
    field_simp [ne_of_gt hn1]; ring
  have hchi2_nn : 0 ≤ chi2FromUnif p :=
    mul_nonneg (le_of_lt hn1) (Finset.sum_nonneg (fun _ _ => sq_nonneg _))
  have hsum2_pos : 0 < ∑ i : Fin (n + 1), p i ^ 2 := by nlinarith [hchi2_eq, hchi2_nn, hn1]
  have hid : kishESS p = ((n + 1 : ℕ) : ℝ) / (1 + chi2FromUnif p) := by
    unfold kishESS
    rw [hchi2_eq]
    field_simp [ne_of_gt hn1, ne_of_gt hsum2_pos]
  have hge1 : 1 ≤ kishESS p := by
    unfold kishESS
    rw [one_le_div hsum2_pos]
    have hpi_le1 : ∀ i : Fin (n + 1), p i ≤ 1 := fun i => by
      rw [← hpsum]
      exact Finset.single_le_sum (f := p) (fun j _ => hp0 j) (Finset.mem_univ i)
    calc ∑ i : Fin (n + 1), p i ^ 2
        ≤ ∑ i : Fin (n + 1), p i :=
          Finset.sum_le_sum (fun i _ => by rw [sq]; nlinarith [hp0 i, hpi_le1 i])
      _ = 1 := hpsum
  have hle_n1 : kishESS p ≤ ((n + 1 : ℕ) : ℝ) := by
    rw [hid, div_le_iff₀ (by linarith)]
    nlinarith
  refine ⟨hid, hge1, hle_n1, ?_⟩
  rw [hid]
  constructor
  · intro heq
    have h1 : ((n + 1 : ℕ) : ℝ) = ((n + 1 : ℕ) : ℝ) * (1 + chi2FromUnif p) :=
      (div_eq_iff (show 1 + chi2FromUnif p ≠ 0 by linarith)).mp heq
    have hchi0 : chi2FromUnif p = 0 := by nlinarith
    unfold chi2FromUnif at hchi0
    have hsum0 : ∑ i : Fin (n + 1), (p i - 1 / ((n + 1 : ℕ) : ℝ)) ^ 2 = 0 :=
      (mul_eq_zero.mp hchi0).resolve_left (ne_of_gt hn1)
    intro i
    have hi0 := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg _)).mp hsum0
      i (Finset.mem_univ i)
    linarith [sq_eq_zero_iff.mp hi0]
  · intro hunif
    have hchi0 : chi2FromUnif p = 0 := by
      unfold chi2FromUnif
      have h0 : ∑ i : Fin (n + 1), (p i - 1 / ((n + 1 : ℕ) : ℝ)) ^ 2 = 0 :=
        Finset.sum_eq_zero (fun i _ => by rw [hunif i]; ring)
      rw [h0, mul_zero]
    rw [hchi0, add_zero, div_one]

end Formal.Stats.ConformalShift
