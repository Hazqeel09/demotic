import Mathlib.Data.Finset.Max
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Formal.Stats.Divergence

/-!
# Weighted Conformal Prediction under Covariate Shift: Coverage Sandwiches and ESS Barriers

Lean 4 / Mathlib formalization, in the pooled finite setting, of finite-sample laws for
exchangeable and weighted conformal prediction (WCP). The link between the pooled quantity
`Cov_p(t*)` and the coverage probability (weighted exchangeability) is not formalized:

1. `wcp_coverage_sandwich`: Finite-sample WCP calibration-quantile equivalence
   (`s_k ≤ t* ↔ ∑_{j ≠ k, s_j < s_k} p_j < 1 - α`), target coverage lower bound (by definition of the quantile)
   `1 - α ≤ Cov_p`, distinct-score overcoverage sandwich `Cov_p < 1 - α + max_i p_i`,
   and exchangeable specialization `1 - α ≤ Cov < 1 - α + 1 / (n + 1)`.
2. `wcp_triviality_iff`: Characterization of trivial infinite prediction sets:
   for test index `k`, WCP accepts every score `r ∈ ℝ` iff `p_k > α`.
3. `wcp_ess_triviality_barrier`: Kish effective-sample-size (`n_eff = 1 / ∑ p_i^2`)
   impossibility and triviality-mass theorem:
   - Peak-weight sandwich `1 / n_eff ≤ max_i p_i ≤ 1 / √n_eff`;
   - Whenever `n_eff < 1 / α`, the shifted target probability of outputting a trivial
     infinite prediction set obeys `∑_{i : p_i > α} p_i ≥ (α + √(α² - 4α + 4/n_eff)) / 2`,
     which is `≥` (and `>` when `n_eff > 1`) the weaker linear bound
     `(1 - α * n_eff) / ((1 - α) * n_eff) > 0`; this floor is attained on an explicit family
     (`wcp_triviality_floor_attained`);
   - Whenever `n_eff ≥ 1 / α^2`, zero indices trigger trivial infinite sets (`∀ i, p_i ≤ α`)
     (together with `p_max ≤ 1 / √n_eff`, which bounds the distinct-score overcoverage via
     `wcp_coverage_sandwich`).
4. `wcp_weight_misspec_tv_kl`: Finite-sample coverage stability under estimated
   importance weights `p̂`: `Cov_p(t̂*) ≥ 1 - α - finTV p p̂`, together with Pinsker
   `1 - α - √(finKL p p̂ / 2)` and non-vacuous Bretagnolle–Huber
   `1 - α - √(1 - exp(-finKL p p̂))` coverage floors.
5. `wcp_ess_chi2_identity`: Kish-ESS vs. Pearson `χ^2` divergence identity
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

/-! ### Part 3: Kish-ESS Triviality-Mass Barrier (quadratic floor, attained on a family) -/

/-- Quadratic triviality-mass floor as a function of `α` and `n_eff`. With `S = 1 / n_eff`
and `α < S` it is the larger root `(α + √(α² - 4α + 4S)) / 2` of `m² - α m + α - S = 0`;
otherwise it is `0` (no bound). -/
noncomputable def trivFloor (α neff : ℝ) : ℝ :=
  if α < 1 / neff then (α + Real.sqrt (α ^ 2 - 4 * α + 4 * (1 / neff))) / 2 else 0

/-- Algebraic core: if `α < S`, `0 ≤ m` and `S ≤ m² + α (1 - m)`, then
`(S - α) / (1 - α) ≤ (α + √(α² - 4α + 4S)) / 2 ≤ m` (for `α < 1` and `S ≤ 1`), and the
first inequality is strict when `S < 1`. -/
lemma triv_floor_le_mass {α S m : ℝ} (hα0 : 0 < α) (hα1 : α < 1) (hS : α < S) (hS1 : S ≤ 1) (hm0 : 0 ≤ m)
    (hf : S ≤ m ^ 2 + α * (1 - m)) :
    (S - α) / (1 - α) ≤ (α + Real.sqrt (α ^ 2 - 4 * α + 4 * S)) / 2 ∧
    (S < 1 → (S - α) / (1 - α) < (α + Real.sqrt (α ^ 2 - 4 * α + 4 * S)) / 2) ∧
    (α + Real.sqrt (α ^ 2 - 4 * α + 4 * S)) / 2 ≤ m := by
  have hD : 0 ≤ α ^ 2 - 4 * α + 4 * S := by nlinarith
  have hsq := Real.sq_sqrt hD
  have hsn := Real.sqrt_nonneg (α ^ 2 - 4 * α + 4 * S)
  set r := Real.sqrt (α ^ 2 - 4 * α + 4 * S) with hr
  refine ⟨?_, ?_, ?_⟩
  · -- x := (S - α)/(1 - α) satisfies f(x) = x² - x < 0 when 0 < x < 1; it is below the larger root.
    have h1a : 0 < 1 - α := by linarith
    by_contra hlt
    push Not at hlt
    set x := (S - α) / (1 - α) with hx
    have hxeq : x * (1 - α) = S - α := by rw [hx]; field_simp
    have hxpos : 0 < x := div_pos (by linarith) h1a
    have h2 : r < 2 * x - α := by linarith
    have h3 : r ^ 2 < (2 * x - α) ^ 2 := by
      have : 0 ≤ r := hsn
      nlinarith
    have h4 : x ^ 2 - x ≤ 0 := by
      have : x ≤ 1 := by nlinarith
      nlinarith
    nlinarith
  · intro hS1'
    have h1a : 0 < 1 - α := by linarith
    by_contra hge
    push Not at hge
    set x := (S - α) / (1 - α) with hx
    have hxeq : x * (1 - α) = S - α := by rw [hx]; field_simp
    have hxpos : 0 < x := div_pos (by linarith) h1a
    have hx1 : x < 1 := by nlinarith
    have h2 : r ≤ 2 * x - α := by linarith
    have h3 : r ^ 2 ≤ (2 * x - α) ^ 2 := by
      have : 0 ≤ r := hsn
      nlinarith
    have h4 : x ^ 2 - x < 0 := by nlinarith
    nlinarith
  · have hmα : α < m := by
      by_contra hle
      push Not at hle
      nlinarith
    have hpos : 0 < 2 * m - α := by linarith
    have hsq2 : r ^ 2 ≤ (2 * m - α) ^ 2 := by nlinarith
    have : r ≤ 2 * m - α := by
      by_contra hlt
      push Not at hlt
      nlinarith
    linarith

/-- **Theorem 20.3 (Kish Effective Sample Size Triviality-Mass Barrier).**
For any normalized nonnegative weight vector `p : Fin (n + 1) → ℝ` (`∑ p_i = 1`),
`α ∈ (0, 1)`, `p_max = max_i p_i`, and Kish effective sample size `n_eff = 1 / ∑ p_i^2`:
1. **Peak-weight sandwich:** `1 / n_eff ≤ p_max ≤ 1 / √n_eff`;
2. **Triviality-mass floor (when `n_eff < 1 / α`):** with `m = ∑_{i : α < p_i} p_i`,
   `m ≥ trivFloor α n_eff = (α + √(α² - 4α + 4/n_eff)) / 2 ≥ (1 - α n_eff) / ((1 - α) n_eff) > 0`
   (the larger root of `m² - α m + α - 1/n_eff = 0`; at least the linear bound
   `(1 - α n_eff) / ((1 - α) n_eff)`, strictly larger when `n_eff > 1`, proved here). Attainment on a family of weight vectors is
   `wcp_triviality_floor_attained`;
3. **Quadratic non-triviality sufficiency (when `1 / α^2 ≤ n_eff`):**
   every index satisfies `p_i ≤ α` (no trivial prediction set) and `p_max ≤ 1 / √n_eff`. -/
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
      (1 - α * neff) / ((1 - α) * neff) ≤ trivFloor α neff ∧
      (1 < neff → (1 - α * neff) / ((1 - α) * neff) < trivFloor α neff) ∧
      trivFloor α neff ≤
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
    have hSα : α < 1 / neff := (lt_div_iff₀ hneff_pos).mpr (by linarith)
    have hold : (1 - α * neff) / ((1 - α) * neff) = (1 / neff - α) / (1 - α) := by
      field_simp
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
    have hmnn : 0 ≤ ∑ i ∈ T, p i := Finset.sum_nonneg (fun i _ => hp0 i)
    have hT_sq : ∑ i ∈ T, p i ^ 2 ≤ (∑ i ∈ T, p i) ^ 2 := by
      calc ∑ i ∈ T, p i ^ 2 ≤ ∑ i ∈ T, p i * (∑ j ∈ T, p j) := by
            refine Finset.sum_le_sum (fun i hi => ?_)
            rw [sq]
            exact mul_le_mul_of_nonneg_left
              (Finset.single_le_sum (f := p) (fun j _ => hp0 j) hi) (hp0 i)
        _ = (∑ i ∈ T, p i) ^ 2 := by rw [← Finset.sum_mul, sq]
    have hTc_sq : ∑ i ∈ Tc, p i ^ 2 ≤ α * ∑ i ∈ Tc, p i := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun i hi => ?_)
      have hle : p i ≤ α := not_lt.mp (Finset.mem_filter.mp hi).2
      rw [sq]; exact mul_le_mul_of_nonneg_right hle (hp0 i)
    have htot_sq : 1 / neff ≤ (∑ i ∈ T, p i) ^ 2 + α * (1 - ∑ i ∈ T, p i) := by
      rw [hinv_neff]
      calc ∑ i : Fin (n + 1), p i ^ 2
          = (∑ i ∈ T, p i ^ 2) + ∑ i ∈ Tc, p i ^ 2 := by rw [← Finset.sum_union hdisj, ← hpart]
        _ ≤ (∑ i ∈ T, p i) ^ 2 + α * ∑ i ∈ Tc, p i := add_le_add hT_sq hTc_sq
        _ = (∑ i ∈ T, p i) ^ 2 + α * (1 - ∑ i ∈ T, p i) := by
            have hTc : ∑ i ∈ Tc, p i = 1 - ∑ i ∈ T, p i := by linarith [hPsum]
            rw [hTc]
    have hS1 : 1 / neff ≤ 1 := by
      rw [hinv_neff]
      calc ∑ i : Fin (n + 1), p i ^ 2 ≤ ∑ i : Fin (n + 1), p i :=
            Finset.sum_le_sum (fun i _ => by
              have h1 : p i ≤ 1 := by
                rw [← hpsum]
                exact Finset.single_le_sum (f := p) (fun j _ => hp0 j) (Finset.mem_univ i)
              rw [sq]; nlinarith [hp0 i])
        _ = 1 := hpsum
    obtain ⟨hlt, hlt', hle⟩ := triv_floor_le_mass hα0 hα1 hSα hS1 hmnn htot_sq
    have hfl : trivFloor α neff = (α + Real.sqrt (α ^ 2 - 4 * α + 4 * (1 / neff))) / 2 := by
      unfold trivFloor; simp only [hSα, ite_true]
    refine ⟨div_pos (by linarith) hden, ?_, ?_, ?_⟩
    · rw [hfl, hold]; exact hlt
    · intro h1
      have : 1 / neff < 1 := (div_lt_one hneff_pos).mpr h1
      rw [hfl, hold]; exact hlt' this
    · rw [hfl]; exact hle
  · intro hneff_ge i
    have hsqrt_ge : 1 / α ≤ Real.sqrt neff := by
      have hsq : (1 / α) ^ 2 ≤ neff := by simpa [div_pow, one_pow] using hneff_ge
      exact Real.le_sqrt_of_sq_le hsq
    have hinv_le : 1 / Real.sqrt neff ≤ α := by
      have h1 := one_div_le_one_div_of_le (div_pos one_pos hα0) hsqrt_ge
      simpa [one_div_one_div] using h1
    exact le_trans (hpi_le_sqrt i) hinv_le

/-- The extremal weight vector: one atom `1 - j α` and `j` atoms equal to `α`. -/
noncomputable def extremalWeights (α : ℝ) (j : ℕ) : Fin (j + 1) → ℝ :=
  fun i => if i = 0 then 1 - j * α else α

lemma wcp_triviality_floor_attained_aux {α : ℝ} (hα0 : 0 < α) (j : ℕ)
    (hj : α < 1 - j * α) :
    ∃ p : Fin (j + 1) → ℝ, p = extremalWeights α j ∧ (∀ i, 0 ≤ p i) ∧ ∑ i, p i = 1 ∧ kishESS p < 1 / α ∧
      ∑ i ∈ Finset.univ.filter (fun i : Fin (j + 1) => α < p i), p i = trivFloor α (kishESS p) := by
  set m : ℝ := 1 - j * α with hm
  let p : Fin (j + 1) → ℝ := fun i => if i = 0 then m else α
  have hsum_tail : ∑ i : Fin (j + 1), (if i = 0 then (0 : ℝ) else 1) = j := by
    rw [Fin.sum_univ_succ]; simp
  have hsum : ∑ i, p i = m + j * α := by
    rw [Fin.sum_univ_succ]; simp [p]
  have hsq : ∑ i, p i ^ 2 = m ^ 2 + j * α ^ 2 := by
    rw [Fin.sum_univ_succ]; simp [p]
  have hmpos : α < m := hj
  have hS : α < m ^ 2 + j * α ^ 2 := by
    -- S - α = m² + jα² - α, with jα = 1 - m: = m² + α(1 - m) - α = m(m - α)
    have : (j : ℝ) * α ^ 2 = α * (1 - m) := by rw [hm]; ring
    nlinarith
  have hkish : kishESS p = 1 / (m ^ 2 + j * α ^ 2) := by
    unfold kishESS; rw [hsq]
  have hSpos : 0 < m ^ 2 + j * α ^ 2 := by linarith
  have hinv : 1 / kishESS p = m ^ 2 + j * α ^ 2 := by
    rw [hkish]; field_simp
  have hmass : ∑ i ∈ Finset.univ.filter (fun i : Fin (j + 1) => α < p i), p i = m := by
    have hfilt : Finset.univ.filter (fun i : Fin (j + 1) => α < p i) = {0} := by
      ext i
      by_cases hi : i = 0
      · subst hi; simp [p, hmpos]
      · simp [p, hi]
    rw [hfilt]; simp [p]
  refine ⟨p, rfl, fun i => ?_, ?_, ?_, ?_⟩
  · by_cases hi : i = 0
    · simp [p, hi]; linarith
    · simp [p, hi]; exact hα0.le
  · rw [hsum, hm]; ring
  · rw [hkish]
    rw [div_lt_div_iff₀ hSpos hα0]
    linarith
  · rw [hmass]
    unfold trivFloor
    simp only [hinv, hS, ite_true]
    have hD : α ^ 2 - 4 * α + 4 * (m ^ 2 + j * α ^ 2) = (2 * m - α) ^ 2 := by
      rw [hm]; ring
    rw [hD, Real.sqrt_sq (by linarith)]
    ring


/-- **Attainment of the triviality-mass floor.** For every `α ∈ (0, 1)` and every `j : ℕ` with
`α < 1 - j α`, the weight vector `extremalWeights α j` on `Fin (j + 1)` (one atom of mass `1 - j α` and `j` atoms
of mass exactly `α`) satisfies `n_eff < 1 / α` and its trivial mass `∑_{p_i > α} p_i = 1 - j α`
equals `trivFloor α n_eff`. Hence the floor in `wcp_ess_triviality_barrier` cannot be improved
as a function of `(α, n_eff)` at these parameter values. -/
theorem wcp_triviality_floor_attained {α : ℝ} (hα0 : 0 < α) (_hα1 : α < 1) (j : ℕ)
    (hj : α < 1 - j * α) :
    (∀ i, 0 ≤ extremalWeights α j i) ∧ ∑ i, extremalWeights α j i = 1 ∧
      kishESS (extremalWeights α j) < 1 / α ∧
      ∑ i ∈ Finset.univ.filter (fun i : Fin (j + 1) => α < extremalWeights α j i),
          extremalWeights α j i = trivFloor α (kishESS (extremalWeights α j)) := by
  obtain ⟨p, rfl, h⟩ := wcp_triviality_floor_attained_aux hα0 j hj
  exact h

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

/-! ### Part 5: Kish-ESS vs. Pearson χ^2 Identity & Uniform-Weight Rigidity -/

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
