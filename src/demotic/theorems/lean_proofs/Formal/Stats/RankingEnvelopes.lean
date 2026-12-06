import Formal.Stats.Divergence
import Mathlib.MeasureTheory.Integral.IntervalIntegral.Basic
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic
import Mathlib.Analysis.Calculus.LHopital

/-!
# Ranking envelopes under total variation overlap

Lean formalization of `results/separability-ceiling/PROOF.md`. Two kinds of statements:

**Distribution level (finite probability vectors `p`, `q`, `TV = finTV p q`).**
* `finAUC_le_tv_ceiling`, `finAUC_ceiling_attained`: for every score, tie-averaged
  Mann–Whitney `AUC ≤ 1/2 + TV - TV^2/2`, attained on three points.
* `test_operating_point_feasible`, `recall_le_rMax_of_test`: every randomised test (in particular
  every score threshold) has an operating point `(t, r)` with `0 ≤ t`, `r ≤ 1`, `r - t ≤ TV`, and
  recall `r ≤ rMax π TV χ` at selected fraction `χ`.

**Curve level (an abstract FPR-vs-recall curve `t` or recall-vs-fraction curve `R`).** The
theorems take the feasibility constraint (`0 ≤ t`, `r - δ ≤ t r`, or `R ≤ rMax`) as a *hypothesis*:
* ROC-AUC `≤ 1/2 + δ - δ^2/2` and, for convex curves through `(r₀, r₀ - δ)`, `≥ (1 + δ)/2`;
* PR-AUC `≤ prAUCMax π δ` for all feasible curves; PR-AUC `≥ π/(1 - (1 - π) δ)` for convex curves
  with `t 0 = 0`, `t 1 ≤ 1`, `t ≥ 0` and `t r₀ = r₀ - δ`;
* EF `≤ efMax` at an operating point; population BEDROC `≤ bedrocMax` for `R ≤ rMax`;
* "attained" at curve level means attained by the explicit abstract curve (`tMin`, `tLin`,
  `rMax`), not by a proved pair of distributions.

The link from a *whole* ROC curve of a score on finite `p`, `q` to these curve hypotheses, and the
realisation of `tMin`, `tLin` and `rMax` by distributions, are **not formalized** here.
The BEDROC normalisers `boltzPerf`, `boltzMin` are shown equal to the Boltzmann recall of the
perfect and worst rankings (`boltzRecall_rPerf_eq`, `boltzRecall_rWorst_eq`).
-/

open scoped BigOperators
open MeasureTheory intervalIntegral Filter Topology

namespace Solved.Stats.Ranking

/-! ### Part 1: Discrete Mann–Whitney ROC-AUC ceiling -/

/-- Pairwise Mann–Whitney kernel with `1/2` credit for ties. -/
noncomputable def mwKernel (a b : ℝ) : ℝ :=
  if b < a then 1 else if b = a then 1 / 2 else 0

lemma mwKernel_nonneg (a b : ℝ) : 0 ≤ mwKernel a b := by
  unfold mwKernel; split_ifs <;> norm_num

lemma mwKernel_le_one (a b : ℝ) : mwKernel a b ≤ 1 := by
  unfold mwKernel; split_ifs <;> norm_num

lemma mwKernel_add_symm (a b : ℝ) : mwKernel a b + mwKernel b a = 1 := by
  unfold mwKernel
  rcases lt_trichotomy a b with h | rfl | h
  · have h1 : ¬ b < a := not_lt.mpr (le_of_lt h)
    have h2 : ¬ b = a := ne_of_gt h
    simp [h, h1, h2]
  · simp; norm_num
  · have h1 : ¬ a < b := not_lt.mpr (le_of_lt h)
    have h2 : ¬ a = b := ne_of_gt h
    simp [h, h1, h2]

/-- Discrete tie-averaged Mann–Whitney ROC-AUC for distributions `p, q` and score `s`. -/
noncomputable def finAUC {α : Type*} [Fintype α] (p q s : α → ℝ) : ℝ :=
  ∑ x, ∑ y, p x * q y * mwKernel (s x) (s y)

/-- **Theorem 1a (Discrete ROC-AUC ceiling)**: For any finite probability distributions
`p, q` and any scoring function `s : α → ℝ`,
`finAUC p q s ≤ 1 / 2 + TV(p, q) - TV(p, q)^2 / 2`. -/
theorem finAUC_le_tv_ceiling {α : Type*} [Fintype α] {p q : α → ℝ} (s : α → ℝ)
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1) :
    finAUC p q s ≤ 1 / 2 + finTV p q - (finTV p q) ^ 2 / 2 := by
  set δ := finTV p q
  let m : α → ℝ := fun x => min (p x) (q x)
  let a : α → ℝ := fun x => p x - m x
  let b : α → ℝ := fun x => q x - m x
  have hm0 : ∀ x, 0 ≤ m x := fun x => le_min (hp0 x) (hq0 x)
  have ha0 : ∀ x, 0 ≤ a x := fun x => sub_nonneg.mpr (min_le_left _ _)
  have hb0 : ∀ x, 0 ≤ b x := fun x => sub_nonneg.mpr (min_le_right _ _)
  have hm_sum : ∑ x, m x = 1 - δ := by
    have := finTV_eq_one_sub_sum_min hp hq; linarith
  have ha_sum : ∑ x, a x = δ := by
    dsimp [a]; rw [Finset.sum_sub_distrib, hp, hm_sum]; ring
  have hb_sum : ∑ x, b x = δ := by
    dsimp [b]; rw [Finset.sum_sub_distrib, hq, hm_sum]; ring
  -- Expand p x * q y = (m x + a x) * (m y + b y) into four double sums.
  have hexpand : finAUC p q s =
      (∑ x, ∑ y, m x * m y * mwKernel (s x) (s y))
      + (∑ x, ∑ y, m x * b y * mwKernel (s x) (s y))
      + (∑ x, ∑ y, a x * m y * mwKernel (s x) (s y))
      + (∑ x, ∑ y, a x * b y * mwKernel (s x) (s y)) := by
    unfold finAUC
    simp only [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
    have hpx : p x = m x + a x := by dsimp [a]; ring
    have hqy : q y = m y + b y := by dsimp [b]; ring
    rw [hpx, hqy]; ring
  -- Term 1: by symmetry K(x, y) + K(y, x) = 1, equals (1/2) * (∑ m)^2.
  have h1 : ∑ x, ∑ y, m x * m y * mwKernel (s x) (s y) = (1 / 2) * (1 - δ) ^ 2 := by
    set S1 := ∑ x, ∑ y, m x * m y * mwKernel (s x) (s y)
    have hswap : S1 = ∑ x, ∑ y, m x * m y * mwKernel (s y) (s x) := by
      dsimp only [S1]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => by ring
    have hdouble : S1 + S1 = (1 - δ) ^ 2 := by
      calc
        S1 + S1 = (∑ x, ∑ y, m x * m y * mwKernel (s x) (s y))
                + (∑ x, ∑ y, m x * m y * mwKernel (s y) (s x)) := by nth_rw 2 [hswap]
        _ = ∑ x, ∑ y, m x * m y * (mwKernel (s x) (s y) + mwKernel (s y) (s x)) := by
              simp only [← Finset.sum_add_distrib]
              refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => by ring
        _ = ∑ x, ∑ y, m x * m y := by
              refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => by
                rw [mwKernel_add_symm, mul_one]
        _ = (∑ x, m x) * (∑ y, m y) := by
              simp_rw [← Finset.mul_sum, ← Finset.sum_mul]
        _ = (1 - δ) ^ 2 := by rw [hm_sum, sq]
    linarith
  -- Terms 2, 3, 4: bounded by replacing mwKernel with 1.
  have hbound : ∀ (u v : α → ℝ), (∀ x, 0 ≤ u x) → (∀ y, 0 ≤ v y) →
      ∑ x, ∑ y, u x * v y * mwKernel (s x) (s y) ≤ (∑ x, u x) * (∑ y, v y) := by
    intro u v hu hv
    calc
      ∑ x, ∑ y, u x * v y * mwKernel (s x) (s y)
          ≤ ∑ x, ∑ y, u x * v y * 1 := by
            refine Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun y _ => ?_
            exact mul_le_mul_of_nonneg_left (mwKernel_le_one _ _) (mul_nonneg (hu x) (hv y))
      _ = (∑ x, u x) * (∑ y, v y) := by
            simp_rw [mul_one, ← Finset.mul_sum, ← Finset.sum_mul]
  have h2 : ∑ x, ∑ y, m x * b y * mwKernel (s x) (s y) ≤ (1 - δ) * δ := by
    simpa [hm_sum, hb_sum] using hbound m b hm0 hb0
  have h3 : ∑ x, ∑ y, a x * m y * mwKernel (s x) (s y) ≤ δ * (1 - δ) := by
    simpa [ha_sum, hm_sum] using hbound a m ha0 hm0
  have h4 : ∑ x, ∑ y, a x * b y * mwKernel (s x) (s y) ≤ δ * δ := by
    simpa [ha_sum, hb_sum] using hbound a b ha0 hb0
  linarith

/-- **Theorem 1b (Attainment on `Fin 3`)**: For every `δ ∈ [0, 1]`, the three-point
distributions `P = (0, 1 - δ, δ)` and `Q = (δ, 1 - δ, 0)` with score `0 < 1 < 2` have
`TV(P, Q) = δ` and attain `finAUC P Q s = 1 / 2 + δ - δ^2 / 2`. -/
theorem finAUC_ceiling_attained {δ : ℝ} (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1) :
    let p : Fin 3 → ℝ := ![0, 1 - δ, δ]
    let q : Fin 3 → ℝ := ![δ, 1 - δ, 0]
    let s : Fin 3 → ℝ := ![0, 1, 2]
    (∀ i, 0 ≤ p i) ∧ (∀ i, 0 ≤ q i) ∧ (∑ i, p i = 1) ∧ (∑ i, q i = 1) ∧
    finTV p q = δ ∧ finAUC p q s = 1 / 2 + δ - δ ^ 2 / 2 := by
  intro p q s
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_⟩
  · intro i; fin_cases i <;> simp [p] <;> linarith
  · intro i; fin_cases i <;> simp [q] <;> linarith
  · simp [p, Fin.sum_univ_three]
  · simp [q, Fin.sum_univ_three]
  · unfold finTV
    simp [p, q, Fin.sum_univ_three, abs_of_nonneg hδ0]
    ring
  · unfold finAUC mwKernel
    simp [p, q, s, Fin.sum_univ_three]
    ring

/-! ### Part 2: Continuous ROC-curve envelope (two-sided bounds) -/

/-- Extremal minimum-FPR curve `t_min(r) = max(0, r - δ)` under `TV ≤ δ`. -/
def tMin (δ r : ℝ) : ℝ := max 0 (r - δ)

/-- Linear FPR curve `t_lin(r) = (1 - δ) r`, attaining the ROC-AUC and PR-AUC lower bounds. -/
def tLin (δ r : ℝ) : ℝ := (1 - δ) * r

/-- Area under the ROC curve parameterized by FPR-as-a-function-of-recall `t : [0, 1] → [0, 1]`. -/
noncomputable def rocAUC (t : ℝ → ℝ) : ℝ :=
  ∫ r in (0 : ℝ)..1, (1 - t r)

/-- Exact ROC-AUC of the extremal curve `tMin δ` equals `1 / 2 + δ - δ^2 / 2`. -/
theorem rocAUC_tMin {δ : ℝ} (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1) :
    rocAUC (tMin δ) = 1 / 2 + δ - δ ^ 2 / 2 := by
  unfold rocAUC
  have hcont : Continuous (fun r : ℝ => 1 - tMin δ r) :=
    continuous_const.sub (continuous_const.max (continuous_id.sub continuous_const))
  have hsplit := (intervalIntegral.integral_add_adjacent_intervals
    (hcont.intervalIntegrable (μ := volume) 0 δ)
    (hcont.intervalIntegrable (μ := volume) δ 1)).symm
  rw [hsplit]
  have hleft : ∫ r in (0 : ℝ)..δ, (1 - tMin δ r) = ∫ _ in (0 : ℝ)..δ, (1 : ℝ) := by
    refine intervalIntegral.integral_congr fun r hr => ?_
    rw [Set.uIcc_of_le hδ0] at hr
    unfold tMin
    rw [max_eq_left (by linarith [hr.2])]
    ring
  have hright : ∫ r in δ..1, (1 - tMin δ r) = ∫ r in δ..1, (1 + δ - r) := by
    refine intervalIntegral.integral_congr fun r hr => ?_
    rw [Set.uIcc_of_le hδ1] at hr
    unfold tMin
    rw [max_eq_right (by linarith [hr.1])]
    ring
  rw [hleft, hright]
  have hl : ∫ _ in (0 : ℝ)..δ, (1 : ℝ) = δ := by simp
  have hr : ∫ r in δ..1, (1 + δ - r) = (1 + δ) * (1 - δ) - (1 ^ 2 - δ ^ 2) / 2 := by
    have hderiv : ∀ x ∈ Set.uIcc δ (1 : ℝ),
        HasDerivAt (fun t : ℝ => (1 + δ) * t - t ^ 2 / 2) (1 + δ - x) x := by
      intro x _
      have d1 : HasDerivAt (fun t : ℝ => (1 + δ) * t) (1 + δ) x := by
        simpa using (hasDerivAt_id' x).const_mul (1 + δ)
      have d2 : HasDerivAt (fun t : ℝ => t ^ 2 / 2) x x := by
        have := ((hasDerivAt_id' x).fun_pow 2).div_const 2
        convert this using 1; ring
      exact d1.fun_sub d2
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv
      ((continuous_const.sub continuous_id).intervalIntegrable δ 1)]
    ring
  rw [hl, hr]
  ring

/-- **Theorem 2a (Continuous ROC-AUC upper bound)**: Any integrable FPR curve `t` with
`0 ≤ t r` and `r - δ ≤ t r` on `[0, 1]` satisfies `rocAUC t ≤ 1 / 2 + δ - δ^2 / 2`. -/
theorem rocAUC_le_ceiling {δ : ℝ} {t : ℝ → ℝ} (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1)
    (ht_int : IntervalIntegrable t volume 0 1)
    (ht0 : ∀ r ∈ Set.Icc (0 : ℝ) 1, 0 ≤ t r)
    (ht_tv : ∀ r ∈ Set.Icc (0 : ℝ) 1, r - δ ≤ t r) :
    rocAUC t ≤ 1 / 2 + δ - δ ^ 2 / 2 := by
  rw [← rocAUC_tMin hδ0 hδ1]
  unfold rocAUC
  have hcont : Continuous (fun r : ℝ => 1 - tMin δ r) :=
    continuous_const.sub (continuous_const.max (continuous_id.sub continuous_const))
  refine intervalIntegral.integral_mono_on (by norm_num : (0 : ℝ) ≤ 1)
    (intervalIntegrable_const.sub ht_int) (hcont.intervalIntegrable 0 1) fun r hr => ?_
  have hle : tMin δ r ≤ t r := max_le (ht0 r hr) (ht_tv r hr)
  linarith

/-- Helper: convex upper bound on `t` from `t(0) = 0`, `t(r₀) = r₀ - δ`, `t(1) ≤ 1`. -/
lemma convex_fpr_le_chord {δ r₀ : ℝ} {t : ℝ → ℝ}
    (hconv : ConvexOn ℝ (Set.Icc (0 : ℝ) 1) t)
    (ht0 : t 0 = 0) (ht1 : t 1 ≤ 1)
    (hr₀0 : 0 < r₀) (hr₀1 : r₀ ≤ 1) (htr₀ : t r₀ = r₀ - δ) :
    (∀ r ∈ Set.Icc (0 : ℝ) r₀, t r ≤ ((r₀ - δ) / r₀) * r) ∧
    (r₀ < 1 → ∀ r ∈ Set.Icc r₀ 1,
      t r ≤ (r₀ - δ) + ((1 - r₀ + δ) / (1 - r₀)) * (r - r₀)) := by
  constructor
  · intro r hr
    have hmem0 : (0 : ℝ) ∈ Set.Icc (0 : ℝ) 1 := by constructor <;> norm_num
    have hmemr0 : r₀ ∈ Set.Icc (0 : ℝ) 1 := ⟨le_of_lt hr₀0, hr₀1⟩
    set w := r / r₀
    have hw0 : 0 ≤ w := div_nonneg hr.1 (le_of_lt hr₀0)
    have hw1 : w ≤ 1 := (div_le_one hr₀0).mpr hr.2
    have hw_eq : w * r₀ = r := by dsimp only [w]; field_simp
    have hc := hconv.2 hmem0 hmemr0 (show (0 : ℝ) ≤ 1 - w by linarith) hw0 (show (1 - w) + w = 1 by ring)
    simp only [smul_eq_mul, ht0, htr₀, mul_zero, zero_add, hw_eq] at hc
    calc
      t r ≤ w * (r₀ - δ) := hc
      _ = ((r₀ - δ) / r₀) * r := by dsimp only [w]; ring
  · intro hr₀_lt r hr
    have h1mr0 : 0 < 1 - r₀ := sub_pos.mpr hr₀_lt
    have hmemr0 : r₀ ∈ Set.Icc (0 : ℝ) 1 := ⟨le_of_lt hr₀0, hr₀1⟩
    have hmem1 : (1 : ℝ) ∈ Set.Icc (0 : ℝ) 1 := by constructor <;> norm_num
    set w := (r - r₀) / (1 - r₀)
    have hw0 : 0 ≤ w := div_nonneg (sub_nonneg.mpr hr.1) (le_of_lt h1mr0)
    have hw1 : w ≤ 1 := (div_le_one h1mr0).mpr (by linarith [hr.2])
    have hcomb : (1 - w) * r₀ + w * 1 = r := by
      dsimp only [w]; field_simp; ring
    have hc := hconv.2 hmemr0 hmem1 (show (0 : ℝ) ≤ 1 - w by linarith) hw0 (show (1 - w) + w = 1 by ring)
    simp only [smul_eq_mul, hcomb, htr₀] at hc
    have hstep : (1 - w) * (r₀ - δ) + w * t 1 ≤ (1 - w) * (r₀ - δ) + w * 1 := by
      nlinarith
    have hrhs : (1 - w) * (r₀ - δ) + w * 1 = (r₀ - δ) + ((1 - r₀ + δ) / (1 - r₀)) * (r - r₀) := by
      dsimp only [w]; field_simp; ring
    linarith

/-- **Theorem 2b (ROC-AUC lower bound on convex optimal ROC curves)**: Any convex FPR curve
`t` on `[0, 1]` with `t 0 = 0`, `t 1 ≤ 1`, achieving `r₀ - t(r₀) = δ` at some `r₀ ∈ [δ, 1]`
satisfies `(1 + δ) / 2 ≤ rocAUC t`, with equality attained by `tLin δ`. -/
theorem rocAUC_ge_lower {δ r₀ : ℝ} {t : ℝ → ℝ}
    (hδ0 : 0 < δ) (hconv : ConvexOn ℝ (Set.Icc (0 : ℝ) 1) t)
    (ht_int : IntervalIntegrable t volume 0 1)
    (ht0 : t 0 = 0) (ht1 : t 1 ≤ 1)
    (hr₀_ge : δ ≤ r₀) (hr₀_le : r₀ ≤ 1) (htr₀ : t r₀ = r₀ - δ) :
    (1 + δ) / 2 ≤ rocAUC t := by
  have hr₀_pos : 0 < r₀ := lt_of_lt_of_le hδ0 hr₀_ge
  have hchord := convex_fpr_le_chord hconv ht0 ht1 hr₀_pos hr₀_le htr₀
  unfold rocAUC
  have hint1 : IntervalIntegrable (fun _ : ℝ => (1 : ℝ)) volume 0 1 := intervalIntegrable_const
  rw [intervalIntegral.integral_sub hint1 ht_int]
  have hone : ∫ _ in (0 : ℝ)..1, (1 : ℝ) = 1 := by simp
  rw [hone]
  -- Sufficient to show ∫₀¹ t(r) dr ≤ (1 - δ) / 2
  suffices h : ∫ r in (0 : ℝ)..1, t r ≤ (1 - δ) / 2 by linarith
  rcases eq_or_lt_of_le hr₀_le with rfl | hr₀_lt
  · have hlin : ∫ r in (0 : ℝ)..1, ((1 - δ) / 1) * r = (1 - δ) / 2 := by
      have hd : ∀ x ∈ Set.uIcc (0 : ℝ) 1,
          HasDerivAt (fun u : ℝ => (1 - δ) * u ^ 2 / 2) (((1 - δ) / 1) * x) x := by
        intro x _
        have := (((hasDerivAt_id' x).fun_pow 2).const_mul (1 - δ)).div_const 2
        convert this using 1; ring
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
        ((continuous_const.mul continuous_id).intervalIntegrable 0 1)]
      ring
    rw [← hlin]
    exact intervalIntegral.integral_mono_on (by norm_num) ht_int
      ((continuous_const.mul continuous_id).intervalIntegrable 0 1) hchord.1
  · have ht_intL : IntervalIntegrable t volume 0 r₀ :=
      ht_int.mono_set (Set.uIcc_subset_uIcc (Set.left_mem_uIcc)
        (by rw [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)]; exact ⟨le_of_lt hr₀_pos, hr₀_le⟩))
    have ht_intR : IntervalIntegrable t volume r₀ 1 :=
      ht_int.mono_set (Set.uIcc_subset_uIcc
        (by rw [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)]; exact ⟨le_of_lt hr₀_pos, hr₀_le⟩)
        (Set.right_mem_uIcc))
    rw [← intervalIntegral.integral_add_adjacent_intervals ht_intL ht_intR]
    have hL : ∫ r in (0 : ℝ)..r₀, t r ≤ ((r₀ - δ) / 2) * r₀ := by
      have hval : ∫ r in (0 : ℝ)..r₀, ((r₀ - δ) / r₀) * r = ((r₀ - δ) / 2) * r₀ := by
        have hd : ∀ x ∈ Set.uIcc (0 : ℝ) r₀,
            HasDerivAt (fun u : ℝ => ((r₀ - δ) / r₀) * (u ^ 2 / 2)) (((r₀ - δ) / r₀) * x) x := by
          intro x _
          have := (((hasDerivAt_id' x).fun_pow 2).div_const 2).const_mul ((r₀ - δ) / r₀)
          convert this using 1; ring
        rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
          ((continuous_const.mul continuous_id).intervalIntegrable 0 r₀)]
        field_simp; ring
      rw [← hval]
      exact intervalIntegral.integral_mono_on (le_of_lt hr₀_pos) ht_intL
        ((continuous_const.mul continuous_id).intervalIntegrable 0 r₀) hchord.1
    have hR : ∫ r in r₀..1, t r ≤ (1 - r₀) * (1 + r₀ - δ) / 2 := by
      let fR : ℝ → ℝ := fun r => (r₀ - δ) + ((1 - r₀ + δ) / (1 - r₀)) * (r - r₀)
      have hval : ∫ r in r₀..1, fR r = (1 - r₀) * (1 + r₀ - δ) / 2 := by
        have h1mr0 : 1 - r₀ ≠ 0 := ne_of_gt (sub_pos.mpr hr₀_lt)
        have hd : ∀ x ∈ Set.uIcc r₀ (1 : ℝ),
            HasDerivAt (fun u : ℝ => (r₀ - δ) * u + ((1 - r₀ + δ) / (1 - r₀)) * ((u - r₀) ^ 2 / 2))
              (fR x) x := by
          intro x _
          have d1 : HasDerivAt (fun u : ℝ => (r₀ - δ) * u) (r₀ - δ) x := by
            simpa using (hasDerivAt_id' x).const_mul (r₀ - δ)
          have d2 : HasDerivAt (fun u : ℝ => ((1 - r₀ + δ) / (1 - r₀)) * ((u - r₀) ^ 2 / 2))
              (((1 - r₀ + δ) / (1 - r₀)) * (x - r₀)) x := by
            have := ((((hasDerivAt_id' x).sub_const r₀).fun_pow 2).div_const 2).const_mul
              ((1 - r₀ + δ) / (1 - r₀))
            convert this using 1; ring
          exact d1.fun_add d2
        have hcontR : Continuous fR :=
          continuous_const.add (continuous_const.mul (continuous_id.sub continuous_const))
        rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd (hcontR.intervalIntegrable r₀ 1)]
        field_simp [h1mr0]
        ring
      have hcontR : Continuous fR :=
        continuous_const.add (continuous_const.mul (continuous_id.sub continuous_const))
      rw [← hval]
      exact intervalIntegral.integral_mono_on (le_of_lt hr₀_lt) ht_intR
        (hcontR.intervalIntegrable r₀ 1) (hchord.2 hr₀_lt)
    linarith

theorem rocAUC_tLin (δ : ℝ) : rocAUC (tLin δ) = (1 + δ) / 2 := by
  unfold rocAUC tLin
  have hd : ∀ x ∈ Set.uIcc (0 : ℝ) 1,
      HasDerivAt (fun u : ℝ => u - (1 - δ) * (u ^ 2 / 2)) (1 - (1 - δ) * x) x := by
    intro x _
    have d2 : HasDerivAt (fun u : ℝ => (1 - δ) * (u ^ 2 / 2)) ((1 - δ) * x) x := by
      have := (((hasDerivAt_id' x).fun_pow 2).div_const 2).const_mul (1 - δ)
      convert this using 1; ring
    exact (hasDerivAt_id' x).fun_sub d2
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd
    ((continuous_const.sub (continuous_const.mul continuous_id)).intervalIntegrable 0 1)]
  ring

/-! ### Part 3: Two-Sided PR-AUC (AUPRC) Envelope Given `(π, δ)` -/

/-- Pointwise precision as a function of recall `r` for prevalence `π` and FPR curve `t`. -/
noncomputable def prec (π : ℝ) (t : ℝ → ℝ) (r : ℝ) : ℝ :=
  (π * r) / (π * r + (1 - π) * t r)

/-- Area under the Precision-Recall curve `PR-AUC(π, t) = ∫₀¹ prec(π, t, r) dr`. -/
noncomputable def prAUC (π : ℝ) (t : ℝ → ℝ) : ℝ :=
  ∫ r in (0 : ℝ)..1, prec π t r

/-- Closed-form upper envelope for `PR-AUC` at prevalence `π` and TV distance `δ`. -/
noncomputable def prAUCMax (π δ : ℝ) : ℝ :=
  δ + π * (1 - δ) + π * (1 - π) * δ * Real.log ((1 - (1 - π) * δ) / (π * δ))

/-- Closed-form lower envelope for optimal `PR-AUC` at prevalence `π` and TV distance `δ`. -/
noncomputable def prAUCMin (π δ : ℝ) : ℝ :=
  π / (1 - (1 - π) * δ)

/-- Exact PR-AUC of the extremal curve `tMin δ` equals `prAUCMax π δ`. -/
theorem prAUC_tMin {π δ : ℝ} (hπ0 : 0 < π) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1) :
    prAUC π (tMin δ) = prAUCMax π δ := by
  unfold prAUC prAUCMax
  have ha_pos : 0 < π * δ := mul_pos hπ0 hδ0
  have hden_pos : ∀ r ∈ Set.Icc δ (1 : ℝ), 0 < r - (1 - π) * δ := fun r hr => by
    have : (1 - π) * δ = δ - π * δ := by ring
    linarith [hr.1]
  have hleft_int : IntervalIntegrable (prec π (tMin δ)) volume 0 δ := by
    have hae : Set.EqOn (prec π (tMin δ)) (fun _ => (1 : ℝ)) (Set.Ioc 0 δ) := by
      intro r hr
      unfold prec tMin
      rw [max_eq_left (by linarith [hr.2])]
      have hpr : π * r ≠ 0 := ne_of_gt (mul_pos hπ0 hr.1)
      field_simp [hpr]; ring
    exact intervalIntegrable_const.congr_ae
      ((ae_restrict_iff' measurableSet_Ioc).mpr (Filter.Eventually.of_forall fun r hr => by
        rw [min_eq_left (le_of_lt hδ0), max_eq_right (le_of_lt hδ0)] at hr
        exact (hae hr).symm))
  have hright_eq : Set.EqOn (prec π (tMin δ))
      (fun r => π + (π * (1 - π) * δ) / (r - (1 - π) * δ)) (Set.uIcc δ 1) := by
    intro r hr
    rw [Set.uIcc_of_le hδ1] at hr
    unfold prec tMin
    rw [max_eq_right (by linarith [hr.1])]
    have hd : r - (1 - π) * δ ≠ 0 := ne_of_gt (hden_pos r hr)
    have hden_eq : π * r + (1 - π) * (r - δ) = r - (1 - π) * δ := by ring
    rw [hden_eq]
    field_simp [hd]
    ring
  have hcontR : ContinuousOn (fun r => π + (π * (1 - π) * δ) / (r - (1 - π) * δ)) (Set.uIcc δ 1) := by
    refine continuousOn_const.add (continuousOn_const.div (continuousOn_id.sub continuousOn_const) ?_)
    intro r hr
    rw [Set.uIcc_of_le hδ1] at hr
    exact ne_of_gt (hden_pos r hr)
  have hright_int : IntervalIntegrable (prec π (tMin δ)) volume δ 1 :=
    (hcontR.intervalIntegrable).congr (hright_eq.symm.mono Set.uIoc_subset_uIcc)
  rw [← intervalIntegral.integral_add_adjacent_intervals hleft_int hright_int]
  -- Left integral = δ
  have hl : ∫ r in (0 : ℝ)..δ, prec π (tMin δ) r = δ := by
    have hcongr : ∫ r in (0 : ℝ)..δ, prec π (tMin δ) r = ∫ _ in (0 : ℝ)..δ, (1 : ℝ) := by
      refine intervalIntegral.integral_congr_ae ?_
      rw [ae_iff]
      have hsub : {x : ℝ | ¬(x ∈ Set.uIoc 0 δ → prec π (tMin δ) x = 1)} ⊆ ∅ := by
        intro r hr
        rw [Set.mem_ofPred_eq, not_imp] at hr
        obtain ⟨hr_mem, hne⟩ := hr
        rw [Set.uIoc_of_le (le_of_lt hδ0)] at hr_mem
        apply hne
        unfold prec tMin
        rw [max_eq_left (by linarith [hr_mem.2])]
        have hpr : π * r ≠ 0 := ne_of_gt (mul_pos hπ0 hr_mem.1)
        field_simp [hpr]; ring
      exact measure_mono_null hsub measure_empty
    rw [hcongr]; simp
  -- Right integral via FTC
  have hr : ∫ r in δ..1, prec π (tMin δ) r
      = π * (1 - δ) + π * (1 - π) * δ * Real.log ((1 - (1 - π) * δ) / (π * δ)) := by
    rw [intervalIntegral.integral_congr hright_eq]
    let F : ℝ → ℝ := fun r => π * r + π * (1 - π) * δ * Real.log (r - (1 - π) * δ)
    have hderiv : ∀ x ∈ Set.uIcc δ (1 : ℝ),
        HasDerivAt F (π + (π * (1 - π) * δ) / (x - (1 - π) * δ)) x := by
      intro x hx
      rw [Set.uIcc_of_le hδ1] at hx
      have hdpos := hden_pos x hx
      have d1 : HasDerivAt (fun r : ℝ => π * r) π x := by
        simpa using (hasDerivAt_id' x).const_mul π
      have dlog : HasDerivAt (fun r : ℝ => Real.log (r - (1 - π) * δ)) (1 / (x - (1 - π) * δ)) x := by
        exact ((hasDerivAt_id' x).sub_const ((1 - π) * δ)).log (ne_of_gt hdpos)
      have d2 : HasDerivAt (fun r : ℝ => π * (1 - π) * δ * Real.log (r - (1 - π) * δ))
          ((π * (1 - π) * δ) / (x - (1 - π) * δ)) x := by
        have := dlog.const_mul (π * (1 - π) * δ)
        convert this using 1; ring
      exact d1.fun_add d2
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hcontR.intervalIntegrable]
    dsimp only [F]
    have hnum_pos : 0 < 1 - (1 - π) * δ := hden_pos 1 ⟨hδ1, le_refl 1⟩
    have hsub_eq : δ - (1 - π) * δ = π * δ := by ring
    rw [hsub_eq, Real.log_div (ne_of_gt hnum_pos) (ne_of_gt ha_pos)]
    ring
  rw [hl, hr]
  ring

/-- **Theorem 3a (PR-AUC upper bound)**: For any prevalence `π ∈ (0, 1)`, overlap
`δ ∈ (0, 1]`, and any FPR curve `t` with `0 ≤ t r` and `r - δ ≤ t r` on `[0, 1]` whose precision
is integrable on `[0, 1]`, `PR-AUC(π, t) ≤ prAUCMax π δ`. -/
theorem prAUC_le_max {π δ : ℝ} {t : ℝ → ℝ}
    (hπ0 : 0 < π) (hπ1 : π < 1) (hδ0 : 0 < δ) (hδ1 : δ ≤ 1)
    (hprec_int : IntervalIntegrable (prec π t) volume 0 1)
    (ht0 : ∀ r ∈ Set.Icc (0 : ℝ) 1, 0 ≤ t r)
    (ht_tv : ∀ r ∈ Set.Icc (0 : ℝ) 1, r - δ ≤ t r) :
    prAUC π t ≤ prAUCMax π δ := by
  rw [← prAUC_tMin hπ0 hδ0 hδ1]
  unfold prAUC
  -- Integrability of prec π (tMin δ) on [0, 1]
  have hmin_int : IntervalIntegrable (prec π (tMin δ)) volume 0 1 := by
    have h1 : IntervalIntegrable (prec π (tMin δ)) volume 0 δ := by
      have hae : Set.EqOn (prec π (tMin δ)) (fun _ => (1 : ℝ)) (Set.Ioc 0 δ) := by
        intro r hr
        unfold prec tMin
        rw [max_eq_left (by linarith [hr.2])]
        have hpr : π * r ≠ 0 := ne_of_gt (mul_pos hπ0 hr.1)
        field_simp [hpr]; ring
      exact intervalIntegrable_const.congr_ae
        ((ae_restrict_iff' measurableSet_Ioc).mpr (Filter.Eventually.of_forall fun r hr => by
          rw [min_eq_left (le_of_lt hδ0), max_eq_right (le_of_lt hδ0)] at hr
          exact (hae hr).symm))
    have h2 : IntervalIntegrable (prec π (tMin δ)) volume δ 1 := by
      have hden_pos : ∀ r ∈ Set.Icc δ (1 : ℝ), 0 < r - (1 - π) * δ := fun r hr => by
        have : (1 - π) * δ = δ - π * δ := by ring
        linarith [hr.1, mul_pos hπ0 hδ0]
      have hcont : ContinuousOn (fun r => (π * r) / (r - (1 - π) * δ)) (Set.uIcc δ 1) := by
        refine (continuousOn_const.mul continuousOn_id).div
          (continuousOn_id.sub continuousOn_const) fun r hr => ?_
        rw [Set.uIcc_of_le hδ1] at hr
        exact ne_of_gt (hden_pos r hr)
      refine hcont.intervalIntegrable.congr fun r hr => ?_
      rw [Set.uIoc_of_le hδ1] at hr
      unfold prec tMin
      rw [max_eq_right (by linarith [hr.1])]
      congr 1; ring
    exact h1.trans h2
  refine intervalIntegral.integral_mono_on (by norm_num : (0 : ℝ) ≤ 1) hprec_int hmin_int fun r hr => ?_
  rcases eq_or_lt_of_le hr.1 with rfl | hr_pos
  · simp [prec]
  · unfold prec
    have hpr_pos : 0 < π * r := mul_pos hπ0 hr_pos
    have hmin_nn : 0 ≤ tMin δ r := le_max_left 0 _
    have hmin_le : tMin δ r ≤ t r := max_le (ht0 r hr) (ht_tv r hr)
    have hd1 : 0 < π * r + (1 - π) * tMin δ r := by nlinarith
    have hd_le : π * r + (1 - π) * tMin δ r ≤ π * r + (1 - π) * t r := by nlinarith
    exact div_le_div_of_nonneg_left (le_of_lt hpr_pos) hd1 hd_le

/-- **Key Lemma (Secant-integral bound)**: Every convex FPR curve `t` on `[0, 1]` with `t 0 = 0`,
`t 1 ≤ 1`, `0 ≤ t`, achieving `r₀ - t(r₀) = δ` at some `r₀ ∈ [δ, 1]`, satisfies
`∫₀¹ (t(r) / r) dr ≤ 1 - δ`. -/
theorem secant_integral_le {δ r₀ : ℝ} {t : ℝ → ℝ}
    (hδ0 : 0 < δ) (hconv : ConvexOn ℝ (Set.Icc (0 : ℝ) 1) t)
    (ht0 : t 0 = 0) (ht1 : t 1 ≤ 1)
    (ht_nn : ∀ r ∈ Set.Icc (0 : ℝ) 1, 0 ≤ t r)
    (hr₀_ge : δ ≤ r₀) (hr₀_le : r₀ ≤ 1) (htr₀ : t r₀ = r₀ - δ) :
    IntervalIntegrable (fun r => t r / r) volume 0 1 ∧
      ∫ r in (0 : ℝ)..1, (t r / r) ≤ 1 - δ := by
  have hr₀_pos : 0 < r₀ := lt_of_lt_of_le hδ0 hr₀_ge
  -- Secant slope r ↦ t(r) / r is monotone increasing on (0, 1], hence integrable on [0, 1].
  have hmono : MonotoneOn (fun r => t r / r) (Set.Ioc (0 : ℝ) 1) := by
    intro x hx y hy hxy
    have hx_pos : 0 < x := hx.1
    have hy_pos : 0 < y := hy.1
    have hmem0 : (0 : ℝ) ∈ Set.Icc (0 : ℝ) 1 := by constructor <;> norm_num
    have hmemy : y ∈ Set.Icc (0 : ℝ) 1 := ⟨le_of_lt hy_pos, hy.2⟩
    set w := x / y
    have hw0 : 0 ≤ w := div_nonneg (le_of_lt hx_pos) (le_of_lt hy_pos)
    have hw1 : w ≤ 1 := (div_le_one hy_pos).mpr hxy
    have hw_eq : w * y = x := by dsimp only [w]; field_simp
    have hc := hconv.2 hmem0 hmemy (show (0 : ℝ) ≤ 1 - w by linarith) hw0 (show (1 - w) + w = 1 by ring)
    simp only [smul_eq_mul, ht0, mul_zero, zero_add, hw_eq] at hc
    rw [div_le_div_iff₀ hx_pos hy_pos]
    have hmul : t x * y ≤ (w * t y) * y := mul_le_mul_of_nonneg_right hc (le_of_lt hy_pos)
    have hsimp : (w * t y) * y = t y * x := by dsimp only [w]; field_simp
    linarith
  have hint : IntervalIntegrable (fun r => t r / r) volume 0 1 := by
    have hmono0 : MonotoneOn (fun r => t r / r) (Set.uIcc (0 : ℝ) 1) := by
      rw [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)]
      intro x hx y hy hxy
      rcases eq_or_lt_of_le hx.1 with rfl | hx_pos
      · simp only [div_zero]
        rcases eq_or_lt_of_le hy.1 with rfl | hy_pos
        · simp
        · exact div_nonneg (ht_nn y hy) (le_of_lt hy_pos)
      · exact hmono ⟨hx_pos, hx.2⟩ ⟨lt_of_lt_of_le hx_pos hxy, hy.2⟩ hxy
    exact hmono0.intervalIntegrable
  refine ⟨hint, ?_⟩
  have hchord := convex_fpr_le_chord hconv ht0 ht1 hr₀_pos hr₀_le htr₀
  rcases eq_or_lt_of_le hr₀_le with rfl | hr₀_lt
  · have hle : ∀ r ∈ Set.Icc (0 : ℝ) 1, t r / r ≤ 1 - δ := by
      intro r hr
      rcases eq_or_lt_of_le hr.1 with rfl | hr_pos
      · simp only [div_zero]
        have : 0 ≤ t 1 := ht_nn 1 (by constructor <;> norm_num)
        linarith
      · have h1 := hchord.1 r hr
        rw [div_le_iff₀ hr_pos]
        linarith
    have hconst : ∫ _ in (0 : ℝ)..1, (1 - δ) = 1 - δ := by simp
    rw [← hconst]
    exact intervalIntegral.integral_mono_on (by norm_num) hint intervalIntegrable_const hle
  · have hintL : IntervalIntegrable (fun r => t r / r) volume 0 r₀ :=
      hint.mono_set (Set.uIcc_subset_uIcc Set.left_mem_uIcc
        (by rw [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)]; exact ⟨le_of_lt hr₀_pos, hr₀_le⟩))
    have hintR : IntervalIntegrable (fun r => t r / r) volume r₀ 1 :=
      hint.mono_set (Set.uIcc_subset_uIcc
        (by rw [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)]; exact ⟨le_of_lt hr₀_pos, hr₀_le⟩)
        Set.right_mem_uIcc)
    rw [← intervalIntegral.integral_add_adjacent_intervals hintL hintR]
    -- Left piece: ∫₀^{r₀} (t r / r) dr ≤ r₀ - δ
    have hL : ∫ r in (0 : ℝ)..r₀, (t r / r) ≤ r₀ - δ := by
      have hleL : ∀ r ∈ Set.Icc (0 : ℝ) r₀, t r / r ≤ (r₀ - δ) / r₀ := by
        intro r hr
        rcases eq_or_lt_of_le hr.1 with rfl | hr_pos
        · simp only [div_zero]
          have : 0 ≤ t r₀ := ht_nn r₀ ⟨le_of_lt hr₀_pos, hr₀_le⟩
          exact div_nonneg (by linarith) (le_of_lt hr₀_pos)
        · have h1 := hchord.1 r hr
          rw [div_le_iff₀ hr_pos]
          linarith
      have hvalL : ∫ _ in (0 : ℝ)..r₀, ((r₀ - δ) / r₀) = r₀ - δ := by
        rw [intervalIntegral.integral_const, sub_zero, smul_eq_mul, mul_div_cancel₀ _ (ne_of_gt hr₀_pos)]
      rw [← hvalL]
      exact intervalIntegral.integral_mono_on (le_of_lt hr₀_pos) hintL intervalIntegrable_const hleL
    -- Right piece: ∫_{r₀}^1 (t r / r) dr ≤ (1 - r₀) + δ + (δ / (1 - r₀)) * ln r₀
    have h1mr0 : 0 < 1 - r₀ := sub_pos.mpr hr₀_lt
    let gR : ℝ → ℝ := fun r => (1 + δ / (1 - r₀)) - (δ / (1 - r₀)) / r
    have hcontR : ContinuousOn gR (Set.uIcc r₀ 1) := by
      refine continuousOn_const.sub (continuousOn_const.div continuousOn_id fun r hr => ?_)
      rw [Set.uIcc_of_le (le_of_lt hr₀_lt)] at hr
      exact ne_of_gt (lt_of_lt_of_le hr₀_pos hr.1)
    have hR : ∫ r in r₀..1, (t r / r) ≤ (1 - r₀) + δ + (δ / (1 - r₀)) * Real.log r₀ := by
      have hleR : ∀ r ∈ Set.Icc r₀ 1, t r / r ≤ gR r := by
        intro r hr
        have hr_pos : 0 < r := lt_of_lt_of_le hr₀_pos hr.1
        have h1 := hchord.2 hr₀_lt r hr
        rw [div_le_iff₀ hr_pos]
        have heq : gR r * r = (r₀ - δ) + ((1 - r₀ + δ) / (1 - r₀)) * (r - r₀) := by
          dsimp only [gR]
          have hne1 : 1 - r₀ ≠ 0 := ne_of_gt h1mr0
          have hner : r ≠ 0 := ne_of_gt hr_pos
          field_simp [hne1, hner]; ring
        linarith
      have hvalR : ∫ r in r₀..1, gR r = (1 - r₀) + δ + (δ / (1 - r₀)) * Real.log r₀ := by
        let G : ℝ → ℝ := fun r => (1 + δ / (1 - r₀)) * r - (δ / (1 - r₀)) * Real.log r
        have hderiv : ∀ x ∈ Set.uIcc r₀ (1 : ℝ), HasDerivAt G (gR x) x := by
          intro x hx
          rw [Set.uIcc_of_le (le_of_lt hr₀_lt)] at hx
          have hx_pos : 0 < x := lt_of_lt_of_le hr₀_pos hx.1
          have d1 : HasDerivAt (fun r : ℝ => (1 + δ / (1 - r₀)) * r) (1 + δ / (1 - r₀)) x := by
            simpa using (hasDerivAt_id' x).const_mul (1 + δ / (1 - r₀))
          have d2 : HasDerivAt (fun r : ℝ => (δ / (1 - r₀)) * Real.log r)
              ((δ / (1 - r₀)) / x) x := by
            have := (Real.hasDerivAt_log (ne_of_gt hx_pos)).const_mul (δ / (1 - r₀))
            convert this using 1; ring
          exact d1.fun_sub d2
        rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv hcontR.intervalIntegrable]
        dsimp only [G]
        rw [Real.log_one]
        have hne1 : 1 - r₀ ≠ 0 := ne_of_gt h1mr0
        field_simp [hne1]; ring
      rw [← hvalR]
      exact intervalIntegral.integral_mono_on (le_of_lt hr₀_lt) hintR hcontR.intervalIntegrable hleR
    -- Use the elementary inequality log r₀ ≤ r₀ - 1 (i.e. -log r₀ ≥ 1 - r₀)
    have hlog_le : Real.log r₀ ≤ r₀ - 1 := Real.log_le_sub_one_of_pos hr₀_pos
    have hterm_le : (δ / (1 - r₀)) * Real.log r₀ ≤ -δ := by
      have h1 := mul_le_mul_of_nonneg_left hlog_le (div_nonneg (le_of_lt hδ0) (le_of_lt h1mr0))
      have hsimp : (δ / (1 - r₀)) * (r₀ - 1) = -δ := by
        have hne1 : 1 - r₀ ≠ 0 := ne_of_gt h1mr0
        field_simp [hne1]; ring
      linarith
    linarith

/-- **Theorem 3b (PR-AUC lower bound on convex optimal ROC curves)**: For every prevalence
`π ∈ (0, 1)`, overlap `δ ∈ (0, 1]`, and every convex FPR curve `t` on `[0, 1]` with `t 0 = 0`,
`t 1 ≤ 1`, `0 ≤ t`, achieving `r₀ - t(r₀) = δ` at some `r₀ ∈ [δ, 1]`,
`π / (1 - (1 - π) δ) ≤ PR-AUC(π, t)`. -/
theorem prAUC_ge_min {π δ r₀ : ℝ} {t : ℝ → ℝ}
    (hπ0 : 0 < π) (hπ1 : π < 1) (hδ0 : 0 < δ)
    (hconv : ConvexOn ℝ (Set.Icc (0 : ℝ) 1) t)
    (ht0 : t 0 = 0) (ht1 : t 1 ≤ 1)
    (ht_nn : ∀ r ∈ Set.Icc (0 : ℝ) 1, 0 ≤ t r)
    (hr₀_ge : δ ≤ r₀) (hr₀_le : r₀ ≤ 1) (htr₀ : t r₀ = r₀ - δ) :
    prAUCMin π δ ≤ prAUC π t := by
  have ⟨hs_int, hs_le⟩ := secant_integral_le hδ0 hconv ht0 ht1 ht_nn hr₀_ge hr₀_le htr₀
  set u₀ := ∫ r in (0 : ℝ)..1, (t r / r)
  have hu₀_nn : 0 ≤ u₀ :=
    intervalIntegral.integral_nonneg (by norm_num) fun r hr => by
      rcases eq_or_lt_of_le hr.1 with rfl | hr_pos
      · simp
      · exact div_nonneg (ht_nn r hr) (le_of_lt hr_pos)
  let ψ : ℝ → ℝ := fun u => π / (π + (1 - π) * u)
  -- Tangent-line algebraic identity (Jensen's inequality for ψ):
  -- ψ(u) ≥ ψ(u₀) - (π (1 - π) / (π + (1 - π) u₀)^2) * (u - u₀) for all u ≥ 0.
  have hD₀_pos : 0 < π + (1 - π) * u₀ := by nlinarith
  let L : ℝ → ℝ := fun r =>
    ψ u₀ - (π * (1 - π) / (π + (1 - π) * u₀) ^ 2) * (t r / r - u₀)
  have hL_int : IntervalIntegrable L volume 0 1 :=
    intervalIntegrable_const.sub ((hs_int.sub intervalIntegrable_const).const_mul _)
  -- Also prec π t is antitone on (0, 1], hence integrable on [0, 1].
  have hprec_int : IntervalIntegrable (prec π t) volume 0 1 := by
    have hanti : AntitoneOn (fun r => ψ (t r / r)) (Set.uIcc (0 : ℝ) 1) := by
      rw [Set.uIcc_of_le (by norm_num : (0 : ℝ) ≤ 1)]
      intro x hx y hy hxy
      have hsec_le : t x / x ≤ t y / y := by
        rcases eq_or_lt_of_le hx.1 with rfl | hx_pos
        · simp only [div_zero]
          rcases eq_or_lt_of_le hy.1 with rfl | hy_pos
          · simp
          · exact div_nonneg (ht_nn y hy) (le_of_lt hy_pos)
        · have hy_pos : 0 < y := lt_of_lt_of_le hx_pos hxy
          have hmem0 : (0 : ℝ) ∈ Set.Icc (0 : ℝ) 1 := by constructor <;> norm_num
          set w := x / y
          have hw0 : 0 ≤ w := div_nonneg (le_of_lt hx_pos) (le_of_lt hy_pos)
          have hw1 : w ≤ 1 := (div_le_one hy_pos).mpr hxy
          have hw_eq : w * y = x := by dsimp only [w]; field_simp
          have hc := hconv.2 hmem0 hy (show (0 : ℝ) ≤ 1 - w by linarith) hw0 (show (1 - w) + w = 1 by ring)
          simp only [smul_eq_mul, ht0, mul_zero, zero_add, hw_eq] at hc
          rw [div_le_div_iff₀ hx_pos hy_pos]
          have hmul : t x * y ≤ (w * t y) * y := mul_le_mul_of_nonneg_right hc (le_of_lt hy_pos)
          have hsimp : (w * t y) * y = t y * x := by dsimp only [w]; field_simp
          linarith
      have hux_nn : 0 ≤ t x / x := by
        rcases eq_or_lt_of_le hx.1 with rfl | hx_pos
        · simp
        · exact div_nonneg (ht_nn x hx) (le_of_lt hx_pos)
      have hDx : 0 < π + (1 - π) * (t x / x) := by nlinarith
      exact div_le_div_of_nonneg_left (le_of_lt hπ0) hDx (by nlinarith)
    have hae : Set.EqOn (fun r => ψ (t r / r)) (prec π t) (Set.Ioc 0 1) := by
      intro r hr
      unfold prec; dsimp only [ψ]
      have hrne : r ≠ 0 := ne_of_gt hr.1
      field_simp [hrne]
    exact hanti.intervalIntegrable.congr_ae
      ((ae_restrict_iff' measurableSet_Ioc).mpr (Filter.Eventually.of_forall fun r hr => by
        rw [min_eq_left (by norm_num : (0 : ℝ) ≤ 1), max_eq_right (by norm_num : (0 : ℝ) ≤ 1)] at hr
        exact hae hr))
  -- Pointwise tangent bound on (0, 1]
  have hpoint : ∀ r ∈ Set.Ioc (0 : ℝ) 1, L r ≤ prec π t r := by
    intro r hr
    have hr_pos : 0 < r := hr.1
    set u := t r / r
    have hu_nn : 0 ≤ u := div_nonneg (ht_nn r ⟨le_of_lt hr_pos, hr.2⟩) (le_of_lt hr_pos)
    have hDu_pos : 0 < π + (1 - π) * u := by nlinarith
    have hprec_eq : prec π t r = ψ u := by
      unfold prec; dsimp only [ψ, u]
      have hrne : r ≠ 0 := ne_of_gt hr_pos
      field_simp [hrne]
    rw [hprec_eq]
    dsimp only [L, ψ]
    change π / (π + (1 - π) * u₀) - π * (1 - π) / (π + (1 - π) * u₀) ^ 2 * (u - u₀) ≤
      π / (π + (1 - π) * u)
    have hdiff : π / (π + (1 - π) * u)
        - (π / (π + (1 - π) * u₀) - π * (1 - π) / (π + (1 - π) * u₀) ^ 2 * (u - u₀))
        = π * (1 - π) ^ 2 * (u - u₀) ^ 2
          / ((π + (1 - π) * u) * (π + (1 - π) * u₀) ^ 2) := by
      have h1 : π + (1 - π) * u ≠ 0 := ne_of_gt hDu_pos
      have h2 : π + (1 - π) * u₀ ≠ 0 := ne_of_gt hD₀_pos
      field_simp [h1, h2]; ring
    have hnn : 0 ≤ π * (1 - π) ^ 2 * (u - u₀) ^ 2
        / ((π + (1 - π) * u) * (π + (1 - π) * u₀) ^ 2) := by positivity
    linarith
  have hint_mono : ∫ r in (0 : ℝ)..1, L r ≤ prAUC π t := by
    unfold prAUC
    refine intervalIntegral.integral_mono_ae_restrict (by norm_num) hL_int hprec_int ?_
    rw [EventuallyLE, ← Measure.restrict_congr_set Ioc_ae_eq_Icc, ae_restrict_iff' measurableSet_Ioc]
    exact Filter.Eventually.of_forall hpoint
  have hint_L : ∫ r in (0 : ℝ)..1, L r = ψ u₀ := by
    dsimp only [L]
    rw [intervalIntegral.integral_sub intervalIntegrable_const
      ((hs_int.sub intervalIntegrable_const).const_mul _),
      intervalIntegral.integral_const_mul,
      intervalIntegral.integral_sub hs_int intervalIntegrable_const]
    simp [u₀]
  have hψ_mono : prAUCMin π δ ≤ ψ u₀ := by
    unfold prAUCMin; dsimp only [ψ]
    have hden_eq : 1 - (1 - π) * δ = π + (1 - π) * (1 - δ) := by ring
    rw [hden_eq]
    exact div_le_div_of_nonneg_left (le_of_lt hπ0) hD₀_pos (by nlinarith)
  linarith

/-- Exact PR-AUC of the linear curve `tLin δ` equals `prAUCMin π δ`. -/
theorem prAUC_tLin {π δ : ℝ} (hπ0 : 0 < π) (hπ1 : π < 1) (hδ1 : δ ≤ 1) :
    prAUC π (tLin δ) = prAUCMin π δ := by
  unfold prAUC prAUCMin
  have hcongr : ∫ r in (0 : ℝ)..1, prec π (tLin δ) r
      = ∫ _ in (0 : ℝ)..1, (π / (1 - (1 - π) * δ)) := by
    refine intervalIntegral.integral_congr_ae ?_
    rw [ae_iff]
    have hsub : {x : ℝ | ¬(x ∈ Set.uIoc 0 1 → prec π (tLin δ) x = π / (1 - (1 - π) * δ))} ⊆ ∅ := by
      intro r hr
      rw [Set.mem_ofPred_eq, not_imp] at hr
      obtain ⟨hr_mem, hne⟩ := hr
      rw [Set.uIoc_of_le (by norm_num : (0 : ℝ) ≤ 1)] at hr_mem
      apply hne
      unfold prec tLin
      have hrne : r ≠ 0 := ne_of_gt hr_mem.1
      have hden_pos : 0 < 1 - (1 - π) * δ := by nlinarith
      have hden_ne : 1 - (1 - π) * δ ≠ 0 := ne_of_gt hden_pos
      have hfac : π * r + (1 - π) * ((1 - δ) * r) = r * (1 - (1 - π) * δ) := by ring
      rw [hfac]
      field_simp [hrne, hden_ne]
    exact measure_mono_null hsub measure_empty
  rw [hcongr]; simp

/-! ### Part 4: Top-`χ` Enrichment Factor Ceiling -/

/-- Exact ceiling for Top-`χ` Enrichment Factor given prevalence `π` and TV overlap `δ`. -/
noncomputable def efMax (π δ χ : ℝ) : ℝ :=
  min (1 / χ) (min (1 / π) (1 + (1 - π) * δ / χ))

/-- **Theorem 4a (Enrichment Factor ceiling)**: Any operating point `(t, r)` with
`0 ≤ t`, `r ≤ 1`, `r - t ≤ δ`, and selected fraction `π r + (1 - π) t = χ` satisfies
`r / χ ≤ efMax π δ χ`. -/
theorem ef_le_max {π δ χ t r : ℝ} (hπ0 : 0 < π) (hπ1 : π < 1) (hχ0 : 0 < χ)
    (ht0 : 0 ≤ t) (hr1 : r ≤ 1) (htv : r - t ≤ δ)
    (hfrac : π * r + (1 - π) * t = χ) :
    r / χ ≤ efMax π δ χ := by
  unfold efMax
  refine le_min ?_ (le_min ?_ ?_)
  · exact div_le_div_of_nonneg_right hr1 (le_of_lt hχ0)
  · have hpr : π * r ≤ χ := by nlinarith
    rw [div_le_div_iff₀ hχ0 hπ0]; linarith
  · have hr_le : r ≤ χ + (1 - π) * δ := by nlinarith
    have hrhs : 1 + (1 - π) * δ / χ = (χ + (1 - π) * δ) / χ := by
      field_simp [ne_of_gt hχ0]
    rw [hrhs]
    exact div_le_div_of_nonneg_right hr_le (le_of_lt hχ0)

/-- **Theorem 4b (Attainment of `efMax` at a feasible operating point)**: the ceiling `efMax π δ χ`
is attained by an operating point `(t, r)` with `0 ≤ t ≤ 1`, `0 ≤ r ≤ 1`, `r - t ≤ δ` and
`π r + (1 - π) t = χ`. This point need not lie on the curve `tMin δ` (e.g. `r = 1` with
`χ > 1 - (1 - π) δ` gives `t > tMin δ 1`); only feasibility is proved. -/
theorem ef_max_attained {π δ χ : ℝ} (hπ0 : 0 < π) (hπ1 : π < 1)
    (hδ0 : 0 ≤ δ) (hχ0 : 0 < χ) (hχ1 : χ ≤ 1) :
    let r := min 1 (min (χ / π) (χ + (1 - π) * δ))
    let t := (χ - π * r) / (1 - π)
    0 ≤ t ∧ t ≤ 1 ∧ 0 ≤ r ∧ r ≤ 1 ∧ r - t ≤ δ ∧
      π * r + (1 - π) * t = χ ∧ r / χ = efMax π δ χ := by
  intro r t
  have h1mπ : 0 < 1 - π := sub_pos.mpr hπ1
  have hr1 : r ≤ 1 := min_le_left _ _
  have hr_χπ : r ≤ χ / π := le_trans (min_le_right _ _) (min_le_left _ _)
  have hr_tv : r ≤ χ + (1 - π) * δ := le_trans (min_le_right _ _) (min_le_right _ _)
  have hr0 : 0 ≤ r := le_min (by norm_num) (le_min (div_nonneg (le_of_lt hχ0) (le_of_lt hπ0))
    (by nlinarith))
  have hpr_le : π * r ≤ χ := by
    have := mul_le_mul_of_nonneg_left hr_χπ (le_of_lt hπ0)
    rwa [mul_div_cancel₀ _ (ne_of_gt hπ0)] at this
  have ht0 : 0 ≤ t := div_nonneg (sub_nonneg.mpr hpr_le) (le_of_lt h1mπ)
  have hfrac : π * r + (1 - π) * t = χ := by
    dsimp only [t]; rw [mul_div_cancel₀ _ (ne_of_gt h1mπ)]; ring
  have ht1 : t ≤ 1 := by
    -- t ≤ 1 ↔ χ - π r ≤ 1 - π ↔ χ - 1 + π ≤ π r
    dsimp only [t]
    rw [div_le_one h1mπ]
    -- Need χ - (1 - π) ≤ π * r. Check all three branches of min!
    have hb1 : χ - (1 - π) ≤ π * 1 := by linarith
    have hb2 : χ - (1 - π) ≤ π * (χ / π) := by
      rw [mul_div_cancel₀ _ (ne_of_gt hπ0)]; linarith
    have hb3 : χ - (1 - π) ≤ π * (χ + (1 - π) * δ) := by
      have hdiff : π * (χ + (1 - π) * δ) - (χ - (1 - π)) = (1 - π) * (1 - χ + π * δ) := by ring
      have hnn : 0 ≤ (1 - π) * (1 - χ + π * δ) :=
        mul_nonneg (le_of_lt h1mπ) (by nlinarith)
      linarith
    have hmin : min (π * 1) (min (π * (χ / π)) (π * (χ + (1 - π) * δ))) = π * r := by
      dsimp only [r]
      rw [mul_min_of_nonneg _ _ (le_of_lt hπ0), mul_min_of_nonneg _ _ (le_of_lt hπ0)]
    linarith [le_min hb1 (le_min hb2 hb3)]
  have hrt : r - t ≤ δ := by
    have : (1 - π) * (r - t) = r - χ := by linarith
    have : (1 - π) * (r - t) ≤ (1 - π) * δ := by linarith
    nlinarith
  have hef : r / χ = efMax π δ χ := by
    dsimp only [r, efMax]
    have hmin_div : ∀ a b : ℝ, min a b / χ = min (a / χ) (b / χ) := fun a b => by
      rw [div_eq_mul_inv, div_eq_mul_inv, div_eq_mul_inv,
        min_mul_of_nonneg _ _ (inv_nonneg.mpr (le_of_lt hχ0))]
    rw [hmin_div, hmin_div]
    congr 1
    congr 1
    · field_simp [ne_of_gt hπ0, ne_of_gt hχ0]
    · field_simp [ne_of_gt hχ0]
  exact ⟨ht0, ht1, hr0, hr1, hrt, hfrac, hef⟩

/-! ### Part 5: Population `BEDROC(α)` Ceiling and `α → 0⁺` Limit -/

/-- Extremal recall-vs-ranked-fraction curve `R_max(x) = min(1, x/π, x + (1-π)δ)`. -/
noncomputable def rMax (π δ x : ℝ) : ℝ :=
  min 1 (min (x / π) (x + (1 - π) * δ))

/-- Population Boltzmann-weighted cumulative recall `I(α, R) = e^{-α} + α ∫₀¹ e^{-α x} R(x) dx`. -/
noncomputable def boltzRecall (α : ℝ) (R : ℝ → ℝ) : ℝ :=
  Real.exp (-α) + α * ∫ x in (0 : ℝ)..1, Real.exp (-α * x) * R x

/-- Closed-form maximum Boltzmann-weighted recall under `(π, δ)`. -/
noncomputable def boltzMax (α π δ : ℝ) : ℝ :=
  (1 - Real.exp (-α * π * δ)) / (α * π)
    + (Real.exp (-α * π * δ) - Real.exp (-α * (1 - (1 - π) * δ))) / α

/-- Perfect-ranking Boltzmann recall `I_perf(α, π)`. -/
noncomputable def boltzPerf (α π : ℝ) : ℝ :=
  (1 - Real.exp (-α * π)) / (α * π)

/-- Worst-ranking Boltzmann recall `I_min(α, π)`. -/
noncomputable def boltzMin (α π : ℝ) : ℝ :=
  (Real.exp (-α * (1 - π)) - Real.exp (-α)) / (α * π)

/-- Population `BEDROC(α)` normalized score of a recall curve `R`. -/
noncomputable def popBEDROC (α π : ℝ) (R : ℝ → ℝ) : ℝ :=
  (boltzRecall α R - boltzMin α π) / (boltzPerf α π - boltzMin α π)

/-- Exact closed-form `BEDROC(α)` ceiling given `(π, δ)`. -/
noncomputable def bedrocMax (α π δ : ℝ) : ℝ :=
  (boltzMax α π δ - boltzMin α π) / (boltzPerf α π - boltzMin α π)

/-- Exact evaluation: `boltzRecall α (rMax π δ) = boltzMax α π δ`. -/
theorem boltzRecall_rMax_eq {α π δ : ℝ} (hα : 0 < α) (hπ0 : 0 < π) (hπ1 : π < 1)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1) :
    boltzRecall α (rMax π δ) = boltzMax α π δ := by
  set a := π * δ
  set b := 1 - (1 - π) * δ
  have ha0 : 0 ≤ a := mul_nonneg (le_of_lt hπ0) hδ0
  have hab : a ≤ b := by
    dsimp only [a, b]; nlinarith
  have hb1 : b ≤ 1 := by
    dsimp only [b]; nlinarith
  have hcont : Continuous (fun x : ℝ => Real.exp (-α * x) * rMax π δ x) := by
    unfold rMax
    exact (Real.continuous_exp.comp (continuous_const.mul continuous_id)).mul
      (continuous_const.min ((continuous_id.div_const π).min (continuous_id.add continuous_const)))
  unfold boltzRecall boltzMax
  rw [← intervalIntegral.integral_add_adjacent_intervals
        (hcont.intervalIntegrable 0 a) (hcont.intervalIntegrable a 1),
      ← intervalIntegral.integral_add_adjacent_intervals
        (hcont.intervalIntegrable a b) (hcont.intervalIntegrable b 1)]
  -- Piece 1 on [0, a]: rMax x = x / π
  have hP1 : ∫ x in (0 : ℝ)..a, Real.exp (-α * x) * rMax π δ x
      = ((1 - Real.exp (-α * a)) / α ^ 2 - a * Real.exp (-α * a) / α) / π := by
    have heq : Set.EqOn (fun x => Real.exp (-α * x) * rMax π δ x)
        (fun x => (1 / π) * (x * Real.exp (-α * x))) (Set.uIcc 0 a) := by
      intro x hx
      rw [Set.uIcc_of_le ha0] at hx
      dsimp only [rMax]
      have h1 : x / π ≤ x + (1 - π) * δ := by
        rw [div_le_iff₀ hπ0]; dsimp only [a] at hx; nlinarith [hx.2]
      have h2 : x / π ≤ 1 := by
        rw [div_le_one hπ0]; dsimp only [a] at hx; nlinarith [hx.2]
      rw [min_eq_left h1, min_eq_right h2]; ring
    rw [intervalIntegral.integral_congr heq]
    let F1 : ℝ → ℝ := fun x => -(1 / π) * (x / α + 1 / α ^ 2) * Real.exp (-α * x)
    have hd1 : ∀ x ∈ Set.uIcc (0 : ℝ) a,
        HasDerivAt F1 ((1 / π) * (x * Real.exp (-α * x))) x := by
      intro x _
      have dlin : HasDerivAt (fun u : ℝ => -(1 / π) * (u / α + 1 / α ^ 2)) (-(1 / π) / α) x := by
        have := (((hasDerivAt_id' x).div_const α).add_const (1 / α ^ 2)).const_mul (-(1 / π))
        convert this using 1; ring
      have dexp : HasDerivAt (fun u : ℝ => Real.exp (-α * u)) (-α * Real.exp (-α * x)) x := by
        have := ((hasDerivAt_id' x).const_mul (-α)).exp
        convert this using 1; ring
      have := dlin.fun_mul dexp
      convert this using 1
      have hαne : α ≠ 0 := ne_of_gt hα
      have hπne : π ≠ 0 := ne_of_gt hπ0
      field_simp [hαne, hπne]; ring
    have hc1 : Continuous (fun x : ℝ => (1 / π) * (x * Real.exp (-α * x))) :=
      continuous_const.mul (continuous_id.mul (Real.continuous_exp.comp (continuous_const.mul continuous_id)))
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd1 (hc1.intervalIntegrable 0 a)]
    dsimp only [F1]
    have hαne : α ≠ 0 := ne_of_gt hα
    have hπne : π ≠ 0 := ne_of_gt hπ0
    simp only [mul_zero, Real.exp_zero, zero_div, zero_add]
    field_simp [hαne, hπne]; ring
  -- Piece 2 on [a, b]: rMax x = x + (1 - π) δ
  have hP2 : ∫ x in a..b, Real.exp (-α * x) * rMax π δ x
      = ((a + (1 - π) * δ) * Real.exp (-α * a) - (b + (1 - π) * δ) * Real.exp (-α * b)) / α
        + (Real.exp (-α * a) - Real.exp (-α * b)) / α ^ 2 := by
    have heq : Set.EqOn (fun x => Real.exp (-α * x) * rMax π δ x)
        (fun x => (x + (1 - π) * δ) * Real.exp (-α * x)) (Set.uIcc a b) := by
      intro x hx
      rw [Set.uIcc_of_le hab] at hx
      dsimp only [rMax]
      have h1 : x + (1 - π) * δ ≤ x / π := by
        rw [le_div_iff₀ hπ0]; dsimp only [a] at hx; nlinarith [hx.1]
      have h2 : x + (1 - π) * δ ≤ 1 := by
        dsimp only [b] at hx; linarith [hx.2]
      rw [min_eq_right h1, min_eq_right h2]; ring
    rw [intervalIntegral.integral_congr heq]
    let F2 : ℝ → ℝ := fun x => -((x + (1 - π) * δ) / α + 1 / α ^ 2) * Real.exp (-α * x)
    have hd2 : ∀ x ∈ Set.uIcc a b,
        HasDerivAt F2 ((x + (1 - π) * δ) * Real.exp (-α * x)) x := by
      intro x _
      have dlin : HasDerivAt (fun u : ℝ => -((u + (1 - π) * δ) / α + 1 / α ^ 2)) (-(1 / α)) x := by
        have h1 : HasDerivAt (fun u : ℝ => (u + (1 - π) * δ) / α + 1 / α ^ 2) (1 / α) x := by
          simpa using ((hasDerivAt_id' x).add_const ((1 - π) * δ)).div_const α |>.add_const (1 / α ^ 2)
        exact h1.fun_neg
      have dexp : HasDerivAt (fun u : ℝ => Real.exp (-α * u)) (-α * Real.exp (-α * x)) x := by
        have := ((hasDerivAt_id' x).const_mul (-α)).exp
        convert this using 1; ring
      have := dlin.fun_mul dexp
      convert this using 1
      have hαne : α ≠ 0 := ne_of_gt hα
      field_simp [hαne]; ring
    have hc2 : Continuous (fun x : ℝ => (x + (1 - π) * δ) * Real.exp (-α * x)) :=
      (continuous_id.add continuous_const).mul (Real.continuous_exp.comp (continuous_const.mul continuous_id))
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd2 (hc2.intervalIntegrable a b)]
    dsimp only [F2]
    have hαne : α ≠ 0 := ne_of_gt hα
    field_simp [hαne]; ring
  -- Piece 3 on [b, 1]: rMax x = 1
  have hP3 : ∫ x in b..1, Real.exp (-α * x) * rMax π δ x
      = (Real.exp (-α * b) - Real.exp (-α)) / α := by
    have heq : Set.EqOn (fun x => Real.exp (-α * x) * rMax π δ x)
        (fun x => Real.exp (-α * x)) (Set.uIcc b 1) := by
      intro x hx
      rw [Set.uIcc_of_le hb1] at hx
      dsimp only [rMax]
      have h1 : 1 ≤ x + (1 - π) * δ := by dsimp only [b] at hx; linarith [hx.1]
      have h2 : 1 ≤ x / π := by
        rw [one_le_div hπ0]; dsimp only [b] at hx; nlinarith [hx.1]
      rw [min_eq_left (le_min h2 h1), mul_one]
    rw [intervalIntegral.integral_congr heq]
    let F3 : ℝ → ℝ := fun x => -(Real.exp (-α * x) / α)
    have hd3 : ∀ x ∈ Set.uIcc b 1, HasDerivAt F3 (Real.exp (-α * x)) x := by
      intro x _
      have dexp : HasDerivAt (fun u : ℝ => Real.exp (-α * u)) (-α * Real.exp (-α * x)) x := by
        have := ((hasDerivAt_id' x).const_mul (-α)).exp
        convert this using 1; ring
      have := (dexp.div_const α).neg
      convert this using 1
      have hαne : α ≠ 0 := ne_of_gt hα
      field_simp [hαne]
    have hc3 : Continuous (fun x : ℝ => Real.exp (-α * x)) :=
      Real.continuous_exp.comp (continuous_const.mul continuous_id)
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hd3 (hc3.intervalIntegrable b 1)]
    dsimp only [F3]
    have hαne : α ≠ 0 := ne_of_gt hα
    simp only [mul_one]
    field_simp [hαne]; ring
  rw [hP1, hP2, hP3]
  have hαne : α ≠ 0 := ne_of_gt hα
  have hπne : π ≠ 0 := ne_of_gt hπ0
  have ha_id : a + (1 - π) * δ = δ := by dsimp only [a]; ring
  have hb_id : b + (1 - π) * δ = 1 := by dsimp only [b]; ring
  have ha_exp : -α * a = -α * π * δ := by dsimp only [a]; ring
  rw [ha_id, hb_id, ha_exp]
  have ha_val : a = π * δ := rfl
  have hb_val : b = 1 - (1 - π) * δ := rfl
  rw [ha_val, hb_val]
  field_simp [hαne, hπne]
  ring

/-- Denominator positivity: `I_perf(α, π) > I_min(α, π)` for `α > 0`, `π ∈ (0, 1)`. -/
lemma boltzMin_lt_boltzPerf {α π : ℝ} (hα : 0 < α) (hπ0 : 0 < π) (hπ1 : π < 1) :
    boltzMin α π < boltzPerf α π := by
  unfold boltzMin boltzPerf
  have hden : 0 < α * π := mul_pos hα hπ0
  rw [div_lt_div_iff_of_pos_right hden]
  have h1 : Real.exp (-α * (1 - π)) < 1 := by
    rw [Real.exp_lt_one_iff]; nlinarith
  have h2 : Real.exp (-α * π) < 1 := by
    rw [Real.exp_lt_one_iff]; nlinarith
  have hprod : (1 - Real.exp (-α * (1 - π))) * (1 - Real.exp (-α * π)) > 0 :=
    mul_pos (sub_pos.mpr h1) (sub_pos.mpr h2)
  have hexp_mul : Real.exp (-α * (1 - π)) * Real.exp (-α * π) = Real.exp (-α) := by
    rw [← Real.exp_add]; congr 1; ring
  nlinarith

/-- **Theorem 5a (population `BEDROC(α)` ceiling)**: Any integrable recall curve `R`
satisfying `R x ≤ rMax π δ x` on `[0, 1]` satisfies `popBEDROC α π R ≤ bedrocMax α π δ`,
with equality at `rMax π δ`. -/
theorem popBEDROC_le_max {α π δ : ℝ} {R : ℝ → ℝ}
    (hα : 0 < α) (hπ0 : 0 < π) (hπ1 : π < 1) (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1)
    (hR_int : IntervalIntegrable (fun x => Real.exp (-α * x) * R x) volume 0 1)
    (hR_le : ∀ x ∈ Set.Icc (0 : ℝ) 1, R x ≤ rMax π δ x) :
    popBEDROC α π R ≤ bedrocMax α π δ := by
  unfold popBEDROC bedrocMax
  have hden : 0 < boltzPerf α π - boltzMin α π := sub_pos.mpr (boltzMin_lt_boltzPerf hα hπ0 hπ1)
  rw [div_le_div_iff_of_pos_right hden]
  rw [← boltzRecall_rMax_eq hα hπ0 hπ1 hδ0 hδ1]
  unfold boltzRecall
  have hcont : Continuous (fun x : ℝ => Real.exp (-α * x) * rMax π δ x) := by
    unfold rMax
    exact (Real.continuous_exp.comp (continuous_const.mul continuous_id)).mul
      (continuous_const.min ((continuous_id.div_const π).min (continuous_id.add continuous_const)))
  have hint_le : ∫ x in (0 : ℝ)..1, Real.exp (-α * x) * R x
      ≤ ∫ x in (0 : ℝ)..1, Real.exp (-α * x) * rMax π δ x :=
    intervalIntegral.integral_mono_on (by norm_num) hR_int (hcont.intervalIntegrable 0 1)
      fun x hx => mul_le_mul_of_nonneg_left (hR_le x hx) (le_of_lt (Real.exp_pos _))
  nlinarith

theorem popBEDROC_rMax_eq {α π δ : ℝ} (hα : 0 < α) (hπ0 : 0 < π) (hπ1 : π < 1)
    (hδ0 : 0 ≤ δ) (hδ1 : δ ≤ 1) :
    popBEDROC α π (rMax π δ) = bedrocMax α π δ := by
  unfold popBEDROC bedrocMax
  rw [boltzRecall_rMax_eq hα hπ0 hπ1 hδ0 hδ1]

/-- **Theorem 5b (`α → 0⁺` convergence)**: As the Boltzmann exponent `α → 0⁺`, the
`BEDROC(α)` ceiling converges to the ROC-AUC ceiling `1 / 2 + δ - δ^2 / 2` (independent
of the positive-class prevalence `π`). -/
theorem bedrocMax_tendsto_rocAUC_ceiling {π δ : ℝ} (hπ0 : 0 < π) (hπ1 : π < 1) :
    Tendsto (fun α => bedrocMax α π δ) (𝓝[>] 0) (𝓝 (1 / 2 + δ - δ ^ 2 / 2)) := by
  -- Express bedrocMax α π δ = N(α) / D(α) where
  -- N(α) = (1 - e^{-απδ}) + π(e^{-απδ} - e^{-α(1-(1-π)δ)}) - (e^{-α(1-π)} - e^{-α})
  -- D(α) = (1 - e^{-απ}) - (e^{-α(1-π)} - e^{-α})
  -- Both N(0) = N'(0) = 0 and D(0) = D'(0) = 0; apply L'Hôpital twice!
  let N : ℝ → ℝ := fun α =>
    (1 - Real.exp (-α * π * δ)) + π * (Real.exp (-α * π * δ) - Real.exp (-α * (1 - (1 - π) * δ)))
      - (Real.exp (-α * (1 - π)) - Real.exp (-α))
  let D : ℝ → ℝ := fun α =>
    (1 - Real.exp (-α * π)) - (Real.exp (-α * (1 - π)) - Real.exp (-α))
  let N1 : ℝ → ℝ := fun α =>
    π * δ * Real.exp (-α * π * δ)
      + π * (-π * δ * Real.exp (-α * π * δ) + (1 - (1 - π) * δ) * Real.exp (-α * (1 - (1 - π) * δ)))
      - (-(1 - π) * Real.exp (-α * (1 - π)) + Real.exp (-α))
  let D1 : ℝ → ℝ := fun α =>
    π * Real.exp (-α * π) - (-(1 - π) * Real.exp (-α * (1 - π)) + Real.exp (-α))
  let N2 : ℝ → ℝ := fun α =>
    -(π * δ) ^ 2 * Real.exp (-α * π * δ)
      + π * ((π * δ) ^ 2 * Real.exp (-α * π * δ)
              - (1 - (1 - π) * δ) ^ 2 * Real.exp (-α * (1 - (1 - π) * δ)))
      - ((1 - π) ^ 2 * Real.exp (-α * (1 - π)) - Real.exp (-α))
  let D2 : ℝ → ℝ := fun α =>
    -π ^ 2 * Real.exp (-α * π) - ((1 - π) ^ 2 * Real.exp (-α * (1 - π)) - Real.exp (-α))
  -- Eventually equal on α > 0
  have heq : (fun α => bedrocMax α π δ) =ᶠ[𝓝[>] 0] (fun α => N α / D α) := by
    filter_upwards [self_mem_nhdsWithin] with α hα
    have hα_pos : 0 < α := hα
    have hαne : α ≠ 0 := ne_of_gt hα_pos
    have hπne : π ≠ 0 := ne_of_gt hπ0
    unfold bedrocMax boltzMax boltzMin boltzPerf
    dsimp only [N, D]
    have hN : (1 - Real.exp (-α * π * δ)) / (α * π)
        + (Real.exp (-α * π * δ) - Real.exp (-α * (1 - (1 - π) * δ))) / α
        - (Real.exp (-α * (1 - π)) - Real.exp (-α)) / (α * π) = N α / (α * π) := by
      dsimp only [N]; field_simp [hαne, hπne]
    have hD : (1 - Real.exp (-α * π)) / (α * π)
        - (Real.exp (-α * (1 - π)) - Real.exp (-α)) / (α * π) = D α / (α * π) := by
      dsimp only [D]; field_simp [hαne, hπne]
    rw [hN, hD, div_div_div_cancel_right₀ (ne_of_gt (mul_pos hα_pos hπ0))]
  refine Tendsto.congr' heq.symm ?_
  -- Helper for derivative of exp(-c * α)
  have dexp : ∀ (c x : ℝ), HasDerivAt (fun t : ℝ => Real.exp (-t * c)) (-c * Real.exp (-x * c)) x := by
    intro c x
    have hlin : HasDerivAt (fun t : ℝ => -t * c) (-c) x := by
      have := ((hasDerivAt_id' x).neg).mul_const c
      convert this using 1; ring
    have := hlin.exp
    convert this using 1; ring
  have hND : ∀ x, HasDerivAt N (N1 x) x := by
    intro x
    have d1 := (hasDerivAt_const x (1 : ℝ)).fun_sub (dexp (π * δ) x)
    have d2 := ((dexp (π * δ) x).fun_sub (dexp (1 - (1 - π) * δ) x)).const_mul π
    have d3 := (dexp (1 - π) x).fun_sub (dexp 1 x)
    have hcomb := (d1.fun_add d2).fun_sub d3
    convert hcomb using 1
    · ext t; dsimp only [N]; congr 1 <;> ring_nf
    · dsimp only [N1]; ring_nf
  have hDD : ∀ x, HasDerivAt D (D1 x) x := by
    intro x
    have d1 := (hasDerivAt_const x (1 : ℝ)).fun_sub (dexp π x)
    have d2 := (dexp (1 - π) x).fun_sub (dexp 1 x)
    have hcomb := d1.fun_sub d2
    convert hcomb using 1
    · ext t; dsimp only [D]; congr 1; ring_nf
    · dsimp only [D1]; ring_nf
  have hN1D : ∀ x, HasDerivAt N1 (N2 x) x := by
    intro x
    have d1 := (dexp (π * δ) x).const_mul (π * δ)
    have d2a := (dexp (π * δ) x).const_mul (-π * δ)
    have d2b := (dexp (1 - (1 - π) * δ) x).const_mul (1 - (1 - π) * δ)
    have d2 := (d2a.fun_add d2b).const_mul π
    have d3 := ((dexp (1 - π) x).const_mul (-(1 - π))).fun_add (dexp 1 x)
    have hcomb := (d1.fun_add d2).fun_sub d3
    convert hcomb using 1
    · ext t; dsimp only [N1]; congr 1 <;> ring_nf
    · dsimp only [N2]; ring_nf
  have hD1D : ∀ x, HasDerivAt D1 (D2 x) x := by
    intro x
    have d1 := (dexp π x).const_mul π
    have d2 := ((dexp (1 - π) x).const_mul (-(1 - π))).fun_add (dexp 1 x)
    have hcomb := d1.fun_sub d2
    convert hcomb using 1
    · ext t; dsimp only [D1]; simp only [mul_one, neg_mul]
    · dsimp only [D2]; simp only [mul_one, neg_mul]; ring
  -- Compute values at 0
  have hN0 : N 0 = 0 := by simp [N]
  have hD0 : D 0 = 0 := by simp [D]
  have hN10 : N1 0 = 0 := by simp [N1]; ring
  have hD10 : D1 0 = 0 := by simp [D1]
  have hN20 : N2 0 = 2 * π * (1 - π) * (1 / 2 + δ - δ ^ 2 / 2) := by simp [N2]; ring
  have hD20 : D2 0 = 2 * π * (1 - π) := by simp [D2]; ring
  have hD20_pos : 0 < D2 0 := by rw [hD20]; nlinarith
  -- Step 2 limit: N2 / D2 → 1/2 + δ - δ^2 / 2
  have hlim2 : Tendsto (fun α => N2 α / D2 α) (𝓝[>] 0) (𝓝 (1 / 2 + δ - δ ^ 2 / 2)) := by
    have hcontN2 : Continuous N2 := by
      dsimp only [N2]; fun_prop
    have hcontD2 : Continuous D2 := by
      dsimp only [D2]; fun_prop
    have hdiv : Tendsto (fun α => N2 α / D2 α) (𝓝[>] 0) (𝓝 (N2 0 / D2 0)) :=
      (hcontN2.continuousAt.tendsto.div hcontD2.continuousAt.tendsto
        (ne_of_gt hD20_pos)).mono_left nhdsWithin_le_nhds
    have hratio : N2 0 / D2 0 = 1 / 2 + δ - δ ^ 2 / 2 := by
      rw [hN20, hD20, mul_div_cancel_left₀ _ (ne_of_gt (show 0 < 2 * π * (1 - π) by nlinarith))]
    rwa [hratio] at hdiv
  -- Show D2 > 0 near 0 (so D1 > 0 on a small (0, ε))
  have hD2_ev : ∀ᶠ x in 𝓝[>] (0 : ℝ), D2 x ≠ 0 := by
    have hcontD2 : Continuous D2 := by dsimp only [D2]; fun_prop
    have hpos_nhds : ∀ᶠ x in 𝓝 (0 : ℝ), 0 < D2 x :=
      hcontD2.continuousAt.eventually (Ioi_mem_nhds hD20_pos)
    filter_upwards [nhdsWithin_le_nhds hpos_nhds] with x hx
    exact ne_of_gt hx
  have hD1_ev : ∀ᶠ x in 𝓝[>] (0 : ℝ), D1 x ≠ 0 := by
    have hcontD2 : Continuous D2 := by dsimp only [D2]; fun_prop
    obtain ⟨ε, hε, hball⟩ := Metric.eventually_nhds_iff.mp
      (hcontD2.continuousAt.eventually (Ioi_mem_nhds hD20_pos))
    filter_upwards [Ioo_mem_nhdsGT hε] with x ⟨hx0, hxε⟩
    have hmono : StrictMonoOn D1 (Set.Icc 0 x) := by
      apply strictMonoOn_of_deriv_pos (convex_Icc 0 x)
      · exact (fun t _ => (hD1D t).continuousAt.continuousWithinAt)
      · intro t ht
        rw [interior_Icc] at ht
        rw [(hD1D t).deriv]
        apply hball
        rw [Real.dist_eq, sub_zero, abs_of_pos ht.1]
        linarith [ht.2]
    have hlt := hmono (Set.left_mem_Icc.mpr (le_of_lt hx0)) (Set.right_mem_Icc.mpr (le_of_lt hx0)) hx0
    rw [hD10] at hlt
    exact ne_of_gt hlt
  -- L'Hôpital step 2: N1 / D1 → 1/2 + δ - δ^2 / 2
  have hlim1 : Tendsto (fun α => N1 α / D1 α) (𝓝[>] 0) (𝓝 (1 / 2 + δ - δ ^ 2 / 2)) := by
    apply HasDerivAt.lhopital_zero_nhdsGT
    · exact Filter.Eventually.of_forall fun x => hN1D x
    · exact Filter.Eventually.of_forall fun x => hD1D x
    · exact hD2_ev
    · simpa [hN10] using (hN1D 0).continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
    · simpa [hD10] using (hD1D 0).continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
    · exact hlim2
  -- L'Hôpital step 1: N / D → 1/2 + δ - δ^2 / 2
  apply HasDerivAt.lhopital_zero_nhdsGT
  · exact Filter.Eventually.of_forall fun x => hND x
  · exact Filter.Eventually.of_forall fun x => hDD x
  · exact hD1_ev
  · simpa [hN0] using (hND 0).continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
  · simpa [hD0] using (hDD 0).continuousAt.tendsto.mono_left (nhdsWithin_le_nhds (s := Set.Ioi 0))
  · exact hlim1

/-! ### Part 6: Links between finite distributions and the curve hypotheses; BEDROC normalisers -/

/-- **Operating points of tests are TV-feasible.** For finite probability vectors `p` (positive
class) and `q` (negative class) and any randomised test `φ : α → [0, 1]` (a threshold on any score,
with arbitrary tie-breaking, is a special case), the operating point
`(t, r) = (∑ φ q, ∑ φ p)` satisfies `0 ≤ t`, `r ≤ 1` and `r - t ≤ finTV p q`.
This is the pointwise constraint (`ht_tv`, `hR_le`, `ef_le_max`) that the curve results take as a
hypothesis. It does *not* by itself show that a whole ROC curve built from a score satisfies the
curve-level hypotheses. -/
theorem test_operating_point_feasible {α : Type*} [Fintype α] {p q φ : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1) :
    0 ≤ ∑ x, φ x * q x ∧ ∑ x, φ x * p x ≤ 1 ∧
      ∑ x, φ x * p x - ∑ x, φ x * q x ≤ finTV p q := by
  refine ⟨Finset.sum_nonneg fun x _ => mul_nonneg (hφ0 x) (hq0 x), ?_,
    sum_sub_le_finTV hp hq hφ0 hφ1⟩
  calc ∑ x, φ x * p x ≤ ∑ x, p x :=
        Finset.sum_le_sum fun x _ => by nlinarith [hφ1 x, hp0 x]
    _ = 1 := hp

/-- **Recall ceiling for any test on a finite pair.** With `π ∈ (0, 1)`, a test `φ` selects the
fraction `χ = π r + (1 - π) t` of the population and achieves recall `r = ∑ φ p`; then
`r ≤ rMax π (finTV p q) χ`, i.e. the pointwise hypothesis `R x ≤ rMax π δ x` of
`popBEDROC_le_max` holds at every operating point of every test, with `δ = TV(p, q)`. -/
theorem recall_le_rMax_of_test {α : Type*} [Fintype α] {p q φ : α → ℝ} {π : ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1) (hπ0 : 0 < π) (hπ1 : π < 1) :
    ∑ x, φ x * p x ≤
      rMax π (finTV p q) (π * ∑ x, φ x * p x + (1 - π) * ∑ x, φ x * q x) := by
  obtain ⟨ht0, hr1, hgap⟩ := test_operating_point_feasible hp0 hq0 hp hq hφ0 hφ1
  set r := ∑ x, φ x * p x
  set t := ∑ x, φ x * q x
  unfold rMax
  refine le_min hr1 (le_min ?_ ?_)
  · rw [le_div_iff₀ hπ0]; nlinarith
  · nlinarith

/-- Perfect-ranking recall curve `R_perf(x) = min(1, x / π)`. -/
noncomputable def rPerf (π x : ℝ) : ℝ := min 1 (x / π)

/-- Worst-ranking recall curve `R_worst(x) = max(0, (x - (1 - π)) / π)`. -/
noncomputable def rWorst (π x : ℝ) : ℝ := max 0 ((x - (1 - π)) / π)

/-- `rPerf` is the case `δ = 1` of `rMax`. -/
lemma rPerf_eq_rMax {π : ℝ} (hπ0 : 0 < π) (hπ1 : π < 1) : rPerf π = rMax π 1 := by
  funext x
  unfold rPerf rMax
  rcases le_total x π with h | h
  · have h1 : x / π ≤ 1 := (div_le_one hπ0).mpr h
    have h2 : x / π ≤ x + (1 - π) * 1 := by
      rw [div_le_iff₀ hπ0]; nlinarith
    rw [min_eq_right h1, min_eq_left h2, min_eq_right h1]
  · have h1 : 1 ≤ x / π := (one_le_div hπ0).mpr h
    have h2 : 1 ≤ x + (1 - π) * 1 := by linarith
    rw [min_eq_left h1, min_eq_left (le_min h1 h2)]

/-- **`boltzPerf` is the Boltzmann recall of the perfect ranking**:
`boltzRecall α (rPerf π) = boltzPerf α π`. -/
theorem boltzRecall_rPerf_eq {α π : ℝ} (hα : 0 < α) (hπ0 : 0 < π) (hπ1 : π < 1) :
    boltzRecall α (rPerf π) = boltzPerf α π := by
  rw [rPerf_eq_rMax hπ0 hπ1, boltzRecall_rMax_eq hα hπ0 hπ1 (by norm_num) le_rfl]
  unfold boltzMax boltzPerf
  have h1 : 1 - (1 - π) * 1 = π := by ring
  rw [h1, mul_one]
  have hαne : α ≠ 0 := ne_of_gt hα
  simp only [sub_self, zero_div, add_zero]

/-- **`boltzMin` is the Boltzmann recall of the worst ranking**:
`boltzRecall α (rWorst π) = boltzMin α π`. -/
theorem boltzRecall_rWorst_eq {α π : ℝ} (hα : 0 < α) (hπ0 : 0 < π) (hπ1 : π < 1) :
    boltzRecall α (rWorst π) = boltzMin α π := by
  set c : ℝ := 1 - π with hc
  have hc0 : 0 < c := by rw [hc]; linarith
  have hc1 : c < 1 := by rw [hc]; linarith
  have hαne : α ≠ 0 := ne_of_gt hα
  have hπne : π ≠ 0 := ne_of_gt hπ0
  have hcont : Continuous (fun x : ℝ => Real.exp (-α * x) * rWorst π x) := by
    unfold rWorst
    exact (Real.continuous_exp.comp (continuous_const.mul continuous_id)).mul
      (continuous_const.max (((continuous_id.sub continuous_const).div_const π)))
  have hsplit : ∫ x in (0 : ℝ)..1, Real.exp (-α * x) * rWorst π x
      = (∫ x in (0 : ℝ)..c, Real.exp (-α * x) * rWorst π x)
        + ∫ x in c..1, Real.exp (-α * x) * rWorst π x :=
    (intervalIntegral.integral_add_adjacent_intervals
      (hcont.intervalIntegrable 0 c) (hcont.intervalIntegrable c 1)).symm
  have hzero : ∫ x in (0 : ℝ)..c, Real.exp (-α * x) * rWorst π x = 0 := by
    have : ∀ x ∈ Set.uIcc (0 : ℝ) c, Real.exp (-α * x) * rWorst π x = 0 := by
      intro x hx
      rw [Set.uIcc_of_le hc0.le] at hx
      have : (x - (1 - π)) / π ≤ 0 :=
        div_nonpos_of_nonpos_of_nonneg (by rw [hc] at hx; linarith [hx.2]) hπ0.le
      unfold rWorst
      rw [max_eq_left this, mul_zero]
    rw [intervalIntegral.integral_congr this]; simp
  have hF : ∀ x : ℝ, HasDerivAt
      (fun x => -(Real.exp (-α * x) * ((x - c) / (α * π) + 1 / (α ^ 2 * π))))
      (Real.exp (-α * x) * ((x - c) / π)) x := by
    intro x
    have h1 : HasDerivAt (fun x : ℝ => -α * x) (-α) x := by
      simpa using (hasDerivAt_id x).const_mul (-α)
    have h2 : HasDerivAt (fun x : ℝ => Real.exp (-α * x)) (Real.exp (-α * x) * (-α)) x := h1.exp
    have h3 : HasDerivAt (fun x : ℝ => (x - c) / (α * π) + 1 / (α ^ 2 * π)) (1 / (α * π)) x := by
      have := (((hasDerivAt_id x).sub_const c).div_const (α * π)).add_const (1 / (α ^ 2 * π))
      simpa using this
    have h4 := (h2.mul h3).neg
    convert h4 using 1
    field_simp
    ring
  have hpiece : ∫ x in c..1, Real.exp (-α * x) * rWorst π x
      = ∫ x in c..1, Real.exp (-α * x) * ((x - c) / π) := by
    refine intervalIntegral.integral_congr fun x hx => ?_
    rw [Set.uIcc_of_le hc1.le] at hx
    have : 0 ≤ (x - (1 - π)) / π :=
      div_nonneg (by rw [hc] at hx; linarith [hx.1]) hπ0.le
    unfold rWorst
    rw [max_eq_right this]
  have hftc : ∫ x in c..1, Real.exp (-α * x) * ((x - c) / π)
      = (-(Real.exp (-α * 1) * ((1 - c) / (α * π) + 1 / (α ^ 2 * π))))
        - (-(Real.exp (-α * c) * ((c - c) / (α * π) + 1 / (α ^ 2 * π)))) :=
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hF x)
      ((Continuous.intervalIntegrable (by fun_prop) c 1))
  unfold boltzRecall boltzMin
  rw [hsplit, hzero, hpiece, hftc, zero_add]
  have hπc : 1 - c = π := by rw [hc]; ring
  rw [hπc]
  field_simp
  ring_nf
  have e2 : -(α * c) = -α + α * π := by rw [hc]; ring
  rw [e2]

end Solved.Stats.Ranking
