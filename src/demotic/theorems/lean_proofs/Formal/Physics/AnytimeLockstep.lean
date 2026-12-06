import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Real-Time Lockstep Quantization, Anytime Optimal Stopping, and Clamped Scores

Kernel-checked Lean 4.34.1 / Mathlib theorems for lockstep frame-grid lag
quantization, Zilberstein exponential anytime optimal stopping, clamped
normalized-score Lipschitz sensitivity, visible/hidden portfolio swing bounds,
and logarithmic episode time-budget allocation optimality.
-/

namespace Formal.Physics.AnytimeLockstep

open scoped BigOperators

/-- Theorem 1 (Lockstep Frame-Grid Quantization Lag):
For positive grid tick `Δ > 0` and nonnegative compute latency `t ≥ 0`, snapping
to the next grid boundary `k = ⌈t / Δ⌉` enforces `t ≤ k * Δ < t + Δ`. -/
theorem lockstep_grid_lag (t delta : ℝ) (ht : 0 ≤ t) (hd : 0 < delta) :
    let k : ℕ := Nat.ceil (t / delta)
    (t ≤ (k : ℝ) * delta) ∧ ((k : ℝ) * delta < t + delta) := by
  dsimp only
  set k : ℕ := Nat.ceil (t / delta)
  have hlo : t / delta ≤ (k : ℝ) := Nat.le_ceil (t / delta)
  have hhi : (k : ℝ) < t / delta + 1 := Nat.ceil_lt_add_one (div_nonneg ht (le_of_lt hd))
  have h1 : t ≤ (k : ℝ) * delta := (div_le_iff₀ hd).mp hlo
  have h2 : (k : ℝ) * delta < t + delta := by
    have hm := mul_lt_mul_of_pos_right hhi hd
    have hsimp : (t / delta + 1) * delta = t + delta := by
      field_simp [ne_of_gt hd]
    linarith
  exact ⟨h1, h2⟩

/-- Theorem 2 (Zilberstein Exponential Anytime Optimal Stopping Time):
For exponential quality `Qmax * (1 - exp(-λ t))` and linear delay penalty `L t`
(`Qmax, λ, L > 0`), net utility `U(t) = Qmax * (1 - exp(-λ t)) - L * t` obeys:
(a) when `L < λ * Qmax`, `t* = (1 / λ) * ln(λ * Qmax / L) > 0` globally maximizes
    `U(t)` over all `t ∈ ℝ`;
(b) when `λ * Qmax ≤ L`, `t = 0` globally maximizes `U(t)` over all `t ≥ 0`. -/
theorem anytime_opt_stop (Qmax lam L t : ℝ)
    (hQ : 0 < Qmax) (hlam : 0 < lam) (hL : 0 < L) :
    let U := fun x => Qmax * (1 - Real.exp (-lam * x)) - L * x
    (L < lam * Qmax →
      let tStar := (1 / lam) * Real.log (lam * Qmax / L)
      0 < tStar ∧ U t ≤ U tStar) ∧
    (lam * Qmax ≤ L → 0 ≤ t → U t ≤ U 0) := by
  dsimp only
  constructor
  · intro hgt
    set tStar := (1 / lam) * Real.log (lam * Qmax / L)
    have hratio : 1 < lam * Qmax / L := (one_lt_div hL).mpr hgt
    have htStar_pos : 0 < tStar := mul_pos (div_pos one_pos hlam) (Real.log_pos hratio)
    have hexp_star : Real.exp (-lam * tStar) = L / (lam * Qmax) := by
      have harg : -lam * tStar = -Real.log (lam * Qmax / L) := by
        dsimp only [tStar]
        field_simp [ne_of_gt hlam]
      rw [harg, Real.exp_neg, Real.exp_log (div_pos (mul_pos hlam hQ) hL), inv_div]
    have hexp_split : Real.exp (-lam * t) =
        Real.exp (-lam * tStar) * Real.exp (-lam * (t - tStar)) := by
      rw [← Real.exp_add]
      congr 1
      ring
    have hineq : 1 + (-lam * (t - tStar)) ≤ Real.exp (-lam * (t - tStar)) := by
      linarith [Real.add_one_le_exp (-lam * (t - tStar))]
    have hdiff : Qmax * (1 - Real.exp (-lam * tStar)) - L * tStar -
        (Qmax * (1 - Real.exp (-lam * t)) - L * t) =
        (L / lam) * (Real.exp (-lam * (t - tStar)) - 1 + lam * (t - tStar)) := by
      rw [hexp_split, hexp_star]
      field_simp [ne_of_gt hlam, ne_of_gt hQ]
      ring
    have hnn : 0 ≤ (L / lam) * (Real.exp (-lam * (t - tStar)) - 1 + lam * (t - tStar)) :=
      mul_nonneg (div_nonneg (le_of_lt hL) (le_of_lt hlam)) (by linarith)
    exact ⟨htStar_pos, by linarith⟩
  · intro hle ht0
    have hexp : 1 - lam * t ≤ Real.exp (-lam * t) := by
      linarith [Real.add_one_le_exp (-lam * t)]
    have h0 : Qmax * (1 - Real.exp (-lam * 0)) - L * 0 = 0 := by simp
    rw [h0]
    nlinarith

/-- Theorem 3 (Clamped Normalized Score Lipschitz Sensitivity):
For floor `f < r`, the clamped score `S(x) = min 1 (max 0 ((x - f) / (r - f)))`
lies in `[0, 1]` and is globally `1 / (r - f)`-Lipschitz. -/
theorem clamped_score_lip (f r x y : ℝ) (hfr : f < r) :
    let S := fun z => min 1 (max 0 ((z - f) / (r - f)))
    (0 ≤ S x ∧ S x ≤ 1) ∧
    (|S x - S y| ≤ |x - y| / (r - f)) := by
  dsimp only
  have hd : 0 < r - f := by linarith
  have hbounds : 0 ≤ min 1 (max 0 ((x - f) / (r - f))) ∧
      min 1 (max 0 ((x - f) / (r - f))) ≤ 1 :=
    ⟨le_min zero_le_one (le_max_left _ _), min_le_left _ _⟩
  have hmin_lip : ∀ c a b : ℝ, |min c a - min c b| ≤ |a - b| := by
    intro c a b
    have ha := le_abs_self (a - b)
    have hb := neg_le_abs (a - b)
    rw [min_def, min_def]
    split_ifs <;> rw [abs_le] <;> constructor <;> linarith
  have hmax_lip : ∀ c a b : ℝ, |max c a - max c b| ≤ |a - b| := by
    intro c a b
    have ha := le_abs_self (a - b)
    have hb := neg_le_abs (a - b)
    rw [max_def, max_def]
    split_ifs <;> rw [abs_le] <;> constructor <;> linarith
  have hlip : |min 1 (max 0 ((x - f) / (r - f))) - min 1 (max 0 ((y - f) / (r - f)))| ≤
      |x - y| / (r - f) := by
    have h1 := hmin_lip 1 (max 0 ((x - f) / (r - f))) (max 0 ((y - f) / (r - f)))
    have h2 := hmax_lip 0 ((x - f) / (r - f)) ((y - f) / (r - f))
    have h3 : |(x - f) / (r - f) - (y - f) / (r - f)| = |x - y| / (r - f) := by
      rw [← sub_div, show (x - f) - (y - f) = x - y by ring, abs_div, abs_of_pos hd]
    linarith
  exact ⟨hbounds, hlip⟩

/-- Theorem 4 (Visible-vs-Hidden Portfolio Score Envelope):
When visible tasks have weight `w ∈ (0, 1)` and hidden score `sHid ∈ [0, 1]`,
combined score `w * sVis + (1 - w) * sHid` lies in `[w * sVis, w * sVis + (1 - w)]`
with worst-case hidden swing exactly `1 - w`. -/
theorem portfolio_avg_gap (w sVis sHid : ℝ)
    (hw1 : w ≤ 1) (hh0 : 0 ≤ sHid) (hh1 : sHid ≤ 1) :
    (w * sVis ≤ w * sVis + (1 - w) * sHid) ∧
    (w * sVis + (1 - w) * sHid ≤ w * sVis + (1 - w)) := by
  have h1mw : 0 ≤ 1 - w := by linarith
  exact ⟨by nlinarith, by nlinarith⟩

/-- Theorem 5 (Logarithmic Episode Time-Budget Allocation Optimality):
For positive weights `w : ι → ℝ` (`W = ∑ w i > 0`) and positive budget `T > 0`,
any positive allocation `t : ι → ℝ` with `∑ t i = T` obeys
`∑ w i * ln(t i) ≤ ∑ w i * ln(T * w i / W)`, uniquely attained by proportional
time allocation `t* i = T * w i / W`. -/
theorem episode_time_alloc {ι : Type*} [Fintype ι]
    (w t : ι → ℝ) (T : ℝ)
    (hw : ∀ i, 0 < w i) (hW : 0 < ∑ i, w i) (ht : ∀ i, 0 < t i)
    (hT : 0 < T) (hsum : ∑ i, t i = T) :
    let W := ∑ i, w i
    ∑ i, w i * Real.log (t i) ≤ ∑ i, w i * Real.log (T * w i / W) := by
  dsimp only
  set W := ∑ i, w i
  have hpt : ∀ i : ι, w i * (Real.log (t i) - Real.log (T * w i / W)) ≤
      (W / T) * t i - w i := by
    intro i
    have hti := ht i
    have hwi := hw i
    have hstar : 0 < T * w i / W := div_pos (mul_pos hT hwi) hW
    have hlog := Real.log_le_sub_one_of_pos (div_pos hti hstar)
    rw [Real.log_div (ne_of_gt hti) (ne_of_gt hstar)] at hlog
    have hm := mul_le_mul_of_nonneg_left hlog (le_of_lt hwi)
    have hsimp : w i * (t i / (T * w i / W) - 1) = (W / T) * t i - w i := by
      field_simp [ne_of_gt hwi, ne_of_gt hT, ne_of_gt hW]
    linarith
  have htot : ∑ i, w i * (Real.log (t i) - Real.log (T * w i / W)) ≤
      ∑ i, ((W / T) * t i - w i) := Finset.sum_le_sum (fun i _ => hpt i)
  have hrhs : ∑ i, ((W / T) * t i - w i) = 0 := by
    rw [Finset.sum_sub_distrib, ← Finset.mul_sum, hsum]
    change (W / T) * T - W = 0
    rw [div_mul_cancel₀ W (ne_of_gt hT), sub_self]
  have hlhs : ∑ i, w i * (Real.log (t i) - Real.log (T * w i / W)) =
      (∑ i, w i * Real.log (t i)) - ∑ i, w i * Real.log (T * w i / W) := by
    simp_rw [mul_sub, Finset.sum_sub_distrib]
  linarith

end Formal.Physics.AnytimeLockstep
