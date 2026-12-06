import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Anytime stopping and time allocation (Lagrangian/Gibbs optimality), lockstep quantization

Substantive results (each with attainment and uniqueness of the optimizer):
* `anytime_opt_stop`: the net utility `Qmax (1 - e^{-λ t}) - L t` has the unique global maximizer
  `t* = (1/λ) ln(λ Qmax/L)` over `ℝ` if `L < λ Qmax`, and the unique maximizer `0` on `t ≥ 0`
  if `λ Qmax ≤ L`.
* `anytime_waterfilling`: constrained water-filling. Tasks with profiles `Q_i (1 - e^{-λ_i t_i})`,
  multiplier `μ > 0`, clipped allocation `ts_i = max 0 ((1/λ_i) ln(λ_i Q_i/μ))` with `∑ ts_i = T`:
  `ts` is the unique maximizer of total quality over all `t ≥ 0` with `∑ t_i = T`
  (tangent-line bound at the stationary point, or at the boundary `t_i = 0` when `λ_i Q_i < μ`).
  The existence of `μ` with `∑ ts_i = T` is a hypothesis, not proved.
* `episode_time_alloc`: `∑ w_i ln t_i` over `∑ t_i = T` is uniquely maximized at `t_i = T w_i/W`
  (Gibbs inequality).

Elementary leftovers, relabelled: `lockstep_grid_lag` (ceiling bounds), `clamped_score_lip`
(Lipschitz constant of a clamped affine map; the constant is not shown sharp),
`portfolio_avg_gap` (a convex combination lies between its extremes).
-/

namespace Formal.Physics.AnytimeLockstep

open scoped BigOperators

/-- Elementary (ceiling bounds; relabelled). Lockstep frame-grid quantization lag:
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

/-- Anytime optimal stopping for an exponential performance profile (Zilberstein 1996 discusses
performance profiles; the closed-form optimum below is an elementary calculus fact). Attainment and uniqueness:
For exponential quality `Qmax * (1 - exp(-λ t))` and linear delay penalty `L t`
(`Qmax, λ, L > 0`), net utility `U(t) = Qmax * (1 - exp(-λ t)) - L * t` obeys:
(a) when `L < λ * Qmax`, `t* = (1 / λ) * ln(λ * Qmax / L) > 0` is the unique global maximizer
    of `U` over `ℝ`;
(b) when `λ * Qmax ≤ L`, `t = 0` is the unique maximizer of `U` over `t ≥ 0`. -/
theorem anytime_opt_stop (Qmax lam L t : ℝ)
    (hQ : 0 < Qmax) (hlam : 0 < lam) (hL : 0 < L) :
    let U := fun x => Qmax * (1 - Real.exp (-lam * x)) - L * x
    (L < lam * Qmax →
      let tStar := (1 / lam) * Real.log (lam * Qmax / L)
      0 < tStar ∧ U t ≤ U tStar ∧ (U t = U tStar → t = tStar)) ∧
    (lam * Qmax ≤ L → 0 ≤ t → U t ≤ U 0 ∧ (U t = U 0 → t = 0)) := by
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
    refine ⟨htStar_pos, by linarith, ?_⟩
    intro heq
    by_contra hne
    have hz : -lam * (t - tStar) ≠ 0 := by
      intro h0
      rcases mul_eq_zero.mp h0 with h1 | h1
      · linarith
      · exact hne (by linarith)
    have hlt := Real.add_one_lt_exp hz
    have hpos : 0 < (L / lam) * (Real.exp (-lam * (t - tStar)) - 1 + lam * (t - tStar)) :=
      mul_pos (div_pos hL hlam) (by linarith)
    linarith
  · intro hle ht0
    have hexp : 1 - lam * t ≤ Real.exp (-lam * t) := by
      linarith [Real.add_one_le_exp (-lam * t)]
    have h0 : Qmax * (1 - Real.exp (-lam * 0)) - L * 0 = 0 := by simp
    rw [h0]
    refine ⟨by nlinarith, ?_⟩
    intro heq
    by_contra hne
    have htpos : 0 < t := lt_of_le_of_ne ht0 (Ne.symm hne)
    have hlt := Real.add_one_lt_exp (show -lam * t ≠ 0 by nlinarith)
    nlinarith

/-- Elementary (relabelled; Lipschitz constant not shown sharp). Clamped Normalized Score Lipschitz Sensitivity:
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

/-- Elementary (relabelled; a convex combination lies in an interval). Visible-vs-Hidden Portfolio Score Envelope:
When visible tasks have weight `w ∈ (0, 1)` and hidden score `sHid ∈ [0, 1]`,
combined score `w * sVis + (1 - w) * sHid` lies in `[w * sVis, w * sVis + (1 - w)]`
(the attainment of the endpoints is not stated here). -/
theorem portfolio_avg_gap (w sVis sHid : ℝ)
    (hw1 : w ≤ 1) (hh0 : 0 ≤ sHid) (hh1 : sHid ≤ 1) :
    (w * sVis ≤ w * sVis + (1 - w) * sHid) ∧
    (w * sVis + (1 - w) * sHid ≤ w * sVis + (1 - w)) := by
  have h1mw : 0 ≤ 1 - w := by linarith
  exact ⟨by nlinarith, by nlinarith⟩

/-- Gibbs-type optimality of proportional allocation (equality case included):
For positive weights `w : ι → ℝ` (`W = ∑ w i > 0`) and positive budget `T > 0`,
any positive allocation `t : ι → ℝ` with `∑ t i = T` obeys
`∑ w i * ln(t i) ≤ ∑ w i * ln(T * w i / W)`, uniquely attained by proportional
time allocation `t* i = T * w i / W`. -/
theorem episode_time_alloc {ι : Type*} [Fintype ι]
    (w t : ι → ℝ) (T : ℝ)
    (hw : ∀ i, 0 < w i) (hW : 0 < ∑ i, w i) (ht : ∀ i, 0 < t i)
    (hT : 0 < T) (hsum : ∑ i, t i = T) :
    let W := ∑ i, w i
    ∑ i, w i * Real.log (t i) ≤ ∑ i, w i * Real.log (T * w i / W) ∧
      (∑ i, w i * Real.log (t i) = ∑ i, w i * Real.log (T * w i / W) →
        ∀ i, t i = T * w i / W) := by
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
  refine ⟨by linarith, ?_⟩
  intro heq i0
  -- termwise gap g i ≥ 0 with total 0, so each gap is 0
  let g : ι → ℝ := fun i => ((W / T) * t i - w i) - w i * (Real.log (t i) - Real.log (T * w i / W))
  have hg : ∀ i ∈ (Finset.univ : Finset ι), 0 ≤ g i := fun i _ => by
    have := hpt i
    simp only [g]; linarith
  have hgsum : ∑ i, g i = 0 := by
    simp only [g]
    rw [Finset.sum_sub_distrib, hrhs, hlhs]
    linarith
  have hg0 := (Finset.sum_eq_zero_iff_of_nonneg hg).mp hgsum i0 (Finset.mem_univ i0)
  have hti := ht i0
  have hwi := hw i0
  have hstar : 0 < T * w i0 / W := div_pos (mul_pos hT hwi) hW
  by_contra hne
  have hx1 : t i0 / (T * w i0 / W) ≠ 1 := by
    intro h1
    exact hne (by rw [div_eq_one_iff_eq (ne_of_gt hstar)] at h1; exact h1)
  have hlt := Real.log_lt_sub_one_of_pos (div_pos hti hstar) hx1
  rw [Real.log_div (ne_of_gt hti) (ne_of_gt hstar)] at hlt
  have hm := mul_lt_mul_of_pos_left hlt hwi
  have hsimp : w i0 * (t i0 / (T * w i0 / W) - 1) = (W / T) * t i0 - w i0 := by
    field_simp [ne_of_gt hwi, ne_of_gt hT, ne_of_gt hW]
  simp only [g] at hg0
  linarith

/-- **Constrained water-filling time allocation (anytime profiles).**
Tasks `i` have exponential profiles `Q i (1 - e^{-λ i t})`, `Q i, λ i > 0`. Fix `μ > 0` and put
`ts i = max 0 ((1/λ i) ln(λ i Q i / μ))` (the clipped water-filling allocation). If `∑ ts i = T`,
then for every `t : ι → ℝ` with `∀ i, 0 ≤ t i` and `∑ t i = T`,
`∑ Q i (1 - e^{-λ i t i}) ≤ ∑ Q i (1 - e^{-λ i ts i})`, with equality iff `t = ts`.
So `ts` is the unique maximizer over the budget simplex (tasks with `λ i Q i ≤ μ` receive time 0).
The hypothesis `∑ ts i = T` is assumed; existence of such `μ` is not proved. -/
theorem anytime_waterfilling {ι : Type*} [Fintype ι]
    (Q lam : ι → ℝ) (μ T : ℝ) (hQ : ∀ i, 0 < Q i) (hlam : ∀ i, 0 < lam i) (hμ : 0 < μ)
    (hsum : ∑ i, max 0 ((1 / lam i) * Real.log (lam i * Q i / μ)) = T)
    (t : ι → ℝ) (ht0 : ∀ i, 0 ≤ t i) (ht : ∑ i, t i = T) :
    ∑ i, Q i * (1 - Real.exp (-lam i * t i)) ≤
        ∑ i, Q i * (1 - Real.exp (-lam i *
          max 0 ((1 / lam i) * Real.log (lam i * Q i / μ)))) ∧
      (∑ i, Q i * (1 - Real.exp (-lam i * t i)) =
        ∑ i, Q i * (1 - Real.exp (-lam i *
          max 0 ((1 / lam i) * Real.log (lam i * Q i / μ)))) ↔
        ∀ i, t i = max 0 ((1 / lam i) * Real.log (lam i * Q i / μ))) := by
  set ts : ι → ℝ := fun i => max 0 ((1 / lam i) * Real.log (lam i * Q i / μ)) with hts
  -- tangent-line bounds, termwise, for x ≥ 0
  have hterm : ∀ i x, 0 ≤ x → Q i * (1 - Real.exp (-lam i * x)) ≤
      Q i * (1 - Real.exp (-lam i * ts i)) + μ * (x - ts i) ∧
      (x ≠ ts i → Q i * (1 - Real.exp (-lam i * x)) <
        Q i * (1 - Real.exp (-lam i * ts i)) + μ * (x - ts i)) := by
    intro i x hx
    have hl := hlam i
    have hq := hQ i
    by_cases hr : 0 ≤ (1 / lam i) * Real.log (lam i * Q i / μ)
    · have htsi : ts i = (1 / lam i) * Real.log (lam i * Q i / μ) := by
        simp only [hts]; exact max_eq_right hr
      have hexp : Real.exp (-lam i * ts i) = μ / (lam i * Q i) := by
        have harg : -lam i * ts i = -Real.log (lam i * Q i / μ) := by
          rw [htsi]; field_simp [ne_of_gt hl]
        rw [harg, Real.exp_neg, Real.exp_log (div_pos (mul_pos hl hq) hμ), inv_div]
      have hsplit : Real.exp (-lam i * x) =
          Real.exp (-lam i * ts i) * Real.exp (-lam i * (x - ts i)) := by
        rw [← Real.exp_add]; congr 1; ring
      have hePos : 0 < Real.exp (-lam i * ts i) := Real.exp_pos _
      have hmu : Q i * lam i * Real.exp (-lam i * ts i) = μ := by
        rw [hexp]; field_simp
      have hm' : μ * (x - ts i) = Q i * lam i * Real.exp (-lam i * ts i) * (x - ts i) := by
        rw [hmu]
      refine ⟨?_, fun hne => ?_⟩
      · have h1 := Real.add_one_le_exp (-lam i * (x - ts i))
        rw [hsplit]
        nlinarith [mul_le_mul_of_nonneg_left h1 (mul_nonneg hq.le hePos.le), hm']
      · have hz : -lam i * (x - ts i) ≠ 0 := by
          intro h0
          rcases mul_eq_zero.mp h0 with h1 | h1
          · linarith
          · exact hne (by linarith)
        have h1 := Real.add_one_lt_exp hz
        rw [hsplit]
        nlinarith [mul_lt_mul_of_pos_left h1 (mul_pos hq hePos), hm']
    · push Not at hr
      have htsi : ts i = 0 := by simp only [hts]; exact max_eq_left hr.le
      have hlogneg : Real.log (lam i * Q i / μ) < 0 := by
        by_contra hc
        push Not at hc
        have : 0 ≤ (1 / lam i) * Real.log (lam i * Q i / μ) :=
          mul_nonneg (by positivity) hc
        linarith
      have hlt : lam i * Q i < μ := by
        have := (Real.log_neg_iff (div_pos (mul_pos hl hq) hμ)).mp hlogneg
        rwa [div_lt_one hμ] at this
      rw [htsi]
      have h1 := Real.add_one_le_exp (-lam i * x)
      have h2 : Q i * (1 - Real.exp (-lam i * x)) ≤ Q i * (lam i * x) := by
        nlinarith [mul_le_mul_of_nonneg_left h1 hq.le]
      rw [show Real.exp (-lam i * 0) = 1 by simp]
      refine ⟨?_, fun hne => ?_⟩
      · nlinarith [mul_le_mul_of_nonneg_right hlt.le hx]
      · have hxp : 0 < x := lt_of_le_of_ne hx (Ne.symm hne)
        nlinarith [mul_lt_mul_of_pos_right hlt hxp]
  have hlin : ∑ i, μ * (t i - ts i) = 0 := by
    rw [← Finset.mul_sum, Finset.sum_sub_distrib, ht]
    have : ∑ i, ts i = T := hsum
    rw [this]; ring
  have hle : ∑ i, Q i * (1 - Real.exp (-lam i * t i)) ≤
      ∑ i, (Q i * (1 - Real.exp (-lam i * ts i)) + μ * (t i - ts i)) :=
    Finset.sum_le_sum (fun i _ => (hterm i (t i) (ht0 i)).1)
  rw [Finset.sum_add_distrib, hlin, add_zero] at hle
  refine ⟨hle, ⟨fun heq => ?_, fun h => ?_⟩⟩
  · by_contra hne
    push Not at hne
    obtain ⟨j, hj⟩ := hne
    have hlt : ∑ i, Q i * (1 - Real.exp (-lam i * t i)) <
        ∑ i, (Q i * (1 - Real.exp (-lam i * ts i)) + μ * (t i - ts i)) :=
      Finset.sum_lt_sum (fun i _ => (hterm i (t i) (ht0 i)).1)
        ⟨j, Finset.mem_univ j, (hterm j (t j) (ht0 j)).2 hj⟩
    rw [Finset.sum_add_distrib, hlin, add_zero] at hlt
    exact absurd heq (ne_of_lt hlt)
  · exact Finset.sum_congr rfl (fun i _ => by rw [h i])

end Formal.Physics.AnytimeLockstep
