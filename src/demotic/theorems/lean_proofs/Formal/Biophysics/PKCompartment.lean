import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# One-compartment IV-bolus repeated dosing: accumulation, loading dose, interval condition, AUC

Textbook linear one-compartment pharmacokinetics (e.g. Gibaldi and Perrier, *Pharmacokinetics*,
2nd ed., 1982, ch. 3; Rowland and Tozer, *Clinical Pharmacokinetics and Pharmacodynamics*).
Modelling assumptions (taken as definitions or hypotheses, not derived from physiology):
instantaneous IV bolus into a single well-mixed volume `V`, first-order elimination at rate `k`,
equal doses `D` at interval `τ`, `r = exp(-kτ)`. Nothing here is a clinical or dosing claim.

1. `bolus_accumulation`: if the post-dose concentrations satisfy `p 0 = 0`,
   `p (n+1) = p n * r + D/V`, then `p n = (D/V)(1-r^n)/(1-r) < C_ss = (D/V)/(1-r)`,
   and the steady-state peak/trough ratio is `exp(kτ)`.
2. `loading_dose_steady_state`: `D_L = D/(1-r)` gives `D_L/V = C_ss`, and `C_ss r + D/V = C_ss`.
3. `therapeutic_interval_iff`, `therapeutic_dose_interval`: for `0 < C_eff < C_tox`, a dose
   with steady-state trough `≥ C_eff` and peak `≤ C_tox` exists iff `τ ≤ ln(C_tox/C_eff)/k`;
   the admissible doses form the interval `C_eff V (1-r)/r ≤ D ≤ C_tox V (1-r)`.
4. `half_life_accumulation`: if `nτ = m t_half`, the `n`-th peak is the fraction
   `1 - (1/2)^m` of `C_ss`; `m = 5` gives `31/32`.
5. `steady_state_auc_integral`: `∫_0^τ C_ss e^{-kt} dt = D/(kV)`, independent of `τ`.
-/

namespace Formal.Biophysics.PKCompartment

open scoped BigOperators

/-- **Theorem 1 (accumulation under repeated bolus dosing).**
Let `D, V, k, τ > 0`, `r = exp(-kτ)`, `C₀ = D/V`, `C_ss = C₀/(1-r)`. If `p : ℕ → ℝ` is the
sequence of post-dose concentrations with `p 0 = 0` and `p (n+1) = p n * r + C₀` (decay over one
interval, then one bolus), then for all `n`: `0 < r < 1`, `p n = C₀ (1 - r^n)/(1 - r)`,
`p n < C_ss`, and `C_ss / (C_ss r) = exp(kτ)`. -/
theorem bolus_accumulation {D V k τ : ℝ}
    (hD : 0 < D) (hV : 0 < V) (hk : 0 < k) (hτ : 0 < τ) (p : ℕ → ℝ)
    (hp0 : p 0 = 0) (hrec : ∀ n, p (n + 1) = p n * Real.exp (-(k * τ)) + D / V) (n : ℕ) :
    let r : ℝ := Real.exp (-(k * τ))
    let C0 : ℝ := D / V
    let Css : ℝ := C0 / (1 - r)
    0 < r ∧ r < 1 ∧ p n = C0 * (1 - r ^ n) / (1 - r) ∧ p n < Css ∧
      Css / (Css * r) = Real.exp (k * τ) := by
  intro r C0 Css
  have hr0 : 0 < r := Real.exp_pos _
  have hr1 : r < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have h1mr : 0 < 1 - r := sub_pos.mpr hr1
  have hC0 : 0 < C0 := div_pos hD hV
  have hCss : 0 < Css := div_pos hC0 h1mr
  have hclosed : ∀ m : ℕ, p m * (1 - r) = C0 * (1 - r ^ m) := by
    intro m
    induction m with
    | zero => simp [hp0]
    | succ m ih =>
      rw [hrec m]
      have : (p m * r + C0) * (1 - r) = p m * (1 - r) * r + C0 * (1 - r) := by ring
      rw [this, ih]; ring
  have hsum_eq : p n = C0 * (1 - r ^ n) / (1 - r) :=
    eq_div_of_mul_eq (ne_of_gt h1mr) (hclosed n)
  have hlt : p n < Css := by
    rw [hsum_eq]
    dsimp [Css]
    have hpow : 0 < r ^ n := pow_pos hr0 n
    apply div_lt_div_of_pos_right _ h1mr
    nlinarith
  have hratio : Css / (Css * r) = Real.exp (k * τ) := by
    rw [div_mul_eq_div_div, div_self (ne_of_gt hCss)]
    dsimp [r]
    rw [Real.exp_neg]
    field_simp [ne_of_gt (Real.exp_pos (k * τ))]
  exact ⟨hr0, hr1, hsum_eq, hlt, hratio⟩

/-- **Theorem 2 (loading dose).**
Setting loading dose `D_L = D / (1 - exp(-k * τ))` yields `D_L / V = C_ss` immediately on dose 1,
and every subsequent maintenance dose `D` preserves `C_ss * exp(-k * τ) + D / V = C_ss`. -/
theorem loading_dose_steady_state {D V k τ : ℝ} (hV : 0 < V) (hk : 0 < k) (hτ : 0 < τ) :
    let r : ℝ := Real.exp (-(k * τ))
    let Css : ℝ := (D / V) / (1 - r)
    let DL : ℝ := D / (1 - r)
    DL / V = Css ∧ Css * r + D / V = Css := by
  intro r Css DL
  have h1mr : 1 - r ≠ 0 := ne_of_gt (sub_pos.mpr (Real.exp_lt_one_iff.mpr (by nlinarith)))
  refine ⟨?_, ?_⟩
  · dsimp [DL, Css]; field_simp [ne_of_gt hV, h1mr]
  · dsimp [Css]; field_simp [ne_of_gt hV, h1mr]; ring

/-- **Theorem 3 (interval condition for a concentration window).**
For therapeutic bounds `0 < C_eff < C_tox`, elimination rate `k > 0`, and interval `τ > 0`:
there exists a maintenance dose `D > 0` keeping steady-state trough `≥ C_eff` and peak `≤ C_tox`
(i.e. `C_eff ≤ Css * exp(-k * τ)` and `Css ≤ C_tox`) if and only if
`τ ≤ Real.log (C_tox / C_eff) / k`. -/
theorem therapeutic_interval_iff {Ceff Ctox k τ V : ℝ}
    (hCe : 0 < Ceff) (hCt : Ceff < Ctox) (hk : 0 < k) (hτ : 0 < τ) (hV : 0 < V) :
    let r : ℝ := Real.exp (-(k * τ))
    (∃ D : ℝ, 0 < D ∧ Ceff ≤ ((D / V) / (1 - r)) * r ∧ (D / V) / (1 - r) ≤ Ctox) ↔
      τ ≤ Real.log (Ctox / Ceff) / k := by
  intro r
  have hr0 : 0 < r := Real.exp_pos _
  have hr1 : r < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have h1mr : 0 < 1 - r := sub_pos.mpr hr1
  constructor
  · rintro ⟨D, _, htrough, hpeak⟩
    have hcr : Ceff ≤ Ctox * r := le_trans htrough (mul_le_mul_of_nonneg_right hpeak (le_of_lt hr0))
    have hdiv : Ceff / Ctox ≤ r := (div_le_iff₀ (by linarith)).mpr (by linarith)
    have hlog := Real.log_le_log (div_pos hCe (by linarith)) hdiv
    dsimp [r] at hlog
    rw [Real.log_exp] at hlog
    have hinv : Real.log (Ctox / Ceff) = -Real.log (Ceff / Ctox) := by
      rw [Real.log_div (by linarith) (ne_of_gt hCe), Real.log_div (ne_of_gt hCe) (by linarith)]
      ring
    rw [le_div_iff₀ hk, hinv]
    linarith
  · intro htau
    have hkt : k * τ ≤ Real.log (Ctox / Ceff) := by
      have h1 := (le_div_iff₀ hk).mp htau
      linarith
    have hinv : Real.log (Ceff / Ctox) ≤ -(k * τ) := by
      have : Real.log (Ceff / Ctox) = -Real.log (Ctox / Ceff) := by
        rw [Real.log_div (ne_of_gt hCe) (by linarith), Real.log_div (by linarith) (ne_of_gt hCe)]
        ring
      linarith
    have hexp : Ceff / Ctox ≤ r := by
      calc Ceff / Ctox = Real.exp (Real.log (Ceff / Ctox)) :=
            (Real.exp_log (div_pos hCe (by linarith))).symm
        _ ≤ Real.exp (-(k * τ)) := Real.exp_le_exp.mpr hinv
    refine ⟨Ctox * V * (1 - r), mul_pos (mul_pos (by linarith) hV) h1mr, ?_, ?_⟩
    · have hcss : (Ctox * V * (1 - r) / V) / (1 - r) = Ctox := by
        field_simp [ne_of_gt hV, ne_of_gt h1mr]
      rw [hcss]
      have hmul := (div_le_iff₀ (by linarith)).mp hexp
      linarith
    · have hcss : (Ctox * V * (1 - r) / V) / (1 - r) = Ctox := by
        field_simp [ne_of_gt hV, ne_of_gt h1mr]
      rw [hcss]

/-- **Theorem 3b (admissible doses).** For `0 < C_eff < C_tox`, a dose `D` satisfies
`C_eff ≤ C_ss r` and `C_ss ≤ C_tox` (with `C_ss = (D/V)/(1-r)`) iff
`C_eff V (1-r) / r ≤ D ≤ C_tox V (1-r)`. -/
theorem therapeutic_dose_interval {Ceff Ctox k τ V D : ℝ}
    (hCe : 0 < Ceff) (hk : 0 < k) (hτ : 0 < τ) (hV : 0 < V) :
    let r : ℝ := Real.exp (-(k * τ))
    (Ceff ≤ ((D / V) / (1 - r)) * r ∧ (D / V) / (1 - r) ≤ Ctox) ↔
      Ceff * V * (1 - r) / r ≤ D ∧ D ≤ Ctox * V * (1 - r) := by
  intro r
  have hr0 : 0 < r := Real.exp_pos _
  have hr1 : r < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have h1mr : 0 < 1 - r := sub_pos.mpr hr1
  have e : ((D / V) / (1 - r)) = D / (V * (1 - r)) := by
    rw [div_div]
  rw [e, div_mul_eq_mul_div, le_div_iff₀ (mul_pos hV h1mr), div_le_iff₀ (mul_pos hV h1mr),
    div_le_iff₀ hr0]
  constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> nlinarith

/-- **Theorem 4 (half-lives and accumulation).** With `t_half = ln 2 / k` and `r = exp(-kτ)`:
if `n τ = m t_half` (`n m : ℕ`) then `1 - r^n = 1 - (1/2)^m`, i.e. the `n`-th peak is that
fraction of `C_ss` by Theorem 1. For `m = 5` the fraction is `31/32`. -/
theorem half_life_accumulation {k τ : ℝ} (hk : 0 < k) (n m : ℕ)
    (hnm : (n : ℝ) * τ = (m : ℝ) * (Real.log 2 / k)) :
    1 - Real.exp (-(k * τ)) ^ n = 1 - (1 / 2 : ℝ) ^ m ∧
      (m = 5 → 1 - Real.exp (-(k * τ)) ^ n = 31 / 32) := by
  have hpow : Real.exp (-(k * τ)) ^ n = (1 / 2 : ℝ) ^ m := by
    rw [← Real.exp_nat_mul]
    have harg : (n : ℝ) * -(k * τ) = (m : ℝ) * (-Real.log 2) := by
      have : k * ((n : ℝ) * τ) = (m : ℝ) * Real.log 2 := by
        rw [hnm]; field_simp
      linarith
    rw [harg, Real.exp_nat_mul, Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 2), one_div]
  refine ⟨by rw [hpow], ?_⟩
  rintro rfl
  rw [hpow]; norm_num

/-- **Theorem 5 (steady-state AUC over one interval).** For `k, V > 0`, `τ > 0`, and
steady-state concentration `C(t) = C_ss exp(-k t)` on `[0, τ]` with `C_ss = (D/V)/(1-exp(-kτ))`:
`∫_0^τ C(t) dt = D / (k V)` (= `D / CL`, `CL = kV`), for every `τ > 0`. -/
theorem steady_state_auc_integral {D V k τ : ℝ} (hV : 0 < V) (hk : 0 < k) (hτ : 0 < τ) :
    let r : ℝ := Real.exp (-(k * τ))
    let Css : ℝ := (D / V) / (1 - r)
    (∫ t in (0 : ℝ)..τ, Css * Real.exp (-(k * t))) = D / (k * V) := by
  intro r Css
  have h1mr : 1 - r ≠ 0 := ne_of_gt (sub_pos.mpr (Real.exp_lt_one_iff.mpr (by nlinarith)))
  have hderiv : ∀ t ∈ Set.uIcc (0 : ℝ) τ,
      HasDerivAt (fun t : ℝ => -(Css / k) * Real.exp (-(k * t))) (Css * Real.exp (-(k * t))) t := by
    intro t _
    have h1 : HasDerivAt (fun t : ℝ => -(k * t)) (-k) t := by
      have h0 := ((hasDerivAt_id t).const_mul k).neg
      convert h0 using 1
      · ext y; simp
      · simp
    have h2 := (h1.exp).const_mul (-(Css / k))
    convert h2 using 1
    field_simp [ne_of_gt hk]
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt hderiv
    (by apply Continuous.intervalIntegrable; fun_prop)]
  simp only [mul_zero, neg_zero, Real.exp_zero]
  have h1mr' : (1 - Real.exp (-(k * τ))) ≠ 0 := h1mr
  dsimp only [Css, r]
  field_simp [ne_of_gt hV, ne_of_gt hk, h1mr']
  ring

end Formal.Biophysics.PKCompartment
