import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Multi-Dose Pharmacokinetic Steady-State Accumulation, Loading Doses, and Therapeutic Windows

Five exact linear-compartment clinical-pharmacokinetics theorems:
1. `multidose_ss_exact`: Repeated IV bolus dose `D > 0` into volume `V > 0` every interval `τ > 0`
   with decay `r = exp(-k τ) ∈ (0, 1)` gives exact `n`-th peak `C_max(n) = (D / V) * (1 - r^n) / (1 - r)`,
   strictly below steady-state peak `C_ss = (D / V) / (1 - r)`, with exact peak-to-trough ratio `exp(k τ)`.
2. `loading_dose_ss`: Setting loading dose `D_L = D / (1 - exp(-k τ))` attains exact steady-state
   peak `C_ss` on the very first dose and maintains exact invariance `C_ss * r + D / V = C_ss`.
3. `therapeutic_tau_wall`: Keeping steady-state peaks `≤ C_tox` and troughs `≥ C_eff`
   (`0 < C_eff < C_tox`) admits a valid dose `D > 0` iff dosing interval obeys
   `τ ≤ (1 / k) * ln(C_tox / C_eff)`.
4. `half_life_attainment`: Elimination half-life `t_{1/2} = ln 2 / k` gives exact decay
   `exp(-k * (m * t_{1/2})) = (1 / 2)^m`, reaching steady-state fraction `1 - (1 / 2)^m`
   (`= 31 / 32` at `m = 5`).
5. `clearance_auc_invar`: Single-interval steady-state `AUC_τ = C_ss * (1 - r) / k` equals
   `D / (k * V) = D / CL` independently of dosing interval `τ`, while `C_avg = AUC_τ / τ = D / (CL * τ)`.
-/

namespace Formal.Biophysics.PKCompartment

open scoped BigOperators

/-- **Theorem 1 (Multi-Dose Geometric Accumulation & Exact Steady-State Peak/Trough Ratio).**
For dose `D > 0`, volume `V > 0`, elimination rate `k > 0`, dosing interval `τ > 0`, let
`r = exp(-k * τ) ∈ (0, 1)` and `C₀ = D / V`. Then for every `n : ℕ`:
(a) Exact `n`-dose geometric peak: `∑ j ∈ Finset.range n, C₀ * r^j = C₀ * (1 - r^n) / (1 - r)`;
(b) Strictly below steady-state peak `C_ss = C₀ / (1 - r)`;
(c) Exact steady-state peak-to-trough ratio `C_ss / (C_ss * r) = exp(k * τ)`. -/
theorem multidose_ss_exact {D V k τ : ℝ}
    (hD : 0 < D) (hV : 0 < V) (hk : 0 < k) (hτ : 0 < τ) (n : ℕ) :
    let r : ℝ := Real.exp (-(k * τ))
    let C0 : ℝ := D / V
    let Css : ℝ := C0 / (1 - r)
    0 < r ∧ r < 1 ∧
      (∑ j ∈ Finset.range n, C0 * r ^ j) = C0 * (1 - r ^ n) / (1 - r) ∧
      C0 * (1 - r ^ n) / (1 - r) < Css ∧
      Css / (Css * r) = Real.exp (k * τ) := by
  intro r C0 Css
  have hr0 : 0 < r := Real.exp_pos _
  have hr1 : r < 1 := Real.exp_lt_one_iff.mpr (by nlinarith)
  have h1mr : 0 < 1 - r := sub_pos.mpr hr1
  have hC0 : 0 < C0 := div_pos hD hV
  have hCss : 0 < Css := div_pos hC0 h1mr
  have hgeom : (∑ j ∈ Finset.range n, C0 * r ^ j) * (1 - r) = C0 * (1 - r ^ n) := by
    induction n with
    | zero => simp
    | succ m ih =>
      rw [Finset.sum_range_succ, add_mul, ih]
      ring
  have hsum_eq : (∑ j ∈ Finset.range n, C0 * r ^ j) = C0 * (1 - r ^ n) / (1 - r) :=
    eq_div_of_mul_eq (ne_of_gt h1mr) hgeom
  have hlt : C0 * (1 - r ^ n) / (1 - r) < Css := by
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

/-- **Theorem 2 (Exact Loading Dose Instant Steady-State Attainment & Invariance).**
Setting loading dose `D_L = D / (1 - exp(-k * τ))` yields `D_L / V = C_ss` immediately on dose 1,
and every subsequent maintenance dose `D` preserves `C_ss * exp(-k * τ) + D / V = C_ss`. -/
theorem loading_dose_ss {D V k τ : ℝ} (hV : 0 < V) (hk : 0 < k) (hτ : 0 < τ) :
    let r : ℝ := Real.exp (-(k * τ))
    let Css : ℝ := (D / V) / (1 - r)
    let DL : ℝ := D / (1 - r)
    DL / V = Css ∧ Css * r + D / V = Css := by
  intro r Css DL
  have h1mr : 1 - r ≠ 0 := ne_of_gt (sub_pos.mpr (Real.exp_lt_one_iff.mpr (by nlinarith)))
  refine ⟨?_, ?_⟩
  · dsimp [DL, Css]; field_simp [ne_of_gt hV, h1mr]
  · dsimp [Css]; field_simp [ne_of_gt hV, h1mr]; ring

/-- **Theorem 3 (Maximum Safe Dosing-Interval Therapeutic Window Wall).**
For therapeutic bounds `0 < C_eff < C_tox`, elimination rate `k > 0`, and interval `τ > 0`:
there exists a maintenance dose `D > 0` keeping steady-state trough `≥ C_eff` and peak `≤ C_tox`
(i.e. `C_eff ≤ Css * exp(-k * τ)` and `Css ≤ C_tox`) if and only if
`τ ≤ Real.log (C_tox / C_eff) / k`. -/
theorem therapeutic_tau_wall {Ceff Ctox k τ V : ℝ}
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

/-- **Theorem 4 (Exact Half-Life Decay Law and 5-Half-Life Steady-State Rule).**
For elimination rate `k > 0` and half-life `t_half = ln 2 / k`:
(a) After `m : ℕ` half-lives, `exp(-k * (m * t_half)) = (1 / 2)^m`;
(b) Steady-state attainment after 5 half-lives equals `1 - exp(-k * (5 * t_half)) = 31 / 32`. -/
theorem half_life_attainment {k : ℝ} (hk : 0 < k) (m : ℕ) :
    let thalf : ℝ := Real.log 2 / k
    Real.exp (-(k * ((m : ℝ) * thalf))) = (1 / 2 : ℝ) ^ m ∧
      1 - Real.exp (-(k * ((5 : ℝ) * thalf))) = 31 / 32 := by
  intro thalf
  have hdec : ∀ n : ℕ, Real.exp (-(k * ((n : ℝ) * thalf))) = (1 / 2 : ℝ) ^ n := by
    intro n
    have harg : -(k * ((n : ℝ) * thalf)) = (n : ℝ) * (-Real.log 2) := by
      dsimp [thalf]; field_simp [ne_of_gt hk]
    rw [harg, Real.exp_nat_mul, Real.exp_neg, Real.exp_log (by norm_num : (0 : ℝ) < 2), one_div]
  refine ⟨hdec m, ?_⟩
  have h5 := hdec 5
  norm_num at h5
  linarith

/-- **Theorem 5 (Steady-State Interval AUC Invariance & Clearance Law).**
For `CL = k * V`, steady-state peak `C_ss = (D / V) / (1 - exp(-k * τ))`, and single-interval
area `AUC_τ = C_ss * (1 - exp(-k * τ)) / k`:
(a) `AUC_τ = D / CL` (exact invariance to dosing interval `τ`!);
(b) Average steady-state concentration `AUC_τ / τ = D / (CL * τ)`. -/
theorem clearance_auc_invar {D V k τ : ℝ} (hV : 0 < V) (hk : 0 < k) (hτ : 0 < τ) :
    let r : ℝ := Real.exp (-(k * τ))
    let Css : ℝ := (D / V) / (1 - r)
    let CL : ℝ := k * V
    let AUCtau : ℝ := Css * (1 - r) / k
    AUCtau = D / CL ∧ AUCtau / τ = D / (CL * τ) := by
  intro r Css CL AUCtau
  have h1mr : 1 - r ≠ 0 := ne_of_gt (sub_pos.mpr (Real.exp_lt_one_iff.mpr (by nlinarith)))
  have hauc : AUCtau = D / CL := by
    dsimp [AUCtau, Css, CL]
    field_simp [ne_of_gt hV, ne_of_gt hk, h1mr]
  refine ⟨hauc, ?_⟩
  rw [hauc, div_div]

end Formal.Biophysics.PKCompartment
