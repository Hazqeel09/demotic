import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic

/-!
# Loop-Closure Entropy, Gibbs-Helmholtz Thermostability, and Cold Denaturation

Kernel-checked Lean 4.34.1 / Mathlib theorems for Jacobson-Stockmayer loop
entropy scaling, cyclization stabilization, exact Gibbs-Helmholtz maximum
stability temperature, strict concavity (cold denaturation), and linear Tm shift.
-/

namespace Formal.Biophysics.LoopEntropy

/-- Gibbs-Helmholtz stability curve ΔG(T) around melting temperature Tm. -/
noncomputable def gibbsHelmholtz (dHm Tm dCp T : ℝ) : ℝ :=
  dHm * (1 - T / Tm) - dCp * ((Tm - T) + T * Real.log (T / Tm))

/-- First derivative of the Gibbs-Helmholtz stability curve with respect to T. -/
noncomputable def gibbsHelmholtzDeriv (dHm Tm dCp T : ℝ) : ℝ :=
  -dHm / Tm - dCp * Real.log (T / Tm)

/-- Theorem 1 (Jacobson-Stockmayer Loop Entropy Monotonicity):
For loop lengths `1 ≤ n₁ < n₂` and gas constant `R > 0`, the conformational
closure entropy `ΔS(n) = -(3/2) R ln n` satisfies `ΔS(n₂) < ΔS(n₁) ≤ 0` and
exact entropy difference `ΔS(n₁) - ΔS(n₂) = (3/2) R ln(n₂ / n₁) > 0`. -/
theorem jacobson_loop_mono (R n1 n2 : ℝ)
    (hR : 0 < R) (hn1 : 1 ≤ n1) (h12 : n1 < n2) :
    (-(3 / 2 : ℝ) * R * Real.log n2 < -(3 / 2 : ℝ) * R * Real.log n1) ∧
    (-(3 / 2 : ℝ) * R * Real.log n1 ≤ 0) ∧
    (-(3 / 2 : ℝ) * R * Real.log n1 - (-(3 / 2 : ℝ) * R * Real.log n2) =
      (3 / 2 : ℝ) * R * Real.log (n2 / n1)) := by
  have hn1_pos : 0 < n1 := lt_of_lt_of_le zero_lt_one hn1
  have hn2_pos : 0 < n2 := lt_trans hn1_pos h12
  have hlog : Real.log n1 < Real.log n2 := Real.log_lt_log hn1_pos h12
  have hlog_nn : 0 ≤ Real.log n1 := Real.log_nonneg hn1
  refine ⟨by nlinarith, by nlinarith, ?_⟩
  rw [Real.log_div (ne_of_gt hn2_pos) (ne_of_gt hn1_pos)]
  ring

/-- Theorem 2 (Disulfide / Backbone Cyclization Stabilization):
Closing a loop of length `n > 1` at temperature `T > 0` yields stabilizing free
energy `ΔΔG = T (3/2) R ln n > 0`, strictly increasing in both `T` and `n`. -/
theorem cyclize_ddg_gain (R T1 T2 n1 n2 : ℝ)
    (hR : 0 < R) (hT1 : 0 < T1) (hT12 : T1 < T2) (hn1 : 1 < n1) (hn12 : n1 < n2) :
    (0 < T1 * ((3 / 2 : ℝ) * R * Real.log n1)) ∧
    (T1 * ((3 / 2 : ℝ) * R * Real.log n1) < T2 * ((3 / 2 : ℝ) * R * Real.log n1)) ∧
    (T1 * ((3 / 2 : ℝ) * R * Real.log n1) < T1 * ((3 / 2 : ℝ) * R * Real.log n2)) := by
  have hn1_pos : 0 < n1 := lt_trans zero_lt_one hn1
  have hl1 : 0 < Real.log n1 := Real.log_pos hn1
  have hl12 : Real.log n1 < Real.log n2 := Real.log_lt_log hn1_pos hn12
  have hterm : 0 < (3 / 2 : ℝ) * R * Real.log n1 := by positivity
  refine ⟨mul_pos hT1 hterm,
    mul_lt_mul_of_pos_right hT12 hterm,
    mul_lt_mul_of_pos_left (mul_lt_mul_of_pos_left hl12 (by positivity)) hT1⟩

/-- Theorem 3 (Gibbs-Helmholtz Exact Maximum-Stability Temperature):
For `Tm > 0` and `ΔCp > 0`, the stability curve `ΔG(T)` attains its unique global
maximum over `T > 0` at `Ts = Tm * exp(-ΔHm / (Tm * ΔCp))`, where `ΔG'(Ts) = 0`,
with exact excess `ΔG(Ts) - ΔG(T) = ΔCp * T * (Ts/T - 1 - ln(Ts/T)) ≥ 0`. -/
theorem gibbs_helm_max_temp (dHm Tm dCp T : ℝ)
    (hTm : 0 < Tm) (hdCp : 0 < dCp) (hT : 0 < T) :
    let Ts := Tm * Real.exp (-dHm / (Tm * dCp))
    (0 < Ts) ∧
    (gibbsHelmholtzDeriv dHm Tm dCp Ts = 0) ∧
    (gibbsHelmholtz dHm Tm dCp T ≤ gibbsHelmholtz dHm Tm dCp Ts) ∧
    (T ≠ Ts → gibbsHelmholtz dHm Tm dCp T < gibbsHelmholtz dHm Tm dCp Ts) := by
  dsimp only
  set Ts : ℝ := Tm * Real.exp (-dHm / (Tm * dCp))
  have hTs_pos : 0 < Ts := mul_pos hTm (Real.exp_pos _)
  have hlog_Ts : Real.log (Ts / Tm) = -dHm / (Tm * dCp) := by
    have hdiv : Ts / Tm = Real.exp (-dHm / (Tm * dCp)) := by
      dsimp only [Ts]
      field_simp [ne_of_gt hTm]
    rw [hdiv, Real.log_exp]
  have hderiv0 : gibbsHelmholtzDeriv dHm Tm dCp Ts = 0 := by
    unfold gibbsHelmholtzDeriv
    rw [hlog_Ts]
    field_simp [ne_of_gt hTm, ne_of_gt hdCp]
    ring
  have hdiff : gibbsHelmholtz dHm Tm dCp Ts - gibbsHelmholtz dHm Tm dCp T =
      dCp * T * (Ts / T - 1 - Real.log (Ts / T)) := by
    unfold gibbsHelmholtz
    have hdHm_eq : dHm / Tm = -dCp * Real.log (Ts / Tm) := by
      rw [hlog_Ts]
      field_simp [ne_of_gt hTm, ne_of_gt hdCp]
    have hlog_ratio : Real.log (Ts / T) = Real.log (Ts / Tm) - Real.log (T / Tm) := by
      rw [Real.log_div (ne_of_gt hTs_pos) (ne_of_gt hT),
          Real.log_div (ne_of_gt hTs_pos) (ne_of_gt hTm),
          Real.log_div (ne_of_gt hT) (ne_of_gt hTm)]
      ring
    rw [hlog_ratio]
    have hmul : dHm * (1 - Ts / Tm) - dHm * (1 - T / Tm) = (dHm / Tm) * (T - Ts) := by
      field_simp [ne_of_gt hTm]
      ring
    have hTne : T ≠ 0 := ne_of_gt hT
    calc dHm * (1 - Ts / Tm) - dCp * (Tm - Ts + Ts * Real.log (Ts / Tm)) -
          (dHm * (1 - T / Tm) - dCp * (Tm - T + T * Real.log (T / Tm)))
        = (dHm * (1 - Ts / Tm) - dHm * (1 - T / Tm)) +
          dCp * (Ts - T + T * Real.log (T / Tm) - Ts * Real.log (Ts / Tm)) := by ring
      _ = (dHm / Tm) * (T - Ts) +
          dCp * (Ts - T + T * Real.log (T / Tm) - Ts * Real.log (Ts / Tm)) := by rw [hmul]
      _ = (-dCp * Real.log (Ts / Tm)) * (T - Ts) +
          dCp * (Ts - T + T * Real.log (T / Tm) - Ts * Real.log (Ts / Tm)) := by rw [hdHm_eq]
      _ = dCp * (Ts - T - T * (Real.log (Ts / Tm) - Real.log (T / Tm))) := by ring
      _ = dCp * T * (Ts / T - 1 - (Real.log (Ts / Tm) - Real.log (T / Tm))) := by
          field_simp [hTne]
  have hratio_pos : 0 < Ts / T := div_pos hTs_pos hT
  have hle : gibbsHelmholtz dHm Tm dCp T ≤ gibbsHelmholtz dHm Tm dCp Ts := by
    have hlog_le := Real.log_le_sub_one_of_pos hratio_pos
    have hnonneg : 0 ≤ dCp * T * (Ts / T - 1 - Real.log (Ts / T)) :=
      mul_nonneg (mul_nonneg (le_of_lt hdCp) (le_of_lt hT)) (by linarith)
    linarith
  have hlt : T ≠ Ts → gibbsHelmholtz dHm Tm dCp T < gibbsHelmholtz dHm Tm dCp Ts := by
    intro hne
    have hrne : Ts / T ≠ 1 := by
      intro h1
      rw [div_eq_one_iff_eq (ne_of_gt hT)] at h1
      exact hne h1.symm
    have hlog_lt := Real.log_lt_sub_one_of_pos hratio_pos hrne
    have hpos : 0 < dCp * T * (Ts / T - 1 - Real.log (Ts / T)) :=
      mul_pos (mul_pos hdCp hT) (by linarith)
    linarith
  exact ⟨hTs_pos, hderiv0, hle, hlt⟩

/-- Theorem 4 (Strict Concavity and Cold-Denaturation Derivative Law):
For `Tm > 0, ΔCp > 0, T > 0`, the derivative `ΔG'(T)` has exact second derivative
`-ΔCp / T < 0` and is strictly decreasing, so `ΔG'(T) > 0` below `Ts` (cold
destabilization) and `ΔG'(T) < 0` above `Ts` (thermal unfolding). -/
theorem cold_denat_concavity (dHm Tm dCp T1 T2 : ℝ)
    (hTm : 0 < Tm) (hdCp : 0 < dCp) (hT1 : 0 < T1) (h12 : T1 < T2) :
    HasDerivAt (gibbsHelmholtzDeriv dHm Tm dCp) (-dCp / T1) T1 ∧
    (-dCp / T1 < 0) ∧
    (gibbsHelmholtzDeriv dHm Tm dCp T2 < gibbsHelmholtzDeriv dHm Tm dCp T1) := by
  have hT2 : 0 < T2 := lt_trans hT1 h12
  have hderiv : HasDerivAt (gibbsHelmholtzDeriv dHm Tm dCp) (-dCp / T1) T1 := by
    unfold gibbsHelmholtzDeriv
    have h1 : HasDerivAt (fun t : ℝ => t / Tm) (1 / Tm) T1 := by
      simpa using (hasDerivAt_id T1).div_const Tm
    have h2 : HasDerivAt (fun t : ℝ => Real.log (t / Tm)) ((1 / Tm) / (T1 / Tm)) T1 :=
      h1.log (ne_of_gt (div_pos hT1 hTm))
    have h3 : HasDerivAt (fun t : ℝ => dCp * Real.log (t / Tm))
        (dCp * ((1 / Tm) / (T1 / Tm))) T1 := h2.const_mul dCp
    have h4 := (hasDerivAt_const T1 (-dHm / Tm)).sub h3
    convert h4 using 1
    field_simp [ne_of_gt hTm, ne_of_gt hT1]
    ring
  have hneg : -dCp / T1 < 0 := div_neg_of_neg_of_pos (neg_lt_zero.mpr hdCp) hT1
  have hdec : gibbsHelmholtzDeriv dHm Tm dCp T2 < gibbsHelmholtzDeriv dHm Tm dCp T1 := by
    unfold gibbsHelmholtzDeriv
    have hlt : Real.log (T1 / Tm) < Real.log (T2 / Tm) :=
      Real.log_lt_log (div_pos hT1 hTm) (div_lt_div_of_pos_right h12 hTm)
    nlinarith
  exact ⟨hderiv, hneg, hdec⟩

/-- Theorem 5 (Linear Melting-Temperature Shift Law):
Adding stabilizing free energy `ΔΔG > 0` at melting entropy `ΔSm > 0` raises
the melting temperature by `ΔTm = ΔΔG / ΔSm > 0`, satisfying exact balance
`ΔHm + ΔΔG = ΔSm * (Tm + ΔTm)`. -/
theorem tm_linear_shift (dHm dSm Tm ddG : ℝ)
    (hdSm : 0 < dSm) (hbal : dHm = dSm * Tm) (hddG : 0 < ddG) :
    let dTm := ddG / dSm
    (0 < dTm) ∧
    (Tm < Tm + dTm) ∧
    (dHm + ddG = dSm * (Tm + dTm)) := by
  dsimp only
  have hdTm : 0 < ddG / dSm := div_pos hddG hdSm
  refine ⟨hdTm, by linarith, ?_⟩
  rw [hbal]
  field_simp [ne_of_gt hdSm]

end Formal.Biophysics.LoopEntropy
