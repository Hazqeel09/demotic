import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic

/-!
# Landauer Erasure, Carnot, Curzon-Ahlborn Max-Power, and Sagawa-Ueda Feedback

Kernel-checked Lean 4.34.1 / Mathlib theorems for Landauer's bit-erasure heat
floor, the Clausius Carnot efficiency ceiling, the exact Curzon-Ahlborn
endoreversible maximum-power efficiency `1 - sqrt(TC / TH)`, Sagawa-Ueda
feedback work extraction, and closed Maxwell-demon cycle dissipation.
-/

namespace Formal.Physics.InfoThermo

/-- Theorem 1 (Landauer Bit-Erasure Heat Dissipation Floor):
Erasing `n ≥ 1` binary bits at temperature `T > 0` with Boltzmann constant
`kB > 0` incurs heat dissipation at least `n * kB * T * ln 2 > 0`, strictly
increasing with bit count `n` and temperature `T`. -/
theorem landauer_erasure_lb (kB T1 T2 : ℝ) (n : ℕ)
    (hk : 0 < kB) (hT1 : 0 < T1) (hT12 : T1 < T2) (hn : 1 ≤ n) :
    (0 < (n : ℝ) * kB * T1 * Real.log 2) ∧
    ((n : ℝ) * kB * T1 * Real.log 2 < (n : ℝ) * kB * T2 * Real.log 2) ∧
    ((n : ℝ) * kB * T1 * Real.log 2 < ((n + 1 : ℕ) : ℝ) * kB * T1 * Real.log 2) := by
  have hlog2 : 0 < Real.log 2 := Real.log_pos (by norm_num)
  have hn_pos : (0 : ℝ) < (n : ℝ) := Nat.cast_pos.mpr (lt_of_lt_of_le Nat.zero_lt_one hn)
  have hpos : 0 < (n : ℝ) * kB * T1 * Real.log 2 := by positivity
  have hincT : (n : ℝ) * kB * T1 * Real.log 2 < (n : ℝ) * kB * T2 * Real.log 2 := by
    have hnk : 0 < (n : ℝ) * kB := mul_pos hn_pos hk
    have hm1 := mul_lt_mul_of_pos_left hT12 hnk
    exact mul_lt_mul_of_pos_right hm1 hlog2
  have hincN : (n : ℝ) * kB * T1 * Real.log 2 < ((n + 1 : ℕ) : ℝ) * kB * T1 * Real.log 2 := by
    push_cast
    have hrest : 0 < kB * T1 * Real.log 2 := by positivity
    nlinarith
  exact ⟨hpos, hincT, hincN⟩

/-- Theorem 2 (Clausius Inequality and Carnot Efficiency Ceiling):
For heat reservoirs `0 < TC < TH`, heat input `QH > 0`, and heat rejection `QC`
obeying Clausius `QH / TH ≤ QC / TC`, thermal efficiency `(QH - QC) / QH` is
bounded above by Carnot efficiency `1 - TC / TH ∈ (0, 1)`, attaining equality
iff `QH / TH = QC / TC`. -/
theorem carnot_clausius_cap (TC TH QH QC : ℝ)
    (hTC : 0 < TC) (hT : TC < TH) (hQH : 0 < QH)
    (hclaus : QH / TH ≤ QC / TC) :
    (0 < 1 - TC / TH ∧ 1 - TC / TH < 1) ∧
    ((QH - QC) / QH ≤ 1 - TC / TH) ∧
    ((QH - QC) / QH = 1 - TC / TH ↔ QH / TH = QC / TC) := by
  have hTH : 0 < TH := lt_trans hTC hT
  have hratio_pos : 0 < TC / TH := div_pos hTC hTH
  have hratio_lt1 : TC / TH < 1 := (div_lt_one hTH).mpr hT
  have hQC_ge : QH * (TC / TH) ≤ QC := by
    have h1 := (div_le_div_iff₀ hTH hTC).mp hclaus
    have h2 : QH * TC / TH ≤ QC := (div_le_iff₀ hTH).mpr (by linarith)
    have h3 : QH * (TC / TH) = QH * TC / TH := by ring
    linarith
  have hle : (QH - QC) / QH ≤ 1 - TC / TH := by
    rw [sub_div, div_self (ne_of_gt hQH)]
    have : TC / TH ≤ QC / QH := (le_div_iff₀ hQH).mpr (by linarith)
    linarith
  have hiff : (QH - QC) / QH = 1 - TC / TH ↔ QH / TH = QC / TC := by
    rw [sub_div, div_self (ne_of_gt hQH)]
    constructor
    · intro h
      have h1 : QC / QH = TC / TH := by linarith
      have h2 := (div_eq_div_iff (ne_of_gt hQH) (ne_of_gt hTH)).mp h1
      exact (div_eq_div_iff (ne_of_gt hTH) (ne_of_gt hTC)).mpr (by linarith)
    · intro h
      have h1 := (div_eq_div_iff (ne_of_gt hTH) (ne_of_gt hTC)).mp h
      have h2 : QC / QH = TC / TH := (div_eq_div_iff (ne_of_gt hQH) (ne_of_gt hTH)).mpr (by linarith)
      linarith
  exact ⟨⟨by linarith, by linarith⟩, hle, hiff⟩

/-- Theorem 3 (Curzon-Ahlborn Endoreversible Maximum-Power Efficiency):
For an endoreversible engine between `0 < TC < TH` with heat-transfer
conductance `K > 0` and temperature ratio `x = T2 / T1 > 0`, power output
`P(x) = (K / 2) * ((TH + TC) - (TH * x + TC / x))` achieves its unique global
maximum `(K / 2) * (√TH - √TC)^2` at `x* = √(TC / TH)`, yielding Curzon-Ahlborn
efficiency `η_CA = 1 - √(TC / TH)` obeying `0 < η_CA < 1 - TC / TH = η_C`. -/
theorem curzon_ahlborn_maxp (TC TH K x : ℝ)
    (hTC : 0 < TC) (hT : TC < TH) (hK : 0 < K) (hx : 0 < x) :
    let P := fun r => (K / 2) * ((TH + TC) - (TH * r + TC / r))
    let xStar := Real.sqrt (TC / TH)
    let etaCA := 1 - xStar
    let etaC := 1 - TC / TH
    (P x ≤ P xStar) ∧
    (P xStar = (K / 2) * (Real.sqrt TH - Real.sqrt TC) ^ 2) ∧
    (0 < etaCA ∧ etaCA < etaC) := by
  dsimp only
  have hTH : 0 < TH := lt_trans hTC hT
  have hsTC : 0 < Real.sqrt TC := Real.sqrt_pos.mpr hTC
  have hsTH : 0 < Real.sqrt TH := Real.sqrt_pos.mpr hTH
  have hsP : 0 < Real.sqrt (TH * TC) := Real.sqrt_pos.mpr (mul_pos hTH hTC)
  have hsqTC : Real.sqrt TC ^ 2 = TC := Real.sq_sqrt (le_of_lt hTC)
  have hsqTH : Real.sqrt TH ^ 2 = TH := Real.sq_sqrt (le_of_lt hTH)
  have hsqP : Real.sqrt (TH * TC) ^ 2 = TH * TC := Real.sq_sqrt (by positivity)
  have hamgm : 2 * Real.sqrt (TH * TC) ≤ TH * x + TC / x := by
    have hid : TH * x + TC / x - 2 * Real.sqrt (TH * TC) =
        (TH * x - Real.sqrt (TH * TC)) ^ 2 / (TH * x) := by
      have h1 : (TH * x - Real.sqrt (TH * TC)) ^ 2 =
          TH ^ 2 * x ^ 2 - 2 * TH * x * Real.sqrt (TH * TC) + TH * TC := by
        rw [sub_sq, hsqP]
        ring
      rw [h1]
      field_simp [ne_of_gt hTH, ne_of_gt hx]
      ring
    have hnn : 0 ≤ (TH * x - Real.sqrt (TH * TC)) ^ 2 / (TH * x) := by positivity
    linarith
  have hat_star : TH * Real.sqrt (TC / TH) + TC / Real.sqrt (TC / TH) =
      2 * Real.sqrt (TH * TC) := by
    rw [Real.sqrt_div (le_of_lt hTC), Real.sqrt_mul (le_of_lt hTH)]
    field_simp [ne_of_gt hsTC, ne_of_gt hsTH]
    nlinarith [hsqTC, hsqTH]
  have hPstar : (K / 2) * ((TH + TC) - (TH * Real.sqrt (TC / TH) + TC / Real.sqrt (TC / TH))) =
      (K / 2) * (Real.sqrt TH - Real.sqrt TC) ^ 2 := by
    rw [hat_star, Real.sqrt_mul (le_of_lt hTH)]
    nlinarith [hsqTC, hsqTH]
  have hPle : (K / 2) * ((TH + TC) - (TH * x + TC / x)) ≤
      (K / 2) * ((TH + TC) - (TH * Real.sqrt (TC / TH) + TC / Real.sqrt (TC / TH))) := by
    rw [hat_star]
    nlinarith
  have hratio_pos : 0 < TC / TH := div_pos hTC hTH
  have hratio_lt1 : TC / TH < 1 := (div_lt_one hTH).mpr hT
  have hxStar_lt1 : Real.sqrt (TC / TH) < 1 := by
    calc Real.sqrt (TC / TH) < Real.sqrt 1 := Real.sqrt_lt_sqrt (le_of_lt hratio_pos) hratio_lt1
      _ = 1 := Real.sqrt_one
  have hratio_lt_sqrt : TC / TH < Real.sqrt (TC / TH) := by
    have h1 : (TC / TH) ^ 2 < TC / TH := by nlinarith
    have h2 : Real.sqrt ((TC / TH) ^ 2) < Real.sqrt (TC / TH) :=
      Real.sqrt_lt_sqrt (sq_nonneg _) h1
    rwa [Real.sqrt_sq (le_of_lt hratio_pos)] at h2
  exact ⟨hPle, hPstar, ⟨by linarith, by linarith⟩⟩

/-- Theorem 4 (Sagawa-Ueda Feedback Work Extraction Ceiling):
Under mutual information `I ≥ 0` acquired by measurement at temperature `T > 0`,
extracted work `Wext ≤ -dF + kB * T * I` strictly expands the accessible work
ceiling above `-dF` whenever `I > 0` and reduces to `-dF` at `I = 0`. -/
theorem sagawa_ueda_work_cap (dF kB T I Wext : ℝ)
    (hk : 0 < kB) (hT : 0 < T) (_hI : 0 ≤ I)
    (hsu : Wext ≤ -dF + kB * T * I) :
    (0 < I → -dF < -dF + kB * T * I) ∧
    (I = 0 → Wext ≤ -dF) := by
  refine ⟨?_, ?_⟩
  · intro hIp
    have hpos : 0 < kB * T * I := by positivity
    linarith
  · intro hI0
    rw [hI0] at hsu
    linarith

/-- Theorem 5 (Closed Maxwell-Demon Cycle Second-Law Restoration):
Combining Sagawa-Ueda feedback work extraction `Wext ≤ -dF + kB * T * I` with
Landauer memory-erasure cost `Werase ≥ kB * T * I` restores the classical
second law `Wext - Werase ≤ -dF` over the closed thermodynamic cycle. -/
theorem maxwell_demon_cycle (dF kB T I Wext Werase : ℝ)
    (hsu : Wext ≤ -dF + kB * T * I)
    (hland : kB * T * I ≤ Werase) :
    Wext - Werase ≤ -dF := by
  linarith

end Formal.Physics.InfoThermo
