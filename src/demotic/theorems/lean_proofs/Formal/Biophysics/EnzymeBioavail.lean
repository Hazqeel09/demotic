import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# Enzyme inhibition: IC50 from Michaelis–Menten kinetics, and ADME factor arithmetic

Part A (enzyme kinetics).  The Michaelis–Menten rate laws for a competitive inhibitor
(`v = Vmax S / (Km (1 + I/Ki) + S)`) and an uncompetitive inhibitor
(`v = Vmax S / (Km + S (1 + I/Ki'))`) are the *modelling assumptions* (standard textbook
steady-state rate laws).  Here `IC50` means the inhibitor concentration `I ≥ 0` at which the rate
is half of the uninhibited rate at the same substrate concentration `S`.  The Cheng–Prusoff
relations (Cheng & Prusoff 1973) are *derived* below as the unique solution of that equation:
`IC50 = Ki (1 + S/Km)` (competitive) and `IC50 = Ki' (1 + Km/S)` (uncompetitive).

Part B (ADME arithmetic).  The "oral bioavailability cap" is a product of three numbers in
`[0, 1]`; the well-stirred hepatic extraction ratio is derived from a liver mass balance
(Wilkinson & Shand 1975) whose elimination law `rate = fu CLint Cout` is a modelling
assumption.  No pharmacological conclusion is drawn.
-/

namespace Formal.Biophysics.EnzymeBioavail

/-- Michaelis–Menten rate with a competitive inhibitor at concentration `I`:
`Vmax S / (Km (1 + I/Ki) + S)`. -/
noncomputable def rateComp (Vmax Km Ki S I : ℝ) : ℝ := Vmax * S / (Km * (1 + I / Ki) + S)

/-- Michaelis–Menten rate with an uncompetitive inhibitor at concentration `I`:
`Vmax S / (Km + S (1 + I/Ki'))`. -/
noncomputable def rateUncomp (Vmax Km Ki S I : ℝ) : ℝ := Vmax * S / (Km + S * (1 + I / Ki))

/-- Helper: for positive `c a b`, `c / a = c / b / 2 ↔ a = 2 b`. -/
private lemma half_iff {c a b : ℝ} (hc : 0 < c) (ha : 0 < a) (hb : 0 < b) :
    c / a = c / b / 2 ↔ a = 2 * b := by
  rw [div_div, div_eq_div_iff ha.ne' (by positivity)]
  constructor
  · intro h
    have h' : c * (b * 2) = c * a := h
    have := mul_left_cancel₀ hc.ne' h'
    linarith
  · intro h; rw [h]; ring

/-- **Theorem 1 (Cheng–Prusoff, competitive; Cheng & Prusoff 1973).**
For `Vmax, Km, Ki, S > 0` and `I ≥ 0`, the competitive Michaelis–Menten rate at inhibitor
concentration `I` equals half the uninhibited rate (`I = 0`) iff `I = Ki (1 + S/Km)`.
So the half-inhibition concentration exists, is unique, and equals `Ki (1 + S/Km)`. -/
theorem cheng_prusoff_comp {Vmax Km Ki S I : ℝ}
    (hV : 0 < Vmax) (hKm : 0 < Km) (hKi : 0 < Ki) (hS : 0 < S) (hI : 0 ≤ I) :
    rateComp Vmax Km Ki S I = rateComp Vmax Km Ki S 0 / 2 ↔ I = Ki * (1 + S / Km) := by
  unfold rateComp
  have hI' : 0 ≤ I / Ki := div_nonneg hI hKi.le
  have hd1 : 0 < Km * (1 + I / Ki) + S := by positivity
  have hd0 : 0 < Km * (1 + 0 / Ki) + S := by simp; positivity
  rw [half_iff (by positivity) hd1 hd0]
  constructor
  · intro h
    field_simp at h ⊢
    nlinarith
  · intro h
    subst h
    field_simp
    ring

/-- **Theorem 2 (competitive IC50 is above Ki and strictly increasing in S).**
For `Ki, Km > 0` and `0 < S₁ < S₂`: `Ki < Ki (1 + S₁/Km) < Ki (1 + S₂/Km)`. -/
theorem comp_ic50_strict_mono {Ki Km S₁ S₂ : ℝ}
    (hKi : 0 < Ki) (hKm : 0 < Km) (hS1 : 0 < S₁) (h12 : S₁ < S₂) :
    Ki < Ki * (1 + S₁ / Km) ∧ Ki * (1 + S₁ / Km) < Ki * (1 + S₂ / Km) := by
  have h1 : 0 < S₁ / Km := div_pos hS1 hKm
  have h2 : S₁ / Km < S₂ / Km := div_lt_div_of_pos_right h12 hKm
  exact ⟨by nlinarith, by nlinarith⟩

/-- **Theorem 3 (Cheng–Prusoff form, uncompetitive; Cheng & Prusoff 1973).**
For `Vmax, Km, Ki', S > 0` and `I ≥ 0`, the uncompetitive rate at `I` equals half the
uninhibited rate iff `I = Ki' (1 + Km/S)`. -/
theorem uncomp_ic50_derive {Vmax Km Ki S I : ℝ}
    (hV : 0 < Vmax) (hKm : 0 < Km) (hKi : 0 < Ki) (hS : 0 < S) (hI : 0 ≤ I) :
    rateUncomp Vmax Km Ki S I = rateUncomp Vmax Km Ki S 0 / 2 ↔ I = Ki * (1 + Km / S) := by
  unfold rateUncomp
  have hI' : 0 ≤ I / Ki := div_nonneg hI hKi.le
  have hd1 : 0 < Km + S * (1 + I / Ki) := by positivity
  have hd0 : 0 < Km + S * (1 + 0 / Ki) := by simp; positivity
  rw [half_iff (by positivity) hd1 hd0]
  constructor
  · intro h
    field_simp at h ⊢
    nlinarith
  · intro h
    subst h
    field_simp
    ring

/-- **Theorem 4 (uncompetitive IC50 is above Ki' and strictly decreasing in S).**
For `Ki', Km > 0` and `0 < S₁ < S₂`: `Ki' < Ki' (1 + Km/S₂) < Ki' (1 + Km/S₁)`. -/
theorem uncomp_ic50_shift {Ki' Km S₁ S₂ : ℝ}
    (hKi : 0 < Ki') (hKm : 0 < Km) (hS1 : 0 < S₁) (h12 : S₁ < S₂) :
    Ki' < Ki' * (1 + Km / S₂) ∧ Ki' * (1 + Km / S₂) < Ki' * (1 + Km / S₁) := by
  have hS2 : 0 < S₂ := lt_trans hS1 h12
  have h1 : 0 < Km / S₂ := div_pos hKm hS2
  have h2 : Km / S₂ < Km / S₁ := div_lt_div_of_pos_left hKm hS1 h12
  exact ⟨by nlinarith, by nlinarith⟩

/-- **Theorem 5 (comparison of the two IC50 formulas at equal constants).**
For `K, Km, S > 0`: `K (1 + S/Km) < K (1 + Km/S) ↔ S < Km`, the reverse strict inequality
holds iff `Km < S`, and both equal `2 K` at `S = Km`. (Arithmetic on the formulas of
Theorems 1 and 3; the equal-constants comparison is not a claim about any real inhibitor.) -/
theorem comp_uncomp_cross {K Km S : ℝ} (hK : 0 < K) (hKm : 0 < Km) (hS : 0 < S) :
    (K * (1 + S / Km) < K * (1 + Km / S) ↔ S < Km) ∧
    (K * (1 + Km / S) < K * (1 + S / Km) ↔ Km < S) ∧
    K * (1 + Km / Km) = 2 * K := by
  have hdiv_lt : S / Km < Km / S ↔ S < Km := by
    rw [div_lt_div_iff₀ hKm hS]
    constructor <;> intro h <;> nlinarith
  have hdiv_gt : Km / S < S / Km ↔ Km < S := by
    rw [div_lt_div_iff₀ hS hKm]
    constructor <;> intro h <;> nlinarith
  refine ⟨?_, ?_, ?_⟩
  · constructor
    · intro h; exact hdiv_lt.mp (by nlinarith)
    · intro h; have := hdiv_lt.mpr h; nlinarith
  · constructor
    · intro h; exact hdiv_gt.mp (by nlinarith)
    · intro h; have := hdiv_gt.mpr h; nlinarith
  · rw [div_self (ne_of_gt hKm)]; ring

/-- **Theorem 6 (product of three numbers in `[0, 1]`; the "oral bioavailability cap").**
For `Fa, Fg, EH ∈ [0, 1]`, `F = Fa * Fg * (1 - EH)` satisfies `0 ≤ F ≤ min Fa (min Fg (1 - EH))`.
This is only elementary arithmetic on the product form `F = Fa Fg FH` of the standard
decomposition of oral bioavailability. -/
theorem oral_bioavail_cap {Fa Fg EH : ℝ}
    (hFa0 : 0 ≤ Fa) (hFa1 : Fa ≤ 1)
    (hFg0 : 0 ≤ Fg) (hFg1 : Fg ≤ 1)
    (hEH0 : 0 ≤ EH) (hEH1 : EH ≤ 1) :
    let F : ℝ := Fa * Fg * (1 - EH)
    0 ≤ F ∧ F ≤ min Fa (min Fg (1 - EH)) := by
  intro F
  have hFH0 : 0 ≤ 1 - EH := by linarith
  have hFH1 : 1 - EH ≤ 1 := by linarith
  have hnn : 0 ≤ F := by dsimp [F]; positivity
  have hle_Fa : F ≤ Fa := by
    dsimp [F]
    have hprod : Fg * (1 - EH) ≤ 1 := by nlinarith
    nlinarith
  have hle_Fg : F ≤ Fg := by
    dsimp [F]
    have hprod : Fa * (1 - EH) ≤ 1 := by nlinarith
    nlinarith
  have hle_FH : F ≤ 1 - EH := by
    dsimp [F]
    have hprod : Fa * Fg ≤ 1 := by nlinarith
    nlinarith
  exact ⟨hnn, le_min hle_Fa (le_min hle_Fg hle_FH)⟩

/-- **Theorem 7 (well-stirred hepatic extraction ratio, derived from a mass balance;
Wilkinson & Shand 1975).**
Modelling assumptions (hypotheses): hepatic blood flow `QH > 0`; the liver is well stirred so
the elimination rate is `fu * CLint * Cout` with `fu, CLint > 0`; steady-state balance
`QH * (Cin - Cout) = fu * CLint * Cout`; inflow concentration `Cin > 0`.
Then `EH = (Cin - Cout)/Cin = fu CLint / (QH + fu CLint)`, `0 < EH < 1`,
`EH < fu CLint / QH` and `1 - EH = QH / (QH + fu CLint)`. -/
theorem hepatic_extract {QH fu CLint Cin Cout : ℝ} (hQ : 0 < QH) (hfu : 0 < fu)
    (hCL : 0 < CLint) (hCin : 0 < Cin)
    (hbal : QH * (Cin - Cout) = fu * CLint * Cout) :
    (Cin - Cout) / Cin = fu * CLint / (QH + fu * CLint) ∧
    0 < fu * CLint / (QH + fu * CLint) ∧
    fu * CLint / (QH + fu * CLint) < 1 ∧
    fu * CLint / (QH + fu * CLint) < fu * CLint / QH ∧
    1 - fu * CLint / (QH + fu * CLint) = QH / (QH + fu * CLint) := by
  have hcl : 0 < fu * CLint := mul_pos hfu hCL
  have hden : 0 < QH + fu * CLint := by linarith
  have hCout : Cout = QH * Cin / (QH + fu * CLint) := by
    field_simp
    linarith
  refine ⟨?_, div_pos hcl hden, (div_lt_one hden).mpr (by linarith),
    div_lt_div_of_pos_left hcl hQ (by linarith), ?_⟩
  · rw [hCout]
    field_simp
    ring
  · field_simp
    ring

end Formal.Biophysics.EnzymeBioavail
