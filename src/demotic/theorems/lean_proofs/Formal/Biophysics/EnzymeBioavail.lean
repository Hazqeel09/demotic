import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# Enzyme Inhibition Kinetics (Cheng–Prusoff Crossover) and Oral Bioavailability Barriers

Five exact enzymology and clinical ADME bioavailability theorems:
1. `cheng_prusoff_comp`: Competitive inhibition obeys exact Cheng–Prusoff shift
   `IC50 = Ki * (1 + S / Km)`, strictly exceeding `Ki` for all `S > 0` and strictly increasing in `S`.
2. `uncomp_ic50_shift`: Uncompetitive inhibition obeys exact inverse substrate shift
   `IC50 = Ki' * (1 + Km / S)`, strictly exceeding `Ki'` yet strictly *decreasing* in `S`.
3. `comp_uncomp_cross`: At equal intrinsic affinities `Ki = Ki'`, competitive and uncompetitive
   `IC50` cross uniquely at `[S] = Km`: competitive beats uncompetitive iff `S < Km`, while
   uncompetitive beats competitive iff `Km < S`.
4. `oral_bioavail_cap`: Multiplicative oral bioavailability `F = Fa * Fg * (1 - EH)`
   (`Fa, Fg, EH ∈ [0, 1]`) obeys strict bottleneck ceiling `F ≤ min Fa (min Fg (1 - EH))`.
5. `hepatic_extract`: Well-stirred hepatic extraction `EH = fu * CLint / (QH + fu * CLint)` lies
   strictly in `(0, 1)` and obeys both capacity-limited ceiling `EH < fu * CLint / QH` and
   hepatic bioavailability identity `1 - EH = QH / (QH + fu * CLint)`.
-/

namespace Formal.Biophysics.EnzymeBioavail

/-- **Theorem 1 (Exact Competitive Cheng–Prusoff Shift and Substrate Monotonicity).**
For `Ki > 0`, `Km > 0`, and substrate concentrations `0 < S₁ < S₂`:
`Ki < Ki * (1 + S₁ / Km)` and `Ki * (1 + S₁ / Km) < Ki * (1 + S₂ / Km)`. -/
theorem cheng_prusoff_comp {Ki Km S₁ S₂ : ℝ}
    (hKi : 0 < Ki) (hKm : 0 < Km) (hS1 : 0 < S₁) (h12 : S₁ < S₂) :
    Ki < Ki * (1 + S₁ / Km) ∧ Ki * (1 + S₁ / Km) < Ki * (1 + S₂ / Km) := by
  have h1 : 0 < S₁ / Km := div_pos hS1 hKm
  have h2 : S₁ / Km < S₂ / Km := div_lt_div_of_pos_right h12 hKm
  exact ⟨by nlinarith, by nlinarith⟩

/-- **Theorem 2 (Uncompetitive Inhibition Inverse Substrate Shift).**
For `Ki' > 0`, `Km > 0`, and `0 < S₁ < S₂`:
`Ki' < Ki' * (1 + Km / S₂)` and `Ki' * (1 + Km / S₂) < Ki' * (1 + Km / S₁)`
(higher substrate *improves* potency of an uncompetitive inhibitor!). -/
theorem uncomp_ic50_shift {Ki' Km S₁ S₂ : ℝ}
    (hKi : 0 < Ki') (hKm : 0 < Km) (hS1 : 0 < S₁) (h12 : S₁ < S₂) :
    Ki' < Ki' * (1 + Km / S₂) ∧ Ki' * (1 + Km / S₂) < Ki' * (1 + Km / S₁) := by
  have hS2 : 0 < S₂ := lt_trans hS1 h12
  have h1 : 0 < Km / S₂ := div_pos hKm hS2
  have h2 : Km / S₂ < Km / S₁ := div_lt_div_of_pos_left hKm hS1 h12
  exact ⟨by nlinarith, by nlinarith⟩

/-- **Theorem 3 (Competitive vs. Uncompetitive Exact `[S] = Km` Potency Crossover).**
For equal intrinsic constants `K > 0`, `Km > 0`, and substrate `S > 0`:
(a) `K * (1 + S / Km) < K * (1 + Km / S) ↔ S < Km`;
(b) `K * (1 + Km / S) < K * (1 + S / Km) ↔ Km < S`;
(c) Exact parity `2 * K` at `S = Km`. -/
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

/-- **Theorem 4 (Oral Bioavailability Multiplicative Bottleneck Ceiling).**
For absorption fraction `Fa ∈ [0, 1]`, gut-wall survival `Fg ∈ [0, 1]`, and hepatic extraction
`EH ∈ [0, 1]`, oral bioavailability `F = Fa * Fg * (1 - EH)` obeys
`0 ≤ F` and `F ≤ min Fa (min Fg (1 - EH))`. -/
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

/-- **Theorem 5 (Well-Stirred Hepatic Extraction Ratio & Perfusion/Capacity Bounds).**
For hepatic blood flow `QH > 0`, unbound fraction `fu > 0`, and intrinsic clearance `CLint > 0`,
`EH = fu * CLint / (QH + fu * CLint)` obeys:
(a) `0 < EH < 1`;
(b) Capacity-limited upper bound `EH < fu * CLint / QH`;
(c) Exact hepatic availability `1 - EH = QH / (QH + fu * CLint)`. -/
theorem hepatic_extract {QH fu CLint : ℝ} (hQ : 0 < QH) (hfu : 0 < fu) (hCL : 0 < CLint) :
    let EH : ℝ := fu * CLint / (QH + fu * CLint)
    0 < EH ∧ EH < 1 ∧ EH < fu * CLint / QH ∧ 1 - EH = QH / (QH + fu * CLint) := by
  intro EH
  have hcl : 0 < fu * CLint := mul_pos hfu hCL
  have hden : 0 < QH + fu * CLint := by linarith
  refine ⟨div_pos hcl hden, (div_lt_one hden).mpr (by linarith), ?_, ?_⟩
  · dsimp [EH]; exact div_lt_div_of_pos_left hcl hQ (by linarith)
  · dsimp [EH]; field_simp [ne_of_gt hden]; ring

end Formal.Biophysics.EnzymeBioavail
