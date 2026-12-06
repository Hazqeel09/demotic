import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Topology.Order.IntermediateValue
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Tactic

/-!
# Loop-closure entropy and Gibbs–Helmholtz stability curve (constant ΔCp)

Modelling assumptions (taken as definitions, not derived here):
* Loop entropy `ΔS(n) = -(3/2) R ln n` (+ a constant independent of `n`, dropped): the
  Gaussian-chain ring-closure probability `∝ n^(-3/2)` (Jacobson & Stockmayer 1950).  Excluded
  volume changes the exponent; not treated.
* Stability curve `ΔG(T) = ΔHm (1 - T/Tm) - ΔCp ((Tm - T) + T ln (T/Tm))` for the free-energy
  difference unfolded minus folded with constant `ΔCp` (Becktel & Schellman 1987).
Proved here: the elementary monotonicity of the loop term, the calculus of the stability curve
(derivative, second derivative, unique maximiser, monotone pieces, the cold-denaturation zero by
the intermediate value theorem), and the melting-temperature shift obtained by solving the
linearised stability equation.
-/

namespace Formal.Biophysics.LoopEntropy

/-- Gibbs-Helmholtz stability curve ΔG(T) around melting temperature Tm. -/
noncomputable def gibbsHelmholtz (dHm Tm dCp T : ℝ) : ℝ :=
  dHm * (1 - T / Tm) - dCp * ((Tm - T) + T * Real.log (T / Tm))

/-- First derivative of the Gibbs-Helmholtz stability curve with respect to T. -/
noncomputable def gibbsHelmholtzDeriv (dHm Tm dCp T : ℝ) : ℝ :=
  -dHm / Tm - dCp * Real.log (T / Tm)

/-- Theorem 1 (monotonicity of the Gaussian-chain loop entropy term; the `-(3/2) R ln n` form
is the Jacobson–Stockmayer 1950 ring-closure law, taken as given):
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

/-- Theorem 2 (entropic cost of closing a loop).  Taking `ΔS(n) = -(3/2) R ln n` as given, the
free-energy term `-T ΔS(n) = T (3/2) R ln n` is positive and strictly increasing in `T` and `n`.
Caveat: closing a loop costs free energy of the chain being closed.  A cross-link stabilises a
folded protein only through the lowered entropy of the *unfolded* state, assuming the folded
state is unaffected; that is a modelling assumption that is
not formalized here. -/
theorem cyclize_ddg_cost (R T1 T2 n1 n2 : ℝ)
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

/-- Theorem 3 (unique maximiser of the stability curve):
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

/-- The first-derivative function `gibbsHelmholtzDeriv` is the derivative of the stability curve:
for `Tm > 0`, `T > 0`, `HasDerivAt ΔG (ΔG'(T)) T`. -/
theorem gibbs_helm_hasDerivAt (dHm Tm dCp T : ℝ) (hTm : 0 < Tm) (hT : 0 < T) :
    HasDerivAt (gibbsHelmholtz dHm Tm dCp) (gibbsHelmholtzDeriv dHm Tm dCp T) T := by
  have hTne : T ≠ 0 := ne_of_gt hT
  have h1 : HasDerivAt (fun t : ℝ => t / Tm) (1 / Tm) T := by
    simpa using (hasDerivAt_id T).div_const Tm
  have hlog : HasDerivAt (fun t : ℝ => Real.log (t / Tm)) ((1 / Tm) / (T / Tm)) T :=
    h1.log (ne_of_gt (div_pos hT hTm))
  have hlin : HasDerivAt (fun t : ℝ => dHm * (1 - t / Tm)) (dHm * (0 - 1 / Tm)) T :=
    ((hasDerivAt_const T (1 : ℝ)).sub h1).const_mul dHm
  have hprod : HasDerivAt (fun t : ℝ => t * Real.log (t / Tm))
      (1 * Real.log (T / Tm) + T * ((1 / Tm) / (T / Tm))) T :=
    (hasDerivAt_id T).mul hlog
  have hin : HasDerivAt (fun t : ℝ => (Tm - t) + t * Real.log (t / Tm))
      ((0 - 1) + (1 * Real.log (T / Tm) + T * ((1 / Tm) / (T / Tm)))) T := by
    have := ((hasDerivAt_const T Tm).sub (hasDerivAt_id T)).add hprod
    exact this
  have hall := hlin.sub (hin.const_mul dCp)
  unfold gibbsHelmholtz gibbsHelmholtzDeriv
  convert hall using 1
  field_simp
  ring

/-- **Theorem 4 (second derivative of the stability curve).**
For `Tm > 0, ΔCp > 0, 0 < T₁ < T₂`, the derivative function `ΔG'` has derivative `-ΔCp / T₁ < 0`
at `T₁` and is strictly decreasing on `T₁ < T₂`. -/
theorem gibbs_helm_second_deriv (dHm Tm dCp T1 T2 : ℝ)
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

/-- Stability at the melting temperature: `ΔG(Tm) = 0` for `Tm > 0`. -/
theorem gibbs_helm_at_Tm (dHm Tm dCp : ℝ) (hTm : 0 < Tm) :
    gibbsHelmholtz dHm Tm dCp Tm = 0 := by
  unfold gibbsHelmholtz
  rw [div_self (ne_of_gt hTm), Real.log_one]
  ring

/-- **Theorem 5 (monotone pieces of the stability curve).**
For `Tm > 0, ΔCp > 0` and `Ts = Tm exp(-ΔHm/(Tm ΔCp))`, `ΔG` is strictly increasing on
`(0, Ts]` and strictly decreasing on `[Ts, ∞)`. -/
theorem gibbs_helm_monotone_pieces (dHm Tm dCp : ℝ) (hTm : 0 < Tm) (hdCp : 0 < dCp) :
    let Ts := Tm * Real.exp (-dHm / (Tm * dCp))
    StrictMonoOn (gibbsHelmholtz dHm Tm dCp) (Set.Ioc 0 Ts) ∧
    StrictAntiOn (gibbsHelmholtz dHm Tm dCp) (Set.Ici Ts) := by
  intro Ts
  have hTs : 0 < Ts := mul_pos hTm (Real.exp_pos _)
  have hlog : Real.log (Ts / Tm) = -dHm / (Tm * dCp) := by
    have hdiv : Ts / Tm = Real.exp (-dHm / (Tm * dCp)) := by
      dsimp only [Ts]; field_simp [ne_of_gt hTm]
    rw [hdiv, Real.log_exp]
  have hderiv : ∀ T, 0 < T → deriv (gibbsHelmholtz dHm Tm dCp) T =
      gibbsHelmholtzDeriv dHm Tm dCp T := fun T hT =>
    (gibbs_helm_hasDerivAt dHm Tm dCp T hTm hT).deriv
  have hcont : ∀ T, 0 < T → ContinuousAt (gibbsHelmholtz dHm Tm dCp) T := fun T hT =>
    (gibbs_helm_hasDerivAt dHm Tm dCp T hTm hT).continuousAt
  -- sign of the derivative: ΔG'(T) = -ΔCp (ln(T/Tm) - ln(Ts/Tm))
  have hsign : ∀ T, 0 < T → gibbsHelmholtzDeriv dHm Tm dCp T =
      dCp * (Real.log (Ts / Tm) - Real.log (T / Tm)) := by
    intro T hT
    unfold gibbsHelmholtzDeriv
    rw [hlog]
    field_simp
  constructor
  · apply strictMonoOn_of_deriv_pos (convex_Ioc 0 Ts)
    · intro T hT
      exact (hcont T hT.1).continuousWithinAt
    · intro T hT
      rw [interior_Ioc] at hT
      rw [hderiv T hT.1, hsign T hT.1]
      have : Real.log (T / Tm) < Real.log (Ts / Tm) :=
        Real.log_lt_log (div_pos hT.1 hTm) (div_lt_div_of_pos_right hT.2 hTm)
      exact mul_pos hdCp (by linarith)
  · apply strictAntiOn_of_deriv_neg (convex_Ici Ts)
    · intro T hT
      exact (hcont T (lt_of_lt_of_le hTs hT)).continuousWithinAt
    · intro T hT
      rw [interior_Ici] at hT
      have hT0 : 0 < T := lt_trans hTs hT
      rw [hderiv T hT0, hsign T hT0]
      have : Real.log (Ts / Tm) < Real.log (T / Tm) :=
        Real.log_lt_log (div_pos hTs hTm) (div_lt_div_of_pos_right hT hTm)
      exact mul_neg_of_pos_of_neg hdCp (by linarith)

/-- **Theorem 6 (cold denaturation zero, via the intermediate value theorem).**
Let `Tm > 0, ΔCp > 0, ΔHm > 0` (so `Ts < Tm`) and suppose `ΔG(T₀) < 0` for some
`0 < T₀ < Ts` (a hypothesis; such `T₀` exists iff `ΔHm < ΔCp Tm`, the limit of `ΔG` at `0+`
being `ΔHm - ΔCp Tm` and `ΔG` increasing on `(0, Ts]`; that criterion is not formalized).  Then there is
`Tc ∈ (T₀, Ts)` with `ΔG(Tc) = 0`, `ΔG < 0` on `(0, Tc)`, `ΔG > 0` on `(Tc, Tm)` and
`ΔG < 0` on `(Tm, ∞)`. -/
theorem cold_denaturation (dHm Tm dCp T0 : ℝ) (hTm : 0 < Tm) (hdCp : 0 < dCp)
    (hdHm : 0 < dHm) (hT0 : 0 < T0)
    (hT0s : T0 < Tm * Real.exp (-dHm / (Tm * dCp)))
    (hneg : gibbsHelmholtz dHm Tm dCp T0 < 0) :
    ∃ Tc, T0 < Tc ∧ Tc < Tm * Real.exp (-dHm / (Tm * dCp)) ∧
      gibbsHelmholtz dHm Tm dCp Tc = 0 ∧
      (∀ T, 0 < T → T < Tc → gibbsHelmholtz dHm Tm dCp T < 0) ∧
      (∀ T, Tc < T → T < Tm → 0 < gibbsHelmholtz dHm Tm dCp T) ∧
      (∀ T, Tm < T → gibbsHelmholtz dHm Tm dCp T < 0) := by
  obtain ⟨hmono, hanti⟩ := gibbs_helm_monotone_pieces dHm Tm dCp hTm hdCp
  set Ts := Tm * Real.exp (-dHm / (Tm * dCp)) with hTsdef
  have hTs : 0 < Ts := mul_pos hTm (Real.exp_pos _)
  have hTsTm : Ts < Tm := by
    have : Real.exp (-dHm / (Tm * dCp)) < 1 := by
      rw [Real.exp_lt_one_iff]
      exact div_neg_of_neg_of_pos (by linarith) (mul_pos hTm hdCp)
    calc Ts = Tm * Real.exp (-dHm / (Tm * dCp)) := rfl
      _ < Tm * 1 := mul_lt_mul_of_pos_left this hTm
      _ = Tm := mul_one Tm
  have hG0 := gibbs_helm_at_Tm dHm Tm dCp hTm
  have hGTs : 0 < gibbsHelmholtz dHm Tm dCp Ts := by
    have := hanti (Set.mem_Ici.mpr le_rfl) (Set.mem_Ici.mpr hTsTm.le) hTsTm
    linarith
  have hcont : ContinuousOn (gibbsHelmholtz dHm Tm dCp) (Set.Icc T0 Ts) := fun T hT =>
    (gibbs_helm_hasDerivAt dHm Tm dCp T hTm (lt_of_lt_of_le hT0 hT.1)).continuousAt
      |>.continuousWithinAt
  obtain ⟨Tc, hTc, hGc⟩ := intermediate_value_Icc hT0s.le hcont
    (show (0 : ℝ) ∈ Set.Icc (gibbsHelmholtz dHm Tm dCp T0) (gibbsHelmholtz dHm Tm dCp Ts) from
      ⟨hneg.le, hGTs.le⟩)
  have hTc1 : T0 < Tc := by
    rcases hTc.1.lt_or_eq with h | h
    · exact h
    · rw [← h] at hGc; linarith
  have hTc2 : Tc < Ts := by
    rcases hTc.2.lt_or_eq with h | h
    · exact h
    · rw [h] at hGc; linarith
  refine ⟨Tc, hTc1, hTc2, hGc, ?_, ?_, ?_⟩
  · intro T hT hTc'
    have := hmono ⟨hT, by linarith⟩ ⟨lt_trans hT0 hTc1, hTc2.le⟩ hTc'
    linarith
  · intro T hT1 hT2
    rcases le_or_gt T Ts with h | h
    · have h' := hmono ⟨lt_trans hT0 hTc1, hTc2.le⟩ ⟨lt_trans (lt_trans hT0 hTc1) hT1, h⟩ hT1
      linarith
    · have h' := hanti (Set.mem_Ici.mpr h.le) (Set.mem_Ici.mpr hTsTm.le) hT2
      linarith
  · intro T hT
    have h' := hanti (Set.mem_Ici.mpr hTsTm.le) (Set.mem_Ici.mpr (by linarith)) hT
    linarith

/-- **Theorem 7 (melting-temperature shift when `ΔCp` is neglected).**
For `Tm > 0`, `ΔSm > 0`, `ΔHm = ΔSm Tm` and a constant `ΔΔG > 0`: the stability curve with
`ΔCp = 0` is `ΔG(T) = ΔSm (Tm - T)`, and `ΔG(T) + ΔΔG = 0 ↔ T = Tm + ΔΔG/ΔSm`; so the
melting temperature rises by `ΔΔG/ΔSm > 0`. -/
theorem tm_linear_shift (dHm dSm Tm ddG : ℝ) (hTm : 0 < Tm)
    (hdSm : 0 < dSm) (hbal : dHm = dSm * Tm) (hddG : 0 < ddG) :
    (∀ T, gibbsHelmholtz dHm Tm 0 T = dSm * (Tm - T)) ∧
    (∀ T, gibbsHelmholtz dHm Tm 0 T + ddG = 0 ↔ T = Tm + ddG / dSm) ∧
    (0 < ddG / dSm) := by
  have hform : ∀ T, gibbsHelmholtz dHm Tm 0 T = dSm * (Tm - T) := by
    intro T
    unfold gibbsHelmholtz
    rw [hbal]
    field_simp
    ring
  refine ⟨hform, ?_, div_pos hddG hdSm⟩
  intro T
  rw [hform]
  constructor
  · intro h
    field_simp
    linarith
  · intro h
    rw [h]
    field_simp
    ring

/-- **Theorem 8 (shift when the stabilisation is `c T`, as in Theorem 2).**
For `Tm > 0`, `ΔSm > 0`, `0 < c < ΔSm`: `ΔSm (Tm - T) + c T = 0 ↔ T = ΔSm Tm / (ΔSm - c)`,
and this root exceeds `Tm`. -/
theorem tm_entropic_shift (dSm Tm c : ℝ) (hTm : 0 < Tm) (_hdSm : 0 < dSm) (hc : 0 < c)
    (hcd : c < dSm) :
    (∀ T, dSm * (Tm - T) + c * T = 0 ↔ T = dSm * Tm / (dSm - c)) ∧
    Tm < dSm * Tm / (dSm - c) := by
  have hd : 0 < dSm - c := by linarith
  refine ⟨fun T => ?_, ?_⟩
  · rw [eq_div_iff hd.ne']
    constructor <;> intro h <;> linarith
  · rw [lt_div_iff₀ hd]
    nlinarith

end Formal.Biophysics.LoopEntropy
