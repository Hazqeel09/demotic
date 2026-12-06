import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Tactic
import Formal.Stats.Divergence
import Formal.Stats.ContrastiveInfo

/-!
# Clausius-Carnot, Curzon-Ahlborn, and finite-state Landauer / Sagawa-Ueda accounting

Lean 4 / Mathlib results in two parts.

**Part A (classical thermodynamics).** The Clausius inequality implies the Carnot
efficiency ceiling, with equality iff the Clausius inequality is an equality; the reduced
Curzon-Ahlborn power function has a unique maximiser.

**Part B (finite-state information thermodynamics).** Systems have finitely many microstates
and Gibbs states `exp(-H/kT)/Z`. Two explicit protocols are given, and their mean work is
computed from the protocol.

* *Landauer-type bound.* Quench to the Hamiltonian `H' = -kT log p'` (whose Gibbs state is `p'`),
  relax, quench back. The mean work input is `ΔF_neq + kT·KL(p ‖ p') ≥ ΔF_neq`, where
  `F_neq` is the nonequilibrium free energy `<H> - kT·S`.
* *Sagawa-Ueda-type feedback bound.* After measuring `y`, quench `H0 -> H_y`, relax, and
  return quasi-statically to `H0`. The mean extracted work is at most `kT (I(X;Y) + KL(p_X ‖ π_0))`;
  for an equilibrium initial state this is `kT·I(X;Y)`, with equality in the matched case.

These are the work accounts of the stated protocols, not statements about all protocols.
The universal Landauer principle and the universal Sagawa-Ueda theorem (any feedback
protocol) are **not** formalized here.
-/

open scoped BigOperators

namespace Formal.Physics.InfoThermo

/-! ## Part A: Clausius, Carnot, Curzon-Ahlborn -/

/-- (Clausius inequality implies the Carnot ceiling.)
For reservoirs `0 < TC < TH`, heat input `QH > 0`, and heat rejection `QC` obeying the Clausius
inequality `QH / TH ≤ QC / TC`, the efficiency `(QH - QC) / QH` is at most `1 - TC / TH`
(which lies in `(0, 1)`), with equality iff `QH / TH = QC / TC`. -/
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

/-- (Curzon-Ahlborn reduced power function.)
For `0 < TC < TH`, `K > 0` and every `x > 0`, the reduced power
`P(x) = (K / 2) * ((TH + TC) - (TH * x + TC / x))` satisfies `P x ≤ P x*` for
`x* = √(TC / TH)`, the maximiser is unique (`P x = P x* → x = x*`), the maximum value is
`(K / 2) * (√TH - √TC)^2`, and `0 < 1 - x* < 1 - TC / TH`.
The form of `P` is taken as the definition (the endoreversible derivation of `P` is not formalized);
the efficiency `1 - x*` is that of the reduced model. -/
theorem curzon_ahlborn_maxp (TC TH K x : ℝ)
    (hTC : 0 < TC) (hT : TC < TH) (hK : 0 < K) (hx : 0 < x) :
    let P := fun r => (K / 2) * ((TH + TC) - (TH * r + TC / r))
    let xStar := Real.sqrt (TC / TH)
    let etaCA := 1 - xStar
    let etaC := 1 - TC / TH
    (P x ≤ P xStar) ∧
    (P x = P xStar → x = xStar) ∧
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
  have hid : TH * x + TC / x - 2 * Real.sqrt (TH * TC) =
      (TH * x - Real.sqrt (TH * TC)) ^ 2 / (TH * x) := by
    have h1 : (TH * x - Real.sqrt (TH * TC)) ^ 2 =
        TH ^ 2 * x ^ 2 - 2 * TH * x * Real.sqrt (TH * TC) + TH * TC := by
      rw [sub_sq, hsqP]
      ring
    rw [h1]
    field_simp [ne_of_gt hTH, ne_of_gt hx]
    ring
  have hamgm : 2 * Real.sqrt (TH * TC) ≤ TH * x + TC / x := by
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
  have hTHxs : TH * Real.sqrt (TC / TH) = Real.sqrt (TH * TC) := by
    have hsq : (TH * Real.sqrt (TC / TH)) ^ 2 = Real.sqrt (TH * TC) ^ 2 := by
      rw [mul_pow, Real.sq_sqrt (by positivity), hsqP]
      field_simp
    have hl : 0 ≤ TH * Real.sqrt (TC / TH) := by positivity
    exact (sq_eq_sq₀ hl hsP.le).mp hsq
  have huniq : (K / 2) * ((TH + TC) - (TH * x + TC / x)) =
      (K / 2) * ((TH + TC) - (TH * Real.sqrt (TC / TH) + TC / Real.sqrt (TC / TH))) →
      x = Real.sqrt (TC / TH) := by
    intro h
    rw [hat_star] at h
    have hK2 : (K / 2) ≠ 0 := by positivity
    have h2 := mul_left_cancel₀ hK2 h
    have h3 : TH * x + TC / x - 2 * Real.sqrt (TH * TC) = 0 := by linarith
    rw [hid] at h3
    have hden : TH * x ≠ 0 := by positivity
    have h4 : (TH * x - Real.sqrt (TH * TC)) ^ 2 = 0 := by
      rcases div_eq_zero_iff.mp h3 with h | h
      · exact h
      · exact absurd h hden
    have h5 : TH * x = Real.sqrt (TH * TC) := by
      have := pow_eq_zero_iff (two_ne_zero) |>.mp h4
      linarith
    have h6 : TH * x = TH * Real.sqrt (TC / TH) := by rw [h5, hTHxs]
    exact mul_left_cancel₀ (ne_of_gt hTH) h6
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
  exact ⟨hPle, huniq, hPstar, ⟨by linarith, by linarith⟩⟩

/-! ## Part B: finite-state Gibbs accounting -/

section Gibbs

variable {X : Type*} [Fintype X]

/-- Partition function `Z = ∑ exp(-H x / kT)`. -/
noncomputable def partition (kT : ℝ) (H : X → ℝ) : ℝ := ∑ x, Real.exp (-H x / kT)

/-- Gibbs distribution `π(x) = exp(-H x / kT) / Z`. -/
noncomputable def gibbs (kT : ℝ) (H : X → ℝ) (x : X) : ℝ :=
  Real.exp (-H x / kT) / partition kT H

/-- Equilibrium free energy `F = -kT log Z`. -/
noncomputable def eqFree (kT : ℝ) (H : X → ℝ) : ℝ := -kT * Real.log (partition kT H)

/-- Shannon entropy `S(p) = -∑ p log p` (nats). -/
noncomputable def shannon (p : X → ℝ) : ℝ := -∑ x, p x * Real.log (p x)

/-- Nonequilibrium free energy `F(p; H) = <H>_p - kT S(p)`. -/
noncomputable def neqFree (kT : ℝ) (H : X → ℝ) (p : X → ℝ) : ℝ :=
  ∑ x, p x * H x - kT * shannon p

theorem partition_pos [Nonempty X] (kT : ℝ) (H : X → ℝ) : 0 < partition kT H :=
  Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty

theorem gibbs_pos [Nonempty X] (kT : ℝ) (H : X → ℝ) (x : X) : 0 < gibbs kT H x :=
  div_pos (Real.exp_pos _) (partition_pos kT H)

theorem gibbs_sum [Nonempty X] (kT : ℝ) (H : X → ℝ) : ∑ x, gibbs kT H x = 1 := by
  unfold gibbs
  rw [← Finset.sum_div]
  exact div_self (partition_pos kT H).ne'

/-- `kT log π(x) = -H x + F`. -/
theorem kT_mul_log_gibbs [Nonempty X] {kT : ℝ} (hk : 0 < kT) (H : X → ℝ) (x : X) :
    kT * Real.log (gibbs kT H x) = -H x + eqFree kT H := by
  unfold gibbs eqFree
  rw [Real.log_div (Real.exp_pos _).ne' (partition_pos kT H).ne', Real.log_exp]
  field_simp
  ring

/-- The Gibbs state of `H' = -kT log p'` is `p'` (for a positive probability vector `p'`). -/
theorem gibbs_neg_kT_log [Nonempty X] {kT : ℝ} (hk : 0 < kT) {p : X → ℝ}
    (hpos : ∀ x, 0 < p x) (hsum : ∑ x, p x = 1) :
    gibbs kT (fun x => -kT * Real.log (p x)) = p := by
  have hZ : partition kT (fun x => -kT * Real.log (p x)) = 1 := by
    unfold partition
    rw [← hsum]
    refine Finset.sum_congr rfl fun x _ => ?_
    have : -(-kT * Real.log (p x)) / kT = Real.log (p x) := by field_simp
    rw [this, Real.exp_log (hpos x)]
  funext x
  unfold gibbs
  rw [hZ]
  have : -(-kT * Real.log (p x)) / kT = Real.log (p x) := by field_simp
  rw [this, Real.exp_log (hpos x), div_one]

/-! ### Landauer-type bound for a quench-relax-quench protocol -/

/-- Mean work input of an instantaneous Hamiltonian quench `H -> H'` on a system in state `q`:
`<H' - H>_q` (no relaxation occurs during a quench). -/
noncomputable def quenchWork (H H' : X → ℝ) (q : X → ℝ) : ℝ := ∑ x, q x * (H' x - H x)

/-- Mean work input of the protocol: quench `H -> H' = -kT log p'` on the state `p`; relax at `H'`
to its Gibbs state (which is `p'`, `gibbs_neg_kT_log`; relaxation exchanges heat only);
quench back `H' -> H` on the state `p'`. -/
noncomputable def landauerWork (kT : ℝ) (H : X → ℝ) (p p' : X → ℝ) : ℝ :=
  quenchWork H (fun x => -kT * Real.log (p' x)) p +
    quenchWork (fun x => -kT * Real.log (p' x)) H p'

theorem finKL_eq_sum_log_sub {p q : X → ℝ} (hq : ∀ x, 0 < q x) :
    Solved.Stats.finKL p q = ∑ x, p x * (Real.log (p x) - Real.log (q x)) := by
  unfold Solved.Stats.finKL
  refine Finset.sum_congr rfl fun x _ => ?_
  by_cases h : p x = 0
  · simp [h]
  · rw [Real.log_div h (hq x).ne']

/-- **Landauer-type bound for the quench-relax-quench protocol.**
For a probability vector `p`, a strictly positive probability vector `p'` and `kT > 0`, the mean work
input satisfies `W = F_neq(p') - F_neq(p) + kT * KL(p ‖ p')`, hence `W ≥ F_neq(p') - F_neq(p)`
(Gibbs' inequality). Work is the protocol's own work, not a bound over all protocols. -/
theorem landauer_protocol_work [Nonempty X] {kT : ℝ} (hk : 0 < kT) (H : X → ℝ) {p p' : X → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1)
    (hq0 : ∀ x, 0 < p' x) (hq1 : ∑ x, p' x = 1) :
    landauerWork kT H p p' =
        neqFree kT H p' - neqFree kT H p + kT * Solved.Stats.finKL p p' ∧
      neqFree kT H p' - neqFree kT H p ≤ landauerWork kT H p p' := by
  have hkl : 0 ≤ Solved.Stats.finKL p p' :=
    Solved.Stats.finKL_nonneg hp0 (fun x => (hq0 x).le) hp1 hq1 (fun x _ => hq0 x)
  have heq : landauerWork kT H p p' =
      neqFree kT H p' - neqFree kT H p + kT * Solved.Stats.finKL p p' := by
    rw [finKL_eq_sum_log_sub hq0]
    have hL : landauerWork kT H p p' = ∑ x, (p x * (-kT * Real.log (p' x) - H x) +
        p' x * (H x - -kT * Real.log (p' x))) := by
      unfold landauerWork quenchWork
      rw [← Finset.sum_add_distrib]
    have hR : neqFree kT H p' - neqFree kT H p +
        kT * ∑ x, p x * (Real.log (p x) - Real.log (p' x)) =
        ∑ x, (p' x * H x + kT * (p' x * Real.log (p' x)) - p x * H x
          - kT * (p x * Real.log (p x)) + kT * (p x * (Real.log (p x) - Real.log (p' x)))) := by
      unfold neqFree shannon
      simp only [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      ring
    rw [hL, hR]
    refine Finset.sum_congr rfl fun x _ => ?_
    ring
  refine ⟨heq, ?_⟩
  rw [heq]
  have := mul_nonneg hk.le hkl
  linarith

/-- Bit erasure (uniform bit to `(1-ε, ε)`) with `H = 0`: the protocol work is
`kT (ε - 1/2) (log ε - log (1-ε))`, which is at least `kT (log 2 - h(ε))` with
`h(ε) = -ε log ε - (1-ε) log (1-ε)`. For `H = 0` the work input equals the heat released to the bath
(first law). This bound is not tight for this irreversible protocol; the limit `ε → 0` is not
formalized. -/
theorem landauer_bit_protocol {kT ε : ℝ} (hk : 0 < kT) (hε0 : 0 < ε) (hε1 : ε < 1) :
    let p : Bool → ℝ := fun _ => 1 / 2
    let p' : Bool → ℝ := fun b => if b then ε else 1 - ε
    landauerWork kT (fun _ : Bool => (0 : ℝ)) p p' =
        kT * (ε - 1 / 2) * (Real.log ε - Real.log (1 - ε)) ∧
      kT * (Real.log 2 + ε * Real.log ε + (1 - ε) * Real.log (1 - ε)) ≤
        landauerWork kT (fun _ : Bool => (0 : ℝ)) p p' := by
  intro p p'
  have hq0 : ∀ b, 0 < p' b := by
    intro b; cases b <;> simp [p'] <;> linarith
  have hq1 : ∑ b, p' b = 1 := by simp [p', Fintype.sum_bool]
  have hp1 : ∑ b, p b = 1 := by simp [p, Fintype.sum_bool]
  have hmain := (landauer_protocol_work hk (fun _ : Bool => (0 : ℝ))
    (p := p) (p' := p') (fun _ => by simp [p]) hp1 hq0 hq1).2
  have hexact : landauerWork kT (fun _ : Bool => (0 : ℝ)) p p' =
      kT * (ε - 1 / 2) * (Real.log ε - Real.log (1 - ε)) := by
    simp [landauerWork, quenchWork, Fintype.sum_bool, p, p']
    ring
  refine ⟨hexact, ?_⟩
  refine le_trans (le_of_eq ?_) hmain
  have hlog2 : Real.log (1 / 2 : ℝ) = -Real.log 2 := by simp
  simp [neqFree, shannon, Fintype.sum_bool, p, p', hlog2]
  ring

/-! ### Sagawa-Ueda-type feedback bound for a quench-relax-return protocol -/

section Feedback

variable {Y : Type*} [Fintype Y]

/-- Marginal on the system. -/
noncomputable def margX (P : X → Y → ℝ) (x : X) : ℝ := ∑ y, P x y

/-- Marginal on the measurement outcome. -/
noncomputable def margY (P : X → Y → ℝ) (y : Y) : ℝ := ∑ x, P x y

/-- Mutual information `I(X;Y) = ∑ P log (P / (P_X P_Y))` (nats). -/
noncomputable def mutualInfo (P : X → Y → ℝ) : ℝ :=
  ∑ x, ∑ y, P x y * Real.log (P x y / (margX P x * margY P y))

/-- Work extracted along the trajectory (initial microstate `x`, outcome `y`) of the feedback
protocol: quench `H0 -> Hy y` at fixed `x` (extracted work `H0 x - Hy y x`), relax in contact with
the bath (no work), and return quasi-statically to `H0` in equilibrium (extracted work
`F(Hy y) - F(H0)`). -/
noncomputable def feedbackWork (kT : ℝ) (H0 : X → ℝ) (Hy : Y → X → ℝ) (x : X) (y : Y) : ℝ :=
  (H0 x - Hy y x) + (eqFree kT (Hy y) - eqFree kT H0)

/-- Mean extracted work over the joint law `P`. -/
noncomputable def meanFeedbackWork (kT : ℝ) (H0 : X → ℝ) (Hy : Y → X → ℝ) (P : X → Y → ℝ) : ℝ :=
  ∑ x, ∑ y, P x y * feedbackWork kT H0 Hy x y

theorem feedbackWork_eq_log [Nonempty X] {kT : ℝ} (hk : 0 < kT) (H0 : X → ℝ) (Hy : Y → X → ℝ)
    (x : X) (y : Y) :
    feedbackWork kT H0 Hy x y =
      kT * (Real.log (gibbs kT (Hy y) x) - Real.log (gibbs kT H0 x)) := by
  unfold feedbackWork
  rw [mul_sub, kT_mul_log_gibbs hk, kT_mul_log_gibbs hk]
  ring

theorem le_margX {P : X → Y → ℝ} (hP : ∀ x y, 0 ≤ P x y) (x : X) (y : Y) :
    P x y ≤ margX P x :=
  Finset.single_le_sum (f := fun y => P x y) (fun y _ => hP x y) (Finset.mem_univ y)

theorem le_margY {P : X → Y → ℝ} (hP : ∀ x y, 0 ≤ P x y) (x : X) (y : Y) :
    P x y ≤ margY P y :=
  Finset.single_le_sum (f := fun x => P x y) (fun x _ => hP x y) (Finset.mem_univ x)

/-- Termwise form of mutual information. -/
theorem mutualInfo_eq {P : X → Y → ℝ} (hP : ∀ x y, 0 ≤ P x y) :
    mutualInfo P = ∑ x, ∑ y, P x y *
      (Real.log (P x y) - Real.log (margX P x) - Real.log (margY P y)) := by
  unfold mutualInfo
  refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
  by_cases h : P x y = 0
  · simp [h]
  · have hpos : 0 < P x y := lt_of_le_of_ne (hP x y) (Ne.symm h)
    have hx : 0 < margX P x := lt_of_lt_of_le hpos (le_margX hP x y)
    have hy : 0 < margY P y := lt_of_lt_of_le hpos (le_margY hP x y)
    rw [Real.log_div hpos.ne' (mul_pos hx hy).ne', Real.log_mul hx.ne' hy.ne']
    ring

/-- For each outcome `y`: `∑_x P(x,y) log π_y(x) ≤ ∑_x P(x,y) (log P(x,y) - log P_Y(y))`
(Gibbs' inequality for the posterior). -/
theorem sum_log_gibbs_le [Nonempty X] {kT : ℝ} {P : X → Y → ℝ} (hP : ∀ x y, 0 ≤ P x y)
    (Hy : X → ℝ) (y : Y) :
    ∑ x, P x y * Real.log (gibbs kT Hy x) ≤
      ∑ x, P x y * (Real.log (P x y) - Real.log (margY P y)) := by
  have hb : ∀ x, 0 ≤ margY P y * gibbs kT Hy x := by
    intro x
    exact mul_nonneg (Finset.sum_nonneg fun x _ => hP x y) (gibbs_pos kT Hy x).le
  have hab : ∀ x, P x y ≠ 0 → 0 < margY P y * gibbs kT Hy x := by
    intro x h
    have hpos : 0 < P x y := lt_of_le_of_ne (hP x y) (Ne.symm h)
    exact mul_pos (lt_of_lt_of_le hpos (le_margY hP x y)) (gibbs_pos kT Hy x)
  have h1 := Formal.Stats.ContrastiveInfo.sum_mul_log_div_le (a := fun x => P x y)
    (b := fun x => margY P y * gibbs kT Hy x) (fun x => hP x y) hb hab
  have h2 : ∑ x, margY P y * gibbs kT Hy x = margY P y := by
    rw [← Finset.mul_sum, gibbs_sum, mul_one]
  have h3 : ∑ x, P x y = margY P y := rfl
  rw [h2, h3, sub_self] at h1
  have key : ∀ x, P x y * Real.log (margY P y * gibbs kT Hy x / P x y) =
      P x y * Real.log (gibbs kT Hy x) + P x y * (Real.log (margY P y) - Real.log (P x y)) := by
    intro x
    by_cases h : P x y = 0
    · simp [h]
    · have hpos : 0 < P x y := lt_of_le_of_ne (hP x y) (Ne.symm h)
      have hm : 0 < margY P y := lt_of_lt_of_le hpos (le_margY hP x y)
      rw [Real.log_div (mul_pos hm (gibbs_pos kT Hy x)).ne' h,
        Real.log_mul hm.ne' (gibbs_pos kT Hy x).ne']
      ring
  simp only [key, Finset.sum_add_distrib] at h1
  have e : ∀ x, P x y * (Real.log (P x y) - Real.log (margY P y)) =
      -(P x y * (Real.log (margY P y) - Real.log (P x y))) := fun x => by ring
  simp only [e, Finset.sum_neg_distrib]
  linarith

/-- **Finite-state Sagawa-Ueda-type feedback bound.**
Let `kT > 0`, `P` a joint law of the initial microstate `x` and measurement outcome `y`,
`H0` the initial Hamiltonian and `Hy y` the Hamiltonian applied after outcome `y`.
In the quench-relax-return protocol, the mean extracted work satisfies
`⟨W_ext⟩ ≤ kT (I(X;Y) + KL(P_X ‖ π_{H0}))`.
The KL term is `(F_neq(P_X; H0) - F_eq(H0)) / kT`, the free energy the initial state carries
above equilibrium. -/
theorem feedback_work_le [Nonempty X] {kT : ℝ} (hk : 0 < kT) {P : X → Y → ℝ}
    (hP : ∀ x y, 0 ≤ P x y) (H0 : X → ℝ) (Hy : Y → X → ℝ) :
    meanFeedbackWork kT H0 Hy P ≤
      kT * (mutualInfo P + Solved.Stats.finKL (margX P) (gibbs kT H0)) := by
  have hwork : meanFeedbackWork kT H0 Hy P =
      kT * ∑ y, ∑ x, P x y * (Real.log (gibbs kT (Hy y) x) - Real.log (gibbs kT H0 x)) := by
    unfold meanFeedbackWork
    rw [Finset.sum_comm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun y _ => ?_
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [feedbackWork_eq_log hk]
    ring
  have hy : ∀ y, ∑ x, P x y * (Real.log (gibbs kT (Hy y) x) - Real.log (gibbs kT H0 x)) ≤
      ∑ x, P x y * (Real.log (P x y) - Real.log (margY P y) - Real.log (gibbs kT H0 x)) := by
    intro y
    have h := sum_log_gibbs_le (kT := kT) hP (Hy y) y
    have e1 : ∀ x, P x y * (Real.log (gibbs kT (Hy y) x) - Real.log (gibbs kT H0 x)) =
        P x y * Real.log (gibbs kT (Hy y) x) - P x y * Real.log (gibbs kT H0 x) :=
      fun x => by ring
    have e2 : ∀ x, P x y * (Real.log (P x y) - Real.log (margY P y) - Real.log (gibbs kT H0 x)) =
        P x y * (Real.log (P x y) - Real.log (margY P y)) - P x y * Real.log (gibbs kT H0 x) :=
      fun x => by ring
    simp only [e1, e2, Finset.sum_sub_distrib]
    linarith
  have hsumy := Finset.sum_le_sum (s := Finset.univ) (fun y _ => hy y)
  have hrhs : ∑ y, ∑ x, P x y *
        (Real.log (P x y) - Real.log (margY P y) - Real.log (gibbs kT H0 x)) =
      mutualInfo P + Solved.Stats.finKL (margX P) (gibbs kT H0) := by
    rw [mutualInfo_eq hP, finKL_eq_sum_log_sub (gibbs_pos kT H0)]
    have hkl : ∑ x, margX P x * (Real.log (margX P x) - Real.log (gibbs kT H0 x)) =
        ∑ x, ∑ y, P x y * (Real.log (margX P x) - Real.log (gibbs kT H0 x)) := by
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [margX, Finset.sum_mul]
    rw [hkl, Finset.sum_comm, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun y _ => ?_
    ring
  rw [hwork]
  exact mul_le_mul_of_nonneg_left (hrhs ▸ hsumy) hk.le

/-- **Sagawa-Ueda-type bound from an equilibrium initial state.**
If the system starts in the Gibbs state of `H0` (so `ΔF = 0` for the cycle `H0 -> H0`), then
`⟨W_ext⟩ ≤ kT · I(X;Y)`. -/
theorem feedback_work_le_mutualInfo [Nonempty X] {kT : ℝ} (hk : 0 < kT) {P : X → Y → ℝ}
    (hP : ∀ x y, 0 ≤ P x y) (H0 : X → ℝ) (hX : ∀ x, margX P x = gibbs kT H0 x)
    (Hy : Y → X → ℝ) :
    meanFeedbackWork kT H0 Hy P ≤ kT * mutualInfo P := by
  have h := feedback_work_le hk hP H0 Hy
  have hz : Solved.Stats.finKL (margX P) (gibbs kT H0) = 0 := by
    have : margX P = gibbs kT H0 := funext hX
    rw [this]
    unfold Solved.Stats.finKL
    refine Finset.sum_eq_zero fun x _ => ?_
    rw [div_self (gibbs_pos kT H0 x).ne', Real.log_one, mul_zero]
  rw [hz, add_zero] at h
  exact h

/-- **Attainment in the matched case.** If the system starts in the Gibbs state of `H0` and
the feedback Hamiltonian is matched to the posterior, `P(x,y) = P_Y(y) π_{Hy y}(x)`, then
`⟨W_ext⟩ = kT · I(X;Y)`. -/
theorem feedback_work_eq_mutualInfo_matched [Nonempty X] {kT : ℝ} (hk : 0 < kT)
    {P : X → Y → ℝ} (hP : ∀ x y, 0 ≤ P x y)
    (H0 : X → ℝ) (Hy : Y → X → ℝ)
    (hX : ∀ x, margX P x = gibbs kT H0 x)
    (hmatch : ∀ x y, P x y = margY P y * gibbs kT (Hy y) x) :
    meanFeedbackWork kT H0 Hy P = kT * mutualInfo P := by
  have hI : mutualInfo P = ∑ x, ∑ y, P x y *
      (Real.log (gibbs kT (Hy y) x) - Real.log (gibbs kT H0 x)) := by
    unfold mutualInfo
    refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
    by_cases h : P x y = 0
    · simp [h]
    · have hpos : 0 < P x y := lt_of_le_of_ne (hP x y) (Ne.symm h)
      have hm : 0 < margY P y := lt_of_lt_of_le hpos (le_margY hP x y)
      have hq : P x y / (margX P x * margY P y) = gibbs kT (Hy y) x / gibbs kT H0 x := by
        rw [hX x, hmatch x y]
        field_simp [(gibbs_pos kT H0 x).ne', hm.ne']
      rw [hq, Real.log_div (gibbs_pos kT (Hy y) x).ne' (gibbs_pos kT H0 x).ne']
  rw [hI, meanFeedbackWork, Finset.mul_sum]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [feedbackWork_eq_log hk]
  ring

/-- **Non-vacuous attainment.** If every `P x y > 0`, take `H0 = -kT log P_X` (so the initial state
is `P_X`) and `H_y = -kT log P(. | y)`; then the matched hypotheses hold and
`⟨W_ext⟩ = kT · I(X;Y)`. Error-free measurements (posteriors with zeros, e.g. a Szilard bit with
`I = log 2`) are not covered: Gibbs states have full support, so there the bound is only approached. -/
theorem feedback_work_eq_mutualInfo_positive [Nonempty X] [Nonempty Y] {kT : ℝ} (hk : 0 < kT)
    {P : X → Y → ℝ} (hpos : ∀ x y, 0 < P x y) (hsum : ∑ x, ∑ y, P x y = 1) :
    meanFeedbackWork kT (fun x => -kT * Real.log (margX P x))
        (fun y x => -kT * Real.log (P x y / margY P y)) P = kT * mutualInfo P := by
  have hP : ∀ x y, 0 ≤ P x y := fun x y => (hpos x y).le
  have hXp : ∀ x, 0 < margX P x := fun x => Finset.sum_pos (fun y _ => hpos x y) Finset.univ_nonempty
  have hYp : ∀ y, 0 < margY P y := fun y => Finset.sum_pos (fun x _ => hpos x y) Finset.univ_nonempty
  have hX1 : ∑ x, margX P x = 1 := hsum
  have hY1 : ∀ y, ∑ x, P x y / margY P y = 1 := fun y => by
    rw [← Finset.sum_div]; exact div_self (hYp y).ne'
  have hgX : gibbs kT (fun x => -kT * Real.log (margX P x)) = margX P :=
    gibbs_neg_kT_log hk hXp hX1
  have hgY : ∀ y, gibbs kT (fun x => -kT * Real.log (P x y / margY P y)) =
      fun x => P x y / margY P y := fun y =>
    gibbs_neg_kT_log hk (fun x => div_pos (hpos x y) (hYp y)) (hY1 y)
  refine feedback_work_eq_mutualInfo_matched hk hP _ _ (fun x => by rw [hgX]) (fun x y => ?_)
  show P x y = margY P y * gibbs kT (fun x => -kT * Real.log (P x y / margY P y)) x
  rw [hgY y]
  field_simp [(hYp y).ne']

end Feedback

end Gibbs

end Formal.Physics.InfoThermo
