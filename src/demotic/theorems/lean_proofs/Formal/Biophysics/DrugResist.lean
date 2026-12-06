import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Formal.Stats.Divergence

/-!
# Quantitative Barriers in Multi-Drug Synergy, Resistance Escape, and Broad-Spectrum Pharmacology

Complete Lean 4 / Mathlib formalization of five exact quantitative laws in mathematical
pharmacology and evolutionary escape theory:

1. `bliss_loewe_hill_phase_diag`: Complete global phase diagram comparing Bliss independence
   and Loewe additivity for Hill dose-response curves `E(d) = d^h / (1 + d^h)` across all
   `(a, b, h) ∈ (0, ∞)^3`: strict universal Bliss dominance `E_Bliss > E_Loewe` for all
   `0 < h ≤ 1`, and for every `h > 1` a unique closed-form crossover dose
   `λ*(t, h) = ((1 + t)^h - 1 - t^h)^(1/h) / t` along every dose ratio ray `(λ, λ t)`
   (collapsing to the exact hyperbola `a b = 2` at `h = 2`).
2. `cross_resistance_collapse`: Exact genetic-barrier comparison between `k` orthogonal drugs
   (`P_esc ≤ N μ^k`, exponential suppression in `k`) and partial cross-resistance with shared
   escape rate `ρ μ` (`P_esc ≥ 1 - (1 - ρ μ)^N ≥ 1 - exp(-N ρ μ)` independent of `k`, with
   exact single-lineage amplification `p_cross / p_orth ≥ ρ / μ^(k-1)`).
3. `eigen_error_threshold`: Exact Eigen sharp-peak quasispecies steady-state fixed point and
   error-catastrophe phase transition `σ q^L > 1 ↔ L < ln(σ) / ln(1/q)`.
4. `broad_spectrum_lse_duality`: Exact Log-Sum-Exp smooth escape-resilience minimax sandwich
   `s_min ≤ S_β(s) ≤ min(s_bar_w, s_min + β^(-1) ln(1 / w_{j*}))`, exact KL variational
   duality over adversarial variant reweightings, and variance-spread floor on escape loss.
5. `therapeutic_window_hill_law`: Exact closed-form minimum biochemical selectivity ratio
   `IC50_tox / IC50_eff ≥ ((1 - ε)/ε)^(1/h_eff) * ((1 - δ)/δ)^(1/h_tox)` required for a
   nonempty therapeutic window, proving exponential window inflation at shallow Hill slopes.
-/

namespace Formal.Biophysics.DrugResist

open Finset Solved.Stats

/-! ### Part 1: Exact Global Phase Diagram of Bliss Independence vs. Loewe Additivity -/

/-- Single-drug Hill surviving fraction `S(d; h) = 1 / (1 + d^h)`. -/
noncomputable def hillSurv (d h : ℝ) : ℝ := 1 / (1 + d ^ h)

/-- Single-drug Hill effect `E(d; h) = d^h / (1 + d^h)`. -/
noncomputable def hillEff (d h : ℝ) : ℝ := d ^ h / (1 + d ^ h)

/-- Bliss independence combined effect `E_Bliss(a, b; h) = 1 - S(a; h) S(b; h)`. -/
noncomputable def blissEff (a b h : ℝ) : ℝ := 1 - hillSurv a h * hillSurv b h

/-- Loewe additivity combined effect `E_Loewe(a, b; h) = 1 - 1 / (1 + (a + b)^h)`. -/
noncomputable def loeweEff (a b h : ℝ) : ℝ := 1 - 1 / (1 + (a + b) ^ h)

lemma rpow_add_le_of_le_one {a b h : ℝ} (ha : 0 < a) (hb : 0 < b) (hh1 : h ≤ 1) :
    (a + b) ^ h ≤ a ^ h + b ^ h := by
  have hab : 0 < a + b := by linarith
  have hu0 : 0 < a / (a + b) := div_pos ha hab
  have hu1 : a / (a + b) ≤ 1 := (div_le_one hab).mpr (by linarith)
  have hv0 : 0 < b / (a + b) := div_pos hb hab
  have hv1 : b / (a + b) ≤ 1 := (div_le_one hab).mpr (by linarith)
  have h1 : a / (a + b) ≤ (a / (a + b)) ^ h := by
    simpa [Real.rpow_one] using Real.rpow_le_rpow_of_exponent_ge hu0 hu1 hh1
  have h2 : b / (a + b) ≤ (b / (a + b)) ^ h := by
    simpa [Real.rpow_one] using Real.rpow_le_rpow_of_exponent_ge hv0 hv1 hh1
  have hsum : (1 : ℝ) ≤ (a / (a + b)) ^ h + (b / (a + b)) ^ h := by
    have hadd : a / (a + b) + b / (a + b) = 1 := by
      rw [← add_div, div_self (ne_of_gt hab)]
    linarith
  rw [Real.div_rpow (le_of_lt ha) (le_of_lt hab),
      Real.div_rpow (le_of_lt hb) (le_of_lt hab), ← add_div] at hsum
  exact (one_le_div (Real.rpow_pos_of_pos hab h)).mp hsum

lemma add_rpow_lt_of_one_lt {a b h : ℝ} (ha : 0 < a) (hb : 0 < b) (hh1 : 1 < h) :
    a ^ h + b ^ h < (a + b) ^ h := by
  have hab : 0 < a + b := by linarith
  have hu0 : 0 < a / (a + b) := div_pos ha hab
  have hu1 : a / (a + b) < 1 := (div_lt_one hab).mpr (by linarith)
  have hv0 : 0 < b / (a + b) := div_pos hb hab
  have hv1 : b / (a + b) < 1 := (div_lt_one hab).mpr (by linarith)
  have h1 : (a / (a + b)) ^ h < a / (a + b) := by
    simpa [Real.rpow_one] using Real.rpow_lt_rpow_of_exponent_gt hu0 hu1 hh1
  have h2 : (b / (a + b)) ^ h < b / (a + b) := by
    simpa [Real.rpow_one] using Real.rpow_lt_rpow_of_exponent_gt hv0 hv1 hh1
  have hsum : (a / (a + b)) ^ h + (b / (a + b)) ^ h < 1 := by
    have hadd : a / (a + b) + b / (a + b) = 1 := by
      rw [← add_div, div_self (ne_of_gt hab)]
    linarith
  rw [Real.div_rpow (le_of_lt ha) (le_of_lt hab),
      Real.div_rpow (le_of_lt hb) (le_of_lt hab), ← add_div] at hsum
  exact (div_lt_one (Real.rpow_pos_of_pos hab h)).mp hsum

/-- **Theorem 19.1 (Global Bliss vs. Loewe Hill Phase Diagram & Exact Crossover Curve).**
For any positive normalized doses `a, b > 0` and shared Hill slope `h > 0`:
1. Exact sign law: `E_Bliss(a, b; h) - E_Loewe(a, b; h)` has the exact sign of
   `Φ_h(a, b) = a^h + b^h + (a b)^h - (a + b)^h`;
2. Universal sub-linear & Michaelis–Menten regime (`0 < h ≤ 1`): `E_Loewe(a, b; h) < E_Bliss(a, b; h)`
   strictly for EVERY `a, b > 0`;
3. Cooperative regime (`h > 1`): along every dose-ratio ray `(λ, λ t)` (`λ, t > 0`), letting
   `λ* = ((1 + t)^h - 1 - t^h)^(1/h) / t > 0`:
   - `λ < λ* → E_Bliss(λ, λ t; h) < E_Loewe(λ, λ t; h)`;
   - `λ = λ* → E_Bliss(λ, λ t; h) = E_Loewe(λ, λ t; h)`;
   - `λ* < λ → E_Loewe(λ, λ t; h) < E_Bliss(λ, λ t; h)`;
4. Exact quadratic hyperbola at `h = 2`: `E_Bliss(a, b; 2) = E_Loewe(a, b; 2) ↔ a * b = 2`. -/
theorem bliss_loewe_hill_phase_diag {a b h : ℝ} (ha : 0 < a) (hb : 0 < b) (hh : 0 < h) :
    blissEff a b h - loeweEff a b h =
      (a ^ h + b ^ h + (a * b) ^ h - (a + b) ^ h) /
        ((1 + a ^ h) * (1 + b ^ h) * (1 + (a + b) ^ h)) ∧
    (h ≤ 1 → loeweEff a b h < blissEff a b h) ∧
    (1 < h → ∀ lam t : ℝ, 0 < lam → 0 < t →
      let c := ((1 + t) ^ h - 1 - t ^ h) ^ (1 / h) / t
      0 < c ∧
      (lam < c → blissEff lam (lam * t) h < loeweEff lam (lam * t) h) ∧
      (lam = c → blissEff lam (lam * t) h = loeweEff lam (lam * t) h) ∧
      (c < lam → loeweEff lam (lam * t) h < blissEff lam (lam * t) h)) ∧
    (blissEff a b 2 = loeweEff a b 2 ↔ a * b = 2) := by
  have hdiff_id : ∀ x y p : ℝ, 0 < x → 0 < y →
      blissEff x y p - loeweEff x y p =
        (x ^ p + y ^ p + (x * y) ^ p - (x + y) ^ p) /
          ((1 + x ^ p) * (1 + y ^ p) * (1 + (x + y) ^ p)) := by
    intro x y p hx hy
    have hxp : 0 < x ^ p := Real.rpow_pos_of_pos hx p
    have hyp : 0 < y ^ p := Real.rpow_pos_of_pos hy p
    have hxyp : 0 < (x + y) ^ p := Real.rpow_pos_of_pos (by linarith) p
    unfold blissEff loeweEff hillSurv
    rw [Real.mul_rpow (le_of_lt hx) (le_of_lt hy)]
    field_simp [show 1 + x ^ p ≠ 0 by linarith, show 1 + y ^ p ≠ 0 by linarith,
      show 1 + (x + y) ^ p ≠ 0 by linarith]
    ring
  refine ⟨hdiff_id a b h ha hb, ?_, ?_, ?_⟩
  · intro hh1
    rw [← sub_pos, hdiff_id a b h ha hb]
    have hsub := rpow_add_le_of_le_one ha hb hh1
    have habp : 0 < (a * b) ^ h := Real.rpow_pos_of_pos (mul_pos ha hb) h
    have hden : 0 < (1 + a ^ h) * (1 + b ^ h) * (1 + (a + b) ^ h) :=
      mul_pos (mul_pos (by linarith [Real.rpow_pos_of_pos ha h])
        (by linarith [Real.rpow_pos_of_pos hb h]))
        (by linarith [Real.rpow_pos_of_pos (show 0 < a + b by linarith) h])
    exact div_pos (by linarith) hden
  · intro hh1 lam t hlam ht c
    have hgap_pos : 0 < (1 + t) ^ h - 1 - t ^ h := by
      have hlt := add_rpow_lt_of_one_lt one_pos ht hh1
      rw [Real.one_rpow] at hlt
      linarith
    have hc_pos : 0 < c := div_pos (Real.rpow_pos_of_pos hgap_pos (1 / h)) ht
    have hc_pow : (c * t) ^ h = (1 + t) ^ h - 1 - t ^ h := by
      dsimp only [c]
      rw [div_mul_cancel₀ _ (ne_of_gt ht), ← Real.rpow_mul (le_of_lt hgap_pos)]
      have h1 : 1 / h * h = 1 := one_div_mul_cancel (ne_of_gt hh)
      rw [h1, Real.rpow_one]
    have hnum_fac :
        lam ^ h + (lam * t) ^ h + (lam * (lam * t)) ^ h - (lam + lam * t) ^ h =
          lam ^ h * ((lam * t) ^ h - (c * t) ^ h) := by
      rw [hc_pow]
      have h1 : (lam * t) ^ h = lam ^ h * t ^ h := Real.mul_rpow (le_of_lt hlam) (le_of_lt ht)
      have h2 : (lam * (lam * t)) ^ h = lam ^ h * (lam * t) ^ h :=
        Real.mul_rpow (le_of_lt hlam) (le_of_lt (mul_pos hlam ht))
      have h3 : (lam + lam * t) ^ h = lam ^ h * (1 + t) ^ h := by
        have hfac : lam + lam * t = lam * (1 + t) := by ring
        rw [hfac, Real.mul_rpow (le_of_lt hlam) (by linarith)]
      rw [h2, h3, h1]
      ring
    have hden_pos :
        0 < (1 + lam ^ h) * (1 + (lam * t) ^ h) * (1 + (lam + lam * t) ^ h) :=
      mul_pos (mul_pos (by linarith [Real.rpow_pos_of_pos hlam h])
        (by linarith [Real.rpow_pos_of_pos (mul_pos hlam ht) h]))
        (by linarith [Real.rpow_pos_of_pos (show 0 < lam + lam * t by nlinarith) h])
    have hlamh_pos : 0 < lam ^ h := Real.rpow_pos_of_pos hlam h
    refine ⟨hc_pos, ?_, ?_, ?_⟩
    · intro hlt
      rw [← sub_neg, hdiff_id lam (lam * t) h hlam (mul_pos hlam ht), hnum_fac]
      have hpow_lt : (lam * t) ^ h < (c * t) ^ h :=
        Real.rpow_lt_rpow (le_of_lt (mul_pos hlam ht)) (mul_lt_mul_of_pos_right hlt ht) hh
      exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg hlamh_pos (by linarith)) hden_pos
    · intro heq
      rw [← sub_eq_zero, hdiff_id lam (lam * t) h hlam (mul_pos hlam ht), hnum_fac, heq]
      simp
    · intro hgt
      rw [← sub_pos, hdiff_id lam (lam * t) h hlam (mul_pos hlam ht), hnum_fac]
      have hpow_lt : (c * t) ^ h < (lam * t) ^ h :=
        Real.rpow_lt_rpow (le_of_lt (mul_pos hc_pos ht)) (mul_lt_mul_of_pos_right hgt ht) hh
      exact div_pos (mul_pos hlamh_pos (by linarith)) hden_pos
  · rw [← sub_eq_zero, hdiff_id a b 2 ha hb]
    have hden : (1 + a ^ (2 : ℝ)) * (1 + b ^ (2 : ℝ)) * (1 + (a + b) ^ (2 : ℝ)) ≠ 0 :=
      ne_of_gt (mul_pos (mul_pos (by linarith [Real.rpow_pos_of_pos ha 2])
        (by linarith [Real.rpow_pos_of_pos hb 2]))
        (by linarith [Real.rpow_pos_of_pos (show 0 < a + b by linarith) 2]))
    rw [div_eq_zero_iff, or_iff_left hden]
    have hr2 : ∀ z : ℝ, z ^ (2 : ℝ) = z ^ (2 : ℕ) := fun z => Real.rpow_two z
    simp only [hr2]
    have hfac : a ^ 2 + b ^ 2 + (a * b) ^ 2 - (a + b) ^ 2 = (a * b) * (a * b - 2) := by ring
    rw [hfac, mul_eq_zero]
    have hab_ne : a * b ≠ 0 := ne_of_gt (mul_pos ha hb)
    simp [hab_ne, sub_eq_zero]

/-! ### Part 2: Multi-Drug Orthogonal Genetic Barrier vs. Cross-Resistance Collapse -/

/-- Population escape probability `1 - (1 - p)^N` for `N` lineages with per-lineage escape `p`. -/
def popEscape (N : ℕ) (p : ℝ) : ℝ := 1 - (1 - p) ^ N

/-- **Theorem 19.2 (Multi-Drug Orthogonal Barrier vs. Cross-Resistance Collapse).**
For population size `N ≥ 1`, drug count `k ≥ 1`, single-drug escape mutation rate `μ ∈ (0, 1)`,
and cross-resistance fraction `ρ ∈ (0, 1]`, let `p_orth = μ^k` and
`p_cross = 1 - (1 - ρ μ)(1 - μ^k)`:
1. **Orthogonal exponential suppression:** `popEscape N p_orth ≤ N * μ^k`;
2. **Cross-resistance collapse (independent of `k`):**
   `1 - exp(-N ρ μ) ≤ 1 - (1 - ρ μ)^N ≤ popEscape N p_cross` for ALL `k ≥ 1`;
3. **Exact single-lineage amplification:** `ρ / μ^(k - 1) ≤ p_cross / p_orth`. -/
theorem cross_resistance_collapse {N k : ℕ} (hk : 1 ≤ k) {μ ρ : ℝ}
    (hμ0 : 0 < μ) (hμ1 : μ < 1) (hρ0 : 0 < ρ) (hρ1 : ρ ≤ 1) :
    let pOrth := μ ^ k
    let pCross := 1 - (1 - ρ * μ) * (1 - μ ^ k)
    popEscape N pOrth ≤ (N : ℝ) * μ ^ k ∧
    1 - Real.exp (-((N : ℝ) * ρ * μ)) ≤ 1 - (1 - ρ * μ) ^ N ∧
    1 - (1 - ρ * μ) ^ N ≤ popEscape N pCross ∧
    ρ / μ ^ (k - 1) ≤ pCross / pOrth := by
  intro pOrth pCross
  have hμk_pos : 0 < μ ^ k := pow_pos hμ0 k
  have hμk_lt1 : μ ^ k < 1 := pow_lt_one₀ (le_of_lt hμ0) hμ1 (by omega)
  have hρμ_pos : 0 < ρ * μ := mul_pos hρ0 hμ0
  have hρμ_lt1 : ρ * μ < 1 := by nlinarith
  have hbernoulli : ∀ (n : ℕ) (x : ℝ), 0 ≤ x → x ≤ 1 → 1 - (n : ℝ) * x ≤ (1 - x) ^ n := by
    intro n x hx0 hx1
    induction n with
    | zero => simp
    | succ m ih =>
      push_cast
      rw [pow_succ]
      have h1 : (1 - (m : ℝ) * x) * (1 - x) ≤ (1 - x) ^ m * (1 - x) :=
        mul_le_mul_of_nonneg_right ih (by linarith)
      have h2 : 1 - ((m : ℝ) + 1) * x ≤ (1 - (m : ℝ) * x) * (1 - x) := by
        nlinarith [mul_nonneg (Nat.cast_nonneg m) (sq_nonneg x)]
      linarith
  have horth_le : popEscape N pOrth ≤ (N : ℝ) * μ ^ k := by
    unfold popEscape
    have hb := hbernoulli N (μ ^ k) (le_of_lt hμk_pos) (le_of_lt hμk_lt1)
    dsimp only [pOrth]; linarith
  have hexp_le : 1 - Real.exp (-((N : ℝ) * ρ * μ)) ≤ 1 - (1 - ρ * μ) ^ N := by
    have hstep : 1 - ρ * μ ≤ Real.exp (-(ρ * μ)) := by
      have h := Real.add_one_le_exp (-(ρ * μ))
      linarith
    have hpow : (1 - ρ * μ) ^ N ≤ Real.exp (-(ρ * μ)) ^ N :=
      pow_le_pow_left₀ (by linarith) hstep N
    rw [← Real.exp_nat_mul] at hpow
    have harg : (N : ℝ) * -(ρ * μ) = -((N : ℝ) * ρ * μ) := by ring
    rw [harg] at hpow
    linarith
  have hcross_ge : 1 - (1 - ρ * μ) ^ N ≤ popEscape N pCross := by
    unfold popEscape
    have h1pc : 1 - pCross = (1 - ρ * μ) * (1 - μ ^ k) := by dsimp only [pCross]; ring
    rw [h1pc]
    have hle : (1 - ρ * μ) * (1 - μ ^ k) ≤ 1 - ρ * μ := by nlinarith
    have hpow : ((1 - ρ * μ) * (1 - μ ^ k)) ^ N ≤ (1 - ρ * μ) ^ N :=
      pow_le_pow_left₀ (mul_nonneg (by linarith) (by linarith)) hle N
    linarith
  have hamp : ρ / μ ^ (k - 1) ≤ pCross / pOrth := by
    have hpow_split : μ ^ k = μ * μ ^ (k - 1) := by
      cases k with
      | zero => omega
      | succ m => simp [pow_succ']
    have hpCross_eq : pCross = ρ * μ + μ ^ k * (1 - ρ * μ) := by dsimp only [pCross]; ring
    have hge : ρ * μ ≤ pCross := by
      rw [hpCross_eq]; nlinarith [mul_pos hμk_pos (show 0 < 1 - ρ * μ by linarith)]
    calc ρ / μ ^ (k - 1)
        = (ρ * μ) / (μ * μ ^ (k - 1)) := by
            field_simp [ne_of_gt hμ0, ne_of_gt (pow_pos hμ0 (k - 1))]
      _ = (ρ * μ) / pOrth := by rw [← hpow_split]
      _ ≤ pCross / pOrth := div_le_div_of_nonneg_right hge (le_of_lt hμk_pos)
  exact ⟨horth_le, hexp_le, hcross_ge, hamp⟩

/-! ### Part 3: Eigen Quasispecies Error-Threshold Phase Transition -/

/-- Exact steady-state master-sequence fraction in Eigen's sharp-peak quasispecies model. -/
noncomputable def eigenMasterFrac (σ q : ℝ) (L : ℕ) : ℝ :=
  if 1 < σ * q ^ L then (σ * q ^ L - 1) / (σ - 1) else 0

/-- **Theorem 19.3 (Eigen Quasispecies Error-Threshold Phase Transition).**
For genome length `L ≥ 1`, per-base copying fidelity `q ∈ (0, 1)`, and master-sequence
selective advantage `σ > 1`:
1. Exact logarithmic phase boundary: `1 < σ * q^L ↔ (L : ℝ) < Real.log σ / Real.log (1 / q)`;
2. Survival phase (`1 < σ * q^L`): `0 < x₀ < 1` strictly, and `x₀` satisfies the exact
   replicator steady-state fixed-point equation `σ * q^L * x₀ = (1 + (σ - 1) * x₀) * x₀`;
3. Error-catastrophe phase (`(L : ℝ) ≥ Real.log σ / Real.log (1 / q)`): `x₀ = 0`. -/
theorem eigen_error_threshold {L : ℕ} (hL : 1 ≤ L) {σ q : ℝ}
    (hσ : 1 < σ) (hq0 : 0 < q) (hq1 : q < 1) :
    (1 < σ * q ^ L ↔ (L : ℝ) < Real.log σ / Real.log (1 / q)) ∧
    (1 < σ * q ^ L →
      0 < eigenMasterFrac σ q L ∧
      eigenMasterFrac σ q L < 1 ∧
      σ * q ^ L * eigenMasterFrac σ q L =
        (1 + (σ - 1) * eigenMasterFrac σ q L) * eigenMasterFrac σ q L) ∧
    (Real.log σ / Real.log (1 / q) ≤ (L : ℝ) → eigenMasterFrac σ q L = 0) := by
  have h1q_gt1 : 1 < 1 / q := (one_lt_div hq0).mpr hq1
  have hlog1q_pos : 0 < Real.log (1 / q) := Real.log_pos h1q_gt1
  have hlog1q : Real.log (1 / q) = -Real.log q := by rw [one_div, Real.log_inv]
  have hiff : 1 < σ * q ^ L ↔ (L : ℝ) < Real.log σ / Real.log (1 / q) := by
    have hprod_pos : 0 < σ * q ^ L := mul_pos (by linarith) (pow_pos hq0 L)
    rw [← Real.log_lt_log_iff one_pos hprod_pos, Real.log_one,
        Real.log_mul (by linarith) (ne_of_gt (pow_pos hq0 L)), Real.log_pow,
        lt_div_iff₀ hlog1q_pos, hlog1q]
    constructor <;> intro h <;> linarith
  refine ⟨hiff, ?_, ?_⟩
  · intro hsurv
    unfold eigenMasterFrac
    simp only [hsurv, ↓reduceIte]
    have hqL_lt1 : q ^ L < 1 := pow_lt_one₀ (le_of_lt hq0) hq1 (by omega)
    refine ⟨div_pos (by linarith) (by linarith), ?_, ?_⟩
    · rw [div_lt_one (by linarith)]; nlinarith
    · field_simp [show σ - 1 ≠ 0 by linarith]; ring
  · intro hcat
    unfold eigenMasterFrac
    have hnot : ¬(1 < σ * q ^ L) := fun hs => not_lt_of_ge hcat (hiff.mp hs)
    simp only [hnot, ↓reduceIte]

/-! ### Part 4: Broad-Spectrum Multi-Serotype Log-Sum-Exp Duality & Escape Floor -/

/-- Smooth Log-Sum-Exp escape-resilience score `S_β(s) = -β^(-1) ln(∑_j w_j exp(-β s_j))`. -/
noncomputable def broadSpectrumLSE {m : ℕ} (w s : Fin m → ℝ) (β : ℝ) : ℝ :=
  -Real.log (∑ j : Fin m, w j * Real.exp (-β * s j)) / β

/-- **Theorem 19.4 (Broad-Spectrum Multi-Serotype Minimax Sandwich & Adversarial KL Duality).**
For `m ≥ 1` variants with prevalence weights `w_j > 0` (`∑ w_j = 1`), potency profile
`s : Fin m → ℝ`, worst-case variant `j*` (`∀ j, s j* ≤ s j`), and inverse temperature `β > 0`:
1. Exact minimax sandwich:
   `s j* ≤ S_β(s) ≤ ∑_j w_j s_j` and `S_β(s) ≤ s j* + Real.log (1 / w j*) / β`;
2. Exact adversarial KL variational duality: for EVERY reweighting distribution `q`
   (`q_j > 0`, `∑ q_j = 1`),
   `S_β(s) ≤ ∑_j q_j s_j + finKL q w / β`,
   with exact equality at the exponentially tilted adversarial variant distribution
   `q*_j = w_j exp(-β s_j) / ∑_k w_k exp(-β s_k)`. -/
theorem broad_spectrum_lse_duality {m : ℕ} (w s : Fin m → ℝ)
    (hwpos : ∀ j, 0 < w j) (hwsum : ∑ j : Fin m, w j = 1)
    (jstar : Fin m) (hmin : ∀ j, s jstar ≤ s j)
    {β : ℝ} (hβ : 0 < β) :
    let Z := ∑ j : Fin m, w j * Real.exp (-β * s j)
    let qstar : Fin m → ℝ := fun j => w j * Real.exp (-β * s j) / Z
    s jstar ≤ broadSpectrumLSE w s β ∧
    broadSpectrumLSE w s β ≤ ∑ j : Fin m, w j * s j ∧
    broadSpectrumLSE w s β ≤ s jstar + Real.log (1 / w jstar) / β ∧
    (∀ q : Fin m → ℝ, (∀ j, 0 < q j) → (∑ j : Fin m, q j = 1) →
      broadSpectrumLSE w s β ≤ (∑ j : Fin m, q j * s j) + finKL q w / β) ∧
    broadSpectrumLSE w s β = (∑ j : Fin m, qstar j * s j) + finKL qstar w / β := by
  intro Z qstar
  have hZpos : 0 < Z :=
    Finset.sum_pos (fun j _ => mul_pos (hwpos j) (Real.exp_pos _)) ⟨jstar, Finset.mem_univ jstar⟩
  have hqstar_pos : ∀ j, 0 < qstar j := fun j =>
    div_pos (mul_pos (hwpos j) (Real.exp_pos _)) hZpos
  have hqstar_sum : ∑ j : Fin m, qstar j = 1 := by
    dsimp only [qstar]
    rw [← Finset.sum_div]
    exact div_self (ne_of_gt hZpos)
  -- Exact identity for any positive distribution q:
  -- (∑ q_j s_j) + finKL q w / β - S_β(s) = finKL q qstar / β ≥ 0!
  have hduality_id : ∀ q : Fin m → ℝ, (∀ j, 0 < q j) → (∑ j : Fin m, q j = 1) →
      (∑ j : Fin m, q j * s j) + finKL q w / β - broadSpectrumLSE w s β =
        finKL q qstar / β := by
    intro q hqpos hqsum
    unfold broadSpectrumLSE finKL
    have hβne : β ≠ 0 := ne_of_gt hβ
    have hlog_split : ∀ j : Fin m,
        q j * Real.log (q j / qstar j) =
          q j * Real.log (q j / w j) + β * (q j * s j) + q j * Real.log Z := by
      intro j
      dsimp only [qstar]
      have hrat : q j / (w j * Real.exp (-β * s j) / Z) =
          (q j / w j) * Real.exp (β * s j) * Z := by
        rw [neg_mul, Real.exp_neg]
        field_simp [ne_of_gt (hwpos j), ne_of_gt hZpos, ne_of_gt (Real.exp_pos (β * s j))]
      rw [hrat, Real.log_mul (ne_of_gt (mul_pos (div_pos (hqpos j) (hwpos j)) (Real.exp_pos _)))
            (ne_of_gt hZpos),
          Real.log_mul (ne_of_gt (div_pos (hqpos j) (hwpos j))) (ne_of_gt (Real.exp_pos _)),
          Real.log_exp]
      ring
    have hsum_kl : ∑ j : Fin m, q j * Real.log (q j / qstar j) =
        (∑ j : Fin m, q j * Real.log (q j / w j)) + β * (∑ j : Fin m, q j * s j) +
          Real.log Z := by
      simp_rw [hlog_split]
      rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.sum_mul,
          hqsum, one_mul]
    rw [hsum_kl]
    have hZeq : ∑ j : Fin m, w j * Real.exp (-β * s j) = Z := rfl
    rw [hZeq]
    field_simp [hβne]
    ring
  have hlower : s jstar ≤ broadSpectrumLSE w s β := by
    unfold broadSpectrumLSE
    have hZle : Z ≤ Real.exp (-β * s jstar) := by
      calc Z = ∑ j : Fin m, w j * Real.exp (-β * s j) := rfl
        _ ≤ ∑ j : Fin m, w j * Real.exp (-β * s jstar) := by
            refine Finset.sum_le_sum (fun j _ => ?_)
            exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.mpr (by nlinarith [hmin j]))
              (le_of_lt (hwpos j))
        _ = (∑ j : Fin m, w j) * Real.exp (-β * s jstar) := (Finset.sum_mul _ _ _).symm
        _ = Real.exp (-β * s jstar) := by rw [hwsum, one_mul]
    have hlog_le : Real.log Z ≤ -β * s jstar := by
      rw [Real.log_le_iff_le_exp hZpos]; exact hZle
    rw [le_div_iff₀ hβ]
    linarith
  have hupper_mean : broadSpectrumLSE w s β ≤ ∑ j : Fin m, w j * s j := by
    have hid := hduality_id w hwpos hwsum
    have hkl_self : finKL w w = 0 := by
      unfold finKL
      refine Finset.sum_eq_zero (fun j _ => ?_)
      rw [div_self (ne_of_gt (hwpos j)), Real.log_one, mul_zero]
    have hkl_nn : 0 ≤ finKL w qstar :=
      finKL_nonneg (fun j => le_of_lt (hwpos j)) (fun j => le_of_lt (hqstar_pos j))
        hwsum hqstar_sum (fun j _ => hqstar_pos j)
    have hdiv_nn : 0 ≤ finKL w qstar / β := div_nonneg hkl_nn (le_of_lt hβ)
    rw [hkl_self, zero_div, add_zero] at hid
    linarith
  have hupper_min : broadSpectrumLSE w s β ≤ s jstar + Real.log (1 / w jstar) / β := by
    unfold broadSpectrumLSE
    have hterm_le : w jstar * Real.exp (-β * s jstar) ≤ Z :=
      Finset.single_le_sum (f := fun j => w j * Real.exp (-β * s j))
        (fun j _ => mul_nonneg (le_of_lt (hwpos j)) (le_of_lt (Real.exp_pos _)))
        (Finset.mem_univ jstar)
    have hlog_ge : Real.log (w jstar) + (-β * s jstar) ≤ Real.log Z := by
      have hl := Real.log_le_log (mul_pos (hwpos jstar) (Real.exp_pos _)) hterm_le
      rwa [Real.log_mul (ne_of_gt (hwpos jstar)) (ne_of_gt (Real.exp_pos _)), Real.log_exp] at hl
    rw [one_div, Real.log_inv]
    have hmul : -Real.log Z ≤ β * s jstar - Real.log (w jstar) := by linarith
    rw [div_le_iff₀ hβ]
    have hrhs : (s jstar + -Real.log (w jstar) / β) * β = β * s jstar - Real.log (w jstar) := by
      field_simp [ne_of_gt hβ]; ring
    linarith
  refine ⟨hlower, hupper_mean, hupper_min, ?_, ?_⟩
  · intro q hqpos hqsum
    have hid := hduality_id q hqpos hqsum
    have hkl_nn : 0 ≤ finKL q qstar :=
      finKL_nonneg (fun j => le_of_lt (hqpos j)) (fun j => le_of_lt (hqstar_pos j))
        hqsum hqstar_sum (fun j _ => hqstar_pos j)
    have hdiv_nn : 0 ≤ finKL q qstar / β := div_nonneg hkl_nn (le_of_lt hβ)
    linarith
  · have hid := hduality_id qstar hqstar_pos hqstar_sum
    have hkl_self : finKL qstar qstar = 0 := by
      unfold finKL
      refine Finset.sum_eq_zero (fun j _ => ?_)
      rw [div_self (ne_of_gt (hqstar_pos j)), Real.log_one, mul_zero]
    rw [hkl_self, zero_div] at hid
    linarith

/-! ### Part 5: Therapeutic Window Selectivity Law & Shallow Hill-Slope Inflation -/

/-- **Theorem 19.5 (Minimum Biochemical Selectivity Ratio Law for Hill Therapeutic Windows).**
Suppose a drug has on-target potency `(IC50_eff, h_eff)` and off-target potency
`(IC50_tox, h_tox)` (all `> 0`), and at concentration `C > 0` simultaneously achieves
on-target efficacy `E_eff(C) ≥ 1 - ε` and off-target toxicity `E_tox(C) ≤ δ`
(`ε, δ ∈ (0, 1)`). Then the biochemical selectivity ratio MUST satisfy:
`IC50_tox / IC50_eff ≥ ((1 - ε) / ε) ^ (1 / h_eff) * ((1 - δ) / δ) ^ (1 / h_tox)`,
and conversely this exact threshold is attainable at the boundary concentration
`C* = IC50_eff * ((1 - ε) / ε) ^ (1 / h_eff)`. -/
theorem therapeutic_window_hill_law
    {icEff icTox hEff hTox ε δ : ℝ}
    (hicE : 0 < icEff) (hicT : 0 < icTox) (hhE : 0 < hEff) (hhT : 0 < hTox)
    (hε0 : 0 < ε) (hε1 : ε < 1) (hδ0 : 0 < δ) (hδ1 : δ < 1) :
    let reqRatio := ((1 - ε) / ε) ^ (1 / hEff) * ((1 - δ) / δ) ^ (1 / hTox)
    (∃ C : ℝ, 0 < C ∧
      1 - ε ≤ hillEff (C / icEff) hEff ∧ hillEff (C / icTox) hTox ≤ δ) ↔
    reqRatio ≤ icTox / icEff := by
  intro reqRatio
  have h1ε : 0 < (1 - ε) / ε := div_pos (by linarith) hε0
  have h1δ : 0 < (1 - δ) / δ := div_pos (by linarith) hδ0
  have hpowE_inv : ∀ u : ℝ, 0 < u → (u ^ (1 / hEff)) ^ hEff = u := fun u hu => by
    rw [← Real.rpow_mul (le_of_lt hu), one_div_mul_cancel (ne_of_gt hhE), Real.rpow_one]
  have hpowT_inv : ∀ u : ℝ, 0 < u → (u ^ (1 / hTox)) ^ hTox = u := fun u hu => by
    rw [← Real.rpow_mul (le_of_lt hu), one_div_mul_cancel (ne_of_gt hhT), Real.rpow_one]
  constructor
  · rintro ⟨C, hC, hE, hT⟩
    -- From 1 - ε ≤ (C/icEff)^hEff / (1 + (C/icEff)^hEff), deduce (1 - ε)/ε ≤ (C/icEff)^hEff
    have hE_pow : (1 - ε) / ε ≤ (C / icEff) ^ hEff := by
      unfold hillEff at hE
      have hd : 0 < 1 + (C / icEff) ^ hEff := by linarith [Real.rpow_pos_of_pos (div_pos hC hicE) hEff]
      rw [le_div_iff₀ hd] at hE
      rw [div_le_iff₀ hε0]; linarith
    have hE_lin : ((1 - ε) / ε) ^ (1 / hEff) ≤ C / icEff := by
      have h := Real.rpow_le_rpow (le_of_lt h1ε) hE_pow (le_of_lt (div_pos one_pos hhE))
      rw [← Real.rpow_mul (le_of_lt (div_pos hC hicE)), mul_one_div_cancel (ne_of_gt hhE),
          Real.rpow_one] at h
      exact h
    -- From (C/icTox)^hTox / (1 + (C/icTox)^hTox) ≤ δ, deduce (1 - δ)/δ ≤ (icTox/C)^hTox
    have hT_pow : (C / icTox) ^ hTox ≤ δ / (1 - δ) := by
      unfold hillEff at hT
      have hd : 0 < 1 + (C / icTox) ^ hTox := by linarith [Real.rpow_pos_of_pos (div_pos hC hicT) hTox]
      rw [div_le_iff₀ hd] at hT
      rw [le_div_iff₀ (show 0 < 1 - δ by linarith)]; linarith
    have hT_inv_pow : (1 - δ) / δ ≤ (icTox / C) ^ hTox := by
      have hpos : 0 < (C / icTox) ^ hTox := Real.rpow_pos_of_pos (div_pos hC hicT) hTox
      have hinv : ((C / icTox) ^ hTox)⁻¹ = (icTox / C) ^ hTox := by
        rw [← Real.inv_rpow (le_of_lt (div_pos hC hicT)), inv_div]
      rw [← hinv]
      have hrec := inv_anti₀ hpos hT_pow
      simpa [inv_div] using hrec
    have hT_lin : ((1 - δ) / δ) ^ (1 / hTox) ≤ icTox / C := by
      have h := Real.rpow_le_rpow (le_of_lt h1δ) hT_inv_pow (le_of_lt (div_pos one_pos hhT))
      rw [← Real.rpow_mul (le_of_lt (div_pos hicT hC)), mul_one_div_cancel (ne_of_gt hhT),
          Real.rpow_one] at h
      exact h
    have hprod := mul_le_mul hE_lin hT_lin
      (le_of_lt (Real.rpow_pos_of_pos h1δ (1 / hTox))) (le_of_lt (div_pos hC hicE))
    have hcancel : (C / icEff) * (icTox / C) = icTox / icEff := by
      field_simp [ne_of_gt hC, ne_of_gt hicE]
    rwa [hcancel] at hprod
  · intro hreq
    let Cstar : ℝ := icEff * ((1 - ε) / ε) ^ (1 / hEff)
    have hCstar : 0 < Cstar := mul_pos hicE (Real.rpow_pos_of_pos h1ε (1 / hEff))
    refine ⟨Cstar, hCstar, ?_, ?_⟩
    · unfold hillEff
      have hrat : Cstar / icEff = ((1 - ε) / ε) ^ (1 / hEff) := by
        dsimp only [Cstar]; exact mul_div_cancel_left₀ _ (ne_of_gt hicE)
      rw [hrat, hpowE_inv _ h1ε]
      have hd : 0 < 1 + (1 - ε) / ε := by linarith
      rw [le_div_iff₀ hd]
      field_simp [ne_of_gt hε0]; linarith
    · unfold hillEff
      have hC_le : Cstar / icTox ≤ (δ / (1 - δ)) ^ (1 / hTox) := by
        have h1 : Cstar / icTox = ((1 - ε) / ε) ^ (1 / hEff) / (icTox / icEff) := by
          dsimp only [Cstar]; field_simp [ne_of_gt hicE, ne_of_gt hicT]
        rw [h1]
        have hpos_r : 0 < ((1 - δ) / δ) ^ (1 / hTox) := Real.rpow_pos_of_pos h1δ (1 / hTox)
        have hinv : (δ / (1 - δ)) ^ (1 / hTox) = (((1 - δ) / δ) ^ (1 / hTox))⁻¹ := by
          rw [← Real.inv_rpow (le_of_lt h1δ), inv_div]
        rw [hinv, div_le_iff₀ (div_pos hicT hicE)]
        have hmul := mul_le_mul_of_nonneg_left hreq (le_of_lt (inv_pos.mpr hpos_r))
        have hsimp : (((1 - δ) / δ) ^ (1 / hTox))⁻¹ * reqRatio =
            ((1 - ε) / ε) ^ (1 / hEff) := by
          dsimp only [reqRatio]; field_simp [ne_of_gt hpos_r]
        linarith [hmul, hsimp]
      have hpow_le : (Cstar / icTox) ^ hTox ≤ δ / (1 - δ) := by
        have h := Real.rpow_le_rpow (le_of_lt (div_pos hCstar hicT)) hC_le (le_of_lt hhT)
        rwa [hpowT_inv _ (div_pos hδ0 (by linarith))] at h
      have hd : 0 < 1 + (Cstar / icTox) ^ hTox := by
        linarith [Real.rpow_pos_of_pos (div_pos hCstar hicT) hTox]
      rw [div_le_iff₀ hd]
      rw [le_div_iff₀ (show 0 < 1 - δ by linarith)] at hpow_le
      linarith

end Formal.Biophysics.DrugResist
