import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Formal.Stats.Divergence

/-!
# Combination pharmacology, resistance escape and quasispecies: formal statements

Lean 4 / Mathlib statements; see `results/drug-resistance-barriers/PROOF.md` for attributions.
Most items are elementary or classical (Bliss 1939, Loewe 1953, Eigen 1971, Gibbs variational
principle); the contribution is the explicit Lean statements.

1. `bliss_loewe_hill_phase_diag`: sign of `E_Bliss - E_Loewe` for equal-slope Hill curves with
   unit IC50: positive for `h ≤ 1`; for `h > 1` a crossover dose along each ray.
2. `cross_resistance_collapse`: `P_esc ≤ N μ^k` (union bound) for `k` orthogonal drugs versus
   `P_esc ≥ 1 - (1 - ρμ)^N ≥ 1 - exp(-Nρμ)` under a shared cross-resistance mutation class.
3. `eigen_error_threshold`: for the sharp-peak replicator equation `ẋ = x(σQ - 1 - (σ-1)x)`
   (back-mutation neglected, `Q = q^L`), the fixed points, their signs/stability, and the
   threshold `σ q^L > 1 ↔ L < ln σ / ln(1/q)` (the model is a modelling assumption).
4. `broad_spectrum_lse_duality`, `broad_spectrum_lse_minimizer_unique`: the log-sum-exp score
   `S_β` satisfies `s_min ≤ S_β ≤ min(Σ w s, s_min + β⁻¹ ln(1/w_min-index))`, equals
   `min_q (Σ q s + KL(q‖w)/β)` over positive probability vectors, and the minimizer is unique.
5. `therapeutic_window_hill_law`: existence of a concentration with efficacy `≥ 1-ε` and
   toxicity `≤ δ` iff the stated IC50-ratio inequality holds.
-/

namespace Formal.Biophysics.DrugResist

open Finset Solved.Stats

/-! ### Part 1: Phase diagram of Bliss Independence vs. Loewe Additivity -/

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

/-- **Theorem 19.1 (Bliss vs. Loewe comparison for Hill curves and ray crossover).**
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
4. Hyperbola at `h = 2`: `E_Bliss(a, b; 2) = E_Loewe(a, b; 2) ↔ a * b = 2`. -/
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
3. **Single-lineage amplification bound:** `ρ / μ^(k - 1) ≤ p_cross / p_orth`. -/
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

/-! ### Part 3: Sharp-peak quasispecies replicator equation and its fixed points -/

/-- Replicator vector field for the master-sequence fraction `x` in the sharp-peak landscape with
master fitness `σ > 1`, all other sequences of fitness `1`, and probability `Q` that a master copy
is error-free, neglecting back-mutation into the master. Mean fitness is `φ(x) = 1 + (σ - 1) x`,
and `ẋ = (σ Q - φ(x)) x`. (Modelling assumption: this is the standard sharp-peak
approximation of Eigen 1971; with back-mutation the master fraction is positive for every `Q`.) -/
def peakField (σ Q x : ℝ) : ℝ := x * (σ * Q - (1 + (σ - 1) * x))

/-- Candidate nonzero fixed point `x* = (σ Q - 1) / (σ - 1)`. -/
noncomputable def peakFixed (σ Q : ℝ) : ℝ := (σ * Q - 1) / (σ - 1)

/-- **Eigen sharp-peak error threshold, derived from the replicator equation.**
For `σ > 1`, `q ∈ (0,1)`, `L ≥ 1`, and `Q = q^L`:
1. `σ Q > 1 ↔ L < ln σ / ln (1/q)`;
2. if `σ Q > 1`: `0 < x* < 1`; on `[0,1]` the fixed points of `peakField` are exactly `0` and `x*`;
   `peakField > 0` on `(0, x*)` and `< 0` on `(x*, 1]`; and `peakField'(x*) = -(σQ-1) < 0`,
   `peakField'(0) = σQ-1 > 0` (so `x*` is attracting and `0` repelling);
3. if `σ Q ≤ 1` (i.e. `L ≥ ln σ / ln(1/q)`): `0` is the only fixed point in `[0,1]`, and
   `peakField < 0` on `(0, 1]` (the master fraction decreases).
Global convergence of trajectories is not formalized: it follows from the sign pattern in 2-3 for
this one-dimensional autonomous ODE. -/
theorem eigen_error_threshold {L : ℕ} (hL : 1 ≤ L) {σ q : ℝ}
    (hσ : 1 < σ) (hq0 : 0 < q) (hq1 : q < 1) :
    (1 < σ * q ^ L ↔ (L : ℝ) < Real.log σ / Real.log (1 / q)) ∧
    (1 < σ * q ^ L →
      0 < peakFixed σ (q ^ L) ∧ peakFixed σ (q ^ L) < 1 ∧
      (∀ x : ℝ, 0 ≤ x → x ≤ 1 →
        (peakField σ (q ^ L) x = 0 ↔ x = 0 ∨ x = peakFixed σ (q ^ L))) ∧
      (∀ x : ℝ, 0 < x → x < peakFixed σ (q ^ L) → 0 < peakField σ (q ^ L) x) ∧
      (∀ x : ℝ, peakFixed σ (q ^ L) < x → x ≤ 1 → peakField σ (q ^ L) x < 0) ∧
      HasDerivAt (peakField σ (q ^ L)) (-(σ * q ^ L - 1)) (peakFixed σ (q ^ L)) ∧
      HasDerivAt (peakField σ (q ^ L)) (σ * q ^ L - 1) 0) ∧
    (σ * q ^ L ≤ 1 →
      (∀ x : ℝ, 0 ≤ x → x ≤ 1 → peakField σ (q ^ L) x = 0 → x = 0) ∧
      (∀ x : ℝ, 0 < x → x ≤ 1 → peakField σ (q ^ L) x < 0)) := by
  have h1q_gt1 : 1 < 1 / q := (one_lt_div hq0).mpr hq1
  have hlog1q_pos : 0 < Real.log (1 / q) := Real.log_pos h1q_gt1
  have hlog1q : Real.log (1 / q) = -Real.log q := by rw [one_div, Real.log_inv]
  have hiff : 1 < σ * q ^ L ↔ (L : ℝ) < Real.log σ / Real.log (1 / q) := by
    have hprod_pos : 0 < σ * q ^ L := mul_pos (by linarith) (pow_pos hq0 L)
    rw [← Real.log_lt_log_iff one_pos hprod_pos, Real.log_one,
        Real.log_mul (by linarith) (ne_of_gt (pow_pos hq0 L)), Real.log_pow,
        lt_div_iff₀ hlog1q_pos, hlog1q]
    constructor <;> intro h <;> linarith
  have hqL_lt1 : q ^ L < 1 := pow_lt_one₀ (le_of_lt hq0) hq1 (by omega)
  have hσ1 : 0 < σ - 1 := by linarith
  refine ⟨hiff, ?_, ?_⟩
  · intro hsurv
    set Q := q ^ L with hQ
    have hr : 0 < σ * Q - 1 := by linarith
    have hfac : ∀ x, peakField σ Q x = (σ - 1) * x * (peakFixed σ Q - x) := by
      intro x; unfold peakField peakFixed; field_simp; ring
    have hxs0 : 0 < peakFixed σ Q := div_pos hr hσ1
    have hxs1 : peakFixed σ Q < 1 := by
      unfold peakFixed; rw [div_lt_one hσ1]; nlinarith
    refine ⟨hxs0, hxs1, ?_, ?_, ?_, ?_, ?_⟩
    · intro x _ _
      rw [hfac]
      constructor
      · intro h
        rcases mul_eq_zero.mp h with h | h
        · rcases mul_eq_zero.mp h with h | h
          · linarith
          · exact Or.inl h
        · exact Or.inr (by linarith)
      · rintro (h | h) <;> subst h <;> ring
    · intro x hx hlt; rw [hfac]; exact mul_pos (mul_pos hσ1 hx) (by linarith)
    · intro x hlt _; rw [hfac]
      exact mul_neg_of_pos_of_neg (mul_pos hσ1 (by linarith)) (by linarith)
    · have hd : HasDerivAt (peakField σ Q) ((σ * Q - (1 + (σ - 1) * peakFixed σ Q))
          - (σ - 1) * peakFixed σ Q) (peakFixed σ Q) := by
        unfold peakField
        have h1 : HasDerivAt (fun x : ℝ => σ * Q - (1 + (σ - 1) * x)) (-(σ - 1)) (peakFixed σ Q) := by
          simpa using ((hasDerivAt_id (peakFixed σ Q)).const_mul (σ - 1)).const_add 1 |>.const_sub (σ * Q)
        convert (hasDerivAt_id' (peakFixed σ Q)).fun_mul h1 using 1; ring
      have hv : (σ * Q - (1 + (σ - 1) * peakFixed σ Q)) = 0 := by
        unfold peakFixed; field_simp; ring
      have hval : (σ * Q - (1 + (σ - 1) * peakFixed σ Q)) - (σ - 1) * peakFixed σ Q
          = -(σ * Q - 1) := by
        unfold peakFixed; field_simp; ring
      rwa [hval] at hd
    · have hd : HasDerivAt (peakField σ Q) ((σ * Q - (1 + (σ - 1) * 0)) - 0 * (σ - 1)) 0 := by
        unfold peakField
        have h1 : HasDerivAt (fun x : ℝ => σ * Q - (1 + (σ - 1) * x)) (-(σ - 1)) 0 := by
          simpa using ((hasDerivAt_id (0 : ℝ)).const_mul (σ - 1)).const_add 1 |>.const_sub (σ * Q)
        convert (hasDerivAt_id' (0 : ℝ)).fun_mul h1 using 1; ring
      simpa using hd
  · intro hcat
    have hlt : ∀ x : ℝ, 0 < x → x ≤ 1 → peakField σ (q ^ L) x < 0 := by
      intro x hx _
      unfold peakField
      exact mul_neg_of_pos_of_neg hx (by nlinarith)
    refine ⟨fun x hx0 hx1 h => ?_, hlt⟩
    rcases eq_or_lt_of_le hx0 with h0 | h0
    · exact h0.symm
    · exact absurd h (ne_of_lt (hlt x h0 hx1))

/-! ### Part 4: Log-sum-exp variant potency, Gibbs variational form -/

/-- Smooth Log-Sum-Exp escape-resilience score `S_β(s) = -β^(-1) ln(∑_j w_j exp(-β s_j))`. -/
noncomputable def broadSpectrumLSE {m : ℕ} (w s : Fin m → ℝ) (β : ℝ) : ℝ :=
  -Real.log (∑ j : Fin m, w j * Real.exp (-β * s j)) / β

/-- Gibbs gap for the log-sum-exp score: for every positive probability vector `q`,
`∑ q_j s_j + KL(q ‖ w)/β - S_β(s) = KL(q ‖ q*)/β` with `q*_j ∝ w_j exp(-β s_j)`. -/
lemma lse_duality_gap {m : ℕ} (w s : Fin m → ℝ) (hwpos : ∀ j, 0 < w j) [NeZero m]
    {β : ℝ} (hβ : 0 < β) (q : Fin m → ℝ) (hqpos : ∀ j, 0 < q j) (hqsum : ∑ j : Fin m, q j = 1) :
    (∑ j : Fin m, q j * s j) + finKL q w / β - broadSpectrumLSE w s β =
      finKL q (fun j => w j * Real.exp (-β * s j) / (∑ k : Fin m, w k * Real.exp (-β * s k))) / β := by
  let Z := ∑ j : Fin m, w j * Real.exp (-β * s j)
  let qstar : Fin m → ℝ := fun j => w j * Real.exp (-β * s j) / Z
  have hZpos : 0 < Z :=
    Finset.sum_pos (fun j _ => mul_pos (hwpos j) (Real.exp_pos _))
      ⟨(0 : Fin m), Finset.mem_univ _⟩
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
  exact hduality_id q hqpos hqsum

/-- **Theorem 19.4 (log-sum-exp sandwich and Gibbs variational duality).**
For `m ≥ 1` variants with prevalence weights `w_j > 0` (`∑ w_j = 1`), potency profile
`s : Fin m → ℝ`, worst-case variant `j*` (`∀ j, s j* ≤ s j`), and inverse temperature `β > 0`:
1. Sandwich:
   `s j* ≤ S_β(s) ≤ ∑_j w_j s_j` and `S_β(s) ≤ s j* + Real.log (1 / w j*) / β`;
2. KL variational inequality: for EVERY reweighting distribution `q`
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
  have : NeZero m := ⟨(Fin.pos jstar).ne'⟩
  have hduality_id : ∀ q : Fin m → ℝ, (∀ j, 0 < q j) → (∑ j : Fin m, q j = 1) →
      (∑ j : Fin m, q j * s j) + finKL q w / β - broadSpectrumLSE w s β =
        finKL q qstar / β := fun q hq hs => lse_duality_gap w s hwpos hβ q hq hs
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

/-- `KL(p ‖ q) = 0` for positive probability vectors forces `p = q`. -/
lemma finKL_eq_zero_imp_eq {m : ℕ} {p q : Fin m → ℝ} (hp : ∀ j, 0 < p j) (hq : ∀ j, 0 < q j)
    (hps : ∑ j, p j = 1) (hqs : ∑ j, q j = 1) (h : finKL p q = 0) : p = q := by
  -- termwise `p log(p/q) - p + q ≥ 0` with equality iff `p = q`
  have hl : ∀ j, Real.log (p j / q j) = -Real.log (q j / p j) := fun j => by
    rw [← Real.log_inv, inv_div]
  have hterm : ∀ j, 0 ≤ p j * Real.log (p j / q j) - p j + q j := by
    intro j
    have hx := Real.log_le_sub_one_of_pos (div_pos (hq j) (hp j))
    have hmul := mul_le_mul_of_nonneg_left hx (le_of_lt (hp j))
    have hid : p j * (q j / p j - 1) = q j - p j := by field_simp [ne_of_gt (hp j)]
    rw [hl j]; nlinarith
  have hsum : ∑ j, (p j * Real.log (p j / q j) - p j + q j) = 0 := by
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, hps, hqs]
    unfold finKL at h; rw [h]; ring
  have hz := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => hterm j)).mp hsum
  funext j
  have h0 := hz j (Finset.mem_univ j)
  by_contra hne
  have hlt : Real.log (q j / p j) < q j / p j - 1 :=
    Real.log_lt_sub_one_of_pos (div_pos (hq j) (hp j)) (fun h1 => hne (by
      have := (div_eq_one_iff_eq (ne_of_gt (hp j))).mp h1; exact this.symm))
  have hmul := mul_lt_mul_of_pos_left hlt (hp j)
  have hid : p j * (q j / p j - 1) = q j - p j := by field_simp [ne_of_gt (hp j)]
  rw [hl j] at h0
  nlinarith

/-- The log-sum-exp score is attained at exactly one positive probability vector: for positive
`q` with `∑ q = 1`, `S_β(s) = ∑ q_j s_j + KL(q ‖ w)/β` iff `q` is the tilted distribution
`q*_j = w_j exp(-β s_j) / ∑_k w_k exp(-β s_k)`. -/
theorem broad_spectrum_lse_minimizer_unique {m : ℕ} [NeZero m] (w s : Fin m → ℝ)
    (hwpos : ∀ j, 0 < w j) {β : ℝ} (hβ : 0 < β)
    (q : Fin m → ℝ) (hqpos : ∀ j, 0 < q j) (hqsum : ∑ j : Fin m, q j = 1) :
    broadSpectrumLSE w s β = (∑ j : Fin m, q j * s j) + finKL q w / β
      ↔ q = fun j => w j * Real.exp (-β * s j) / (∑ k : Fin m, w k * Real.exp (-β * s k)) := by
  set Z := ∑ k : Fin m, w k * Real.exp (-β * s k) with hZ
  have hZpos : 0 < Z :=
    Finset.sum_pos (fun j _ => mul_pos (hwpos j) (Real.exp_pos _)) ⟨(0 : Fin m), Finset.mem_univ _⟩
  have hqs_pos : ∀ j, 0 < w j * Real.exp (-β * s j) / Z := fun j =>
    div_pos (mul_pos (hwpos j) (Real.exp_pos _)) hZpos
  have hqs_sum : ∑ j : Fin m, w j * Real.exp (-β * s j) / Z = 1 := by
    rw [← Finset.sum_div]; exact div_self (ne_of_gt hZpos)
  have hgap := lse_duality_gap w s hwpos hβ q hqpos hqsum
  constructor
  · intro h
    have h0 : finKL q (fun j => w j * Real.exp (-β * s j) / Z) / β = 0 := by
      rw [← hgap]; linarith
    have h1 : finKL q (fun j => w j * Real.exp (-β * s j) / Z) = 0 := by
      rcases div_eq_zero_iff.mp h0 with h | h
      · exact h
      · exact absurd h (ne_of_gt hβ)
    exact finKL_eq_zero_imp_eq hqpos hqs_pos hqsum hqs_sum h1
  · intro h
    have hkl : finKL q (fun j => w j * Real.exp (-β * s j) / Z) = 0 := by
      rw [← h]; unfold finKL
      exact Finset.sum_eq_zero fun j _ => by rw [div_self (ne_of_gt (hqpos j)), Real.log_one, mul_zero]
    rw [hkl, zero_div] at hgap
    linarith

/-! ### Part 5: Therapeutic-window selectivity criterion -/

/-- **Theorem 19.5 (selectivity-ratio criterion for Hill therapeutic windows).**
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
