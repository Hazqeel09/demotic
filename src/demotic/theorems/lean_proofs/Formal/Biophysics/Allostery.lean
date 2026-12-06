import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Analysis.Convex.Deriv
import Mathlib.Analysis.Convex.Jensen

/-!
# Allosteric cooperativity and multi-domain coupling: formal statements

Lean 4 / Mathlib statements for concerted (MWC), sequential (KNF) and ensemble (EAM) allosteric
models. Attribution and novelty are discussed in `results/allosteric-coupling-barriers/PROOF.md`.

1. `mwc_hill_ceiling_and_rigidity`: for the `n`-site MWC model, a variance decomposition of the
   Hill slope, `1 ≤ n_H < n`, the ceiling `n_H ≤ 1 + (n-1)((1-√c)/(1+√c))²` and its equality case
   `x = c^(-1/2)`, `L = c^(-n/2)`.
2. `knf_mwc_cooperativity_sep`: the two-site KNF Hill slope, its extremum `2√ω/(1+√ω)`, and
   `n_H < 1` for `ω < 1` (impossible in MWC).
3. `eam_coupling_shift_ceiling`: 4-state EAM factorization and `|ΔP_B| ≤ tanh(|ln γ|/4)` with
   equality iff `K_B = γ^(-1/2)` (for `γ ≠ 1`).
4. `cascade_shift_markov`, `cascade_attenuation_bound`: the end-to-end shift of a serial binary
   Markov chain equals the product of link shifts (derived by induction, `chainProb_diff`); the
   product is bounded by `∏ tanh(|J_j|/4)` with equality at `K_j = exp(-J_j/2)`.
5. `cascade_uniform_budget_opt`, `cascade_uniform_budget_unique`: `∏ tanh u_j ≤ tanh(ū)^m` and
   equality iff all `u_j` are equal (strict concavity of `ln tanh` on `(0,∞)`).
-/

namespace Formal.Biophysics.Allostery

open Finset

/-! ### Part 1: Monod–Wyman–Changeux (MWC) Hill Slope & Cooperativity Rigidity -/

/-- Fractional occupancy of an individual binding site in the `R` state (`K_R = 1`). -/
noncomputable def mwcPR (x : ℝ) : ℝ := x / (1 + x)

/-- Fractional occupancy of an individual binding site in the `T` state (`K_T = 1 / c`). -/
noncomputable def mwcPT (c x : ℝ) : ℝ := (c * x) / (1 + c * x)

/-- Concerted MWC partition function `(1 + x)^n + L (1 + c x)^n`. -/
noncomputable def mwcZ (n : ℕ) (L c x : ℝ) : ℝ := (1 + x) ^ n + L * (1 + c * x) ^ n

/-- Fraction of oligomers in the concerted `R` state. -/
noncomputable def mwcR (n : ℕ) (L c x : ℝ) : ℝ := (1 + x) ^ n / mwcZ n L c x

/-- Fraction of oligomers in the concerted `T` state. -/
noncomputable def mwcT (n : ℕ) (L c x : ℝ) : ℝ := L * (1 + c * x) ^ n / mwcZ n L c x

/-- MWC fractional ligand saturation `Y(x) = R(x) p_R(x) + T(x) p_T(x)`. -/
noncomputable def mwcSat (n : ℕ) (L c x : ℝ) : ℝ :=
  mwcR n L c x * mwcPR x + mwcT n L c x * mwcPT c x

/-- Exact logarithmic Hill slope `n_H(x) = x Y'(x) / (Y(x) (1 - Y(x)))`. -/
noncomputable def mwcHill (n : ℕ) (L c x : ℝ) : ℝ :=
  x * deriv (mwcSat n L c) x / (mwcSat n L c x * (1 - mwcSat n L c x))

lemma mwcZ_pos (n : ℕ) {L c x : ℝ} (hL : 0 < L) (hc : 0 < c) (hx : 0 < x) :
    0 < mwcZ n L c x := by
  unfold mwcZ
  have h1 : 0 < (1 + x) ^ n := pow_pos (by linarith) n
  have h2 : 0 < L * (1 + c * x) ^ n := mul_pos hL (pow_pos (by nlinarith) n)
  linarith

lemma mwcR_add_mwcT (n : ℕ) {L c x : ℝ} (hL : 0 < L) (hc : 0 < c) (hx : 0 < x) :
    mwcR n L c x + mwcT n L c x = 1 := by
  unfold mwcR mwcT
  have hZ : mwcZ n L c x ≠ 0 := ne_of_gt (mwcZ_pos n hL hc hx)
  rw [← add_div, ← mwcZ, div_self hZ]

lemma hasDerivAt_mwcSat (n : ℕ) {L c x : ℝ} (hL : 0 < L) (hc : 0 < c) (hx : 0 < x) :
    HasDerivAt (mwcSat n L c)
      ((mwcR n L c x * (mwcPR x * (1 - mwcPR x)) +
        mwcT n L c x * (mwcPT c x * (1 - mwcPT c x)) +
        (n : ℝ) * (mwcR n L c x * mwcT n L c x * (mwcPR x - mwcPT c x) ^ 2)) / x) x := by
  have h1x : 1 + x ≠ 0 := by linarith
  have h1cx : 1 + c * x ≠ 0 := by nlinarith
  have hZpos : 0 < mwcZ n L c x := mwcZ_pos n hL hc hx
  have hZne : mwcZ n L c x ≠ 0 := ne_of_gt hZpos
  have hA : HasDerivAt (fun t => (1 + t) ^ n) ((n : ℝ) * (1 + x) ^ (n - 1)) x := by
    have hlin : HasDerivAt (fun t : ℝ => 1 + t) 1 x := by
      simpa using (hasDerivAt_id' x).const_add 1
    simpa [mul_one] using hlin.fun_pow n
  have hB : HasDerivAt (fun t => L * (1 + c * t) ^ n)
      (L * ((n : ℝ) * (1 + c * x) ^ (n - 1) * c)) x := by
    have hlin : HasDerivAt (fun t : ℝ => 1 + c * t) c x := by
      simpa [mul_one] using ((hasDerivAt_id' x).const_mul c).const_add 1
    exact (hlin.fun_pow n).const_mul L
  have hZ : HasDerivAt (mwcZ n L c)
      ((n : ℝ) * (1 + x) ^ (n - 1) + L * ((n : ℝ) * (1 + c * x) ^ (n - 1) * c)) x :=
    hA.add hB
  have hR : HasDerivAt (mwcR n L c)
      (((n : ℝ) * (1 + x) ^ (n - 1) * mwcZ n L c x -
        (1 + x) ^ n * ((n : ℝ) * (1 + x) ^ (n - 1) + L * ((n : ℝ) * (1 + c * x) ^ (n - 1) * c))) /
       mwcZ n L c x ^ 2) x :=
    hA.fun_div hZ hZne
  have hT : HasDerivAt (mwcT n L c)
      ((L * ((n : ℝ) * (1 + c * x) ^ (n - 1) * c) * mwcZ n L c x -
        L * (1 + c * x) ^ n *
          ((n : ℝ) * (1 + x) ^ (n - 1) + L * ((n : ℝ) * (1 + c * x) ^ (n - 1) * c))) /
       mwcZ n L c x ^ 2) x :=
    hB.fun_div hZ hZne
  have hpR : HasDerivAt mwcPR (1 / (1 + x) ^ 2) x := by
    have hd := (hasDerivAt_id' x).fun_div ((hasDerivAt_id' x).const_add 1) h1x
    have hfn : (fun t : ℝ => t / (1 + t)) = mwcPR := rfl
    rw [hfn] at hd
    have hval : (1 * (1 + x) - x * 1) / (1 + x) ^ 2 = 1 / (1 + x) ^ 2 := by ring
    rwa [hval] at hd
  have hpT : HasDerivAt (mwcPT c) (c / (1 + c * x) ^ 2) x := by
    have hnum : HasDerivAt (fun t : ℝ => c * t) c x := by
      simpa [mul_one] using (hasDerivAt_id' x).const_mul c
    have hden : HasDerivAt (fun t : ℝ => 1 + c * t) c x := by
      simpa [mul_one] using ((hasDerivAt_id' x).const_mul c).const_add 1
    have hd := hnum.fun_div hden h1cx
    have hfn : (fun t : ℝ => c * t / (1 + c * t)) = mwcPT c := rfl
    rw [hfn] at hd
    have hval : (c * (1 + c * x) - c * x * c) / (1 + c * x) ^ 2 = c / (1 + c * x) ^ 2 := by ring
    rwa [hval] at hd
  have hY : HasDerivAt (mwcSat n L c) _ x := (hR.fun_mul hpR).fun_add (hT.fun_mul hpT)
  have heq :
      ((n : ℝ) * (1 + x) ^ (n - 1) * mwcZ n L c x -
          (1 + x) ^ n * ((n : ℝ) * (1 + x) ^ (n - 1) + L * ((n : ℝ) * (1 + c * x) ^ (n - 1) * c))) /
        mwcZ n L c x ^ 2 * mwcPR x + mwcR n L c x * (1 / (1 + x) ^ 2) +
      ((L * ((n : ℝ) * (1 + c * x) ^ (n - 1) * c) * mwcZ n L c x -
          L * (1 + c * x) ^ n *
            ((n : ℝ) * (1 + x) ^ (n - 1) + L * ((n : ℝ) * (1 + c * x) ^ (n - 1) * c))) /
        mwcZ n L c x ^ 2 * mwcPT c x + mwcT n L c x * (c / (1 + c * x) ^ 2)) =
      (mwcR n L c x * (mwcPR x * (1 - mwcPR x)) +
        mwcT n L c x * (mwcPT c x * (1 - mwcPT c x)) +
        (n : ℝ) * (mwcR n L c x * mwcT n L c x * (mwcPR x - mwcPT c x) ^ 2)) / x := by
    cases n with
    | zero =>
      unfold mwcZ at hZne
      unfold mwcR mwcT mwcPR mwcPT mwcZ
      simp only [pow_zero, Nat.cast_zero, zero_mul, mul_zero, add_zero, sub_zero,
        zero_div, mul_one] at hZne ⊢
      field_simp [h1x, h1cx, hZne, ne_of_gt hx]
      ring
    | succ k =>
      unfold mwcZ at hZne
      unfold mwcR mwcT mwcPR mwcPT mwcZ
      have hsub : k + 1 - 1 = k := Nat.add_sub_cancel k 1
      rw [hsub]
      field_simp [h1x, h1cx, hZne, ne_of_gt hx]
      rw [pow_succ (1 + x) k, pow_succ (1 + x * c) k]
      ring
  rwa [heq] at hY

private lemma mwc_two_defect_rem {R T c x : ℝ} (hRT : R + T = 1) (hc : 0 < c) (hx : 0 < x) :
    let pR := mwcPR x
    let pT := mwcPT c x
    let W := R * (pR * (1 - pR)) + T * (pT * (1 - pT))
    let B := R * T * (pR - pT) ^ 2
    let a := Real.sqrt x / (1 + x)
    let b := Real.sqrt c * Real.sqrt x / (1 + c * x)
    W * (1 - Real.sqrt c) ^ 2 - 4 * Real.sqrt c * B =
      (1 - Real.sqrt c) ^ 2 * (R * a - T * b) ^ 2 +
      R * T * ((1 - c) * (1 - Real.sqrt c * x)) ^ 2 * x /
        ((1 + x) ^ 2 * (1 + c * x) ^ 2) := by
  intro pR pT W B a b
  have h1x : 0 < 1 + x := by linarith
  have h1cx : 0 < 1 + c * x := by nlinarith
  have hsc_sq : Real.sqrt c ^ 2 = c := Real.sq_sqrt (le_of_lt hc)
  have hsx_sq : Real.sqrt x ^ 2 = x := Real.sq_sqrt (le_of_lt hx)
  have hvpR : pR * (1 - pR) = x / (1 + x) ^ 2 := by
    change x / (1 + x) * (1 - x / (1 + x)) = x / (1 + x) ^ 2
    field_simp [ne_of_gt h1x]; ring
  have hvpT : pT * (1 - pT) = c * x / (1 + c * x) ^ 2 := by
    change c * x / (1 + c * x) * (1 - c * x / (1 + c * x)) = c * x / (1 + c * x) ^ 2
    field_simp [ne_of_gt h1cx]; ring
  have hgap : pR - pT = (1 - c) * x / ((1 + x) * (1 + c * x)) := by
    change x / (1 + x) - c * x / (1 + c * x) = _
    field_simp [ne_of_gt h1x, ne_of_gt h1cx]; ring
  have ha2 : a ^ 2 = pR * (1 - pR) := by
    rw [hvpR]; dsimp only [a]; rw [div_pow, hsx_sq]
  have hb2 : b ^ 2 = pT * (1 - pT) := by
    rw [hvpT]; dsimp only [b]; rw [div_pow, mul_pow, hsc_sq, hsx_sq]
  have hW_eq : W = R * a ^ 2 + T * b ^ 2 := by
    show R * (pR * (1 - pR)) + T * (pT * (1 - pT)) = R * a ^ 2 + T * b ^ 2
    rw [ha2, hb2]
  have hcs : R * a ^ 2 + T * b ^ 2 = R * T * (a + b) ^ 2 + (R * a - T * b) ^ 2 := by
    calc R * a ^ 2 + T * b ^ 2 = (R + T) * (R * a ^ 2 + T * b ^ 2) := by rw [hRT, one_mul]
      _ = R * T * (a + b) ^ 2 + (R * a - T * b) ^ 2 := by ring
  have hab : a + b = Real.sqrt x * (1 + Real.sqrt c) * (1 + Real.sqrt c * x) /
      ((1 + x) * (1 + c * x)) := by
    dsimp only [a, b]
    field_simp [ne_of_gt h1x, ne_of_gt h1cx]
    have hid : ∀ sc : ℝ, 1 + x * sc ^ 2 + (1 + x) * sc = (1 + sc) * (1 + x * sc) :=
      fun sc => by ring
    simpa [hsc_sq] using hid (Real.sqrt c)
  have hpoly : ∀ sc sx : ℝ,
      (sx * (1 + sc) * (1 + sc * sx ^ 2)) ^ 2 * (1 - sc) ^ 2 -
        4 * sc * ((1 - sc ^ 2) * sx ^ 2) ^ 2 =
      ((1 - sc ^ 2) * (1 - sc * sx ^ 2)) ^ 2 * sx ^ 2 :=
    fun sc sx => by ring
  have hinst := hpoly (Real.sqrt c) (Real.sqrt x)
  rw [hsc_sq, hsx_sq] at hinst
  rw [hW_eq, hcs]
  dsimp only [B]
  rw [hab, hgap]
  have hstep1 : ∀ u v d q : ℝ, d ≠ 0 →
      (R * T * (u / d) ^ 2 + q) * (1 - Real.sqrt c) ^ 2 -
        4 * Real.sqrt c * (R * T * (v / d) ^ 2) =
      (1 - Real.sqrt c) ^ 2 * q +
        R * T * (u ^ 2 * (1 - Real.sqrt c) ^ 2 - 4 * Real.sqrt c * v ^ 2) / d ^ 2 := by
    intro u v d q hd; field_simp [hd]; ring
  rw [hstep1 _ _ ((1 + x) * (1 + c * x)) ((R * a - T * b) ^ 2)
        (ne_of_gt (mul_pos h1x h1cx)), hinst, mul_pow]
  ring

/-- **Theorem 16.1 (MWC Hill-Slope Variance Decomposition, Universal Ceiling & Rigidity).**
For any `n ≥ 1`, `L > 0`, `c > 0`, and `x > 0`:
1. `n_H(x) = 1 + (n - 1) * B / (W + B)` where `W > 0` is the within-state binomial variance
   and `B = R T (p_R - p_T)^2 ≥ 0` is the between-state variance;
2. `1 ≤ n_H(x) ≤ n`, with strict `n_H(x) < n` whenever `n ≥ 2` and strict `1 < n_H(x)`
   whenever `n ≥ 2` and `c ≠ 1` (the MWC model can never exhibit negative cooperativity);
3. Universal sharp ceiling: `n_H(x) ≤ 1 + (n - 1) * ((1 - √c) / (1 + √c))^2`;
4. Unique attainment: when `n ≥ 2` and `c ≠ 1`, equality holds iff `x = 1 / √c` and
   `L = (1 / √c) ^ n`. -/
theorem mwc_hill_ceiling_and_rigidity (n : ℕ) (hn : 1 ≤ n) {L c x : ℝ}
    (hL : 0 < L) (hc : 0 < c) (hx : 0 < x) :
    let R := mwcR n L c x
    let T := mwcT n L c x
    let pR := mwcPR x
    let pT := mwcPT c x
    let W := R * (pR * (1 - pR)) + T * (pT * (1 - pT))
    let B := R * T * (pR - pT) ^ 2
    mwcHill n L c x = 1 + ((n : ℝ) - 1) * (B / (W + B)) ∧
    1 ≤ mwcHill n L c x ∧
    mwcHill n L c x ≤ 1 + ((n : ℝ) - 1) * ((1 - Real.sqrt c) / (1 + Real.sqrt c)) ^ 2 ∧
    (2 ≤ n → c ≠ 1 → 1 < mwcHill n L c x ∧ mwcHill n L c x < (n : ℝ)) ∧
    (2 ≤ n → c ≠ 1 →
      (mwcHill n L c x = 1 + ((n : ℝ) - 1) * ((1 - Real.sqrt c) / (1 + Real.sqrt c)) ^ 2 ↔
        x = 1 / Real.sqrt c ∧ L = (1 / Real.sqrt c) ^ n)) := by
  intro R T pR pT W B
  have h1x : 0 < 1 + x := by linarith
  have h1cx : 0 < 1 + c * x := by nlinarith
  have hZpos : 0 < mwcZ n L c x := mwcZ_pos n hL hc hx
  have hRpos : 0 < R := div_pos (pow_pos h1x n) hZpos
  have hTpos : 0 < T := div_pos (mul_pos hL (pow_pos h1cx n)) hZpos
  have hRT : R + T = 1 := mwcR_add_mwcT n hL hc hx
  have hpR_pos : 0 < pR := div_pos hx h1x
  have hpR_lt : pR < 1 := by
    change x / (1 + x) < 1
    rw [div_lt_one h1x]; linarith
  have hpT_pos : 0 < pT := div_pos (mul_pos hc hx) h1cx
  have hpT_lt : pT < 1 := by
    change c * x / (1 + c * x) < 1
    rw [div_lt_one h1cx]; linarith
  have hWpos : 0 < W := by
    have h1 : 0 < R * (pR * (1 - pR)) := mul_pos hRpos (mul_pos hpR_pos (by linarith))
    have h2 : 0 < T * (pT * (1 - pT)) := mul_pos hTpos (mul_pos hpT_pos (by linarith))
    linarith
  have hBnonneg : 0 ≤ B := mul_nonneg (mul_nonneg (le_of_lt hRpos) (le_of_lt hTpos)) (sq_nonneg _)
  have hWBpos : 0 < W + B := by linarith
  have hYprod : mwcSat n L c x * (1 - mwcSat n L c x) = W + B := by
    have hYdef : mwcSat n L c x = R * pR + T * pT := rfl
    rw [hYdef]
    have h1Y : 1 - (R * pR + T * pT) = R * (1 - pR) + T * (1 - pT) := by
      nlinarith [hRT]
    rw [h1Y]
    show (R * pR + T * pT) * (R * (1 - pR) + T * (1 - pT)) =
      (R * (pR * (1 - pR)) + T * (pT * (1 - pT))) + R * T * (pR - pT) ^ 2
    nlinarith [hRT]
  have hderiv : deriv (mwcSat n L c) x = (W + (n : ℝ) * B) / x :=
    (hasDerivAt_mwcSat n hL hc hx).deriv
  have hHill_eq : mwcHill n L c x = 1 + ((n : ℝ) - 1) * (B / (W + B)) := by
    unfold mwcHill
    rw [hderiv, hYprod, mul_div_cancel₀ _ (ne_of_gt hx)]
    field_simp [ne_of_gt hWBpos]
    ring
  have hn1 : (0 : ℝ) ≤ (n : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn
    linarith
  have hHill_ge1 : 1 ≤ mwcHill n L c x := by
    rw [hHill_eq]
    have : 0 ≤ ((n : ℝ) - 1) * (B / (W + B)) :=
      mul_nonneg hn1 (div_nonneg hBnonneg (le_of_lt hWBpos))
    linarith
  have hsc_pos : 0 < Real.sqrt c := Real.sqrt_pos.mpr hc
  have hsx_pos : 0 < Real.sqrt x := Real.sqrt_pos.mpr hx
  have hsc_sq : Real.sqrt c ^ 2 = c := Real.sq_sqrt (le_of_lt hc)
  have hsx_sq : Real.sqrt x ^ 2 = x := Real.sq_sqrt (le_of_lt hx)
  have hgap : pR - pT = (1 - c) * x / ((1 + x) * (1 + c * x)) := by
    change x / (1 + x) - c * x / (1 + c * x) = _
    field_simp [ne_of_gt h1x, ne_of_gt h1cx]; ring
  let a := Real.sqrt x / (1 + x)
  let b := Real.sqrt c * Real.sqrt x / (1 + c * x)
  have hrem_id :
      W * (1 - Real.sqrt c) ^ 2 - 4 * Real.sqrt c * B =
        (1 - Real.sqrt c) ^ 2 * (R * a - T * b) ^ 2 +
        R * T * ((1 - c) * (1 - Real.sqrt c * x)) ^ 2 * x /
          ((1 + x) ^ 2 * (1 + c * x) ^ 2) :=
    mwc_two_defect_rem hRT hc hx
  have hrem_nonneg : 0 ≤ W * (1 - Real.sqrt c) ^ 2 - 4 * Real.sqrt c * B := by
    rw [hrem_id]
    have hterm1 : 0 ≤ (1 - Real.sqrt c) ^ 2 * (R * a - T * b) ^ 2 :=
      mul_nonneg (sq_nonneg _) (sq_nonneg _)
    have hterm2 : 0 ≤ R * T * ((1 - c) * (1 - Real.sqrt c * x)) ^ 2 * x /
        ((1 + x) ^ 2 * (1 + c * x) ^ 2) :=
      div_nonneg
        (mul_nonneg (mul_nonneg (mul_nonneg (le_of_lt hRpos) (le_of_lt hTpos)) (sq_nonneg _))
          (le_of_lt hx))
        (mul_nonneg (sq_nonneg _) (sq_nonneg _))
    linarith
  have hratio_le : B / (W + B) ≤ ((1 - Real.sqrt c) / (1 + Real.sqrt c)) ^ 2 := by
    have hden_pos : 0 < (1 + Real.sqrt c) ^ 2 := sq_pos_of_pos (by linarith only [hsc_pos])
    rw [div_pow, div_le_div_iff₀ hWBpos hden_pos]
    have hsq : (1 + Real.sqrt c) ^ 2 = (1 - Real.sqrt c) ^ 2 + 4 * Real.sqrt c := by ring
    rw [hsq]
    linarith only [hrem_nonneg]
  have hHill_ceil :
      mwcHill n L c x ≤ 1 + ((n : ℝ) - 1) * ((1 - Real.sqrt c) / (1 + Real.sqrt c)) ^ 2 := by
    rw [hHill_eq]
    have hmul := mul_le_mul_of_nonneg_left hratio_le hn1
    linarith only [hmul]
  refine ⟨hHill_eq, hHill_ge1, hHill_ceil, ?_, ?_⟩
  · intro hn2 hne
    have hn_gt1 : (0 : ℝ) < (n : ℝ) - 1 := by
      have : (2 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn2
      linarith only [this]
    have hpR_ne_pT : pR ≠ pT := by
      intro heq
      have h0 : pR - pT = 0 := sub_eq_zero.mpr heq
      rw [hgap] at h0
      have hnum : (1 - c) * x = 0 := by
        have hden : (1 + x) * (1 + c * x) ≠ 0 := ne_of_gt (mul_pos h1x h1cx)
        exact (div_eq_zero_iff.mp h0).resolve_right hden
      rcases mul_eq_zero.mp hnum with h1c | hx0
      · exact hne (by linarith only [h1c])
      · exact (ne_of_gt hx) hx0
    have hBpos : 0 < B :=
      mul_pos (mul_pos hRpos hTpos) (sq_pos_of_ne_zero (sub_ne_zero.mpr hpR_ne_pT))
    constructor
    · rw [hHill_eq]
      have hpos : 0 < ((n : ℝ) - 1) * (B / (W + B)) := mul_pos hn_gt1 (div_pos hBpos hWBpos)
      linarith only [hpos]
    · rw [hHill_eq]
      have hlt1 : B / (W + B) < 1 := by
        rw [div_lt_one hWBpos]; linarith only [hWpos]
      have hlt : ((n : ℝ) - 1) * (B / (W + B)) < (n : ℝ) - 1 := by
        simpa using mul_lt_mul_of_pos_left hlt1 hn_gt1
      linarith only [hlt]
  · intro hn2 hne
    have hn_gt1 : (0 : ℝ) < (n : ℝ) - 1 := by
      have : (2 : ℝ) ≤ (n : ℝ) := by exact_mod_cast hn2
      linarith only [this]
    have h1sc_ne : 1 - Real.sqrt c ≠ 0 := by
      intro h0
      have hsc1 : Real.sqrt c = 1 := by linarith only [h0]
      have : c = 1 := by rw [← hsc_sq, hsc1]; norm_num
      exact hne this
    have h1c_ne : 1 - c ≠ 0 := sub_ne_zero.mpr (Ne.symm hne)
    have hden_pos : 0 < (1 + Real.sqrt c) ^ 2 := sq_pos_of_pos (by linarith only [hsc_pos])
    constructor
    · intro heq
      rw [hHill_eq] at heq
      have hratio_eq : B / (W + B) = ((1 - Real.sqrt c) / (1 + Real.sqrt c)) ^ 2 := by
        have hm : ((n : ℝ) - 1) * (B / (W + B)) =
            ((n : ℝ) - 1) * ((1 - Real.sqrt c) / (1 + Real.sqrt c)) ^ 2 := by linarith only [heq]
        exact mul_left_cancel₀ (ne_of_gt hn_gt1) hm
      rw [div_pow, div_eq_div_iff (ne_of_gt hWBpos) (ne_of_gt hden_pos)] at hratio_eq
      have hrem_zero : W * (1 - Real.sqrt c) ^ 2 - 4 * Real.sqrt c * B = 0 := by
        have hsq : (1 + Real.sqrt c) ^ 2 = (1 - Real.sqrt c) ^ 2 + 4 * Real.sqrt c := by ring
        rw [hsq] at hratio_eq
        linarith only [hratio_eq]
      rw [hrem_id] at hrem_zero
      have hterm1 : 0 ≤ (1 - Real.sqrt c) ^ 2 * (R * a - T * b) ^ 2 :=
        mul_nonneg (sq_nonneg _) (sq_nonneg _)
      have hterm2 : 0 ≤ R * T * ((1 - c) * (1 - Real.sqrt c * x)) ^ 2 * x /
          ((1 + x) ^ 2 * (1 + c * x) ^ 2) :=
        div_nonneg
          (mul_nonneg (mul_nonneg (mul_nonneg (le_of_lt hRpos) (le_of_lt hTpos)) (sq_nonneg _))
            (le_of_lt hx))
          (mul_nonneg (sq_nonneg _) (sq_nonneg _))
      have ht1_zero : (1 - Real.sqrt c) ^ 2 * (R * a - T * b) ^ 2 = 0 := by
        linarith only [hrem_zero, hterm1, hterm2]
      have ht2_zero : R * T * ((1 - c) * (1 - Real.sqrt c * x)) ^ 2 * x /
          ((1 + x) ^ 2 * (1 + c * x) ^ 2) = 0 := by
        linarith only [hrem_zero, hterm1, hterm2]
      have hden2 : (1 + x) ^ 2 * (1 + c * x) ^ 2 ≠ 0 :=
        ne_of_gt (mul_pos (sq_pos_of_pos h1x) (sq_pos_of_pos h1cx))
      have hnum2 : R * T * ((1 - c) * (1 - Real.sqrt c * x)) ^ 2 * x = 0 :=
        (div_eq_zero_iff.mp ht2_zero).resolve_right hden2
      have hprod_ne : R * T * x ≠ 0 := ne_of_gt (mul_pos (mul_pos hRpos hTpos) hx)
      have hsq2 : ((1 - c) * (1 - Real.sqrt c * x)) ^ 2 = 0 := by
        have hre : (R * T * x) * ((1 - c) * (1 - Real.sqrt c * x)) ^ 2 = 0 := by
          linarith only [hnum2]
        exact (mul_eq_zero.mp hre).resolve_left hprod_ne
      have hx_eq : x = 1 / Real.sqrt c := by
        have h0 : (1 - c) * (1 - Real.sqrt c * x) = 0 := sq_eq_zero_iff.mp hsq2
        have h1 : 1 - Real.sqrt c * x = 0 := (mul_eq_zero.mp h0).resolve_left h1c_ne
        field_simp [ne_of_gt hsc_pos]
        linarith only [h1]
      have hRaTb : R * a = T * b := by
        have h0 : (R * a - T * b) ^ 2 = 0 :=
          (mul_eq_zero.mp ht1_zero).resolve_left (pow_ne_zero 2 h1sc_ne)
        have h1 := sq_eq_zero_iff.mp h0
        linarith only [h1]
      have h1cx_eq : 1 + c * x = 1 + Real.sqrt c := by
        rw [hx_eq]
        calc 1 + c * (1 / Real.sqrt c) = 1 + Real.sqrt c ^ 2 * (1 / Real.sqrt c) := by rw [hsc_sq]
          _ = 1 + Real.sqrt c := by field_simp [ne_of_gt hsc_pos]
      have h1x_eq : 1 + x = (1 / Real.sqrt c) * (1 + Real.sqrt c) := by
        rw [hx_eq]; field_simp [ne_of_gt hsc_pos]; ring
      have hab_eq : a = b := by
        dsimp only [a, b]
        rw [h1x_eq, h1cx_eq]
        field_simp [ne_of_gt hsc_pos, show 1 + Real.sqrt c ≠ 0 by linarith only [hsc_pos]]
      have ha_pos : 0 < a := div_pos hsx_pos h1x
      have hRT_eq : R = T := by
        rw [hab_eq] at hRaTb
        have hb_pos : 0 < b := hab_eq ▸ ha_pos
        exact mul_right_cancel₀ (ne_of_gt hb_pos) hRaTb
      have hL_eq : L = (1 / Real.sqrt c) ^ n := by
        have hnum_eq : (1 + x) ^ n = L * (1 + c * x) ^ n := by
          have : (1 + x) ^ n / mwcZ n L c x = L * (1 + c * x) ^ n / mwcZ n L c x := hRT_eq
          exact (div_left_inj' (ne_of_gt hZpos)).mp this
        rw [h1cx_eq, h1x_eq, mul_pow] at hnum_eq
        have hpow_ne : (1 + Real.sqrt c) ^ n ≠ 0 :=
          ne_of_gt (pow_pos (by linarith only [hsc_pos]) n)
        exact (mul_right_cancel₀ hpow_ne hnum_eq).symm
      exact ⟨hx_eq, hL_eq⟩
    · rintro ⟨hx_eq, hL_eq⟩
      rw [hHill_eq]
      congr 2
      have h1cx_eq : 1 + c * x = 1 + Real.sqrt c := by
        rw [hx_eq]
        calc 1 + c * (1 / Real.sqrt c) = 1 + Real.sqrt c ^ 2 * (1 / Real.sqrt c) := by rw [hsc_sq]
          _ = 1 + Real.sqrt c := by field_simp [ne_of_gt hsc_pos]
      have h1x_eq : 1 + x = (1 / Real.sqrt c) * (1 + Real.sqrt c) := by
        rw [hx_eq]; field_simp [ne_of_gt hsc_pos]; ring
      have hRaTb : R * a - T * b = 0 := by
        have hRT_eq : R = T := by
          show (1 + x) ^ n / mwcZ n L c x = L * (1 + c * x) ^ n / mwcZ n L c x
          congr 1
          rw [hL_eq, h1cx_eq, h1x_eq, mul_pow]
        have hab_eq : a = b := by
          dsimp only [a, b]
          rw [h1x_eq, h1cx_eq]
          field_simp [ne_of_gt hsc_pos, show 1 + Real.sqrt c ≠ 0 by linarith only [hsc_pos]]
        rw [hRT_eq, hab_eq, sub_self]
      have hrem_zero : W * (1 - Real.sqrt c) ^ 2 - 4 * Real.sqrt c * B = 0 := by
        rw [hrem_id, hRaTb]
        have hxsc : 1 - Real.sqrt c * x = 0 := by
          rw [hx_eq]; field_simp [ne_of_gt hsc_pos]; ring
        rw [hxsc]; ring
      rw [div_pow, div_eq_div_iff (ne_of_gt hWBpos) (ne_of_gt hden_pos)]
      have hsq : (1 + Real.sqrt c) ^ 2 = (1 - Real.sqrt c) ^ 2 + 4 * Real.sqrt c := by ring
      rw [hsq]
      linarith only [hrem_zero]

/-! ### Part 2: 2-Site Sequential (KNF) Negative-Cooperativity Separation -/

/-- Fractional saturation of the 2-site KNF sequential model `Z(x) = 1 + 2x + ω x^2`. -/
noncomputable def knf2Sat (ω x : ℝ) : ℝ := (x + ω * x ^ 2) / (1 + 2 * x + ω * x ^ 2)

/-- Exact logarithmic Hill slope of the 2-site KNF sequential model. -/
noncomputable def knf2Hill (ω x : ℝ) : ℝ :=
  x * deriv (knf2Sat ω) x / (knf2Sat ω x * (1 - knf2Sat ω x))

lemma knf2Hill_eq {ω x : ℝ} (hω : 0 < ω) (hx : 0 < x) :
    knf2Hill ω x = 1 + (ω - 1) * x / ((1 + x) * (1 + ω * x)) := by
  have h1x : 0 < 1 + x := by linarith
  have h1ωx : 0 < 1 + ω * x := by nlinarith
  have hZ : 0 < 1 + 2 * x + ω * x ^ 2 := by nlinarith
  have hsq : HasDerivAt (fun t : ℝ => ω * t ^ 2) (2 * ω * x) x := by
    have hd := ((hasDerivAt_id' x).fun_pow 2).const_mul ω
    have hval : ω * ((2 : ℕ) * x ^ (2 - 1) * 1) = 2 * ω * x := by norm_num; ring
    rwa [hval] at hd
  have hnum_d : HasDerivAt (fun t : ℝ => t + ω * t ^ 2) (1 + 2 * ω * x) x :=
    (hasDerivAt_id' x).fun_add hsq
  have hden_d : HasDerivAt (fun t : ℝ => 1 + 2 * t + ω * t ^ 2) (2 + 2 * ω * x) x := by
    have h1 : HasDerivAt (fun t : ℝ => 1 + 2 * t) 2 x := by
      simpa [mul_one] using ((hasDerivAt_id' x).const_mul 2).const_add 1
    exact h1.fun_add hsq
  have hsat_d : HasDerivAt (knf2Sat ω)
      (((1 + 2 * ω * x) * (1 + 2 * x + ω * x ^ 2) -
        (x + ω * x ^ 2) * (2 + 2 * ω * x)) / (1 + 2 * x + ω * x ^ 2) ^ 2) x :=
    hnum_d.fun_div hden_d (ne_of_gt hZ)
  have h1sub : 1 - knf2Sat ω x = (1 + x) / (1 + 2 * x + ω * x ^ 2) := by
    unfold knf2Sat
    field_simp [ne_of_gt hZ]; ring
  unfold knf2Hill
  rw [hsat_d.deriv, h1sub]
  unfold knf2Sat
  have hnum_fac : x + ω * x ^ 2 = x * (1 + ω * x) := by ring
  rw [hnum_fac]
  field_simp [ne_of_gt h1x, ne_of_gt h1ωx, ne_of_gt hZ, ne_of_gt hx]
  ring

/-- **Theorem 16.2 (KNF vs. MWC Structural Cooperativity Separation).**
For any 2-site KNF interaction factor `ω > 0` and ligand concentration `x > 0`:
1. Exact Hill slope `n_H^KNF(x) = 1 + (ω - 1) x / ((1 + x)(1 + ω x))`;
2. Exact global extremum at `x* = 1 / √ω` with value `2 √ω / (1 + √ω)`:
   - For `0 < ω < 1`, `2 √ω / (1 + √ω) ≤ n_H^KNF(x) < 1` everywhere (strict negative
     cooperativity, unattainable by ANY MWC model of ANY oligomer size `n ≥ 1` by Theorem 16.1);
   - For `1 < ω`, `1 < n_H^KNF(x) ≤ 2 √ω / (1 + √ω)` everywhere. -/
theorem knf_mwc_cooperativity_sep {ω x : ℝ} (hω : 0 < ω) (hx : 0 < x) :
    knf2Hill ω x = 1 + (ω - 1) * x / ((1 + x) * (1 + ω * x)) ∧
    (ω < 1 →
      2 * Real.sqrt ω / (1 + Real.sqrt ω) ≤ knf2Hill ω x ∧ knf2Hill ω x < 1 ∧
      knf2Hill ω (1 / Real.sqrt ω) = 2 * Real.sqrt ω / (1 + Real.sqrt ω)) ∧
    (1 < ω →
      1 < knf2Hill ω x ∧ knf2Hill ω x ≤ 2 * Real.sqrt ω / (1 + Real.sqrt ω) ∧
      knf2Hill ω (1 / Real.sqrt ω) = 2 * Real.sqrt ω / (1 + Real.sqrt ω)) := by
  have h1x : 0 < 1 + x := by linarith
  have h1ωx : 0 < 1 + ω * x := by nlinarith
  have hHill : knf2Hill ω x = 1 + (ω - 1) * x / ((1 + x) * (1 + ω * x)) := knf2Hill_eq hω hx
  have hsω_pos : 0 < Real.sqrt ω := Real.sqrt_pos.mpr hω
  have hsω_sq : Real.sqrt ω ^ 2 = ω := Real.sq_sqrt (le_of_lt hω)
  have hden_id : (1 + x) * (1 + ω * x) =
      x * (1 + Real.sqrt ω) ^ 2 + (1 - x * Real.sqrt ω) ^ 2 := by
    calc (1 + x) * (1 + ω * x) = (1 + x) * (1 + Real.sqrt ω ^ 2 * x) := by rw [hsω_sq]
      _ = x * (1 + Real.sqrt ω) ^ 2 + (1 - x * Real.sqrt ω) ^ 2 := by ring
  have hden_ge : x * (1 + Real.sqrt ω) ^ 2 ≤ (1 + x) * (1 + ω * x) := by
    nlinarith [hden_id, sq_nonneg (1 - x * Real.sqrt ω)]
  have hHill_at_peak : knf2Hill ω (1 / Real.sqrt ω) = 2 * Real.sqrt ω / (1 + Real.sqrt ω) := by
    rw [knf2Hill_eq hω (div_pos one_pos hsω_pos)]
    have h1 : 1 + ω * (1 / Real.sqrt ω) = 1 + Real.sqrt ω := by
      field_simp [ne_of_gt hsω_pos]; nlinarith [hsω_sq]
    have h2 : 1 + 1 / Real.sqrt ω = (1 + Real.sqrt ω) / Real.sqrt ω := by
      field_simp [ne_of_gt hsω_pos]; ring
    rw [h1, h2]
    field_simp [ne_of_gt hsω_pos, show 1 + Real.sqrt ω ≠ 0 by linarith]
    nlinarith [hsω_sq]
  have hratio : x / ((1 + x) * (1 + ω * x)) ≤ 1 / (1 + Real.sqrt ω) ^ 2 := by
    rw [div_le_div_iff₀ (mul_pos h1x h1ωx) (sq_pos_of_pos (by linarith))]
    linarith
  have h1eq : 2 * Real.sqrt ω / (1 + Real.sqrt ω) =
      1 + (ω - 1) * (1 / (1 + Real.sqrt ω) ^ 2) := by
    field_simp [show 1 + Real.sqrt ω ≠ 0 by linarith]
    nlinarith [hsω_sq]
  refine ⟨hHill, ?_, ?_⟩
  · intro hlt
    refine ⟨?_, ?_, hHill_at_peak⟩
    · rw [hHill, h1eq]
      have hmul : (ω - 1) * (1 / (1 + Real.sqrt ω) ^ 2) ≤
          (ω - 1) * (x / ((1 + x) * (1 + ω * x))) :=
        mul_le_mul_of_nonpos_left hratio (by linarith)
      linarith [show (ω - 1) * x / ((1 + x) * (1 + ω * x)) =
        (ω - 1) * (x / ((1 + x) * (1 + ω * x))) by ring]
    · rw [hHill]
      have hneg : (ω - 1) * x / ((1 + x) * (1 + ω * x)) < 0 :=
        div_neg_of_neg_of_pos (mul_neg_of_neg_of_pos (by linarith) hx) (mul_pos h1x h1ωx)
      linarith
  · intro hgt
    refine ⟨?_, ?_, hHill_at_peak⟩
    · rw [hHill]
      have hpos : 0 < (ω - 1) * x / ((1 + x) * (1 + ω * x)) :=
        div_pos (mul_pos (by linarith) hx) (mul_pos h1x h1ωx)
      linarith
    · rw [hHill, h1eq]
      have hmul : (ω - 1) * (x / ((1 + x) * (1 + ω * x))) ≤
          (ω - 1) * (1 / (1 + Real.sqrt ω) ^ 2) :=
        mul_le_mul_of_nonneg_left hratio (by linarith)
      linarith [show (ω - 1) * x / ((1 + x) * (1 + ω * x)) =
        (ω - 1) * (x / ((1 + x) * (1 + ω * x))) by ring]

/-! ### Part 3: 4-State Ensemble Allosteric Model (EAM) Coupling Ceiling -/

/-- Active probability of domain `A` in the 4-state EAM at effector activity `α ≥ 0`. -/
noncomputable def eamPA (KA KB γ α : ℝ) : ℝ :=
  KA * (1 + α) * (1 + KB * γ) / (1 + KB + KA * (1 + α) * (1 + KB * γ))

/-- Active probability of functional domain `B` in the 4-state EAM at effector activity `α ≥ 0`. -/
noncomputable def eamPB (KA KB γ α : ℝ) : ℝ :=
  (KB + KA * KB * γ * (1 + α)) / (1 + KB + KA * (1 + α) * (1 + KB * γ))

/-- Exact binary-link response amplitude `p_1 - p_0 = K γ/(1 + K γ) - K/(1 + K)`. -/
noncomputable def linkShift (K γ : ℝ) : ℝ := K * γ / (1 + K * γ) - K / (1 + K)

lemma tanh_log_div_four {γ : ℝ} (hγ : 0 < γ) :
    Real.tanh (Real.log γ / 4) = (Real.sqrt γ - 1) / (Real.sqrt γ + 1) := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq]
  have hpos : 0 < Real.exp (Real.log γ / 4) := Real.exp_pos _
  have hsq : Real.exp (Real.log γ / 4) ^ 2 = Real.sqrt γ := by
    have h4 : (Real.exp (Real.log γ / 4) ^ 2) ^ 2 = γ := by
      rw [← Real.exp_nat_mul, ← Real.exp_nat_mul]
      have harg : (2 : ℕ) * ((2 : ℕ) * (Real.log γ / 4)) = Real.log γ := by push_cast; ring
      rw [harg, Real.exp_log hγ]
    exact (Real.sqrt_eq_iff_eq_sq (le_of_lt hγ) (sq_nonneg _)).mpr h4.symm |>.symm
  have hneg : Real.exp (-(Real.log γ / 4)) = (Real.exp (Real.log γ / 4))⁻¹ := Real.exp_neg _
  rw [hneg]
  have hsc : Real.sqrt γ + 1 ≠ 0 := by linarith [Real.sqrt_pos.mpr hγ]
  have hden : Real.exp (Real.log γ / 4) + (Real.exp (Real.log γ / 4))⁻¹ ≠ 0 := by
    positivity
  field_simp [ne_of_gt hpos, hsc, hden]
  nlinarith [hsq]

lemma linkShift_bound_and_rigidity {K γ : ℝ} (hK : 0 < K) (hγ : 0 < γ) :
    |linkShift K γ| ≤ Real.tanh (|Real.log γ| / 4) ∧
    (γ ≠ 1 → (|linkShift K γ| = Real.tanh (|Real.log γ| / 4) ↔ K = 1 / Real.sqrt γ)) := by
  have hsγ : 0 < Real.sqrt γ := Real.sqrt_pos.mpr hγ
  have hsγ2 : Real.sqrt γ ^ 2 = γ := Real.sq_sqrt (le_of_lt hγ)
  have h1K : 0 < 1 + K := by linarith
  have h1Kγ : 0 < 1 + K * γ := by nlinarith
  have hshift : linkShift K γ = K * (γ - 1) / ((1 + K) * (1 + K * γ)) := by
    unfold linkShift
    field_simp [ne_of_gt h1K, ne_of_gt h1Kγ]; ring
  have hden_id : (1 + K) * (1 + K * γ) =
      K * (1 + Real.sqrt γ) ^ 2 + (1 - K * Real.sqrt γ) ^ 2 := by
    calc (1 + K) * (1 + K * γ) = (1 + K) * (1 + K * Real.sqrt γ ^ 2) := by rw [hsγ2]
      _ = K * (1 + Real.sqrt γ) ^ 2 + (1 - K * Real.sqrt γ) ^ 2 := by ring
  have hden_ge : K * (1 + Real.sqrt γ) ^ 2 ≤ (1 + K) * (1 + K * γ) := by
    nlinarith [hden_id, sq_nonneg (1 - K * Real.sqrt γ)]
  have htanh_abs : Real.tanh (|Real.log γ| / 4) = |Real.sqrt γ - 1| / (Real.sqrt γ + 1) := by
    rcases le_or_gt 1 γ with hge | hlt
    · have hlog : 0 ≤ Real.log γ := Real.log_nonneg hge
      have hsge : 1 ≤ Real.sqrt γ := by
        rw [← Real.sqrt_one]; exact Real.sqrt_le_sqrt hge
      rw [abs_of_nonneg hlog, abs_of_nonneg (by linarith), tanh_log_div_four hγ]
    · have hlog : Real.log γ < 0 := Real.log_neg hγ hlt
      have hslt : Real.sqrt γ < 1 := by
        rw [← Real.sqrt_one]; exact Real.sqrt_lt_sqrt (le_of_lt hγ) hlt
      rw [abs_of_neg hlog, neg_div, Real.tanh_neg, tanh_log_div_four hγ, abs_of_neg (by linarith)]
      ring
  have habs_shift : |linkShift K γ| = K * |γ - 1| / ((1 + K) * (1 + K * γ)) := by
    rw [hshift, abs_div, abs_mul, abs_of_pos hK, abs_of_pos (mul_pos h1K h1Kγ)]
  have hγ_fac : |γ - 1| = |Real.sqrt γ - 1| * (Real.sqrt γ + 1) := by
    have hdiff : γ - 1 = (Real.sqrt γ - 1) * (Real.sqrt γ + 1) := by nlinarith [hsγ2]
    rw [hdiff, abs_mul, abs_of_pos (show 0 < Real.sqrt γ + 1 by linarith)]
  have hbound : |linkShift K γ| ≤ Real.tanh (|Real.log γ| / 4) := by
    rw [habs_shift, htanh_abs, hγ_fac]
    rw [div_le_div_iff₀ (mul_pos h1K h1Kγ) (by linarith)]
    have hmul := mul_le_mul_of_nonneg_left hden_ge (abs_nonneg (Real.sqrt γ - 1))
    nlinarith [hmul]
  refine ⟨hbound, ?_⟩
  intro hne
  have hsne : Real.sqrt γ - 1 ≠ 0 := by
    intro h0; exact hne (by nlinarith [hsγ2])
  have habs_pos : 0 < |Real.sqrt γ - 1| := abs_pos.mpr hsne
  rw [habs_shift, htanh_abs, hγ_fac]
  rw [div_eq_div_iff (ne_of_gt (mul_pos h1K h1Kγ)) (by linarith)]
  constructor
  · intro heq
    have hden_eq : (1 + K) * (1 + K * γ) = K * (1 + Real.sqrt γ) ^ 2 := by
      have : |Real.sqrt γ - 1| * ((1 + K) * (1 + K * γ)) =
          |Real.sqrt γ - 1| * (K * (1 + Real.sqrt γ) ^ 2) := by linarith
      exact mul_left_cancel₀ (ne_of_gt habs_pos) this
    have hsq0 : (1 - K * Real.sqrt γ) ^ 2 = 0 := by linarith [hden_id]
    have h1 : 1 - K * Real.sqrt γ = 0 := sq_eq_zero_iff.mp hsq0
    field_simp [ne_of_gt hsγ]; linarith
  · intro hK_eq
    have h1 : 1 - K * Real.sqrt γ = 0 := by
      rw [hK_eq]; field_simp [ne_of_gt hsγ]; ring
    have hden_eq : (1 + K) * (1 + K * γ) = K * (1 + Real.sqrt γ) ^ 2 := by
      rw [hden_id, h1]; ring
    nlinarith [hden_eq]

/-- **Theorem 16.3 (4-State EAM Coupling-Energy Population-Shift Ceiling & Rigidity).**
For any 4-state EAM with `K_A, K_B, γ > 0` and effector activity `α ≥ 0`:
1. Exact factorization: `P_B(α) - P_B(0) = (P_A(α) - P_A(0)) * linkShift K_B γ`;
2. Sharp thermodynamic ceiling: `|P_B(α) - P_B(0)| ≤ |linkShift K_B γ| ≤ tanh(|ln γ| / 4)`
   (with `γ = exp(-ΔG_int/RT)`, i.e. `tanh(|ΔG_int|/(4RT))`);
3. Unique attainment of the saturating link ceiling `|linkShift K_B γ| = tanh(|ln γ| / 4)`
   for `γ ≠ 1` iff domain `B` is symmetrically poised at `K_B = γ^(-1/2)`. -/
theorem eam_coupling_shift_ceiling {KA KB γ α : ℝ}
    (hKA : 0 < KA) (hKB : 0 < KB) (hγ : 0 < γ) (hα : 0 ≤ α) :
    eamPB KA KB γ α - eamPB KA KB γ 0 =
      (eamPA KA KB γ α - eamPA KA KB γ 0) * linkShift KB γ ∧
    |eamPB KA KB γ α - eamPB KA KB γ 0| ≤ |linkShift KB γ| ∧
    |linkShift KB γ| ≤ Real.tanh (|Real.log γ| / 4) ∧
    (γ ≠ 1 → (|linkShift KB γ| = Real.tanh (|Real.log γ| / 4) ↔ KB = 1 / Real.sqrt γ)) := by
  have h1KB : 0 < 1 + KB := by linarith
  have h1KBγ : 0 < 1 + KB * γ := by nlinarith
  have hZ0 : 0 < 1 + KB + KA * (1 + 0) * (1 + KB * γ) := by
    have : 0 < KA * (1 + 0) * (1 + KB * γ) := mul_pos (mul_pos hKA (by linarith)) h1KBγ
    linarith
  have hZα : 0 < 1 + KB + KA * (1 + α) * (1 + KB * γ) := by
    have : 0 < KA * (1 + α) * (1 + KB * γ) := mul_pos (mul_pos hKA (by linarith)) h1KBγ
    linarith
  have hfac : eamPB KA KB γ α - eamPB KA KB γ 0 =
      (eamPA KA KB γ α - eamPA KA KB γ 0) * linkShift KB γ := by
    unfold eamPB eamPA linkShift
    field_simp [ne_of_gt h1KB, ne_of_gt h1KBγ, ne_of_gt hZ0, ne_of_gt hZα]
    ring
  have hPA0_pos : 0 < eamPA KA KB γ 0 := by
    unfold eamPA
    exact div_pos (mul_pos (mul_pos hKA (by linarith)) h1KBγ) hZ0
  have hPAα_lt1 : eamPA KA KB γ α < 1 := by
    unfold eamPA; rw [div_lt_one hZα]; linarith
  have hPA_mono : eamPA KA KB γ 0 ≤ eamPA KA KB γ α := by
    unfold eamPA
    rw [div_le_div_iff₀ hZ0 hZα]
    have hnn : 0 ≤ KA * (1 + KB * γ) * α := mul_nonneg (mul_pos hKA h1KBγ).le hα
    nlinarith [hnn, h1KB]
  have hdPA_le1 : |eamPA KA KB γ α - eamPA KA KB γ 0| ≤ 1 := by
    rw [abs_of_nonneg (by linarith)]
    linarith
  have hPB_le : |eamPB KA KB γ α - eamPB KA KB γ 0| ≤ |linkShift KB γ| := by
    rw [hfac, abs_mul]
    calc |eamPA KA KB γ α - eamPA KA KB γ 0| * |linkShift KB γ|
        ≤ 1 * |linkShift KB γ| := mul_le_mul_of_nonneg_right hdPA_le1 (abs_nonneg _)
      _ = |linkShift KB γ| := one_mul _
  obtain ⟨hlb, hrig⟩ := linkShift_bound_and_rigidity hKB hγ
  exact ⟨hfac, hPB_le, hlb, hrig⟩

/-! ### Part 4: Multi-Domain Allosteric Cascade Attenuation & Optimal Budget Allocation -/

/-- Product of the link shifts of an `m`-link serial chain with link equilibria `K_j > 0` and
coupling factors `γ_j = exp(J_j) > 0`. `cascade_shift_markov` shows that this product equals the
end-to-end difference `P(s_m = 1 | s_0 = 1) - P(s_m = 1 | s_0 = 0)` in the serial binary Markov
chain whose link `j` has `P(s_j = 1 | s_{j-1} = 1) = K_jγ_j/(1+K_jγ_j)` and
`P(s_j = 1 | s_{j-1} = 0) = K_j/(1+K_j)` (modelling assumption: chain/Markov structure). -/
noncomputable def cascadeShift {m : ℕ} (K γ : Fin m → ℝ) : ℝ :=
  ∏ j : Fin m, linkShift (K j) (γ j)

lemma prod_le_prod_nonneg {ι : Type*} [DecidableEq ι] (s : Finset ι) {f g : ι → ℝ}
    (hf : ∀ i ∈ s, 0 ≤ f i) (hfg : ∀ i ∈ s, f i ≤ g i) :
    ∏ i ∈ s, f i ≤ ∏ i ∈ s, g i := by
  induction s using Finset.induction_on with
  | empty => simp
  | insert a s ha ih =>
    rw [Finset.prod_insert ha, Finset.prod_insert ha]
    have hfa : 0 ≤ f a := hf a (Finset.mem_insert_self a s)
    have hga : 0 ≤ g a := le_trans hfa (hfg a (Finset.mem_insert_self a s))
    have hps : 0 ≤ ∏ i ∈ s, f i :=
      Finset.prod_nonneg (fun i hi => hf i (Finset.mem_insert_of_mem hi))
    exact mul_le_mul (hfg a (Finset.mem_insert_self a s))
      (ih (fun i hi => hf i (Finset.mem_insert_of_mem hi))
          (fun i hi => hfg i (Finset.mem_insert_of_mem hi)))
      hps hga

/-- Probability that the final state is `1`, for a serial binary Markov chain given as a list of
links `(a0, a1)`, where `a_s` is the probability that the next state is `1` given the current
state `s`; `start` is the initial state. -/
def chainProb : List (ℝ × ℝ) → Bool → ℝ
  | [], s => if s then 1 else 0
  | (a0, a1) :: l, s =>
    (if s then a1 else a0) * chainProb l true + (1 - (if s then a1 else a0)) * chainProb l false

/-- Markov composition of two-state kernels multiplies the slopes `a1 - a0`:
`P(end = 1 | start = 1) - P(end = 1 | start = 0) = ∏ (a1 - a0)`. -/
theorem chainProb_diff (l : List (ℝ × ℝ)) :
    chainProb l true - chainProb l false = (l.map fun a => a.2 - a.1).prod := by
  induction l with
  | nil => simp [chainProb]
  | cons a l ih =>
    obtain ⟨a0, a1⟩ := a
    simp only [chainProb, ite_true, Bool.false_eq_true, ite_false, List.map_cons, List.prod_cons]
    rw [← ih]; ring

/-- The link `(K/(1+K), Kγ/(1+Kγ))` has slope `linkShift K γ`, so the serial chain built from
links `j = 0..m-1` has end-to-end shift `cascadeShift K γ` (for `0 < K_j`, `0 < γ_j` the
probabilities are valid). -/
theorem cascade_shift_markov {m : ℕ} (K γ : Fin m → ℝ) :
    chainProb (List.ofFn fun j => (K j / (1 + K j), K j * γ j / (1 + K j * γ j))) true
      - chainProb (List.ofFn fun j => (K j / (1 + K j), K j * γ j / (1 + K j * γ j))) false
      = cascadeShift K γ := by
  rw [chainProb_diff, List.map_ofFn, List.prod_ofFn]
  unfold cascadeShift linkShift
  rfl

/-- **Theorem 16.4 (Cascade ceiling and its attainment at the poised equilibria).**
For any `m`-link serial allosteric chain with positive renormalized equilibria `K_j > 0`
and coupling energies `J_j ∈ ℝ` (`γ_j = exp(J_j)`):
1. Universal cascade ceiling: `|cascadeShift K (fun j => exp (J j))| ≤ ∏_j tanh(|J_j| / 4)`;
2. Exact attainment: choosing the symmetrically poised equilibria `K*_j = exp(-J_j / 2)`
   simultaneously saturates every link, achieving `|cascadeShift K* (exp ∘ J)| = ∏_j tanh(|J_j| / 4)`. -/
theorem cascade_attenuation_bound {m : ℕ} (K J : Fin m → ℝ) (hK : ∀ j, 0 < K j) :
    |cascadeShift K (fun j => Real.exp (J j))| ≤ ∏ j : Fin m, Real.tanh (|J j| / 4) ∧
    |cascadeShift (fun j => Real.exp (-J j / 2)) (fun j => Real.exp (J j))| =
      ∏ j : Fin m, Real.tanh (|J j| / 4) := by
  constructor
  · unfold cascadeShift
    rw [Finset.abs_prod]
    refine prod_le_prod_nonneg Finset.univ (fun j _ => abs_nonneg _) (fun j _ => ?_)
    have hγ := Real.exp_pos (J j)
    have hb := (linkShift_bound_and_rigidity (hK j) hγ).1
    simpa [Real.log_exp] using hb
  · unfold cascadeShift
    rw [Finset.abs_prod]
    refine Finset.prod_congr rfl (fun j _ => ?_)
    have hγ := Real.exp_pos (J j)
    have hKopt : 0 < Real.exp (-J j / 2) := Real.exp_pos _
    by_cases hJ0 : J j = 0
    · simp [hJ0, linkShift]
    · have hγne : Real.exp (J j) ≠ 1 := by
        intro h1
        exact hJ0 (Real.exp_injective (by simpa using h1))
      have hsq : Real.sqrt (Real.exp (J j)) = Real.exp (J j / 2) := by
        refine (Real.sqrt_eq_iff_eq_sq (le_of_lt hγ) (le_of_lt (Real.exp_pos _))).mpr ?_
        rw [← Real.exp_nat_mul]; congr 1; push_cast; ring
      have hKeq : Real.exp (-J j / 2) = 1 / Real.sqrt (Real.exp (J j)) := by
        rw [hsq, one_div, ← Real.exp_neg]; congr 1; ring
      have heq := ((linkShift_bound_and_rigidity hKopt hγ).2 hγne).mpr hKeq
      simpa [Real.log_exp] using heq

lemma tanh_pos_of_pos' {u : ℝ} (hu : 0 < u) : 0 < Real.tanh u := by
  rw [Real.tanh_eq_sinh_div_cosh]
  exact div_pos (Real.sinh_pos_iff.mpr hu) (Real.cosh_pos u)

lemma strictConcaveOn_log_tanh :
    StrictConcaveOn ℝ (Set.Ioi (0 : ℝ)) (fun u => Real.log (Real.tanh u)) := by
  have hstrict : StrictConcaveOn ℝ (Set.Ioi (0 : ℝ)) (fun u => Real.log (Real.tanh u)) := by
    refine StrictAntiOn.strictConcaveOn_of_deriv (convex_Ioi 0) ?_ ?_
    · intro u hu
      have htp : 0 < Real.tanh u := tanh_pos_of_pos' hu
      have htcont : ContinuousAt Real.tanh u := by
        have hfun : (fun x => Real.sinh x / Real.cosh x) = Real.tanh := by
          ext x; exact (Real.tanh_eq_sinh_div_cosh x).symm
        rw [← hfun]
        exact Real.continuous_sinh.continuousAt.div Real.continuous_cosh.continuousAt
          (ne_of_gt (Real.cosh_pos u))
      exact ((Real.continuousAt_log (ne_of_gt htp)).comp htcont).continuousWithinAt
    · rw [interior_Ioi]
      have hderiv_eq : ∀ u ∈ Set.Ioi (0 : ℝ),
          deriv (fun x => Real.log (Real.tanh x)) u = 1 / (Real.sinh u * Real.cosh u) := by
        intro u hu
        have htp : 0 < Real.tanh u := tanh_pos_of_pos' hu
        have hsp : 0 < Real.sinh u := Real.sinh_pos_iff.mpr hu
        have hcp : 0 < Real.cosh u := Real.cosh_pos u
        have hdt : HasDerivAt Real.tanh (1 / Real.cosh u ^ 2) u := by
          have hs := Real.hasDerivAt_sinh u
          have hc := Real.hasDerivAt_cosh u
          have hq := hs.fun_div hc (ne_of_gt hcp)
          have hfun : (fun x => Real.sinh x / Real.cosh x) = Real.tanh := by
            ext x; exact (Real.tanh_eq_sinh_div_cosh x).symm
          rw [hfun] at hq
          have hval : (Real.cosh u * Real.cosh u - Real.sinh u * Real.sinh u) /
              Real.cosh u ^ 2 = 1 / Real.cosh u ^ 2 := by
            have hcs := Real.cosh_sq_sub_sinh_sq u
            field_simp [ne_of_gt hcp]; nlinarith [hcs]
          rwa [hval] at hq
        have hd := (hdt.log (ne_of_gt htp)).deriv
        rw [hd, Real.tanh_eq_sinh_div_cosh]
        field_simp [ne_of_gt hsp, ne_of_gt hcp]
      intro x hx y hy hxy
      rw [hderiv_eq x hx, hderiv_eq y hy]
      have hsx : 0 < Real.sinh x := Real.sinh_pos_iff.mpr hx
      have hcx : 0 < Real.cosh x := Real.cosh_pos x
      have hsy : 0 < Real.sinh y := Real.sinh_pos_iff.mpr hy
      have hcy : 0 < Real.cosh y := Real.cosh_pos y
      have hs_lt : Real.sinh x < Real.sinh y := Real.sinh_lt_sinh.mpr hxy
      have hc_le : Real.cosh x ≤ Real.cosh y := by
        rw [Real.cosh_le_cosh, abs_of_pos hx, abs_of_pos hy]; exact le_of_lt hxy
      have hprod_lt : Real.sinh x * Real.cosh x < Real.sinh y * Real.cosh y :=
        calc Real.sinh x * Real.cosh x
            < Real.sinh y * Real.cosh x := mul_lt_mul_of_pos_right hs_lt hcx
          _ ≤ Real.sinh y * Real.cosh y := mul_le_mul_of_nonneg_left hc_le (le_of_lt hsy)
      exact one_div_lt_one_div_of_lt (mul_pos hsx hcx) hprod_lt
  exact hstrict

lemma concaveOn_log_tanh :
    ConcaveOn ℝ (Set.Ioi (0 : ℝ)) (fun u => Real.log (Real.tanh u)) :=
  strictConcaveOn_log_tanh.concaveOn

/-- **Theorem 16.5 (Uniform Inter-Domain Coupling Budget Optimality).**
For any `m ≥ 1` serial allosteric interfaces with positive coupling strengths `u_j = |J_j|/4 > 0`
and average coupling `u_bar = (1/m) ∑_j u_j`, the product of single-link ceilings obeys
`∏_{j=1}^m tanh(u_j) ≤ (tanh(u_bar))^m`.
(Uniqueness of the equality case is `cascade_uniform_budget_unique`.) -/
theorem cascade_uniform_budget_opt {m : ℕ} (hm : 0 < m) (u : Fin m → ℝ) (hu : ∀ j, 0 < u j) :
    ∏ j : Fin m, Real.tanh (u j) ≤
      (Real.tanh ((∑ j : Fin m, u j) / (m : ℝ))) ^ m := by
  have hmR : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hw_nonneg : ∀ j ∈ (Finset.univ : Finset (Fin m)), (0 : ℝ) ≤ 1 / (m : ℝ) :=
    fun _ _ => div_nonneg zero_le_one (le_of_lt hmR)
  have hw_sum : ∑ _j : Fin m, (1 / (m : ℝ)) = 1 := by
    simp [Finset.sum_const, nsmul_eq_mul, ne_of_gt hmR]
  have hmem : ∀ j ∈ (Finset.univ : Finset (Fin m)), u j ∈ Set.Ioi (0 : ℝ) :=
    fun j _ => hu j
  have hjensen := concaveOn_log_tanh.le_map_sum hw_nonneg hw_sum hmem
  simp only [smul_eq_mul] at hjensen
  have havg : ∑ j : Fin m, (1 / (m : ℝ)) * u j = (∑ j : Fin m, u j) / (m : ℝ) := by
    rw [← Finset.mul_sum]; ring
  rw [havg] at hjensen
  have hlog_sum :
      ∑ j : Fin m, Real.log (Real.tanh (u j)) ≤
        (m : ℝ) * Real.log (Real.tanh ((∑ j : Fin m, u j) / (m : ℝ))) := by
    have hmul : ∑ j : Fin m, (1 / (m : ℝ)) * Real.log (Real.tanh (u j)) =
        (∑ j : Fin m, Real.log (Real.tanh (u j))) / (m : ℝ) := by
      rw [← Finset.mul_sum]; ring
    rw [hmul] at hjensen
    have := (div_le_iff₀ hmR).mp hjensen
    linarith
  have havg_pos : 0 < (∑ j : Fin m, u j) / (m : ℝ) :=
    div_pos (Finset.sum_pos (fun j _ => hu j) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hm⟩⟩)) hmR
  have ht_pos : ∀ j : Fin m, 0 < Real.tanh (u j) := fun j => tanh_pos_of_pos' (hu j)
  have ht_avg_pos : 0 < Real.tanh ((∑ j : Fin m, u j) / (m : ℝ)) := tanh_pos_of_pos' havg_pos
  have hexp := Real.exp_le_exp.mpr hlog_sum
  have hlhs : Real.exp (∑ j : Fin m, Real.log (Real.tanh (u j))) =
      ∏ j : Fin m, Real.tanh (u j) := by
    rw [Real.exp_sum]
    exact Finset.prod_congr rfl (fun j _ => Real.exp_log (ht_pos j))
  have hrhs : Real.exp ((m : ℝ) * Real.log (Real.tanh ((∑ j : Fin m, u j) / (m : ℝ)))) =
      (Real.tanh ((∑ j : Fin m, u j) / (m : ℝ))) ^ m := by
    rw [Real.exp_nat_mul, Real.exp_log ht_avg_pos]
  linarith [hexp, hlhs, hrhs]

/-- Equality case of `cascade_uniform_budget_opt`: with all `u_j > 0`, the product equals
`tanh(ū)^m` exactly when all `u_j` coincide. So, among allocations with a given sum, the uniform
allocation is the unique maximizer of the product bound. -/
theorem cascade_uniform_budget_unique {m : ℕ} (hm : 0 < m) (u : Fin m → ℝ) (hu : ∀ j, 0 < u j) :
    ∏ j : Fin m, Real.tanh (u j) = (Real.tanh ((∑ j : Fin m, u j) / (m : ℝ))) ^ m
      ↔ ∀ j k : Fin m, u j = u k := by
  have hmR : (0 : ℝ) < (m : ℝ) := by exact_mod_cast hm
  have hw : ∀ j ∈ (Finset.univ : Finset (Fin m)), (0 : ℝ) < 1 / (m : ℝ) := fun _ _ => by positivity
  have hw_sum : ∑ _j : Fin m, (1 / (m : ℝ)) = 1 := by
    simp [Finset.sum_const, nsmul_eq_mul, ne_of_gt hmR]
  have hmem : ∀ j ∈ (Finset.univ : Finset (Fin m)), u j ∈ Set.Ioi (0 : ℝ) := fun j _ => hu j
  have hiff := strictConcaveOn_log_tanh.map_sum_eq_iff_of_pos hw hw_sum hmem
  simp only [smul_eq_mul] at hiff
  have havg : ∑ j : Fin m, (1 / (m : ℝ)) * u j = (∑ j : Fin m, u j) / (m : ℝ) := by
    rw [← Finset.mul_sum]; ring
  have hmul : ∑ j : Fin m, (1 / (m : ℝ)) * Real.log (Real.tanh (u j)) =
      (∑ j : Fin m, Real.log (Real.tanh (u j))) / (m : ℝ) := by
    rw [← Finset.mul_sum]; ring
  rw [havg, hmul] at hiff
  have havg_pos : 0 < (∑ j : Fin m, u j) / (m : ℝ) :=
    div_pos (Finset.sum_pos (fun j _ => hu j) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hm⟩⟩)) hmR
  have ht_pos : ∀ j : Fin m, 0 < Real.tanh (u j) := fun j => tanh_pos_of_pos' (hu j)
  have ht_avg_pos : 0 < Real.tanh ((∑ j : Fin m, u j) / (m : ℝ)) := tanh_pos_of_pos' havg_pos
  have hprod_pos : 0 < ∏ j : Fin m, Real.tanh (u j) := Finset.prod_pos fun j _ => ht_pos j
  have hlog : Real.log (∏ j : Fin m, Real.tanh (u j)) = ∑ j : Fin m, Real.log (Real.tanh (u j)) :=
    Real.log_prod (fun j _ => ne_of_gt (ht_pos j))
  have key : ∏ j : Fin m, Real.tanh (u j) = (Real.tanh ((∑ j : Fin m, u j) / (m : ℝ))) ^ m
      ↔ Real.log (Real.tanh ((∑ j : Fin m, u j) / (m : ℝ)))
        = (∑ j : Fin m, Real.log (Real.tanh (u j))) / (m : ℝ) := by
    constructor
    · intro h
      have := congrArg Real.log h
      rw [hlog, Real.log_pow] at this
      field_simp; linarith
    · intro h
      have h2 : ∑ j : Fin m, Real.log (Real.tanh (u j))
          = (m : ℝ) * Real.log (Real.tanh ((∑ j : Fin m, u j) / (m : ℝ))) := by
        rw [h]; field_simp
      apply Real.log_injOn_pos (Set.mem_Ioi.mpr hprod_pos)
        (Set.mem_Ioi.mpr (pow_pos ht_avg_pos m))
      rw [hlog, h2, Real.log_pow]
  rw [key, hiff]
  constructor
  · intro h j k; exact h (Finset.mem_univ j) (Finset.mem_univ k)
  · intro h j _ k _; exact h j k

end Formal.Biophysics.Allostery
