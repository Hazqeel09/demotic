import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
# Proper scoring rules, Brier calibration decomposition, log-loss clipping, ECE sandwiches

Calibration and proper-scoring theorems (eight Lean theorems, grouped by topic):
1. `brier_calib_refine`, `brier_calib_strict`, `brier_strict_prop`: Murphy/Sanders Brier calibration–refinement decomposition across
   finite bins: `∑ w_b (q_b (1 - p_b)^2 + (1 - q_b) p_b^2) = ∑ w_b q_b (1 - q_b) + ∑ w_b (q_b - p_b)^2`,
   a strictly larger loss than the refinement term whenever some positive-weight bin has `p_b ≠ q_b` (`brier_calib_strict`).
2. `log_loss_strict_prop`: Binary log-loss strict propriety via the Gibbs inequality:
   `-(q ln p + (1 - q) ln(1 - p)) ≥ -(q ln q + (1 - q) ln(1 - q))`, with equality iff `p = q`.
3. `eps_clip_regret_ceil`: Clipping predicted probabilities to `[ε, 1 - ε]` (`0 < ε < 1 / 2`)
   caps worst-case single-sample log-loss at `ln(1 / ε)` while incurring Bayes regret
   `-ln(1 - ε) ≤ ε / (1 - ε)` on true certainty events.
4. `ece_brier_sandwich`, `ece_brier_sandwich_rates`: For bin weights `w_b ≥ 0` (`∑ w_b = 1`) and bin calibration errors
   `e_b = |q_b - p_b| ∈ [0, 1]`, `ECE = ∑ w_b e_b` and `Cal_2 = ∑ w_b e_b^2` satisfy
   `ECE^2 ≤ Cal_2 ≤ ECE`.
5. `temp_scale_rank_invar`: Positive temperature scaling `z ↦ z / T` (`T > 0`) preserves strict
   ranking `z₁ < z₂ ↔ z₁ / T < z₂ / T` and scales margin by `1 / T`.
-/

namespace Formal.Stats.ProperScoring

open scoped BigOperators

/-- **Theorem 1 (Exact Murphy–Sanders Brier Calibration–Refinement Decomposition).**
For `B` calibration bins with weights `w_b ≥ 0`, true event rates `q_b`, and predicted
probabilities `p_b`:
`∑ b, w b * (q b * (1 - p b)^2 + (1 - q b) * (p b)^2) =
  (∑ b, w b * (q b * (1 - q b))) + ∑ b, w b * (q b - p b)^2`. -/
theorem brier_calib_refine {B : ℕ} (w q p : Fin B → ℝ) (hw : ∀ b : Fin B, 0 ≤ w b) :
    (∑ b : Fin B, w b * (q b * (1 - p b) ^ 2 + (1 - q b) * (p b) ^ 2)) =
      (∑ b : Fin B, w b * (q b * (1 - q b))) + ∑ b : Fin B, w b * (q b - p b) ^ 2 ∧
    (∑ b : Fin B, w b * (q b * (1 - q b))) ≤
      ∑ b : Fin B, w b * (q b * (1 - p b) ^ 2 + (1 - q b) * (p b) ^ 2) := by
  have hpt : ∀ b : Fin B,
      w b * (q b * (1 - p b) ^ 2 + (1 - q b) * (p b) ^ 2) =
        w b * (q b * (1 - q b)) + w b * (q b - p b) ^ 2 := by
    intro b; ring
  have hid : (∑ b : Fin B, w b * (q b * (1 - p b) ^ 2 + (1 - q b) * (p b) ^ 2)) =
      (∑ b : Fin B, w b * (q b * (1 - q b))) + ∑ b : Fin B, w b * (q b - p b) ^ 2 := by
    simp_rw [hpt, Finset.sum_add_distrib]
  have hcal_nn : 0 ≤ ∑ b : Fin B, w b * (q b - p b) ^ 2 :=
    Finset.sum_nonneg fun b _ => mul_nonneg (hw b) (sq_nonneg _)
  exact ⟨hid, by linarith⟩

/-- **Theorem 2 (Binary Log-Loss Strict Propriety — Gibbs Inequality).**
For true probability `q ∈ (0, 1)` and predicted probability `p ∈ (0, 1)`, expected binary
cross-entropy `H(q, p) = -(q ln p + (1 - q) ln(1 - p))` satisfies:
(a) `H(q, q) ≤ H(q, p)`;
(b) `H(q, p) = H(q, q) ↔ p = q`. -/
theorem log_loss_strict_prop {q p : ℝ}
    (hq0 : 0 < q) (hq1 : q < 1) (hp0 : 0 < p) (hp1 : p < 1) :
    let H : ℝ → ℝ := fun t => -(q * Real.log t + (1 - q) * Real.log (1 - t))
    H q ≤ H p ∧ (H p = H q ↔ p = q) := by
  intro H
  have h1q : 0 < 1 - q := by linarith
  have h1p : 0 < 1 - p := by linarith
  have hkl_eq : H p - H q = -(q * Real.log (p / q) + (1 - q) * Real.log ((1 - p) / (1 - q))) := by
    dsimp [H]
    rw [Real.log_div (ne_of_gt hp0) (ne_of_gt hq0), Real.log_div (ne_of_gt h1p) (ne_of_gt h1q)]
    ring
  have h1 : Real.log (p / q) ≤ p / q - 1 := Real.log_le_sub_one_of_pos (div_pos hp0 hq0)
  have h2 : Real.log ((1 - p) / (1 - q)) ≤ (1 - p) / (1 - q) - 1 :=
    Real.log_le_sub_one_of_pos (div_pos h1p h1q)
  have hsum_le : q * Real.log (p / q) + (1 - q) * Real.log ((1 - p) / (1 - q)) ≤ 0 := by
    have hm1 := mul_le_mul_of_nonneg_left h1 (le_of_lt hq0)
    have hm2 := mul_le_mul_of_nonneg_left h2 (le_of_lt h1q)
    have hq_cancel : q * (p / q - 1) = p - q := by field_simp [ne_of_gt hq0]
    have h1q_cancel : (1 - q) * ((1 - p) / (1 - q) - 1) = q - p := by
      field_simp [ne_of_gt h1q]; ring
    linarith
  have hge : H q ≤ H p := by linarith
  refine ⟨hge, ?_⟩
  constructor
  · intro heq
    by_contra hne
    have hne1 : p / q ≠ 1 := by
      intro hdiv
      have : p = q := by rwa [div_eq_one_iff_eq (ne_of_gt hq0)] at hdiv
      exact hne this
    have h1s : Real.log (p / q) < p / q - 1 := Real.log_lt_sub_one_of_pos (div_pos hp0 hq0) hne1
    have hm1 : q * Real.log (p / q) < q * (p / q - 1) := mul_lt_mul_of_pos_left h1s hq0
    have hm2 := mul_le_mul_of_nonneg_left h2 (le_of_lt h1q)
    have hq_cancel : q * (p / q - 1) = p - q := by field_simp [ne_of_gt hq0]
    have h1q_cancel : (1 - q) * ((1 - p) / (1 - q) - 1) = q - p := by
      field_simp [ne_of_gt h1q]; ring
    linarith
  · intro hpq; rw [hpq]

/-- **Theorem 3 (Epsilon-Clipping Worst-Case Log-Loss Cap and Certainty-Event Regret).**
Clipping predicted probabilities to `[ε, 1 - ε]` (`0 < ε < 1 / 2`) ensures:
(a) For any clipped `p ∈ [ε, 1 - ε]`, `-ln p ≤ ln(1 / ε)` and `-ln(1 - p) ≤ ln(1 / ε)`;
(b) On a true certainty event (`p = 1 - ε`), clipping regret obeys `-ln(1 - ε) ≤ ε / (1 - ε)`. -/
theorem eps_clip_regret_ceil {ε p : ℝ}
    (hε0 : 0 < ε) (hε1 : ε < 1 / 2) (hp1 : ε ≤ p) (hp2 : p ≤ 1 - ε) :
    -Real.log p ≤ Real.log (1 / ε) ∧
      -Real.log (1 - p) ≤ Real.log (1 / ε) ∧
      -Real.log (1 - ε) ≤ ε / (1 - ε) := by
  have h1mε : 0 < 1 - ε := by linarith
  have hp_pos : 0 < p := by linarith
  have h1mp_pos : 0 < 1 - p := by linarith
  have hinv : Real.log (1 / ε) = -Real.log ε := by rw [one_div, Real.log_inv]
  refine ⟨?_, ?_, ?_⟩
  · rw [hinv]; linarith [Real.log_le_log hε0 hp1]
  · rw [hinv]; linarith [Real.log_le_log hε0 (by linarith : ε ≤ 1 - p)]
  · have h := Real.log_le_sub_one_of_pos (div_pos (by norm_num : (0 : ℝ) < 1) h1mε)
    rw [one_div, Real.log_inv] at h
    have hrhs : (1 - ε)⁻¹ - 1 = ε / (1 - ε) := by field_simp [ne_of_gt h1mε]; ring
    linarith

/-- **Theorem 4 (Expected Calibration Error vs. Squared Brier Calibration Sandwich).**
For bin weights `w b ≥ 0` summing to `1` and errors `e b ∈ [0, 1]`,
`ECE = ∑ w b * e b` and `Cal₂ = ∑ w b * (e b)^2` satisfy `ECE^2 ≤ Cal₂ ≤ ECE`. -/
theorem ece_brier_sandwich {B : ℕ} (w e : Fin B → ℝ)
    (hw : ∀ b : Fin B, 0 ≤ w b) (hsum : ∑ b : Fin B, w b = 1)
    (he0 : ∀ b : Fin B, 0 ≤ e b) (he1 : ∀ b : Fin B, e b ≤ 1) :
    let ece : ℝ := ∑ b : Fin B, w b * e b
    let cal2 : ℝ := ∑ b : Fin B, w b * (e b) ^ 2
    ece ^ 2 ≤ cal2 ∧ cal2 ≤ ece := by
  intro ece cal2
  refine ⟨?_, ?_⟩
  · have hvar : 0 ≤ ∑ b : Fin B, w b * (e b - ece) ^ 2 :=
      Finset.sum_nonneg fun b _ => mul_nonneg (hw b) (sq_nonneg _)
    have hexp : ∑ b : Fin B, w b * (e b - ece) ^ 2 = cal2 - ece ^ 2 := by
      have h1 : ∀ b : Fin B,
          w b * (e b - ece) ^ 2 = w b * (e b) ^ 2 - 2 * ece * (w b * e b) + ece ^ 2 * w b := by
        intro b; ring
      simp_rw [h1, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      change cal2 - 2 * ece * ece + ece ^ 2 * (∑ b : Fin B, w b) = cal2 - ece ^ 2
      rw [hsum]; ring
    linarith
  · dsimp [cal2, ece]
    refine Finset.sum_le_sum fun b _ => ?_
    have hsq : (e b) ^ 2 ≤ e b := by nlinarith [he0 b, he1 b]
    exact mul_le_mul_of_nonneg_left hsq (hw b)

/-- **Theorem 5 (Temperature Scaling Strict Rank Invariance and Margin Scaling).**
For any positive temperature `T > 0` and logits `z₁, z₂ : ℝ`:
`z₁ < z₂ ↔ z₁ / T < z₂ / T`, and `(z₂ / T) - (z₁ / T) = (z₂ - z₁) / T`. -/
theorem temp_scale_rank_invar {T z₁ z₂ : ℝ} (hT : 0 < T) :
    (z₁ < z₂ ↔ z₁ / T < z₂ / T) ∧ z₂ / T - z₁ / T = (z₂ - z₁) / T := by
  refine ⟨?_, (sub_div z₂ z₁ T).symm⟩
  exact (div_lt_div_iff_of_pos_right hT).symm


/-- **Strict propriety of the Brier score (binary).** For true probability `q ∈ [0,1]` and report
`p`, the expected Brier loss is `q (1-p)² + (1-q) p² = q (1-q) + (q - p)²`; it is minimised exactly
at `p = q` (Brier 1950; Gneiting–Raftery 2007, §3). -/
theorem brier_strict_prop (q p : ℝ) :
    q * (1 - p) ^ 2 + (1 - q) * p ^ 2 = q * (1 - q) + (q - p) ^ 2 ∧
      (q * (1 - p) ^ 2 + (1 - q) * p ^ 2 = q * (1 - q) ↔ p = q) := by
  have h : q * (1 - p) ^ 2 + (1 - q) * p ^ 2 = q * (1 - q) + (q - p) ^ 2 := by ring
  refine ⟨h, ?_⟩
  rw [h]
  constructor
  · intro h2
    have : (q - p) ^ 2 = 0 := by linarith
    have := pow_eq_zero_iff (two_ne_zero) |>.mp this
    linarith
  · intro h2; rw [h2]; ring

/-- Strict form of the calibration–refinement decomposition: if some bin with positive weight has
`p b ≠ q b`, the binned Brier loss is strictly larger than the refinement term. -/
theorem brier_calib_strict {B : ℕ} (w q p : Fin B → ℝ) (hw : ∀ b : Fin B, 0 ≤ w b)
    (hbad : ∃ b : Fin B, 0 < w b ∧ p b ≠ q b) :
    (∑ b : Fin B, w b * (q b * (1 - q b))) <
      ∑ b : Fin B, w b * (q b * (1 - p b) ^ 2 + (1 - q b) * (p b) ^ 2) := by
  obtain ⟨hid, -⟩ := brier_calib_refine w q p hw
  rw [hid]
  obtain ⟨b0, hb0, hne⟩ := hbad
  have hpos : 0 < w b0 * (q b0 - p b0) ^ 2 :=
    mul_pos hb0 (by have := sub_ne_zero.mpr (Ne.symm hne); positivity)
  have hle : w b0 * (q b0 - p b0) ^ 2 ≤ ∑ b : Fin B, w b * (q b - p b) ^ 2 :=
    Finset.single_le_sum (f := fun b => w b * (q b - p b) ^ 2)
      (fun b _ => mul_nonneg (hw b) (sq_nonneg _)) (Finset.mem_univ b0)
  linarith

/-- The ECE sandwich with the bin errors `e b = |q b - p b|` for bin rates `q b` and predicted
probabilities `p b` in `[0, 1]`: `ECE² ≤ Cal₂ ≤ ECE`, with `Cal₂ = ∑ w b (q b - p b)²` the
calibration (reliability) term of `brier_calib_refine`. Equality cases are not claimed. -/
theorem ece_brier_sandwich_rates {B : ℕ} (w q p : Fin B → ℝ)
    (hw : ∀ b : Fin B, 0 ≤ w b) (hsum : ∑ b : Fin B, w b = 1)
    (hq0 : ∀ b, 0 ≤ q b) (hq1 : ∀ b, q b ≤ 1) (hp0 : ∀ b, 0 ≤ p b) (hp1 : ∀ b, p b ≤ 1) :
    (∑ b : Fin B, w b * |q b - p b|) ^ 2 ≤ ∑ b : Fin B, w b * (q b - p b) ^ 2 ∧
      ∑ b : Fin B, w b * (q b - p b) ^ 2 ≤ ∑ b : Fin B, w b * |q b - p b| := by
  have h := ece_brier_sandwich w (fun b => |q b - p b|) hw hsum (fun b => abs_nonneg _)
    (fun b => abs_le.mpr ⟨by linarith [hq0 b, hq1 b, hp0 b, hp1 b],
      by linarith [hq0 b, hq1 b, hp0 b, hp1 b]⟩)
  simpa only [sq_abs] using h

end Formal.Stats.ProperScoring
