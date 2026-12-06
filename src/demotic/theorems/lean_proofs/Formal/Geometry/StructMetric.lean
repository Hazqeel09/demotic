import Mathlib

/-!
# Structural-metric scores of a fixed deviation profile, and superposition conflict

Scope. TM-score (Zhang-Skolnick 2004) and GDT (Zemla 2003) are defined as a maximum over
superpositions of a per-residue score, normalised by the target length, with `d₀ = d₀(L)` a fixed
function of `L` for TM-score. This module does NOT formalize those full definitions.
Sections 1-4 are statements about the score of a *given* non-negative deviation profile
`d : ι → ℝ` (the per-residue distances under one fixed superposition) with a free scale `d₀ > 0`,
over the aligned residue set `s` (so `|s|` is also the normalisation length). GDT-TS here is the
single-superposition variant with cutoffs 1, 2, 4, 8. Section 5 adds superposition-optimised
versions `tmOpt`, `gdtOpt` (supremum over an arbitrary family of superpositions) and proves a
conflict example for 1D translations only.
-/

open scoped BigOperators
open Finset

namespace Formal.Geometry.StructMetric

/-- TM-score for non-negative residue deviations `d : ι → ℝ` and scale `d₀ > 0`. -/
noncomputable def tmScore {ι : Type*} (s : Finset ι) (d : ι → ℝ) (d₀ : ℝ) : ℝ :=
  (∑ i ∈ s, (1 + (d i / d₀) ^ 2)⁻¹) / (s.card : ℝ)

/-- Mean-square deviation (`RMSD²`) over a nonempty finite index set. -/
noncomputable def msd {ι : Type*} (s : Finset ι) (d : ι → ℝ) : ℝ :=
  (∑ i ∈ s, (d i) ^ 2) / (s.card : ℝ)

/-- Cutoff fraction `f_{≤ t} = |{i ∈ s : d i ≤ t}| / |s|`. -/
noncomputable def cutoffFrac {ι : Type*} (s : Finset ι) (d : ι → ℝ) (t : ℝ) : ℝ :=
  ((s.filter (fun i => d i ≤ t)).card : ℝ) / (s.card : ℝ)

/-- Four-threshold GDT-TS score at cutoffs `1, 2, 4, 8`. -/
noncomputable def gdtTS {ι : Type*} (s : Finset ι) (d : ι → ℝ) : ℝ :=
  (cutoffFrac s d 1 + cutoffFrac s d 2 + cutoffFrac s d 4 + cutoffFrac s d 8) / 4

/-- **Theorem 1 (Four-threshold layer-cake sandwich for the TM-score of a fixed profile).**
Partitioning non-negative deviations `d` across the four standard nested distance bands
`[0, 1]`, `(1, 2]`, `(2, 4]`, `(4, 8]`, `(8, ∞)` yields the distribution-free
multi-threshold sandwich bounding `TM(d, d₀)` solely in terms of `(f₁, f₂, f₄, f₈)`:
`f₁ w(1) + (f₂ - f₁) w(2) + (f₄ - f₂) w(4) + (f₈ - f₄) w(8) ≤ TM(d, d₀)` and
`TM(d, d₀) ≤ f₁ + (f₂ - f₁) w(1) + (f₄ - f₂) w(2) + (f₈ - f₄) w(4) + (1 - f₈) w(8)`
where `w(t) = (1 + (t / d₀)²)⁻¹`. -/
theorem gdt_ts_tm_bridge_bounds {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (d : ι → ℝ) (hd : ∀ i ∈ s, 0 ≤ d i) {d₀ : ℝ} (hd₀ : 0 < d₀) :
    let w : ℝ → ℝ := fun t => (1 + (t / d₀) ^ 2)⁻¹
    let f1 := cutoffFrac s d 1
    let f2 := cutoffFrac s d 2
    let f4 := cutoffFrac s d 4
    let f8 := cutoffFrac s d 8
    f1 * w 1 + (f2 - f1) * w 2 + (f4 - f2) * w 4 + (f8 - f4) * w 8 ≤ tmScore s d d₀ ∧
      tmScore s d d₀ ≤
        f1 + (f2 - f1) * w 1 + (f4 - f2) * w 2 + (f8 - f4) * w 4 + (1 - f8) * w 8 := by
  classical
  intro w f1 f2 f4 f8
  have hcard : (0 : ℝ) < (s.card : ℝ) := Nat.cast_pos.mpr hs.card_pos
  have hw_anti : ∀ a b : ℝ, 0 ≤ a → a ≤ b → w b ≤ w a := by
    intro a b ha hab
    dsimp [w]
    have hsq : (a / d₀) ^ 2 ≤ (b / d₀) ^ 2 :=
      sq_le_sq' (by nlinarith [div_nonneg ha (le_of_lt hd₀), div_nonneg (le_trans ha hab) (le_of_lt hd₀)])
        (div_le_div_of_nonneg_right hab (le_of_lt hd₀))
    exact inv_anti₀ (by positivity) (by linarith)
  have hw_le_one : ∀ x : ℝ, w x ≤ 1 := fun x => by
    dsimp [w]
    exact inv_le_one_of_one_le₀ (by nlinarith [sq_nonneg (x / d₀)])
  have hw_nn : ∀ x : ℝ, 0 ≤ w x := fun x => by
    dsimp [w]; positivity
  -- Indicator function for each residue i
  let g : ι → ℝ := fun i => w (d i)
  let b1 : ι → ℝ := fun i => if d i ≤ 1 then 1 else 0
  let b2 : ι → ℝ := fun i => if d i ≤ 2 then 1 else 0
  let b4 : ι → ℝ := fun i => if d i ≤ 4 then 1 else 0
  let b8 : ι → ℝ := fun i => if d i ≤ 8 then 1 else 0
  have hcut_sum : ∀ (t : ℝ), cutoffFrac s d t =
      (∑ i ∈ s, (if d i ≤ t then (1 : ℝ) else 0)) / (s.card : ℝ) := by
    intro t
    unfold cutoffFrac
    rw [← Finset.sum_boole]
  -- Pointwise lower and upper inequalities for every i ∈ s
  have hpt : ∀ i ∈ s,
      b1 i * w 1 + (b2 i - b1 i) * w 2 + (b4 i - b2 i) * w 4 + (b8 i - b4 i) * w 8 ≤ g i ∧
      g i ≤ b1 i + (b2 i - b1 i) * w 1 + (b4 i - b2 i) * w 2 + (b8 i - b4 i) * w 4 +
        (1 - b8 i) * w 8 := by
    intro i hi
    have hdi : 0 ≤ d i := hd i hi
    by_cases h1 : d i ≤ 1
    · have h2 : d i ≤ 2 := by linarith
      have h4 : d i ≤ 4 := by linarith
      have h8 : d i ≤ 8 := by linarith
      simp only [b1, b2, b4, b8, h1, h2, h4, h8, ↓reduceIte, sub_self, zero_mul, add_zero,
        one_mul]
      exact ⟨hw_anti (d i) 1 hdi h1, hw_le_one (d i)⟩
    · by_cases h2 : d i ≤ 2
      · have h4 : d i ≤ 4 := by linarith
        have h8 : d i ≤ 8 := by linarith
        simp only [b1, b2, b4, b8, h1, h2, h4, h8, ↓reduceIte, sub_zero, sub_self, zero_mul,
          add_zero, zero_add, one_mul]
        exact ⟨hw_anti (d i) 2 hdi h2, hw_anti 1 (d i) (by norm_num) (le_of_not_ge h1)⟩
      · by_cases h4 : d i ≤ 4
        · have h8 : d i ≤ 8 := by linarith
          simp only [b1, b2, b4, b8, h1, h2, h4, h8, ↓reduceIte, sub_zero, sub_self, zero_mul,
            add_zero, zero_add, one_mul]
          exact ⟨hw_anti (d i) 4 hdi h4, hw_anti 2 (d i) (by norm_num) (le_of_not_ge h2)⟩
        · by_cases h8 : d i ≤ 8
          · simp only [b1, b2, b4, b8, h1, h2, h4, h8, ↓reduceIte, sub_zero, sub_self, zero_mul,
              add_zero, zero_add, one_mul]
            exact ⟨hw_anti (d i) 8 hdi h8, hw_anti 4 (d i) (by norm_num) (le_of_not_ge h4)⟩
          · simp only [b1, b2, b4, b8, h1, h2, h4, h8, ↓reduceIte, sub_zero, sub_self, zero_mul,
              add_zero, zero_add, one_mul]
            exact ⟨hw_nn (d i), hw_anti 8 (d i) (by norm_num) (le_of_not_ge h8)⟩
  have hsum_lo := Finset.sum_le_sum fun i hi => (hpt i hi).1
  have hsum_hi := Finset.sum_le_sum fun i hi => (hpt i hi).2
  have hdiv_lo := div_le_div_of_nonneg_right hsum_lo (le_of_lt hcard)
  have hdiv_hi := div_le_div_of_nonneg_right hsum_hi (le_of_lt hcard)
  have htm_eq : tmScore s d d₀ = (∑ i ∈ s, g i) / (s.card : ℝ) := rfl
  have hf1 : f1 = (∑ i ∈ s, b1 i) / (s.card : ℝ) := hcut_sum 1
  have hf2 : f2 = (∑ i ∈ s, b2 i) / (s.card : ℝ) := hcut_sum 2
  have hf4 : f4 = (∑ i ∈ s, b4 i) / (s.card : ℝ) := hcut_sum 4
  have hf8 : f8 = (∑ i ∈ s, b8 i) / (s.card : ℝ) := hcut_sum 8
  have hL_eq : (∑ i ∈ s, (b1 i * w 1 + (b2 i - b1 i) * w 2 + (b4 i - b2 i) * w 4 +
      (b8 i - b4 i) * w 8)) / (s.card : ℝ) =
      f1 * w 1 + (f2 - f1) * w 2 + (f4 - f2) * w 4 + (f8 - f4) * w 8 := by
    simp only [Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, hf1, hf2, hf4,
      hf8]
    field_simp [ne_of_gt hcard]
  have hR_eq : (∑ i ∈ s, (b1 i + (b2 i - b1 i) * w 1 + (b4 i - b2 i) * w 2 +
      (b8 i - b4 i) * w 4 + (1 - b8 i) * w 8)) / (s.card : ℝ) =
      f1 + (f2 - f1) * w 1 + (f4 - f2) * w 2 + (f8 - f4) * w 4 + (1 - f8) * w 8 := by
    simp only [Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_const,
      nsmul_eq_mul, mul_one, hf1, hf2, hf4, hf8]
    field_simp [ne_of_gt hcard]
  rw [htm_eq]
  exact ⟨by linarith, by linarith⟩

/-- **Theorem 2 (Single-cutoff sandwich for the TM-score of a fixed profile).**
For any non-negative deviations `d`, scale `d₀ > 0`, and threshold `t > 0`:
`f_{≤ t} / (1 + (t / d₀)²) ≤ TM(d, d₀) ≤ f_{≤ t} + (1 - f_{≤ t}) / (1 + (t / d₀)²)`. -/
theorem tm_cutoff_upper_bound {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (d : ι → ℝ) (hd : ∀ i ∈ s, 0 ≤ d i) {d₀ t : ℝ} (hd₀ : 0 < d₀) (ht : 0 ≤ t) :
    cutoffFrac s d t / (1 + (t / d₀) ^ 2) ≤ tmScore s d d₀ ∧
      tmScore s d d₀ ≤ cutoffFrac s d t + (1 - cutoffFrac s d t) / (1 + (t / d₀) ^ 2) := by
  classical
  have hcard : (0 : ℝ) < (s.card : ℝ) := Nat.cast_pos.mpr hs.card_pos
  have hden_t : 0 < 1 + (t / d₀) ^ 2 := by positivity
  let sIn := s.filter (fun i => d i ≤ t)
  let sOut := s.filter (fun i => ¬ d i ≤ t)
  have hsplit : ∑ i ∈ s, (1 + (d i / d₀) ^ 2)⁻¹ =
      (∑ i ∈ sIn, (1 + (d i / d₀) ^ 2)⁻¹) + (∑ i ∈ sOut, (1 + (d i / d₀) ^ 2)⁻¹) := by
    simpa [sIn, sOut] using (Finset.sum_filter_add_sum_filter_not s (fun i => d i ≤ t)
      (fun i => (1 + (d i / d₀) ^ 2)⁻¹)).symm
  have hcard_split : (s.card : ℝ) = (sIn.card : ℝ) + (sOut.card : ℝ) := by
    have h := Finset.sum_filter_add_sum_filter_not s (fun i => d i ≤ t) (fun _ => (1 : ℝ))
    simp only [Finset.sum_const, nsmul_eq_mul, mul_one] at h
    exact h.symm
  have hin_lo : (sIn.card : ℝ) * (1 + (t / d₀) ^ 2)⁻¹ ≤ ∑ i ∈ sIn, (1 + (d i / d₀) ^ 2)⁻¹ := by
    calc
      (sIn.card : ℝ) * (1 + (t / d₀) ^ 2)⁻¹
          = ∑ _i ∈ sIn, (1 + (t / d₀) ^ 2)⁻¹ := by simp
      _ ≤ ∑ i ∈ sIn, (1 + (d i / d₀) ^ 2)⁻¹ := by
          refine Finset.sum_le_sum fun i hi => ?_
          have his : i ∈ s := (Finset.mem_filter.mp hi).1
          have hle : d i ≤ t := (Finset.mem_filter.mp hi).2
          have hdi : 0 ≤ d i := hd i his
          have hsq : (d i / d₀) ^ 2 ≤ (t / d₀) ^ 2 :=
            sq_le_sq' (by nlinarith [div_nonneg hdi (le_of_lt hd₀), div_nonneg ht (le_of_lt hd₀)])
              (div_le_div_of_nonneg_right hle (le_of_lt hd₀))
          exact inv_anti₀ (by positivity) (by linarith)
  have hin_hi : ∑ i ∈ sIn, (1 + (d i / d₀) ^ 2)⁻¹ ≤ (sIn.card : ℝ) := by
    calc
      ∑ i ∈ sIn, (1 + (d i / d₀) ^ 2)⁻¹
          ≤ ∑ _i ∈ sIn, (1 : ℝ) := by
              refine Finset.sum_le_sum fun i _ => ?_
              have hge : 1 ≤ 1 + (d i / d₀) ^ 2 := by nlinarith [sq_nonneg (d i / d₀)]
              exact inv_le_one_of_one_le₀ hge
      _ = (sIn.card : ℝ) := by simp
  have hout_lo : 0 ≤ ∑ i ∈ sOut, (1 + (d i / d₀) ^ 2)⁻¹ :=
    Finset.sum_nonneg fun i _ => inv_nonneg.mpr (by positivity)
  have hout_hi : ∑ i ∈ sOut, (1 + (d i / d₀) ^ 2)⁻¹ ≤ (sOut.card : ℝ) * (1 + (t / d₀) ^ 2)⁻¹ := by
    calc
      ∑ i ∈ sOut, (1 + (d i / d₀) ^ 2)⁻¹
          ≤ ∑ _i ∈ sOut, (1 + (t / d₀) ^ 2)⁻¹ := by
              refine Finset.sum_le_sum fun i hi => ?_
              have hgt : t < d i := lt_of_not_ge (Finset.mem_filter.mp hi).2
              have hdi : 0 ≤ d i := le_trans ht (le_of_lt hgt)
              have hsq : (t / d₀) ^ 2 ≤ (d i / d₀) ^ 2 :=
                sq_le_sq' (by nlinarith [div_nonneg ht (le_of_lt hd₀), div_nonneg hdi (le_of_lt hd₀)])
                  (div_le_div_of_nonneg_right (le_of_lt hgt) (le_of_lt hd₀))
              exact inv_anti₀ hden_t (by linarith)
      _ = (sOut.card : ℝ) * (1 + (t / d₀) ^ 2)⁻¹ := by simp
  have h1m : 1 - cutoffFrac s d t = (sOut.card : ℝ) / (s.card : ℝ) := by
    unfold cutoffFrac
    have : (sOut.card : ℝ) = (s.card : ℝ) - (sIn.card : ℝ) := by linarith
    rw [this, sub_div, div_self (ne_of_gt hcard)]
  constructor
  · unfold tmScore cutoffFrac
    rw [hsplit]
    have hnum : (sIn.card : ℝ) * (1 + (t / d₀) ^ 2)⁻¹ ≤
        (∑ i ∈ sIn, (1 + (d i / d₀) ^ 2)⁻¹) + (∑ i ∈ sOut, (1 + (d i / d₀) ^ 2)⁻¹) := by
      linarith
    have hdiv := div_le_div_of_nonneg_right hnum (le_of_lt hcard)
    have heq : ((sIn.card : ℝ) / (s.card : ℝ)) / (1 + (t / d₀) ^ 2) =
        ((sIn.card : ℝ) * (1 + (t / d₀) ^ 2)⁻¹) / (s.card : ℝ) := by
      field_simp [ne_of_gt hcard, ne_of_gt hden_t]
    rw [heq]
    exact hdiv
  · rw [h1m]
    unfold tmScore cutoffFrac
    rw [hsplit]
    have hnum : (∑ i ∈ sIn, (1 + (d i / d₀) ^ 2)⁻¹) + (∑ i ∈ sOut, (1 + (d i / d₀) ^ 2)⁻¹) ≤
        (sIn.card : ℝ) + (sOut.card : ℝ) * (1 + (t / d₀) ^ 2)⁻¹ := by linarith
    have hdiv := div_le_div_of_nonneg_right hnum (le_of_lt hcard)
    calc
      ((∑ i ∈ sIn, (1 + (d i / d₀) ^ 2)⁻¹) + (∑ i ∈ sOut, (1 + (d i / d₀) ^ 2)⁻¹)) / (s.card : ℝ)
          ≤ ((sIn.card : ℝ) + (sOut.card : ℝ) * (1 + (t / d₀) ^ 2)⁻¹) / (s.card : ℝ) := hdiv
      _ = (sIn.card : ℝ) / (s.card : ℝ) + ((sOut.card : ℝ) / (s.card : ℝ)) / (1 + (t / d₀) ^ 2) := by
          field_simp [ne_of_gt hcard, ne_of_gt hden_t]

/-- Helper: Markov lower bound on a single cutoff fraction `1 - MSD / t² ≤ f_{≤ t}`. -/
lemma cutoffFrac_markov_lower {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (d : ι → ℝ) {t : ℝ} (ht : 0 < t) :
    1 - msd s d / t ^ 2 ≤ cutoffFrac s d t := by
  classical
  have hcard : (0 : ℝ) < (s.card : ℝ) := Nat.cast_pos.mpr hs.card_pos
  have ht2 : 0 < t ^ 2 := sq_pos_of_pos ht
  let sIn := s.filter (fun i => d i ≤ t)
  let sOut := s.filter (fun i => ¬ d i ≤ t)
  have hcard_split : (s.card : ℝ) = (sIn.card : ℝ) + (sOut.card : ℝ) := by
    have h := Finset.sum_filter_add_sum_filter_not s (fun i => d i ≤ t) (fun _ => (1 : ℝ))
    simp only [Finset.sum_const, nsmul_eq_mul, mul_one] at h
    exact h.symm
  have htail : (sOut.card : ℝ) * t ^ 2 ≤ ∑ i ∈ s, (d i) ^ 2 := by
    calc
      (sOut.card : ℝ) * t ^ 2 = ∑ _i ∈ sOut, t ^ 2 := by simp
      _ ≤ ∑ i ∈ sOut, (d i) ^ 2 := by
          refine Finset.sum_le_sum fun i hi => ?_
          have hgt : t < d i := lt_of_not_ge (Finset.mem_filter.mp hi).2
          nlinarith
      _ ≤ ∑ i ∈ s, (d i) ^ 2 :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.filter_subset _ _)
            (fun i _ _ => sq_nonneg _)
  have hdiv : (sOut.card : ℝ) / (s.card : ℝ) ≤ msd s d / t ^ 2 := by
    unfold msd
    rw [div_div, div_le_div_iff₀ hcard (mul_pos hcard ht2)]
    nlinarith
  have h1m : 1 - cutoffFrac s d t = (sOut.card : ℝ) / (s.card : ℝ) := by
    unfold cutoffFrac
    have : (sOut.card : ℝ) = (s.card : ℝ) - (sIn.card : ℝ) := by linarith
    rw [this, sub_div, div_self (ne_of_gt hcard)]
  linarith

/-- **Theorem 3 (GDT-TS vs. mean-square-deviation Markov floor, fixed profile).**
Summing Markov tail bounds at the four standard thresholds `1, 2, 4, 8` yields the
distribution-free lower bound (not claimed sharp) `GDT_TS(d) ≥ 1 - (85 / 256) * RMSD²`. -/
theorem gdt_ts_rmsd_markov_floor {ι : Type*} (s : Finset ι) (hs : s.Nonempty)
    (d : ι → ℝ) :
    1 - (85 / 256 : ℝ) * msd s d ≤ gdtTS s d := by
  have h1 := cutoffFrac_markov_lower s hs d (t := 1) (by norm_num)
  have h2 := cutoffFrac_markov_lower s hs d (t := 2) (by norm_num)
  have h4 := cutoffFrac_markov_lower s hs d (t := 4) (by norm_num)
  have h8 := cutoffFrac_markov_lower s hs d (t := 8) (by norm_num)
  unfold gdtTS
  linarith

/-- **Theorem 4 (Single-outlier decoupling of RMSD from TM and GDT-TS, fixed profiles).**
For every chain length `L ≥ 2`, scale `d₀ > 0`, and arbitrarily large target RMSD `M > 0`,
there exists a non-negative deviation profile `d : Fin L → ℝ` with only one displaced
residue such that `MSD(d) ≥ M²`, yet simultaneously `TM(d, d₀) ≥ 1 - 1 / L` and
`GDT_TS(d) ≥ 1 - 1 / L`. -/
theorem outlier_rmsd_tm_decoupling (L : ℕ) (hL : 2 ≤ L) {d₀ M : ℝ}
    (hd₀ : 0 < d₀) (hM : 0 < M) :
    ∃ d : Fin L → ℝ, (∀ i, 0 ≤ d i) ∧
      M ^ 2 ≤ msd Finset.univ d ∧
      1 - (1 : ℝ) / (L : ℝ) ≤ tmScore Finset.univ d d₀ ∧
      1 - (1 : ℝ) / (L : ℝ) ≤ gdtTS Finset.univ d := by
  classical
  have hLpos : (0 : ℝ) < (L : ℝ) := Nat.cast_pos.mpr (by omega)
  let zeroIdx : Fin L := ⟨0, by omega⟩
  let x : ℝ := M * Real.sqrt (L : ℝ)
  have hx_nonneg : 0 ≤ x := mul_nonneg (le_of_lt hM) (Real.sqrt_nonneg _)
  let d : Fin L → ℝ := fun i => if i = zeroIdx then x else 0
  refine ⟨d, ?_, ?_, ?_, ?_⟩
  · intro i
    dsimp [d]
    split_ifs <;> linarith
  · unfold msd
    have hsum : ∑ i : Fin L, (d i) ^ 2 = x ^ 2 := by
      have h1 : ∑ i : Fin L, (d i) ^ 2 =
          ∑ i : Fin L, (if i = zeroIdx then x ^ 2 else 0) := by
        refine Finset.sum_congr rfl fun i _ => ?_
        dsimp [d]; split_ifs <;> simp
      rw [h1, Finset.sum_ite_eq']
      simp
    rw [hsum, Finset.card_univ, Fintype.card_fin]
    have hx2 : x ^ 2 = M ^ 2 * (L : ℝ) := by
      dsimp [x]
      rw [mul_pow, Real.sq_sqrt (le_of_lt hLpos)]
    rw [hx2, mul_div_cancel_right₀ _ (ne_of_gt hLpos)]
  · unfold tmScore
    have hsum : ∑ i : Fin L, (1 + (d i / d₀) ^ 2)⁻¹ =
        ((L : ℝ) - 1) + (1 + (x / d₀) ^ 2)⁻¹ := by
      have h1 : ∑ i : Fin L, (1 + (d i / d₀) ^ 2)⁻¹ =
          (1 + (x / d₀) ^ 2)⁻¹ + ∑ i ∈ Finset.univ.erase zeroIdx, (1 + (d i / d₀) ^ 2)⁻¹ := by
        rw [← Finset.add_sum_erase Finset.univ (fun i => (1 + (d i / d₀) ^ 2)⁻¹)
          (Finset.mem_univ zeroIdx)]
        simp [d]
      have h2 : ∑ i ∈ Finset.univ.erase zeroIdx, (1 + (d i / d₀) ^ 2)⁻¹ = ((L : ℝ) - 1) := by
        have hcon : ∑ i ∈ Finset.univ.erase zeroIdx, (1 + (d i / d₀) ^ 2)⁻¹ =
            ∑ _i ∈ Finset.univ.erase zeroIdx, (1 : ℝ) := by
          refine Finset.sum_congr rfl fun i hi => ?_
          have hne : i ≠ zeroIdx := (Finset.mem_erase.mp hi).1
          simp [d, hne]
        rw [hcon, Finset.sum_const, nsmul_eq_mul, mul_one,
          Finset.card_erase_of_mem (Finset.mem_univ zeroIdx), Finset.card_univ, Fintype.card_fin]
        rw [Nat.cast_sub (by omega : 1 ≤ L), Nat.cast_one]
      linarith
    rw [hsum, Finset.card_univ, Fintype.card_fin]
    have hinv_nn : 0 ≤ (1 + (x / d₀) ^ 2)⁻¹ := inv_nonneg.mpr (by positivity)
    have hsub : ((L : ℝ) - 1) / (L : ℝ) = 1 - 1 / (L : ℝ) := by
      field_simp [ne_of_gt hLpos]
    rw [← hsub]
    exact div_le_div_of_nonneg_right (by linarith) (le_of_lt hLpos)
  · have hcut : ∀ t : ℝ, 0 ≤ t → 1 - (1 : ℝ) / (L : ℝ) ≤ cutoffFrac Finset.univ d t := by
      intro t ht
      unfold cutoffFrac
      rw [Finset.card_univ, Fintype.card_fin]
      have hsub : Finset.univ.erase zeroIdx ⊆ Finset.univ.filter (fun i => d i ≤ t) := by
        intro i hi
        have hne : i ≠ zeroIdx := (Finset.mem_erase.mp hi).1
        rw [Finset.mem_filter]
        exact ⟨Finset.mem_univ i, by simp [d, hne, ht]⟩
      have hcard_le : (L - 1 : ℕ) ≤ (Finset.univ.filter (fun i => d i ≤ t)).card := by
        have := Finset.card_le_card hsub
        rwa [Finset.card_erase_of_mem (Finset.mem_univ zeroIdx), Finset.card_univ,
          Fintype.card_fin] at this
      have hcast : (L : ℝ) - 1 ≤ ((Finset.univ.filter (fun i => d i ≤ t)).card : ℝ) := by
        have h1 : ((L - 1 : ℕ) : ℝ) ≤ ((Finset.univ.filter (fun i => d i ≤ t)).card : ℝ) :=
          Nat.cast_le.mpr hcard_le
        rwa [Nat.cast_sub (by omega : 1 ≤ L), Nat.cast_one] at h1
      have h1m : 1 - (1 : ℝ) / (L : ℝ) = ((L : ℝ) - 1) / (L : ℝ) := by
        field_simp [ne_of_gt hLpos]
      rw [h1m]
      exact div_le_div_of_nonneg_right hcast (le_of_lt hLpos)
    have h1 := hcut 1 (by norm_num)
    have h2 := hcut 2 (by norm_num)
    have h4 := hcut 4 (by norm_num)
    have h8 := hcut 8 (by norm_num)
    unfold gdtTS
    linarith

/-! ## Section 5: Superposition-optimised scores and the 1D conflict example -/

/-- TM-score optimised over a family of superpositions `a : A`, where `d a` is the deviation
profile under superposition `a`: `sup_a TM(d a, d₀)`. (The full TM-score maximises over all rigid
motions; here `A` is arbitrary.) -/
noncomputable def tmOpt {A ι : Type*} (s : Finset ι) (d : A → ι → ℝ) (d₀ : ℝ) : ℝ :=
  ⨆ a, tmScore s (d a) d₀

/-- Single-superposition GDT-TS optimised over a family of superpositions. -/
noncomputable def gdtOpt {A ι : Type*} (s : Finset ι) (d : A → ι → ℝ) : ℝ :=
  ⨆ a, gdtTS s (d a)

lemma tmScore_le_one {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (d : ι → ℝ) {d₀ : ℝ} :
    tmScore s d d₀ ≤ 1 := by
  have hcard : (0 : ℝ) < (s.card : ℝ) := Nat.cast_pos.mpr hs.card_pos
  unfold tmScore
  rw [div_le_one hcard]
  calc ∑ i ∈ s, (1 + (d i / d₀) ^ 2)⁻¹ ≤ ∑ _i ∈ s, (1 : ℝ) :=
        Finset.sum_le_sum fun i _ => inv_le_one_of_one_le₀ (by nlinarith [sq_nonneg (d i / d₀)])
    _ = s.card := by simp

lemma gdtTS_le_one {ι : Type*} (s : Finset ι) (hs : s.Nonempty) (d : ι → ℝ) :
    gdtTS s d ≤ 1 := by
  have hcard : (0 : ℝ) < (s.card : ℝ) := Nat.cast_pos.mpr hs.card_pos
  have h : ∀ t, cutoffFrac s d t ≤ 1 := fun t => by
    unfold cutoffFrac
    rw [div_le_one hcard]
    exact_mod_cast Finset.card_filter_le _ _
  unfold gdtTS
  linarith [h 1, h 2, h 4, h 8]

/-- The fixed 4-point 1D structure `r = (0, 0, 0, 12)` of the conflict example. -/
def conflictR : Fin 4 → ℝ := ![0, 0, 0, 12]

/-- **Theorem 5 (RMSD-optimal translation is not TM- or GDT-optimal; 1D example).**
The fixed 4-point 1D structure `conflictR = (0, 0, 0, 12)` is superposed by translations `t ∈ ℝ`,
giving the deviation profile `d t i = |conflictR i - t|`. (i) `msd (d t) - msd (d 3) = (t - 3)²`
for all `t`, so `t = 3` is the unique minimiser of the mean-square deviation; (ii) the TM-score
(`d₀ = 1`) and single-superposition GDT-TS at `t = 3` are strictly smaller than at `t = 0`, hence
strictly smaller than the superposition-optimised `tmOpt`, `gdtOpt` over all translations. Only
translations of this 1D example are covered. -/
theorem superposition_conflict :
    let d : ℝ → Fin 4 → ℝ := fun t i => |conflictR i - t|
    (∀ t : ℝ, msd Finset.univ (d t) - msd Finset.univ (d 3) = (t - 3) ^ 2) ∧
    (∀ t : ℝ, t ≠ 3 → msd Finset.univ (d 3) < msd Finset.univ (d t)) ∧
    tmScore Finset.univ (d 3) 1 < tmScore Finset.univ (d 0) 1 ∧
    gdtTS Finset.univ (d 3) < gdtTS Finset.univ (d 0) ∧
    tmScore Finset.univ (d 3) 1 < tmOpt Finset.univ d 1 ∧
    gdtTS Finset.univ (d 3) < gdtOpt Finset.univ d := by
  intro d
  have hTM : tmScore Finset.univ (d 3) 1 < tmScore Finset.univ (d 0) 1 := by
    unfold tmScore
    simp only [d, conflictR, Fin.sum_univ_four, Finset.card_univ, Fintype.card_fin, Nat.cast_ofNat,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    norm_num
  have hGDT : gdtTS Finset.univ (d 3) < gdtTS Finset.univ (d 0) := by
    have hc : ∀ (f : Fin 4 → ℝ) (t : ℝ), cutoffFrac Finset.univ f t =
        (∑ i : Fin 4, (if f i ≤ t then (1 : ℝ) else 0)) / 4 := by
      intro f t
      unfold cutoffFrac
      rw [Finset.card_univ, Fintype.card_fin, ← Finset.sum_boole]
      norm_num
    simp only [gdtTS, hc, d, conflictR, Fin.sum_univ_four, Matrix.cons_val_zero,
      Matrix.cons_val_one, Matrix.cons_val]
    norm_num
  have hid : ∀ t : ℝ, msd Finset.univ (d t) - msd Finset.univ (d 3) = (t - 3) ^ 2 := by
    intro t
    unfold msd
    simp only [d, conflictR, Fin.sum_univ_four, Finset.card_univ, Fintype.card_fin, Nat.cast_ofNat,
      Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val]
    have hsq : ∀ a : ℝ, |a| ^ 2 = a ^ 2 := fun a => sq_abs a
    simp only [hsq]
    ring
  refine ⟨hid, ?_, hTM, hGDT, ?_, ?_⟩
  · intro t ht
    have h3 : t - 3 ≠ 0 := sub_ne_zero.mpr ht
    have hpos : 0 < (t - 3) ^ 2 := lt_of_le_of_ne (sq_nonneg _) (Ne.symm (pow_ne_zero 2 h3))
    have := hid t
    linarith
  · refine lt_of_lt_of_le hTM ?_
    have hb : BddAbove (Set.range fun t : ℝ => tmScore Finset.univ (d t) 1) :=
      ⟨1, by rintro _ ⟨t, rfl⟩; exact tmScore_le_one _ ⟨0, Finset.mem_univ _⟩ _⟩
    exact le_ciSup hb (0 : ℝ)
  · refine lt_of_lt_of_le hGDT ?_
    have hb : BddAbove (Set.range fun t : ℝ => gdtTS Finset.univ (d t)) :=
      ⟨1, by rintro _ ⟨t, rfl⟩; exact gdtTS_le_one _ ⟨0, Finset.mem_univ _⟩ _⟩
    exact le_ciSup hb (0 : ℝ)

end Formal.Geometry.StructMetric
