import Formal.Stats.Divergence
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Convex.SpecificFunctions.Pow

/-!
# Sample Requirements for Certifying a Bounded Violation Rate

Complete Mathlib formalization of `results/certification-samples/PROOF.md`:
1. Admissibility and minimality of `n*(α, δ) = ⌈ln δ / ln(1 - α)⌉` on the zero-violation class.
2. Information-theoretic detection lower bounds for arbitrary (possibly randomized) two-point
   Bernoulli tests via both Pinsker's inequality and the Bretagnolle–Huber inequality.
3. Quantitative separation between rate-bounding and rate-detection: at `n = n*(α, δ)`, the
   zero-violation probability at a doubled rate `2α` is strictly below `δ^2` (hence separation
   between `α` and `2α` is strictly below `δ`), while certification probability at a genuinely
   compliant halved rate `α/2` is at most `δ^(ln(3/4)/ln(1/2)) < δ^(2/5)`.
-/

open scoped BigOperators

namespace Solved.Stats.Certification

/-- Least integer number of trials for zero-violation certification of rate `≤ α` at confidence `1 - δ`. -/
noncomputable def minTrials (α δ : ℝ) : ℕ :=
  Nat.ceil (Real.log δ / Real.log (1 - α))

/-- **Theorem 1**: Equivalence `(1 - α)^n ≤ δ ↔ ln δ / ln(1 - α) ≤ n`. -/
theorem zero_violation_iff {α δ : ℝ} (hα0 : 0 < α) (hα1 : α < 1)
    (hδ0 : 0 < δ) (n : ℕ) :
    (1 - α) ^ n ≤ δ ↔ Real.log δ / Real.log (1 - α) ≤ (n : ℝ) := by
  have h1α_pos : 0 < 1 - α := sub_pos.mpr hα1
  have h1α_lt1 : 1 - α < 1 := by linarith
  have hlog_neg : Real.log (1 - α) < 0 := Real.log_neg h1α_pos h1α_lt1
  have hpow_pos : 0 < (1 - α) ^ n := pow_pos h1α_pos n
  constructor
  · intro h
    have hlog := Real.log_le_log hpow_pos h
    rw [Real.log_pow] at hlog
    exact (div_le_iff_of_neg hlog_neg).mpr hlog
  · intro h
    have hmul : (n : ℝ) * Real.log (1 - α) ≤ Real.log δ := (div_le_iff_of_neg hlog_neg).mp h
    rw [← Real.log_pow] at hmul
    exact (Real.log_le_log_iff hpow_pos hδ0).mp hmul

/-- **Theorem 1 & Proposition 2**: `minTrials α δ` satisfies the zero-violation bound and is
strictly minimal among all natural numbers doing so. -/
theorem minTrials_spec {α δ : ℝ} (hα0 : 0 < α) (hα1 : α < 1)
    (hδ0 : 0 < δ) :
    (1 - α) ^ minTrials α δ ≤ δ ∧ ∀ m < minTrials α δ, δ < (1 - α) ^ m := by
  constructor
  · rw [zero_violation_iff hα0 hα1 hδ0]
    exact Nat.le_ceil _
  · intro m hm
    by_contra hle
    push Not at hle
    rw [zero_violation_iff hα0 hα1 hδ0] at hle
    have hceil : minTrials α δ ≤ m := Nat.ceil_le.mpr hle
    omega

/-- **Theorem 3a (Pinsker detection lower bound)**: Every possibly randomized test on `n` i.i.d.
`Bernoulli` trials whose error sum under `p₁` and `p₂` is at most `2δ` (`δ ≤ 1/2`) satisfies
`2 (1 - 2δ)^2 ≤ n · kl(p₁ ‖ p₂)`. -/
theorem detection_lower_bound_pinsker {p₁ p₂ δ : ℝ} {n : ℕ}
    (hp₁0 : 0 < p₁) (hp₁1 : p₁ < 1) (hp₂0 : 0 < p₂) (hp₂1 : p₂ < 1)
    (hδhalf : δ ≤ 1 / 2)
    (φ : (Fin n → Bool) → ℝ) (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1)
    (herr : ∑ x, (1 - φ x) * iidLaw n (bernPMF p₁) x
          + ∑ x, φ x * iidLaw n (bernPMF p₂) x ≤ 2 * δ) :
    2 * (1 - 2 * δ) ^ 2 ≤ (n : ℝ) * binKL p₁ p₂ := by
  have hp1_nn := iidLaw_nonneg n (bernPMF_nonneg (le_of_lt hp₁0) (le_of_lt hp₁1))
  have hp2_nn := iidLaw_nonneg n (bernPMF_nonneg (le_of_lt hp₂0) (le_of_lt hp₂1))
  have hp1_sum := iidLaw_sum_eq_one n (bernPMF_sum p₁)
  have hp2_sum := iidLaw_sum_eq_one n (bernPMF_sum p₂)
  have hp2_pos := iidLaw_pos n (bernPMF_pos hp₂0 hp₂1)
  have hlecam := le_cam_two_point hp1_sum hp2_sum hφ0 hφ1
  have htv_ge : 1 - 2 * δ ≤ finTV (iidLaw n (bernPMF p₁)) (iidLaw n (bernPMF p₂)) := by linarith
  have h1m_nn : 0 ≤ 1 - 2 * δ := by linarith
  have hsq : (1 - 2 * δ) ^ 2 ≤ (finTV (iidLaw n (bernPMF p₁)) (iidLaw n (bernPMF p₂))) ^ 2 :=
    pow_le_pow_left₀ h1m_nn htv_ge 2
  have hpinsker := two_mul_finTV_sq_le_finKL hp1_nn hp2_nn hp1_sum hp2_sum (fun x _ => hp2_pos x)
  have htensor : finKL (iidLaw n (bernPMF p₁)) (iidLaw n (bernPMF p₂)) = (n : ℝ) * binKL p₁ p₂ := by
    rw [finKL_iid n (bernPMF_nonneg (le_of_lt hp₁0) (le_of_lt hp₁1)) (bernPMF_sum p₁)
      (fun b _ => bernPMF_pos hp₂0 hp₂1 b), finKL_bern]
  linarith

/-- **Theorem 3b (Bretagnolle–Huber detection lower bound)**: Under the same hypotheses as
`detection_lower_bound_pinsker`, every randomized test satisfies
`ln(1 / (4 δ (1 - δ))) ≤ n · kl(p₁ ‖ p₂)`. -/
theorem detection_lower_bound_bh {p₁ p₂ δ : ℝ} {n : ℕ}
    (hp₁0 : 0 < p₁) (hp₁1 : p₁ < 1) (hp₂0 : 0 < p₂) (hp₂1 : p₂ < 1)
    (hδ0 : 0 < δ) (hδhalf : δ < 1 / 2)
    (φ : (Fin n → Bool) → ℝ) (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1)
    (herr : ∑ x, (1 - φ x) * iidLaw n (bernPMF p₁) x
          + ∑ x, φ x * iidLaw n (bernPMF p₂) x ≤ 2 * δ) :
    Real.log (1 / (4 * δ * (1 - δ))) ≤ (n : ℝ) * binKL p₁ p₂ := by
  have hp1_nn := iidLaw_nonneg n (bernPMF_nonneg (le_of_lt hp₁0) (le_of_lt hp₁1))
  have hp2_nn := iidLaw_nonneg n (bernPMF_nonneg (le_of_lt hp₂0) (le_of_lt hp₂1))
  have hp1_sum := iidLaw_sum_eq_one n (bernPMF_sum p₁)
  have hp2_sum := iidLaw_sum_eq_one n (bernPMF_sum p₂)
  have hp2_pos := iidLaw_pos n (bernPMF_pos hp₂0 hp₂1)
  have hlecam := le_cam_two_point hp1_sum hp2_sum hφ0 hφ1
  have htv_ge : 1 - 2 * δ ≤ finTV (iidLaw n (bernPMF p₁)) (iidLaw n (bernPMF p₂)) := by linarith
  have hbh := exp_neg_finKL_le_one_sub_finTV_sq hp1_nn hp2_nn hp1_sum hp2_sum (fun x _ => hp2_pos x)
  have htensor : finKL (iidLaw n (bernPMF p₁)) (iidLaw n (bernPMF p₂)) = (n : ℝ) * binKL p₁ p₂ := by
    rw [finKL_iid n (bernPMF_nonneg (le_of_lt hp₁0) (le_of_lt hp₁1)) (bernPMF_sum p₁)
      (fun b _ => bernPMF_pos hp₂0 hp₂1 b), finKL_bern]
  have h1m_nn : 0 ≤ 1 - 2 * δ := by linarith
  have hsq : (1 - 2 * δ) ^ 2 ≤ (finTV (iidLaw n (bernPMF p₁)) (iidLaw n (bernPMF p₂))) ^ 2 :=
    pow_le_pow_left₀ h1m_nn htv_ge 2
  have h4pos : 0 < 4 * δ * (1 - δ) := by nlinarith
  have hexp_le : Real.exp (-((n : ℝ) * binKL p₁ p₂)) ≤ 4 * δ * (1 - δ) := by
    rw [← htensor]
    have hident : 1 - (1 - 2 * δ) ^ 2 = 4 * δ * (1 - δ) := by ring
    linarith
  have hlog := Real.log_le_log (Real.exp_pos _) hexp_le
  rw [Real.log_exp] at hlog
  rw [one_div, Real.log_inv]
  linarith

/-- The zero-violation probability of `n` i.i.d. `Bernoulli(p)` trials, taken from the actual
product law `iidLaw`, is `(1 - p)^n`. -/
theorem zero_violation_prob_eq (p : ℝ) (n : ℕ) :
    iidLaw n (bernPMF p) (fun _ => false) = (1 - p) ^ n := by
  simp [iidLaw, bernPMF]

/-- **Worst case of the zero-violation test over the non-compliant region (Theorem 1, first claim).**
For `α < 1` (in particular for `0 < α < 1`) and every `n`, the number `(1 - α)^n` is the greatest value of
`P_p(0 violations) = (1 - p)^n` over `p ∈ [α, 1]`; i.e. `sup_{p ≥ α} P_p(0 violations) = (1 - α)^n`,
attained at `p = α`. The probability is read off the product law `iidLaw n (bernPMF p)`. -/
theorem zero_violation_sup {α : ℝ} (hα1 : α < 1) (n : ℕ) :
    IsGreatest {v : ℝ | ∃ p : ℝ, α ≤ p ∧ p ≤ 1 ∧
        v = iidLaw n (bernPMF p) (fun _ => false)} ((1 - α) ^ n) := by
  constructor
  · exact ⟨α, le_refl _, le_of_lt hα1, (zero_violation_prob_eq α n).symm⟩
  · rintro v ⟨p, hαp, hp1, rfl⟩
    rw [zero_violation_prob_eq]
    exact pow_le_pow_left₀ (by linarith) (by linarith) n

/-- **Worst-case sample-size specification of the zero-violation rule (PROOF.md Result 2).**
For `0 < α < 1`, `0 < δ < 1`, with `n = minTrials α δ`: every `p ∈ [α, 1]` has zero-violation
probability `≤ δ` at `n` trials, and for every `m < n` some `p ∈ [α, 1]` (namely `p = α`) has
zero-violation probability `> δ`. So `n` is the least sample size, within the zero-violation
rule, whose worst-case false-certification probability over `p ≥ α` is `≤ δ`. -/
theorem zero_violation_minimal_sample {α δ : ℝ} (hα0 : 0 < α) (hα1 : α < 1) (hδ0 : 0 < δ) :
    (∀ p : ℝ, α ≤ p → p ≤ 1 →
        iidLaw (minTrials α δ) (bernPMF p) (fun _ => false) ≤ δ) ∧
    (∀ m < minTrials α δ, ∃ p : ℝ, α ≤ p ∧ p ≤ 1 ∧
        δ < iidLaw m (bernPMF p) (fun _ => false)) := by
  obtain ⟨hle, hmin⟩ := minTrials_spec hα0 hα1 hδ0
  refine ⟨fun p hαp hp1 => ?_, fun m hm => ⟨α, le_refl _, le_of_lt hα1, ?_⟩⟩
  · rw [zero_violation_prob_eq]
    exact le_trans (pow_le_pow_left₀ (by linarith) (by linarith) _) hle
  · rw [zero_violation_prob_eq]
    exact hmin m hm

/-- Strict log-ratio bound: `ln(1 - 2α) / ln(1 - α) > 2` for `0 < α < 1/2`. -/
theorem log_ratio_doubled_gt_two {α : ℝ} (hα0 : 0 < α) (hαhalf : α < 1 / 2) :
    2 < Real.log (1 - 2 * α) / Real.log (1 - α) := by
  have h1_pos : 0 < 1 - α := by linarith
  have h2_pos : 0 < 1 - 2 * α := by linarith
  have hlog_neg : Real.log (1 - α) < 0 := Real.log_neg h1_pos (by linarith)
  rw [lt_div_iff_of_neg hlog_neg]
  have hsq : 1 - 2 * α < (1 - α) ^ 2 := by nlinarith
  have hlog_lt := Real.log_lt_log h2_pos hsq
  rw [Real.log_pow] at hlog_lt
  simpa using hlog_lt

/-- **Theorem 4a (Zero-violation collapse at a doubled rate)**: At `n = minTrials α δ`, the
zero-violation probability under a doubled violation rate `2α` is strictly below `δ^2`, and the
difference between the zero-violation probabilities at `α` and `2α` is strictly below `δ`. -/
theorem zero_violation_doubled_lt_sq {α δ : ℝ} (hα0 : 0 < α) (hαhalf : α < 1 / 2)
    (hδ0 : 0 < δ) (hδ1 : δ < 1) :
    (1 - 2 * α) ^ minTrials α δ < δ ^ 2 ∧
      |(1 - α) ^ minTrials α δ - (1 - 2 * α) ^ minTrials α δ| < δ := by
  have hα1 : α < 1 := by linarith
  have h1_pos : 0 < 1 - α := by linarith
  have h2_pos : 0 < 1 - 2 * α := by linarith
  have hspec := (minTrials_spec hα0 hα1 hδ0).1
  have hn_pos : 0 < minTrials α δ := by
    by_contra h0
    have hzero : minTrials α δ = 0 := by omega
    rw [hzero, pow_zero] at hspec
    linarith
  have hsq_lt : (1 - 2 * α) ^ minTrials α δ < ((1 - α) ^ 2) ^ minTrials α δ :=
    pow_lt_pow_left₀ (by nlinarith) (le_of_lt h2_pos) (ne_of_gt hn_pos)
  have hpow_comm : ((1 - α) ^ 2) ^ minTrials α δ = ((1 - α) ^ minTrials α δ) ^ 2 := by
    rw [← pow_mul, ← pow_mul, mul_comm]
  have hle_dsq : ((1 - α) ^ minTrials α δ) ^ 2 ≤ δ ^ 2 :=
    pow_le_pow_left₀ (pow_nonneg (le_of_lt h1_pos) _) hspec 2
  have hlt_dsq : (1 - 2 * α) ^ minTrials α δ < δ ^ 2 := by linarith
  refine ⟨hlt_dsq, ?_⟩
  have hmono : (1 - 2 * α) ^ minTrials α δ ≤ (1 - α) ^ minTrials α δ :=
    pow_le_pow_left₀ (le_of_lt h2_pos) (by linarith) _
  have h2pow_pos : 0 < (1 - 2 * α) ^ minTrials α δ := pow_pos h2_pos _
  rw [abs_of_nonneg (sub_nonneg.mpr hmono)]
  linarith

/-- **Theorem 4b (Certification-power ceiling at a halved rate)**: For `0 < α ≤ 1/2` and
`0 < δ < 1`, at `n = minTrials α δ` the probability of observing zero violations under a genuinely
compliant halved rate `p = α/2` satisfies `(1 - α/2)^n ≤ δ^(ln(3/4)/ln(1/2)) < δ^(2/5)`. -/
theorem zero_violation_halved_le {α δ : ℝ} (hα0 : 0 < α) (hαhalf : α ≤ 1 / 2)
    (hδ0 : 0 < δ) (hδ1 : δ < 1) :
    (1 - α / 2) ^ minTrials α δ ≤ δ ^ (Real.log (3 / 4) / Real.log (1 / 2)) ∧
      δ ^ (Real.log (3 / 4) / Real.log (1 / 2)) < δ ^ ((2 : ℝ) / 5) := by
  set c : ℝ := Real.log (3 / 4) / Real.log (1 / 2)
  have hlog_half_neg : Real.log (1 / 2) < 0 := Real.log_neg (by norm_num) (by norm_num)
  have hlog_34_neg : Real.log (3 / 4) < 0 := Real.log_neg (by norm_num) (by norm_num)
  have hc_pos : 0 < c := div_pos_of_neg_of_neg hlog_34_neg hlog_half_neg
  have hc_lt1 : c < 1 := by
    rw [div_lt_one_of_neg hlog_half_neg]
    exact Real.log_lt_log (by norm_num) (by norm_num)
  have hhalf_rpow : ((1 : ℝ) / 2) ^ c = 3 / 4 := by
    rw [Real.rpow_def_of_pos (by norm_num : (0 : ℝ) < 1 / 2)]
    have hmul : Real.log (1 / 2) * c = Real.log (3 / 4) := by
      dsimp only [c]
      exact mul_div_cancel₀ _ (ne_of_lt hlog_half_neg)
    rw [hmul, Real.exp_log (by norm_num : (0 : ℝ) < 3 / 4)]
  -- By concavity of x ↦ x^c on [1/2, 1], secant chord 1 - α/2 lies below (1 - α)^c
  have hconc : ConcaveOn ℝ (Set.Ici (0 : ℝ)) (fun x : ℝ => x ^ c) :=
    Real.concaveOn_rpow (le_of_lt hc_pos) (le_of_lt hc_lt1)
  have hsecant : 1 - α / 2 ≤ (1 - α) ^ c := by
    have ha : (2 * α) * ((1 : ℝ) / 2) + (1 - 2 * α) * (1 : ℝ) = 1 - α := by ring
    have h1 := hconc.2 (by norm_num : (1 : ℝ) / 2 ∈ Set.Ici 0)
      (by norm_num : (1 : ℝ) ∈ Set.Ici 0) (by linarith : 0 ≤ 2 * α) (by linarith : 0 ≤ 1 - 2 * α)
      (by ring : 2 * α + (1 - 2 * α) = 1)
    simp only [smul_eq_mul, ha, hhalf_rpow, Real.one_rpow] at h1
    linarith
  have hα1 : α < 1 := by linarith
  have h1α_pos : 0 < 1 - α := by linarith
  have hspec := (minTrials_spec hα0 hα1 hδ0).1
  have hpow_le : (1 - α / 2) ^ minTrials α δ ≤ ((1 - α) ^ minTrials α δ) ^ c := by
    have h1 := pow_le_pow_left₀ (by linarith : 0 ≤ 1 - α / 2) hsecant (minTrials α δ)
    have h2 : ((1 - α) ^ c) ^ minTrials α δ = ((1 - α) ^ minTrials α δ) ^ c := by
      rw [← Real.rpow_natCast ((1 - α) ^ c), ← Real.rpow_mul (le_of_lt h1α_pos),
        mul_comm, Real.rpow_mul (le_of_lt h1α_pos), Real.rpow_natCast]
    linarith
  have hle_dc : ((1 - α) ^ minTrials α δ) ^ c ≤ δ ^ c :=
    Real.rpow_le_rpow (pow_nonneg (le_of_lt h1α_pos) _) hspec (le_of_lt hc_pos)
  refine ⟨le_trans hpow_le hle_dc, ?_⟩
  -- Prove c > 2/5 via (3/4)^5 = 243/1024 < 256/1024 = (1/2)^2
  have hc_gt : (2 : ℝ) / 5 < c := by
    rw [lt_div_iff_of_neg hlog_half_neg]
    have h5 : 5 * Real.log (3 / 4) < 2 * Real.log (1 / 2) := by
      have hpow : ((3 : ℝ) / 4) ^ (5 : ℕ) < ((1 : ℝ) / 2) ^ (2 : ℕ) := by norm_num
      have hlog := Real.log_lt_log (by positivity) hpow
      rw [Real.log_pow, Real.log_pow] at hlog
      simpa using hlog
    linarith
  exact Real.rpow_lt_rpow_of_exponent_gt hδ0 hδ1 hc_gt

end Solved.Stats.Certification
