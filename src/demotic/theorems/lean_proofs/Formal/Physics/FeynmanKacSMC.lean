import Formal.Stats.Divergence
import Formal.Stats.GoodhartBounds
import Mathlib.Analysis.Calculus.MeanValue

/-!
# Feynman–Kac Normalizer Identity and Finite-Space Importance-Sampling / Tempering Bounds

Machine-checked Lean 4 / Mathlib statements on finite state spaces. Only item 1 concerns the
Feynman–Kac recursion itself; items 2-8 are finite-space importance-sampling, ESS, tempering and
variance identities that are used in the analysis of SMC samplers but do not formalize SMC.

1. `fk_telescoping_normalizer`: discrete-time Feynman–Kac unnormalized/normalized measure
   recursion and telescoping identity `∑ x, γ_T(x) = ∏_{t < T} Z_t`.
2. `empirical_ess_bounds`: Kish effective sample size `ESS(w) = (∑ w_i)² / (∑ w_i²)`:
   sandwich `1 ≤ ESS(w) ≤ N`, uniformity and degeneracy rigidity, and `ESS(w) = N / (1 + CV²(w))`.
3. `product_law_chi2_tensorization`: for PRODUCT laws, `1 + χ²(Q^⊗T ‖ P^⊗T) = ∏_t (1 + χ²(Q_t ‖ P_t))`,
   `D_2(Q^⊗T ‖ P^⊗T) = ∑_t D_2(Q_t ‖ P_t)`, and `relESS ≤ exp(-δ T)` if each `D_2 ≥ δ`. (Importance
   sampling with an independent per-coordinate proposal; not a general SIS-with-Markov-kernels
   statement.)
4. `finite_sample_is_l1_lower_bound`: a Chebyshev + union-bound lower bound on the `L¹` error of the
   importance-sampling estimator of `Q(A_L)`, `A_L = {x | Q(x)/P(x) ≥ exp(KL(Q ‖ P) - t)}`, in the
   spirit of (but different from) Chatterjee–Diaconis (2018), Theorem 1.1, converse part.
5. `tempering_renyi2_variance_bound`: along a Gibbs tempering curve with `sup_γ Var_{P_γ}(U) ≤ V`,
   `D_2(P_{γ + Δ} ‖ P_γ) ≤ V Δ²`, the `T`-step uniform-schedule sum is `≤ V β² / T`, and the
   Cauchy–Schwarz lower bound `∑ v_t Δ_t² ≥ β² / ∑ v_t⁻¹`; `inverse_variance_schedule_unique_optimum`
   proves the bound is attained exactly at `Δ_t ∝ v_t⁻¹`.
6. `multinomial_resampling_variance`: for `M` i.i.d. draws from normalized weights, the sample mean
   has expectation `E_w[f]` and variance `Var_w(f) / M`.
7. `rao_blackwell_variance_drop`: finite-space law of total variance and Rao–Blackwell dominance.
8. `is_normalizer_variance_identity`: for `N` i.i.d. draws, `E[Ẑ_N] = Z` and
   `Var(Ẑ_N) / Z² = χ²(Q ‖ P) / N`.
-/

open scoped BigOperators

namespace Solved.Physics.SMC

open Solved.Stats Solved.Stats.Goodhart

/-! ### Part 1: Exact Feynman–Kac recursion & telescoping normalizer -/

/-- Unnormalized Feynman–Kac measure at step `t`:
`γ_0 = μ₀`, `γ_{t+1}(y) = ∑ x, γ_t(x) * G_t(x) * M_t(x, y)`. -/
def fkUnnorm {α : Type*} [Fintype α]
    (μ₀ : α → ℝ) (G : ℕ → α → ℝ) (M : ℕ → α → α → ℝ) : ℕ → α → ℝ
  | 0, y => μ₀ y
  | t + 1, y => ∑ x, fkUnnorm μ₀ G M t x * G t x * M t x y

/-- Normalized predictive Feynman–Kac measure `η_t(x) = γ_t(x) / ∑ z, γ_t(z)`. -/
noncomputable def fkNorm {α : Type*} [Fintype α]
    (μ₀ : α → ℝ) (G : ℕ → α → ℝ) (M : ℕ → α → α → ℝ) (t : ℕ) (x : α) : ℝ :=
  fkUnnorm μ₀ G M t x / ∑ z, fkUnnorm μ₀ G M t z

/-- Step-wise predictive normalizing constant `Z_t = ∑ x, η_t(x) * G_t(x)`. -/
noncomputable def fkStepZ {α : Type*} [Fintype α]
    (μ₀ : α → ℝ) (G : ℕ → α → ℝ) (M : ℕ → α → α → ℝ) (t : ℕ) : ℝ :=
  ∑ x, fkNorm μ₀ G M t x * G t x

/-- **Theorem 1 (Feynman–Kac telescoping partition-function identity & recursion)**:
For any initial distribution `μ₀ ≥ 0` (`∑ μ₀ = 1`), positive potentials `G_t > 0`, and
Markov transition kernels `M_t ≥ 0` (`∑_y M_t(x, y) = 1`):
1. Total unnormalized mass `∑ x, γ_T(x)` is strictly positive and equals `∏ t ∈ Finset.range T, Z_t`,
2. The normalized predictive measure satisfies `∑ x, η_t(x) = 1` and the Boltzmann–Markov recursion
   `η_{t+1}(y) = ∑ x, (η_t(x) * G_t(x) / Z_t) * M_t(x, y)`. -/
theorem fk_telescoping_normalizer {α : Type*} [Fintype α]
    (μ₀ : α → ℝ) (hμ0 : ∀ x, 0 ≤ μ₀ x) (hμ1 : ∑ x, μ₀ x = 1)
    (G : ℕ → α → ℝ) (hG : ∀ t x, 0 < G t x)
    (M : ℕ → α → α → ℝ) (hM0 : ∀ t x y, 0 ≤ M t x y) (hM1 : ∀ t x, ∑ y, M t x y = 1) :
    (∀ t : ℕ, 0 < ∑ x, fkUnnorm μ₀ G M t x
      ∧ ∑ x, fkUnnorm μ₀ G M t x = ∏ k ∈ Finset.range t, fkStepZ μ₀ G M k)
    ∧ (∀ t : ℕ, ∑ x, fkNorm μ₀ G M t x = 1
      ∧ ∀ y, fkNorm μ₀ G M (t + 1) y
          = ∑ x, (fkNorm μ₀ G M t x * G t x / fkStepZ μ₀ G M t) * M t x y) := by
  have hnn : ∀ t x, 0 ≤ fkUnnorm μ₀ G M t x := by
    intro t
    induction t with
    | zero => exact hμ0
    | succ t ih =>
      intro y
      exact Finset.sum_nonneg fun x _ =>
        mul_nonneg (mul_nonneg (ih x) (le_of_lt (hG t x))) (hM0 t x y)
  have hmass_step : ∀ t, ∑ y, fkUnnorm μ₀ G M (t + 1) y = ∑ x, fkUnnorm μ₀ G M t x * G t x := by
    intro t
    simp only [fkUnnorm]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun x _ => ?_
    rw [← Finset.mul_sum, hM1 t x, mul_one]
  have hpos_mass : ∀ t, 0 < ∑ x, fkUnnorm μ₀ G M t x := by
    intro t
    induction t with
    | zero => simp [fkUnnorm, hμ1]
    | succ t ih =>
      rw [hmass_step t]
      have hex : ∃ x₀ : α, 0 < fkUnnorm μ₀ G M t x₀ := by
        by_contra hall; push Not at hall
        have hz : ∀ x, fkUnnorm μ₀ G M t x = 0 := fun x => le_antisymm (hall x) (hnn t x)
        linarith [Finset.sum_eq_zero (s := Finset.univ) fun x _ => hz x]
      obtain ⟨x₀, hx₀⟩ := hex
      exact Finset.sum_pos' (fun x _ => mul_nonneg (hnn t x) (le_of_lt (hG t x)))
        ⟨x₀, Finset.mem_univ x₀, mul_pos hx₀ (hG t x₀)⟩
  have hstep_ratio : ∀ t, ∑ x, fkUnnorm μ₀ G M (t + 1) x
      = (∑ x, fkUnnorm μ₀ G M t x) * fkStepZ μ₀ G M t := by
    intro t
    rw [hmass_step t]
    unfold fkStepZ fkNorm
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    field_simp [ne_of_gt (hpos_mass t)]
  have htele : ∀ t, ∑ x, fkUnnorm μ₀ G M t x = ∏ k ∈ Finset.range t, fkStepZ μ₀ G M k := by
    intro t
    induction t with
    | zero => simp [fkUnnorm, hμ1]
    | succ t ih => rw [Finset.prod_range_succ, ← ih, hstep_ratio t]
  have hnorm_sum : ∀ t, ∑ x, fkNorm μ₀ G M t x = 1 := fun t => by
    unfold fkNorm
    rw [← Finset.sum_div, div_self (ne_of_gt (hpos_mass t))]
  have hrec : ∀ t y, fkNorm μ₀ G M (t + 1) y
      = ∑ x, (fkNorm μ₀ G M t x * G t x / fkStepZ μ₀ G M t) * M t x y := by
    intro t y
    have hZt_pos : 0 < fkStepZ μ₀ G M t := by
      have h1 := hstep_ratio t
      have h2 := hpos_mass (t + 1)
      have h3 := hpos_mass t
      nlinarith
    unfold fkNorm
    rw [hstep_ratio t]
    simp only [fkUnnorm, Finset.sum_div]
    refine Finset.sum_congr rfl fun x _ => ?_
    field_simp [ne_of_gt (hpos_mass t), ne_of_gt hZt_pos]
  exact ⟨fun t => ⟨hpos_mass t, htele t⟩, fun t => ⟨hnorm_sum t, hrec t⟩⟩

/-! ### Part 2: Exact empirical Kish Effective Sample Size (ESS) bounds & rigidity -/

/-- Empirical Kish effective sample size `ESS(w) = (∑ w_i)² / (∑ w_i²)`. -/
noncomputable def empiricalESS {N : ℕ} (w : Fin N → ℝ) : ℝ :=
  (∑ i, w i) ^ 2 / ∑ i, w i ^ 2

/-- **Theorem 2 (Exact empirical Kish ESS sandwich, CV² identity, and rigidity)**:
For any `N ≥ 1` nonnegative weights `w : Fin N → ℝ` with positive total mass `S = ∑ i, w i > 0`:
1. `1 ≤ ESS(w) ≤ N`,
2. Exact CV² identity: `ESS(w) = N / (1 + CV²(w))` where
   `CV²(w) = (1 / N) * ∑ i, (w i / (S / N) - 1)²`,
3. Upper rigidity: `ESS(w) = N ↔ ∀ i, w i = S / N` (uniform weights),
4. Lower rigidity: `ESS(w) = 1 ↔ ∃ i₀, ∀ j, j ≠ i₀ → w j = 0` (complete particle collapse). -/
theorem empirical_ess_bounds {N : ℕ} (hN : 0 < N) {w : Fin N → ℝ}
    (hw0 : ∀ i, 0 ≤ w i) (hS : 0 < ∑ i, w i) :
    let S := ∑ i, w i
    let cv2 := (1 / (N : ℝ)) * ∑ i, (w i / (S / (N : ℝ)) - 1) ^ 2
    (1 ≤ empiricalESS w ∧ empiricalESS w ≤ (N : ℝ))
      ∧ empiricalESS w = (N : ℝ) / (1 + cv2)
      ∧ (empiricalESS w = (N : ℝ) ↔ ∀ i, w i = S / (N : ℝ))
      ∧ (empiricalESS w = 1 ↔ ∃ i₀ : Fin N, ∀ j, j ≠ i₀ → w j = 0) := by
  intro S cv2
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hsq_pos : 0 < ∑ i, w i ^ 2 := by
    have hex : ∃ i₀ : Fin N, 0 < w i₀ := by
      by_contra hall; push Not at hall
      have hz : ∀ i, w i = 0 := fun i => le_antisymm (hall i) (hw0 i)
      linarith [Finset.sum_eq_zero (s := Finset.univ) fun i _ => hz i]
    obtain ⟨i₀, hi₀⟩ := hex
    exact Finset.sum_pos' (fun i _ => sq_nonneg _) ⟨i₀, Finset.mem_univ i₀, sq_pos_of_pos hi₀⟩
  -- Key identity: ∑ (w i - S/N)² = ∑ w_i² - S² / N
  have hcs_ident : ∑ i, (w i - S / (N : ℝ)) ^ 2 = (∑ i, w i ^ 2) - S ^ 2 / (N : ℝ) := by
    have hpt : ∀ i, (w i - S / (N : ℝ)) ^ 2
        = w i ^ 2 - 2 * (S / (N : ℝ)) * w i + (S / (N : ℝ)) ^ 2 := fun i => by ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hS_eq : ∑ i, w i = S := rfl
    rw [hS_eq]; field_simp [ne_of_gt hN_pos]; ring
  -- Key lower identity: S² - ∑ w_i² = ∑ i, ∑ j ≠ i, w_i w_j
  have hlo_ident : S ^ 2 - ∑ i, w i ^ 2
      = ∑ i : Fin N, ∑ j : Fin N, if i = j then (0 : ℝ) else w i * w j := by
    have hS2 : S ^ 2 = ∑ i : Fin N, ∑ j : Fin N, w i * w j := by
      dsimp only [S]; rw [sq, Finset.sum_mul]
      refine Finset.sum_congr rfl fun i _ => Finset.mul_sum _ _ _
    have hdiag : ∑ i : Fin N, w i ^ 2 = ∑ i : Fin N, ∑ j : Fin N, if i = j then w i * w j else 0 := by
      refine Finset.sum_congr rfl fun i _ => by simp [sq]
    rw [hS2, hdiag, ← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun j _ => by split_ifs <;> ring
  have hlo : 1 ≤ empiricalESS w := by
    unfold empiricalESS
    rw [one_le_div hsq_pos]
    have hnn : 0 ≤ ∑ i : Fin N, ∑ j : Fin N, if i = j then (0 : ℝ) else w i * w j :=
      Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => by
        split_ifs; exact le_rfl; exact mul_nonneg (hw0 i) (hw0 j)
    linarith [hlo_ident]
  have hhi : empiricalESS w ≤ (N : ℝ) := by
    unfold empiricalESS
    rw [div_le_iff₀ hsq_pos]
    have hnn : 0 ≤ ∑ i, (w i - S / (N : ℝ)) ^ 2 := Finset.sum_nonneg fun i _ => sq_nonneg _
    have h1 : S ^ 2 / (N : ℝ) ≤ ∑ i, w i ^ 2 := by linarith [hcs_ident]
    have h2 := (div_le_iff₀ hN_pos).mp h1
    dsimp only [S] at h2; linarith
  have hS_ne : S ≠ 0 := ne_of_gt hS
  have hcv2_eq : 1 + cv2 = (N : ℝ) * (∑ i, w i ^ 2) / S ^ 2 := by
    dsimp only [cv2]
    have hpt : ∀ i, (w i / (S / (N : ℝ)) - 1) ^ 2
        = ((N : ℝ) ^ 2 / S ^ 2) * (w i - S / (N : ℝ)) ^ 2 := fun i => by
      field_simp [hS_ne, ne_of_gt hN_pos]
    simp_rw [hpt, ← Finset.mul_sum, hcs_ident]
    field_simp [hS_ne, ne_of_gt hN_pos]; ring
  have hess_cv : empiricalESS w = (N : ℝ) / (1 + cv2) := by
    rw [hcv2_eq]; unfold empiricalESS
    have hSeq : ∑ i, w i = S := rfl
    rw [hSeq]
    field_simp [hS_ne, ne_of_gt hN_pos, ne_of_gt hsq_pos]
  have hhi_iff : empiricalESS w = (N : ℝ) ↔ ∀ i, w i = S / (N : ℝ) := by
    unfold empiricalESS
    rw [div_eq_iff (ne_of_gt hsq_pos)]
    constructor
    · intro heq i
      have hsum0 : ∑ j, (w j - S / (N : ℝ)) ^ 2 = 0 := by
        rw [hcs_ident]
        have : S ^ 2 / (N : ℝ) = ∑ j, w j ^ 2 := by
          rw [div_eq_iff (ne_of_gt hN_pos)]; linarith
        linarith
      have hterm0 : (w i - S / (N : ℝ)) ^ 2 = 0 :=
        le_antisymm
          (by
            have := Finset.single_le_sum (f := fun j => (w j - S / (N : ℝ)) ^ 2)
              (fun j _ => sq_nonneg _) (Finset.mem_univ i)
            linarith)
          (sq_nonneg _)
      exact sub_eq_zero.mp (sq_eq_zero_iff.mp hterm0)
    · intro hunif
      have hsum0 : ∑ j, (w j - S / (N : ℝ)) ^ 2 = 0 :=
        Finset.sum_eq_zero fun j _ => by rw [hunif j, sub_self, zero_pow two_ne_zero]
      have : S ^ 2 / (N : ℝ) = ∑ j, w j ^ 2 := by linarith [hcs_ident]
      have hmul := (div_eq_iff (ne_of_gt hN_pos)).mp this
      linarith
  have hlo_iff : empiricalESS w = 1 ↔ ∃ i₀ : Fin N, ∀ j, j ≠ i₀ → w j = 0 := by
    unfold empiricalESS
    rw [div_eq_one_iff_eq (ne_of_gt hsq_pos)]
    constructor
    · intro heq
      have hzero : ∑ i : Fin N, ∑ j : Fin N, (if i = j then (0 : ℝ) else w i * w j) = 0 := by
        linarith [hlo_ident]
      have hex : ∃ i₀ : Fin N, 0 < w i₀ := by
        by_contra hall; push Not at hall
        have hz : ∀ i, w i = 0 := fun i => le_antisymm (hall i) (hw0 i)
        linarith [Finset.sum_eq_zero (s := Finset.univ) fun i _ => hz i]
      obtain ⟨i₀, hi₀⟩ := hex
      refine ⟨i₀, fun j hj => ?_⟩
      have hrow_nn : ∀ i : Fin N, 0 ≤ ∑ k : Fin N, if i = k then (0 : ℝ) else w i * w k :=
        fun i => Finset.sum_nonneg fun k _ => by
          split_ifs; exact le_rfl; exact mul_nonneg (hw0 i) (hw0 k)
      have hrow0 : ∑ k : Fin N, (if i₀ = k then (0 : ℝ) else w i₀ * w k) = 0 :=
        le_antisymm
          (by
            have := Finset.single_le_sum (fun i _ => hrow_nn i) (Finset.mem_univ i₀)
            linarith)
          (hrow_nn i₀)
      have hterm0 : (if i₀ = j then (0 : ℝ) else w i₀ * w j) = 0 :=
        le_antisymm
          (by
            have := Finset.single_le_sum (f := fun k => if i₀ = k then (0 : ℝ) else w i₀ * w k)
              (fun k _ => by split_ifs; exact le_rfl; exact mul_nonneg (hw0 i₀) (hw0 k))
              (Finset.mem_univ j)
            linarith)
          (by split_ifs; exact le_rfl; exact mul_nonneg (hw0 i₀) (hw0 j))
      simp only [Ne.symm hj, ↓reduceIte] at hterm0
      exact (mul_eq_zero.mp hterm0).resolve_left (ne_of_gt hi₀)
    · rintro ⟨i₀, hi₀⟩
      have hS_eq : ∑ i, w i = w i₀ := by
        rw [Finset.sum_eq_single i₀]
        · intro j _ hj; exact hi₀ j hj
        · intro h; exact absurd (Finset.mem_univ i₀) h
      have hsq_eq : ∑ i, w i ^ 2 = w i₀ ^ 2 := by
        rw [Finset.sum_eq_single i₀]
        · intro j _ hj; rw [hi₀ j hj, zero_pow two_ne_zero]
        · intro h; exact absurd (Finset.mem_univ i₀) h
      rw [hS_eq, hsq_eq]
  exact ⟨⟨hlo, hhi⟩, hess_cv, hhi_iff, hlo_iff⟩

/-! ### Part 3: Chi-square / Rényi-2 tensorization for product laws -/

/-- Product trajectory distribution `P^⊗T(x) = ∏ t, P_t(x t)`. -/
def prodLaw {α : Type*} (T : ℕ) (P : Fin T → α → ℝ) (xs : Fin T → α) : ℝ :=
  ∏ t : Fin T, P t (xs t)

/-- **Theorem 3 (Chi-square and Rényi-2 tensorization for product laws)**:
For any horizon `T`, positive step proposals `P_t > 0`, and step targets `Q_t ≥ 0`
(`∑_x P_t(x) = ∑_x Q_t(x) = 1`):
1. `1 + χ²(Q^⊗T ‖ P^⊗T) = ∏ t, (1 + χ²(Q_t ‖ P_t))`,
2. `D_2(Q^⊗T ‖ P^⊗T) = ∑ t, D_2(Q_t ‖ P_t)`,
3. `relESS(Q^⊗T ‖ P^⊗T) = ∏ t, relESS(Q_t ‖ P_t) = exp(-∑ t, D_2(Q_t ‖ P_t))`,
4. If every step satisfies `D_2(Q_t ‖ P_t) ≥ δ`, then `relESS(Q^⊗T ‖ P^⊗T) ≤ exp(-δ * T)`. -/
theorem product_law_chi2_tensorization {α : Type*} [Fintype α] (T : ℕ)
    {P Q : Fin T → α → ℝ}
    (hP : ∀ t x, 0 < P t x) (hP1 : ∀ t, ∑ x, P t x = 1)
    (hQ1 : ∀ t, ∑ x, Q t x = 1) :
    (1 + finChi2 (prodLaw T Q) (prodLaw T P) = ∏ t : Fin T, (1 + finChi2 (Q t) (P t)))
      ∧ finRenyi2 (prodLaw T Q) (prodLaw T P) = ∑ t : Fin T, finRenyi2 (Q t) (P t)
      ∧ finRelESS (prodLaw T Q) (prodLaw T P) = Real.exp (-∑ t : Fin T, finRenyi2 (Q t) (P t))
      ∧ (∀ δ : ℝ, (∀ t : Fin T, δ ≤ finRenyi2 (Q t) (P t)) →
          finRelESS (prodLaw T Q) (prodLaw T P) ≤ Real.exp (-δ * (T : ℝ))) := by
  have hP_prod_pos : ∀ xs : Fin T → α, 0 < prodLaw T P xs := fun xs =>
    Finset.prod_pos fun t _ => hP t (xs t)
  have hP_prod_sum : ∑ xs : Fin T → α, prodLaw T P xs = 1 := by
    simp only [prodLaw, ← Fintype.prod_sum, hP1, Finset.prod_const_one]
  have hQ_prod_sum : ∑ xs : Fin T → α, prodLaw T Q xs = 1 := by
    simp only [prodLaw, ← Fintype.prod_sum, hQ1, Finset.prod_const_one]
  have h1chi2_step : ∀ t : Fin T, 1 + finChi2 (Q t) (P t) = ∑ x, Q t x ^ 2 / P t x := by
    intro t
    unfold finChi2
    have hpt : ∀ x, P t x * (Q t x / P t x - 1) ^ 2 = Q t x ^ 2 / P t x - 2 * Q t x + P t x :=
      fun x => by field_simp [ne_of_gt (hP t x)]; ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hQ1 t, hP1 t]
    ring
  have h1chi2_prod : 1 + finChi2 (prodLaw T Q) (prodLaw T P)
      = ∑ xs : Fin T → α, prodLaw T Q xs ^ 2 / prodLaw T P xs := by
    unfold finChi2
    have hpt : ∀ xs : Fin T → α,
        prodLaw T P xs * (prodLaw T Q xs / prodLaw T P xs - 1) ^ 2
          = prodLaw T Q xs ^ 2 / prodLaw T P xs - 2 * prodLaw T Q xs + prodLaw T P xs :=
      fun xs => by field_simp [ne_of_gt (hP_prod_pos xs)]; ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      hQ_prod_sum, hP_prod_sum]
    ring
  have hsum_factor : ∑ xs : Fin T → α, prodLaw T Q xs ^ 2 / prodLaw T P xs
      = ∏ t : Fin T, ∑ x, Q t x ^ 2 / P t x := by
    have hpt : ∀ xs : Fin T → α, prodLaw T Q xs ^ 2 / prodLaw T P xs
        = ∏ t : Fin T, (Q t (xs t) ^ 2 / P t (xs t)) := fun xs => by
      unfold prodLaw
      rw [← Finset.prod_pow, ← Finset.prod_div_distrib]
    simp_rw [hpt]
    exact (Fintype.prod_sum (fun t x => Q t x ^ 2 / P t x)).symm
  have hchi2_fact : 1 + finChi2 (prodLaw T Q) (prodLaw T P)
      = ∏ t : Fin T, (1 + finChi2 (Q t) (P t)) := by
    rw [h1chi2_prod, hsum_factor]
    refine Finset.prod_congr rfl fun t _ => (h1chi2_step t).symm
  have hstep_pos : ∀ t : Fin T, 0 < ∑ x, Q t x ^ 2 / P t x := fun t => by
    rw [← h1chi2_step t]
    have hnn : 0 ≤ finChi2 (Q t) (P t) :=
      Finset.sum_nonneg fun x _ => mul_nonneg (le_of_lt (hP t x)) (sq_nonneg _)
    linarith
  have hrenyi_sum : finRenyi2 (prodLaw T Q) (prodLaw T P)
      = ∑ t : Fin T, finRenyi2 (Q t) (P t) := by
    unfold finRenyi2
    rw [hsum_factor, Real.log_prod (fun t _ => ne_of_gt (hstep_pos t))]
  have hess_exp : finRelESS (prodLaw T Q) (prodLaw T P)
      = Real.exp (-∑ t : Fin T, finRenyi2 (Q t) (P t)) := by
    rw [← hrenyi_sum]
    unfold finRelESS finRenyi2
    have hpos : 0 < ∑ xs : Fin T → α, prodLaw T Q xs ^ 2 / prodLaw T P xs := by
      rw [hsum_factor]; exact Finset.prod_pos fun t _ => hstep_pos t
    rw [Real.exp_neg, Real.exp_log hpos]
  have hdecay : ∀ δ : ℝ, (∀ t : Fin T, δ ≤ finRenyi2 (Q t) (P t)) →
      finRelESS (prodLaw T Q) (prodLaw T P) ≤ Real.exp (-δ * (T : ℝ)) := by
    intro δ hδ
    rw [hess_exp]
    apply Real.exp_le_exp.mpr
    have hsum_ge : δ * (T : ℝ) ≤ ∑ t : Fin T, finRenyi2 (Q t) (P t) := by
      calc δ * (T : ℝ) = ∑ _t : Fin T, δ := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]; ring
        _ ≤ ∑ t : Fin T, finRenyi2 (Q t) (P t) := Finset.sum_le_sum fun t _ => hδ t
    linarith
  exact ⟨hchi2_fact, hrenyi_sum, hess_exp, hdecay⟩

/-! ### Part 4: Finite-sample importance-sampling lower bound from KL and varentropy -/

/-- **Theorem 4 (Finite-sample `L¹` lower bound for importance sampling; cf. Chatterjee–Diaconis 2018)**:
For any finite proposal `p > 0`, target `q ≥ 0` (`∑ p = ∑ q = 1`), sample size `N ≥ 1`, and
deviation `t > 0`, let `L = exp(KL(q ‖ p) - t)`, let `A_L = {x | L ≤ q(x) / p(x)}` be the
typical target set, let `V_q = Var_q(x ↦ ln(q(x) / p(x)))` be the varentropy under `q`, and let
`Ẑ_N(xs) = (1 / N) * ∑ i, (q (xs i) / p (xs i)) * 1_{A_L}(xs i)` be the `N`-sample importance
estimator of `Q(A_L)`. Then:
1. `Q(A_L) ≥ 1 - V_q / t²` (Chebyshev under `q`),
2. `P^⊗N(∀ i, xs i ∉ A_L) ≥ 1 - N * exp(t - KL(q ‖ p))` (Markov + Bernoulli),
3. `E_{P^⊗N}[|Ẑ_N - Q(A_L)|] ≥ max(0, 1 - V_q / t²) * max(0, 1 - N * exp(t - KL(q ‖ p)))`,
   In particular, if `N` is small compared with `exp(KL(q ‖ p) - t)` and `t² > V_q`, the `L¹`
   error of this estimator of `Q(A_L)` is bounded below by a positive constant. This is a Chebyshev
   argument for one specific estimand, not Chatterjee–Diaconis's Theorem 1.1. -/
theorem finite_sample_is_l1_lower_bound {α : Type*} [Fintype α] [DecidableEq α]
    {p q : α → ℝ} (hp : ∀ x, 0 < p x) (hp1 : ∑ x, p x = 1)
    (hq0 : ∀ x, 0 ≤ q x) (hq1 : ∑ x, q x = 1)
    (N : ℕ) {t : ℝ} (ht : 0 < t) :
    let L : ℝ := Real.exp (finKL q p - t)
    let inA : α → Prop := fun x => L ≤ q x / p x
    let Q_A : ℝ := ∑ x, if inA x then q x else 0
    let V_q : ℝ := finVar q (fun x => Real.log (q x / p x))
    let Zhat : (Fin N → α) → ℝ := fun xs =>
      (1 / (N : ℝ)) * ∑ i : Fin N, if inA (xs i) then q (xs i) / p (xs i) else 0
    (1 - V_q / t ^ 2 ≤ Q_A)
      ∧ (1 - (N : ℝ) * Real.exp (t - finKL q p)
          ≤ ∑ xs : Fin N → α, if (∀ i : Fin N, ¬inA (xs i)) then iidLaw N p xs else 0)
      ∧ (max 0 (1 - V_q / t ^ 2) * max 0 (1 - (N : ℝ) * Real.exp (t - finKL q p))
          ≤ finMean (iidLaw N p) (fun xs => |Zhat xs - Q_A|)) := by
  classical
  intro L inA Q_A V_q Zhat
  have hL_pos : 0 < L := Real.exp_pos _
  -- 1. Chebyshev under q on f(x) = ln(q x / p x) whose q-mean is KL(q ‖ p)!
  have hmean_log : finMean q (fun x => Real.log (q x / p x)) = finKL q p := rfl
  have hQA_ge : 1 - V_q / t ^ 2 ≤ Q_A := by
    have hcomp : 1 - Q_A = ∑ x, if ¬inA x then q x else 0 := by
      have hsplit : ∑ x, q x = (∑ x, if inA x then q x else 0) + ∑ x, if ¬inA x then q x else 0 := by
        rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun x _ => by split_ifs <;> ring
      dsimp only [Q_A]; linarith [hq1]
    have hcheb : (∑ x, if ¬inA x then q x else 0) * t ^ 2 ≤ V_q := by
      rw [Finset.sum_mul]
      dsimp only [V_q]; unfold finVar
      rw [hmean_log]
      refine Finset.sum_le_sum fun x _ => ?_
      split_ifs with hin
      · rw [zero_mul]
        exact mul_nonneg (hq0 x) (sq_nonneg _)
      · by_cases hqz : q x = 0
        · simp [hqz]
        · have hqpos : 0 < q x := lt_of_le_of_ne (hq0 x) (Ne.symm hqz)
          have hlt : q x / p x < L := not_le.mp hin
          have hlog_lt : Real.log (q x / p x) < finKL q p - t := by
            have := Real.log_lt_log (div_pos hqpos (hp x)) hlt
            rwa [Real.log_exp] at this
          have hsq : t ^ 2 ≤ (Real.log (q x / p x) - finKL q p) ^ 2 := by nlinarith
          exact mul_le_mul_of_nonneg_left hsq (hq0 x)
    have hdiv : ∑ x, (if ¬inA x then q x else 0) ≤ V_q / t ^ 2 :=
      (le_div_iff₀ (sq_pos_of_pos ht)).mpr hcheb
    linarith
  -- 2. Markov under p: P(A_L) ≤ Q(A_L) / L ≤ 1 / L = exp(t - KL)
  let P_A : ℝ := ∑ x, if inA x then p x else 0
  have hPA_nn : 0 ≤ P_A := Finset.sum_nonneg fun x _ => by split_ifs; exact le_of_lt (hp x); exact le_rfl
  have hPA_le1 : P_A ≤ 1 := by
    have : P_A ≤ ∑ x, p x := Finset.sum_le_sum fun x _ => by
      split_ifs; exact le_rfl; exact le_of_lt (hp x)
    linarith [hp1]
  have hPA_markov : P_A ≤ Real.exp (t - finKL q p) := by
    have hLPA : L * P_A ≤ Q_A := by
      dsimp only [P_A, Q_A]; rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun x _ => ?_
      split_ifs with hin
      · have : L * p x ≤ q x := (le_div_iff₀ (hp x)).mp hin
        exact this
      · rw [mul_zero]
    have hQA_le1 : Q_A ≤ 1 := by
      have : Q_A ≤ ∑ x, q x := Finset.sum_le_sum fun x _ => by
        split_ifs; exact le_rfl; exact hq0 x
      linarith [hq1]
    have h1 : P_A ≤ 1 / L := (le_div_iff₀ hL_pos).mpr (by linarith)
    have h2 : 1 / L = Real.exp (t - finKL q p) := by
      dsimp only [L]; rw [one_div, ← Real.exp_neg]; congr 1; ring
    linarith
  -- Probability of zero hits in N i.i.d. draws is (1 - P_A)^N ≥ 1 - N * P_A
  have hmiss_eq : (∑ xs : Fin N → α, if (∀ i : Fin N, ¬inA (xs i)) then iidLaw N p xs else 0)
      = (1 - P_A) ^ N := by
    have hfactor : ∀ xs : Fin N → α,
        (if (∀ i : Fin N, ¬inA (xs i)) then iidLaw N p xs else 0)
          = ∏ i : Fin N, (if ¬inA (xs i) then p (xs i) else 0) := fun xs => by
      by_cases hall : ∀ i : Fin N, ¬inA (xs i)
      · simp [hall, iidLaw]
      · simp only [hall, ↓reduceIte]; push Not at hall
        obtain ⟨i₀, hi₀⟩ := hall
        symm
        exact Finset.prod_eq_zero (Finset.mem_univ i₀) (by simp [hi₀])
    simp_rw [hfactor]
    rw [(Fintype.prod_sum (fun (_ : Fin N) (x : α) => if ¬inA x then p x else 0)).symm]
    have hcomp_p : ∑ x, (if ¬inA x then p x else 0) = 1 - P_A := by
      have hsplit : ∑ x, p x = P_A + ∑ x, if ¬inA x then p x else 0 := by
        dsimp only [P_A]; rw [← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun x _ => by split_ifs <;> ring
      linarith [hp1]
    simp_rw [hcomp_p, Finset.prod_const, Finset.card_univ, Fintype.card_fin]
  have hbern : ∀ (m : ℕ) (u : ℝ), 0 ≤ u → u ≤ 1 → 1 - (m : ℝ) * u ≤ (1 - u) ^ m := by
    intro m u hu0 hu1
    induction m with
    | zero => simp
    | succ m ih =>
      rw [pow_succ, Nat.cast_succ]
      have h1 : (1 - (m : ℝ) * u) * (1 - u) ≤ (1 - u) ^ m * (1 - u) :=
        mul_le_mul_of_nonneg_right ih (by linarith)
      have h2 : (1 - (m : ℝ) * u) * (1 - u) = 1 - ((m : ℝ) + 1) * u + (m : ℝ) * u ^ 2 := by ring
      have hnn : 0 ≤ (m : ℝ) * u ^ 2 := by positivity
      linarith
  have hmiss_ge : 1 - (N : ℝ) * Real.exp (t - finKL q p)
      ≤ ∑ xs : Fin N → α, if (∀ i : Fin N, ¬inA (xs i)) then iidLaw N p xs else 0 := by
    rw [hmiss_eq]
    have h1 := hbern N P_A hPA_nn hPA_le1
    have h2 : (N : ℝ) * P_A ≤ (N : ℝ) * Real.exp (t - finKL q p) :=
      mul_le_mul_of_nonneg_left hPA_markov (Nat.cast_nonneg N)
    linarith
  -- 3. L¹ lower bound: on the zero-hit event, Zhat xs = 0 so |Zhat xs - Q_A| = Q_A!
  have hQA_nn : 0 ≤ Q_A := Finset.sum_nonneg fun x _ => by split_ifs; exact hq0 x; exact le_rfl
  have hl1 : Q_A * (∑ xs : Fin N → α, if (∀ i : Fin N, ¬inA (xs i)) then iidLaw N p xs else 0)
      ≤ finMean (iidLaw N p) (fun xs => |Zhat xs - Q_A|) := by
    rw [Finset.mul_sum]
    unfold finMean
    refine Finset.sum_le_sum fun xs _ => ?_
    have hp_xs : 0 ≤ iidLaw N p xs := iidLaw_nonneg N (fun x => le_of_lt (hp x)) xs
    split_ifs with hmiss
    · have hz : Zhat xs = 0 := by
        dsimp only [Zhat]
        have hsum0 : ∑ i : Fin N, (if inA (xs i) then q (xs i) / p (xs i) else 0) = 0 :=
          Finset.sum_eq_zero fun i _ => by simp [hmiss i]
        rw [hsum0, mul_zero]
      dsimp only
      rw [hz, zero_sub, abs_neg, abs_of_nonneg hQA_nn]; linarith
    · rw [mul_zero]
      exact mul_nonneg hp_xs (abs_nonneg _)
  have hfinal : max 0 (1 - V_q / t ^ 2) * max 0 (1 - (N : ℝ) * Real.exp (t - finKL q p))
      ≤ finMean (iidLaw N p) (fun xs => |Zhat xs - Q_A|) := by
    have h1 : max 0 (1 - V_q / t ^ 2) ≤ Q_A := max_le hQA_nn hQA_ge
    have hmiss_nn : 0 ≤ ∑ xs : Fin N → α, if (∀ i : Fin N, ¬inA (xs i)) then iidLaw N p xs else 0 :=
      Finset.sum_nonneg fun xs _ => by
        split_ifs; exact iidLaw_nonneg N (fun x => le_of_lt (hp x)) xs; exact le_rfl
    have h2 : max 0 (1 - (N : ℝ) * Real.exp (t - finKL q p))
        ≤ ∑ xs : Fin N → α, if (∀ i : Fin N, ¬inA (xs i)) then iidLaw N p xs else 0 :=
      max_le hmiss_nn hmiss_ge
    exact le_trans (mul_le_mul h1 h2 (le_max_left _ _) hQA_nn) hl1
  exact ⟨hQA_ge, hmiss_ge, hfinal⟩

/-! ### Part 5: Rényi-2 bound along a Gibbs tempering curve and Cauchy–Schwarz schedule bound -/

/-- **Theorem 5 (Rényi-2 bound along Gibbs tempering and schedule lower bound)**:
For any finite base distribution `p₀ > 0` (`∑ p₀ = 1`), potential/energy `U : α → ℝ`, and
Gibbs tempering curve `P_γ = gibbsTilt p₀ (-U) γ` with variance uniformly bounded by `V`
(`∀ γ, Var_{P_γ}(U) ≤ V`):
1. **Per-step Rényi-2 bound:** For any `γ ∈ ℝ` and step `Δ ≥ 0`,
   `D_2(P_{γ + Δ} ‖ P_γ) ≤ V * Δ²`,
2. **Annealing collapse:** For any `T ≥ 1` steps `0 = β_0, β_1, ..., β_T = β` with uniform
   spacing `Δ = β / T` (`β ≥ 0`), per-step Rényi-2 cost is `≤ V β² / T²` and cumulative
   Rényi-2 cost across all `T` bridges is `≤ V β² / T`,
3. **Cauchy–Schwarz lower bound for schedule cost** (attainment is `inverse_variance_schedule_unique_optimum`):
   For any positive weights `v : Fin T → ℝ` (`v t > 0`) and steps `Δ : Fin T → ℝ` summing to `β`,
   `β² / (∑ t, (v t)⁻¹) ≤ ∑ t, v t * Δ t ^ 2`. -/
theorem tempering_renyi2_variance_bound {α : Type*} [Fintype α]
    {p₀ : α → ℝ} (hp0 : ∀ x, 0 < p₀ x) (hp1 : ∑ x, p₀ x = 1)
    (U : α → ℝ) {V : ℝ} (hV : ∀ γ : ℝ, finVar (gibbsTilt p₀ (fun x => -U x) γ) U ≤ V) :
    (∀ γ Δ : ℝ, 0 ≤ Δ →
      finRenyi2 (gibbsTilt p₀ (fun x => -U x) (γ + Δ)) (gibbsTilt p₀ (fun x => -U x) γ)
        ≤ V * Δ ^ 2)
    ∧ (∀ (T : ℕ), 0 < T → ∀ β : ℝ, 0 ≤ β →
        ∑ k : Fin T,
          finRenyi2
            (gibbsTilt p₀ (fun x => -U x) (((k : ℕ) + 1 : ℝ) * (β / (T : ℝ))))
            (gibbsTilt p₀ (fun x => -U x) (((k : ℕ) : ℝ) * (β / (T : ℝ))))
          ≤ V * β ^ 2 / (T : ℝ))
    ∧ (∀ (T : ℕ) (v Δ : Fin T → ℝ) (β : ℝ),
        (∀ t, 0 < v t) → (∑ t, Δ t = β) →
        β ^ 2 / (∑ t, (v t)⁻¹) ≤ ∑ t, v t * Δ t ^ 2) := by
  let g_fn : α → ℝ := fun x => -U x
  have hM_pos : ∀ γ : ℝ, 0 < finMGF p₀ g_fn γ := fun γ => by
    unfold finMGF
    have hne : Nonempty α := by
      by_contra h
      have : IsEmpty α := not_nonempty_iff.mp h
      simp at hp1
    obtain ⟨x₀⟩ := hne
    exact Finset.sum_pos' (fun x _ => mul_nonneg (le_of_lt (hp0 x)) (le_of_lt (Real.exp_pos _)))
      ⟨x₀, Finset.mem_univ x₀, mul_pos (hp0 x₀) (Real.exp_pos _)⟩
  -- Key identity: D_2(P_{γ+Δ} ‖ P_γ) = Λ(γ + 2Δ) + Λ(γ) - 2 Λ(γ + Δ)
  have hrenyi_cgf : ∀ γ Δ : ℝ,
      finRenyi2 (gibbsTilt p₀ g_fn (γ + Δ)) (gibbsTilt p₀ g_fn γ)
        = finCGF p₀ g_fn (γ + 2 * Δ) + finCGF p₀ g_fn γ - 2 * finCGF p₀ g_fn (γ + Δ) := by
    intro γ Δ
    unfold finRenyi2 finCGF gibbsTilt
    have hsum : ∑ x, (p₀ x * Real.exp ((γ + Δ) * g_fn x) / finMGF p₀ g_fn (γ + Δ)) ^ 2
          / (p₀ x * Real.exp (γ * g_fn x) / finMGF p₀ g_fn γ)
        = finMGF p₀ g_fn (γ + 2 * Δ) * finMGF p₀ g_fn γ / finMGF p₀ g_fn (γ + Δ) ^ 2 := by
      have hpt : ∀ x,
          (p₀ x * Real.exp ((γ + Δ) * g_fn x) / finMGF p₀ g_fn (γ + Δ)) ^ 2
            / (p₀ x * Real.exp (γ * g_fn x) / finMGF p₀ g_fn γ)
          = (p₀ x * Real.exp ((γ + 2 * Δ) * g_fn x))
              * (finMGF p₀ g_fn γ / finMGF p₀ g_fn (γ + Δ) ^ 2) := fun x => by
        have hexp : Real.exp ((γ + Δ) * g_fn x) ^ 2
            = Real.exp (γ * g_fn x) * Real.exp ((γ + 2 * Δ) * g_fn x) := by
          rw [sq, ← Real.exp_add, ← Real.exp_add]; congr 1; ring
        have h1 := ne_of_gt (hp0 x)
        have h2 := ne_of_gt (Real.exp_pos (γ * g_fn x))
        have h3 := ne_of_gt (hM_pos γ)
        have h4 := ne_of_gt (hM_pos (γ + Δ))
        rw [div_pow, mul_pow, hexp]
        field_simp [h1, h2, h3, h4]
      simp_rw [hpt, ← Finset.sum_mul]
      unfold finMGF
      field_simp [ne_of_gt (hM_pos (γ + Δ))]
    rw [hsum,
      Real.log_div (ne_of_gt (mul_pos (hM_pos (γ + 2 * Δ)) (hM_pos γ)))
        (ne_of_gt (sq_pos_of_pos (hM_pos (γ + Δ)))),
      Real.log_mul (ne_of_gt (hM_pos (γ + 2 * Δ))) (ne_of_gt (hM_pos γ)),
      Real.log_pow]
    push_cast; ring
  -- Second derivative of CGF is Var_{P_γ}(g_fn) = Var_{P_γ}(U) ≤ V
  have hvar_neg : ∀ γ : ℝ, finVar (gibbsTilt p₀ g_fn γ) g_fn = finVar (gibbsTilt p₀ g_fn γ) U := by
    intro γ
    unfold finVar finMean
    have hmean_neg : ∑ x, gibbsTilt p₀ g_fn γ x * g_fn x = -(∑ x, gibbsTilt p₀ g_fn γ x * U x) := by
      dsimp only [g_fn]; simp_rw [mul_neg, Finset.sum_neg_distrib]
    rw [hmean_neg]
    refine Finset.sum_congr rfl fun x _ => by dsimp only [g_fn]; ring
  have hstep_bound : ∀ γ Δ : ℝ, 0 ≤ Δ →
      finRenyi2 (gibbsTilt p₀ g_fn (γ + Δ)) (gibbsTilt p₀ g_fn γ) ≤ V * Δ ^ 2 := by
    intro γ Δ hΔ
    rw [hrenyi_cgf]
    -- Apply MVT to Φ(s) = V * s² - (Λ(c + s) + Λ(c - s) - 2 Λ(c)) with c = γ + Δ!
    let c : ℝ := γ + Δ
    let Φ : ℝ → ℝ := fun s =>
      V * s ^ 2 - (finCGF p₀ g_fn (c + s) + finCGF p₀ g_fn (c - s) - 2 * finCGF p₀ g_fn c)
    let Φ' : ℝ → ℝ := fun s =>
      2 * V * s - (finMean (gibbsTilt p₀ g_fn (c + s)) g_fn - finMean (gibbsTilt p₀ g_fn (c - s)) g_fn)
    have hΦ_deriv : ∀ s : ℝ, HasDerivAt Φ (Φ' s) s := fun s => by
      have h1 : HasDerivAt (fun u : ℝ => V * u ^ 2) (2 * V * s) s := by
        convert ((hasDerivAt_pow 2 s).const_mul V) using 1; ring
      have h2 : HasDerivAt (fun u : ℝ => finCGF p₀ g_fn (c + u))
          (finMean (gibbsTilt p₀ g_fn (c + s)) g_fn) s := by
        have hf := (gibbs_fluctuation_dissipation (g := g_fn) (u := g_fn) hp0 hp1 (c + s)).1
        have hcomp := hf.comp s ((hasDerivAt_id' s).const_add c)
        simpa [Function.comp_def] using hcomp
      have h3 : HasDerivAt (fun u : ℝ => finCGF p₀ g_fn (c - u))
          (-finMean (gibbsTilt p₀ g_fn (c - s)) g_fn) s := by
        have hf := (gibbs_fluctuation_dissipation (g := g_fn) (u := g_fn) hp0 hp1 (c - s)).1
        have hcomp := hf.comp s ((hasDerivAt_id' s).const_sub c)
        simpa [Function.comp_def] using hcomp
      have hsub := ((h2.add h3).sub_const (2 * finCGF p₀ g_fn c))
      convert h1.sub hsub using 1
    have hΦ'_deriv : ∀ s : ℝ, HasDerivAt Φ'
        (2 * V - (finVar (gibbsTilt p₀ g_fn (c + s)) g_fn + finVar (gibbsTilt p₀ g_fn (c - s)) g_fn)) s :=
      fun s => by
        have h1 : HasDerivAt (fun u : ℝ => 2 * V * u) (2 * V) s := by
          simpa using (hasDerivAt_id' s).const_mul (2 * V)
        have h2 : HasDerivAt (fun u : ℝ => finMean (gibbsTilt p₀ g_fn (c + u)) g_fn)
            (finVar (gibbsTilt p₀ g_fn (c + s)) g_fn) s := by
          have hf := (gibbs_fluctuation_dissipation (g := g_fn) (u := g_fn) hp0 hp1 (c + s)).2.2.1
          have hcomp := hf.comp s ((hasDerivAt_id' s).const_add c)
          simpa [Function.comp_def] using hcomp
        have h3 : HasDerivAt (fun u : ℝ => finMean (gibbsTilt p₀ g_fn (c - u)) g_fn)
            (-finVar (gibbsTilt p₀ g_fn (c - s)) g_fn) s := by
          have hf := (gibbs_fluctuation_dissipation (g := g_fn) (u := g_fn) hp0 hp1 (c - s)).2.2.1
          have hcomp := hf.comp s ((hasDerivAt_id' s).const_sub c)
          simpa [Function.comp_def] using hcomp
        convert h1.sub (h2.sub h3) using 1; ring
    have hΦ'_nn : ∀ s : ℝ, 0 ≤ s → 0 ≤ Φ' s := by
      intro s hs
      have hmono : MonotoneOn Φ' (Set.Ici 0) :=
        monotoneOn_of_deriv_nonneg (convex_Ici 0)
          (fun u _ => (hΦ'_deriv u).continuousAt.continuousWithinAt)
          (fun u _ => (hΦ'_deriv u).differentiableAt.differentiableWithinAt)
          (fun u _ => by
            rw [(hΦ'_deriv u).deriv, hvar_neg, hvar_neg]
            linarith [hV (c + u), hV (c - u)])
      have h0 : Φ' 0 = 0 := by dsimp only [Φ']; simp
      rw [← h0]
      exact hmono (Set.mem_Ici.mpr le_rfl) hs hs
    have hΦ_mono : MonotoneOn Φ (Set.Ici 0) :=
      monotoneOn_of_deriv_nonneg (convex_Ici 0)
        (fun u _ => (hΦ_deriv u).continuousAt.continuousWithinAt)
        (fun u _ => (hΦ_deriv u).differentiableAt.differentiableWithinAt)
        (fun u hu => by
          rw [(hΦ_deriv u).deriv]
          exact hΦ'_nn u (le_of_lt (by simpa using hu)))
    have hΦ0 : Φ 0 = 0 := by dsimp only [Φ]; simp; ring
    have hΦΔ : 0 ≤ Φ Δ := by
      rw [← hΦ0]; exact hΦ_mono (Set.mem_Ici.mpr le_rfl) hΔ hΔ
    dsimp only [Φ, c] at hΦΔ
    have h1 : γ + Δ + Δ = γ + 2 * Δ := by ring
    have h2 : γ + Δ - Δ = γ := by ring
    rw [h1, h2] at hΦΔ
    linarith
  have hbridge : ∀ (T : ℕ), 0 < T → ∀ β : ℝ, 0 ≤ β →
      ∑ k : Fin T,
        finRenyi2
          (gibbsTilt p₀ g_fn (((k : ℕ) + 1 : ℝ) * (β / (T : ℝ))))
          (gibbsTilt p₀ g_fn (((k : ℕ) : ℝ) * (β / (T : ℝ))))
        ≤ V * β ^ 2 / (T : ℝ) := by
    intro T hT β hβ
    have hT_pos : (0 : ℝ) < (T : ℝ) := Nat.cast_pos.mpr hT
    have hstep : ∀ k : Fin T,
        finRenyi2
          (gibbsTilt p₀ g_fn (((k : ℕ) + 1 : ℝ) * (β / (T : ℝ))))
          (gibbsTilt p₀ g_fn (((k : ℕ) : ℝ) * (β / (T : ℝ))))
        ≤ V * (β / (T : ℝ)) ^ 2 := fun k => by
      have heq : ((k : ℕ) + 1 : ℝ) * (β / (T : ℝ))
          = ((k : ℕ) : ℝ) * (β / (T : ℝ)) + (β / (T : ℝ)) := by ring
      rw [heq]
      exact hstep_bound (((k : ℕ) : ℝ) * (β / (T : ℝ))) (β / (T : ℝ)) (div_nonneg hβ (le_of_lt hT_pos))
    calc ∑ k : Fin T,
          finRenyi2
            (gibbsTilt p₀ g_fn (((k : ℕ) + 1 : ℝ) * (β / (T : ℝ))))
            (gibbsTilt p₀ g_fn (((k : ℕ) : ℝ) * (β / (T : ℝ))))
        ≤ ∑ _k : Fin T, (V * (β / (T : ℝ)) ^ 2) := Finset.sum_le_sum fun k _ => hstep k
      _ = (T : ℝ) * (V * (β / (T : ℝ)) ^ 2) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = V * β ^ 2 / (T : ℝ) := by field_simp [ne_of_gt hT_pos]
  have hsched : ∀ (T : ℕ) (v Δ : Fin T → ℝ) (β : ℝ),
      (∀ t, 0 < v t) → (∑ t, Δ t = β) →
      β ^ 2 / (∑ t, (v t)⁻¹) ≤ ∑ t, v t * Δ t ^ 2 := by
    intro T v Δ β hv hsum
    by_cases hT0 : T = 0
    · subst hT0
      have hβ0 : β = 0 := by simpa using hsum.symm
      simp [hβ0]
    · have hT_pos : 0 < T := Nat.pos_of_ne_zero hT0
      have hinv_pos : 0 < ∑ t : Fin T, (v t)⁻¹ :=
        Finset.sum_pos (fun t _ => inv_pos.mpr (hv t))
          ⟨⟨0, hT_pos⟩, Finset.mem_univ _⟩
      rw [div_le_iff₀ hinv_pos]
      have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin T))
        (fun t => Real.sqrt (v t) * Δ t) (fun t => (Real.sqrt (v t))⁻¹)
      have hlhs : ∑ t : Fin T, (Real.sqrt (v t) * Δ t) * (Real.sqrt (v t))⁻¹ = β := by
        rw [← hsum]
        refine Finset.sum_congr rfl fun t _ => ?_
        have hne : Real.sqrt (v t) ≠ 0 := ne_of_gt (Real.sqrt_pos.mpr (hv t))
        field_simp [hne]
      have hr1 : ∑ t : Fin T, (Real.sqrt (v t) * Δ t) ^ 2 = ∑ t : Fin T, v t * Δ t ^ 2 := by
        refine Finset.sum_congr rfl fun t _ => by
          rw [mul_pow, Real.sq_sqrt (le_of_lt (hv t))]
      have hr2 : ∑ t : Fin T, ((Real.sqrt (v t))⁻¹) ^ 2 = ∑ t : Fin T, (v t)⁻¹ := by
        refine Finset.sum_congr rfl fun t _ => by
          rw [inv_pow, Real.sq_sqrt (le_of_lt (hv t))]
      rw [hlhs, hr1, hr2] at hcs
      exact hcs
  exact ⟨hstep_bound, hbridge, hsched⟩


/-- **Theorem 5' (Attainment and uniqueness for the Cauchy–Schwarz schedule bound)**:
For `T ≥ 1`, positive `v : Fin T → ℝ` and steps `Δ` with `∑ Δ_t = β`,
`∑ v_t Δ_t² - β² / ∑ v_t⁻¹ = ∑ v_t (Δ_t - c / v_t)²` with `c = β / ∑ v_t⁻¹`. Hence equality
`∑ v_t Δ_t² = β² / ∑ v_t⁻¹` holds iff `Δ_t = β v_t⁻¹ / ∑ v_j⁻¹` for every `t`, and that schedule
is admissible (sums to `β`). -/
theorem inverse_variance_schedule_unique_optimum {T : ℕ} (hT : 0 < T) (v : Fin T → ℝ)
    (hv : ∀ t, 0 < v t) (β : ℝ) :
    (∑ t, β * (v t)⁻¹ / ∑ j, (v j)⁻¹ = β)
      ∧ (∑ t, v t * (β * (v t)⁻¹ / ∑ j, (v j)⁻¹) ^ 2 = β ^ 2 / ∑ t, (v t)⁻¹)
      ∧ ∀ Δ : Fin T → ℝ, ∑ t, Δ t = β →
          (∑ t, v t * Δ t ^ 2 = β ^ 2 / ∑ t, (v t)⁻¹
            ↔ ∀ t, Δ t = β * (v t)⁻¹ / ∑ j, (v j)⁻¹) := by
  have : Nonempty (Fin T) := ⟨⟨0, hT⟩⟩
  set S : ℝ := ∑ j, (v j)⁻¹ with hS
  have hSpos : 0 < S :=
    Finset.sum_pos (fun j _ => inv_pos.mpr (hv j)) Finset.univ_nonempty
  have hsum : ∑ t, β * (v t)⁻¹ / S = β := by
    rw [← Finset.sum_div, ← Finset.mul_sum, ← hS]
    field_simp
  have hopt : ∑ t, v t * (β * (v t)⁻¹ / S) ^ 2 = β ^ 2 / S := by
    have : ∀ t, v t * (β * (v t)⁻¹ / S) ^ 2 = β ^ 2 / S ^ 2 * (v t)⁻¹ := by
      intro t
      have := (hv t).ne'
      field_simp
    simp_rw [this]
    rw [← Finset.mul_sum, ← hS]
    field_simp
  refine ⟨hsum, hopt, fun Δ hΔ => ?_⟩
  -- identity: ∑ v (Δ - c/v)² = ∑ v Δ² - β²/S, with c = β / S
  have hid : ∑ t, v t * (Δ t - β / S * (v t)⁻¹) ^ 2 = ∑ t, v t * Δ t ^ 2 - β ^ 2 / S := by
    have : ∀ t, v t * (Δ t - β / S * (v t)⁻¹) ^ 2
        = v t * Δ t ^ 2 - 2 * (β / S) * Δ t + (β / S) ^ 2 * (v t)⁻¹ := by
      intro t
      have := (hv t).ne'
      field_simp
      ring
    simp_rw [this]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hΔ,
      ← hS]
    field_simp
    ring
  have hrewr : ∀ t, β * (v t)⁻¹ / S = β / S * (v t)⁻¹ := fun t => by ring
  constructor
  · intro heq
    have hz : ∑ t, v t * (Δ t - β / S * (v t)⁻¹) ^ 2 = 0 := by rw [hid, heq]; ring
    have hnn : ∀ t ∈ Finset.univ, 0 ≤ v t * (Δ t - β / S * (v t)⁻¹) ^ 2 :=
      fun t _ => mul_nonneg (hv t).le (sq_nonneg _)
    intro t
    have h0 := (Finset.sum_eq_zero_iff_of_nonneg hnn).mp hz t (Finset.mem_univ t)
    have h1 : (Δ t - β / S * (v t)⁻¹) ^ 2 = 0 :=
      (mul_eq_zero.mp h0).resolve_left (hv t).ne'
    rw [hrewr]
    linarith [pow_eq_zero_iff (two_ne_zero) |>.mp h1]
  · intro h
    have : ∀ t, v t * (Δ t - β / S * (v t)⁻¹) ^ 2 = 0 := by
      intro t
      rw [h t, hrewr, sub_self]; ring
    have hz : ∑ t, v t * (Δ t - β / S * (v t)⁻¹) ^ 2 = 0 := Finset.sum_eq_zero fun t _ => this t
    linarith

/-! ### Part 6: Exact multinomial resampling variance, Rao–Blackwell, and IS normalizer variance -/

/-- Sample average `(1 / M) * ∑ m, f (xs m)`. -/
noncomputable def sampleAvg {α : Type*} (M : ℕ) (f : α → ℝ) (xs : Fin M → α) : ℝ :=
  (1 / (M : ℝ)) * ∑ m : Fin M, f (xs m)

/-- Helper: exact mean and variance of `M` i.i.d. draws from `p`. -/
private lemma iid_sampleAvg_mean_var {α : Type*} [Fintype α]
    {p : α → ℝ} (hp1 : ∑ x, p x = 1) (f : α → ℝ) {M : ℕ} (hM : 0 < M) :
    finMean (iidLaw M p) (sampleAvg M f) = finMean p f
      ∧ finVar (iidLaw M p) (sampleAvg M f) = finVar p f / (M : ℝ) := by
  have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
  -- Single-coordinate marginal expectation: E_{p^⊗M}[h (xs i)] = E_p[h]
  have hcoord : ∀ (i : Fin M) (h : α → ℝ),
      ∑ xs : Fin M → α, iidLaw M p xs * h (xs i) = ∑ x, p x * h x := by
    intro i h
    have hpt : ∀ xs : Fin M → α, iidLaw M p xs * h (xs i)
        = ∏ j : Fin M, (if j = i then p (xs j) * h (xs j) else p (xs j)) := fun xs => by
      unfold iidLaw
      rw [← Finset.mul_prod_erase Finset.univ (fun j => p (xs j)) (Finset.mem_univ i),
        ← Finset.mul_prod_erase Finset.univ
          (fun j => if j = i then p (xs j) * h (xs j) else p (xs j)) (Finset.mem_univ i)]
      simp only [↓reduceIte]
      have herase : ∏ j ∈ Finset.univ.erase i, (if j = i then p (xs j) * h (xs j) else p (xs j))
          = ∏ j ∈ Finset.univ.erase i, p (xs j) :=
        Finset.prod_congr rfl fun j hj => by simp [Finset.ne_of_mem_erase hj]
      rw [herase]; ring
    simp_rw [hpt]
    rw [(Fintype.prod_sum (fun j x => if j = i then p x * h x else p x)).symm]
    rw [← Finset.mul_prod_erase Finset.univ _ (Finset.mem_univ i)]
    simp only [↓reduceIte]
    have hrest : ∏ j ∈ Finset.univ.erase i, (∑ x, if j = i then p x * h x else p x) = 1 := by
      refine Finset.prod_eq_one fun j hj => ?_
      have hne := Finset.ne_of_mem_erase hj
      simp only [hne, ↓reduceIte, hp1]
    rw [hrest, mul_one]
  -- Pairwise cross-coordinate expectation for i ≠ j: E_{p^⊗M}[h(xs i) * h(xs j)] = (E_p[h])²
  have hpair : ∀ (i j : Fin M), i ≠ j → ∀ (h : α → ℝ),
      ∑ xs : Fin M → α, iidLaw M p xs * (h (xs i) * h (xs j)) = (∑ x, p x * h x) ^ 2 := by
    intro i j hij h
    have hpt : ∀ xs : Fin M → α, iidLaw M p xs * (h (xs i) * h (xs j))
        = ∏ k : Fin M, (if k = i ∨ k = j then p (xs k) * h (xs k) else p (xs k)) := fun xs => by
      unfold iidLaw
      let S := ({i, j} : Finset (Fin M))
      have hsub : S ⊆ Finset.univ := Finset.subset_univ S
      rw [← Finset.prod_sdiff hsub (f := fun k => p (xs k)),
        ← Finset.prod_sdiff hsub (f := fun k => if k = i ∨ k = j then p (xs k) * h (xs k) else p (xs k))]
      have hrest : ∏ k ∈ Finset.univ \ S, (if k = i ∨ k = j then p (xs k) * h (xs k) else p (xs k))
          = ∏ k ∈ Finset.univ \ S, p (xs k) := by
        refine Finset.prod_congr rfl fun k hk => ?_
        have hnot : ¬(k = i ∨ k = j) := by
          simp only [Finset.mem_sdiff, Finset.mem_insert, Finset.mem_singleton, S] at hk
          exact hk.2
        simp [hnot]
      have hpair_p : ∏ k ∈ S, p (xs k) = p (xs i) * p (xs j) := Finset.prod_pair hij
      have hpair_ph : ∏ k ∈ S, (if k = i ∨ k = j then p (xs k) * h (xs k) else p (xs k))
          = (p (xs i) * h (xs i)) * (p (xs j) * h (xs j)) := by
        rw [Finset.prod_pair hij]; simp
      rw [hrest, hpair_p, hpair_ph]; ring
    simp_rw [hpt]
    rw [(Fintype.prod_sum (fun k x => if k = i ∨ k = j then p x * h x else p x)).symm]
    let S := ({i, j} : Finset (Fin M))
    rw [← Finset.prod_sdiff (Finset.subset_univ S)]
    have hrest : ∏ k ∈ Finset.univ \ S, (∑ x, if k = i ∨ k = j then p x * h x else p x) = 1 := by
      refine Finset.prod_eq_one fun k hk => ?_
      have hnot : ¬(k = i ∨ k = j) := by
        simp only [Finset.mem_sdiff, Finset.mem_insert, Finset.mem_singleton, S] at hk
        exact hk.2
      simp only [hnot, ↓reduceIte, hp1]
    have hpair_s : ∏ k ∈ S, (∑ x, if k = i ∨ k = j then p x * h x else p x) = (∑ x, p x * h x) ^ 2 := by
      rw [Finset.prod_pair hij]; simp [sq]
    rw [hrest, one_mul, hpair_s]
  have hmean : finMean (iidLaw M p) (sampleAvg M f) = finMean p f := by
    unfold finMean sampleAvg
    have hrew : ∑ xs : Fin M → α, iidLaw M p xs * ((1 / (M : ℝ)) * ∑ i : Fin M, f (xs i))
        = (1 / (M : ℝ)) * ∑ i : Fin M, ∑ xs : Fin M → α, iidLaw M p xs * f (xs i) := by
      calc ∑ xs : Fin M → α, iidLaw M p xs * ((1 / (M : ℝ)) * ∑ i : Fin M, f (xs i))
          = ∑ xs : Fin M → α, (1 / (M : ℝ)) * ∑ i : Fin M, iidLaw M p xs * f (xs i) := by
              refine Finset.sum_congr rfl fun xs _ => ?_
              rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum]
              refine Finset.sum_congr rfl fun i _ => by ring
        _ = (1 / (M : ℝ)) * ∑ xs : Fin M → α, ∑ i : Fin M, iidLaw M p xs * f (xs i) :=
              (Finset.mul_sum _ _ _).symm
        _ = (1 / (M : ℝ)) * ∑ i : Fin M, ∑ xs : Fin M → α, iidLaw M p xs * f (xs i) := by
              rw [Finset.sum_comm]
    rw [hrew]
    simp_rw [hcoord]
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [ne_of_gt hM_pos]
  have hvar : finVar (iidLaw M p) (sampleAvg M f) = finVar p f / (M : ℝ) := by
    let g : α → ℝ := fun x => f x - finMean p f
    have hg_mean : ∑ x, p x * g x = 0 := by
      dsimp only [g]; simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp1, one_mul]
      unfold finMean; ring
    have hdiff : ∀ xs : Fin M → α, sampleAvg M f xs - finMean p f
        = (1 / (M : ℝ)) * ∑ i : Fin M, g (xs i) := fun xs => by
      unfold sampleAvg; dsimp only [g]
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      field_simp [ne_of_gt hM_pos]
    unfold finVar
    rw [hmean]
    have hexp : ∑ xs : Fin M → α, iidLaw M p xs * (sampleAvg M f xs - finMean p f) ^ 2
        = (1 / (M : ℝ) ^ 2) * ∑ i : Fin M, ∑ j : Fin M,
            ∑ xs : Fin M → α, iidLaw M p xs * (g (xs i) * g (xs j)) := by
      have hsq : ∀ xs : Fin M → α,
          iidLaw M p xs * (sampleAvg M f xs - finMean p f) ^ 2
            = (1 / (M : ℝ) ^ 2) * ∑ i : Fin M, ∑ j : Fin M,
                iidLaw M p xs * (g (xs i) * g (xs j)) := fun xs => by
        rw [hdiff xs, mul_pow, one_div_pow, sq (∑ i : Fin M, g (xs i)), Finset.sum_mul]
        simp_rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
      calc ∑ xs : Fin M → α, iidLaw M p xs * (sampleAvg M f xs - finMean p f) ^ 2
          = ∑ xs : Fin M → α, (1 / (M : ℝ) ^ 2) * ∑ i : Fin M, ∑ j : Fin M,
              iidLaw M p xs * (g (xs i) * g (xs j)) := Finset.sum_congr rfl fun xs _ => hsq xs
        _ = (1 / (M : ℝ) ^ 2) * ∑ xs : Fin M → α, ∑ i : Fin M, ∑ j : Fin M,
              iidLaw M p xs * (g (xs i) * g (xs j)) := (Finset.mul_sum _ _ _).symm
        _ = (1 / (M : ℝ) ^ 2) * ∑ i : Fin M, ∑ xs : Fin M → α, ∑ j : Fin M,
              iidLaw M p xs * (g (xs i) * g (xs j)) := by rw [Finset.sum_comm]
        _ = (1 / (M : ℝ) ^ 2) * ∑ i : Fin M, ∑ j : Fin M, ∑ xs : Fin M → α,
              iidLaw M p xs * (g (xs i) * g (xs j)) := by
            congr 1; exact Finset.sum_congr rfl fun i _ => Finset.sum_comm
    rw [hexp]
    have hinner : ∀ i : Fin M, ∑ j : Fin M,
        ∑ xs : Fin M → α, iidLaw M p xs * (g (xs i) * g (xs j)) = ∑ x, p x * g x ^ 2 := by
      intro i
      rw [Finset.sum_eq_single i]
      · have h := hcoord i (fun x => g x * g x)
        simpa only [sq] using h
      · intro j _ hji
        rw [hpair i j (Ne.symm hji) g, hg_mean, zero_pow two_ne_zero]
      · intro h; exact absurd (Finset.mem_univ i) h
    simp_rw [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    dsimp only [g]
    field_simp [ne_of_gt hM_pos]
  exact ⟨hmean, hvar⟩

/-- **Theorem 6 (Mean and variance of the i.i.d. sample average, i.e. multinomial resampling)**:
Drawing `M ≥ 1` i.i.d. indices from normalized particle weights `w` (`∑ w_i = 1`) preserves the
weighted particle average `E[f̂_res] = E_w[f]` and adds exact resampling variance
`Var(f̂_res) = Var_w(f) / M ≥ 0`. -/
theorem multinomial_resampling_variance {N : ℕ}
    {w : Fin N → ℝ} (hw0 : ∀ i, 0 ≤ w i) (hw1 : ∑ i, w i = 1)
    (f : Fin N → ℝ) {M : ℕ} (hM : 0 < M) :
    finMean (iidLaw M w) (sampleAvg M f) = finMean w f
      ∧ finVar (iidLaw M w) (sampleAvg M f) = finVar w f / (M : ℝ)
      ∧ 0 ≤ finVar (iidLaw M w) (sampleAvg M f) := by
  obtain ⟨hm, hv⟩ := iid_sampleAvg_mean_var hw1 f hM
  have hnn : 0 ≤ finVar (iidLaw M w) (sampleAvg M f) := by
    rw [hv]
    exact div_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (hw0 i) (sq_nonneg _))
      (Nat.cast_nonneg M)
  exact ⟨hm, hv, hnn⟩

/-- Conditional expectation `E_p[f | T = T x]` on a finite space. -/
noncomputable def condExp {α γ : Type*} [Fintype α] [DecidableEq γ]
    (p f : α → ℝ) (T : α → γ) (x : α) : ℝ :=
  (∑ y, if T y = T x then p y * f y else 0) / (∑ y, if T y = T x then p y else 0)

/-- **Theorem 7 (Law of Total Variance / Rao–Blackwell conditioning reduction)**:
For any finite probability distribution `p ≥ 0` (`∑ p = 1`), statistic `T : α → γ`, and test
function `f : α → ℝ`, let `f̂ = E_p[f | T]`:
1. `E_p[f̂] = E_p[f]` (unbiasedness),
2. `Var_p(f) = Var_p(f̂) + E_p[(f - f̂)²]` (exact Law of Total Variance),
3. `Var_p(f̂) ≤ Var_p(f)` (Rao–Blackwell variance reduction). -/
theorem rao_blackwell_variance_drop {α γ : Type*} [Fintype α] [Fintype γ] [DecidableEq γ]
    {p : α → ℝ} (hp0 : ∀ x, 0 ≤ p x)
    (T : α → γ) (f : α → ℝ) :
    let fhat := condExp p f T
    finMean p fhat = finMean p f
      ∧ finVar p f = finVar p fhat + finMean p (fun x => (f x - fhat x) ^ 2)
      ∧ finVar p fhat ≤ finVar p f := by
  intro fhat
  -- Partition sums over fibers {x | T x = g} for g ∈ γ
  have hfiber_val : ∀ g : γ,
      ∑ x, (if T x = g then p x * fhat x else 0) = ∑ x, (if T x = g then p x * f x else 0) := by
    intro g
    let P_g := ∑ y, if T y = g then p y else 0
    by_cases hPg : P_g = 0
    · have hzero : ∀ x, T x = g → p x = 0 := fun x hx =>
        le_antisymm
          (by
            have hle := Finset.single_le_sum (f := fun y => if T y = g then p y else 0)
              (fun y _ => by split_ifs; exact hp0 y; exact le_rfl) (Finset.mem_univ x)
            simp only [hx, ↓reduceIte] at hle; linarith)
          (hp0 x)
      refine Finset.sum_congr rfl fun x _ => ?_
      split_ifs with hx
      · rw [hzero x hx, zero_mul, zero_mul]
      · rfl
    · have hpt : ∀ x, (if T x = g then p x * fhat x else 0)
          = (if T x = g then p x else 0) * ((∑ y, if T y = g then p y * f y else 0) / P_g) := by
        intro x; split_ifs with hx
        · dsimp only [fhat, condExp, P_g]; rw [hx]
        · rw [zero_mul]
      simp_rw [hpt, ← Finset.sum_mul]
      have : (∑ x, if T x = g then p x else 0) = P_g := rfl
      rw [this]; field_simp [hPg]
  have hpartition : ∀ h : α → ℝ, ∑ x, h x = ∑ g : γ, ∑ x, if T x = g then h x else 0 := fun h => by
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun x _ => by simp
  have hmean : finMean p fhat = finMean p f := by
    unfold finMean
    rw [hpartition (fun x => p x * fhat x), hpartition (fun x => p x * f x)]
    exact Finset.sum_congr rfl fun g _ => hfiber_val g
  -- Orthogonality: ∑ x, p x * (f x - fhat x) * (fhat x - μ) = 0
  have horth : ∑ x, p x * (f x - fhat x) * (fhat x - finMean p f) = 0 := by
    rw [hpartition]
    refine Finset.sum_eq_zero fun g _ => ?_
    let c_g : ℝ := (∑ y, if T y = g then p y * f y else 0) / (∑ y, if T y = g then p y else 0)
    have hpt : ∀ x, (if T x = g then p x * (f x - fhat x) * (fhat x - finMean p f) else 0)
        = (c_g - finMean p f) * ((if T x = g then p x * f x else 0)
            - (if T x = g then p x * fhat x else 0)) := fun x => by
      split_ifs with hx
      · have hf_eq : fhat x = c_g := by dsimp only [fhat, condExp, c_g]; rw [hx]
        rw [hf_eq]; ring
      · ring
    simp_rw [hpt, ← Finset.mul_sum, Finset.sum_sub_distrib, hfiber_val g, sub_self, mul_zero]
  have hltv : finVar p f = finVar p fhat + finMean p (fun x => (f x - fhat x) ^ 2) := by
    unfold finVar
    rw [hmean]
    have hpt : ∀ x, p x * (f x - finMean p f) ^ 2
        = p x * (fhat x - finMean p f) ^ 2
          + 2 * (p x * (f x - fhat x) * (fhat x - finMean p f))
          + p x * (f x - fhat x) ^ 2 := fun x => by ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, horth, mul_zero, add_zero]
    rfl
  have hdrop : finVar p fhat ≤ finVar p f := by
    have hnn : 0 ≤ finMean p (fun x => (f x - fhat x) ^ 2) :=
      Finset.sum_nonneg fun x _ => mul_nonneg (hp0 x) (sq_nonneg _)
    linarith
  exact ⟨hmean, hltv, hdrop⟩

/-- **Theorem 8 (`N`-sample IS partition-function unbiasedness & relative variance `χ² / N`)**:
For `N ≥ 1` i.i.d. draws from proposal `p > 0` (`∑ p = 1`) and nonnegative unnormalized target
weights `g ≥ 0` with true partition function `Z = E_p[g] > 0` and normalized target
`q(x) = p(x) * g(x) / Z`, the importance estimator `Ẑ_N = (1 / N) * ∑ i, g (xs i)` satisfies:
1. `E_{p^⊗N}[Ẑ_N] = Z` (exact unbiasedness),
2. `Var_{p^⊗N}(Ẑ_N) / Z² = χ²(q ‖ p) / N` (exact finite-`N` relative variance),
3. For any tolerance `ε > 0`: `Var_{p^⊗N}(Ẑ_N) / Z² ≤ ε² ↔ χ²(q ‖ p) / ε² ≤ N`. -/
theorem is_normalizer_variance_identity {α : Type*} [Fintype α]
    {p : α → ℝ} (hp : ∀ x, 0 < p x) (hp1 : ∑ x, p x = 1)
    {g : α → ℝ} (hZ : 0 < finMean p g) {N : ℕ} (hN : 0 < N) :
    let Z := finMean p g
    let q : α → ℝ := fun x => p x * g x / Z
    finMean (iidLaw N p) (sampleAvg N g) = Z
      ∧ finVar (iidLaw N p) (sampleAvg N g) / Z ^ 2 = finChi2 q p / (N : ℝ)
      ∧ (∀ ε : ℝ, 0 < ε →
          (finVar (iidLaw N p) (sampleAvg N g) / Z ^ 2 ≤ ε ^ 2
            ↔ finChi2 q p / ε ^ 2 ≤ (N : ℝ))) := by
  intro Z q
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  obtain ⟨hm, hv⟩ := iid_sampleAvg_mean_var hp1 g hN
  have hZ_ne : Z ≠ 0 := ne_of_gt hZ
  have hvar_chi2 : finVar p g / Z ^ 2 = finChi2 q p := by
    unfold finVar finChi2
    rw [Finset.sum_div]
    refine Finset.sum_congr rfl fun x _ => ?_
    dsimp only [q]
    have hZeq : finMean p g = Z := rfl
    rw [hZeq]
    field_simp [ne_of_gt (hp x), hZ_ne]
  have hrel : finVar (iidLaw N p) (sampleAvg N g) / Z ^ 2 = finChi2 q p / (N : ℝ) := by
    rw [hv, div_right_comm, hvar_chi2]
  have hthresh : ∀ ε : ℝ, 0 < ε →
      (finVar (iidLaw N p) (sampleAvg N g) / Z ^ 2 ≤ ε ^ 2
        ↔ finChi2 q p / ε ^ 2 ≤ (N : ℝ)) := by
    intro ε hε
    rw [hrel, div_le_iff₀ hN_pos, div_le_iff₀ (sq_pos_of_pos hε)]
    constructor <;> intro h <;> linarith
  exact ⟨hm, hrel, hthresh⟩

end Solved.Physics.SMC
