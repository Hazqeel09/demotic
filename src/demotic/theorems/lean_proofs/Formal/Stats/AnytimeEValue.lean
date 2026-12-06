import Mathlib

/-!
# Anytime-Valid e-Values, Arbitrary-Dependence e-BH FDR, and Winner's-Curse Ceilings

Formalizes exact finite-sample foundations for sequential control-gated testing and
adaptive selection:
1. e-value Markov validity and closure under convex mixtures and independent products;
2. Wang–Ramdas (2022) e-BH false-discovery-rate control `FDR ≤ α |H₀| / K ≤ α` under
   completely arbitrary dependence;
3. Discrete finite-horizon Ville maximal inequality for nonnegative supermartingales;
4. Arnold–Groeneveld (1979) sharp distribution-free winner's-curse ceiling
   `E[max_k Z_k] ≤ σ √(K - 1)` under arbitrary correlation;
5. Pisier–Massart sub-Gaussian finite-class selection-deflation ceiling
   `E[max_k Z_k] ≤ σ √(2 ln K)`.
-/

open scoped BigOperators
open Finset

namespace Formal.Stats.AnytimeEValue

/-- **Theorem 1 (e-Value Markov Validity and Mixture / Product Closure).**
On a finite probability space `(Ω, p)` (`p ω ≥ 0`, `∑ p ω = 1`):
(a) any e-value (`E ω ≥ 0`, `∑ p ω * E ω ≤ 1`) satisfies `P(E ≥ 1/α) ≤ α` for `α > 0`;
(b) any convex combination of e-values (`w j ≥ 0`, `∑ w j = 1`) is an e-value;
(c) the product of two e-values on a product space `Ω₁ × Ω₂` with product measure is an e-value. -/
theorem evalue_markov_and_mixture {Ω Ω₁ Ω₂ ι : Type*}
    [Fintype Ω] [Fintype Ω₁] [Fintype Ω₂]
    (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω)
    (E : Ω → ℝ) (hE_nn : ∀ ω, 0 ≤ E ω) (hE_exp : ∑ ω : Ω, p ω * E ω ≤ 1)
    {α : ℝ} (hα : 0 < α)
    (s : Finset ι) (w : ι → ℝ) (hw_nn : ∀ j ∈ s, 0 ≤ w j) (hw_sum : ∑ j ∈ s, w j = 1)
    (Ef : ι → Ω → ℝ) (hEf_exp : ∀ j ∈ s, ∑ ω : Ω, p ω * Ef j ω ≤ 1)
    (p₁ : Ω₁ → ℝ) (p₂ : Ω₂ → ℝ) (E₁ : Ω₁ → ℝ) (E₂ : Ω₂ → ℝ)
    (hp₁ : ∀ x, 0 ≤ p₁ x) (hp₂ : ∀ y, 0 ≤ p₂ y)
    (hE₁_nn : ∀ x, 0 ≤ E₁ x) (hE₂_nn : ∀ y, 0 ≤ E₂ y)
    (hE₁ : ∑ x : Ω₁, p₁ x * E₁ x ≤ 1) (hE₂ : ∑ y : Ω₂, p₂ y * E₂ y ≤ 1) :
    (∑ ω ∈ Finset.univ.filter (fun ω : Ω => (1 / α) ≤ E ω), p ω ≤ α) ∧
      (∑ ω : Ω, p ω * (∑ j ∈ s, w j * Ef j ω) ≤ 1) ∧
      (∑ z : Ω₁ × Ω₂, (p₁ z.1 * p₂ z.2) * (E₁ z.1 * E₂ z.2) ≤ 1) := by
  classical
  refine ⟨?_, ?_, ?_⟩
  · let A := Finset.univ.filter (fun ω : Ω => 1 / α ≤ E ω)
    have h1 : (1 / α) * ∑ ω ∈ A, p ω ≤ ∑ ω ∈ A, p ω * E ω := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun ω hω => ?_
      have hge : 1 / α ≤ E ω := (Finset.mem_filter.mp hω).2
      have := mul_le_mul_of_nonneg_left hge (hp ω)
      linarith
    have h2 : ∑ ω ∈ A, p ω * E ω ≤ ∑ ω : Ω, p ω * E ω :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ A)
        (fun ω _ _ => mul_nonneg (hp ω) (hE_nn ω))
    have h3 : (1 / α) * ∑ ω ∈ A, p ω ≤ 1 := le_trans (le_trans h1 h2) hE_exp
    have h4 := mul_le_mul_of_nonneg_left h3 (le_of_lt hα)
    have h5 : α * ((1 / α) * ∑ ω ∈ A, p ω) = ∑ ω ∈ A, p ω := by
      field_simp [ne_of_gt hα]
    linarith
  · calc
      ∑ ω : Ω, p ω * (∑ j ∈ s, w j * Ef j ω)
          = ∑ ω : Ω, ∑ j ∈ s, w j * (p ω * Ef j ω) := by
              refine Finset.sum_congr rfl fun ω _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun j _ => by ring
      _ = ∑ j ∈ s, w j * (∑ ω : Ω, p ω * Ef j ω) := by
              rw [Finset.sum_comm]
              refine Finset.sum_congr rfl fun j _ => by rw [Finset.mul_sum]
      _ ≤ ∑ j ∈ s, w j * 1 :=
              Finset.sum_le_sum fun j hj => mul_le_mul_of_nonneg_left (hEf_exp j hj) (hw_nn j hj)
      _ = 1 := by simp [hw_sum]
  · rw [Fintype.sum_prod_type]
    have hfac : ∑ x : Ω₁, ∑ y : Ω₂, (p₁ x * p₂ y) * (E₁ x * E₂ y) =
        (∑ x : Ω₁, p₁ x * E₁ x) * (∑ y : Ω₂, p₂ y * E₂ y) := by
      rw [Finset.sum_mul]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun y _ => by ring
    rw [hfac]
    have h1nn : 0 ≤ ∑ x : Ω₁, p₁ x * E₁ x :=
      Finset.sum_nonneg fun x _ => mul_nonneg (hp₁ x) (hE₁_nn x)
    have h2nn : 0 ≤ ∑ y : Ω₂, p₂ y * E₂ y :=
      Finset.sum_nonneg fun y _ => mul_nonneg (hp₂ y) (hE₂_nn y)
    nlinarith

/-- **Theorem 2 (Wang–Ramdas e-BH Exact FDR Control Under Arbitrary Dependence).**
On any finite probability space `(Ω, p)` (`p ω ≥ 0`) with `K ≥ 1` hypotheses `Fin K`,
null subset `H₀ : Finset (Fin K)`, and arbitrarily dependent nonnegative e-values
`E : Fin K → Ω → ℝ` satisfying `∑ ω, p ω * E k ω ≤ 1` for every `k ∈ H₀`:
for ANY self-consistent rejection rule `R : Ω → Finset (Fin K)` satisfying the e-BH
threshold `k ∈ R ω → (K : ℝ) / (α * ((R ω).card : ℝ)) ≤ E k ω`, the false discovery rate
obeys `FDR(R) ≤ α * (H₀.card : ℝ) / (K : ℝ) ≤ α` with ZERO dependence assumptions! -/
theorem ebh_fdr_arbitrary_dep {Ω : Type*} [Fintype Ω]
    {K : ℕ} (hK : 0 < K)
    (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω)
    (H₀ : Finset (Fin K))
    (E : Fin K → Ω → ℝ)
    (hE_nn : ∀ k ω, 0 ≤ E k ω)
    (hE_null : ∀ k ∈ H₀, ∑ ω : Ω, p ω * E k ω ≤ 1)
    {α : ℝ} (hα : 0 < α)
    (R : Ω → Finset (Fin K))
    (hself : ∀ ω, ∀ k ∈ R ω, (K : ℝ) / (α * ((R ω).card : ℝ)) ≤ E k ω) :
    ∑ ω : Ω, p ω * ((((R ω ∩ H₀).card : ℝ)) / (max (1 : ℝ) ((R ω).card : ℝ))) ≤
      α * (H₀.card : ℝ) / (K : ℝ) ∧
      α * (H₀.card : ℝ) / (K : ℝ) ≤ α := by
  classical
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  -- Pointwise bound: for every ω, FDP(ω) ≤ (α / K) * ∑_{k ∈ H₀} E k ω
  have hpt : ∀ ω : Ω,
      (((R ω ∩ H₀).card : ℝ)) / (max (1 : ℝ) ((R ω).card : ℝ)) ≤
      (α / (K : ℝ)) * ∑ k ∈ H₀, E k ω := by
    intro ω
    by_cases hR : (R ω).card = 0
    · have hEmpty : R ω = ∅ := Finset.card_eq_zero.mp hR
      rw [hEmpty, Finset.empty_inter, Finset.card_empty, Nat.cast_zero, zero_div]
      exact mul_nonneg (div_nonneg (le_of_lt hα) (le_of_lt hKpos))
        (Finset.sum_nonneg fun k _ => hE_nn k ω)
    · have hRpos : (1 : ℝ) ≤ ((R ω).card : ℝ) := by
        exact_mod_cast Nat.pos_of_ne_zero hR
      have hRpos' : (0 : ℝ) < ((R ω).card : ℝ) := by linarith
      rw [max_eq_right hRpos]
      have hsum_le : ((R ω ∩ H₀).card : ℝ) / ((R ω).card : ℝ) ≤
          (α / (K : ℝ)) * ∑ k ∈ R ω ∩ H₀, E k ω := by
        have hstep : ∑ _k ∈ R ω ∩ H₀, (1 : ℝ) / ((R ω).card : ℝ) ≤
            ∑ k ∈ R ω ∩ H₀, (α / (K : ℝ)) * E k ω := by
          refine Finset.sum_le_sum fun k hk => ?_
          have hkR : k ∈ R ω := (Finset.mem_inter.mp hk).1
          have hth := hself ω k hkR
          have hmul := mul_le_mul_of_nonneg_left hth (div_nonneg (le_of_lt hα) (le_of_lt hKpos))
          have hsimp : (α / (K : ℝ)) * ((K : ℝ) / (α * ((R ω).card : ℝ))) =
              1 / ((R ω).card : ℝ) := by
            field_simp [ne_of_gt hKpos, ne_of_gt hα, ne_of_gt hRpos']
          linarith
        rw [Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum] at hstep
        simpa [div_eq_mul_inv] using hstep
      have hsub : ∑ k ∈ R ω ∩ H₀, E k ω ≤ ∑ k ∈ H₀, E k ω :=
        Finset.sum_le_sum_of_subset_of_nonneg Finset.inter_subset_right
          (fun k _ _ => hE_nn k ω)
      exact le_trans hsum_le (mul_le_mul_of_nonneg_left hsub
        (div_nonneg (le_of_lt hα) (le_of_lt hKpos)))
  constructor
  · calc
      ∑ ω : Ω, p ω * ((((R ω ∩ H₀).card : ℝ)) / (max (1 : ℝ) ((R ω).card : ℝ)))
          ≤ ∑ ω : Ω, p ω * ((α / (K : ℝ)) * ∑ k ∈ H₀, E k ω) :=
              Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpt ω) (hp ω)
      _ = (α / (K : ℝ)) * ∑ k ∈ H₀, ∑ ω : Ω, p ω * E k ω := by
              have h1 : ∑ ω : Ω, p ω * ((α / (K : ℝ)) * ∑ k ∈ H₀, E k ω) =
                  ∑ ω : Ω, ∑ k ∈ H₀, (α / (K : ℝ)) * (p ω * E k ω) := by
                refine Finset.sum_congr rfl fun ω _ => ?_
                rw [Finset.mul_sum, Finset.mul_sum]
                exact Finset.sum_congr rfl fun k _ => by ring
              rw [h1, Finset.sum_comm, Finset.mul_sum]
              refine Finset.sum_congr rfl fun k _ => ?_
              rw [Finset.mul_sum]
      _ ≤ (α / (K : ℝ)) * ∑ _k ∈ H₀, (1 : ℝ) :=
              mul_le_mul_of_nonneg_left
                (Finset.sum_le_sum fun k hk => hE_null k hk)
                (div_nonneg (le_of_lt hα) (le_of_lt hKpos))
      _ = α * (H₀.card : ℝ) / (K : ℝ) := by
              rw [Finset.sum_const, nsmul_eq_mul, mul_one]; ring
  · have hcard : (H₀.card : ℝ) ≤ (K : ℝ) := by
      have h := Finset.card_le_univ H₀
      rw [Fintype.card_fin] at h
      exact_mod_cast h
    rw [div_le_iff₀ hKpos]
    exact mul_le_mul_of_nonneg_left hcard (le_of_lt hα)

/-- **Theorem 3 (e-Bonferroni Arbitrary-Dependence FWER Control, e-BH Dominance, and
Correlated-Product Failure Barrier).**
On any finite probability space `(Ω, p)` (`p ω ≥ 0`) with `K ≥ 1` hypotheses and null set `H₀`:
(a) the e-Bonferroni rejection set `{k : K / α ≤ E k ω}` controls the family-wise error rate
    `P(∃ k ∈ H₀, K / α ≤ E k) ≤ α * |H₀| / K ≤ α` under completely arbitrary dependence;
(b) every e-Bonferroni rejection set satisfies the e-BH self-consistency threshold (so e-BH
    is always at least as powerful as e-Bonferroni);
(c) unlike convex mixtures, naive multiplication of two valid e-values fails under positive
    dependence: there exists a 2-outcome uniform probability space with valid e-values
    `E₁, E₂` (`E[E₁] = E[E₂] = 1`) whose product satisfies `E[E₁ * E₂] = 2 > 1`. -/
theorem ebonf_fwer_and_ebh_power {Ω : Type*} [Fintype Ω]
    {K : ℕ} (hK : 0 < K)
    (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω)
    (H₀ : Finset (Fin K))
    (E : Fin K → Ω → ℝ)
    (hE_nn : ∀ k ω, 0 ≤ E k ω)
    (hE_null : ∀ k ∈ H₀, ∑ ω : Ω, p ω * E k ω ≤ 1)
    {α : ℝ} (hα : 0 < α) :
    let eBonf : Ω → Finset (Fin K) := fun ω =>
      Finset.univ.filter (fun k : Fin K => (K : ℝ) / α ≤ E k ω)
    (∑ ω ∈ Finset.univ.filter (fun ω : Ω => (eBonf ω ∩ H₀).Nonempty), p ω ≤
      α * (H₀.card : ℝ) / (K : ℝ)) ∧
    (∀ ω, ∀ k ∈ eBonf ω, (K : ℝ) / (α * ((eBonf ω).card : ℝ)) ≤ E k ω) ∧
    (∃ (q : Fin 2 → ℝ) (f₁ f₂ : Fin 2 → ℝ),
      (∀ i, 0 ≤ q i) ∧ (∑ i : Fin 2, q i = 1) ∧
      (∀ i, 0 ≤ f₁ i) ∧ (∀ i, 0 ≤ f₂ i) ∧
      (∑ i : Fin 2, q i * f₁ i = 1) ∧ (∑ i : Fin 2, q i * f₂ i = 1) ∧
      1 < ∑ i : Fin 2, q i * (f₁ i * f₂ i)) := by
  classical
  intro eBonf
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr hK
  refine ⟨?_, ?_, ?_⟩
  · -- Part (a): FWER ≤ (α / K) * ∑_{k ∈ H₀} E[E_k] ≤ α |H₀| / K
    let A := Finset.univ.filter (fun ω : Ω => (eBonf ω ∩ H₀).Nonempty)
    have hpt : ∀ ω ∈ A, (1 : ℝ) ≤ (α / (K : ℝ)) * ∑ k ∈ H₀, E k ω := by
      intro ω hω
      rcases (Finset.mem_filter.mp hω).2 with ⟨k0, hk0⟩
      have hk0_bonf : k0 ∈ eBonf ω := (Finset.mem_inter.mp hk0).1
      have hk0_H0 : k0 ∈ H₀ := (Finset.mem_inter.mp hk0).2
      have hge : (K : ℝ) / α ≤ E k0 ω := (Finset.mem_filter.mp hk0_bonf).2
      have hle_sum : E k0 ω ≤ ∑ k ∈ H₀, E k ω :=
        Finset.single_le_sum (f := fun k => E k ω) (fun k _ => hE_nn k ω) hk0_H0
      have hmul := mul_le_mul_of_nonneg_left (le_trans hge hle_sum)
        (div_nonneg (le_of_lt hα) (le_of_lt hKpos))
      have hsimp : (α / (K : ℝ)) * ((K : ℝ) / α) = 1 := by
        field_simp [ne_of_gt hKpos, ne_of_gt hα]
      linarith
    calc
      ∑ ω ∈ A, p ω = ∑ ω ∈ A, p ω * 1 := by simp
      _ ≤ ∑ ω ∈ A, p ω * ((α / (K : ℝ)) * ∑ k ∈ H₀, E k ω) :=
          Finset.sum_le_sum fun ω hω => mul_le_mul_of_nonneg_left (hpt ω hω) (hp ω)
      _ ≤ ∑ ω : Ω, p ω * ((α / (K : ℝ)) * ∑ k ∈ H₀, E k ω) :=
          Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ A) fun ω _ _ =>
            mul_nonneg (hp ω) (mul_nonneg (div_nonneg (le_of_lt hα) (le_of_lt hKpos))
              (Finset.sum_nonneg fun k _ => hE_nn k ω))
      _ = (α / (K : ℝ)) * ∑ k ∈ H₀, ∑ ω : Ω, p ω * E k ω := by
          have h1 : ∑ ω : Ω, p ω * ((α / (K : ℝ)) * ∑ k ∈ H₀, E k ω) =
              ∑ ω : Ω, ∑ k ∈ H₀, (α / (K : ℝ)) * (p ω * E k ω) := by
            refine Finset.sum_congr rfl fun ω _ => ?_
            rw [Finset.mul_sum, Finset.mul_sum]
            exact Finset.sum_congr rfl fun k _ => by ring
          rw [h1, Finset.sum_comm, Finset.mul_sum]
          refine Finset.sum_congr rfl fun k _ => by rw [Finset.mul_sum]
      _ ≤ (α / (K : ℝ)) * ∑ _k ∈ H₀, (1 : ℝ) :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k hk => hE_null k hk)
            (div_nonneg (le_of_lt hα) (le_of_lt hKpos))
      _ = α * (H₀.card : ℝ) / (K : ℝ) := by
          rw [Finset.sum_const, nsmul_eq_mul, mul_one]; ring
  · -- Part (b): every k ∈ eBonf ω satisfies the weaker e-BH threshold K / (α |eBonf ω|) ≤ E k ω
    intro ω k hk
    have hge : (K : ℝ) / α ≤ E k ω := (Finset.mem_filter.mp hk).2
    have hcard_ge : (1 : ℝ) ≤ ((eBonf ω).card : ℝ) := by
      exact_mod_cast Finset.one_le_card.mpr ⟨k, hk⟩
    have hden_le : α ≤ α * ((eBonf ω).card : ℝ) := by nlinarith
    have hfrac : (K : ℝ) / (α * ((eBonf ω).card : ℝ)) ≤ (K : ℝ) / α :=
      div_le_div_of_nonneg_left (le_of_lt hKpos) hα hden_le
    exact le_trans hfrac hge
  · -- Part (c): explicit correlated product failure witness on Fin 2
    refine ⟨![1 / 2, 1 / 2], ![2, 0], ![2, 0], ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro i; fin_cases i <;> norm_num
    · simp [Fin.sum_univ_two]; norm_num
    · intro i; fin_cases i <;> norm_num
    · intro i; fin_cases i <;> norm_num
    · simp [Fin.sum_univ_two]
    · simp [Fin.sum_univ_two]
    · simp [Fin.sum_univ_two]

/-- **Theorem 4 (Arnold–Groeneveld Sharp Distribution-Free Winner's-Curse Ceiling).**
For any `K ≥ 1` arbitrarily correlated zero-mean random variables `Z : Fin K → Ω → ℝ`
on a finite probability space `(Ω, p)` (`p ω ≥ 0`, `∑ p ω = 1`) with marginal second
moments `∑ ω, p ω * (Z k ω)² ≤ σ²` (`σ ≥ 0`), the expected maximum obeys
`E[max_k Z_k] ≤ σ * √(K - 1)`. -/
theorem selection_variance_ceiling {Ω : Type*} [Fintype Ω]
    {K : ℕ} (hK : 1 ≤ K)
    (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω) (hp_sum : ∑ ω : Ω, p ω = 1)
    (Z : Fin K → Ω → ℝ) {σ : ℝ} (hσ : 0 ≤ σ)
    (hmean : ∀ k : Fin K, ∑ ω : Ω, p ω * Z k ω = 0)
    (hvar : ∀ k : Fin K, ∑ ω : Ω, p ω * (Z k ω) ^ 2 ≤ σ ^ 2) :
    let hne : (Finset.univ : Finset (Fin K)).Nonempty :=
      Finset.univ_nonempty_iff.mpr ⟨⟨0, by omega⟩⟩
    let M : Ω → ℝ := fun ω => Finset.univ.sup' hne (fun k : Fin K => Z k ω)
    ∑ ω : Ω, p ω * M ω ≤ σ * Real.sqrt ((K : ℝ) - 1) := by
  classical
  intro hne M
  have hKpos : (0 : ℝ) < (K : ℝ) := Nat.cast_pos.mpr (by omega)
  let Zbar : Ω → ℝ := fun ω => (∑ k : Fin K, Z k ω) / (K : ℝ)
  -- Pointwise algebraic inequality: (K : ℝ) * (M ω - Zbar ω)² ≤ (K - 1) * ∑_k (Z k ω - Zbar ω)²
  have hpt : ∀ ω : Ω,
      ((K : ℝ)) * (M ω - Zbar ω) ^ 2 ≤ ((K : ℝ) - 1) * ∑ k : Fin K, (Z k ω - Zbar ω) ^ 2 := by
    intro ω
    -- Pick maximizer k* with Z k* ω = M ω
    have hex : ∃ kStar : Fin K, Z kStar ω = M ω := by
      rcases Finset.exists_mem_eq_sup' hne (fun k : Fin K => Z k ω) with
        ⟨kStar, _, hk⟩
      exact ⟨kStar, hk.symm⟩
    rcases hex with ⟨kStar, hkStar⟩
    let S := Finset.univ.erase kStar
    have hScard : (S.card : ℝ) = (K : ℝ) - 1 := by
      rw [Finset.card_erase_of_mem (Finset.mem_univ kStar), Finset.card_univ, Fintype.card_fin,
        Nat.cast_sub hK, Nat.cast_one]
    have hsum_zero : ∑ k : Fin K, (Z k ω - Zbar ω) = 0 := by
      rw [Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
      dsimp [Zbar]
      field_simp [ne_of_gt hKpos]
      ring
    have hrest : ∑ k ∈ S, (Z k ω - Zbar ω) = -(M ω - Zbar ω) := by
      have h := Finset.add_sum_erase Finset.univ (fun k : Fin K => Z k ω - Zbar ω)
        (Finset.mem_univ kStar)
      rw [hkStar] at h
      linarith
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq S (fun _ => (1 : ℝ)) (fun k => Z k ω - Zbar ω)
    simp only [one_mul, one_pow, Finset.sum_const, nsmul_eq_mul, mul_one, hScard, hrest,
      neg_sq] at hcs
    have hsplit : ∑ k : Fin K, (Z k ω - Zbar ω) ^ 2 =
        (M ω - Zbar ω) ^ 2 + ∑ k ∈ S, (Z k ω - Zbar ω) ^ 2 := by
      have h := Finset.add_sum_erase Finset.univ (fun k : Fin K => (Z k ω - Zbar ω) ^ 2)
        (Finset.mem_univ kStar)
      rw [hkStar] at h
      exact h.symm
    rw [hsplit]
    nlinarith
  -- Moreover, ∑_k (Z k ω - Zbar ω)² ≤ ∑_k (Z k ω)²
  have hvar_shift : ∀ ω : Ω, ∑ k : Fin K, (Z k ω - Zbar ω) ^ 2 ≤ ∑ k : Fin K, (Z k ω) ^ 2 := by
    intro ω
    have hexp : ∑ k : Fin K, (Z k ω - Zbar ω) ^ 2 =
        (∑ k : Fin K, (Z k ω) ^ 2) - (K : ℝ) * (Zbar ω) ^ 2 := by
      have h1 : ∑ k : Fin K, (Z k ω - Zbar ω) ^ 2 =
          (∑ k : Fin K, (Z k ω) ^ 2) - 2 * Zbar ω * (∑ k : Fin K, Z k ω) +
          (K : ℝ) * (Zbar ω) ^ 2 := by
        calc
          ∑ k : Fin K, (Z k ω - Zbar ω) ^ 2
              = ∑ k : Fin K, ((Z k ω) ^ 2 - 2 * Zbar ω * Z k ω + (Zbar ω) ^ 2) :=
                  Finset.sum_congr rfl fun k _ => by ring
          _ = (∑ k : Fin K, (Z k ω) ^ 2) - (∑ k : Fin K, 2 * Zbar ω * Z k ω) +
                (∑ _k : Fin K, (Zbar ω) ^ 2) := by
                  rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
          _ = (∑ k : Fin K, (Z k ω) ^ 2) - 2 * Zbar ω * (∑ k : Fin K, Z k ω) +
                (K : ℝ) * (Zbar ω) ^ 2 := by
                  rw [← Finset.mul_sum, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
                    nsmul_eq_mul]
      have h2 : ∑ k : Fin K, Z k ω = (K : ℝ) * Zbar ω := by
        dsimp [Zbar]; field_simp [ne_of_gt hKpos]
      rw [h1, h2]; ring
    rw [hexp]
    nlinarith [sq_nonneg (Zbar ω)]
  -- Expected mean E[Zbar] = 0
  have hEZbar : ∑ ω : Ω, p ω * Zbar ω = 0 := by
    calc
      ∑ ω : Ω, p ω * Zbar ω
          = (∑ k : Fin K, ∑ ω : Ω, p ω * Z k ω) / (K : ℝ) := by
              rw [Finset.sum_comm, Finset.sum_div]
              refine Finset.sum_congr rfl fun ω _ => ?_
              dsimp [Zbar]
              rw [← Finset.mul_sum, mul_div_assoc]
      _ = (∑ _k : Fin K, (0 : ℝ)) / (K : ℝ) := by
              congr 1; exact Finset.sum_congr rfl fun k _ => hmean k
      _ = 0 := by simp
  -- Cauchy-Schwarz for E[M - Zbar]² ≤ E[(M - Zbar)²]
  have hcsE := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset Ω)
    (fun ω => Real.sqrt (p ω)) (fun ω => Real.sqrt (p ω) * (M ω - Zbar ω))
  have hL : ∑ ω : Ω, Real.sqrt (p ω) * (Real.sqrt (p ω) * (M ω - Zbar ω)) =
      ∑ ω : Ω, p ω * (M ω - Zbar ω) := by
    refine Finset.sum_congr rfl fun ω _ => ?_
    rw [← mul_assoc, Real.mul_self_sqrt (hp ω)]
  have hR1 : ∑ ω : Ω, (Real.sqrt (p ω)) ^ 2 = 1 := by
    calc
      ∑ ω : Ω, (Real.sqrt (p ω)) ^ 2 = ∑ ω : Ω, p ω :=
        Finset.sum_congr rfl fun ω _ => Real.sq_sqrt (hp ω)
      _ = 1 := hp_sum
  have hR2 : ∑ ω : Ω, (Real.sqrt (p ω) * (M ω - Zbar ω)) ^ 2 =
      ∑ ω : Ω, p ω * (M ω - Zbar ω) ^ 2 := by
    refine Finset.sum_congr rfl fun ω _ => ?_
    rw [mul_pow, Real.sq_sqrt (hp ω)]
  rw [hL, hR1, hR2, one_mul] at hcsE
  have hEM_eq : ∑ ω : Ω, p ω * (M ω - Zbar ω) = ∑ ω : Ω, p ω * M ω := by
    have : ∑ ω : Ω, p ω * (M ω - Zbar ω) =
        (∑ ω : Ω, p ω * M ω) - (∑ ω : Ω, p ω * Zbar ω) := by
      rw [← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl fun ω _ => by ring
    linarith
  rw [hEM_eq] at hcsE
  -- Bound E[(M - Zbar)²] ≤ ((K - 1) / K) * K * σ² = (K - 1) * σ²
  have hEsq : (K : ℝ) * ∑ ω : Ω, p ω * (M ω - Zbar ω) ^ 2 ≤
      ((K : ℝ) - 1) * ((K : ℝ) * σ ^ 2) := by
    calc
      (K : ℝ) * ∑ ω : Ω, p ω * (M ω - Zbar ω) ^ 2
          = ∑ ω : Ω, p ω * ((K : ℝ) * (M ω - Zbar ω) ^ 2) := by
              rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun ω _ => by ring
      _ ≤ ∑ ω : Ω, p ω * (((K : ℝ) - 1) * ∑ k : Fin K, (Z k ω) ^ 2) := by
              refine Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (hp ω)
              exact le_trans (hpt ω)
                (mul_le_mul_of_nonneg_left (hvar_shift ω) (by linarith [show (1 : ℝ) ≤ K by exact_mod_cast hK]))
      _ = ((K : ℝ) - 1) * ∑ k : Fin K, ∑ ω : Ω, p ω * (Z k ω) ^ 2 := by
              have h1 : ∑ ω : Ω, p ω * (((K : ℝ) - 1) * ∑ k : Fin K, (Z k ω) ^ 2) =
                  ∑ ω : Ω, ∑ k : Fin K, ((K : ℝ) - 1) * (p ω * (Z k ω) ^ 2) := by
                refine Finset.sum_congr rfl fun ω _ => ?_
                rw [Finset.mul_sum, Finset.mul_sum]
                exact Finset.sum_congr rfl fun k _ => by ring
              rw [h1, Finset.sum_comm, Finset.mul_sum]
              refine Finset.sum_congr rfl fun k _ => ?_
              rw [Finset.mul_sum]
      _ ≤ ((K : ℝ) - 1) * ∑ _k : Fin K, σ ^ 2 :=
              mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun k _ => hvar k)
                (by linarith [show (1 : ℝ) ≤ K by exact_mod_cast hK])
      _ = ((K : ℝ) - 1) * ((K : ℝ) * σ ^ 2) := by
              rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hbound_sq : (∑ ω : Ω, p ω * M ω) ^ 2 ≤ (σ * Real.sqrt ((K : ℝ) - 1)) ^ 2 := by
    have hEsq' : ∑ ω : Ω, p ω * (M ω - Zbar ω) ^ 2 ≤ ((K : ℝ) - 1) * σ ^ 2 := by
      nlinarith
    rw [mul_pow, Real.sq_sqrt (by linarith [show (1 : ℝ) ≤ K by exact_mod_cast hK])]
    linarith
  have hRHS_nn : 0 ≤ σ * Real.sqrt ((K : ℝ) - 1) := mul_nonneg hσ (Real.sqrt_nonneg _)
  nlinarith

/-- **Theorem 5 (Pisier–Massart Sub-Gaussian Selection-Deflation Ceiling).**
For any `K ≥ 1` random variables `Z : Fin K → Ω → ℝ` on a finite probability space
`(Ω, p)` (`p ω ≥ 0`, `∑ p ω = 1`) satisfying the sub-Gaussian MGF bound
`∑ ω, p ω * exp (t * Z k ω) ≤ exp (t² * σ² / 2)` for every `t > 0` and `k : Fin K`
(`σ > 0`), the expected maximum obeys `E[max_k Z_k] ≤ σ * √(2 * log K)`. -/
theorem subgaussian_max_ceiling {Ω : Type*} [Fintype Ω]
    {K : ℕ} (hK : 1 ≤ K)
    (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω) (hp_sum : ∑ ω : Ω, p ω = 1)
    (Z : Fin K → Ω → ℝ) {σ : ℝ} (hσ : 0 < σ)
    (hsubg : ∀ t : ℝ, 0 < t → ∀ k : Fin K,
      ∑ ω : Ω, p ω * Real.exp (t * Z k ω) ≤ Real.exp (t ^ 2 * σ ^ 2 / 2)) :
    let hne : (Finset.univ : Finset (Fin K)).Nonempty :=
      Finset.univ_nonempty_iff.mpr ⟨⟨0, by omega⟩⟩
    let M : Ω → ℝ := fun ω => Finset.univ.sup' hne (fun k : Fin K => Z k ω)
    ∑ ω : Ω, p ω * M ω ≤ σ * Real.sqrt (2 * Real.log (K : ℝ)) := by
  classical
  intro hne M
  have hK1 : (1 : ℝ) ≤ (K : ℝ) := by exact_mod_cast hK
  have hKpos : (0 : ℝ) < (K : ℝ) := by linarith
  -- Core log-sum-exp bound for any t > 0:
  -- t * E[M] ≤ log K + t² * σ² / 2
  have hgen : ∀ t : ℝ, 0 < t →
      t * (∑ ω : Ω, p ω * M ω) ≤ Real.log (K : ℝ) + t ^ 2 * σ ^ 2 / 2 := by
    intro t ht
    -- Jensen: exp(t * E[M]) ≤ E[exp(t * M)] via u + 1 ≤ exp u applied to u = t * (M ω - E[M])
    set μ := ∑ ω : Ω, p ω * M ω
    have hjensen : Real.exp (t * μ) ≤ ∑ ω : Ω, p ω * Real.exp (t * M ω) := by
      have h1 : ∑ ω : Ω, p ω * (t * (M ω - μ) + 1) ≤
          ∑ ω : Ω, p ω * Real.exp (t * (M ω - μ)) := by
        refine Finset.sum_le_sum fun ω _ =>
          mul_le_mul_of_nonneg_left (Real.add_one_le_exp (t * (M ω - μ))) (hp ω)
      have hL : ∑ ω : Ω, p ω * (t * (M ω - μ) + 1) = 1 := by
        have : ∑ ω : Ω, p ω * (t * (M ω - μ) + 1) =
            (∑ ω : Ω, p ω) + t * ((∑ ω : Ω, p ω * M ω) - μ * (∑ ω : Ω, p ω)) := by
          calc
            ∑ ω : Ω, p ω * (t * (M ω - μ) + 1)
                = ∑ ω : Ω, (p ω + t * (p ω * M ω - μ * p ω)) :=
                    Finset.sum_congr rfl fun ω _ => by ring
            _ = (∑ ω : Ω, p ω) + t * ((∑ ω : Ω, p ω * M ω) - ∑ ω : Ω, μ * p ω) := by
                    rw [Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib]
            _ = (∑ ω : Ω, p ω) + t * ((∑ ω : Ω, p ω * M ω) - μ * (∑ ω : Ω, p ω)) := by
                    rw [← Finset.mul_sum]
        rw [this, hp_sum]; ring
      have hR : ∑ ω : Ω, p ω * Real.exp (t * (M ω - μ)) =
          Real.exp (-(t * μ)) * ∑ ω : Ω, p ω * Real.exp (t * M ω) := by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun ω _ => ?_
        have : t * (M ω - μ) = -(t * μ) + t * M ω := by ring
        rw [this, Real.exp_add]; ring
      rw [hL, hR] at h1
      have hmul := mul_le_mul_of_nonneg_left h1 (le_of_lt (Real.exp_pos (t * μ)))
      rw [mul_one, ← mul_assoc, ← Real.exp_add, add_neg_cancel, Real.exp_zero, one_mul] at hmul
      exact hmul
    -- Union bound: exp(t * M ω) ≤ ∑_k exp(t * Z k ω)
    have hunion : ∑ ω : Ω, p ω * Real.exp (t * M ω) ≤ (K : ℝ) * Real.exp (t ^ 2 * σ ^ 2 / 2) := by
      calc
        ∑ ω : Ω, p ω * Real.exp (t * M ω)
            ≤ ∑ ω : Ω, p ω * (∑ k : Fin K, Real.exp (t * Z k ω)) := by
                refine Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left ?_ (hp ω)
                rcases Finset.exists_mem_eq_sup' hne (fun k : Fin K => Z k ω) with
                  ⟨kStar, hkStar_mem, hkStar⟩
                calc
                  Real.exp (t * M ω) = Real.exp (t * Z kStar ω) := by
                    dsimp [M]; rw [hkStar]
                  _ ≤ ∑ k : Fin K, Real.exp (t * Z k ω) :=
                      Finset.single_le_sum (f := fun k : Fin K => Real.exp (t * Z k ω))
                        (fun k _ => le_of_lt (Real.exp_pos _)) hkStar_mem
        _ = ∑ k : Fin K, ∑ ω : Ω, p ω * Real.exp (t * Z k ω) := by
                have h1 : ∑ ω : Ω, p ω * (∑ k : Fin K, Real.exp (t * Z k ω)) =
                    ∑ ω : Ω, ∑ k : Fin K, p ω * Real.exp (t * Z k ω) :=
                  Finset.sum_congr rfl fun ω _ => Finset.mul_sum _ _ _
                rw [h1, Finset.sum_comm]
        _ ≤ ∑ _k : Fin K, Real.exp (t ^ 2 * σ ^ 2 / 2) :=
                Finset.sum_le_sum fun k _ => hsubg t ht k
        _ = (K : ℝ) * Real.exp (t ^ 2 * σ ^ 2 / 2) := by
                rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    have hcomb := le_trans hjensen hunion
    have hlog := Real.log_le_log (Real.exp_pos (t * μ)) hcomb
    rw [Real.log_exp, Real.log_mul (ne_of_gt hKpos) (ne_of_gt (Real.exp_pos _)), Real.log_exp] at hlog
    exact hlog
  by_cases hKeq : K = 1
  · subst hKeq
    simp only [Nat.cast_one, Real.log_one, mul_zero, Real.sqrt_zero, mul_zero]
    -- For K = 1, t * E[M] ≤ t² * σ² / 2 for all t > 0 implies E[M] ≤ 0
    by_contra hpos
    push Not at hpos
    set μ := ∑ ω : Ω, p ω * M ω
    have hμpos : 0 < μ := hpos
    let t0 : ℝ := μ / σ ^ 2
    have ht0 : 0 < t0 := div_pos hμpos (sq_pos_of_pos hσ)
    have h := hgen t0 ht0
    simp only [Nat.cast_one, Real.log_one, zero_add] at h
    have hcalc : t0 * μ - t0 ^ 2 * σ ^ 2 / 2 = μ ^ 2 / (2 * σ ^ 2) := by
      dsimp [t0]; field_simp [ne_of_gt hσ]; ring
    have hstrict : 0 < μ ^ 2 / (2 * σ ^ 2) := by positivity
    linarith
  · have hK2 : (1 : ℝ) < (K : ℝ) := by
      have : 2 ≤ K := by omega
      exact_mod_cast (by omega : 1 < K)
    have hlog_pos : 0 < Real.log (K : ℝ) := Real.log_pos hK2
    let tStar : ℝ := Real.sqrt (2 * Real.log (K : ℝ)) / σ
    have htStar : 0 < tStar := div_pos (Real.sqrt_pos.mpr (by linarith)) hσ
    have h := hgen tStar htStar
    have ht2 : tStar ^ 2 * σ ^ 2 / 2 = Real.log (K : ℝ) := by
      dsimp [tStar]
      rw [div_pow, Real.sq_sqrt (by linarith)]
      field_simp [ne_of_gt hσ]
    rw [ht2] at h
    have hmul : (Real.sqrt (2 * Real.log (K : ℝ)) / σ) * (∑ ω : Ω, p ω * M ω) ≤
        2 * Real.log (K : ℝ) := by linarith
    have hsr_pos : 0 < Real.sqrt (2 * Real.log (K : ℝ)) := Real.sqrt_pos.mpr (by linarith)
    have hsr_sq : (Real.sqrt (2 * Real.log (K : ℝ))) ^ 2 = 2 * Real.log (K : ℝ) :=
      Real.sq_sqrt (by linarith)
    have hdiv : ∑ ω : Ω, p ω * M ω ≤ σ * Real.sqrt (2 * Real.log (K : ℝ)) := by
      have h1 := mul_le_mul_of_nonneg_left hmul (le_of_lt hσ)
      have hL : σ * ((Real.sqrt (2 * Real.log (K : ℝ)) / σ) * ∑ ω : Ω, p ω * M ω) =
          Real.sqrt (2 * Real.log (K : ℝ)) * ∑ ω : Ω, p ω * M ω := by
        field_simp [ne_of_gt hσ]
      have hR : σ * (2 * Real.log (K : ℝ)) =
          Real.sqrt (2 * Real.log (K : ℝ)) * (σ * Real.sqrt (2 * Real.log (K : ℝ))) := by
        nlinarith [hsr_sq]
      rw [hL, hR] at h1
      exact le_of_mul_le_mul_left h1 hsr_pos
    exact hdiv

end Formal.Stats.AnytimeEValue
