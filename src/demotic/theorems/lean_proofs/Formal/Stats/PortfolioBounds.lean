import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.Order.BigOperators.Ring.Finset
import Mathlib.Analysis.SpecialFunctions.ExpDeriv
import Mathlib.Data.Finset.Card

/-!
# Submodular certificates, pairwise union bounds and exchangeable hit-portfolio envelopes

Lean formalization of the results in `results/correlated-portfolio-bounds/PROOF.md`, on finite
probability spaces (weights `μ : Ω → ℝ`, `μ ≥ 0`) and finite families of events
`H : ι → Finset Ω`.

1. **Submodularity, online certificate, greedy guarantee.** `F(S) = μ(⋃ i ∈ S, H i)` is monotone
   submodular; any set `S` certifies an upper bound on `F(S*)`; greedy selection achieves
   `(1 - (1 - 1/k)^k) F(S*)` (Nemhauser–Wolsey–Fisher 1978) and hence `(1 - 1/e) F(S*)`.
2. **Pairwise union bounds.** Dawson–Sankoff (every integer `m ≥ 1`, and the maximising
   `m* = ⌊2S₂/S₁⌋ + 1` among them), Chung–Erdős, and the Hunter–Worsley spanning-tree upper
   bound (parent-function form); the path case is `chain_union_upper`. Attainment of the
   Dawson–Sankoff bound is *not* formalized.
3. **Exchangeable envelope.** For a finite latent distribution `Q : Ω → [0, 1]` with mean `p` and
   variance `ρ p (1 - p)`, for all `k ≥ 1`:
   `(p / (p + ρ (1 - p))) (1 - (1 - p)^k (1 - ρ)^k) ≤ 1 - E[(1 - Q)^k]
      ≤ 1 - (1 - p) (1 - p (1 - ρ))^(k - 1)`,
   and two explicit two-point laws (chosen before `k`) attain the upper and lower sides for every
   `k ≥ 1`.
-/

open scoped BigOperators

namespace Solved.Stats.Portfolio

/-! ### Part 1: Submodularity, Online Certificate, and Greedy `(1 - 1/e)` Guarantee -/

/-- Portfolio hit probability `F(S) = ∑_{ω ∈ ⋃_{i ∈ S} H i} μ ω` on a finite sample space. -/
noncomputable def portfolioHit {ι Ω : Type*} [DecidableEq Ω]
    (μ : Ω → ℝ) (H : ι → Finset Ω) (S : Finset ι) : ℝ :=
  ∑ ω ∈ S.biUnion H, μ ω

/-- Marginal gain of adding element `x` to set `S`. -/
def marginalGain {ι : Type*} [DecidableEq ι] (f : Finset ι → ℝ) (S : Finset ι) (x : ι) : ℝ :=
  f (insert x S) - f S

/-- **Theorem 1a (Monotonicity and submodularity of correlated portfolio hit probability)**:
For any non-negative weights `μ` and arbitrary (arbitrarily correlated) events `H`,
`portfolioHit μ H` is monotone and satisfies diminishing marginal returns. -/
theorem portfolioHit_monotone_and_submodular {ι Ω : Type*} [DecidableEq ι] [DecidableEq Ω]
    {μ : Ω → ℝ} (hμ : ∀ ω, 0 ≤ μ ω) (H : ι → Finset Ω) :
    (∀ A B : Finset ι, A ⊆ B → portfolioHit μ H A ≤ portfolioHit μ H B) ∧
    (∀ A B : Finset ι, A ⊆ B → ∀ x : ι,
      marginalGain (portfolioHit μ H) B x ≤ marginalGain (portfolioHit μ H) A x) := by
  constructor
  · intro A B hAB
    unfold portfolioHit
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.biUnion_subset_biUnion_of_subset_left H hAB)
      fun ω _ _ => hμ ω
  · intro A B hAB x
    unfold marginalGain portfolioHit
    have hdiff : ∀ S : Finset ι,
        ∑ ω ∈ (insert x S).biUnion H, μ ω - ∑ ω ∈ S.biUnion H, μ ω
          = ∑ ω ∈ H x \ S.biUnion H, μ ω := by
      intro S
      rw [Finset.biUnion_insert]
      have hdisj : Disjoint (H x \ S.biUnion H) (S.biUnion H) := Finset.sdiff_disjoint
      have hunion : (H x \ S.biUnion H) ∪ S.biUnion H = H x ∪ S.biUnion H :=
        Finset.sdiff_union_self_eq_union
      rw [← hunion, Finset.sum_union hdisj]; ring
    rw [hdiff A, hdiff B]
    refine Finset.sum_le_sum_of_subset_of_nonneg ?_ (fun ω _ _ => hμ ω)
    exact Finset.sdiff_subset_sdiff (subset_refl _)
      (Finset.biUnion_subset_biUnion_of_subset_left H hAB)

/-- **Theorem 1b (Online data-dependent optimality certificate)**: For any monotone submodular
set function `f`, any current portfolio `S`, and any target portfolio `T`,
`f(T) ≤ f(S) + ∑_{x ∈ T} (f(S ∪ {x}) - f(S))`. -/
theorem submodular_online_upper_bound {ι : Type*} [DecidableEq ι] {f : Finset ι → ℝ}
    (hmono : ∀ A B, A ⊆ B → f A ≤ f B)
    (hsub : ∀ A B, A ⊆ B → ∀ x, marginalGain f B x ≤ marginalGain f A x)
    (S T : Finset ι) :
    f T ≤ f S + ∑ x ∈ T, marginalGain f S x := by
  suffices h2 : f (S ∪ T) ≤ f S + ∑ x ∈ T, marginalGain f S x by
    exact le_trans (hmono T (S ∪ T) Finset.subset_union_right) h2
  induction T using Finset.induction_on with
  | empty => simp
  | @insert a U ha ih =>
    rw [Finset.sum_insert ha, Finset.union_insert]
    have hgain : f (insert a (S ∪ U)) - f (S ∪ U) ≤ marginalGain f S a :=
      hsub S (S ∪ U) Finset.subset_union_left a
    linarith

/-- **Theorem 1c (Nemhauser–Wolsey–Fisher greedy approximation theorem)**: If a monotone
submodular function `f` with `f(∅) ≥ 0` is maximized greedily for `k ≥ 1` steps (so at each step
`t`, `f(S_{t+1}) - f(S_t) ≥ f(S_t ∪ {x}) - f(S_t)` for every `x ∈ S*`), then
`(1 - (1 - 1 / k)^k) * f(S*) ≤ f(S_k)` and `(1 - exp(-1)) * f(S*) ≤ f(S_k)`. -/
theorem greedy_submodular_guarantee {ι : Type*} [DecidableEq ι] {f : Finset ι → ℝ}
    (hmono : ∀ A B, A ⊆ B → f A ≤ f B)
    (hsub : ∀ A B, A ⊆ B → ∀ x, marginalGain f B x ≤ marginalGain f A x)
    (h0 : 0 ≤ f ∅)
    {k : ℕ} (hk : 0 < k) {Sstar : Finset ι} (hcard : Sstar.card ≤ k)
    (seq : ℕ → Finset ι) (hseq0 : seq 0 = ∅)
    (hgreedy : ∀ t < k, ∀ x ∈ Sstar, marginalGain f (seq t) x ≤ f (seq (t + 1)) - f (seq t)) :
    (1 - (1 - 1 / (k : ℝ)) ^ k) * f Sstar ≤ f (seq k) ∧
      (1 - Real.exp (-1)) * f Sstar ≤ f (seq k) := by
  have hk_pos : (0 : ℝ) < k := Nat.cast_pos.mpr hk
  have h1m_nn : 0 ≤ 1 - 1 / (k : ℝ) := by
    have : 1 / (k : ℝ) ≤ 1 := (div_le_one hk_pos).mpr (by exact_mod_cast hk)
    linarith
  have hexp_le : (1 - 1 / (k : ℝ)) ^ k ≤ Real.exp (-1) := by
    have h1 : 1 - 1 / (k : ℝ) ≤ Real.exp (-(1 / (k : ℝ))) := by
      have := Real.add_one_le_exp (-(1 / (k : ℝ)))
      linarith
    have hpow := pow_le_pow_left₀ h1m_nn h1 k
    have hexp_pow : (Real.exp (-(1 / (k : ℝ)))) ^ k = Real.exp (-1) := by
      rw [← Real.exp_nat_mul]
      congr 1
      field_simp [ne_of_gt hk_pos]
    linarith
  rcases Sstar.eq_empty_or_nonempty with rfl | ⟨x₀, hx₀⟩
  · have hle : f ∅ ≤ f (seq k) := hmono ∅ (seq k) (Finset.empty_subset _)
    have hp1 : (1 - (1 - 1 / (k : ℝ)) ^ k) * f ∅ ≤ f (seq k) := by
      have hpow_nn : 0 ≤ (1 - 1 / (k : ℝ)) ^ k := pow_nonneg h1m_nn k
      nlinarith
    have hp2 : (1 - Real.exp (-1)) * f ∅ ≤ (1 - (1 - 1 / (k : ℝ)) ^ k) * f ∅ :=
      mul_le_mul_of_nonneg_right (by linarith) h0
    exact ⟨hp1, le_trans hp2 hp1⟩
  have hstep : ∀ t < k,
      f Sstar - f (seq (t + 1)) ≤ (1 - 1 / (k : ℝ)) * (f Sstar - f (seq t)) := by
    intro t ht
    have hcert := submodular_online_upper_bound hmono hsub (seq t) Sstar
    have hsum : ∑ x ∈ Sstar, marginalGain f (seq t) x
        ≤ (Sstar.card : ℝ) * (f (seq (t + 1)) - f (seq t)) := by
      calc
        ∑ x ∈ Sstar, marginalGain f (seq t) x
            ≤ ∑ _x ∈ Sstar, (f (seq (t + 1)) - f (seq t)) :=
              Finset.sum_le_sum fun x hx => hgreedy t ht x hx
        _ = (Sstar.card : ℝ) * (f (seq (t + 1)) - f (seq t)) := by
              simp only [Finset.sum_const, nsmul_eq_mul]
    have hgain_nn : 0 ≤ f (seq (t + 1)) - f (seq t) := by
      have hmg : 0 ≤ marginalGain f (seq t) x₀ := by
        unfold marginalGain
        linarith [hmono (seq t) (insert x₀ (seq t)) (Finset.subset_insert _ _)]
      exact le_trans hmg (hgreedy t ht x₀ hx₀)
    have hcard_le : (Sstar.card : ℝ) ≤ k := by exact_mod_cast hcard
    have hbound : f Sstar - f (seq t) ≤ (k : ℝ) * (f (seq (t + 1)) - f (seq t)) := by
      have hmul : (Sstar.card : ℝ) * (f (seq (t + 1)) - f (seq t))
          ≤ (k : ℝ) * (f (seq (t + 1)) - f (seq t)) :=
        mul_le_mul_of_nonneg_right hcard_le hgain_nn
      linarith
    have hdiv : (1 / (k : ℝ)) * (f Sstar - f (seq t)) ≤ f (seq (t + 1)) - f (seq t) := by
      have h1 := mul_le_mul_of_nonneg_left hbound (div_nonneg zero_le_one (le_of_lt hk_pos))
      rwa [← mul_assoc, one_div_mul_cancel (ne_of_gt hk_pos), one_mul] at h1
    linarith
  -- Induction on t ≤ k: f S* - f (seq t) ≤ (1 - 1/k)^t * f S*
  have hind : ∀ t ≤ k, f Sstar - f (seq t) ≤ (1 - 1 / (k : ℝ)) ^ t * f Sstar := by
    intro t
    induction t with
    | zero =>
      intro _; rw [hseq0, pow_zero, one_mul]; linarith
    | succ m ih =>
      intro hm
      have hlt : m < k := Nat.lt_of_succ_le hm
      have h1 := hstep m hlt
      have h2 := ih (Nat.le_of_lt hlt)
      have h3 := mul_le_mul_of_nonneg_left h2 h1m_nn
      calc
        f Sstar - f (seq (m + 1))
            ≤ (1 - 1 / (k : ℝ)) * (f Sstar - f (seq m)) := h1
        _ ≤ (1 - 1 / (k : ℝ)) * ((1 - 1 / (k : ℝ)) ^ m * f Sstar) := h3
        _ = (1 - 1 / (k : ℝ)) ^ (m + 1) * f Sstar := by rw [pow_succ']; ring
  have hfin := hind k (le_refl k)
  have hf_star_nn : 0 ≤ f Sstar := le_trans h0 (hmono ∅ Sstar (Finset.empty_subset _))
  have hpart1 : (1 - (1 - 1 / (k : ℝ)) ^ k) * f Sstar ≤ f (seq k) := by linarith
  have hpart2 : (1 - Real.exp (-1)) * f Sstar ≤ (1 - (1 - 1 / (k : ℝ)) ^ k) * f Sstar :=
    mul_le_mul_of_nonneg_right (by linarith) hf_star_nn
  exact ⟨hpart1, le_trans hpart2 hpart1⟩

/-! ### Part 2: Pairwise-Correlation Bounds (Dawson–Sankoff, Chung–Erdős, Hunter–Worsley tree) -/

/-- Count of hit events occurring at state `ω` within portfolio `S`. -/
def hitCount {ι Ω : Type*} [DecidableEq Ω] (H : ι → Finset Ω) (S : Finset ι) (ω : Ω) : ℕ :=
  (S.filter fun i => ω ∈ H i).card

lemma sum_hitCount_eq_S1 {ι Ω : Type*} [Fintype Ω] [DecidableEq Ω]
    (μ : Ω → ℝ) (H : ι → Finset Ω) (S : Finset ι) :
    ∑ ω : Ω, μ ω * (hitCount H S ω : ℝ) = ∑ i ∈ S, ∑ ω ∈ H i, μ ω := by
  have hcard : ∀ ω : Ω, (hitCount H S ω : ℝ) = ∑ i ∈ S, if ω ∈ H i then (1 : ℝ) else 0 := by
    intro ω
    unfold hitCount
    simp [Finset.sum_boole]
  simp_rw [hcard, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [mul_ite, mul_one, mul_zero, ← Finset.sum_filter]
  have hfilt : Finset.univ.filter (fun ω : Ω => ω ∈ H i) = H i := by
    ext ω; simp
  rw [hfilt]

lemma sum_hitCount_pairs_eq_two_S2 {ι Ω : Type*} [Fintype Ω] [DecidableEq ι] [DecidableEq Ω]
    (μ : Ω → ℝ) (H : ι → Finset Ω) (S : Finset ι) :
    ∑ ω : Ω, μ ω * ((hitCount H S ω : ℝ) * ((hitCount H S ω : ℝ) - 1))
      = ∑ i ∈ S, ∑ j ∈ S.erase i, ∑ ω ∈ H i ∩ H j, μ ω := by
  have hpair : ∀ ω : Ω,
      ((hitCount H S ω : ℝ) * ((hitCount H S ω : ℝ) - 1))
        = ∑ i ∈ S, ∑ j ∈ S.erase i, if ω ∈ H i ∩ H j then (1 : ℝ) else 0 := by
    intro ω
    set A := S.filter fun i => ω ∈ H i
    have hhc : hitCount H S ω = A.card := rfl
    rw [hhc]
    have hinner : ∀ i ∈ S,
        (∑ j ∈ S.erase i, if ω ∈ H i ∩ H j then (1 : ℝ) else 0)
          = if i ∈ A then ((A.card : ℝ) - 1) else 0 := by
      intro i hi
      by_cases hiA : i ∈ A
      · have hωi : ω ∈ H i := (Finset.mem_filter.mp hiA).2
        have hrew : ∑ j ∈ S.erase i, (if ω ∈ H i ∩ H j then (1 : ℝ) else 0)
            = ((S.erase i).filter (fun j => ω ∈ H j)).card := by
          rw [← Finset.sum_boole]
          refine Finset.sum_congr rfl fun j _ => by simp [hωi]
        rw [ite_eq_left_iff.mpr (fun h => (h hiA).elim), hrew]
        have hfeq : (S.erase i).filter (fun j => ω ∈ H j) = A.erase i := by
          ext j; simp [A, and_assoc]
        rw [hfeq, Finset.card_erase_of_mem hiA]
        have hpos : 1 ≤ A.card := Finset.card_pos.mpr ⟨i, hiA⟩
        rw [Nat.cast_sub hpos, Nat.cast_one]
      · have hωi : ω ∉ H i := fun h => hiA (Finset.mem_filter.mpr ⟨hi, h⟩)
        rw [ite_eq_right_iff.mpr (fun h => (hiA h).elim)]
        refine Finset.sum_eq_zero fun j _ => by simp [hωi]
    rw [Finset.sum_congr rfl hinner]
    rw [← Finset.sum_filter]
    have hfilt : S.filter (fun i => i ∈ A) = A := by
      ext i; simp [A]
    rw [hfilt]
    simp; ring
  simp_rw [hpair, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp_rw [mul_ite, mul_one, mul_zero, ← Finset.sum_filter]
  congr 1
  ext ω; simp

/-- **Theorem 2a (Dawson–Sankoff 1967 inequality)**: For any non-negative probability
weights `μ`, any finite family of events `H`, and every positive integer `m ≥ 1`,
`(2 / (m + 1)) S₁ - (1 / (m (m + 1))) (2 S₂) ≤ F(S)`. -/
theorem dawson_sankoff_lower {ι Ω : Type*} [Fintype Ω] [DecidableEq ι] [DecidableEq Ω]
    {μ : Ω → ℝ} (hμ : ∀ ω, 0 ≤ μ ω) (H : ι → Finset Ω) (S : Finset ι)
    {m : ℕ} (hm : 0 < m) :
    let S1 := ∑ i ∈ S, ∑ ω ∈ H i, μ ω
    let twoS2 := ∑ i ∈ S, ∑ j ∈ S.erase i, ∑ ω ∈ H i ∩ H j, μ ω
    (2 / ((m : ℝ) + 1)) * S1 - (1 / ((m : ℝ) * ((m : ℝ) + 1))) * twoS2
      ≤ portfolioHit μ H S := by
  intro S1 twoS2
  have hm_pos : (0 : ℝ) < m := Nat.cast_pos.mpr hm
  have hm1_pos : (0 : ℝ) < (m : ℝ) + 1 := by linarith
  have hden : 0 < (m : ℝ) * ((m : ℝ) + 1) := mul_pos hm_pos hm1_pos
  -- Pointwise integer quadratic identity:
  -- 2 m N - N(N - 1) ≤ m(m + 1) * 1_{N ≥ 1} for every N : ℕ!
  have hpoint : ∀ ω : Ω,
      2 * (m : ℝ) * (hitCount H S ω : ℝ) - (hitCount H S ω : ℝ) * ((hitCount H S ω : ℝ) - 1)
        ≤ (m : ℝ) * ((m : ℝ) + 1) * (if ω ∈ S.biUnion H then (1 : ℝ) else 0) := by
    intro ω
    by_cases hmem : ω ∈ S.biUnion H
    · rw [ite_eq_left_iff.mpr (fun h => (h hmem).elim), mul_one]
      -- Equivalently 0 ≤ (N - m) * (N - (m + 1)), true for every N : ℕ since no Nat lies in (m, m+1)!
      set N := hitCount H S ω
      have hprod : (0 : ℝ) ≤ ((N : ℝ) - (m : ℝ)) * ((N : ℝ) - ((m : ℝ) + 1)) := by
        rcases le_or_gt N m with hle | hgt
        · have h1 : (N : ℝ) ≤ m := by exact_mod_cast hle
          exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith)
        · have hge : m + 1 ≤ N := hgt
          have h1 : (m : ℝ) + 1 ≤ N := by exact_mod_cast hge
          exact mul_nonneg (by linarith) (by linarith)
      linarith
    · rw [ite_eq_right_iff.mpr (fun h => (hmem h).elim), mul_zero]
      have hc0 : hitCount H S ω = 0 := by
        unfold hitCount
        rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
        intro i hi hωi
        exact hmem (Finset.mem_biUnion.mpr ⟨i, hi, hωi⟩)
      simp [hc0]
  have hsum :
      2 * (m : ℝ) * S1 - twoS2 ≤ (m : ℝ) * ((m : ℝ) + 1) * portfolioHit μ H S := by
    have h1 : ∑ ω : Ω, μ ω * (2 * (m : ℝ) * (hitCount H S ω : ℝ)
          - (hitCount H S ω : ℝ) * ((hitCount H S ω : ℝ) - 1))
        ≤ ∑ ω : Ω, μ ω * ((m : ℝ) * ((m : ℝ) + 1) * (if ω ∈ S.biUnion H then (1 : ℝ) else 0)) :=
      Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpoint ω) (hμ ω)
    have hlhs : ∑ ω : Ω, μ ω * (2 * (m : ℝ) * (hitCount H S ω : ℝ)
          - (hitCount H S ω : ℝ) * ((hitCount H S ω : ℝ) - 1))
        = 2 * (m : ℝ) * S1 - twoS2 := by
      have hexp : ∀ ω : Ω,
          μ ω * (2 * (m : ℝ) * (hitCount H S ω : ℝ)
            - (hitCount H S ω : ℝ) * ((hitCount H S ω : ℝ) - 1))
          = 2 * (m : ℝ) * (μ ω * (hitCount H S ω : ℝ))
            - μ ω * ((hitCount H S ω : ℝ) * ((hitCount H S ω : ℝ) - 1)) := fun ω => by ring
      simp_rw [hexp, Finset.sum_sub_distrib, ← Finset.mul_sum,
        sum_hitCount_eq_S1, sum_hitCount_pairs_eq_two_S2]
      rfl
    have hrhs : ∑ ω : Ω, μ ω * ((m : ℝ) * ((m : ℝ) + 1) * (if ω ∈ S.biUnion H then (1 : ℝ) else 0))
        = (m : ℝ) * ((m : ℝ) + 1) * portfolioHit μ H S := by
      have hexp : ∀ ω : Ω,
          μ ω * ((m : ℝ) * ((m : ℝ) + 1) * (if ω ∈ S.biUnion H then (1 : ℝ) else 0))
          = (m : ℝ) * ((m : ℝ) + 1) * (if ω ∈ S.biUnion H then μ ω else 0) := by
        intro ω; split_ifs <;> ring
      simp_rw [hexp, ← Finset.mul_sum]
      congr 1
      unfold portfolioHit
      rw [← Finset.sum_filter]
      have hfilt : Finset.univ.filter (fun ω : Ω => ω ∈ S.biUnion H) = S.biUnion H := by
        ext ω; simp
      rw [hfilt]
    linarith
  have hdiv := div_le_div_of_nonneg_right hsum (le_of_lt hden)
  have hrhs_simp : ((m : ℝ) * ((m : ℝ) + 1) * portfolioHit μ H S) / ((m : ℝ) * ((m : ℝ) + 1))
      = portfolioHit μ H S := mul_div_cancel_left₀ _ (ne_of_gt hden)
  have hlhs_simp : (2 * (m : ℝ) * S1 - twoS2) / ((m : ℝ) * ((m : ℝ) + 1))
      = (2 / ((m : ℝ) + 1)) * S1 - (1 / ((m : ℝ) * ((m : ℝ) + 1))) * twoS2 := by
    field_simp [ne_of_gt hm_pos, ne_of_gt hm1_pos]
  linarith

/-- **Theorem 2b (Chung–Erdős 1952 second-moment lower bound)**:
`S₁^2 ≤ portfolioHit μ H S * (S₁ + 2 S₂)`. -/
theorem chung_erdos_lower {ι Ω : Type*} [Fintype Ω] [DecidableEq ι] [DecidableEq Ω]
    {μ : Ω → ℝ} (hμ : ∀ ω, 0 ≤ μ ω) (H : ι → Finset Ω) (S : Finset ι) :
    let S1 := ∑ i ∈ S, ∑ ω ∈ H i, μ ω
    let twoS2 := ∑ i ∈ S, ∑ j ∈ S.erase i, ∑ ω ∈ H i ∩ H j, μ ω
    S1 ^ 2 ≤ portfolioHit μ H S * (S1 + twoS2) := by
  intro S1 twoS2
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (S.biUnion H)
    (fun ω => Real.sqrt (μ ω))
    (fun ω => Real.sqrt (μ ω) * (hitCount H S ω : ℝ))
  have hlhs : ∑ ω ∈ S.biUnion H, Real.sqrt (μ ω) * (Real.sqrt (μ ω) * (hitCount H S ω : ℝ)) = S1 := by
    have hterm : ∀ ω ∈ S.biUnion H,
        Real.sqrt (μ ω) * (Real.sqrt (μ ω) * (hitCount H S ω : ℝ)) = μ ω * (hitCount H S ω : ℝ) := by
      intro ω _
      rw [← mul_assoc, Real.mul_self_sqrt (hμ ω)]
    rw [Finset.sum_congr rfl hterm]
    have hfull : ∑ x ∈ S.biUnion H, μ x * (hitCount H S x : ℝ)
        = ∑ x : Ω, μ x * (hitCount H S x : ℝ) := by
      refine Finset.sum_subset (Finset.subset_univ _) fun ω _ hnot => ?_
      have hc0 : hitCount H S ω = 0 := by
        unfold hitCount
        rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
        intro i hi hωi
        exact hnot (Finset.mem_biUnion.mpr ⟨i, hi, hωi⟩)
      simp [hc0]
    rw [hfull, sum_hitCount_eq_S1]
  have hr1 : ∑ ω ∈ S.biUnion H, Real.sqrt (μ ω) ^ 2 = portfolioHit μ H S := by
    unfold portfolioHit
    exact Finset.sum_congr rfl fun ω _ => Real.sq_sqrt (hμ ω)
  have hr2 : ∑ ω ∈ S.biUnion H, (Real.sqrt (μ ω) * (hitCount H S ω : ℝ)) ^ 2 = S1 + twoS2 := by
    have hterm : ∀ ω : Ω,
        (Real.sqrt (μ ω) * (hitCount H S ω : ℝ)) ^ 2
          = μ ω * (hitCount H S ω : ℝ)
            + μ ω * ((hitCount H S ω : ℝ) * ((hitCount H S ω : ℝ) - 1)) := by
      intro ω
      rw [mul_pow, Real.sq_sqrt (hμ ω)]; ring
    have hsub : ∑ ω ∈ S.biUnion H, (Real.sqrt (μ ω) * (hitCount H S ω : ℝ)) ^ 2
        = ∑ ω : Ω, (Real.sqrt (μ ω) * (hitCount H S ω : ℝ)) ^ 2 := by
      refine Finset.sum_subset (Finset.subset_univ _) fun ω _ hnot => ?_
      have hc0 : hitCount H S ω = 0 := by
        unfold hitCount
        rw [Finset.card_eq_zero, Finset.filter_eq_empty_iff]
        intro i hi hωi
        exact hnot (Finset.mem_biUnion.mpr ⟨i, hi, hωi⟩)
      simp [hc0]
    rw [hsub]
    simp_rw [hterm, Finset.sum_add_distrib, sum_hitCount_eq_S1, sum_hitCount_pairs_eq_two_S2]
    rfl
  rw [hlhs, hr1, hr2] at hcs
  exact hcs

/-- **Hunter–Worsley spanning-tree upper bound** (Hunter 1976; Worsley 1982), in parent-function
form. Let `A 0, ..., A k` be events and let `par r` (for `r : Fin k`) be the parent of vertex
`r.succ`, with `par r ≤ r.castSucc`. Then the edges `{par r, r.succ}` form a spanning tree on the
vertices `0, ..., k` (every tree can be labelled so that each vertex's parent has a smaller label)
and
`μ(⋃ A r) ≤ ∑ μ(A r) - ∑_{r : Fin k} μ(A (par r) ∩ A r.succ)`. -/
theorem hunter_worsley_tree_upper {Ω : Type*} [DecidableEq Ω]
    {μ : Ω → ℝ} (hμ : ∀ ω, 0 ≤ μ ω) :
    ∀ (k : ℕ) (A : Fin (k + 1) → Finset Ω) (par : Fin k → Fin (k + 1)),
      (∀ r : Fin k, par r ≤ r.castSucc) →
      ∑ ω ∈ Finset.univ.biUnion A, μ ω
        ≤ (∑ r : Fin (k + 1), ∑ ω ∈ A r, μ ω)
          - ∑ r : Fin k, ∑ ω ∈ A (par r) ∩ A r.succ, μ ω := by
  intro k
  induction k with
  | zero =>
    intro A par _
    simp
  | succ m ih =>
    intro A par hpar
    let A' : Fin (m + 1) → Finset Ω := fun r => A r.castSucc
    let par' : Fin m → Fin (m + 1) := fun r =>
      ⟨(par r.castSucc).val, by
        have h := hpar r.castSucc
        have h2 : (par r.castSucc).val ≤ r.val := h
        omega⟩
    have hpar' : ∀ r : Fin m, par' r ≤ r.castSucc := fun r => by
      have h := hpar r.castSucc
      exact h
    have hih := ih A' par' hpar'
    have hunion : (Finset.univ : Finset (Fin (m + 2))).biUnion A
        = (Finset.univ : Finset (Fin (m + 1))).biUnion A' ∪ A (Fin.last (m + 1)) := by
      ext ω
      simp only [Finset.mem_biUnion, Finset.mem_univ, true_and, Finset.mem_union, A']
      constructor
      · rintro ⟨r, hr⟩
        revert hr
        refine Fin.lastCases (fun hr => Or.inr hr) (fun j hr => Or.inl ⟨j, hr⟩) r
      · rintro (⟨j, hj⟩ | hlast)
        · exact ⟨j.castSucc, hj⟩
        · exact ⟨Fin.last (m + 1), hlast⟩
    set U := (Finset.univ : Finset (Fin (m + 1))).biUnion A' with hU
    set B := A (Fin.last (m + 1)) with hB
    have hie : ∑ ω ∈ U ∪ B, μ ω = ∑ ω ∈ U, μ ω + ∑ ω ∈ B, μ ω - ∑ ω ∈ U ∩ B, μ ω := by
      linarith [Finset.sum_union_inter (s₁ := U) (s₂ := B) (f := μ)]
    -- the parent of the last vertex lies in the earlier vertices
    have hparlast : par (Fin.last m) ≤ (Fin.last m).castSucc := hpar (Fin.last m)
    have hmem : A (par (Fin.last m)) ⊆ U := by
      have hv : (par (Fin.last m)).val < m + 1 := by
        have h : (par (Fin.last m)).val ≤ m := hparlast
        omega
      have hj : (⟨(par (Fin.last m)).val, hv⟩ : Fin (m + 1)).castSucc = par (Fin.last m) :=
        Fin.ext rfl
      have := Finset.subset_biUnion_of_mem A'
        (Finset.mem_univ (⟨(par (Fin.last m)).val, hv⟩ : Fin (m + 1)))
      simpa only [A', hj] using this
    have hsub_inter : A (par (Fin.last m)) ∩ B ⊆ U ∩ B :=
      Finset.inter_subset_inter_right hmem
    have hinter_le : ∑ ω ∈ A (par (Fin.last m)) ∩ B, μ ω ≤ ∑ ω ∈ U ∩ B, μ ω :=
      Finset.sum_le_sum_of_subset_of_nonneg hsub_inter fun ω _ _ => hμ ω
    have hsum1 : ∑ r : Fin (m + 2), ∑ ω ∈ A r, μ ω
        = (∑ r : Fin (m + 1), ∑ ω ∈ A' r, μ ω) + ∑ ω ∈ B, μ ω := by
      rw [Fin.sum_univ_castSucc]
    have hsum2 : ∑ r : Fin (m + 1), ∑ ω ∈ A (par r) ∩ A r.succ, μ ω
        = (∑ r : Fin m, ∑ ω ∈ A' (par' r) ∩ A' r.succ, μ ω)
          + ∑ ω ∈ A (par (Fin.last m)) ∩ B, μ ω := by
      rw [Fin.sum_univ_castSucc]
      rfl
    rw [hunion, hie, hsum1, hsum2]
    linarith

/-- Path (chain) special case of `hunter_worsley_tree_upper`: for an ordered sequence of events
`A 0, ..., A k`,
`μ(⋃ A r) ≤ ∑ μ(A r) - ∑_{r < k} μ(A r.castSucc ∩ A r.succ)`. This is the spanning *path*
`0 - 1 - ... - k`, one of the trees covered by Hunter's bound; it is not the optimised
(maximum-weight spanning tree) bound. -/
theorem chain_union_upper {Ω : Type*} [DecidableEq Ω]
    {μ : Ω → ℝ} (hμ : ∀ ω, 0 ≤ μ ω) (k : ℕ) (A : Fin (k + 1) → Finset Ω) :
    ∑ ω ∈ Finset.univ.biUnion A, μ ω
      ≤ (∑ r : Fin (k + 1), ∑ ω ∈ A r, μ ω)
        - ∑ r : Fin k, ∑ ω ∈ A r.castSucc ∩ A r.succ, μ ω :=
  hunter_worsley_tree_upper hμ k A (fun r => r.castSucc) (fun _ => le_rfl)

/-- Optimal choice of `m` in the Dawson–Sankoff bound. For `S₁ > 0` and `T ≥ 0` (here `T = 2 S₂`),
write `g m = 2 S₁/(m+1) - T/(m(m+1))`. With `m* = ⌊T/S₁⌋ + 1`, `g m ≤ g m*` for every integer
`m ≥ 1`. -/
theorem dawson_sankoff_optimal_m {S1 T : ℝ} (hS1 : 0 < S1) (hT : 0 ≤ T) {m : ℕ} (hm : 0 < m) :
    (2 / ((m : ℝ) + 1)) * S1 - (1 / ((m : ℝ) * ((m : ℝ) + 1))) * T
      ≤ (2 / (((⌊T / S1⌋₊ + 1 : ℕ) : ℝ) + 1)) * S1
        - (1 / (((⌊T / S1⌋₊ + 1 : ℕ) : ℝ) * (((⌊T / S1⌋₊ + 1 : ℕ) : ℝ) + 1))) * T := by
  set n : ℕ := ⌊T / S1⌋₊ + 1 with hn
  set x : ℝ := T / S1 with hx
  have hx0 : 0 ≤ x := div_nonneg hT hS1.le
  have hTx : T = x * S1 := by rw [hx]; field_simp
  have h1 : (n : ℝ) - 1 ≤ x := by
    have := Nat.floor_le hx0
    rw [hn]; push_cast; linarith
  have h2 : x < (n : ℝ) := by
    have := Nat.lt_floor_add_one x
    rw [hn]; push_cast; linarith
  have hn1 : (1 : ℝ) ≤ n := by rw [hn]; push_cast; linarith [Nat.cast_nonneg (α := ℝ) ⌊x⌋₊]
  have hm1 : (1 : ℝ) ≤ m := by exact_mod_cast hm
  have hmpos : (0 : ℝ) < m := by linarith
  have hnpos : (0 : ℝ) < n := by linarith
  rw [hTx]
  have key : ((2 * m - x) / ((m : ℝ) * (m + 1))) ≤ (2 * n - x) / ((n : ℝ) * (n + 1)) := by
    rw [div_le_div_iff₀ (by positivity) (by positivity)]
    rcases lt_trichotomy (m : ℝ) n with hlt | heq | hgt
    · -- m < n, so m ≤ n - 1
      have hmn : (m : ℝ) + 1 ≤ n := by
        have : m + 1 ≤ n := by exact_mod_cast (by exact_mod_cast hlt : m < n)
        exact_mod_cast this
      have : 0 ≤ ((n : ℝ) - m) * (x * (n + m + 1) - 2 * n * m) := by
        apply mul_nonneg (by linarith)
        nlinarith [mul_nonneg (sub_nonneg.mpr h1) (by linarith : (0 : ℝ) ≤ n + m + 1),
          mul_nonneg (by linarith : (0 : ℝ) ≤ n - m - 1) hnpos.le,
          mul_nonneg (by linarith : (0 : ℝ) ≤ n - m - 1) hmpos.le]
      nlinarith [this]
    · rw [heq]
    · have hmn : (n : ℝ) + 1 ≤ m := by
        have : n + 1 ≤ m := by exact_mod_cast (by exact_mod_cast hgt : n < m)
        exact_mod_cast this
      have : 0 ≤ ((m : ℝ) - n) * (2 * n * m - x * (n + m + 1)) := by
        apply mul_nonneg (by linarith)
        nlinarith [mul_nonneg (sub_nonneg.mpr h2.le) (by linarith : (0 : ℝ) ≤ n + m + 1),
          mul_nonneg (by linarith : (0 : ℝ) ≤ m - n - 1) hnpos.le]
      nlinarith [this]
  have e1 : (2 / ((m : ℝ) + 1)) * S1 - (1 / ((m : ℝ) * ((m : ℝ) + 1))) * (x * S1)
      = S1 * ((2 * m - x) / ((m : ℝ) * (m + 1))) := by field_simp
  have e2 : (2 / ((n : ℝ) + 1)) * S1 - (1 / ((n : ℝ) * ((n : ℝ) + 1))) * (x * S1)
      = S1 * ((2 * n - x) / ((n : ℝ) * (n + 1))) := by field_simp
  rw [e1]
  have e2' : (2 / (((⌊T / S1⌋₊ + 1 : ℕ) : ℝ) + 1)) * S1
        - (1 / (((⌊T / S1⌋₊ + 1 : ℕ) : ℝ) * (((⌊T / S1⌋₊ + 1 : ℕ) : ℝ) + 1))) * (x * S1)
      = S1 * ((2 * n - x) / ((n : ℝ) * (n + 1))) := e2
  rw [e2']
  exact mul_le_mul_of_nonneg_left key hS1.le

/-! ### Part 3: Two-Sided Moment Envelope for Exchangeable Correlated Portfolios -/

/-- Exact polynomial identity for the lower Hermite quadratic touching `x^k` at `x₁`:
`x^k - (k - 1) x₁^(k - 2) x^2 + (k - 2) x₁^(k - 1) x ≥ 0` for all `x ≥ 0`, `x₁ ≥ 0`, `k ≥ 2`. -/
lemma lower_hermite_poly_nonneg {x x₁ : ℝ} (hx : 0 ≤ x) (hx₁ : 0 ≤ x₁) :
    ∀ k : ℕ, 2 ≤ k →
      ((k : ℝ) - 1) * x₁ ^ (k - 2) * x ^ 2 - ((k : ℝ) - 2) * x₁ ^ (k - 1) * x ≤ x ^ k := by
  intro k hk
  -- Write k = m + 2; prove x^(m+1) ≥ x₁^(m+1) + (m+1) x₁^m (x - x₁) by induction on m!
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hk
  clear hk
  have hconv : ((m : ℝ) + 1) * x₁ ^ m * x - (m : ℝ) * x₁ ^ (m + 1) ≤ x ^ (m + 1) := by
    induction m with
    | zero => simp
    | succ r ih =>
      have h1 : 0 ≤ (x - x₁) * (x ^ (r + 1) - x₁ ^ (r + 1)) := by
        rcases le_total x₁ x with hle | hle
        · exact mul_nonneg (by linarith) (sub_nonneg.mpr (pow_le_pow_left₀ hx₁ hle _))
        · exact mul_nonneg_of_nonpos_of_nonpos (by linarith)
            (sub_nonpos.mpr (pow_le_pow_left₀ hx hle _))
      have hmul : x₁ * (((r : ℝ) + 1) * x₁ ^ r * x - (r : ℝ) * x₁ ^ (r + 1))
          ≤ x₁ * x ^ (r + 1) := mul_le_mul_of_nonneg_left ih hx₁
      have hpow : x ^ (r + 1 + 1) = x * x ^ (r + 1) := by ring
      have hpow1 : x₁ ^ (r + 1 + 1) = x₁ * x₁ ^ (r + 1) := by ring
      have hpow0 : x₁ * x₁ ^ r = x₁ ^ (r + 1) := by ring
      have hexp1 : (x - x₁) * (x ^ (r + 1) - x₁ ^ (r + 1))
          = x ^ (r + 1 + 1) - x₁ ^ (r + 1) * x - x₁ * x ^ (r + 1) + x₁ ^ (r + 1 + 1) := by
        rw [hpow, hpow1]; ring
      have hexp2 : x₁ * (((r : ℝ) + 1) * x₁ ^ r * x - (r : ℝ) * x₁ ^ (r + 1))
          = ((r : ℝ) + 1) * x₁ ^ (r + 1) * x - (r : ℝ) * x₁ ^ (r + 1 + 1) := by
        rw [hpow1, ← hpow0]; ring
      push_cast
      linarith
  have hmul_x := mul_le_mul_of_nonneg_left hconv hx
  have hlhs : x * (((m : ℝ) + 1) * x₁ ^ m * x - (m : ℝ) * x₁ ^ (m + 1))
      = ((↑(m + 2) : ℝ) - 1) * x₁ ^ (m + 2 - 2) * x ^ 2
        - ((↑(m + 2) : ℝ) - 2) * x₁ ^ (m + 2 - 1) * x := by
    push_cast; ring
  have hrhs : x * x ^ (m + 1) = x ^ (m + 2) := by ring
  linarith

/-- Exact polynomial identity for the upper Hermite quadratic touching `x^k` at `x₀` and passing
through `(1, 1)`:
`x^k ≤ x₀^k + k x₀^(k - 1) (x - x₀) + ((1 - x₀^k - k x₀^(k - 1) (1 - x₀)) / (1 - x₀)^2) (x - x₀)^2`
for all `x ∈ [0, 1]`, `x₀ ∈ [0, 1)`, `k ≥ 2`. -/
lemma upper_hermite_poly_nonneg {x x₀ : ℝ} (hx0 : 0 ≤ x) (hx1 : x ≤ 1)
    (hx₀0 : 0 ≤ x₀) (hx₀1 : x₀ < 1) :
    ∀ k : ℕ, 2 ≤ k →
      x ^ k ≤ x₀ ^ k + (k : ℝ) * x₀ ^ (k - 1) * (x - x₀)
        + ((1 - x₀ ^ k - (k : ℝ) * x₀ ^ (k - 1) * (1 - x₀)) / (1 - x₀) ^ 2) * (x - x₀) ^ 2 := by
  intro k hk
  obtain ⟨m, rfl⟩ := Nat.exists_eq_add_of_le' hk
  clear hk
  let g : ℝ → ℝ := fun u =>
    ∑ i ∈ Finset.range (m + 1), ((m + 1 - i : ℕ) : ℝ) * u ^ i * x₀ ^ (m - i)
  have hident : ∀ u : ℝ,
      u ^ (m + 2) - x₀ ^ (m + 2) - ((m + 2 : ℕ) : ℝ) * x₀ ^ (m + 1) * (u - x₀)
        = (u - x₀) ^ 2 * g u := by
    intro u
    induction m with
    | zero =>
      simp [g]; ring
    | succ r ih =>
      -- Step identity: g_{r+1}(u) = (r+2) x₀^(r+1) + u * g_r(u) ?
      -- Check: ∑_{i=0}^{r+1} (r+2-i) u^i x₀^{r+1-i}
      --   = (r+2) x₀^{r+1} + ∑_{j=0}^r (r+1-j) u^{j+1} x₀^{r-j}
      --   = (r+2) x₀^{r+1} + u * g_r(u)? Wait: the last power is x₀^{r+1-(j+1)} = x₀^{r-j}! YES!!
      --Wait: what about (u - x₀)^2 * ((r+2) x₀^{r+1} + u * g_r(u))?
      --Wait: check r = 0: g_0(u) = 1. g_1(u) = 2 x₀ + u = 2 x₀ + u * 1!
      --Check (u - x₀)^2 * (2 x₀ + u) = (u^2 - 2 u x₀ + x₀^2)(u + 2 x₀) = u^3 - 3 u x₀^2 + 2 x₀^3 = u^3 - x₀^3 - 3 x₀^2 (u - x₀)!! YES!!
      have hg_step :
          (∑ i ∈ Finset.range (r + 2), ((r + 2 - i : ℕ) : ℝ) * u ^ i * x₀ ^ (r + 1 - i))
            = ((r + 2 : ℕ) : ℝ) * x₀ ^ (r + 1)
              + u * (∑ i ∈ Finset.range (r + 1), ((r + 1 - i : ℕ) : ℝ) * u ^ i * x₀ ^ (r - i)) := by
        rw [Finset.sum_range_succ']
        simp only [Nat.sub_zero, pow_zero, mul_one, add_comm]
        congr 1
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        have hsub1 : r + 2 - (j + 1) = r + 1 - j := by omega
        have hsub2 : r + 1 - (j + 1) = r - j := by omega
        rw [hsub1, hsub2, pow_succ']
        ring
      dsimp only [g] at ih ⊢
      rw [hg_step]
      have hmul : u * (u ^ (r + 2) - x₀ ^ (r + 2) - ((r + 2 : ℕ) : ℝ) * x₀ ^ (r + 1) * (u - x₀))
          = u * ((u - x₀) ^ 2 * ∑ i ∈ Finset.range (r + 1), ((r + 1 - i : ℕ) : ℝ) * u ^ i * x₀ ^ (r - i)) :=
        congrArg (fun z => u * z) ih
      have hpow_u : u ^ (r + 1 + 2) = u * u ^ (r + 2) := by ring
      have hpow_x : x₀ ^ (r + 1 + 2) = x₀ * x₀ ^ (r + 2) := by ring
      have hpow_x1 : x₀ ^ (r + 1 + 1) = x₀ * x₀ ^ (r + 1) := by ring
      set S := ∑ i ∈ Finset.range (r + 1), ((r + 1 - i : ℕ) : ℝ) * u ^ i * x₀ ^ (r - i)
      push_cast at hmul ⊢
      calc
        u ^ (r + 1 + 2) - x₀ ^ (r + 1 + 2) - ((r : ℝ) + 1 + 2) * x₀ ^ (r + 1 + 1) * (u - x₀)
            = u * (u ^ (r + 2) - x₀ ^ (r + 2) - ((r : ℝ) + 2) * x₀ ^ (r + 1) * (u - x₀))
              + (u - x₀) ^ 2 * (((r : ℝ) + 2) * x₀ ^ (r + 1)) := by
              rw [hpow_u, hpow_x, hpow_x1]; ring
        _ = u * ((u - x₀) ^ 2 * S) + (u - x₀) ^ 2 * (((r : ℝ) + 2) * x₀ ^ (r + 1)) := by rw [hmul]
        _ = (u - x₀) ^ 2 * (((r : ℝ) + 2) * x₀ ^ (r + 1) + u * S) := by ring
  have hg_mono : g x ≤ g 1 := by
    dsimp only [g]
    refine Finset.sum_le_sum fun i _ => ?_
    have hpow : x ^ i ≤ 1 ^ i := pow_le_pow_left₀ hx0 hx1 i
    have hc_nn : 0 ≤ ((m + 1 - i : ℕ) : ℝ) := Nat.cast_nonneg _
    have hx₀_nn : 0 ≤ x₀ ^ (m - i) := pow_nonneg hx₀0 _
    exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hpow hc_nn) hx₀_nn
  have h1mx₀ : 0 < 1 - x₀ := sub_pos.mpr hx₀1
  have hg1 : g 1 = (1 - x₀ ^ (m + 2) - ((m + 2 : ℕ) : ℝ) * x₀ ^ (m + 1) * (1 - x₀)) / (1 - x₀) ^ 2 := by
    have h1 := hident 1
    rw [one_pow] at h1
    have hne : (1 - x₀) ^ 2 ≠ 0 := ne_of_gt (pow_pos h1mx₀ 2)
    rw [eq_div_iff hne]
    linarith
  have hbound : (x - x₀) ^ 2 * g x ≤ (x - x₀) ^ 2 * g 1 :=
    mul_le_mul_of_nonneg_left hg_mono (sq_nonneg _)
  have hx_id := hident x
  rw [hg1] at hbound
  have hcast : ((m + 2 : ℕ) : ℝ) = (m : ℝ) + 2 := by push_cast; ring
  have hsub : m + 2 - 1 = m + 1 := by omega
  rw [hsub]
  push_cast at hx_id hbound ⊢
  linarith

/-- **Theorem 3a (Upper envelope for exchangeable correlated hit portfolios)**:
For any finite latent-factor distribution `(Ω, μ)` with conditional hit probabilities `Q : Ω → [0, 1]`,
mean `E[Q] = p ∈ (0, 1)`, and intra-class correlation `ρ ∈ [0, 1]`
(so `Var(Q) = ρ p (1 - p)`), every portfolio size `k ≥ 1` satisfies
`1 - E[(1 - Q)^k] ≤ 1 - (1 - p) (1 - p (1 - ρ))^(k - 1)`. -/
theorem exchangeable_portfolio_upper {Ω : Type*} [Fintype Ω]
    {μ Q : Ω → ℝ} {p ρ : ℝ} {k : ℕ}
    (hμ0 : ∀ ω, 0 ≤ μ ω) (hμ1 : ∑ ω, μ ω = 1)
    (hQ1 : ∀ ω, Q ω ≤ 1)
    (hp0 : 0 < p) (hp1 : p < 1) (hρ0 : 0 ≤ ρ)
    (hmean : ∑ ω, μ ω * Q ω = p)
    (hvar : ∑ ω, μ ω * (Q ω - p) ^ 2 = ρ * p * (1 - p))
    (hk : 1 ≤ k) :
    1 - ∑ ω, μ ω * (1 - Q ω) ^ k ≤ 1 - (1 - p) * (1 - p * (1 - ρ)) ^ (k - 1) := by
  -- Equivalent to (1 - p) (1 - p(1 - ρ))^(k - 1) ≤ ∑ μ (1 - Q)^k
  rcases eq_or_lt_of_le hk with rfl | hk2
  · simp only [Nat.sub_self, pow_zero, mul_one, pow_one]
    have h1 : ∑ ω, μ ω * (1 - Q ω) = 1 - p := by
      have : ∑ ω, μ ω * (1 - Q ω) = ∑ ω, μ ω - ∑ ω, μ ω * Q ω := by
        rw [← Finset.sum_sub_distrib]; congr 1; ext ω; ring
      rw [this, hμ1, hmean]
    linarith
  · set m := 1 - p
    set x₁ := 1 - p * (1 - ρ)
    have hx₁0 : 0 ≤ x₁ := by dsimp only [x₁]; nlinarith
    have hEX : ∑ ω, μ ω * (1 - Q ω) = m := by
      have : ∑ ω, μ ω * (1 - Q ω) = ∑ ω, μ ω - ∑ ω, μ ω * Q ω := by
        rw [← Finset.sum_sub_distrib]; congr 1; ext ω; ring
      rw [this, hμ1, hmean]
    have hEX2 : ∑ ω, μ ω * (1 - Q ω) ^ 2 = m * x₁ := by
      have h1 : ∑ ω, μ ω * (1 - Q ω) ^ 2
          = ∑ ω, μ ω * (Q ω - p) ^ 2 + 2 * (1 - p) * ∑ ω, μ ω * (1 - Q ω) - (1 - p) ^ 2 * ∑ ω, μ ω := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
        refine Finset.sum_congr rfl fun ω _ => by ring
      rw [h1, hvar, hEX, hμ1]
      dsimp only [m, x₁]; ring
    have hpoint : ∀ ω,
        ((k : ℝ) - 1) * x₁ ^ (k - 2) * (1 - Q ω) ^ 2
          - ((k : ℝ) - 2) * x₁ ^ (k - 1) * (1 - Q ω) ≤ (1 - Q ω) ^ k := fun ω =>
      lower_hermite_poly_nonneg (sub_nonneg.mpr (hQ1 ω)) hx₁0 k hk2
    have hsum : ∑ ω, μ ω * (((k : ℝ) - 1) * x₁ ^ (k - 2) * (1 - Q ω) ^ 2
          - ((k : ℝ) - 2) * x₁ ^ (k - 1) * (1 - Q ω))
        ≤ ∑ ω, μ ω * (1 - Q ω) ^ k :=
      Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpoint ω) (hμ0 ω)
    have hlhs : ∑ ω, μ ω * (((k : ℝ) - 1) * x₁ ^ (k - 2) * (1 - Q ω) ^ 2
          - ((k : ℝ) - 2) * x₁ ^ (k - 1) * (1 - Q ω))
        = m * x₁ ^ (k - 1) := by
      have hexp : ∀ ω,
          μ ω * (((k : ℝ) - 1) * x₁ ^ (k - 2) * (1 - Q ω) ^ 2
            - ((k : ℝ) - 2) * x₁ ^ (k - 1) * (1 - Q ω))
          = ((k : ℝ) - 1) * x₁ ^ (k - 2) * (μ ω * (1 - Q ω) ^ 2)
            - ((k : ℝ) - 2) * x₁ ^ (k - 1) * (μ ω * (1 - Q ω)) := fun ω => by ring
      simp_rw [hexp, Finset.sum_sub_distrib, ← Finset.mul_sum, hEX2, hEX]
      have hpow : x₁ ^ (k - 2) * x₁ = x₁ ^ (k - 1) := by
        rw [← pow_succ]; congr 1; omega
      calc
        ((k : ℝ) - 1) * x₁ ^ (k - 2) * (m * x₁) - ((k : ℝ) - 2) * x₁ ^ (k - 1) * m
            = ((k : ℝ) - 1) * m * (x₁ ^ (k - 2) * x₁) - ((k : ℝ) - 2) * m * x₁ ^ (k - 1) := by ring
        _ = m * x₁ ^ (k - 1) := by rw [hpow]; ring
    linarith

/-- **Theorem 3b (Lower envelope for exchangeable correlated hit portfolios)**:
Under the exact same hypotheses as `exchangeable_portfolio_upper`,
`(p / (p + ρ (1 - p))) * (1 - (1 - p)^k (1 - ρ)^k) ≤ 1 - E[(1 - Q)^k]`. -/
theorem exchangeable_portfolio_lower {Ω : Type*} [Fintype Ω]
    {μ Q : Ω → ℝ} {p ρ : ℝ} {k : ℕ}
    (hμ0 : ∀ ω, 0 ≤ μ ω) (hμ1 : ∑ ω, μ ω = 1)
    (hQ0 : ∀ ω, 0 ≤ Q ω) (hQ1 : ∀ ω, Q ω ≤ 1)
    (hp0 : 0 < p) (hp1 : p < 1) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1)
    (hmean : ∑ ω, μ ω * Q ω = p)
    (hvar : ∑ ω, μ ω * (Q ω - p) ^ 2 = ρ * p * (1 - p))
    (hk : 1 ≤ k) :
    (p / (p + ρ * (1 - p))) * (1 - (1 - p) ^ k * (1 - ρ) ^ k)
      ≤ 1 - ∑ ω, μ ω * (1 - Q ω) ^ k := by
  have hden_pos : 0 < p + ρ * (1 - p) := by nlinarith
  rcases eq_or_lt_of_le hk with rfl | hk2
  · simp only [pow_one]
    have h1 : ∑ ω, μ ω * (1 - Q ω) = 1 - p := by
      have : ∑ ω, μ ω * (1 - Q ω) = ∑ ω, μ ω - ∑ ω, μ ω * Q ω := by
        rw [← Finset.sum_sub_distrib]; congr 1; ext ω; ring
      rw [this, hμ1, hmean]
    have hlhs : (p / (p + ρ * (1 - p))) * (1 - (1 - p) * (1 - ρ)) = p := by
      field_simp [ne_of_gt hden_pos]; ring
    linarith
  · set m := 1 - p
    set x₀ := (1 - p) * (1 - ρ)
    have hx₀0 : 0 ≤ x₀ := mul_nonneg (by linarith) (by linarith)
    have hx₀1 : x₀ < 1 := by dsimp only [x₀]; nlinarith
    have h1mx₀ : 1 - x₀ = p + ρ * (1 - p) := by dsimp only [x₀]; ring
    have hEX : ∑ ω, μ ω * (1 - Q ω) = m := by
      have : ∑ ω, μ ω * (1 - Q ω) = ∑ ω, μ ω - ∑ ω, μ ω * Q ω := by
        rw [← Finset.sum_sub_distrib]; congr 1; ext ω; ring
      rw [this, hμ1, hmean]
    have hEX_sub : ∑ ω, μ ω * ((1 - Q ω) - x₀) = ρ * m := by
      have : ∑ ω, μ ω * ((1 - Q ω) - x₀) = ∑ ω, μ ω * (1 - Q ω) - x₀ * ∑ ω, μ ω := by
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun ω _ => by ring
      rw [this, hEX, hμ1]
      dsimp only [m, x₀]; ring
    have hEX_sq : ∑ ω, μ ω * ((1 - Q ω) - x₀) ^ 2 = ρ * m * (1 - x₀) := by
      have h1 : ∑ ω, μ ω * ((1 - Q ω) - x₀) ^ 2
          = ∑ ω, μ ω * (Q ω - p) ^ 2
            + 2 * (m - x₀) * ∑ ω, μ ω * ((1 - Q ω) - m)
            + (m - x₀) ^ 2 * ∑ ω, μ ω := by
        rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun ω _ => by dsimp only [m]; ring
      have hcent : ∑ ω, μ ω * ((1 - Q ω) - m) = 0 := by
        have : ∑ ω, μ ω * ((1 - Q ω) - m) = ∑ ω, μ ω * (1 - Q ω) - m * ∑ ω, μ ω := by
          rw [Finset.mul_sum, ← Finset.sum_sub_distrib]; refine Finset.sum_congr rfl fun ω _ => by ring
        rw [this, hEX, hμ1]; ring
      rw [h1, hvar, hcent, hμ1]
      dsimp only [m, x₀]; ring
    set c := (1 - x₀ ^ k - (k : ℝ) * x₀ ^ (k - 1) * (1 - x₀)) / (1 - x₀) ^ 2
    have hpoint : ∀ ω,
        (1 - Q ω) ^ k ≤ x₀ ^ k + (k : ℝ) * x₀ ^ (k - 1) * ((1 - Q ω) - x₀)
          + c * ((1 - Q ω) - x₀) ^ 2 := fun ω =>
      upper_hermite_poly_nonneg (sub_nonneg.mpr (hQ1 ω)) (by linarith [hQ0 ω]) hx₀0 hx₀1 k hk2
    have hsum : ∑ ω, μ ω * (1 - Q ω) ^ k
        ≤ ∑ ω, μ ω * (x₀ ^ k + (k : ℝ) * x₀ ^ (k - 1) * ((1 - Q ω) - x₀)
            + c * ((1 - Q ω) - x₀) ^ 2) :=
      Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpoint ω) (hμ0 ω)
    have hrhs : ∑ ω, μ ω * (x₀ ^ k + (k : ℝ) * x₀ ^ (k - 1) * ((1 - Q ω) - x₀)
            + c * ((1 - Q ω) - x₀) ^ 2)
        = 1 - (p / (p + ρ * (1 - p))) * (1 - (1 - p) ^ k * (1 - ρ) ^ k) := by
      have hexp : ∀ ω,
          μ ω * (x₀ ^ k + (k : ℝ) * x₀ ^ (k - 1) * ((1 - Q ω) - x₀) + c * ((1 - Q ω) - x₀) ^ 2)
          = x₀ ^ k * μ ω + (k : ℝ) * x₀ ^ (k - 1) * (μ ω * ((1 - Q ω) - x₀))
            + c * (μ ω * ((1 - Q ω) - x₀) ^ 2) := fun ω => by ring
      simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum, hμ1, hEX_sub, hEX_sq]
      have hne : 1 - x₀ ≠ 0 := ne_of_gt (sub_pos.mpr hx₀1)
      have hpow_x0 : x₀ ^ k = (1 - p) ^ k * (1 - ρ) ^ k := by dsimp only [x₀]; rw [mul_pow]
      dsimp only [c]
      rw [← h1mx₀, ← hpow_x0]
      have h1mx₀_eq : 1 - x₀ = 1 - m + ρ * m := by dsimp only [m, x₀]; ring
      have hp_eq : p = 1 - m := by dsimp only [m]; ring
      rw [hp_eq]
      field_simp [hne]
      dsimp only [m, x₀]; ring
    linarith

/-- **Theorem 3c (Attainment of both exchangeable portfolio bounds, with `k`-independent
witnesses, on `Bool`)**: for every `p ∈ (0, 1)` and `ρ ∈ [0, 1]` there exist two-point latent
distributions (`μ`, `Q` on `Bool`, fixed before `k` is chosen) with mean `p` and variance
`ρ p (1 - p)` such that, for **every** `k ≥ 1`, the first attains equality in the upper envelope
and the second (a different distribution) attains equality in the lower envelope. -/
theorem exchangeable_bounds_attained {p ρ : ℝ}
    (hp0 : 0 < p) (hp1 : p < 1) (hρ0 : 0 ≤ ρ) (hρ1 : ρ ≤ 1) :
    (∃ μ Q : Bool → ℝ,
      (∀ ω, 0 ≤ μ ω) ∧ (∑ ω, μ ω = 1) ∧ (∀ ω, 0 ≤ Q ω) ∧ (∀ ω, Q ω ≤ 1) ∧
      (∑ ω, μ ω * Q ω = p) ∧ (∑ ω, μ ω * (Q ω - p) ^ 2 = ρ * p * (1 - p)) ∧
      ∀ k : ℕ, 1 ≤ k →
        1 - ∑ ω, μ ω * (1 - Q ω) ^ k = 1 - (1 - p) * (1 - p * (1 - ρ)) ^ (k - 1)) ∧
    (∃ μ Q : Bool → ℝ,
      (∀ ω, 0 ≤ μ ω) ∧ (∑ ω, μ ω = 1) ∧ (∀ ω, 0 ≤ Q ω) ∧ (∀ ω, Q ω ≤ 1) ∧
      (∑ ω, μ ω * Q ω = p) ∧ (∑ ω, μ ω * (Q ω - p) ^ 2 = ρ * p * (1 - p)) ∧
      ∀ k : ℕ, 1 ≤ k →
        1 - ∑ ω, μ ω * (1 - Q ω) ^ k
          = (p / (p + ρ * (1 - p))) * (1 - (1 - p) ^ k * (1 - ρ) ^ k)) := by
  have hx1_pos : 0 < 1 - p * (1 - ρ) := by nlinarith
  have hden_pos : 0 < p + ρ * (1 - p) := by nlinarith
  constructor
  · -- Upper witness: 1 - Q takes values 0 (prob w₀) and x₁ = 1 - p(1 - ρ) (prob (1 - p)/x₁)
    let w1 := (1 - p) / (1 - p * (1 - ρ))
    let μ : Bool → ℝ := fun b => if b then 1 - w1 else w1
    let Q : Bool → ℝ := fun b => if b then 1 else p * (1 - ρ)
    refine ⟨μ, Q, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro b; cases b <;> simp only [μ, w1, ↓reduceIte, Bool.false_eq_true]
      · exact div_nonneg (by linarith) (le_of_lt hx1_pos)
      · rw [sub_nonneg, div_le_one hx1_pos]; nlinarith
    · simp [μ]
    · intro b; cases b <;> (simp [Q]; try nlinarith)
    · intro b; cases b <;> (simp [Q]; try nlinarith)
    · simp only [Fintype.sum_bool, μ, Q, w1, ↓reduceIte, Bool.false_eq_true]
      field_simp [ne_of_gt hx1_pos]; ring
    · simp only [Fintype.sum_bool, μ, Q, w1, ↓reduceIte, Bool.false_eq_true]
      field_simp [ne_of_gt hx1_pos]; ring
    · intro k hk
      simp only [Fintype.sum_bool, μ, Q, w1, ↓reduceIte, Bool.false_eq_true, sub_self,
        zero_pow (by omega : k ≠ 0), mul_zero, zero_add]
      have hpow : (1 - p * (1 - ρ)) ^ k = (1 - p * (1 - ρ)) * (1 - p * (1 - ρ)) ^ (k - 1) := by
        rw [← pow_succ']; congr 1; omega
      rw [hpow]
      field_simp [ne_of_gt hx1_pos]
  · -- Lower witness: 1 - Q takes values 1 (prob w1) and x₀ = (1-p)(1-ρ) (prob 1 - w1)
    let w1 := ρ * (1 - p) / (p + ρ * (1 - p))
    let μ : Bool → ℝ := fun b => if b then w1 else 1 - w1
    let Q : Bool → ℝ := fun b => if b then 0 else 1 - (1 - p) * (1 - ρ)
    refine ⟨μ, Q, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · intro b; cases b <;> simp only [μ, w1, ↓reduceIte, Bool.false_eq_true]
      · rw [sub_nonneg, div_le_one hden_pos]; linarith
      · exact div_nonneg (by nlinarith) (le_of_lt hden_pos)
    · simp [μ]
    · intro b; cases b <;> (simp [Q]; try nlinarith)
    · intro b; cases b <;> (simp [Q]; try nlinarith)
    · simp only [Fintype.sum_bool, μ, Q, w1, ↓reduceIte, Bool.false_eq_true]
      field_simp [ne_of_gt hden_pos]; ring
    · simp only [Fintype.sum_bool, μ, Q, w1, ↓reduceIte, Bool.false_eq_true]
      field_simp [ne_of_gt hden_pos]; ring
    · intro k hk
      simp only [Fintype.sum_bool, μ, Q, w1, ↓reduceIte, Bool.false_eq_true, sub_zero, one_pow,
        mul_one]
      have hsub : 1 - (1 - (1 - p) * (1 - ρ)) = (1 - p) * (1 - ρ) := by ring
      rw [hsub, mul_pow]
      field_simp [ne_of_gt hden_pos]; ring

end Solved.Stats.Portfolio
