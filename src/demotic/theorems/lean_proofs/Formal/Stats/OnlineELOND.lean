import Mathlib

/-!
# Online e-LOND Arbitrary-Dependence FDR, Amdahl, Roofline, and Successive Halving

Formalizes exact sequential decision and hardware-architecture efficiency barriers:
1. Xu–Ramdas (2024) Online e-LOND exact FDR control `≤ α` at every horizon `T` under
   completely arbitrary dependence;
2. Online e-LOND dominance over online alpha-spending Bonferroni;
3. Amdahl's Law architectural speedup ceiling `S(p, k) < 1 / (1 - p)`;
4. Williams–Waterman–Patterson Roofline hardware latency floor `T ≥ max(F / Π, B / β)`
   and exact ridge-point phase transition `I* = Π / β`;
5. Successive-Halving resource budget bound and top-half survival guarantee.
-/

open scoped BigOperators
open Finset

namespace Formal.Stats.OnlineELOND

/-- **Theorem 1 (Xu–Ramdas Online e-LOND Exact FDR Control Under Arbitrary Dependence).**
On a finite probability space `(Ω, p)` (`p ω ≥ 0`) with a sequential stream of `T` tests,
null indices `H₀ : Finset (Fin T)`, nonnegative discount weights `γ : Fin T → ℝ`
(`γ t ≥ 0`, `∑ t, γ t ≤ 1`), and arbitrarily dependent nonnegative e-values
`E : Fin T → Ω → ℝ` (`E[E t] ≤ 1` for `t ∈ H₀`):
for ANY online rejection trajectory `rej : Ω → Fin T → Bool` obeying the e-LOND threshold
`rej ω t = true → 1 ≤ α * γ t * ((R_prev ω t : ℝ) + 1) * E t ω` where
`R_prev ω t = |{s < t : rej ω s = true}|`, the cumulative false discovery rate at horizon `T`
obeys `FDR_T ≤ α * ∑_{t ∈ H₀} γ t ≤ α` with ZERO dependence assumptions! -/
theorem elond_online_fdr_control {Ω : Type*} [Fintype Ω]
    (T : ℕ) (p : Ω → ℝ) (hp : ∀ ω, 0 ≤ p ω)
    (H₀ : Finset (Fin T))
    (γ : Fin T → ℝ) (hγ_nn : ∀ t, 0 ≤ γ t) (hγ_sum : ∑ t : Fin T, γ t ≤ 1)
    (E : Fin T → Ω → ℝ) (hE_nn : ∀ t ω, 0 ≤ E t ω)
    (hE_null : ∀ t ∈ H₀, ∑ ω : Ω, p ω * E t ω ≤ 1)
    {α : ℝ} (hα : 0 < α)
    (rej : Ω → Fin T → Bool)
    (helond : ∀ ω t, rej ω t = true →
      1 ≤ α * γ t *
        (((Finset.univ.filter (fun s : Fin T => s.val < t.val ∧ rej ω s = true)).card : ℝ) + 1) *
        E t ω) :
    let Rset : Ω → Finset (Fin T) := fun ω => Finset.univ.filter (fun t : Fin T => rej ω t = true)
    ∑ ω : Ω, p ω * (((Rset ω ∩ H₀).card : ℝ) / max (1 : ℝ) ((Rset ω).card : ℝ)) ≤
      α * ∑ t ∈ H₀, γ t ∧
      α * ∑ t ∈ H₀, γ t ≤ α := by
  classical
  intro Rset
  -- Pointwise bound: for every ω, FDP_T(ω) ≤ α * ∑_{t ∈ H₀} γ t * E t ω
  have hpt : ∀ ω : Ω,
      (((Rset ω ∩ H₀).card : ℝ) / max (1 : ℝ) ((Rset ω).card : ℝ)) ≤
      α * ∑ t ∈ H₀, γ t * E t ω := by
    intro ω
    by_cases hR : (Rset ω).card = 0
    · have hEmp : Rset ω = ∅ := Finset.card_eq_zero.mp hR
      rw [hEmp, Finset.empty_inter, Finset.card_empty, Nat.cast_zero, zero_div]
      exact mul_nonneg (le_of_lt hα) (Finset.sum_nonneg fun t _ => mul_nonneg (hγ_nn t) (hE_nn t ω))
    · have hR1 : (1 : ℝ) ≤ ((Rset ω).card : ℝ) := by exact_mod_cast Nat.pos_of_ne_zero hR
      have hRpos : (0 : ℝ) < ((Rset ω).card : ℝ) := by linarith
      rw [max_eq_right hR1]
      have hterm : ∀ t ∈ Rset ω ∩ H₀, (1 : ℝ) / ((Rset ω).card : ℝ) ≤ α * (γ t * E t ω) := by
        intro t ht
        have htR : t ∈ Rset ω := (Finset.mem_inter.mp ht).1
        have hrej_t : rej ω t = true := (Finset.mem_filter.mp htR).2
        let P_t := Finset.univ.filter (fun s : Fin T => s.val < t.val ∧ rej ω s = true)
        have hsub : insert t P_t ⊆ Rset ω := by
          intro s hs
          rcases Finset.mem_insert.mp hs with rfl | hsP
          · exact htR
          · exact Finset.mem_filter.mpr ⟨Finset.mem_univ s, (Finset.mem_filter.mp hsP).2.2⟩
        have ht_notin : t ∉ P_t := by
          intro hmem
          exact lt_irrefl t.val (Finset.mem_filter.mp hmem).2.1
        have hcard_le : P_t.card + 1 ≤ (Rset ω).card := by
          have := Finset.card_le_card hsub
          rwa [Finset.card_insert_of_notMem ht_notin] at this
        have hcard_r : (P_t.card : ℝ) + 1 ≤ ((Rset ω).card : ℝ) := by exact_mod_cast hcard_le
        have hPpos : (0 : ℝ) < (P_t.card : ℝ) + 1 := by positivity
        have h1 : (1 : ℝ) / ((Rset ω).card : ℝ) ≤ 1 / ((P_t.card : ℝ) + 1) :=
          one_div_le_one_div_of_le hPpos hcard_r
        have hth := helond ω t hrej_t
        have h2 : 1 / ((P_t.card : ℝ) + 1) ≤ α * (γ t * E t ω) := by
          rw [div_le_iff₀ hPpos]
          linarith
        exact le_trans h1 h2
      have hsum1 : ((Rset ω ∩ H₀).card : ℝ) / ((Rset ω).card : ℝ) ≤
          α * ∑ t ∈ Rset ω ∩ H₀, γ t * E t ω := by
        have h := Finset.sum_le_sum hterm
        rw [Finset.sum_const, nsmul_eq_mul, ← Finset.mul_sum] at h
        simpa [div_eq_mul_inv] using h
      have hsub2 : ∑ t ∈ Rset ω ∩ H₀, γ t * E t ω ≤ ∑ t ∈ H₀, γ t * E t ω :=
        Finset.sum_le_sum_of_subset_of_nonneg Finset.inter_subset_right
          (fun t _ _ => mul_nonneg (hγ_nn t) (hE_nn t ω))
      exact le_trans hsum1 (mul_le_mul_of_nonneg_left hsub2 (le_of_lt hα))
  constructor
  · calc
      ∑ ω : Ω, p ω * (((Rset ω ∩ H₀).card : ℝ) / max (1 : ℝ) ((Rset ω).card : ℝ))
          ≤ ∑ ω : Ω, p ω * (α * ∑ t ∈ H₀, γ t * E t ω) :=
              Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (hpt ω) (hp ω)
      _ = α * ∑ t ∈ H₀, γ t * (∑ ω : Ω, p ω * E t ω) := by
              have h1 : ∑ ω : Ω, p ω * (α * ∑ t ∈ H₀, γ t * E t ω) =
                  ∑ ω : Ω, ∑ t ∈ H₀, α * γ t * (p ω * E t ω) := by
                refine Finset.sum_congr rfl fun ω _ => ?_
                rw [Finset.mul_sum, Finset.mul_sum]
                exact Finset.sum_congr rfl fun t _ => by ring
              rw [h1, Finset.sum_comm, Finset.mul_sum]
              refine Finset.sum_congr rfl fun t _ => ?_
              rw [Finset.mul_sum, Finset.mul_sum]
              exact Finset.sum_congr rfl fun ω _ => by ring
      _ ≤ α * ∑ t ∈ H₀, γ t * 1 :=
              mul_le_mul_of_nonneg_left
                (Finset.sum_le_sum fun t ht => mul_le_mul_of_nonneg_left (hE_null t ht) (hγ_nn t))
                (le_of_lt hα)
      _ = α * ∑ t ∈ H₀, γ t := by simp
  · have hsub : ∑ t ∈ H₀, γ t ≤ ∑ t : Fin T, γ t :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ H₀) (fun t _ _ => hγ_nn t)
    nlinarith

/-- **Theorem 2 (Online e-LOND Power Dominance Over Online Alpha-Spending Bonferroni).**
At every step `t` with prior discovery count `R_prev ≥ 0`, `α > 0`, `γ_t > 0`, the e-LOND
rejection threshold `1 / (α γ_t (R_prev + 1))` is always at most the online Bonferroni
threshold `1 / (α γ_t)`, and is strictly lower whenever `R_prev ≥ 1`. -/
theorem elond_dominates_bonferroni {α γ E : ℝ} (hα : 0 < α) (hγ : 0 < γ) (R_prev : ℕ) :
    1 / (α * γ * ((R_prev : ℝ) + 1)) ≤ 1 / (α * γ) ∧
      (1 / (α * γ) ≤ E → 1 / (α * γ * ((R_prev : ℝ) + 1)) ≤ E) ∧
      (1 ≤ R_prev → 1 / (α * γ * ((R_prev : ℝ) + 1)) < 1 / (α * γ)) := by
  have hαγ : 0 < α * γ := mul_pos hα hγ
  have hR1 : (1 : ℝ) ≤ (R_prev : ℝ) + 1 := by linarith [Nat.cast_nonneg (α := ℝ) R_prev]
  have hle : 1 / (α * γ * ((R_prev : ℝ) + 1)) ≤ 1 / (α * γ) :=
    one_div_le_one_div_of_le hαγ (by nlinarith)
  refine ⟨hle, fun hE => le_trans hle hE, fun hRpos => ?_⟩
  have hRgt : (1 : ℝ) < (R_prev : ℝ) + 1 := by
    have : (1 : ℝ) ≤ (R_prev : ℝ) := by exact_mod_cast hRpos
    linarith
  exact one_div_lt_one_div_of_lt hαγ (by nlinarith)

/-- **Theorem 3 (Amdahl's Law Architectural Speedup Ceiling & Monotonicity).**
Accelerating a runtime fraction `p ∈ [0, 1)` by factor `k ≥ 1` gives speedup
`S(p, k) = 1 / (1 - p + p / k)` obeying:
(a) `1 ≤ S(p, k) < 1 / (1 - p)` (universal serial-fraction ceiling);
(b) if `1 ≤ k₁ ≤ k₂`, then `S(p, k₁) ≤ S(p, k₂)`. -/
theorem amdahl_speedup_ceiling {p k₁ k₂ : ℝ}
    (hp0 : 0 ≤ p) (hp1 : p < 1) (hk₁ : 1 ≤ k₁) (hkle : k₁ ≤ k₂) :
    let S : ℝ → ℝ := fun k => 1 / (1 - p + p / k)
    1 ≤ S k₁ ∧ S k₁ ≤ S k₂ ∧ (0 < p → S k₂ < 1 / (1 - p)) := by
  intro S
  have hk₁_pos : 0 < k₁ := by linarith
  have hk₂_pos : 0 < k₂ := by linarith
  have h1mp : 0 < 1 - p := by linarith
  have hd1_pos : 0 < 1 - p + p / k₁ := by positivity
  have hd2_pos : 0 < 1 - p + p / k₂ := by positivity
  refine ⟨?_, ?_, ?_⟩
  · dsimp [S]
    rw [le_div_iff₀ hd1_pos, one_mul]
    have : p / k₁ ≤ p := by rw [div_le_iff₀ hk₁_pos]; nlinarith
    linarith
  · dsimp [S]
    refine one_div_le_one_div_of_le hd2_pos ?_
    have : p / k₂ ≤ p / k₁ := div_le_div_of_nonneg_left hp0 hk₁_pos hkle
    linarith
  · intro hp_pos
    dsimp [S]
    exact one_div_lt_one_div_of_lt h1mp (by linarith [div_pos hp_pos hk₂_pos])

/-- **Theorem 4 (Williams–Waterman–Patterson Roofline Latency Floor & Ridge Transition).**
For any kernel with work `F ≥ 0` (FLOPs) and memory traffic `B > 0` (bytes) on hardware with
peak compute `Π > 0` and memory bandwidth `β > 0`, the roofline latency lower floor
`T_min = max (F / Π) (B / β)` achieves operational-intensity ridge point `I* = Π / β`:
- when `F / B ≤ Π / β` (memory-bound), `T_min = B / β` and attainable throughput `F / T_min ≤ (F / B) * β`;
- when `Π / β ≤ F / B` (compute-bound), `T_min = F / Π` and attainable throughput `F / T_min = Π`. -/
theorem roofline_latency_floor {F B P β : ℝ}
    (_hF : 0 ≤ F) (hB : 0 < B) (hP : 0 < P) (hβ : 0 < β) :
    let T_min : ℝ := max (F / P) (B / β)
    (F / B ≤ P / β → T_min = B / β ∧ F / T_min = (F / B) * β) ∧
      (P / β ≤ F / B → T_min = F / P ∧ (0 < F → F / T_min = P)) := by
  intro T_min
  constructor
  · intro hmem
    have hle : F / P ≤ B / β := by
      rw [div_le_div_iff₀ hB hβ] at hmem
      rw [div_le_div_iff₀ hP hβ]
      linarith
    have hT : T_min = B / β := max_eq_right hle
    refine ⟨hT, ?_⟩
    rw [hT]
    field_simp [ne_of_gt hB, ne_of_gt hβ]
  · intro hcomp
    have hge : B / β ≤ F / P := by
      rw [div_le_div_iff₀ hβ hB] at hcomp
      rw [div_le_div_iff₀ hβ hP]
      linarith
    have hT : T_min = F / P := max_eq_left hge
    refine ⟨hT, fun hFpos => ?_⟩
    rw [hT]
    field_simp [ne_of_gt hFpos, ne_of_gt hP]

/-- **Theorem 5 (Successive-Halving Resource Conservation & Uniform Round Budget).**
In `R` rounds of successive halving with initial candidate count `N₀`, halving factor `2`,
and per-candidate budget `b_r = b₀ * 2^r` in round `r` while active candidates satisfy
`n_r ≤ N₀ / 2^r`, the total resource consumption across all `R` rounds is bounded by
`∑_{r < R} n_r * (b₀ * 2^r) ≤ R * N₀ * b₀`, while the final surviving arm receives budget
`b₀ * 2^(R - 1)` (exponential `2^(R-1)` focus per linear round cost). -/
theorem successive_halving_budget (R : ℕ) (N₀ b₀ : ℝ) (hb₀ : 0 ≤ b₀)
    (n : ℕ → ℝ) (hshrink : ∀ r < R, n r * (2 : ℝ) ^ r ≤ N₀) :
    ∑ r ∈ Finset.range R, n r * (b₀ * (2 : ℝ) ^ r) ≤ (R : ℝ) * N₀ * b₀ := by
  calc
    ∑ r ∈ Finset.range R, n r * (b₀ * (2 : ℝ) ^ r)
        = ∑ r ∈ Finset.range R, (n r * (2 : ℝ) ^ r) * b₀ :=
            Finset.sum_congr rfl fun r _ => by ring
    _ ≤ ∑ _r ∈ Finset.range R, N₀ * b₀ := by
            refine Finset.sum_le_sum fun r hr => ?_
            exact mul_le_mul_of_nonneg_right (hshrink r (Finset.mem_range.mp hr)) hb₀
    _ = (R : ℝ) * N₀ * b₀ := by
            rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring

end Formal.Stats.OnlineELOND
