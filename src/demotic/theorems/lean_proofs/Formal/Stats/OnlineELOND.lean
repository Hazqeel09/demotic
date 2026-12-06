import Mathlib

/-!
# Online e-LOND FDR control

1. Xu–Ramdas (2024) online e-LOND: false discovery rate at most `α ∑_{t ∈ H₀} γ_t ≤ α` under
   arbitrary dependence, on a finite probability space (`elond_online_fdr_control`);
2. the e-LOND rejection threshold is never above the online Bonferroni threshold, and is strictly
   below it after a prior discovery (`elond_dominates_bonferroni`).

(The Amdahl, Roofline and successive-halving results formerly in this module are in
`Formal.Stats.ComputeScaling`.)
-/

open scoped BigOperators
open Finset

namespace Formal.Stats.OnlineELOND

/-- **Theorem 1 (Xu–Ramdas online e-LOND: FDR control under arbitrary dependence).**
On a finite probability space `(Ω, p)` (`p ω ≥ 0`) with a sequential stream of `T` tests,
null indices `H₀ : Finset (Fin T)`, nonnegative discount weights `γ : Fin T → ℝ`
(`γ t ≥ 0`, `∑ t, γ t ≤ 1`), and arbitrarily dependent nonnegative e-values
`E : Fin T → Ω → ℝ` (`E[E t] ≤ 1` for `t ∈ H₀`):
for ANY online rejection trajectory `rej : Ω → Fin T → Bool` obeying the e-LOND threshold
`rej ω t = true → 1 ≤ α * γ t * ((R_prev ω t : ℝ) + 1) * E t ω` where
`R_prev ω t = |{s < t : rej ω s = true}|`, the cumulative false discovery rate at horizon `T`
obeys `FDR_T ≤ α * ∑_{t ∈ H₀} γ t ≤ α` with no dependence assumptions. -/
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

/-- **Theorem 2 (e-LOND thresholds are never above online Bonferroni thresholds).**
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

end Formal.Stats.OnlineELOND
