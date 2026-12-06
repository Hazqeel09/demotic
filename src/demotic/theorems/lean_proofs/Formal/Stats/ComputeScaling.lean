import Mathlib

/-!
# Elementary bounds for parallel and compute-budgeted computation

Elementary algebra, not statistics (split out of `Formal.Stats.OnlineELOND`):
1. Amdahl's law: `1 ≤ S(p, k) ≤ k`, `S` monotone in `k`, and `S(p, k) < 1 / (1 - p)` for `p > 0`
   (`amdahl_speedup_ceiling`, `amdahl_speedup_le_factor`);
2. the Roofline model: `T_min = max (F/P) (B/β)` is *defined* as the model's floor
   (`roofline_latency_floor` evaluates it in the two regimes); for any time satisfying the model's
   two floors the throughput is at most `min P ((F/B) β)` (`roofline_throughput_bound`);
3. a successive-halving budget bound for any factor `η` (`successive_halving_budget_eta`), attained
   when `n_r = N₀ / η^r` and `η > 0` (`successive_halving_budget_tight`); `η = 2` is
   `successive_halving_budget`.  No survival or regret guarantee is proved.
-/

open scoped BigOperators
open Finset

namespace Formal.Stats.ComputeScaling

/-- **Theorem 1 (Amdahl's Law Architectural Speedup Ceiling & Monotonicity).**
Accelerating a runtime fraction `p ∈ [0, 1)` by factor `k ≥ 1` gives speedup
`S(p, k) = 1 / (1 - p + p / k)` obeying:
(a) `1 ≤ S(p, k)`, and, when `0 < p`, `S(p, k) < 1 / (1 - p)` (strict serial-fraction ceiling; at `p = 0`, `S = 1 = 1/(1-p)`);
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

/-- **Theorem 2 (Roofline model: the two regimes of `T_min`; `T_min` is defined as the model floor).**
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

/-- **Theorem 3 (Successive halving, factor `2`: total budget bound).**
In `R` rounds with per-candidate budget `b_r = b₀ * 2^r` in round `r`, if the active candidate
counts satisfy `n_r * 2^r ≤ N₀` for `r < R`, the total consumption satisfies
`∑_{r < R} n_r * (b₀ * 2^r) ≤ R * N₀ * b₀`.  (The final-arm budget `b₀ * 2^(R-1)` is a definition,
not a theorem; the general-`η` statement is `successive_halving_budget_eta`.) -/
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

/-- **Theorem 1b (Amdahl: speedup never exceeds the acceleration factor).**
For `p ∈ [0, 1]` and `k ≥ 1`, `S(p, k) = 1 / (1 - p + p / k) ≤ k`.  Together with
`amdahl_speedup_ceiling` this gives `S(p, k) ≤ min (k, 1 / (1 - p))` for `p < 1`. -/
theorem amdahl_speedup_le_factor {p k : ℝ} (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (hk : 1 ≤ k) :
    1 / (1 - p + p / k) ≤ k := by
  have hk0 : 0 < k := by linarith
  have hd : 0 < 1 - p + p / k := by
    rcases eq_or_lt_of_le hp1 with h | h
    · rw [h]; simp; positivity
    · have : 0 < 1 - p := by linarith
      positivity
  rw [div_le_iff₀ hd]
  have : k * (1 - p + p / k) = k * (1 - p) + p := by field_simp
  rw [this]
  nlinarith

/-- **Theorem 2b (Roofline: throughput bound from the model's latency floor).**
*Modelling assumption* (the Roofline model of Williams–Waterman–Patterson 2009, not derived here):
a kernel with work `F ≥ 0` and traffic `B > 0` on a machine with peak compute `P > 0` and
bandwidth `β > 0` has execution time `T` with `F / P ≤ T` and `B / β ≤ T`.  Then for `T > 0`
the attained throughput satisfies `F / T ≤ min P ((F / B) * β)`.  (`T_min = max (F/P) (B/β)` in
`roofline_latency_floor` is the least time satisfying the assumption.) -/
theorem roofline_throughput_bound {F B P β T : ℝ}
    (hF : 0 ≤ F) (hB : 0 < B) (hP : 0 < P) (hβ : 0 < β) (hT : 0 < T)
    (hcomp : F / P ≤ T) (hmem : B / β ≤ T) :
    F / T ≤ min P ((F / B) * β) := by
  refine le_min ?_ ?_
  · rw [div_le_iff₀ hT]
    rw [div_le_iff₀ hP] at hcomp
    linarith
  · rw [div_le_iff₀ hT]
    have h1 : F / B * β * T ≥ F / B * β * (B / β) :=
      mul_le_mul_of_nonneg_left hmem (by positivity)
    have h2 : F / B * β * (B / β) = F := by field_simp
    linarith

/-- **Theorem 3b (Successive halving with general factor `η`).**
For any real `η` and per-candidate round-`r` budget `b₀ * η ^ r`, if the surviving candidate
counts satisfy `n r * η ^ r ≤ N₀` for `r < R`, then the total consumption over `R` rounds is at
most `R * N₀ * b₀`. -/
theorem successive_halving_budget_eta (R : ℕ) (η N₀ b₀ : ℝ) (hb₀ : 0 ≤ b₀)
    (n : ℕ → ℝ) (hshrink : ∀ r < R, n r * η ^ r ≤ N₀) :
    ∑ r ∈ Finset.range R, n r * (b₀ * η ^ r) ≤ (R : ℝ) * N₀ * b₀ := by
  calc
    ∑ r ∈ Finset.range R, n r * (b₀ * η ^ r)
        = ∑ r ∈ Finset.range R, (n r * η ^ r) * b₀ :=
            Finset.sum_congr rfl fun r _ => by ring
    _ ≤ ∑ _r ∈ Finset.range R, N₀ * b₀ := by
            refine Finset.sum_le_sum fun r hr => ?_
            exact mul_le_mul_of_nonneg_right (hshrink r (Finset.mem_range.mp hr)) hb₀
    _ = (R : ℝ) * N₀ * b₀ := by
            rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring

/-- **Theorem 3c (the successive-halving bound is attained).**  If `η > 0` and the counts are
exactly `n r = N₀ / η ^ r`, then the total consumption equals `R * N₀ * b₀`. -/
theorem successive_halving_budget_tight (R : ℕ) {η : ℝ} (hη : 0 < η) (N₀ b₀ : ℝ) :
    ∑ r ∈ Finset.range R, (N₀ / η ^ r) * (b₀ * η ^ r) = (R : ℝ) * N₀ * b₀ := by
  have : ∀ r ∈ Finset.range R, (N₀ / η ^ r) * (b₀ * η ^ r) = N₀ * b₀ := by
    intro r _
    have : η ^ r ≠ 0 := (pow_pos hη r).ne'
    field_simp
  rw [Finset.sum_congr rfl this, Finset.sum_const, Finset.card_range, nsmul_eq_mul]; ring

end Formal.Stats.ComputeScaling
