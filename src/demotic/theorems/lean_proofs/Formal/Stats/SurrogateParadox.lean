import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic

/-!
# Surrogate-Paradox Correlation Geometry, Simpson Reversal Cones, and Partial-Identification Bounds

Complete Lean 4 / Mathlib formalization of:
1. `surrogate_paradox_cone`: Exact 3×3 correlation-cone inequality
   `|ρ_TY - ρ_TS ρ_SY| ≤ √((1 - ρ_TS²)(1 - ρ_SY²))` on any finite weighted probability space,
   proving the exact necessary and sufficient sign-preservation barrier `ρ_TS² + ρ_SY² > 1`,
   together with an explicit 4-point constructive witness attaining
   `ρ_TY = ρ_TS ρ_SY - √((1 - ρ_TS²)(1 - ρ_SY²)) ≤ 0` for every `(ρ_TS, ρ_SY) ∈ (0, 1)²`
   with `ρ_TS² + ρ_SY² ≤ 1`.
2. `mediation_prentice_decomp`: Exact linear mediation / Prentice decomposition
   `β_YT = β_YS_T * β_ST + β_YT_S` on centered orthogonal projections, proving sign preservation
   under the Prentice criterion (`β_YT_S = 0`) and exact sign-reversal threshold for direct effects.
3. `simpson_reversal_cone`: Exact two-stratum aggregation identity
   `Δ_agg = p δ₁ + (1 - p) δ₂ + (p - q)(b₁ - b₂)`, impossibility of Simpson reversal under
   balanced assignment (`p = q`), sharp minimum stratum-imbalance floor
   `|p - q| > min(δ₁, δ₂) / |b₁ - b₂|`, and explicit reversal attainment witness.
4. `manski_partial_id_bounds`: Exact Manski (1990) worst-case nonparametric mean and ATE
   partial-identification sandwiches with exact widths `(b - a) q` and `(b - a)(q₁ + q₀)`,
   exact sign-identifiability iff `(1 - q₁)(μ₁ - a) + (1 - q₀)(b - μ₀) > b - a`, and the
   universal combined-missingness impossibility wall `q₁ + q₀ ≥ 1 → ATE_lower ≤ 0`.
5. `confounding_bias_threshold`: Exact omitted-variable / unmeasured-confounding bias identity
   `τ_naive = τ + γ ρ_TU`, proving that explaining away an apparent positive effect `τ_naive > 0`
   requires `|γ| ≥ τ_naive` and `γ ρ_TU ≥ τ_naive`.
-/

namespace Formal.Stats.SurrogateParadox

open scoped BigOperators

/-! ## Section 1: Exact 3×3 Correlation-Cone Surrogate Paradox Barrier -/

/-- Weighted inner product `∑ w_i f_i g_i` on a finite probability space. -/
def wInner {ι : Type*} (s : Finset ι) (w f g : ι → ℝ) : ℝ :=
  ∑ i ∈ s, w i * f i * g i

/-- Exact 3×3 correlation-cone inequality, sharp surrogate-paradox barrier `ρ_TS² + ρ_SY² > 1`,
and explicit 4-point counterexample witness attaining negative `ρ_TY` whenever `ρ_TS² + ρ_SY² < 1`. -/
theorem surrogate_paradox_cone :
    -- (1) Universal correlation cone on any finite weighted probability space
    (∀ {ι : Type*} (s : Finset ι) (w T S Y : ι → ℝ),
      (∀ i ∈ s, 0 ≤ w i) →
      wInner s w T T = 1 → wInner s w S S = 1 → wInner s w Y Y = 1 →
      let ρTS := wInner s w T S
      let ρSY := wInner s w S Y
      let ρTY := wInner s w T Y
      (ρTY - ρTS * ρSY) ^ 2 ≤ (1 - ρTS ^ 2) * (1 - ρSY ^ 2) ∧
      ρTS * ρSY - √((1 - ρTS ^ 2) * (1 - ρSY ^ 2)) ≤ ρTY ∧
      ρTY ≤ ρTS * ρSY + √((1 - ρTS ^ 2) * (1 - ρSY ^ 2))) ∧
    -- (2) Sufficiency: ρ_TS > 0, ρ_SY > 0, and ρ_TS² + ρ_SY² > 1 guarantee ρ_TY > 0
    (∀ ρTS ρSY ρTY : ℝ, 0 < ρTS → ρTS ≤ 1 → 0 < ρSY → ρSY ≤ 1 →
      1 < ρTS ^ 2 + ρSY ^ 2 →
      (ρTY - ρTS * ρSY) ^ 2 ≤ (1 - ρTS ^ 2) * (1 - ρSY ^ 2) → 0 < ρTY) ∧
    -- (3) Sharp necessity via explicit 4-point uniform witness on Fin 4:
    --     for every ρ_TS, ρ_SY ∈ (0, 1) with ρ_TS² + ρ_SY² ≤ 1, there exist standardized
    --     (T, S, Y) achieving ρ_TY = ρ_TS ρ_SY - √((1 - ρ_TS²)(1 - ρ_SY²)) ≤ 0
    (∀ ρTS ρSY : ℝ, 0 < ρTS → ρTS < 1 → 0 < ρSY → ρSY < 1 → ρTS ^ 2 + ρSY ^ 2 ≤ 1 →
      ∃ T S Y : Fin 4 → ℝ,
        let w : Fin 4 → ℝ := fun _ => (1 / 4 : ℝ)
        (∑ i : Fin 4, w i * T i = 0) ∧ (∑ i : Fin 4, w i * S i = 0) ∧ (∑ i : Fin 4, w i * Y i = 0) ∧
        wInner Finset.univ w T T = 1 ∧ wInner Finset.univ w S S = 1 ∧ wInner Finset.univ w Y Y = 1 ∧
        wInner Finset.univ w T S = ρTS ∧ wInner Finset.univ w S Y = ρSY ∧
        wInner Finset.univ w T Y = ρTS * ρSY - √((1 - ρTS ^ 2) * (1 - ρSY ^ 2)) ∧
        wInner Finset.univ w T Y ≤ 0 ∧
        (ρTS ^ 2 + ρSY ^ 2 < 1 → wInner Finset.univ w T Y < 0)) := by
  refine ⟨?_, ?_, ?_⟩
  · intro ι s w T S Y hw hTT hSS hYY ρTS ρSY ρTY
    -- Residual vectors u_i = T_i - ρ_TS S_i and v_i = Y_i - ρ_SY S_i
    let u : ι → ℝ := fun i => T i - ρTS * S i
    let v : ι → ℝ := fun i => Y i - ρSY * S i
    have huu : wInner s w u u = 1 - ρTS ^ 2 := by
      unfold wInner u
      have h1 : ∑ i ∈ s, w i * (T i - ρTS * S i) * (T i - ρTS * S i) =
          (∑ i ∈ s, w i * T i * T i) - 2 * ρTS * (∑ i ∈ s, w i * T i * S i) +
            ρTS ^ 2 * (∑ i ∈ s, w i * S i * S i) := by
        calc ∑ i ∈ s, w i * (T i - ρTS * S i) * (T i - ρTS * S i)
            = ∑ i ∈ s, (w i * T i * T i - 2 * ρTS * (w i * T i * S i) +
                ρTS ^ 2 * (w i * S i * S i)) :=
                Finset.sum_congr rfl (fun i _ => by ring)
          _ = (∑ i ∈ s, w i * T i * T i) - 2 * ρTS * (∑ i ∈ s, w i * T i * S i) +
                ρTS ^ 2 * (∑ i ∈ s, w i * S i * S i) := by
                rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
                  ← Finset.mul_sum]
      change _ = 1 - ρTS ^ 2
      rw [h1]
      change wInner s w T T - 2 * ρTS * ρTS + ρTS ^ 2 * wInner s w S S = 1 - ρTS ^ 2
      rw [hTT, hSS]
      ring
    have hvv : wInner s w v v = 1 - ρSY ^ 2 := by
      unfold wInner v
      have h1 : ∑ i ∈ s, w i * (Y i - ρSY * S i) * (Y i - ρSY * S i) =
          (∑ i ∈ s, w i * Y i * Y i) - 2 * ρSY * (∑ i ∈ s, w i * S i * Y i) +
            ρSY ^ 2 * (∑ i ∈ s, w i * S i * S i) := by
        calc ∑ i ∈ s, w i * (Y i - ρSY * S i) * (Y i - ρSY * S i)
            = ∑ i ∈ s, (w i * Y i * Y i - 2 * ρSY * (w i * S i * Y i) +
                ρSY ^ 2 * (w i * S i * S i)) :=
                Finset.sum_congr rfl (fun i _ => by ring)
          _ = (∑ i ∈ s, w i * Y i * Y i) - 2 * ρSY * (∑ i ∈ s, w i * S i * Y i) +
                ρSY ^ 2 * (∑ i ∈ s, w i * S i * S i) := by
                rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
                  ← Finset.mul_sum]
      rw [h1]
      change wInner s w Y Y - 2 * ρSY * ρSY + ρSY ^ 2 * wInner s w S S = 1 - ρSY ^ 2
      rw [hYY, hSS]
      ring
    have huv : wInner s w u v = ρTY - ρTS * ρSY := by
      unfold wInner u v
      have h1 : ∑ i ∈ s, w i * (T i - ρTS * S i) * (Y i - ρSY * S i) =
          (∑ i ∈ s, w i * T i * Y i) - ρSY * (∑ i ∈ s, w i * T i * S i) -
            ρTS * (∑ i ∈ s, w i * S i * Y i) + ρTS * ρSY * (∑ i ∈ s, w i * S i * S i) := by
        calc ∑ i ∈ s, w i * (T i - ρTS * S i) * (Y i - ρSY * S i)
            = ∑ i ∈ s, (w i * T i * Y i - ρSY * (w i * T i * S i) -
                ρTS * (w i * S i * Y i) + ρTS * ρSY * (w i * S i * S i)) :=
                Finset.sum_congr rfl (fun i _ => by ring)
          _ = (∑ i ∈ s, w i * T i * Y i) - ρSY * (∑ i ∈ s, w i * T i * S i) -
                ρTS * (∑ i ∈ s, w i * S i * Y i) + ρTS * ρSY * (∑ i ∈ s, w i * S i * S i) := by
                rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, Finset.sum_sub_distrib,
                  ← Finset.mul_sum, ← Finset.mul_sum, ← Finset.mul_sum]
      rw [h1]
      change ρTY - ρSY * ρTS - ρTS * ρSY + ρTS * ρSY * wInner s w S S = ρTY - ρTS * ρSY
      rw [hSS]
      ring
    -- Weighted Cauchy-Schwarz: (wInner u v)^2 ≤ (wInner u u) * (wInner v v)
    have hcs : (wInner s w u v) ^ 2 ≤ wInner s w u u * wInner s w v v := by
      have hsum_cs := Finset.sum_mul_sq_le_sq_mul_sq s (fun i => √(w i) * u i) (fun i => √(w i) * v i)
      have hlhs : ∑ i ∈ s, (√(w i) * u i) * (√(w i) * v i) = wInner s w u v := by
        unfold wInner
        refine Finset.sum_congr rfl (fun i hi => ?_)
        have hsq := Real.mul_self_sqrt (hw i hi)
        calc (√(w i) * u i) * (√(w i) * v i) = (√(w i) * √(w i)) * u i * v i := by ring
          _ = w i * u i * v i := by rw [hsq]
      have hr1 : ∑ i ∈ s, (√(w i) * u i) ^ 2 = wInner s w u u := by
        unfold wInner
        refine Finset.sum_congr rfl (fun i hi => ?_)
        rw [mul_pow, Real.sq_sqrt (hw i hi)]; ring
      have hr2 : ∑ i ∈ s, (√(w i) * v i) ^ 2 = wInner s w v v := by
        unfold wInner
        refine Finset.sum_congr rfl (fun i hi => ?_)
        rw [mul_pow, Real.sq_sqrt (hw i hi)]; ring
      rwa [hlhs, hr1, hr2] at hsum_cs
    have hsq : (ρTY - ρTS * ρSY) ^ 2 ≤ (1 - ρTS ^ 2) * (1 - ρSY ^ 2) := by
      rwa [huv, huu, hvv] at hcs
    have huu_nn : 0 ≤ 1 - ρTS ^ 2 := by
      rw [← huu]; unfold wInner
      exact Finset.sum_nonneg (fun i hi => by
        have : w i * u i * u i = w i * (u i) ^ 2 := by ring
        rw [this]; exact mul_nonneg (hw i hi) (sq_nonneg _))
    have hvv_nn : 0 ≤ 1 - ρSY ^ 2 := by
      rw [← hvv]; unfold wInner
      exact Finset.sum_nonneg (fun i hi => by
        have : w i * v i * v i = w i * (v i) ^ 2 := by ring
        rw [this]; exact mul_nonneg (hw i hi) (sq_nonneg _))
    have hprod_nn : 0 ≤ (1 - ρTS ^ 2) * (1 - ρSY ^ 2) := mul_nonneg huu_nn hvv_nn
    have hrt_sq : (√((1 - ρTS ^ 2) * (1 - ρSY ^ 2))) ^ 2 = (1 - ρTS ^ 2) * (1 - ρSY ^ 2) :=
      Real.sq_sqrt hprod_nn
    have hrt_nn : 0 ≤ √((1 - ρTS ^ 2) * (1 - ρSY ^ 2)) := Real.sqrt_nonneg _
    refine ⟨hsq, ?_, ?_⟩
    · nlinarith [hsq, hrt_sq, hrt_nn]
    · nlinarith [hsq, hrt_sq, hrt_nn]
  · intro ρTS ρSY ρTY hTS _ hSY _ hsum hcone
    -- (ρ_TS ρ_SY)² - (1 - ρ_TS²)(1 - ρ_SY²) = ρ_TS² + ρ_SY² - 1 > 0
    have hgap : (1 - ρTS ^ 2) * (1 - ρSY ^ 2) < (ρTS * ρSY) ^ 2 := by nlinarith
    have hpos_prod : 0 < ρTS * ρSY := mul_pos hTS hSY
    nlinarith [hcone, hgap, hpos_prod]
  · intro ρTS ρSY hTS0 hTS1 hSY0 hSY1 hsum_le
    set a := √(1 - ρTS ^ 2) with ha_def
    set b := √(1 - ρSY ^ 2) with hb_def
    have ha_nn : 0 ≤ 1 - ρTS ^ 2 := by nlinarith
    have hb_nn : 0 ≤ 1 - ρSY ^ 2 := by nlinarith
    have ha_sq : a ^ 2 = 1 - ρTS ^ 2 := Real.sq_sqrt ha_nn
    have hb_sq : b ^ 2 = 1 - ρSY ^ 2 := Real.sq_sqrt hb_nn
    have hab : a * b = √((1 - ρTS ^ 2) * (1 - ρSY ^ 2)) := (Real.sqrt_mul ha_nn _).symm
    let S : Fin 4 → ℝ := ![1, 1, -1, -1]
    let Z : Fin 4 → ℝ := ![1, -1, 1, -1]
    let T : Fin 4 → ℝ := fun i => ρTS * S i + a * Z i
    let Y : Fin 4 → ℝ := fun i => ρSY * S i - b * Z i
    refine ⟨T, S, Y, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
    · simp [T, S, Z, Fin.sum_univ_four]; ring
    · simp [S, Fin.sum_univ_four]
    · simp [Y, S, Z, Fin.sum_univ_four]; ring
    · unfold wInner; simp [T, S, Z, Fin.sum_univ_four]; nlinarith [ha_sq]
    · unfold wInner; simp [S, Fin.sum_univ_four]; ring
    · unfold wInner; simp [Y, S, Z, Fin.sum_univ_four]; nlinarith [hb_sq]
    · unfold wInner; simp [T, S, Z, Fin.sum_univ_four]; ring
    · unfold wInner; simp [S, Y, Z, Fin.sum_univ_four]; ring
    · unfold wInner; simp [T, Y, S, Z, Fin.sum_univ_four]; rw [← hab]; ring
    · unfold wInner; simp [T, Y, S, Z, Fin.sum_univ_four]
      have hle : (ρTS * ρSY) ^ 2 ≤ (a * b) ^ 2 := by
        rw [mul_pow, mul_pow, ha_sq, hb_sq]; nlinarith [hsum_le]
      have hab_nn : 0 ≤ a * b := mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
      have hprod_nn : 0 ≤ ρTS * ρSY := mul_nonneg (le_of_lt hTS0) (le_of_lt hSY0)
      nlinarith
    · intro hstrict
      unfold wInner; simp [T, Y, S, Z, Fin.sum_univ_four]
      have hlt : (ρTS * ρSY) ^ 2 < (a * b) ^ 2 := by
        rw [mul_pow, mul_pow, ha_sq, hb_sq]; nlinarith [hstrict]
      have hab_nn : 0 ≤ a * b := mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
      have hprod_nn : 0 ≤ ρTS * ρSY := mul_nonneg (le_of_lt hTS0) (le_of_lt hSY0)
      nlinarith

/-! ## Section 2: Linear Mediation / Prentice Decomposition -/

/-- Exact linear mediation decomposition `β_YT = β_YS_T * β_ST + β_YT_S` on centered weighted
orthogonal projections, Prentice sign-preservation, and direct-effect reversal threshold. -/
theorem mediation_prentice_decomp {ι : Type*} (s : Finset ι) (w T S Y : ι → ℝ)
    (βYST βYTS : ℝ) (hTT : 0 < wInner s w T T)
    (horth : wInner s w (fun i => Y i - βYST * S i - βYTS * T i) T = 0) :
    let βYT := wInner s w Y T / wInner s w T T
    let βST := wInner s w S T / wInner s w T T
    -- (1) Exact total-effect mediation decomposition
    (βYT = βYST * βST + βYTS) ∧
    -- (2) Prentice criterion (zero direct effect) guarantees sign preservation
    (βYTS = 0 → 0 < βYST → 0 < βST → 0 < βYT) ∧
    -- (3) Exact direct-effect sign-reversal iff
    (βYT < 0 ↔ βYTS < -βYST * βST) := by
  intro βYT βST
  have hcov : wInner s w Y T = βYST * wInner s w S T + βYTS * wInner s w T T := by
    have hsplit : wInner s w (fun i => Y i - βYST * S i - βYTS * T i) T =
        wInner s w Y T - βYST * wInner s w S T - βYTS * wInner s w T T := by
      unfold wInner
      calc ∑ i ∈ s, w i * (Y i - βYST * S i - βYTS * T i) * T i
          = ∑ i ∈ s, (w i * Y i * T i - βYST * (w i * S i * T i) - βYTS * (w i * T i * T i)) :=
              Finset.sum_congr rfl (fun i _ => by ring)
        _ = (∑ i ∈ s, w i * Y i * T i) - βYST * (∑ i ∈ s, w i * S i * T i) -
              βYTS * (∑ i ∈ s, w i * T i * T i) := by
              rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
                ← Finset.mul_sum]
    linarith [horth, hsplit]
  have hdecomp : βYT = βYST * βST + βYTS := by
    unfold βYT βST
    rw [hcov]
    field_simp [ne_of_gt hTT]
  refine ⟨hdecomp, ?_, ?_⟩
  · intro h0 h1 h2
    rw [hdecomp, h0, add_zero]
    exact mul_pos h1 h2
  · rw [hdecomp]
    constructor <;> intro h <;> linarith

/-! ## Section 3: Exact Simpson's Paradox Reversal Cone -/

/-- Exact two-stratum aggregation identity, impossibility under balanced assignment, sharp minimum
stratum-imbalance floor `|p - q| > min(δ₁, δ₂) / |b₁ - b₂|`, and reversal attainment. -/
theorem simpson_reversal_cone (b₁ b₂ δ₁ δ₂ p q : ℝ)
    (hδ₁ : 0 < δ₁) (hδ₂ : 0 < δ₂)
    (hp0 : 0 ≤ p) (hp1 : p ≤ 1) (_hq0 : 0 ≤ q) (_hq1 : q ≤ 1) :
    let Δagg := (p * (b₁ + δ₁) + (1 - p) * (b₂ + δ₂)) - (q * b₁ + (1 - q) * b₂)
    -- (1) Exact aggregation decomposition
    (Δagg = p * δ₁ + (1 - p) * δ₂ + (p - q) * (b₁ - b₂)) ∧
    -- (2) Balanced assignment (p = q) rules out Simpson reversal with lower floor min(δ₁, δ₂)
    (p = q → min δ₁ δ₂ ≤ Δagg ∧ 0 < Δagg) ∧
    -- (3) Sharp stratum-imbalance floor: reversal Δ_agg < 0 forces |p - q| * |b₁ - b₂| > min(δ₁, δ₂)
    (Δagg < 0 → b₁ ≠ b₂ ∧ min δ₁ δ₂ / |b₁ - b₂| < |p - q|) ∧
    -- (4) Constructive reversal witness whenever b₁ - b₂ > δ₂ (at p = 0, q = 1)
    (δ₂ < b₁ - b₂ →
      (0 * (b₁ + δ₁) + (1 - 0) * (b₂ + δ₂)) - (1 * b₁ + (1 - 1) * b₂) < 0) := by
  intro Δagg
  have hdecomp : Δagg = p * δ₁ + (1 - p) * δ₂ + (p - q) * (b₁ - b₂) := by unfold Δagg; ring
  have hmix_ge : min δ₁ δ₂ ≤ p * δ₁ + (1 - p) * δ₂ := by
    have h1 : p * min δ₁ δ₂ ≤ p * δ₁ := mul_le_mul_of_nonneg_left (min_le_left _ _) hp0
    have h2 : (1 - p) * min δ₁ δ₂ ≤ (1 - p) * δ₂ :=
      mul_le_mul_of_nonneg_left (min_le_right _ _) (by linarith)
    linarith
  have hmin_pos : 0 < min δ₁ δ₂ := lt_min hδ₁ hδ₂
  refine ⟨hdecomp, ?_, ?_, ?_⟩
  · intro hpq
    rw [hdecomp, ← hpq, sub_self, zero_mul, add_zero]
    exact ⟨hmix_ge, lt_of_lt_of_le hmin_pos hmix_ge⟩
  · intro hrev
    have hneg : p * δ₁ + (1 - p) * δ₂ < -((p - q) * (b₁ - b₂)) := by linarith [hdecomp, hrev]
    have habs_lt : min δ₁ δ₂ < |p - q| * |b₁ - b₂| := by
      have h1 : -((p - q) * (b₁ - b₂)) ≤ |(p - q) * (b₁ - b₂)| := neg_le_abs _
      rw [abs_mul] at h1
      linarith
    have hne : b₁ ≠ b₂ := by
      intro heq
      rw [heq, sub_self, abs_zero, mul_zero] at habs_lt
      linarith
    have habs_pos : 0 < |b₁ - b₂| := abs_pos.mpr (sub_ne_zero.mpr hne)
    exact ⟨hne, (div_lt_iff₀ habs_pos).mpr (by linarith)⟩
  · intro hgt
    linarith

/-! ## Section 4: Exact Manski Nonparametric Partial-Identification Bounds -/

/-- Exact Manski (1990) worst-case mean and ATE partial-identification sandwiches, exact
sign-identifiability characterization, and universal 50%-combined-missingness impossibility wall. -/
theorem manski_partial_id_bounds (a b q₁ q₀ μobs₁ μobs₀ μmis₁ μmis₀ : ℝ)
    (hab : a < b)
    (hq₁0 : 0 ≤ q₁) (hq₁1 : q₁ ≤ 1) (hq₀0 : 0 ≤ q₀) (hq₀1 : q₀ ≤ 1)
    (hobs₁ : a ≤ μobs₁ ∧ μobs₁ ≤ b) (hobs₀ : a ≤ μobs₀ ∧ μobs₀ ≤ b)
    (hmis₁ : a ≤ μmis₁ ∧ μmis₁ ≤ b) (hmis₀ : a ≤ μmis₀ ∧ μmis₀ ≤ b) :
    let μ₁ := (1 - q₁) * μobs₁ + q₁ * μmis₁
    let μ₀ := (1 - q₀) * μobs₀ + q₀ * μmis₀
    let lo₁ := (1 - q₁) * μobs₁ + q₁ * a
    let hi₁ := (1 - q₁) * μobs₁ + q₁ * b
    let lo₀ := (1 - q₀) * μobs₀ + q₀ * a
    let hi₀ := (1 - q₀) * μobs₀ + q₀ * b
    -- (1) Exact sharp mean and ATE sandwiches
    (lo₁ ≤ μ₁ ∧ μ₁ ≤ hi₁ ∧ hi₁ - lo₁ = (b - a) * q₁) ∧
    (lo₁ - hi₀ ≤ μ₁ - μ₀ ∧ μ₁ - μ₀ ≤ hi₁ - lo₀ ∧ (hi₁ - lo₀) - (lo₁ - hi₀) = (b - a) * (q₁ + q₀)) ∧
    -- (2) Exact nonparametric positive-ATE sign-identifiability iff
    (0 < lo₁ - hi₀ ↔ b - a < (1 - q₁) * (μobs₁ - a) + (1 - q₀) * (b - μobs₀)) ∧
    -- (3) Universal combined-missingness impossibility wall: q₁ + q₀ ≥ 1 → lo₁ - hi₀ ≤ 0
    (1 ≤ q₁ + q₀ → lo₁ - hi₀ ≤ 0) := by
  intro μ₁ μ₀ lo₁ hi₁ lo₀ hi₀
  have h1_lo : lo₁ ≤ μ₁ := by
    unfold lo₁ μ₁; nlinarith [hq₁0, hmis₁.1]
  have h1_hi : μ₁ ≤ hi₁ := by
    unfold hi₁ μ₁; nlinarith [hq₁0, hmis₁.2]
  have h0_lo : lo₀ ≤ μ₀ := by
    unfold lo₀ μ₀; nlinarith [hq₀0, hmis₀.1]
  have h0_hi : μ₀ ≤ hi₀ := by
    unfold hi₀ μ₀; nlinarith [hq₀0, hmis₀.2]
  have hrew : lo₁ - hi₀ = (1 - q₁) * (μobs₁ - a) + (1 - q₀) * (b - μobs₀) - (b - a) := by
    unfold lo₁ hi₀; ring
  refine ⟨⟨h1_lo, h1_hi, by unfold hi₁ lo₁; ring⟩,
    ⟨by linarith, by linarith, by unfold hi₁ lo₁ hi₀ lo₀; ring⟩, ?_, ?_⟩
  · rw [hrew]; constructor <;> intro h <;> linarith
  · intro hmiss
    rw [hrew]
    have h1 : (1 - q₁) * (μobs₁ - a) ≤ (1 - q₁) * (b - a) :=
      mul_le_mul_of_nonneg_left (by linarith [hobs₁.2]) (by linarith)
    have h2 : (1 - q₀) * (b - μobs₀) ≤ (1 - q₀) * (b - a) :=
      mul_le_mul_of_nonneg_left (by linarith [hobs₀.1]) (by linarith)
    nlinarith [h1, h2, hab, hmiss]

/-! ## Section 5: Unmeasured-Confounding Sensitivity Threshold -/

/-- Exact omitted-variable bias identity `τ_naive = τ + γ ρ_TU` and minimum confounder-strength
floor required to explain away a positive observed effect. -/
theorem confounding_bias_threshold (τ γ ρTU : ℝ) (hρ : |ρTU| ≤ 1) :
    let τnaive := τ + γ * ρTU
    (τnaive - τ = γ * ρTU) ∧
    (0 < τnaive → τ ≤ 0 → τnaive ≤ γ * ρTU ∧ τnaive ≤ |γ|) := by
  intro τnaive
  refine ⟨by unfold τnaive; ring, ?_⟩
  intro hpos hle
  have h1 : τnaive ≤ γ * ρTU := by unfold τnaive; linarith
  have h2 : γ * ρTU ≤ |γ * ρTU| := le_abs_self _
  rw [abs_mul] at h2
  have h3 : |γ| * |ρTU| ≤ |γ| * 1 := mul_le_mul_of_nonneg_left hρ (abs_nonneg γ)
  exact ⟨h1, by linarith⟩

end Formal.Stats.SurrogateParadox
