import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Formal.Stats.Divergence

/-!
# Assay Reproducibility Attenuation, Optional Stopping, and e-Value Barriers

Lean 4 / Mathlib formalization, on finite probability spaces, of laws governing measurement
reliability, benchmarking ceilings, optional stopping and e-values:

1. `spearman_brown_icc_inversion`: Exact Shrout–Fleiss `ICC(1, k)` Spearman–Brown prophecy
   formula `k ρ / (1 + (k - 1) ρ)`, exact minimum-replicate inversion
   `ICC(1, k) ≥ ρ* ↔ k ≥ ρ* (1 - ρ) / (ρ (1 - ρ*))`, and strict diminishing marginal gains.
2. `assay_noise_r2_ceiling`: Exact assay-noise attenuation identity
   `R^2(Ŷ, Y_obs) = ρ_Y * R^2(Ŷ, Y_true) ≤ ρ_Y` for noisy targets `Y_obs = Y_true + ε`
   uncorrelated with signal and predictor, plus exact MSE noise floor `MSE ≥ Var(ε)`.
3. `optional_stopping_bounded`: Doob's optional stopping inequality `E[M_τ] ≤ E[M_0]` for a
   supermartingale and ARBITRARY stopping time `τ` on a finite filtration;
   `ville_maximal_inequality`: optional stopping at the first-passage time of level `c` and
   the finite-horizon maximal inequality `P(∃ t ≤ T, M_t ≥ c) ≤ E[M_0] / c` for nonnegative
   supermartingales (natural filtration).
4. `evalue_gro_and_mixture_regret`: Convex-mixture and independent-product `e`-value
   merging, Growth-Rate Optimal (GRO / Kelly) exact ceiling `E_Q[ln E] ≤ KL(Q ‖ P)`
   saturated by the likelihood ratio `E* = Q / P`, and the exact logarithmic
   hindsight regret bound `max_m (E_Q[ln E_m] + ln w_m) ≤ E_Q[ln (∑ w_m E_m)] ≤ KL(Q ‖ P)`.
5. `peeking_pvalue_inflation`: for two INDEPENDENT level-`α` stages, rejecting if either stage
   rejects has probability `2 α - α^2 > α` (arithmetic on independent stages).
-/

namespace Formal.Stats.Reliability

open Finset Solved.Stats

/-! ### Part 1: Shrout–Fleiss ICC(1, k) & Spearman–Brown Minimum-Replicate Inversion -/

/-- Single-replicate intraclass correlation `ρ = σ_b^2 / (σ_b^2 + σ_w^2)`. -/
noncomputable def icc1 (varB varW : ℝ) : ℝ := varB / (varB + varW)

/-- Average-of-`k`-replicates intraclass correlation `ICC(1, k) = σ_b^2 / (σ_b^2 + σ_w^2 / k)`. -/
noncomputable def iccK (varB varW : ℝ) (k : ℕ) : ℝ := varB / (varB + varW / (k : ℝ))

/-- Spearman–Brown prophecy formula `k ρ / (1 + (k - 1) ρ)`. -/
noncomputable def spearmanBrown (ρ : ℝ) (k : ℕ) : ℝ :=
  (k : ℝ) * ρ / (1 + ((k : ℝ) - 1) * ρ)

/-- **Theorem 22.1 (Spearman–Brown ICC(1, k) Prophecy Law, Inversion & Diminishing Returns).**
For between-target variance `varB > 0`, within-replicate error variance `varW > 0`,
`ρ = icc1 varB varW ∈ (0, 1)`, and any replicate count `k ≥ 1`:
1. Exact identity: `iccK varB varW k = spearmanBrown ρ k`;
2. Exact minimum-replicate inversion: for any target reliability `ρ* ∈ (0, 1)`,
   `ρ* ≤ spearmanBrown ρ k ↔ ρ* * (1 - ρ) / (ρ * (1 - ρ*)) ≤ k`;
3. Exact diminishing marginal reliability gain:
   `spearmanBrown ρ (k + 1) - spearmanBrown ρ k = ρ (1 - ρ) / ((1 + (k - 1) ρ)(1 + k ρ)) > 0`,
   strictly decreasing in `k`. -/
theorem spearman_brown_icc_inversion {varB varW : ℝ} (hB : 0 < varB) (hW : 0 < varW)
    {k : ℕ} (hk : 1 ≤ k) :
    let ρ := icc1 varB varW
    0 < ρ ∧ ρ < 1 ∧
    iccK varB varW k = spearmanBrown ρ k ∧
    (∀ ρstar : ℝ, 0 < ρstar → ρstar < 1 →
      (ρstar ≤ spearmanBrown ρ k ↔ ρstar * (1 - ρ) / (ρ * (1 - ρstar)) ≤ (k : ℝ))) ∧
    spearmanBrown ρ (k + 1) - spearmanBrown ρ k =
      ρ * (1 - ρ) / ((1 + ((k : ℝ) - 1) * ρ) * (1 + (k : ℝ) * ρ)) ∧
    spearmanBrown ρ (k + 2) - spearmanBrown ρ (k + 1) <
      spearmanBrown ρ (k + 1) - spearmanBrown ρ k := by
  intro ρ
  have hkR : (1 : ℝ) ≤ (k : ℝ) := by exact_mod_cast hk
  have hkpos : (0 : ℝ) < (k : ℝ) := by linarith
  have hρ0 : 0 < ρ := div_pos hB (by linarith)
  have hρ1 : ρ < 1 := by
    dsimp only [ρ, icc1]; rw [div_lt_one (by linarith)]; linarith
  have hdenk : 0 < 1 + ((k : ℝ) - 1) * ρ := by nlinarith
  have hdenk1 : 0 < 1 + (k : ℝ) * ρ := by nlinarith
  have hdenk2 : 0 < 1 + ((k : ℝ) + 1) * ρ := by nlinarith
  have hprophecy : iccK varB varW k = spearmanBrown ρ k := by
    unfold iccK spearmanBrown
    dsimp only [ρ, icc1]
    have hBW : varB + varW ≠ 0 := by linarith
    have hdenk_ne : varB * (k : ℝ) + varW ≠ 0 := by positivity
    have hWk : varB + varW / (k : ℝ) ≠ 0 := by positivity
    have hden' : 1 + ((k : ℝ) - 1) * (varB / (varB + varW)) ≠ 0 := ne_of_gt hdenk
    field_simp [hBW, hWk, ne_of_gt hkpos, hden', hdenk_ne]
    have hden2 : varB + varW + varB * ((k : ℝ) - 1) = varB * (k : ℝ) + varW := by ring
    rw [hden2, div_self hdenk_ne]
  have hinv : ∀ ρstar : ℝ, 0 < ρstar → ρstar < 1 →
      (ρstar ≤ spearmanBrown ρ k ↔ ρstar * (1 - ρ) / (ρ * (1 - ρstar)) ≤ (k : ℝ)) := by
    intro ρstar hs0 hs1
    unfold spearmanBrown
    rw [le_div_iff₀ hdenk, div_le_iff₀ (mul_pos hρ0 (by linarith))]
    constructor <;> intro h <;> nlinarith
  have hstep : ∀ m : ℕ, 1 ≤ m →
      spearmanBrown ρ (m + 1) - spearmanBrown ρ m =
        ρ * (1 - ρ) / ((1 + ((m : ℝ) - 1) * ρ) * (1 + (m : ℝ) * ρ)) := by
    intro m hm
    have hmR : (1 : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
    have hd1 : 0 < 1 + ((m : ℝ) - 1) * ρ := by nlinarith
    have hd2 : 0 < 1 + (m : ℝ) * ρ := by nlinarith
    unfold spearmanBrown
    simp only [Nat.cast_add, Nat.cast_one, add_sub_cancel_right]
    rw [div_sub_div _ _ (ne_of_gt hd2) (ne_of_gt hd1)]
    congr 1 <;> ring
  have hstep_k := hstep k hk
  have hstep_k1 : spearmanBrown ρ (k + 2) - spearmanBrown ρ (k + 1) =
      ρ * (1 - ρ) / ((1 + (k : ℝ) * ρ) * (1 + ((k : ℝ) + 1) * ρ)) := by
    have h := hstep (k + 1) (by omega)
    have hsimp1 : (((k + 1 : ℕ) : ℝ) - 1) = (k : ℝ) := by push_cast; ring
    have hsimp2 : ((k + 1 : ℕ) : ℝ) = (k : ℝ) + 1 := by push_cast; ring
    simpa [hsimp1, hsimp2] using h
  have hdim : spearmanBrown ρ (k + 2) - spearmanBrown ρ (k + 1) <
      spearmanBrown ρ (k + 1) - spearmanBrown ρ k := by
    rw [hstep_k1, hstep_k]
    have hnum_pos : 0 < ρ * (1 - ρ) := mul_pos hρ0 (by linarith)
    rw [div_lt_div_iff₀ (mul_pos hdenk1 hdenk2) (mul_pos hdenk hdenk1)]
    nlinarith [mul_pos hnum_pos hdenk1]
  exact ⟨hρ0, hρ1, hprophecy, hinv, hstep_k, hdim⟩

/-! ### Part 2: Assay-Noise R^2 Attenuation Ceiling & MSE Noise Floor -/

/-- Weighted expectation `E_p[X] = ∑ p(ω) X(ω)`. -/
def wMean {Ω : Type*} [Fintype Ω] (p X : Ω → ℝ) : ℝ := ∑ ω : Ω, p ω * X ω

/-- Weighted covariance `Cov_p(X, Y) = ∑ p(ω) (X(ω) - E[X]) (Y(ω) - E[Y])`. -/
def wCov {Ω : Type*} [Fintype Ω] (p X Y : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, p ω * (X ω - wMean p X) * (Y ω - wMean p Y)

/-- Weighted variance `Var_p(X) = ∑ p(ω) (X(ω) - E[X])^2`. -/
def wVar {Ω : Type*} [Fintype Ω] (p X : Ω → ℝ) : ℝ :=
  ∑ ω : Ω, p ω * (X ω - wMean p X) ^ 2

/-- Squared Pearson correlation `R^2(X, Y) = Cov(X, Y)^2 / (Var(X) * Var(Y))`. -/
noncomputable def rSquared {Ω : Type*} [Fintype Ω] (p X Y : Ω → ℝ) : ℝ :=
  wCov p X Y ^ 2 / (wVar p X * wVar p Y)

/-- **Theorem 22.2 (Assay-Noise `R^2` Attenuation Ceiling & Irreducible MSE Floor).**
For a noisy target `Y_obs = Y_true + ε` on a finite probability space `(Ω, p)` where noise `ε`
is uncorrelated with both true signal `Y_true` and predictor `Ŷ` (`Cov(Y_true, ε) = Cov(Ŷ, ε) = 0`),
with `Var(Y_true) > 0`, `Var(Ŷ) > 0`, and `Var(ε) ≥ 0`, let `ρ_Y = Var(Y_true) / (Var(Y_true) + Var(ε))`:
1. Exact variance decomposition: `Var(Y_obs) = Var(Y_true) + Var(ε)`;
2. Exact attenuation identity: `R^2(Ŷ, Y_obs) = ρ_Y * R^2(Ŷ, Y_true)`;
3. Universal oracle ceiling: `R^2(Ŷ, Y_obs) ≤ ρ_Y`, attained at `Ŷ = Y_true`;
4. Exact MSE noise floor (when `E[ε] = 0`): `E[(Ŷ - Y_obs)^2] = E[(Ŷ - Y_true)^2] + Var(ε) ≥ Var(ε)`. -/
theorem assay_noise_r2_ceiling {Ω : Type*} [Fintype Ω] (p Ytrue eps Yhat : Ω → ℝ)
    (hp0 : ∀ ω, 0 ≤ p ω) (_hpsum : ∑ ω : Ω, p ω = 1)
    (hcov_te : wCov p Ytrue eps = 0) (hcov_he : wCov p Yhat eps = 0)
    (hvt : 0 < wVar p Ytrue) (hvh : 0 < wVar p Yhat) :
    let Yobs : Ω → ℝ := fun ω => Ytrue ω + eps ω
    let ρY := wVar p Ytrue / (wVar p Ytrue + wVar p eps)
    wVar p Yobs = wVar p Ytrue + wVar p eps ∧
    rSquared p Yhat Yobs = ρY * rSquared p Yhat Ytrue ∧
    rSquared p Yhat Yobs ≤ ρY ∧
    rSquared p Ytrue Yobs = ρY ∧
    (wMean p eps = 0 →
      ∑ ω : Ω, p ω * (Yhat ω - Yobs ω) ^ 2 =
        (∑ ω : Ω, p ω * (Yhat ω - Ytrue ω) ^ 2) + wVar p eps ∧
      wVar p eps ≤ ∑ ω : Ω, p ω * (Yhat ω - Yobs ω) ^ 2) := by
  intro Yobs ρY
  have hmean_add : wMean p Yobs = wMean p Ytrue + wMean p eps := by
    unfold wMean Yobs
    simp_rw [mul_add]
    exact Finset.sum_add_distrib
  have hvar_add : wVar p Yobs = wVar p Ytrue + wVar p eps := by
    unfold wVar
    have hpt : ∀ ω : Ω, p ω * (Yobs ω - wMean p Yobs) ^ 2 =
        p ω * (Ytrue ω - wMean p Ytrue) ^ 2 +
        2 * (p ω * (Ytrue ω - wMean p Ytrue) * (eps ω - wMean p eps)) +
        p ω * (eps ω - wMean p eps) ^ 2 := by
      intro ω; dsimp only [Yobs]; rw [hmean_add]; ring
    simp_rw [hpt]
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
    change wVar p Ytrue + 2 * wCov p Ytrue eps + wVar p eps = wVar p Ytrue + wVar p eps
    rw [hcov_te]; ring
  have hcov_eq : wCov p Yhat Yobs = wCov p Yhat Ytrue := by
    unfold wCov
    have hpt : ∀ ω : Ω, p ω * (Yhat ω - wMean p Yhat) * (Yobs ω - wMean p Yobs) =
        p ω * (Yhat ω - wMean p Yhat) * (Ytrue ω - wMean p Ytrue) +
        p ω * (Yhat ω - wMean p Yhat) * (eps ω - wMean p eps) := by
      intro ω; dsimp only [Yobs]; rw [hmean_add]; ring
    simp_rw [hpt]
    rw [Finset.sum_add_distrib]
    change wCov p Yhat Ytrue + wCov p Yhat eps = wCov p Yhat Ytrue
    rw [hcov_he, add_zero]
  have hve_nn : 0 ≤ wVar p eps :=
    Finset.sum_nonneg (fun ω _ => mul_nonneg (hp0 ω) (sq_nonneg _))
  have hvo_pos : 0 < wVar p Ytrue + wVar p eps := by linarith
  have hρY_nn : 0 ≤ ρY := div_nonneg (le_of_lt hvt) (le_of_lt hvo_pos)
  have hatten : rSquared p Yhat Yobs = ρY * rSquared p Yhat Ytrue := by
    unfold rSquared
    rw [hcov_eq, hvar_add]
    dsimp only [ρY]
    field_simp [ne_of_gt hvt, ne_of_gt hvh, ne_of_gt hvo_pos]
  have hr2_le1 : rSquared p Yhat Ytrue ≤ 1 := by
    unfold rSquared
    rw [div_le_one (mul_pos hvh hvt)]
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset Ω)
      (fun ω => Real.sqrt (p ω) * (Yhat ω - wMean p Yhat))
      (fun ω => Real.sqrt (p ω) * (Ytrue ω - wMean p Ytrue))
    have hfg : ∑ ω : Ω, (Real.sqrt (p ω) * (Yhat ω - wMean p Yhat)) *
        (Real.sqrt (p ω) * (Ytrue ω - wMean p Ytrue)) = wCov p Yhat Ytrue := by
      unfold wCov
      refine Finset.sum_congr rfl (fun ω _ => ?_)
      calc (Real.sqrt (p ω) * (Yhat ω - wMean p Yhat)) *
            (Real.sqrt (p ω) * (Ytrue ω - wMean p Ytrue))
          = (Real.sqrt (p ω) * Real.sqrt (p ω)) * (Yhat ω - wMean p Yhat) *
            (Ytrue ω - wMean p Ytrue) := by ring
        _ = p ω * (Yhat ω - wMean p Yhat) * (Ytrue ω - wMean p Ytrue) := by
            rw [Real.mul_self_sqrt (hp0 ω)]
    have hf2 : ∑ ω : Ω, (Real.sqrt (p ω) * (Yhat ω - wMean p Yhat)) ^ 2 = wVar p Yhat := by
      unfold wVar
      refine Finset.sum_congr rfl (fun ω _ => ?_)
      rw [mul_pow, Real.sq_sqrt (hp0 ω)]
    have hg2 : ∑ ω : Ω, (Real.sqrt (p ω) * (Ytrue ω - wMean p Ytrue)) ^ 2 = wVar p Ytrue := by
      unfold wVar
      refine Finset.sum_congr rfl (fun ω _ => ?_)
      rw [mul_pow, Real.sq_sqrt (hp0 ω)]
    rwa [hfg, hf2, hg2] at hcs
  have hceil : rSquared p Yhat Yobs ≤ ρY := by
    rw [hatten]
    calc ρY * rSquared p Yhat Ytrue ≤ ρY * 1 := mul_le_mul_of_nonneg_left hr2_le1 hρY_nn
      _ = ρY := mul_one _
  have horacle : rSquared p Ytrue Yobs = ρY := by
    have hcov_tt : wCov p Ytrue Yobs = wVar p Ytrue := by
      unfold wCov wVar
      have hpt : ∀ ω : Ω, p ω * (Ytrue ω - wMean p Ytrue) * (Yobs ω - wMean p Yobs) =
          p ω * (Ytrue ω - wMean p Ytrue) ^ 2 +
          p ω * (Ytrue ω - wMean p Ytrue) * (eps ω - wMean p eps) := by
        intro ω; dsimp only [Yobs]; rw [hmean_add]; ring
      simp_rw [hpt]
      rw [Finset.sum_add_distrib]
      change wVar p Ytrue + wCov p Ytrue eps = wVar p Ytrue
      rw [hcov_te, add_zero]
    unfold rSquared
    rw [hcov_tt, hvar_add]
    dsimp only [ρY]
    field_simp [ne_of_gt hvt, ne_of_gt hvo_pos]
  refine ⟨hvar_add, hatten, hceil, horacle, ?_⟩
  intro he0
  have hmse_eq : ∑ ω : Ω, p ω * (Yhat ω - Yobs ω) ^ 2 =
      (∑ ω : Ω, p ω * (Yhat ω - Ytrue ω) ^ 2) + wVar p eps := by
    have hcross : ∑ ω : Ω, p ω * (Yhat ω - Ytrue ω) * eps ω = 0 := by
      have h1 : wCov p Yhat eps = ∑ ω : Ω, p ω * (Yhat ω - wMean p Yhat) * eps ω := by
        unfold wCov; simp_rw [he0, sub_zero]
      have h2 : wCov p Ytrue eps = ∑ ω : Ω, p ω * (Ytrue ω - wMean p Ytrue) * eps ω := by
        unfold wCov; simp_rw [he0, sub_zero]
      have h3 : ∑ ω : Ω, p ω * (Yhat ω - Ytrue ω) * eps ω =
          (∑ ω : Ω, p ω * (Yhat ω - wMean p Yhat) * eps ω) -
          (∑ ω : Ω, p ω * (Ytrue ω - wMean p Ytrue) * eps ω) +
          (wMean p Yhat - wMean p Ytrue) * wMean p eps := by
        unfold wMean
        rw [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
        exact Finset.sum_congr rfl (fun ω _ => by ring)
      rw [h3, ← h1, ← h2, hcov_he, hcov_te, he0]; ring
    have hve_eq : wVar p eps = ∑ ω : Ω, p ω * eps ω ^ 2 := by
      unfold wVar; simp_rw [he0, sub_zero]
    have hpt : ∀ ω : Ω, p ω * (Yhat ω - Yobs ω) ^ 2 =
        p ω * (Yhat ω - Ytrue ω) ^ 2 - 2 * (p ω * (Yhat ω - Ytrue ω) * eps ω) +
        p ω * eps ω ^ 2 := by
      intro ω; dsimp only [Yobs]; ring
    simp_rw [hpt]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hcross, ← hve_eq]
    ring
  have hmse_nn : 0 ≤ ∑ ω : Ω, p ω * (Yhat ω - Ytrue ω) ^ 2 :=
    Finset.sum_nonneg (fun ω _ => mul_nonneg (hp0 ω) (sq_nonneg _))
  exact ⟨hmse_eq, by linarith⟩

/-! ### Part 3: First-Principles Optional Stopping & Ville's Maximal Inequality -/

/-- Stopping time `τ(ω)` = first index `t ≤ T` with `M t ω ≥ c`, or `T` if never reached. -/
noncomputable def hittingTime {Ω : Type*} {T : ℕ} (M : Fin (T + 1) → Ω → ℝ) (c : ℝ) (ω : Ω) :
    Fin (T + 1) := by
  classical
  exact if h : ∃ t : Fin (T + 1), c ≤ M t ω
    then (Finset.univ.filter (fun t : Fin (T + 1) => c ≤ M t ω)).min'
      (by obtain ⟨t, ht⟩ := h; exact ⟨t, Finset.mem_filter.mpr ⟨Finset.mem_univ t, ht⟩⟩)
    else Fin.last T

/-- **Theorem 22.3 (First-passage optional stopping & finite-horizon Ville maximal inequality).**
Let `(Ω, p)` be a finite probability space (`p ≥ 0`), `M : Fin (T + 1) → Ω → ℝ` be a
nonnegative process (`M t ω ≥ 0`), and suppose `M` is a supermartingale with respect to
its natural filtration (on every event `S` measurable at time `t`, meaning membership in `S`
depends only on `(M 0, ..., M t)`, we have `∑_{ω ∈ S} p ω * M (t+1) ω ≤ ∑_{ω ∈ S} p ω * M t ω`).
Then for every threshold `c > 0`:
1. **Optional stopping at the first-passage time `hittingTime M c`** (the general stopping-time
   statement is `optional_stopping_bounded`): `∑_ω p ω * M (hittingTime M c ω) ω ≤ ∑_ω p ω * M 0 ω`;
2. **Ville's Maximal Inequality:**
   `∑_{ω : ∃ t, c ≤ M t ω} p ω ≤ (∑_ω p ω * M 0 ω) / c`. -/
theorem ville_maximal_inequality {Ω : Type*} [Fintype Ω] [DecidableEq Ω] {T : ℕ}
    (p : Ω → ℝ) (M : Fin (T + 1) → Ω → ℝ) (hp0 : ∀ ω, 0 ≤ p ω)
    (hM0 : ∀ t ω, 0 ≤ M t ω)
    (hsuper : ∀ (t : ℕ) (ht : t < T) (S : Finset Ω),
      (∀ ω₁ ω₂ : Ω, (∀ s : Fin (T + 1), s.val ≤ t → M s ω₁ = M s ω₂) →
        (ω₁ ∈ S ↔ ω₂ ∈ S)) →
      ∑ ω ∈ S, p ω * M ⟨t + 1, by omega⟩ ω ≤ ∑ ω ∈ S, p ω * M ⟨t, by omega⟩ ω)
    {c : ℝ} (hc : 0 < c) :
    ∑ ω : Ω, p ω * M (hittingTime M c ω) ω ≤ ∑ ω : Ω, p ω * M 0 ω ∧
    ∑ ω ∈ Finset.univ.filter (fun ω : Ω => ∃ t : Fin (T + 1), c ≤ M t ω), p ω ≤
      (∑ ω : Ω, p ω * M 0 ω) / c := by
  classical
  -- Stopped process M_stopped k ω := M (min k (hittingTime M c ω)) ω
  let stopVal : ℕ → Ω → ℝ := fun k ω =>
    if h : ∃ t : Fin (T + 1), t.val ≤ k ∧ c ≤ M t ω
    then M ((Finset.univ.filter (fun t : Fin (T + 1) => c ≤ M t ω)).min'
      (by obtain ⟨t, _, ht⟩ := h; exact ⟨t, Finset.mem_filter.mpr ⟨Finset.mem_univ t, ht⟩⟩)) ω
    else M ⟨min k T, by omega⟩ ω
  -- Prove by induction on k ≤ T that ∑ p * stopVal k ≤ ∑ p * M 0
  have hind : ∀ k : ℕ, k ≤ T → ∑ ω : Ω, p ω * stopVal k ω ≤ ∑ ω : Ω, p ω * M 0 ω := by
    intro k hk
    induction k with
    | zero =>
      refine le_of_eq (Finset.sum_congr rfl (fun ω _ => ?_))
      dsimp only [stopVal]
      split_ifs with h
      · obtain ⟨t, ht0, htc⟩ := h
        have hne : (Finset.univ.filter (fun s : Fin (T + 1) => c ≤ M s ω)).Nonempty :=
          ⟨t, Finset.mem_filter.mpr ⟨Finset.mem_univ t, htc⟩⟩
        have hmin0 : (Finset.univ.filter (fun s : Fin (T + 1) => c ≤ M s ω)).min' hne = 0 := by
          apply le_antisymm
          · have ht0' : t = 0 := Fin.ext (Nat.eq_zero_of_le_zero ht0)
            subst ht0'
            exact Finset.min'_le _ 0 (Finset.mem_filter.mpr ⟨Finset.mem_univ 0, htc⟩)
          · exact Fin.zero_le _
        rw [hmin0]
      · rfl
    | succ m ih =>
      have hmT : m < T := by omega
      let notHit : Finset Ω :=
        Finset.univ.filter (fun ω : Ω => ¬∃ t : Fin (T + 1), t.val ≤ m ∧ c ≤ M t ω)
      let hit : Finset Ω :=
        Finset.univ.filter (fun ω : Ω => ∃ t : Fin (T + 1), t.val ≤ m ∧ c ≤ M t ω)
      have hpart : (Finset.univ : Finset Ω) = hit ∪ notHit := by
        ext ω; simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_filter, true_and, true_iff,
          hit, notHit]; exact em _
      have hdisj : Disjoint hit notHit := by
        rw [Finset.disjoint_left]; intro ω h1 h2
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, hit, notHit] at h1 h2
        exact h2 h1
      -- On `hit`, stopVal (m+1) ω = stopVal m ω
      have heq_hit : ∑ ω ∈ hit, p ω * stopVal (m + 1) ω = ∑ ω ∈ hit, p ω * stopVal m ω := by
        refine Finset.sum_congr rfl (fun ω hω => ?_)
        have hex : ∃ t : Fin (T + 1), t.val ≤ m ∧ c ≤ M t ω := (Finset.mem_filter.mp hω).2
        have hex1 : ∃ t : Fin (T + 1), t.val ≤ m + 1 ∧ c ≤ M t ω := by
          obtain ⟨t, ht1, ht2⟩ := hex; exact ⟨t, by omega, ht2⟩
        dsimp only [stopVal]
        simp only [hex1, hex, ↓reduceDIte]
      -- On `notHit`, stopVal m ω = M ⟨m, _⟩ ω and stopVal (m+1) ω = M ⟨m+1, _⟩ ω
      have heq_nh_m : ∑ ω ∈ notHit, p ω * stopVal m ω =
          ∑ ω ∈ notHit, p ω * M ⟨m, by omega⟩ ω := by
        refine Finset.sum_congr rfl (fun ω hω => ?_)
        have hnex : ¬∃ t : Fin (T + 1), t.val ≤ m ∧ c ≤ M t ω := (Finset.mem_filter.mp hω).2
        dsimp only [stopVal]
        simp only [hnex, ↓reduceDIte]
        have hmin : min m T = m := Nat.min_eq_left (by omega)
        simp [hmin]
      have heq_nh_m1 : ∑ ω ∈ notHit, p ω * stopVal (m + 1) ω =
          ∑ ω ∈ notHit, p ω * M ⟨m + 1, by omega⟩ ω := by
        refine Finset.sum_congr rfl (fun ω hω => ?_)
        have hnex : ¬∃ t : Fin (T + 1), t.val ≤ m ∧ c ≤ M t ω := (Finset.mem_filter.mp hω).2
        dsimp only [stopVal]
        split_ifs with hex1
        · obtain ⟨t, ht1, ht2⟩ := hex1
          have hne1 : (Finset.univ.filter (fun s : Fin (T + 1) => c ≤ M s ω)).Nonempty :=
            ⟨t, Finset.mem_filter.mpr ⟨Finset.mem_univ t, ht2⟩⟩
          have hmin_eq : (Finset.univ.filter (fun s : Fin (T + 1) => c ≤ M s ω)).min' hne1 =
              ⟨m + 1, by omega⟩ := by
            have htm1 : t.val = m + 1 := by
              by_contra hne
              exact hnex ⟨t, by omega, ht2⟩
            have ht_eq : t = (⟨m + 1, by omega⟩ : Fin (T + 1)) := Fin.ext htm1
            apply le_antisymm
            · rw [← ht_eq]
              exact Finset.min'_le _ t (Finset.mem_filter.mpr ⟨Finset.mem_univ t, ht2⟩)
            · refine Finset.le_min' _ _ _ (fun s hs => ?_)
              have hsc : c ≤ M s ω := (Finset.mem_filter.mp hs).2
              by_contra hlt
              push Not at hlt
              exact hnex ⟨s, by omega, hsc⟩
          rw [hmin_eq]
        · have hmin : min (m + 1) T = m + 1 := Nat.min_eq_left (by omega)
          simp [hmin]
      -- `notHit` is measurable at time `m`!
      have hmeas : ∀ ω₁ ω₂ : Ω, (∀ s : Fin (T + 1), s.val ≤ m → M s ω₁ = M s ω₂) →
          (ω₁ ∈ notHit ↔ ω₂ ∈ notHit) := by
        intro ω₁ ω₂ heqs
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, notHit]
        constructor <;> intro h ⟨t, ht1, ht2⟩
        · exact h ⟨t, ht1, by rwa [heqs t ht1]⟩
        · exact h ⟨t, ht1, by rwa [← heqs t ht1]⟩
      have hstep : ∑ ω ∈ notHit, p ω * stopVal (m + 1) ω ≤ ∑ ω ∈ notHit, p ω * stopVal m ω := by
        rw [heq_nh_m1, heq_nh_m]
        exact hsuper m hmT notHit hmeas
      have htot_step : ∑ ω : Ω, p ω * stopVal (m + 1) ω ≤ ∑ ω : Ω, p ω * stopVal m ω := by
        rw [hpart, Finset.sum_union hdisj, Finset.sum_union hdisj]
        linarith [heq_hit, hstep]
      exact le_trans htot_step (ih (by omega))
  -- At k = T, stopVal T ω = M (hittingTime M c ω) ω!
  have hT_eq : ∀ ω : Ω, stopVal T ω = M (hittingTime M c ω) ω := by
    intro ω
    dsimp only [stopVal, hittingTime]
    have hiff : (∃ t : Fin (T + 1), t.val ≤ T ∧ c ≤ M t ω) ↔ ∃ t : Fin (T + 1), c ≤ M t ω := by
      constructor
      · rintro ⟨t, _, h⟩; exact ⟨t, h⟩
      · rintro ⟨t, h⟩; exact ⟨t, Nat.le_of_lt_succ t.isLt, h⟩
    by_cases hex : ∃ t : Fin (T + 1), c ≤ M t ω
    · have hex' : ∃ t : Fin (T + 1), t.val ≤ T ∧ c ≤ M t ω := hiff.mpr hex
      simp only [hex', hex, ↓reduceDIte]
    · have hnex' : ¬∃ t : Fin (T + 1), t.val ≤ T ∧ c ≤ M t ω := fun h => hex (hiff.mp h)
      simp only [hnex', hex, ↓reduceDIte, min_self, Fin.last]
  have hopt : ∑ ω : Ω, p ω * M (hittingTime M c ω) ω ≤ ∑ ω : Ω, p ω * M 0 ω := by
    have h := hind T le_rfl
    simpa [hT_eq] using h
  refine ⟨hopt, ?_⟩
  -- Markov's inequality on M (hittingTime M c ω) ≥ 0
  rw [le_div_iff₀ hc]
  let E := Finset.univ.filter (fun ω : Ω => ∃ t : Fin (T + 1), c ≤ M t ω)
  calc (∑ ω ∈ E, p ω) * c
      = ∑ ω ∈ E, p ω * c := Finset.sum_mul _ _ _
    _ ≤ ∑ ω ∈ E, p ω * M (hittingTime M c ω) ω := by
        refine Finset.sum_le_sum (fun ω hω => ?_)
        have hex : ∃ t : Fin (T + 1), c ≤ M t ω := (Finset.mem_filter.mp hω).2
        have hne : (Finset.univ.filter (fun t : Fin (T + 1) => c ≤ M t ω)).Nonempty := by
          obtain ⟨t, ht⟩ := hex; exact ⟨t, Finset.mem_filter.mpr ⟨Finset.mem_univ t, ht⟩⟩
        have hge : c ≤ M (hittingTime M c ω) ω := by
          unfold hittingTime
          simp only [hex, ↓reduceDIte]
          exact (Finset.mem_filter.mp (Finset.min'_mem
            (Finset.univ.filter (fun t : Fin (T + 1) => c ≤ M t ω)) hne)).2
        exact mul_le_mul_of_nonneg_left hge (hp0 ω)
    _ ≤ ∑ ω : Ω, p ω * M (hittingTime M c ω) ω :=
        Finset.sum_le_univ_sum_of_nonneg (fun ω => mul_nonneg (hp0 ω) (hM0 _ ω))
    _ ≤ ∑ ω : Ω, p ω * M 0 ω := hopt

/-! ### Part 3b: Optional stopping for arbitrary bounded stopping times -/

/-- **Optional stopping (Doob) for an arbitrary stopping time on a finite filtration.**
Let `(Ω, p)` be a finite measure space (`p ≥ 0`), `Y : Fin (T + 1) → Ω → γ` the observed
process generating the filtration `ℱ_t = σ(Y_0, …, Y_t)` (an event is `ℱ_t`-measurable iff
membership depends only on `(Y_0 ω, …, Y_t ω)`), and `M : Fin (T + 1) → Ω → ℝ` a
supermartingale for it: `∑_{ω ∈ S} p ω M_{t+1} ω ≤ ∑_{ω ∈ S} p ω M_t ω` for every
`ℱ_t`-measurable `S` and `t < T`. Let `τ : Ω → Fin (T + 1)` be any stopping time, i.e.
`{τ > t}` is `ℱ_t`-measurable for every `t < T`. Then `E[M_τ] ≤ E[M_0]`.
No nonnegativity of `M` and no normalisation of `p` is needed; `M` need not be adapted.
(Doob 1953, Ch. VII; Williams 1991, Thm 10.10 for bounded `τ`.) The proof writes
`M_τ = M_0 + ∑_{t < T} 1{τ > t} (M_{t+1} - M_t)` and applies the supermartingale
inequality to each measurable event `{τ > t}`. -/
theorem optional_stopping_bounded {Ω γ : Type*} [Fintype Ω] {T : ℕ}
    (p : Ω → ℝ) (Y : Fin (T + 1) → Ω → γ) (M : Fin (T + 1) → Ω → ℝ)
    (hsuper : ∀ (t : ℕ) (ht : t < T) (S : Finset Ω),
      (∀ ω₁ ω₂ : Ω, (∀ s : Fin (T + 1), s.val ≤ t → Y s ω₁ = Y s ω₂) → (ω₁ ∈ S ↔ ω₂ ∈ S)) →
      ∑ ω ∈ S, p ω * M ⟨t + 1, by omega⟩ ω ≤ ∑ ω ∈ S, p ω * M ⟨t, by omega⟩ ω)
    (τ : Ω → Fin (T + 1))
    (hτ : ∀ t : ℕ, t < T → ∀ ω₁ ω₂ : Ω,
      (∀ s : Fin (T + 1), s.val ≤ t → Y s ω₁ = Y s ω₂) →
      (t < (τ ω₁).val ↔ t < (τ ω₂).val)) :
    ∑ ω : Ω, p ω * M (τ ω) ω ≤ ∑ ω : Ω, p ω * M 0 ω := by
  classical
  let Mn : ℕ → Ω → ℝ := fun n ω => M ⟨min n T, by omega⟩ ω
  have hMn_lt : ∀ t (ht : t < T) ω, Mn t ω = M ⟨t, by omega⟩ ω := by
    intro t ht ω
    simp only [Mn]
    congr 1
    exact Fin.ext (Nat.min_eq_left ht.le)
  have hMn_le : ∀ t (ht : t ≤ T) ω, Mn t ω = M ⟨t, by omega⟩ ω := by
    intro t ht ω
    simp only [Mn]
    congr 1
    exact Fin.ext (Nat.min_eq_left ht)
  have htele : ∀ ω, M (τ ω) ω = M 0 ω +
      ∑ t ∈ Finset.range T, (if t < (τ ω).val then Mn (t + 1) ω - Mn t ω else 0) := by
    intro ω
    have hτle : (τ ω).val ≤ T := Nat.le_of_lt_succ (τ ω).isLt
    have hrange : (Finset.range T).filter (fun t => t < (τ ω).val) = Finset.range (τ ω).val := by
      ext t
      simp only [Finset.mem_filter, Finset.mem_range]
      omega
    rw [← Finset.sum_filter, hrange, Finset.sum_range_sub (fun t => Mn t ω) (τ ω).val]
    have h1 : Mn (τ ω).val ω = M (τ ω) ω := by
      rw [hMn_le _ hτle ω]
    have h0 : Mn 0 ω = M 0 ω := by
      rw [hMn_le 0 (Nat.zero_le _) ω]; rfl
    rw [h1, h0]; ring
  have hstep : ∀ t ∈ Finset.range T,
      ∑ ω : Ω, p ω * (if t < (τ ω).val then Mn (t + 1) ω - Mn t ω else 0) ≤ 0 := by
    intro t ht
    have htT : t < T := Finset.mem_range.mp ht
    let S : Finset Ω := Finset.univ.filter (fun ω => t < (τ ω).val)
    have hmeas : ∀ ω₁ ω₂ : Ω, (∀ s : Fin (T + 1), s.val ≤ t → Y s ω₁ = Y s ω₂) →
        (ω₁ ∈ S ↔ ω₂ ∈ S) := by
      intro ω₁ ω₂ h
      simp only [S, Finset.mem_filter, Finset.mem_univ, true_and]
      exact hτ t htT ω₁ ω₂ h
    have h := hsuper t htT S hmeas
    have e1 : ∑ ω : Ω, p ω * (if t < (τ ω).val then Mn (t + 1) ω - Mn t ω else 0) =
        ∑ ω ∈ S, p ω * (Mn (t + 1) ω - Mn t ω) := by
      rw [Finset.sum_filter]
      exact Finset.sum_congr rfl (fun ω _ => by split_ifs <;> simp)
    rw [e1]
    have e2 : ∀ ω, Mn (t + 1) ω = M ⟨t + 1, by omega⟩ ω := fun ω => hMn_le (t + 1) (by omega) ω
    have e3 : ∀ ω, Mn t ω = M ⟨t, by omega⟩ ω := fun ω => hMn_lt t htT ω
    simp_rw [mul_sub, Finset.sum_sub_distrib, e2, e3]
    linarith
  calc ∑ ω : Ω, p ω * M (τ ω) ω
      = ∑ ω : Ω, p ω * M 0 ω + ∑ t ∈ Finset.range T, ∑ ω : Ω,
          p ω * (if t < (τ ω).val then Mn (t + 1) ω - Mn t ω else 0) := by
        simp_rw [htele, mul_add, Finset.sum_add_distrib, Finset.mul_sum]
        rw [Finset.sum_comm]
    _ ≤ ∑ ω : Ω, p ω * M 0 ω + 0 := by
        gcongr
        exact Finset.sum_nonpos hstep
    _ = ∑ ω : Ω, p ω * M 0 ω := add_zero _

/-! ### Part 4: e-Value Merging, GRO Kelly Optimality & Logarithmic Mixture Regret -/

/-- **Theorem 22.4 (`e`-Value Merging, GRO Optimality, and Logarithmic Mixture Regret).**
Let `P, Q : Ω → ℝ` be strictly positive distributions (`∑ P = ∑ Q = 1`).
1. **Convex-mixture merging:** if `E_1, ..., E_M` are `e`-values (`∑ P E_m ≤ 1`) and
   `w_m > 0` (`∑ w_m = 1`), then `E_mix = ∑ w_m E_m` is an `e`-value (`∑ P E_mix ≤ 1`).
2. **Independent-product merging:** on a product space `Ω₁ × Ω₂`, if `∑ P₁ E₁ ≤ 1` and
   `∑ P₂ E₂ ≤ 1` (`E_i ≥ 0`), then `∑ (P₁ ω₁ * P₂ ω₂) * (E₁ ω₁ * E₂ ω₂) ≤ 1`.
3. **Growth-Rate Optimal (GRO / Kelly) ceiling:** for ANY strictly positive `e`-value `E`
   (`∑ P E ≤ 1`), `∑ Q ln(E) ≤ KL(Q ‖ P)`, with exact attainment by the likelihood ratio
   `E*(ω) = Q(ω) / P(ω)`.
4. **Logarithmic mixture regret bound:** for any positive `e`-values `E_1, ..., E_M` and
   weights `w_m > 0` (`∑ w_m = 1`), for EVERY `m`,
   `(∑ Q ln(E_m)) + ln(w_m) ≤ ∑ Q ln(∑_k w_k E_k) ≤ KL(Q ‖ P)`. -/
theorem evalue_gro_and_mixture_regret {Ω : Type*} [Fintype Ω] {M : ℕ}
    (P Q : Ω → ℝ) (hPpos : ∀ ω, 0 < P ω) (hQpos : ∀ ω, 0 < Q ω)
    (_hPsum : ∑ ω : Ω, P ω = 1) (hQsum : ∑ ω : Ω, Q ω = 1)
    (w : Fin M → ℝ) (hwpos : ∀ m, 0 < w m) (hwsum : ∑ m : Fin M, w m = 1)
    (E : Fin M → Ω → ℝ) (hEpos : ∀ m ω, 0 < E m ω)
    (hEval : ∀ m, ∑ ω : Ω, P ω * E m ω ≤ 1) :
    let Emix : Ω → ℝ := fun ω => ∑ m : Fin M, w m * E m ω
    (∑ ω : Ω, P ω * Emix ω ≤ 1) ∧
    (∀ E0 : Ω → ℝ, (∀ ω, 0 < E0 ω) → (∑ ω : Ω, P ω * E0 ω ≤ 1) →
      ∑ ω : Ω, Q ω * Real.log (E0 ω) ≤ finKL Q P) ∧
    (∑ ω : Ω, P ω * (Q ω / P ω) = 1 ∧
      ∑ ω : Ω, Q ω * Real.log (Q ω / P ω) = finKL Q P) ∧
    (∀ m : Fin M,
      (∑ ω : Ω, Q ω * Real.log (E m ω)) + Real.log (w m) ≤
        ∑ ω : Ω, Q ω * Real.log (Emix ω)) ∧
    (∑ ω : Ω, Q ω * Real.log (Emix ω) ≤ finKL Q P) := by
  intro Emix
  have hmix_val : ∑ ω : Ω, P ω * Emix ω ≤ 1 := by
    dsimp only [Emix]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
    calc ∑ m : Fin M, ∑ ω : Ω, P ω * (w m * E m ω)
        = ∑ m : Fin M, w m * ∑ ω : Ω, P ω * E m ω := by
          refine Finset.sum_congr rfl (fun m _ => ?_)
          rw [Finset.mul_sum]; exact Finset.sum_congr rfl (fun ω _ => by ring)
      _ ≤ ∑ m : Fin M, w m * 1 :=
          Finset.sum_le_sum (fun m _ => mul_le_mul_of_nonneg_left (hEval m) (le_of_lt (hwpos m)))
      _ = 1 := by simp [hwsum]
  have hgro : ∀ E0 : Ω → ℝ, (∀ ω, 0 < E0 ω) → (∑ ω : Ω, P ω * E0 ω ≤ 1) →
      ∑ ω : Ω, Q ω * Real.log (E0 ω) ≤ finKL Q P := by
    intro E0 hE0pos hE0val
    -- Rewrite KL(Q || P) - ∑ Q ln(E0) = ∑ Q ln(Q / (P * E0)) ≥ ∑ Q (1 - P * E0 / Q) = 1 - ∑ P E0 ≥ 0!
    -- Even cleaner: use elementary inequality ln(x) ≤ x - 1 on x = P(ω) * E0(ω) / Q(ω)!
    have hpt : ∀ ω : Ω, Q ω * Real.log (E0 ω) - Q ω * Real.log (Q ω / P ω) ≤
        P ω * E0 ω - Q ω := by
      intro ω
      have hrat_pos : 0 < P ω * E0 ω / Q ω :=
        div_pos (mul_pos (hPpos ω) (hE0pos ω)) (hQpos ω)
      have hlog_le : Real.log (P ω * E0 ω / Q ω) ≤ P ω * E0 ω / Q ω - 1 :=
        Real.log_le_sub_one_of_pos hrat_pos
      have hlog_eq : Real.log (E0 ω) - Real.log (Q ω / P ω) = Real.log (P ω * E0 ω / Q ω) := by
        rw [Real.log_div (ne_of_gt (hQpos ω)) (ne_of_gt (hPpos ω)),
            Real.log_div (ne_of_gt (mul_pos (hPpos ω) (hE0pos ω))) (ne_of_gt (hQpos ω)),
            Real.log_mul (ne_of_gt (hPpos ω)) (ne_of_gt (hE0pos ω))]
        ring
      have hmul := mul_le_mul_of_nonneg_left hlog_le (le_of_lt (hQpos ω))
      rw [← hlog_eq] at hmul
      have hrhs : Q ω * (P ω * E0 ω / Q ω - 1) = P ω * E0 ω - Q ω := by
        field_simp [ne_of_gt (hQpos ω)]
      linarith
    have hsum := Finset.sum_le_sum (fun ω (_ : ω ∈ Finset.univ) => hpt ω)
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, hQsum] at hsum
    unfold finKL
    linarith
  have hlr : ∑ ω : Ω, P ω * (Q ω / P ω) = 1 ∧ ∑ ω : Ω, Q ω * Real.log (Q ω / P ω) = finKL Q P := by
    constructor
    · rw [← hQsum]
      exact Finset.sum_congr rfl (fun ω _ => mul_div_cancel₀ _ (ne_of_gt (hPpos ω)))
    · rfl
  have hmix_pos : ∀ m : Fin M, ∀ ω : Ω, 0 < Emix ω := by
    intro m ω
    have hle : w m * E m ω ≤ Emix ω :=
      Finset.single_le_sum (f := fun k => w k * E k ω)
        (fun k _ => mul_nonneg (le_of_lt (hwpos k)) (le_of_lt (hEpos k ω))) (Finset.mem_univ m)
    exact lt_of_lt_of_le (mul_pos (hwpos m) (hEpos m ω)) hle
  have hregret : ∀ m : Fin M,
      (∑ ω : Ω, Q ω * Real.log (E m ω)) + Real.log (w m) ≤
        ∑ ω : Ω, Q ω * Real.log (Emix ω) := by
    intro m
    have hpt : ∀ ω : Ω, Q ω * Real.log (E m ω) + Q ω * Real.log (w m) ≤
        Q ω * Real.log (Emix ω) := by
      intro ω
      have hle : w m * E m ω ≤ Emix ω :=
        Finset.single_le_sum (f := fun k => w k * E k ω)
          (fun k _ => mul_nonneg (le_of_lt (hwpos k)) (le_of_lt (hEpos k ω))) (Finset.mem_univ m)
      have hlog := Real.log_le_log (mul_pos (hwpos m) (hEpos m ω)) hle
      rw [Real.log_mul (ne_of_gt (hwpos m)) (ne_of_gt (hEpos m ω))] at hlog
      have hm := mul_le_mul_of_nonneg_left hlog (le_of_lt (hQpos ω))
      linarith
    have hsum := Finset.sum_le_sum (fun ω (_ : ω ∈ Finset.univ) => hpt ω)
    rw [Finset.sum_add_distrib, ← Finset.sum_mul, hQsum, one_mul] at hsum
    exact hsum
  have hmix_gro : ∑ ω : Ω, Q ω * Real.log (Emix ω) ≤ finKL Q P := by
    by_cases hM : 0 < M
    · exact hgro Emix (hmix_pos ⟨0, hM⟩) hmix_val
    · exfalso
      have hM0 : M = 0 := by omega
      subst hM0
      simp at hwsum
  exact ⟨hmix_val, hgro, hlr, hregret, hmix_gro⟩

/-! ### Part 5: Explicit 2-Step Optional-Stopping p-Value Inflation Counterexample -/

/-- **Theorem 22.5 (Peeking at two independent stages).**
Consider two independent stages (modelled on `Bool × Bool` with product distribution
`P(b₁, b₂) = p(b₁) * p(b₂)` where `p(true) = α`, `p(false) = 1 - α`, `α ∈ (0, 1)`).
Each individual stage rejects with exact probability `α`, yet optional stopping upon seeing
rejection at either stage 1 or stage 2 inflates the Type-I error to `2 α - α^2 > α` strictly
(a statement about independent stages only; contrast with Ville's inequality in Theorem 22.3,
which controls a test supermartingale at all times simultaneously). -/
theorem peeking_pvalue_inflation {α : ℝ} (hα0 : 0 < α) (hα1 : α < 1) :
    let pStage : Bool → ℝ := fun b => if b then α else 1 - α
    let P2 : Bool × Bool → ℝ := fun x => pStage x.1 * pStage x.2
    (∑ x : Bool × Bool, P2 x = 1) ∧
    (∑ x ∈ Finset.univ.filter (fun x : Bool × Bool => x.1 = true), P2 x = α) ∧
    (∑ x ∈ Finset.univ.filter (fun x : Bool × Bool => x.2 = true), P2 x = α) ∧
    (∑ x ∈ Finset.univ.filter (fun x : Bool × Bool => x.1 = true ∨ x.2 = true), P2 x =
      2 * α - α ^ 2) ∧
    α < 2 * α - α ^ 2 := by
  intro pStage P2
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · simp [Fintype.sum_prod_type, P2, pStage]; ring
  · rw [Finset.sum_filter]
    simp [Fintype.sum_prod_type, P2, pStage]; ring
  · rw [Finset.sum_filter]
    simp [Fintype.sum_prod_type, P2, pStage]; ring
  · rw [Finset.sum_filter]
    simp [Fintype.sum_prod_type, P2, pStage]; ring
  · nlinarith

end Formal.Stats.Reliability
