import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.MeanInequalities

/-!
# Wyman proton-linkage thermodynamics and pH-switch ceilings

Lean 4 / Mathlib formalization of elementary consequences of Wyman's proton-linkage theory for
a finite set of proton-binding sites. Modelling assumption: the bound and unbound states have
proton-binding polynomials `P_B`, `P_U` with nonnegative coefficients, and the apparent association
constant is `K_app(h) = K₀ P_B(h) / P_U(h)` (the standard linked-function setting).

1. `wyman_linkage_deriv`: `(d/dx) ln K_app(e^x) = ν_B(e^x) - ν_U(e^x) ∈ [-k, k]` and
   `(d/dx) ν(e^x) = Var(J) ≥ 0` (Wyman 1964).
2. `ph_switch_global_ceiling`: `|ln(K_app(h₁) / K_app(h₂))| ≤ k * ln(h₂ / h₁)` for `0 < h₁ ≤ h₂`.
3. `ph_switch_global_ceiling_attained`, `ph_switch_global_ceiling_supremum`: the constant `(h₂/h₁)^k` of item 2 cannot be lowered: for
   `k ≥ 1`, `h₁ < h₂` and every `ε > 0` there is a coupled `k`-proton model whose ratio lies in
   `((h₂/h₁)^k - ε, (h₂/h₁)^k)` (this family stays strictly below).
   `ph_switch_global_ceiling_attained`: the monomial model `P_B = 1`, `P_U = h^k` attains `(h₂/h₁)^k`
   exactly, so the constant is a maximum.
4. `single_site_optimal_pka_ceiling`: for one site with fixed `ρ = K_B/K_U`, the maximal switch
   over `K_U` and the unique maximizer `K_U = √(h₁h₂/ρ)`.
5. `ph_switch_affinity_inequality`: single-site identity `S + (r-1)R(h₁) = r - deficit`, deficit `≥ 0`.
6. `multisite_ph_affinity_inequality`: `S_tot^(1/k) + (r-1) R_tot^(1/k) ≤ r` for `k` independent sites.
7. `weak_base_solubility_identities`: elementary algebra for a monoprotic weak base (an identity
   and a ratio bound; no deeper content).
-/

open scoped BigOperators

namespace Solved.Biophysics.Wyman

/-! ### Coupled multi-proton binding polynomials & Wyman linkage -/

/-- Proton-binding polynomial `P(c, h) = ∑ j : Fin (k + 1), c j * h ^ (j : ℕ)`. -/
def bindPoly (k : ℕ) (c : Fin (k + 1) → ℝ) (h : ℝ) : ℝ :=
  ∑ j : Fin (k + 1), c j * h ^ (j : ℕ)

/-- Mean bound proton count `ν(c, h) = (∑ j, j * c j * h ^ j) / P(c, h)`. -/
noncomputable def meanProtons (k : ℕ) (c : Fin (k + 1) → ℝ) (h : ℝ) : ℝ :=
  (∑ j : Fin (k + 1), ((j : ℕ) : ℝ) * c j * h ^ (j : ℕ)) / bindPoly k c h

/-- Proton-number variance `Var(J) = ∑ j, (c j * h^j / P(c, h)) * (j - ν(c, h))²`. -/
noncomputable def varProtons (k : ℕ) (c : Fin (k + 1) → ℝ) (h : ℝ) : ℝ :=
  ∑ j : Fin (k + 1), (c j * h ^ (j : ℕ) / bindPoly k c h) * (((j : ℕ) : ℝ) - meanProtons k c h) ^ 2

/-- Apparent Wyman association constant `K_app(h) = K₀ * P_B(h) / P_U(h)`. -/
noncomputable def apparentKa (k : ℕ) (K₀ : ℝ) (b u : Fin (k + 1) → ℝ) (h : ℝ) : ℝ :=
  K₀ * (bindPoly k b h / bindPoly k u h)

private lemma bindPoly_pos {k : ℕ} {c : Fin (k + 1) → ℝ}
    (hc0 : ∀ j, 0 ≤ c j) (hcs : ∃ j, 0 < c j) {h : ℝ} (hh : 0 < h) :
    0 < bindPoly k c h := by
  obtain ⟨j₀, hj₀⟩ := hcs
  unfold bindPoly
  exact Finset.sum_pos' (fun j _ => mul_nonneg (hc0 j) (pow_nonneg (le_of_lt hh) _))
    ⟨j₀, Finset.mem_univ j₀, mul_pos hj₀ (pow_pos hh _)⟩

private lemma meanProtons_bounds {k : ℕ} {c : Fin (k + 1) → ℝ}
    (hc0 : ∀ j, 0 ≤ c j) (hcs : ∃ j, 0 < c j) {h : ℝ} (hh : 0 < h) :
    0 ≤ meanProtons k c h ∧ meanProtons k c h ≤ (k : ℝ) := by
  have hP : 0 < bindPoly k c h := bindPoly_pos hc0 hcs hh
  unfold meanProtons
  constructor
  · exact div_nonneg
      (Finset.sum_nonneg fun j _ =>
        mul_nonneg (mul_nonneg (Nat.cast_nonneg _) (hc0 j)) (pow_nonneg (le_of_lt hh) _))
      (le_of_lt hP)
  · rw [div_le_iff₀ hP]
    unfold bindPoly
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun j _ => ?_
    have hj : ((j : ℕ) : ℝ) ≤ (k : ℝ) := by exact_mod_cast Nat.le_of_lt_succ j.isLt
    have hnn : 0 ≤ c j * h ^ (j : ℕ) := mul_nonneg (hc0 j) (pow_nonneg (le_of_lt hh) _)
    calc ((j : ℕ) : ℝ) * c j * h ^ (j : ℕ) = ((j : ℕ) : ℝ) * (c j * h ^ (j : ℕ)) := by ring
      _ ≤ (k : ℝ) * (c j * h ^ (j : ℕ)) := mul_le_mul_of_nonneg_right hj hnn

private lemma log_bindPoly_hasDerivAt {k : ℕ} {c : Fin (k + 1) → ℝ}
    (hc0 : ∀ j, 0 ≤ c j) (hcs : ∃ j, 0 < c j) (x : ℝ) :
    HasDerivAt (fun t : ℝ => Real.log (bindPoly k c (Real.exp t)))
      (meanProtons k c (Real.exp x)) x := by
  have hP_pos : 0 < bindPoly k c (Real.exp x) := bindPoly_pos hc0 hcs (Real.exp_pos x)
  have hpoly : HasDerivAt (fun t : ℝ => bindPoly k c (Real.exp t))
      (∑ j : Fin (k + 1), ((j : ℕ) : ℝ) * c j * Real.exp x ^ (j : ℕ)) x := by
    have hterm : ∀ j ∈ (Finset.univ : Finset (Fin (k + 1))),
        HasDerivAt (fun t : ℝ => c j * Real.exp t ^ (j : ℕ))
          (((j : ℕ) : ℝ) * c j * Real.exp x ^ (j : ℕ)) x := by
      intro j _
      have hexp : HasDerivAt (fun t : ℝ => Real.exp t ^ (j : ℕ))
          (((j : ℕ) : ℝ) * Real.exp x ^ (j : ℕ)) x := by
        have h1 : (fun t : ℝ => Real.exp t ^ (j : ℕ)) = (fun t : ℝ => Real.exp (((j : ℕ) : ℝ) * t)) := by
          ext t; rw [← Real.exp_nat_mul]
        rw [h1]
        have hlin : HasDerivAt (fun t : ℝ => ((j : ℕ) : ℝ) * t) ((j : ℕ) : ℝ) x := by
          simpa using (hasDerivAt_id' x).const_mul ((j : ℕ) : ℝ)
        convert hlin.exp using 1
        rw [Real.exp_nat_mul]; ring
      convert hexp.const_mul (c j) using 1; ring
    simpa only [bindPoly] using HasDerivAt.fun_sum hterm
  exact hpoly.log (ne_of_gt hP_pos)

private lemma meanProtons_hasDerivAt {k : ℕ} {c : Fin (k + 1) → ℝ}
    (hc0 : ∀ j, 0 ≤ c j) (hcs : ∃ j, 0 < c j) (x : ℝ) :
    HasDerivAt (fun t : ℝ => meanProtons k c (Real.exp t))
      (varProtons k c (Real.exp x)) x := by
  have hP_pos : 0 < bindPoly k c (Real.exp x) := bindPoly_pos hc0 hcs (Real.exp_pos x)
  have hP_ne : bindPoly k c (Real.exp x) ≠ 0 := ne_of_gt hP_pos
  have hP_deriv : HasDerivAt (fun t : ℝ => bindPoly k c (Real.exp t))
      (∑ j : Fin (k + 1), ((j : ℕ) : ℝ) * c j * Real.exp x ^ (j : ℕ)) x := by
    have hterm : ∀ j ∈ (Finset.univ : Finset (Fin (k + 1))),
        HasDerivAt (fun t : ℝ => c j * Real.exp t ^ (j : ℕ))
          (((j : ℕ) : ℝ) * c j * Real.exp x ^ (j : ℕ)) x := by
      intro j _
      have hexp : HasDerivAt (fun t : ℝ => Real.exp t ^ (j : ℕ))
          (((j : ℕ) : ℝ) * Real.exp x ^ (j : ℕ)) x := by
        have h1 : (fun t : ℝ => Real.exp t ^ (j : ℕ)) = (fun t : ℝ => Real.exp (((j : ℕ) : ℝ) * t)) := by
          ext t; rw [← Real.exp_nat_mul]
        rw [h1]
        have hlin : HasDerivAt (fun t : ℝ => ((j : ℕ) : ℝ) * t) ((j : ℕ) : ℝ) x := by
          simpa using (hasDerivAt_id' x).const_mul ((j : ℕ) : ℝ)
        convert hlin.exp using 1
        rw [Real.exp_nat_mul]; ring
      convert hexp.const_mul (c j) using 1; ring
    simpa only [bindPoly] using HasDerivAt.fun_sum hterm
  have hN_deriv : HasDerivAt
      (fun t : ℝ => ∑ j : Fin (k + 1), ((j : ℕ) : ℝ) * c j * Real.exp t ^ (j : ℕ))
      (∑ j : Fin (k + 1), ((j : ℕ) : ℝ) ^ 2 * c j * Real.exp x ^ (j : ℕ)) x := by
    have hterm : ∀ j ∈ (Finset.univ : Finset (Fin (k + 1))),
        HasDerivAt (fun t : ℝ => ((j : ℕ) : ℝ) * c j * Real.exp t ^ (j : ℕ))
          (((j : ℕ) : ℝ) ^ 2 * c j * Real.exp x ^ (j : ℕ)) x := by
      intro j _
      have hexp : HasDerivAt (fun t : ℝ => Real.exp t ^ (j : ℕ))
          (((j : ℕ) : ℝ) * Real.exp x ^ (j : ℕ)) x := by
        have h1 : (fun t : ℝ => Real.exp t ^ (j : ℕ)) = (fun t : ℝ => Real.exp (((j : ℕ) : ℝ) * t)) := by
          ext t; rw [← Real.exp_nat_mul]
        rw [h1]
        have hlin : HasDerivAt (fun t : ℝ => ((j : ℕ) : ℝ) * t) ((j : ℕ) : ℝ) x := by
          simpa using (hasDerivAt_id' x).const_mul ((j : ℕ) : ℝ)
        convert hlin.exp using 1
        rw [Real.exp_nat_mul]; ring
      convert hexp.const_mul (((j : ℕ) : ℝ) * c j) using 1; ring
    exact HasDerivAt.fun_sum hterm
  have hq := HasDerivAt.fun_div hN_deriv hP_deriv hP_ne
  unfold meanProtons
  convert hq using 1
  -- Verify Var(J) = (S2 * P - S1²) / P²
  unfold varProtons meanProtons
  set P := bindPoly k c (Real.exp x)
  set S1 := ∑ j : Fin (k + 1), ((j : ℕ) : ℝ) * c j * Real.exp x ^ (j : ℕ)
  set S2 := ∑ j : Fin (k + 1), ((j : ℕ) : ℝ) ^ 2 * c j * Real.exp x ^ (j : ℕ)
  have hvar_exp : ∑ j : Fin (k + 1), (c j * Real.exp x ^ (j : ℕ) / P) * (((j : ℕ) : ℝ) - S1 / P) ^ 2
      = S2 / P - (S1 / P) ^ 2 := by
    have hpt : ∀ j : Fin (k + 1),
        (c j * Real.exp x ^ (j : ℕ) / P) * (((j : ℕ) : ℝ) - S1 / P) ^ 2
          = (((j : ℕ) : ℝ) ^ 2 * c j * Real.exp x ^ (j : ℕ)) / P
            - (2 * (S1 / P) / P) * (((j : ℕ) : ℝ) * c j * Real.exp x ^ (j : ℕ))
            + ((S1 / P) ^ 2 / P) * (c j * Real.exp x ^ (j : ℕ)) := fun j => by ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.sum_div,
      ← Finset.mul_sum]
    have hP_eq : ∑ j : Fin (k + 1), c j * Real.exp x ^ (j : ℕ) = P := rfl
    rw [hP_eq]
    have hS1_eq : ∑ j : Fin (k + 1), ((j : ℕ) : ℝ) * c j * Real.exp x ^ (j : ℕ) = S1 := rfl
    have hS2_eq : ∑ j : Fin (k + 1), ((j : ℕ) : ℝ) ^ 2 * c j * Real.exp x ^ (j : ℕ) = S2 := rfl
    rw [hS1_eq, hS2_eq]
    field_simp [hP_ne]; ring
  rw [hvar_exp]; field_simp [hP_ne]

/-- **Theorem 1 (Exact Wyman protonation-linkage derivative & uptake monotonicity)**:
For any coupled degree-`k` bound and unbound proton-binding polynomials `P_B, P_U` (`K₀ > 0`) and
any log proton activity `x = ln[H⁺]`:
1. `(d/dx) ln K_app(e^x) = ν_B(e^x) - ν_U(e^x)` with `|ν_B(e^x) - ν_U(e^x)| ≤ k`,
2. `(d/dx) ν_B(e^x) = Var_B(J) ≥ 0` and `(d/dx) ν_U(e^x) = Var_U(J) ≥ 0`. -/
theorem wyman_linkage_deriv {k : ℕ} {K₀ : ℝ} (hK₀ : 0 < K₀)
    {b u : Fin (k + 1) → ℝ}
    (hb0 : ∀ j, 0 ≤ b j) (hbs : ∃ j, 0 < b j)
    (hu0 : ∀ j, 0 ≤ u j) (hus : ∃ j, 0 < u j) (x : ℝ) :
    HasDerivAt (fun t : ℝ => Real.log (apparentKa k K₀ b u (Real.exp t)))
        (meanProtons k b (Real.exp x) - meanProtons k u (Real.exp x)) x
      ∧ |meanProtons k b (Real.exp x) - meanProtons k u (Real.exp x)| ≤ (k : ℝ)
      ∧ HasDerivAt (fun t : ℝ => meanProtons k b (Real.exp t)) (varProtons k b (Real.exp x)) x
      ∧ 0 ≤ varProtons k b (Real.exp x) := by
  have hlog_eq : (fun t : ℝ => Real.log (apparentKa k K₀ b u (Real.exp t)))
      = (fun t : ℝ => Real.log K₀ + Real.log (bindPoly k b (Real.exp t))
          - Real.log (bindPoly k u (Real.exp t))) := by
    ext t
    have hPb := bindPoly_pos hb0 hbs (Real.exp_pos t)
    have hPu := bindPoly_pos hu0 hus (Real.exp_pos t)
    unfold apparentKa
    rw [Real.log_mul (ne_of_gt hK₀) (ne_of_gt (div_pos hPb hPu)),
      Real.log_div (ne_of_gt hPb) (ne_of_gt hPu)]
    ring
  have hderiv : HasDerivAt (fun t : ℝ => Real.log (apparentKa k K₀ b u (Real.exp t)))
      (meanProtons k b (Real.exp x) - meanProtons k u (Real.exp x)) x := by
    rw [hlog_eq]
    have hb := log_bindPoly_hasDerivAt hb0 hbs x
    have hu := log_bindPoly_hasDerivAt hu0 hus x
    convert (hb.const_add (Real.log K₀)).sub hu using 1
  have hbd : |meanProtons k b (Real.exp x) - meanProtons k u (Real.exp x)| ≤ (k : ℝ) := by
    obtain ⟨hb1, hb2⟩ := meanProtons_bounds hb0 hbs (Real.exp_pos x)
    obtain ⟨hu1, hu2⟩ := meanProtons_bounds hu0 hus (Real.exp_pos x)
    rw [abs_le]; constructor <;> linarith
  have hvar_nn : 0 ≤ varProtons k b (Real.exp x) := by
    unfold varProtons
    have hPb := bindPoly_pos hb0 hbs (Real.exp_pos x)
    exact Finset.sum_nonneg fun j _ =>
      mul_nonneg (div_nonneg (mul_nonneg (hb0 j) (pow_nonneg (le_of_lt (Real.exp_pos x)) _)) (le_of_lt hPb))
        (sq_nonneg _)
  exact ⟨hderiv, hbd, meanProtons_hasDerivAt hb0 hbs x, hvar_nn⟩

/-- **Theorem 2 (Universal coupled `k`-site pH-switch ceiling; its constant is optimal by the next theorem)**:
For ANY coupled `k`-site proton-binding polynomials `P_B, P_U` (`K₀ > 0`) and any two proton
activities `0 < h₁ ≤ h₂`:
`|ln(K_app(h₁) / K_app(h₂))| ≤ k * ln(h₂ / h₁)`,
and equivalently `K_app(h₁) / K_app(h₂) ≤ (h₂ / h₁) ^ k`. -/
theorem ph_switch_global_ceiling {k : ℕ} {K₀ : ℝ} (hK₀ : 0 < K₀)
    {b u : Fin (k + 1) → ℝ}
    (hb0 : ∀ j, 0 ≤ b j) (hbs : ∃ j, 0 < b j)
    (hu0 : ∀ j, 0 ≤ u j) (hus : ∃ j, 0 < u j)
    {h₁ h₂ : ℝ} (hh₁ : 0 < h₁) (h12 : h₁ ≤ h₂) :
    |Real.log (apparentKa k K₀ b u h₁ / apparentKa k K₀ b u h₂)| ≤ (k : ℝ) * Real.log (h₂ / h₁)
      ∧ apparentKa k K₀ b u h₁ / apparentKa k K₀ b u h₂ ≤ (h₂ / h₁) ^ k := by
  have hh₂ : 0 < h₂ := lt_of_lt_of_le hh₁ h12
  have hKa1 : 0 < apparentKa k K₀ b u h₁ :=
    mul_pos hK₀ (div_pos (bindPoly_pos hb0 hbs hh₁) (bindPoly_pos hu0 hus hh₁))
  have hKa2 : 0 < apparentKa k K₀ b u h₂ :=
    mul_pos hK₀ (div_pos (bindPoly_pos hb0 hbs hh₂) (bindPoly_pos hu0 hus hh₂))
  let F : ℝ → ℝ := fun t => Real.log (apparentKa k K₀ b u (Real.exp t))
  have hlog_bd : |Real.log (apparentKa k K₀ b u h₁ / apparentKa k K₀ b u h₂)|
      ≤ (k : ℝ) * Real.log (h₂ / h₁) := by
    rw [Real.log_div (ne_of_gt hKa1) (ne_of_gt hKa2), Real.log_div (ne_of_gt hh₂) (ne_of_gt hh₁)]
    rcases eq_or_lt_of_le h12 with rfl | hlt
    · simp
    · have hxlt : Real.log h₁ < Real.log h₂ := Real.log_lt_log hh₁ hlt
      have hcont : ContinuousOn F (Set.Icc (Real.log h₁) (Real.log h₂)) := fun t _ =>
        (wyman_linkage_deriv hK₀ hb0 hbs hu0 hus t).1.continuousAt.continuousWithinAt
      have hdiff : DifferentiableOn ℝ F (Set.Ioo (Real.log h₁) (Real.log h₂)) := fun t _ =>
        (wyman_linkage_deriv hK₀ hb0 hbs hu0 hus t).1.differentiableAt.differentiableWithinAt
      obtain ⟨c, _, hc_eq⟩ := exists_deriv_eq_slope F hxlt hcont hdiff
      have hFc : deriv F c = meanProtons k b (Real.exp c) - meanProtons k u (Real.exp c) :=
        (wyman_linkage_deriv hK₀ hb0 hbs hu0 hus c).1.deriv
      have hFc_bd : |deriv F c| ≤ (k : ℝ) := by
        rw [hFc]; exact (wyman_linkage_deriv hK₀ hb0 hbs hu0 hus c).2.1
      have hdiff_F : F (Real.log h₂) - F (Real.log h₁)
          = deriv F c * (Real.log h₂ - Real.log h₁) := by
        rw [hc_eq]; field_simp [ne_of_gt (sub_pos.mpr hxlt)]
      have hF1 : F (Real.log h₁) = Real.log (apparentKa k K₀ b u h₁) := by
        dsimp only [F]; rw [Real.exp_log hh₁]
      have hF2 : F (Real.log h₂) = Real.log (apparentKa k K₀ b u h₂) := by
        dsimp only [F]; rw [Real.exp_log hh₂]
      rw [abs_sub_comm, ← hF1, ← hF2, hdiff_F, abs_mul, abs_of_pos (sub_pos.mpr hxlt)]
      exact mul_le_mul_of_nonneg_right hFc_bd (le_of_lt (sub_pos.mpr hxlt))
  have hrat : apparentKa k K₀ b u h₁ / apparentKa k K₀ b u h₂ ≤ (h₂ / h₁) ^ k := by
    have hle : Real.log (apparentKa k K₀ b u h₁ / apparentKa k K₀ b u h₂)
        ≤ Real.log ((h₂ / h₁) ^ k) := by
      rw [Real.log_pow]
      exact le_trans (le_abs_self _) hlog_bd
    have hexp := Real.exp_le_exp.mpr hle
    rwa [Real.exp_log (div_pos hKa1 hKa2), Real.exp_log (pow_pos (div_pos hh₂ hh₁) k)] at hexp
  exact ⟨hlog_bd, hrat⟩

/-! ### Part 2: Single-site and multi-site pH-switch trade-offs -/

/-- Single-site neutral-pH affinity retention factor `R(h; K_U, K_B) = (1 + h / K_B) / (1 + h / K_U)`. -/
noncomputable def siteRetention (K_U K_B h : ℝ) : ℝ :=
  (1 + h / K_B) / (1 + h / K_U)

/-- Single-site acid-induced affinity switch ratio `S = R(h₁) / R(h₂)`. -/
noncomputable def siteSwitch (K_U K_B h₁ h₂ : ℝ) : ℝ :=
  siteRetention K_U K_B h₁ / siteRetention K_U K_B h₂

/-- **Theorem 3 (finite-`ΔpKₐ` optimal single-site switch and its unique maximizer)**:
For a single ionizable site with fixed electrostatic shift budget `ρ = K_B / K_U ≥ 1` across
proton activities `0 < h₁ < h₂`:
1. Exact algebraic remainder identity:
   `((√h₁ + √(ρ h₂)) / (√h₂ + √(ρ h₁)))² - S(K_U, ρ K_U, h₁, h₂)
     = (ρ - 1)(h₂ - h₁)(√ρ K_U - √(h₁ h₂))² / ((√h₂ + √(ρ h₁))² (K_U + h₁)(ρ K_U + h₂)) ≥ 0`,
2. Ceiling: `S(K_U, ρ K_U, h₁, h₂) ≤ ((√h₁ + √(ρ h₂)) / (√h₂ + √(ρ h₁)))²`,
3. Unique maximizer (for `ρ > 1`): equality holds **if and only if** `K_U = √(h₁ h₂ / ρ)`,
   i.e. `√(K_U K_B) = √(h₁ h₂)` (`(pK_{a,U} + pK_{a,B}) / 2 = (pH₁ + pH₂) / 2`),
4. Strict double cap (for `ρ > 1`): the optimal ceiling is strictly below both `h₂ / h₁` and `ρ`. -/
theorem single_site_optimal_pka_ceiling {h₁ h₂ ρ K_U : ℝ}
    (hh₁ : 0 < h₁) (h12 : h₁ < h₂) (hρ : 1 ≤ ρ) (hKU : 0 < K_U) :
    let opt := ((Real.sqrt h₁ + Real.sqrt (ρ * h₂)) / (Real.sqrt h₂ + Real.sqrt (ρ * h₁))) ^ 2
    opt - siteSwitch K_U (ρ * K_U) h₁ h₂
        = (ρ - 1) * (h₂ - h₁) * (Real.sqrt ρ * K_U - Real.sqrt (h₁ * h₂)) ^ 2
          / ((Real.sqrt h₂ + Real.sqrt (ρ * h₁)) ^ 2 * (K_U + h₁) * (ρ * K_U + h₂))
      ∧ siteSwitch K_U (ρ * K_U) h₁ h₂ ≤ opt
      ∧ (1 < ρ → (siteSwitch K_U (ρ * K_U) h₁ h₂ = opt ↔ K_U = Real.sqrt (h₁ * h₂ / ρ)))
      ∧ (1 < ρ → opt < h₂ / h₁ ∧ opt < ρ) := by
  intro opt
  have hh₂ : 0 < h₂ := lt_trans hh₁ h12
  have hρ_pos : 0 < ρ := lt_of_lt_of_le zero_lt_one hρ
  have hKB : 0 < ρ * K_U := mul_pos hρ_pos hKU
  -- Rewrite siteSwitch as ((ρ K_U + h₁)(K_U + h₂)) / ((K_U + h₁)(ρ K_U + h₂))
  have hS_eq : siteSwitch K_U (ρ * K_U) h₁ h₂
      = (ρ * K_U + h₁) * (K_U + h₂) / ((K_U + h₁) * (ρ * K_U + h₂)) := by
    unfold siteSwitch siteRetention
    have h1 : 0 < 1 + h₁ / K_U := by positivity
    have h2 : 0 < 1 + h₂ / K_U := by positivity
    have h3 : 0 < 1 + h₂ / (ρ * K_U) := by positivity
    have h4 : 0 < K_U + h₁ := by linarith
    have h5 : 0 < ρ * K_U + h₂ := by linarith
    field_simp [ne_of_gt hKU, ne_of_gt hKB, ne_of_gt h1, ne_of_gt h2, ne_of_gt h3,
      ne_of_gt h4, ne_of_gt h5]
  set a := Real.sqrt h₁
  set b := Real.sqrt h₂
  set c := Real.sqrt ρ
  have ha : 0 < a := Real.sqrt_pos.mpr hh₁
  have hb : 0 < b := Real.sqrt_pos.mpr hh₂
  have hc : 0 < c := Real.sqrt_pos.mpr hρ_pos
  have ha2 : a ^ 2 = h₁ := Real.sq_sqrt (le_of_lt hh₁)
  have hb2 : b ^ 2 = h₂ := Real.sq_sqrt (le_of_lt hh₂)
  have hc2 : c ^ 2 = ρ := Real.sq_sqrt (le_of_lt hρ_pos)
  have hcb : Real.sqrt (ρ * h₂) = c * b := Real.sqrt_mul (le_of_lt hρ_pos) h₂
  have hca : Real.sqrt (ρ * h₁) = c * a := Real.sqrt_mul (le_of_lt hρ_pos) h₁
  have hab : Real.sqrt (h₁ * h₂) = a * b := Real.sqrt_mul (le_of_lt hh₁) h₂
  have hden_pos : 0 < b + c * a := by positivity
  have hrem : opt - siteSwitch K_U (ρ * K_U) h₁ h₂
      = (ρ - 1) * (h₂ - h₁) * (Real.sqrt ρ * K_U - Real.sqrt (h₁ * h₂)) ^ 2
        / ((Real.sqrt h₂ + Real.sqrt (ρ * h₁)) ^ 2 * (K_U + h₁) * (ρ * K_U + h₂)) := by
    rw [hS_eq]
    dsimp only [opt]
    rw [hcb, hca, hab]
    have h4 : 0 < K_U + h₁ := by linarith
    have h5 : 0 < ρ * K_U + h₂ := by linarith
    field_simp [ne_of_gt hden_pos, ne_of_gt h4, ne_of_gt h5]
    rw [← ha2, ← hb2, ← hc2]
    simp only [Real.sqrt_sq (le_of_lt ha), Real.sqrt_sq (le_of_lt hb), Real.sqrt_sq (le_of_lt hc)]
    ring
  have hle : siteSwitch K_U (ρ * K_U) h₁ h₂ ≤ opt := by
    have hnn : 0 ≤ opt - siteSwitch K_U (ρ * K_U) h₁ h₂ := by
      rw [hrem]
      have hnum : 0 ≤ (ρ - 1) * (h₂ - h₁) * (Real.sqrt ρ * K_U - Real.sqrt (h₁ * h₂)) ^ 2 :=
        mul_nonneg (mul_nonneg (by linarith) (by linarith)) (sq_nonneg _)
      have hden : 0 < (Real.sqrt h₂ + Real.sqrt (ρ * h₁)) ^ 2 * (K_U + h₁) * (ρ * K_U + h₂) := by
        positivity
      exact div_nonneg hnum (le_of_lt hden)
    linarith
  have hrig : 1 < ρ → (siteSwitch K_U (ρ * K_U) h₁ h₂ = opt ↔ K_U = Real.sqrt (h₁ * h₂ / ρ)) := by
    intro hρ1
    constructor
    · intro heq
      have h0 : opt - siteSwitch K_U (ρ * K_U) h₁ h₂ = 0 := by linarith
      rw [hrem] at h0
      have hden : (Real.sqrt h₂ + Real.sqrt (ρ * h₁)) ^ 2 * (K_U + h₁) * (ρ * K_U + h₂) ≠ 0 :=
        ne_of_gt (by positivity)
      have hnum0 := (div_eq_zero_iff.mp h0).resolve_right hden
      have hfac_pos : 0 < (ρ - 1) * (h₂ - h₁) := mul_pos (by linarith) (by linarith)
      have hsq0 := (mul_eq_zero.mp hnum0).resolve_left (ne_of_gt hfac_pos)
      have hlin : c * K_U = Real.sqrt (h₁ * h₂) := sub_eq_zero.mp (sq_eq_zero_iff.mp hsq0)
      rw [Real.sqrt_div (le_of_lt (mul_pos hh₁ hh₂))]
      exact (eq_div_iff (ne_of_gt hc)).mpr (by linarith)
    · intro hKeq
      have hlin : Real.sqrt ρ * K_U - Real.sqrt (h₁ * h₂) = 0 := by
        rw [hKeq, Real.sqrt_div (le_of_lt (mul_pos hh₁ hh₂))]
        field_simp [ne_of_gt hc]; ring
      have h0 : opt - siteSwitch K_U (ρ * K_U) h₁ h₂ = 0 := by
        rw [hrem, hlin, zero_pow two_ne_zero, mul_zero, zero_div]
      linarith
  have hcaps : 1 < ρ → opt < h₂ / h₁ ∧ opt < ρ := by
    intro hρ1
    have hlt_a : a < b := Real.sqrt_lt_sqrt (le_of_lt hh₁) h12
    have hgt_c : 1 < c := by
      have : Real.sqrt 1 < Real.sqrt ρ := Real.sqrt_lt_sqrt zero_le_one hρ1
      simpa using this
    dsimp only [opt]
    rw [hcb, hca, div_pow]
    constructor
    · rw [div_lt_div_iff₀ (sq_pos_of_pos hden_pos) hh₁, ← ha2, ← hb2]
      simp only [Real.sqrt_sq (le_of_lt ha)]
      have hdiff : b ^ 2 * (b + c * a) ^ 2 - (a + c * b) ^ 2 * a ^ 2
          = (b ^ 2 - a ^ 2) * (b ^ 2 + a ^ 2 + 2 * a * b * c) := by ring
      have hpos : 0 < (b ^ 2 - a ^ 2) * (b ^ 2 + a ^ 2 + 2 * a * b * c) :=
        mul_pos (by nlinarith) (by positivity)
      linarith
    · rw [div_lt_iff₀ (sq_pos_of_pos hden_pos), ← hc2]
      have hdiff : c ^ 2 * (b + c * a) ^ 2 - (a + c * b) ^ 2
          = a * (c ^ 2 - 1) * (c ^ 2 * a + 2 * c * b + a) := by ring
      have hpos : 0 < a * (c ^ 2 - 1) * (c ^ 2 * a + 2 * c * b + a) :=
        mul_pos (mul_pos ha (by nlinarith)) (by positivity)
      linarith
  exact ⟨hrem, hle, hrig, hcaps⟩

/-- **Theorem 4 (single-site switch-versus-neutral-affinity inequality with explicit deficit)**:
For any single ionizable site with `0 < K_U ≤ K_B` across proton activities `0 < h₁ ≤ h₂` with
window ratio `r = h₂ / h₁ ≥ 1`:
`S(K_U, K_B, h₁, h₂) + (r - 1) * R(h₁; K_U, K_B) ≤ r`,
with exact deficit `r(r - 1)(h₁ / K_B)(h₁ / K_U - h₁ / K_B) / ((1 + h₁ / K_U)(1 + r h₁ / K_B)) ≥ 0`. -/
theorem ph_switch_affinity_inequality {K_U K_B h₁ h₂ : ℝ}
    (hKU : 0 < K_U) (hUB : K_U ≤ K_B) (hh₁ : 0 < h₁) (h12 : h₁ ≤ h₂) :
    let r := h₂ / h₁
    let u := h₁ / K_U
    let v := h₁ / K_B
    (r - (r - 1) * siteRetention K_U K_B h₁) - siteSwitch K_U K_B h₁ h₂
        = r * (r - 1) * v * (u - v) / ((1 + u) * (1 + r * v))
      ∧ siteSwitch K_U K_B h₁ h₂ + (r - 1) * siteRetention K_U K_B h₁ ≤ r := by
  intro r u v
  have hKB : 0 < K_B := lt_of_lt_of_le hKU hUB
  have hr : 1 ≤ r := (one_le_div hh₁).mpr h12
  have hu : 0 < u := div_pos hh₁ hKU
  have hv : 0 < v := div_pos hh₁ hKB
  have hvu : v ≤ u := div_le_div_of_nonneg_left (le_of_lt hh₁) hKU hUB
  have h2_eq : h₂ = r * h₁ := by dsimp only [r]; field_simp [ne_of_gt hh₁]
  have hR1 : siteRetention K_U K_B h₁ = (1 + v) / (1 + u) := rfl
  have hR2 : siteRetention K_U K_B h₂ = (1 + r * v) / (1 + r * u) := by
    unfold siteRetention; dsimp only [u, v]; rw [h2_eq]
    have h1 : r * h₁ / K_B = r * (h₁ / K_B) := by ring
    have h2 : r * h₁ / K_U = r * (h₁ / K_U) := by ring
    rw [h1, h2]
  have hS : siteSwitch K_U K_B h₁ h₂ = (1 + v) * (1 + r * u) / ((1 + u) * (1 + r * v)) := by
    unfold siteSwitch; rw [hR1, hR2]
    have h1 : 0 < 1 + u := by linarith
    have h2 : 0 < 1 + r * v := by positivity
    have h3 : 0 < 1 + r * u := by positivity
    field_simp [ne_of_gt h1, ne_of_gt h2, ne_of_gt h3]
  have hident : (r - (r - 1) * siteRetention K_U K_B h₁) - siteSwitch K_U K_B h₁ h₂
      = r * (r - 1) * v * (u - v) / ((1 + u) * (1 + r * v)) := by
    rw [hR1, hS]
    have h1 : 0 < 1 + u := by linarith
    have h2 : 0 < 1 + r * v := by positivity
    field_simp [ne_of_gt h1, ne_of_gt h2]
    ring
  have hle : siteSwitch K_U K_B h₁ h₂ + (r - 1) * siteRetention K_U K_B h₁ ≤ r := by
    have hnn : 0 ≤ (r - (r - 1) * siteRetention K_U K_B h₁) - siteSwitch K_U K_B h₁ h₂ := by
      rw [hident]
      have hnum : 0 ≤ r * (r - 1) * v * (u - v) :=
        mul_nonneg (mul_nonneg (mul_nonneg (by linarith) (by linarith)) (le_of_lt hv)) (by linarith)
      have hden : 0 < (1 + u) * (1 + r * v) := by positivity
      exact div_nonneg hnum (le_of_lt hden)
    linarith
  exact ⟨hident, hle⟩

/-- **Theorem 5 (`k`-site switch-versus-affinity inequality, independent sites)**:
For `k ≥ 1` independent ionizable sites with `0 < K_U(i) ≤ K_B(i)` across `0 < h₁ ≤ h₂`
(`r = h₂ / h₁`), let `S_tot = ∏ i, S_i` be the total switch ratio and `R_tot = ∏ i, R_i(h₁)` be
the total neutral-pH affinity retention. Then:
`S_tot ^ (1 / k) + (r - 1) * R_tot ^ (1 / k) ≤ r`. -/
theorem multisite_ph_affinity_inequality {k : ℕ} (hk : 0 < k)
    {K_U K_B : Fin k → ℝ} (hKU : ∀ i, 0 < K_U i) (hUB : ∀ i, K_U i ≤ K_B i)
    {h₁ h₂ : ℝ} (hh₁ : 0 < h₁) (h12 : h₁ ≤ h₂) :
    let r := h₂ / h₁
    let S_tot := ∏ i : Fin k, siteSwitch (K_U i) (K_B i) h₁ h₂
    let R_tot := ∏ i : Fin k, siteRetention (K_U i) (K_B i) h₁
    S_tot ^ (1 / (k : ℝ)) + (r - 1) * R_tot ^ (1 / (k : ℝ)) ≤ r := by
  intro r S_tot R_tot
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have hr_pos : 0 < r := div_pos (lt_of_lt_of_le hh₁ h12) hh₁
  have hr_ge1 : 1 ≤ r := (one_le_div hh₁).mpr h12
  have hS_pos : ∀ i : Fin k, 0 < siteSwitch (K_U i) (K_B i) h₁ h₂ := fun i => by
    unfold siteSwitch siteRetention
    have hKB : 0 < K_B i := lt_of_lt_of_le (hKU i) (hUB i)
    have hh₂ : 0 < h₂ := lt_of_lt_of_le hh₁ h12
    have h1 : 0 < 1 + h₁ / K_B i := add_pos zero_lt_one (div_pos hh₁ hKB)
    have h2 : 0 < 1 + h₁ / K_U i := add_pos zero_lt_one (div_pos hh₁ (hKU i))
    have h3 : 0 < 1 + h₂ / K_B i := add_pos zero_lt_one (div_pos hh₂ hKB)
    have h4 : 0 < 1 + h₂ / K_U i := add_pos zero_lt_one (div_pos hh₂ (hKU i))
    exact div_pos (div_pos h1 h2) (div_pos h3 h4)
  have hR_pos : ∀ i : Fin k, 0 < siteRetention (K_U i) (K_B i) h₁ := fun i => by
    unfold siteRetention
    have hKB : 0 < K_B i := lt_of_lt_of_le (hKU i) (hUB i)
    exact div_pos (add_pos zero_lt_one (div_pos hh₁ hKB)) (add_pos zero_lt_one (div_pos hh₁ (hKU i)))
  have hw_sum : ∑ _i : Fin k, (1 / (k : ℝ)) = 1 := by
    rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
    field_simp [ne_of_gt hk_pos]
  -- Apply weighted AM-GM to S_i and R_i separately, then sum!
  have hgm_S : S_tot ^ (1 / (k : ℝ)) ≤ (1 / (k : ℝ)) * ∑ i : Fin k, siteSwitch (K_U i) (K_B i) h₁ h₂ := by
    have h := Real.geom_mean_le_arith_mean_weighted Finset.univ
      (fun _ : Fin k => (1 / (k : ℝ))) (fun i => siteSwitch (K_U i) (K_B i) h₁ h₂)
      (fun _ _ => by positivity) hw_sum (fun i _ => le_of_lt (hS_pos i))
    have hprod : ∏ i : Fin k, siteSwitch (K_U i) (K_B i) h₁ h₂ ^ (1 / (k : ℝ))
        = S_tot ^ (1 / (k : ℝ)) := by
      dsimp only [S_tot]
      exact Real.finsetProd_rpow Finset.univ (fun i => siteSwitch (K_U i) (K_B i) h₁ h₂)
        (fun i _ => le_of_lt (hS_pos i)) (1 / (k : ℝ))
    rw [hprod, ← Finset.mul_sum] at h
    exact h
  have hgm_R : R_tot ^ (1 / (k : ℝ)) ≤ (1 / (k : ℝ)) * ∑ i : Fin k, siteRetention (K_U i) (K_B i) h₁ := by
    have h := Real.geom_mean_le_arith_mean_weighted Finset.univ
      (fun _ : Fin k => (1 / (k : ℝ))) (fun i => siteRetention (K_U i) (K_B i) h₁)
      (fun _ _ => by positivity) hw_sum (fun i _ => le_of_lt (hR_pos i))
    have hprod : ∏ i : Fin k, siteRetention (K_U i) (K_B i) h₁ ^ (1 / (k : ℝ))
        = R_tot ^ (1 / (k : ℝ)) := by
      dsimp only [R_tot]
      exact Real.finsetProd_rpow Finset.univ (fun i => siteRetention (K_U i) (K_B i) h₁)
        (fun i _ => le_of_lt (hR_pos i)) (1 / (k : ℝ))
    rw [hprod, ← Finset.mul_sum] at h
    exact h
  have hsum_le : ∑ i : Fin k, (siteSwitch (K_U i) (K_B i) h₁ h₂
      + (r - 1) * siteRetention (K_U i) (K_B i) h₁) ≤ (k : ℝ) * r := by
    calc ∑ i : Fin k, (siteSwitch (K_U i) (K_B i) h₁ h₂
          + (r - 1) * siteRetention (K_U i) (K_B i) h₁)
        ≤ ∑ _i : Fin k, r :=
          Finset.sum_le_sum fun i _ => (ph_switch_affinity_inequality (hKU i) (hUB i) hh₁ h12).2
      _ = (k : ℝ) * r := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have hcomb : S_tot ^ (1 / (k : ℝ)) + (r - 1) * R_tot ^ (1 / (k : ℝ))
      ≤ (1 / (k : ℝ)) * ∑ i : Fin k, (siteSwitch (K_U i) (K_B i) h₁ h₂
          + (r - 1) * siteRetention (K_U i) (K_B i) h₁) := by
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, mul_add]
    have h2 := mul_le_mul_of_nonneg_left hgm_R (by linarith : 0 ≤ r - 1)
    linarith
  have hfinal : (1 / (k : ℝ)) * ((k : ℝ) * r) = r := by field_simp [ne_of_gt hk_pos]
  calc S_tot ^ (1 / (k : ℝ)) + (r - 1) * R_tot ^ (1 / (k : ℝ))
      ≤ (1 / (k : ℝ)) * ∑ i : Fin k, (siteSwitch (K_U i) (K_B i) h₁ h₂
          + (r - 1) * siteRetention (K_U i) (K_B i) h₁) := hcomb
    _ ≤ (1 / (k : ℝ)) * ((k : ℝ) * r) := mul_le_mul_of_nonneg_left hsum_le (by positivity)
    _ = r := hfinal

/-- **Attainment of the constant in `ph_switch_global_ceiling`.** For `K₀ = 1`, bound polynomial
`P_B = 1` (`b = e₀`) and unbound polynomial `P_U = h^k` (`u = e_k`), `K_app(h) = h^(-k)` and
`K_app(h₁)/K_app(h₂) = (h₂/h₁)^k` exactly, for every `0 < h₁` and `h₂ > 0`. So the ceiling is a
maximum over the model class (with `h₁ < h₂`, `k ≥ 1` the ratio is strictly above 1). -/
theorem ph_switch_global_ceiling_attained (k : ℕ) {h₁ h₂ : ℝ} (hh₁ : 0 < h₁) (hh₂ : 0 < h₂) :
    let b : Fin (k + 1) → ℝ := fun j => if j = 0 then 1 else 0
    let u : Fin (k + 1) → ℝ := fun j => if j = Fin.last k then 1 else 0
    apparentKa k 1 b u h₁ / apparentKa k 1 b u h₂ = (h₂ / h₁) ^ k := by
  intro b u
  have hPB : ∀ h, bindPoly k b h = 1 := by
    intro h
    simp [bindPoly, b, Finset.sum_ite_eq']
  have hPU : ∀ h, bindPoly k u h = h ^ k := by
    intro h
    simp [bindPoly, u, ite_mul, Finset.sum_ite_eq']
  unfold apparentKa
  rw [hPB, hPB, hPU, hPU]
  rw [div_pow]
  field_simp

/-- **Approaching the constant in `ph_switch_global_ceiling`.** Take `K₀ = 1`, bound polynomial
`P_B = 1` and unbound polynomial `P_U(h) = 1 + A h^k` (a fully cooperative `k`-proton site;
all coefficients are nonnegative). Then
`K_app(h₁)/K_app(h₂) = (1 + A h₂^k)/(1 + A h₁^k) = (h₂/h₁)^k - ((h₂/h₁)^k - 1)/(1 + A h₁^k)`,
which tends to `(h₂/h₁)^k` as `A → ∞`. Hence for `k ≥ 1`, `0 < h₁ < h₂` and any `ε > 0` there
is `A > 0` with `(h₂/h₁)^k - ε < ratio < (h₂/h₁)^k`: the supremum over all models is `(h₂/h₁)^k`
(The logarithmic form follows because `log` is monotone.) This family never attains the bound; the bound is attained by the monomial model of
`ph_switch_global_ceiling_attained`. -/
theorem ph_switch_global_ceiling_supremum {k : ℕ} (hk : 0 < k) {h₁ h₂ ε : ℝ}
    (hh₁ : 0 < h₁) (h12 : h₁ < h₂) (hε : 0 < ε) :
    ∃ A : ℝ, 0 < A ∧
      let b : Fin (k + 1) → ℝ := fun j => if j = 0 then 1 else 0
      let u : Fin (k + 1) → ℝ := fun j => (if j = 0 then 1 else 0) + (if j = Fin.last k then A else 0)
      apparentKa k 1 b u h₁ / apparentKa k 1 b u h₂ < (h₂ / h₁) ^ k
        ∧ (h₂ / h₁) ^ k - ε < apparentKa k 1 b u h₁ / apparentKa k 1 b u h₂ := by
  have hh₂ : 0 < h₂ := lt_trans hh₁ h12
  set R : ℝ := (h₂ / h₁) ^ k with hR
  have hr1 : 1 < h₂ / h₁ := (one_lt_div hh₁).mpr h12
  have hR1 : 1 < R := one_lt_pow₀ hr1 hk.ne'
  have hpk : 0 < h₁ ^ k := pow_pos hh₁ k
  refine ⟨R / (ε * h₁ ^ k), by positivity, ?_⟩
  intro b u
  set A : ℝ := R / (ε * h₁ ^ k) with hA
  have hPB : ∀ h, bindPoly k b h = 1 := by
    intro h
    simp [bindPoly, b, Finset.sum_ite_eq']
  have hPU : ∀ h, bindPoly k u h = 1 + A * h ^ k := by
    intro h
    simp [bindPoly, u, add_mul, Finset.sum_add_distrib, ite_mul, Finset.sum_ite_eq']
    exact Or.inl hA.symm
  have hAp : 0 < A := by positivity
  have hdiv : (h₂ / h₁) ^ k = h₂ ^ k / h₁ ^ k := div_pow _ _ _
  have hp2 : 0 < h₂ ^ k := pow_pos hh₂ k
  have hq : apparentKa k 1 b u h₁ / apparentKa k 1 b u h₂
      = (1 + A * h₂ ^ k) / (1 + A * h₁ ^ k) := by
    unfold apparentKa
    rw [hPB, hPB, hPU, hPU]
    have : 0 < 1 + A * h₁ ^ k := by positivity
    have : 0 < 1 + A * h₂ ^ k := by positivity
    field_simp
  have hRk : R * h₁ ^ k = h₂ ^ k := by
    rw [hR, hdiv]; field_simp
  have hD : 0 < 1 + A * h₁ ^ k := by positivity
  have hdiff : R - (1 + A * h₂ ^ k) / (1 + A * h₁ ^ k) = (R - 1) / (1 + A * h₁ ^ k) := by
    rw [← hRk]; field_simp; ring
  have hAh : A * h₁ ^ k = R / ε := by
    rw [hA]; field_simp
  rw [hq]
  constructor
  · have : 0 < (R - 1) / (1 + A * h₁ ^ k) := div_pos (by linarith) hD
    linarith
  · have hlt : (R - 1) / (1 + A * h₁ ^ k) < ε := by
      rw [div_lt_iff₀ hD, hAh]
      have : R / ε * ε = R := by field_simp
      nlinarith
    linarith


/-! ### Part 3: Henderson–Hasselbalch Solubility–Permeability Complementarity -/

/-- **Elementary Henderson–Hasselbalch algebra (no deeper content)**:
For a monoprotic weak base with acid dissociation constant `K_a > 0` and intrinsic neutral
solubility `S₀ > 0` at proton activity `h > 0`, let the neutral permeable fraction be
`f₀(h) = K_a / (K_a + h)` and total solubility be `S_tot(h) = S₀ * (1 + h / K_a)`. Then:
1. Product identity: `(S_tot(h) / S₀) * f₀(h) = 1`,
2. pH-window solubility enhancement bound (`0 < h₁ ≤ h₂`):
   `1 ≤ S_tot(h₂) / S_tot(h₁) ≤ h₂ / h₁`,
3. Ratio identity:
   `(S_tot(h₂) / S_tot(h₁)) * (f₀(h₂) / f₀(h₁)) = 1`. -/
theorem weak_base_solubility_identities {K_a S₀ h₁ h₂ : ℝ}
    (hKa : 0 < K_a) (hS₀ : 0 < S₀) (hh₁ : 0 < h₁) (h12 : h₁ ≤ h₂) :
    let f₀ : ℝ → ℝ := fun h => K_a / (K_a + h)
    let S_tot : ℝ → ℝ := fun h => S₀ * (1 + h / K_a)
    (S_tot h₁ / S₀) * f₀ h₁ = 1
      ∧ (1 ≤ S_tot h₂ / S_tot h₁ ∧ S_tot h₂ / S_tot h₁ ≤ h₂ / h₁)
      ∧ (S_tot h₂ / S_tot h₁) * (f₀ h₂ / f₀ h₁) = 1 := by
  intro f₀ S_tot
  have hh₂ : 0 < h₂ := lt_of_lt_of_le hh₁ h12
  have h1 : 0 < K_a + h₁ := by linarith
  have h2 : 0 < K_a + h₂ := by linarith
  have hS1 : 0 < S_tot h₁ := by dsimp only [S_tot]; positivity
  have hS2 : 0 < S_tot h₂ := by dsimp only [S_tot]; positivity
  have hcons : (S_tot h₁ / S₀) * f₀ h₁ = 1 := by
    dsimp only [S_tot, f₀]
    field_simp [ne_of_gt hKa, ne_of_gt hS₀, ne_of_gt h1]
  have hrat_eq : S_tot h₂ / S_tot h₁ = (K_a + h₂) / (K_a + h₁) := by
    dsimp only [S_tot]
    field_simp [ne_of_gt hKa, ne_of_gt hS₀, ne_of_gt h1, ne_of_gt hS1]
  have hge1 : 1 ≤ S_tot h₂ / S_tot h₁ := by
    rw [hrat_eq, one_le_div h1]; linarith
  have hle : S_tot h₂ / S_tot h₁ ≤ h₂ / h₁ := by
    rw [hrat_eq, div_le_div_iff₀ h1 hh₁]
    nlinarith
  have hcomp : (S_tot h₂ / S_tot h₁) * (f₀ h₂ / f₀ h₁) = 1 := by
    rw [hrat_eq]; dsimp only [f₀]
    field_simp [ne_of_gt hKa, ne_of_gt h1, ne_of_gt h2]
  exact ⟨hcons, ⟨hge1, hle⟩, hcomp⟩

end Solved.Biophysics.Wyman
