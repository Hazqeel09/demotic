import Formal.Stats.Divergence
import Formal.Stats.GoodhartBounds
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.MeasureTheory.Integral.IntervalIntegral.FundThmCalculus

/-!
# Free-Energy Perturbation, Bennett Acceptance Ratio, Estimator Bias, and Alchemical Staging

The finite-state Jarzynski equality for driven Markov protocols is in `JarzynskiEquality.lean`.

Machine-checked Lean 4 / Mathlib formalization of:
1. `zwanzig_fep_identity`: Zwanzig FEP identity (sudden-switch Jarzynski equality) `E_{P₀}[e^{-β ΔU}] = e^{-β ΔF}`,
   exact forward/reverse dissipated work as KL divergences, two-sided free-energy bracket
   `E_{P₁}[ΔU] ≤ ΔF ≤ E_{P₀}[ΔU]`, and the Jeffreys hysteresis identity.
2. `boltzmann_ratio_bridge_identity`: the equilibrium density ratio `P₀(x)/P₁(x) = e^{β(ΔU(x) - ΔF)}`
   (the equilibrium identity underlying Crooks' relation; NOT the nonequilibrium Crooks theorem) and the
   general Bennett bridge identity `e^{-β ΔF} = E_{P₀}[α e^{-β ΔU}] / E_{P₁}[α]`.
3. `bar_root_unique`: exact Bennett Acceptance Ratio (BAR) Fermi-function equation, strict
   monotonicity of the BAR residual, and uniqueness of the root `C = ΔF`.
4. `bar_bridge_optimal`: Cauchy–Schwarz minimum of the bridge variance factor of Bennett's Fermi
   bridge weight `α_BAR(x) = P₀(x) / (P₀(x) + P₁(x))` over all positive bridge functions.
5. `bar_overlap_chi2_sandwich`: harmonic-overlap / Bhattacharyya / TV sandwich
   `1 - TV ≤ O_BAR ≤ B ≤ 1` and the per-ensemble-sample-size comparison
   `0 ≤ 2 / O_BAR - 2 ≤ min (χ²(P₁ ‖ P₀)) (χ²(P₀ ‖ P₁))`. This compares BAR with `n` samples
   from EACH ensemble (`2n` samples) to FEP with `n` samples; it is not an equal-budget
   statement, and `bar_equal_budget_counterexample` shows the equal-budget version fails.
6. `jarzynski_bias_nonneg`, `jarzynski_bias_one_sample`, & `jarzynski_bias_monotone`: exact
   non-negativity of the `N`-sample Jarzynski/Zwanzig free-energy bias, exact 1-sample
   dissipated-work KL identity, and **exact non-asymptotic leave-one-out monotone bias decay**
   `Bias(N + 1) ≤ Bias(N)` for ALL `N ≥ 1` and ALL positive work distributions.
7. `alchemical_ti_and_staging`: exact thermodynamic integration derivatives
   `F'(λ) = E_{P_λ}[ΔU]`, `F''(λ) = -β Var_{P_λ}(ΔU) ≤ 0`, exact integral `F(1) - F(0) = ∫₀¹ E_{P_λ}[ΔU] dλ`,
   per-window KL bound `KL(P_{λ₂} ‖ P_{λ₁}) ≤ (1/2) V (λ₂ - λ₁)²`, and, for the SURROGATE bound
   `(V/2) ∑ δ_k²` only, `≥ V/(2M)` with equality iff the steps are uniform (`δ_k = 1/M`).
-/

open scoped BigOperators

namespace Solved.Physics.Jarzynski

open Solved.Stats Solved.Stats.Goodhart

/-! ### Boltzmann ensembles, bridge estimators, and Jarzynski finite-sample bias -/

/-- Partition function `Z(β, U) = ∑ x, exp(-β * U x)`. -/
noncomputable def partFn {α : Type*} [Fintype α] (β : ℝ) (U : α → ℝ) : ℝ :=
  ∑ x, Real.exp (-β * U x)

/-- Helmholtz free energy `F(β, U) = -β⁻¹ ln Z(β, U)`. -/
noncomputable def helmholtzF {α : Type*} [Fintype α] (β : ℝ) (U : α → ℝ) : ℝ :=
  -(1 / β) * Real.log (partFn β U)

/-- Boltzmann equilibrium distribution `P(x) = exp(-β * U x) / Z(β, U)`. -/
noncomputable def boltzPMF {α : Type*} [Fintype α] (β : ℝ) (U : α → ℝ) (x : α) : ℝ :=
  Real.exp (-β * U x) / partFn β U

/-- Fermi logistic function `f(u) = (1 + exp u)⁻¹`. -/
noncomputable def fermiFn (u : ℝ) : ℝ :=
  (1 + Real.exp u)⁻¹

/-- Bennett harmonic overlap `O_BAR(p, q) = ∑ x, 2 p(x) q(x) / (p(x) + q(x))`. -/
noncomputable def barOverlap {α : Type*} [Fintype α] (p q : α → ℝ) : ℝ :=
  ∑ x, 2 * p x * q x / (p x + q x)

/-- Bhattacharyya affinity `B(p, q) = ∑ x, √(p(x) * q(x))`. -/
noncomputable def bhattAffinity {α : Type*} [Fintype α] (p q : α → ℝ) : ℝ :=
  ∑ x, Real.sqrt (p x * q x)

/-- Asymptotic per-sample variance factor of a positive bridge function `w : α → ℝ` between
`P₀` and `P₁`: `(∑ w² P₁(P₀ + P₁)/P₀) / (∑ w P₁)² - 2`. -/
noncomputable def bridgeVarFactor {α : Type*} [Fintype α] (p q w : α → ℝ) : ℝ :=
  (∑ x, w x ^ 2 * (q x * (p x + q x) / p x)) / (∑ x, w x * q x) ^ 2 - 2

/-- Dimensionless `N`-sample Jarzynski / Zwanzig exponential free-energy bias
`β (E[ΔF_hat_N] - ΔF) = -E_{P₀^{⊗ N}}[ln ((1/N) ∑_{i=1}^N Y(x_i))]` for `N ≥ 1`. -/
noncomputable def jarzBias {α : Type*} [Fintype α] (N : ℕ) (p Y : α → ℝ) : ℝ :=
  -(∑ xs : Fin N → α, iidLaw N p xs * Real.log ((∑ i : Fin N, Y (xs i)) / (N : ℝ)))

lemma partFn_pos {α : Type*} [Fintype α] [Nonempty α] (β : ℝ) (U : α → ℝ) :
    0 < partFn β U := by
  unfold partFn
  exact Finset.sum_pos (fun x _ => Real.exp_pos _) Finset.univ_nonempty

lemma boltzPMF_pos {α : Type*} [Fintype α] [Nonempty α] (β : ℝ) (U : α → ℝ) (x : α) :
    0 < boltzPMF β U x :=
  div_pos (Real.exp_pos _) (partFn_pos β U)

lemma boltzPMF_sum {α : Type*} [Fintype α] [Nonempty α] (β : ℝ) (U : α → ℝ) :
    ∑ x, boltzPMF β U x = 1 := by
  unfold boltzPMF
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (partFn_pos β U))

lemma boltz_ratio {α : Type*} [Fintype α] [Nonempty α] {β : ℝ} (hβ : 0 < β) (U₀ U₁ : α → ℝ) (x : α) :
    boltzPMF β U₀ x / boltzPMF β U₁ x
      = Real.exp (β * ((U₁ x - U₀ x) - (helmholtzF β U₁ - helmholtzF β U₀))) := by
  unfold boltzPMF helmholtzF
  have hZ₀ : 0 < partFn β U₀ := partFn_pos β U₀
  have hZ₁ : 0 < partFn β U₁ := partFn_pos β U₁
  have hexp_dF : Real.exp (-β * (-(1 / β) * Real.log (partFn β U₁) - -(1 / β) * Real.log (partFn β U₀)))
      = partFn β U₁ / partFn β U₀ := by
    have harg : -β * (-(1 / β) * Real.log (partFn β U₁) - -(1 / β) * Real.log (partFn β U₀))
        = Real.log (partFn β U₁ / partFn β U₀) := by
      rw [Real.log_div (ne_of_gt hZ₁) (ne_of_gt hZ₀)]
      field_simp [ne_of_gt hβ]
      ring
    rw [harg, Real.exp_log (div_pos hZ₁ hZ₀)]
  have hsplit : β * ((U₁ x - U₀ x) - (-(1 / β) * Real.log (partFn β U₁) - -(1 / β) * Real.log (partFn β U₀)))
      = (-β * U₀ x - -β * U₁ x)
        + (-β * (-(1 / β) * Real.log (partFn β U₁) - -(1 / β) * Real.log (partFn β U₀))) := by ring
  rw [hsplit, Real.exp_add, Real.exp_sub, hexp_dF]
  field_simp [ne_of_gt hZ₀, ne_of_gt hZ₁, ne_of_gt (Real.exp_pos (-β * U₁ x))]

/-! ### Part 1: Zwanzig FEP, Second Law, Crooks, and Bennett Acceptance Ratio (BAR) -/

/-- **Theorem 1 (Zwanzig FEP, Second Law, Two-Sided Bracket, & Jeffreys Hysteresis)**:
For any finite state space, inverse temperature `β > 0`, and Hamiltonians `U₀, U₁` with
`ΔU = U₁ - U₀` and `ΔF = F₁ - F₀`:
1. `E_{P₀}[exp(-β ΔU)] = exp(-β ΔF)` (Zwanzig FEP; the sudden-switch special case of the Jarzynski equality),
2. `β * (E_{P₀}[ΔU] - ΔF) = KL(P₀ ‖ P₁) ≥ 0` and `β * (ΔF - E_{P₁}[ΔU]) = KL(P₁ ‖ P₀) ≥ 0`,
3. `E_{P₁}[ΔU] ≤ ΔF ≤ E_{P₀}[ΔU]` and `β * (E_{P₀}[ΔU] - E_{P₁}[ΔU]) = KL(P₀ ‖ P₁) + KL(P₁ ‖ P₀)`. -/
theorem zwanzig_fep_identity {α : Type*} [Fintype α] [Nonempty α] {β : ℝ} (hβ : 0 < β)
    (U₀ U₁ : α → ℝ) :
    let P₀ := boltzPMF β U₀
    let P₁ := boltzPMF β U₁
    let ΔU : α → ℝ := fun x => U₁ x - U₀ x
    let ΔF := helmholtzF β U₁ - helmholtzF β U₀
    (finMean P₀ (fun x => Real.exp (-β * ΔU x)) = Real.exp (-β * ΔF))
      ∧ (β * (finMean P₀ ΔU - ΔF) = finKL P₀ P₁)
      ∧ (β * (ΔF - finMean P₁ ΔU) = finKL P₁ P₀)
      ∧ (finMean P₁ ΔU ≤ ΔF ∧ ΔF ≤ finMean P₀ ΔU)
      ∧ (β * (finMean P₀ ΔU - finMean P₁ ΔU) = finKL P₀ P₁ + finKL P₁ P₀) := by
  intro P₀ P₁ ΔU ΔF
  have hZ₀ : 0 < partFn β U₀ := partFn_pos β U₀
  have hZ₁ : 0 < partFn β U₁ := partFn_pos β U₁
  have hP₀_pos : ∀ x, 0 < P₀ x := boltzPMF_pos β U₀
  have hP₁_pos : ∀ x, 0 < P₁ x := boltzPMF_pos β U₁
  have hP₀_sum : ∑ x, P₀ x = 1 := boltzPMF_sum β U₀
  have hP₁_sum : ∑ x, P₁ x = 1 := boltzPMF_sum β U₁
  have hzwanzig : finMean P₀ (fun x => Real.exp (-β * ΔU x)) = Real.exp (-β * ΔF) := by
    unfold finMean
    have hterm : ∀ x, P₀ x * Real.exp (-β * ΔU x) = Real.exp (-β * U₁ x) / partFn β U₀ := by
      intro x; dsimp only [P₀, ΔU]; unfold boltzPMF
      rw [div_mul_eq_mul_div, ← Real.exp_add]
      congr 2; ring
    simp_rw [hterm, ← Finset.sum_div]
    change partFn β U₁ / partFn β U₀ = Real.exp (-β * ΔF)
    dsimp only [ΔF]; unfold helmholtzF
    have harg : -β * (-(1 / β) * Real.log (partFn β U₁) - -(1 / β) * Real.log (partFn β U₀))
        = Real.log (partFn β U₁ / partFn β U₀) := by
      rw [Real.log_div (ne_of_gt hZ₁) (ne_of_gt hZ₀)]; field_simp [ne_of_gt hβ]; ring
    rw [harg, Real.exp_log (div_pos hZ₁ hZ₀)]
  have hkl01 : β * (finMean P₀ ΔU - ΔF) = finKL P₀ P₁ := by
    unfold finKL finMean
    have hterm : ∀ x, P₀ x * Real.log (P₀ x / P₁ x) = β * (P₀ x * ΔU x) - β * ΔF * P₀ x := by
      intro x
      rw [boltz_ratio hβ U₀ U₁ x, Real.log_exp]; dsimp only [ΔU, ΔF]; ring
    simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum, hP₀_sum, mul_one]
    ring
  have hkl10 : β * (ΔF - finMean P₁ ΔU) = finKL P₁ P₀ := by
    unfold finKL finMean
    have hterm : ∀ x, P₁ x * Real.log (P₁ x / P₀ x) = β * ΔF * P₁ x - β * (P₁ x * ΔU x) := by
      intro x
      have hinv : P₁ x / P₀ x = (P₀ x / P₁ x)⁻¹ := (inv_div _ _).symm
      rw [hinv, Real.log_inv, boltz_ratio hβ U₀ U₁ x, Real.log_exp]; dsimp only [ΔU, ΔF]; ring
    simp_rw [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum, hP₁_sum, mul_one]
    ring
  have hkl01_nn : 0 ≤ finKL P₀ P₁ :=
    finKL_nonneg (fun x => le_of_lt (hP₀_pos x)) (fun x => le_of_lt (hP₁_pos x))
      hP₀_sum hP₁_sum (fun x _ => hP₁_pos x)
  have hkl10_nn : 0 ≤ finKL P₁ P₀ :=
    finKL_nonneg (fun x => le_of_lt (hP₁_pos x)) (fun x => le_of_lt (hP₀_pos x))
      hP₁_sum hP₀_sum (fun x _ => hP₀_pos x)
  have hbr1 : finMean P₁ ΔU ≤ ΔF := by
    have : 0 ≤ β * (ΔF - finMean P₁ ΔU) := by linarith
    have hnn := nonneg_of_mul_nonneg_right this hβ
    linarith
  have hbr2 : ΔF ≤ finMean P₀ ΔU := by
    have : 0 ≤ β * (finMean P₀ ΔU - ΔF) := by linarith
    have hnn := nonneg_of_mul_nonneg_right this hβ
    linarith
  exact ⟨hzwanzig, hkl01, hkl10, ⟨hbr1, hbr2⟩, by linarith⟩

/-- **Theorem 2 (Equilibrium Boltzmann density ratio & general Bennett bridge identity)**:
For every `β > 0`, Hamiltonians `U₀, U₁`, and positive bridge function `w : α → ℝ`:
1. `P₀(x) / P₁(x) = exp(β (ΔU(x) - ΔF))` and `ln(P₀(x) / P₁(x)) = β (ΔU(x) - ΔF)`,
2. `exp(-β ΔF) = E_{P₀}[w * exp(-β ΔU)] / E_{P₁}[w]`. -/
theorem boltzmann_ratio_bridge_identity {α : Type*} [Fintype α] [Nonempty α] {β : ℝ} (hβ : 0 < β)
    (U₀ U₁ : α → ℝ) {w : α → ℝ} (hw : ∀ x, 0 < w x) :
    let P₀ := boltzPMF β U₀
    let P₁ := boltzPMF β U₁
    let ΔU : α → ℝ := fun x => U₁ x - U₀ x
    let ΔF := helmholtzF β U₁ - helmholtzF β U₀
    (∀ x, P₀ x / P₁ x = Real.exp (β * (ΔU x - ΔF))
        ∧ Real.log (P₀ x / P₁ x) = β * (ΔU x - ΔF))
      ∧ Real.exp (-β * ΔF)
          = finMean P₀ (fun x => w x * Real.exp (-β * ΔU x)) / finMean P₁ w := by
  intro P₀ P₁ ΔU ΔF
  have hratio : ∀ x, P₀ x / P₁ x = Real.exp (β * (ΔU x - ΔF))
      ∧ Real.log (P₀ x / P₁ x) = β * (ΔU x - ΔF) := fun x => by
    have h := boltz_ratio hβ U₀ U₁ x
    exact ⟨h, by rw [h, Real.log_exp]⟩
  have hden_pos : 0 < finMean P₁ w :=
    Finset.sum_pos (fun x _ => mul_pos (boltzPMF_pos β U₁ x) (hw x)) Finset.univ_nonempty
  have hnum_eq : finMean P₀ (fun x => w x * Real.exp (-β * ΔU x))
      = Real.exp (-β * ΔF) * finMean P₁ w := by
    unfold finMean; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => ?_
    have hP₀ : P₀ x = Real.exp (β * (ΔU x - ΔF)) * P₁ x :=
      (div_eq_iff (ne_of_gt (boltzPMF_pos β U₁ x))).mp (hratio x).1
    rw [hP₀]
    have hexp : Real.exp (β * (ΔU x - ΔF)) * Real.exp (-β * ΔU x) = Real.exp (-β * ΔF) := by
      rw [← Real.exp_add]; congr 1; ring
    calc Real.exp (β * (ΔU x - ΔF)) * P₁ x * (w x * Real.exp (-β * ΔU x))
        = (Real.exp (β * (ΔU x - ΔF)) * Real.exp (-β * ΔU x)) * (P₁ x * w x) := by ring
      _ = Real.exp (-β * ΔF) * (P₁ x * w x) := by rw [hexp]
  exact ⟨hratio, by rw [hnum_eq, mul_div_cancel_right₀ _ (ne_of_gt hden_pos)]⟩

/-- **Theorem 3 (Exact Bennett Acceptance Ratio equation & unique root `C = ΔF`)**:
Define the BAR residual `R(C) = E_{P₀}[f(β(ΔU - C))] - E_{P₁}[f(β(C - ΔU))]`.
Then `R` is strictly increasing on `ℝ` and `R(C) = 0 ↔ C = ΔF`. -/
theorem bar_root_unique {α : Type*} [Fintype α] [Nonempty α] {β : ℝ} (hβ : 0 < β)
    (U₀ U₁ : α → ℝ) :
    let P₀ := boltzPMF β U₀
    let P₁ := boltzPMF β U₁
    let ΔU : α → ℝ := fun x => U₁ x - U₀ x
    let ΔF := helmholtzF β U₁ - helmholtzF β U₀
    let R : ℝ → ℝ := fun C =>
      finMean P₀ (fun x => fermiFn (β * (ΔU x - C)))
        - finMean P₁ (fun x => fermiFn (β * (C - ΔU x)))
    StrictMono R ∧ ∀ C : ℝ, R C = 0 ↔ C = ΔF := by
  intro P₀ P₁ ΔU ΔF R
  have hfermi_anti : StrictAnti fermiFn := by
    intro u v huv
    unfold fermiFn
    exact inv_strictAnti₀ (by positivity) (by linarith [Real.exp_lt_exp.mpr huv])
  have hstrict : StrictMono R := by
    intro C₁ C₂ hlt
    dsimp only [R]; unfold finMean
    have h1 : ∑ x, P₀ x * fermiFn (β * (ΔU x - C₁)) < ∑ x, P₀ x * fermiFn (β * (ΔU x - C₂)) :=
      Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun x _ =>
        mul_lt_mul_of_pos_left (hfermi_anti (by nlinarith)) (boltzPMF_pos β U₀ x)
    have h2 : ∑ x, P₁ x * fermiFn (β * (C₂ - ΔU x)) < ∑ x, P₁ x * fermiFn (β * (C₁ - ΔU x)) :=
      Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun x _ =>
        mul_lt_mul_of_pos_left (hfermi_anti (by nlinarith)) (boltzPMF_pos β U₁ x)
    linarith
  have hroot_dF : R ΔF = 0 := by
    dsimp only [R]; unfold finMean
    have hterm : ∀ x, P₀ x * fermiFn (β * (ΔU x - ΔF)) = P₁ x * fermiFn (β * (ΔF - ΔU x)) := by
      intro x
      have hP₀ : P₀ x = Real.exp (β * (ΔU x - ΔF)) * P₁ x :=
        (div_eq_iff (ne_of_gt (boltzPMF_pos β U₁ x))).mp (boltz_ratio hβ U₀ U₁ x)
      rw [hP₀]; unfold fermiFn
      have hneg : Real.exp (β * (ΔF - ΔU x)) = (Real.exp (β * (ΔU x - ΔF)))⁻¹ := by
        rw [← Real.exp_neg]; congr 1; ring
      rw [hneg]
      have he : Real.exp (β * (ΔU x - ΔF)) ≠ 0 := ne_of_gt (Real.exp_pos _)
      have hd1 : 1 + Real.exp (β * (ΔU x - ΔF)) ≠ 0 := ne_of_gt (by positivity)
      have hd2 : 1 + (Real.exp (β * (ΔU x - ΔF)))⁻¹ ≠ 0 := ne_of_gt (by positivity)
      field_simp [he, hd1, hd2]
      ring
    simp_rw [hterm, sub_self]
  refine ⟨hstrict, fun C => ⟨fun hRC => ?_, fun hC => by rw [hC, hroot_dF]⟩⟩
  exact hstrict.injective (hRC.trans hroot_dF.symm)

/-- **Theorem 4 (Minimax variance optimality of Bennett's bridge weight)**:
For any positive distributions `p, q` and any positive bridge function `w : α → ℝ`:
1. `bridgeVarFactor p q w ≥ 2 / barOverlap p q - 2`,
2. Exact equality is attained by Bennett's weight `w_BAR(x) = p(x) / (p(x) + q(x))`. -/
theorem bar_bridge_optimal {α : Type*} [Fintype α] [Nonempty α] {p q : α → ℝ}
    (hp : ∀ x, 0 < p x) (hq : ∀ x, 0 < q x) :
    (∀ w : α → ℝ, (∀ x, 0 < w x) → 2 / barOverlap p q - 2 ≤ bridgeVarFactor p q w)
      ∧ bridgeVarFactor p q (fun x => p x / (p x + q x)) = 2 / barOverlap p q - 2 := by
  have hov_eq : barOverlap p q = 2 * ∑ x, p x * q x / (p x + q x) := by
    unfold barOverlap; rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => by ring
  have hsum_ov_pos : 0 < ∑ x, p x * q x / (p x + q x) :=
    Finset.sum_pos (fun x _ => div_pos (mul_pos (hp x) (hq x)) (add_pos (hp x) (hq x)))
      Finset.univ_nonempty
  have h2ov : 2 / barOverlap p q = (∑ x, p x * q x / (p x + q x))⁻¹ := by
    rw [hov_eq, div_mul_eq_div_div, div_self two_ne_zero, one_div]
  constructor
  · intro w hw
    unfold bridgeVarFactor
    rw [h2ov]
    have hden_pos : 0 < ∑ x, w x * q x :=
      Finset.sum_pos (fun x _ => mul_pos (hw x) (hq x)) Finset.univ_nonempty
    -- Cauchy–Schwarz on a(x) = √(p q / (p+q)) and b(x) = w * √(q(p+q)/p)
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset α)
      (fun x => Real.sqrt (p x * q x / (p x + q x)))
      (fun x => w x * Real.sqrt (q x * (p x + q x) / p x))
    have hprod : ∑ x, Real.sqrt (p x * q x / (p x + q x)) * (w x * Real.sqrt (q x * (p x + q x) / p x))
        = ∑ x, w x * q x := by
      refine Finset.sum_congr rfl fun x _ => ?_
      have hpx := hp x; have hqx := hq x
      have h1 : 0 ≤ p x * q x / (p x + q x) := by positivity
      have hmul_sr : Real.sqrt (p x * q x / (p x + q x)) * Real.sqrt (q x * (p x + q x) / p x)
          = q x := by
        rw [← Real.sqrt_mul h1]
        have hsimp : p x * q x / (p x + q x) * (q x * (p x + q x) / p x) = q x ^ 2 := by
          field_simp [ne_of_gt hpx, ne_of_gt (add_pos hpx hqx)]
        rw [hsimp, Real.sqrt_sq (le_of_lt hqx)]
      calc Real.sqrt (p x * q x / (p x + q x)) * (w x * Real.sqrt (q x * (p x + q x) / p x))
          = w x * (Real.sqrt (p x * q x / (p x + q x)) * Real.sqrt (q x * (p x + q x) / p x)) := by ring
        _ = w x * q x := by rw [hmul_sr]
    have hs1 : ∑ x, Real.sqrt (p x * q x / (p x + q x)) ^ 2 = ∑ x, p x * q x / (p x + q x) := by
      refine Finset.sum_congr rfl fun x _ => ?_
      have hpx := hp x; have hqx := hq x
      exact Real.sq_sqrt (by positivity)
    have hs2 : ∑ x, (w x * Real.sqrt (q x * (p x + q x) / p x)) ^ 2
        = ∑ x, w x ^ 2 * (q x * (p x + q x) / p x) := by
      refine Finset.sum_congr rfl fun x _ => ?_
      have hpx := hp x; have hqx := hq x
      rw [mul_pow, Real.sq_sqrt (by positivity)]
    rw [hprod, hs1, hs2] at hcs
    have hinv_le : (∑ x, p x * q x / (p x + q x))⁻¹
        ≤ (∑ x, w x ^ 2 * (q x * (p x + q x) / p x)) / (∑ x, w x * q x) ^ 2 := by
      rw [inv_eq_one_div, div_le_div_iff₀ hsum_ov_pos (sq_pos_of_pos hden_pos), one_mul]
      linarith
    linarith
  · unfold bridgeVarFactor
    rw [h2ov]
    have hnum : ∑ x, (p x / (p x + q x)) ^ 2 * (q x * (p x + q x) / p x)
        = ∑ x, p x * q x / (p x + q x) := by
      refine Finset.sum_congr rfl fun x _ => ?_
      field_simp [ne_of_gt (hp x), ne_of_gt (add_pos (hp x) (hq x))]
    have hden : ∑ x, p x / (p x + q x) * q x = ∑ x, p x * q x / (p x + q x) := by
      refine Finset.sum_congr rfl fun x _ => by ring
    rw [hnum, hden, sq, div_mul_eq_div_div, div_self (ne_of_gt hsum_ov_pos), one_div]

/-- **Theorem 5 (Harmonic-overlap sandwich and per-ensemble-size BAR/FEP comparison)**:
For any positive distributions `p, q` summing to `1`:
1. `1 - finTV p q ≤ barOverlap p q ≤ bhattAffinity p q ≤ 1`,
2. `0 ≤ 2 / barOverlap p q - 2`,
3. `2 / barOverlap p q - 2 ≤ min (finChi2 q p) (finChi2 p q)`.
Reading of (3): the delta-method variance of `ln` of the estimated partition-function ratio is
`(2 / O_BAR - 2) / n` for BAR with `n` samples from each ensemble, and `χ² / n` for FEP with `n`
samples from one ensemble (informal, not formalized). So (3) compares `2n` BAR samples with `n`
FEP samples. It does NOT say BAR beats FEP at an equal total sampling budget; see
`bar_equal_budget_counterexample`. -/
theorem bar_overlap_chi2_sandwich {α : Type*} [Fintype α] [Nonempty α] {p q : α → ℝ}
    (hp : ∀ x, 0 < p x) (hq : ∀ x, 0 < q x)
    (hp1 : ∑ x, p x = 1) (hq1 : ∑ x, q x = 1) :
    (1 - finTV p q ≤ barOverlap p q ∧ barOverlap p q ≤ bhattAffinity p q ∧ bhattAffinity p q ≤ 1)
      ∧ 0 ≤ 2 / barOverlap p q - 2
      ∧ 2 / barOverlap p q - 2 ≤ min (finChi2 q p) (finChi2 p q) := by
  have hov_pos : 0 < barOverlap p q :=
    Finset.sum_pos (fun x _ => div_pos (mul_pos (mul_pos zero_lt_two (hp x)) (hq x)) (add_pos (hp x) (hq x)))
      Finset.univ_nonempty
  -- 1. 1 - TV ≤ O_BAR ≤ B ≤ 1
  have htv_le : 1 - finTV p q ≤ barOverlap p q := by
    rw [finTV_eq_one_sub_sum_min hp1 hq1, sub_sub_cancel]
    unfold barOverlap
    refine Finset.sum_le_sum fun x _ => ?_
    have hpx := hp x; have hqx := hq x
    have hadd : 0 < p x + q x := add_pos hpx hqx
    rw [le_div_iff₀ hadd]
    rcases le_total (p x) (q x) with h | h
    · rw [min_eq_left h]; nlinarith
    · rw [min_eq_right h]; nlinarith
  have hov_le_b : barOverlap p q ≤ bhattAffinity p q := by
    unfold barOverlap bhattAffinity
    refine Finset.sum_le_sum fun x _ => ?_
    have hadd : 0 < p x + q x := add_pos (hp x) (hq x)
    rw [div_le_iff₀ hadd]
    have hamgm : 2 * Real.sqrt (p x * q x) ≤ p x + q x := by
      have hsq : 0 ≤ (Real.sqrt (p x) - Real.sqrt (q x)) ^ 2 := sq_nonneg _
      rw [Real.sqrt_mul (le_of_lt (hp x))]
      have h1 : Real.sqrt (p x) ^ 2 = p x := Real.sq_sqrt (le_of_lt (hp x))
      have h2 : Real.sqrt (q x) ^ 2 = q x := Real.sq_sqrt (le_of_lt (hq x))
      nlinarith
    have hmul := mul_le_mul_of_nonneg_left hamgm (Real.sqrt_nonneg (p x * q x))
    have hsq : Real.sqrt (p x * q x) * Real.sqrt (p x * q x) = p x * q x :=
      Real.mul_self_sqrt (le_of_lt (mul_pos (hp x) (hq x)))
    nlinarith
  have hb_le_1 : bhattAffinity p q ≤ 1 := by
    unfold bhattAffinity
    have hle : ∀ x, Real.sqrt (p x * q x) ≤ (p x + q x) / 2 := fun x => by
      have hsq : 0 ≤ (Real.sqrt (p x) - Real.sqrt (q x)) ^ 2 := sq_nonneg _
      rw [Real.sqrt_mul (le_of_lt (hp x))]
      have h1 : Real.sqrt (p x) ^ 2 = p x := Real.sq_sqrt (le_of_lt (hp x))
      have h2 : Real.sqrt (q x) ^ 2 = q x := Real.sq_sqrt (le_of_lt (hq x))
      nlinarith
    calc ∑ x, Real.sqrt (p x * q x) ≤ ∑ x, (p x + q x) / 2 := Finset.sum_le_sum fun x _ => hle x
      _ = (∑ x, p x + ∑ x, q x) / 2 := by rw [← Finset.sum_div, Finset.sum_add_distrib]
      _ = 1 := by rw [hp1, hq1]; norm_num
  have hvar_nn : 0 ≤ 2 / barOverlap p q - 2 := by
    have hov_le1 : barOverlap p q ≤ 1 := le_trans hov_le_b hb_le_1
    have hge2 : 2 ≤ 2 / barOverlap p q := by rw [le_div_iff₀ hov_pos]; linarith
    linarith
  -- 3. 2 / O_BAR - 2 ≤ χ²(q ‖ p) (using bar_bridge_optimal with constant weight w ≡ 1!)
  have hle_chi2_qp : 2 / barOverlap p q - 2 ≤ finChi2 q p := by
    have hopt := (bar_bridge_optimal hp hq).1 (fun _ => (1 : ℝ)) (fun _ => zero_lt_one)
    have heval : bridgeVarFactor p q (fun _ => (1 : ℝ)) = finChi2 q p := by
      unfold bridgeVarFactor
      rw [finChi2_eq_sum_sq_div_sub_one hp hq1 hp1]
      have hden : ∑ x, (1 : ℝ) * q x = 1 := by simp [hq1]
      have hnum : ∑ x, (1 : ℝ) ^ 2 * (q x * (p x + q x) / p x) = 1 + ∑ x, q x ^ 2 / p x := by
        have hterm : ∀ x, (1 : ℝ) ^ 2 * (q x * (p x + q x) / p x) = q x + q x ^ 2 / p x := fun x => by
          field_simp [ne_of_gt (hp x)]
        simp_rw [hterm, Finset.sum_add_distrib, hq1]
      rw [hden, hnum]; ring
    linarith
  have hle_chi2_pq : 2 / barOverlap p q - 2 ≤ finChi2 p q := by
    have hov_sym : barOverlap p q = barOverlap q p := by
      unfold barOverlap; refine Finset.sum_congr rfl fun x _ => by ring
    rw [hov_sym]
    have hopt := (bar_bridge_optimal hq hp).1 (fun _ => (1 : ℝ)) (fun _ => zero_lt_one)
    have heval : bridgeVarFactor q p (fun _ => (1 : ℝ)) = finChi2 p q := by
      unfold bridgeVarFactor
      rw [finChi2_eq_sum_sq_div_sub_one hq hp1 hq1]
      have hden : ∑ x, (1 : ℝ) * p x = 1 := by simp [hp1]
      have hnum : ∑ x, (1 : ℝ) ^ 2 * (p x * (q x + p x) / q x) = 1 + ∑ x, p x ^ 2 / q x := by
        have hterm : ∀ x, (1 : ℝ) ^ 2 * (p x * (q x + p x) / q x) = p x + p x ^ 2 / q x := fun x => by
          field_simp [ne_of_gt (hq x)]
        simp_rw [hterm, Finset.sum_add_distrib, hp1]
      rw [hden, hnum]; ring
    linarith
  exact ⟨⟨htv_le, hov_le_b, hb_le_1⟩, hvar_nn, le_min hle_chi2_qp hle_chi2_pq⟩

/-- **Negative result (equal sampling budget).** For `p = (1/2, 1/2)`, `q = (9/10, 1/10)`:
`2 / O_BAR - 2 = 8/17` and `χ²(q ‖ p) = 16/25 < 2 (2 / O_BAR - 2) = 16/17`.
Hence at an equal total budget `N` (BAR: `N/2` samples per ensemble, factor
`2 (2 / O_BAR - 2) / N`; FEP from `p`: `χ²(q ‖ p) / N`) the asymptotic FEP variance factor is
smaller than the BAR one, so "BAR dominates FEP" is false at equal budget in general. -/
theorem bar_equal_budget_counterexample :
    let p : Fin 2 → ℝ := ![1 / 2, 1 / 2]
    let q : Fin 2 → ℝ := ![9 / 10, 1 / 10]
    barOverlap p q = 17 / 21 ∧ 2 / barOverlap p q - 2 = 8 / 17 ∧ finChi2 q p = 16 / 25
      ∧ finChi2 q p < 2 * (2 / barOverlap p q - 2) := by
  intro p q
  have hov : barOverlap p q = 17 / 21 := by
    simp [barOverlap, p, q, Fin.sum_univ_two]
    norm_num
  have hchi : finChi2 q p = 16 / 25 := by
    simp [finChi2, p, q, Fin.sum_univ_two]
    norm_num
  refine ⟨hov, ?_, hchi, ?_⟩ <;> rw [hov] <;> norm_num [hchi]

/-! ### Part 2: Non-Asymptotic Finite-Sample Jarzynski / Zwanzig FEP Bias Theory -/

/-- **Theorem 6a (Exact non-negativity of the `N`-sample Jarzynski/Zwanzig free-energy bias)**:
For EVERY `N ≥ 1`, base distribution `p`, and positive normalized weights `Y` (`E_p[Y] = 1`),
`0 ≤ jarzBias N p Y`. -/
theorem jarzynski_bias_nonneg {α : Type*} [Fintype α] {N : ℕ} (hN : 0 < N)
    {p Y : α → ℝ} (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1)
    (hY0 : ∀ x, 0 < Y x) (hY1 : finMean p Y = 1) :
    0 ≤ jarzBias N p Y := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  -- log(u) ≤ u - 1 applied pointwise to u = (∑ Y(xs i)) / N!
  have hpt : ∀ xs : Fin N → α,
      iidLaw N p xs * Real.log ((∑ i : Fin N, Y (xs i)) / (N : ℝ))
        ≤ iidLaw N p xs * ((∑ i : Fin N, Y (xs i)) / (N : ℝ) - 1) := by
    intro xs
    have hu_pos : 0 < (∑ i : Fin N, Y (xs i)) / (N : ℝ) :=
      div_pos (Finset.sum_pos (fun i _ => hY0 (xs i)) (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hN))) hN_pos
    exact mul_le_mul_of_nonneg_left (Real.log_le_sub_one_of_pos hu_pos) (iidLaw_nonneg N hp0 xs)
  have hsum_le : ∑ xs : Fin N → α, iidLaw N p xs * Real.log ((∑ i : Fin N, Y (xs i)) / (N : ℝ))
      ≤ ∑ xs : Fin N → α, iidLaw N p xs * ((∑ i : Fin N, Y (xs i)) / (N : ℝ) - 1) :=
    Finset.sum_le_sum fun xs _ => hpt xs
  -- Compute exact expectation of (∑ Y(xs i)) / N under iidLaw N p: equals E_p[Y] = 1!
  obtain ⟨M, rfl⟩ := Nat.exists_eq_succ_of_ne_zero (Nat.ne_of_gt hN)
  have hexp_coord : ∀ i : Fin (M + 1), ∑ xs : Fin (M + 1) → α, iidLaw (M + 1) p xs * Y (xs i) = finMean p Y := by
    intro i
    let e : (Fin (M + 1) → α) ≃ α × (Fin M → α) :=
      { toFun := fun xs => (xs i, fun j => xs (i.succAbove j))
        invFun := fun ag => i.insertNth ag.1 ag.2
        left_inv := fun xs => by
          ext k
          exact i.succAboveCases (by simp) (fun j => by simp) k
        right_inv := fun ⟨a, g⟩ => by
          ext
          · simp
          · simp }
    rw [← Equiv.sum_comp e.symm, Fintype.sum_prod_type]
    have hfactor : ∀ (a : α) (g : Fin M → α),
        iidLaw (M + 1) p (e.symm (a, g)) * Y (e.symm (a, g) i)
          = (p a * Y a) * iidLaw M p g := by
      intro a g
      have hprod_eq : iidLaw (M + 1) p (e.symm (a, g)) = p a * iidLaw M p g := by
        unfold iidLaw
        dsimp only [e, Equiv.coe_fn_symm_mk]
        rw [Fin.prod_univ_succAbove _ i]
        simp
      have hi_eq : e.symm (a, g) i = a := by simp [e]
      rw [hprod_eq, hi_eq]; ring
    simp_rw [hfactor, ← Finset.mul_sum, iidLaw_sum_eq_one M hp1, mul_one]; rfl
  have hrhs_zero : ∑ xs : Fin (M + 1) → α,
      iidLaw (M + 1) p xs * ((∑ i : Fin (M + 1), Y (xs i)) / ((M + 1 : ℕ) : ℝ) - 1) = 0 := by
    have hrew : ∀ xs : Fin (M + 1) → α,
        iidLaw (M + 1) p xs * ((∑ i : Fin (M + 1), Y (xs i)) / ((M + 1 : ℕ) : ℝ) - 1)
          = (∑ i : Fin (M + 1), iidLaw (M + 1) p xs * Y (xs i)) / ((M + 1 : ℕ) : ℝ)
            - iidLaw (M + 1) p xs := fun xs => by
      rw [← Finset.mul_sum]; ring
    simp_rw [hrew, Finset.sum_sub_distrib, ← Finset.sum_div, iidLaw_sum_eq_one (M + 1) hp1]
    rw [Finset.sum_comm]
    simp_rw [hexp_coord, hY1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
      mul_one, div_self (ne_of_gt hN_pos), sub_self]
  unfold jarzBias
  linarith

/-- **Theorem 6b (Exact 1-sample Jarzynski bias = dissipated work = KL)**:
For `N = 1`, `jarzBias 1 p Y = -E_p[ln Y]`; when `Y(x) = q(x) / p(x)` (Boltzmann importance
weight `e^{-β(ΔU - ΔF)}`), `jarzBias 1 p (q / p) = KL(p ‖ q)`. -/
theorem jarzynski_bias_one_sample {α : Type*} [Fintype α] (p q : α → ℝ) :
    jarzBias 1 p (fun x => q x / p x) = finKL p q := by
  unfold jarzBias iidLaw finKL
  let e : (Fin 1 → α) ≃ α := Equiv.funUnique (Fin 1) α
  rw [← Equiv.sum_comp e.symm, ← Finset.sum_neg_distrib]
  refine Finset.sum_congr rfl fun x _ => ?_
  have h0 : e.symm x 0 = x := rfl
  simp only [Fin.prod_univ_one, Fin.sum_univ_one, Nat.cast_one, div_one, h0]
  have hinv : Real.log (q x / p x) = -Real.log (p x / q x) := by
    rw [← Real.log_inv, inv_div]
  rw [hinv]; ring

/-- **Theorem 6c (Exact non-asymptotic leave-one-out monotone decay of Jarzynski/FEP bias)**:
For EVERY `N ≥ 1`, EVERY base distribution `p`, and EVERY positive importance weight `Y : α → ℝ`:
`jarzBias (N + 1) p Y ≤ jarzBias N p Y`.
Requires zero sub-Gaussian, moment, or parametric assumptions on `Y`. -/
theorem jarzynski_bias_monotone {α : Type*} [Fintype α] {N : ℕ} (hN : 0 < N)
    {p Y : α → ℝ} (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1) (hY0 : ∀ x, 0 < Y x) :
    jarzBias (N + 1) p Y ≤ jarzBias N p Y := by
  have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr hN
  have hN1_pos : (0 : ℝ) < ((N + 1 : ℕ) : ℝ) := Nat.cast_pos.mpr (Nat.succ_pos N)
  -- Leave-one-out average of xs : Fin (N+1) → α omitting coordinate k
  let looAvg : (Fin (N + 1) → α) → Fin (N + 1) → ℝ :=
    fun xs k => (∑ j : Fin N, Y (xs (k.succAbove j))) / (N : ℝ)
  have hloo_pos : ∀ xs k, 0 < looAvg xs k := fun xs k =>
    div_pos (Finset.sum_pos (fun j _ => hY0 _) (Finset.univ_nonempty_iff.mpr (Fin.pos_iff_nonempty.mp hN))) hN_pos
  -- Identity: ((∑ i, Y (xs i)) / (N + 1)) = ∑ k, (1 / (N + 1)) * looAvg xs k
  have havg_eq : ∀ xs : Fin (N + 1) → α,
      (∑ i : Fin (N + 1), Y (xs i)) / ((N + 1 : ℕ) : ℝ)
        = ∑ k : Fin (N + 1), (1 / ((N + 1 : ℕ) : ℝ)) * looAvg xs k := by
    intro xs
    have hsum_loo : ∑ k : Fin (N + 1), ∑ j : Fin N, Y (xs (k.succAbove j))
        = (N : ℝ) * ∑ i : Fin (N + 1), Y (xs i) := by
      have hterm : ∀ k : Fin (N + 1),
          ∑ j : Fin N, Y (xs (k.succAbove j)) = (∑ i : Fin (N + 1), Y (xs i)) - Y (xs k) := fun k => by
        have h := Fin.sum_univ_succAbove (fun i => Y (xs i)) k
        linarith
      simp_rw [hterm, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, Nat.cast_succ]
      ring
    dsimp only [looAvg]
    rw [← Finset.mul_sum, ← Finset.sum_div, hsum_loo]
    field_simp [ne_of_gt hN_pos, ne_of_gt hN1_pos]
  -- Pointwise Jensen on concave `Real.log` via `log(u / M) ≤ u / M - 1`
  have hlog_ge : ∀ xs : Fin (N + 1) → α,
      ∑ k : Fin (N + 1), (1 / ((N + 1 : ℕ) : ℝ)) * Real.log (looAvg xs k)
        ≤ Real.log ((∑ i : Fin (N + 1), Y (xs i)) / ((N + 1 : ℕ) : ℝ)) := by
    intro xs
    set M := (∑ i : Fin (N + 1), Y (xs i)) / ((N + 1 : ℕ) : ℝ)
    have hM_pos : 0 < M :=
      div_pos (Finset.sum_pos (fun i _ => hY0 _) Finset.univ_nonempty) hN1_pos
    have hpt : ∀ k : Fin (N + 1),
        (1 / ((N + 1 : ℕ) : ℝ)) * (Real.log (looAvg xs k) - Real.log M)
          ≤ (1 / ((N + 1 : ℕ) : ℝ)) * (looAvg xs k / M - 1) := by
      intro k
      have hlog := Real.log_le_sub_one_of_pos (div_pos (hloo_pos xs k) hM_pos)
      rw [Real.log_div (ne_of_gt (hloo_pos xs k)) (ne_of_gt hM_pos)] at hlog
      exact mul_le_mul_of_nonneg_left hlog (by positivity)
    have hsum_le := Finset.sum_le_sum fun k (_ : k ∈ Finset.univ) => hpt k
    have hlhs : ∑ k : Fin (N + 1), (1 / ((N + 1 : ℕ) : ℝ)) * (Real.log (looAvg xs k) - Real.log M)
        = (∑ k : Fin (N + 1), (1 / ((N + 1 : ℕ) : ℝ)) * Real.log (looAvg xs k)) - Real.log M := by
      simp_rw [mul_sub, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul, ← mul_assoc, mul_one_div_cancel (ne_of_gt hN1_pos), one_mul]
    have hrhs : ∑ k : Fin (N + 1), (1 / ((N + 1 : ℕ) : ℝ)) * (looAvg xs k / M - 1) = 0 := by
      have h1 : ∀ k, (1 / ((N + 1 : ℕ) : ℝ)) * (looAvg xs k / M - 1)
          = ((1 / ((N + 1 : ℕ) : ℝ)) * looAvg xs k) / M - 1 / ((N + 1 : ℕ) : ℝ) := fun k => by ring
      have hsum_loo_eq : (∑ k : Fin (N + 1), (1 / ((N + 1 : ℕ) : ℝ)) * looAvg xs k) / M = 1 := by
        rw [← havg_eq xs]; exact div_self (ne_of_gt hM_pos)
      simp_rw [h1]
      rw [Finset.sum_sub_distrib, ← Finset.sum_div, hsum_loo_eq,
        Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_one_div_cancel (ne_of_gt hN1_pos), sub_self]
    linarith
  -- Integrate each leave-one-out term k over iidLaw (N + 1) p: identically equals -jarzBias N p Y!
  have hloo_exp : ∀ k : Fin (N + 1),
      ∑ xs : Fin (N + 1) → α, iidLaw (N + 1) p xs * Real.log (looAvg xs k)
        = -jarzBias N p Y := by
    intro k
    let e : (Fin (N + 1) → α) ≃ α × (Fin N → α) :=
      { toFun := fun xs => (xs k, fun j => xs (k.succAbove j))
        invFun := fun ag => k.insertNth ag.1 ag.2
        left_inv := fun xs => by
          ext i
          exact k.succAboveCases (by simp) (fun j => by simp) i
        right_inv := fun ⟨a, g⟩ => by
          ext
          · simp
          · simp }
    rw [← Equiv.sum_comp e.symm, Fintype.sum_prod_type]
    have hfactor : ∀ (a : α) (g : Fin N → α),
        iidLaw (N + 1) p (e.symm (a, g)) * Real.log (looAvg (e.symm (a, g)) k)
          = p a * (iidLaw N p g * Real.log ((∑ j : Fin N, Y (g j)) / (N : ℝ))) := by
      intro a g
      have hprod_eq : iidLaw (N + 1) p (e.symm (a, g)) = p a * iidLaw N p g := by
        unfold iidLaw
        dsimp only [e, Equiv.coe_fn_symm_mk]
        rw [Fin.prod_univ_succAbove _ k]
        simp
      have hloo_eq : looAvg (e.symm (a, g)) k = (∑ j : Fin N, Y (g j)) / (N : ℝ) := by
        dsimp only [looAvg, e, Equiv.coe_fn_symm_mk]; simp
      rw [hprod_eq, hloo_eq]; ring
    simp_rw [hfactor, ← Finset.mul_sum, ← Finset.sum_mul, hp1, one_mul]
    unfold jarzBias; ring
  -- Combine by summing over xs : Fin (N + 1) → α
  have hmain : -jarzBias N p Y
      ≤ ∑ xs : Fin (N + 1) → α, iidLaw (N + 1) p xs * Real.log ((∑ i : Fin (N + 1), Y (xs i)) / ((N + 1 : ℕ) : ℝ)) := by
    calc -jarzBias N p Y
        = ∑ k : Fin (N + 1), (1 / ((N + 1 : ℕ) : ℝ)) * (-jarzBias N p Y) := by
            rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, ← mul_assoc,
              mul_one_div_cancel (ne_of_gt hN1_pos), one_mul]
      _ = ∑ k : Fin (N + 1), (1 / ((N + 1 : ℕ) : ℝ))
            * (∑ xs : Fin (N + 1) → α, iidLaw (N + 1) p xs * Real.log (looAvg xs k)) := by
            refine Finset.sum_congr rfl fun k _ => by rw [hloo_exp k]
      _ = ∑ xs : Fin (N + 1) → α, iidLaw (N + 1) p xs
            * (∑ k : Fin (N + 1), (1 / ((N + 1 : ℕ) : ℝ)) * Real.log (looAvg xs k)) := by
            simp_rw [Finset.mul_sum]
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl fun xs _ => ?_
            refine Finset.sum_congr rfl fun k _ => by ring
      _ ≤ ∑ xs : Fin (N + 1) → α, iidLaw (N + 1) p xs
            * Real.log ((∑ i : Fin (N + 1), Y (xs i)) / ((N + 1 : ℕ) : ℝ)) :=
            Finset.sum_le_sum fun xs _ =>
              mul_le_mul_of_nonneg_left (hlog_ge xs) (iidLaw_nonneg (N + 1) hp0 xs)
  unfold jarzBias at hmain ⊢
  linarith

/-! ### Part 3: Exact Thermodynamic Integration (TI) & Multi-Window Alchemical Staging Collapse -/

/-- **Theorem 7 (Thermodynamic integration, Helmholtz concavity, & multi-window alchemical staging)**:
Along the linear alchemical Hamiltonian `U_λ(x) = U₀(x) + λ (U₁(x) - U₀(x))` with Boltzmann
ensemble `P_λ` and free energy `F(λ) = helmholtzF β U_λ`:
1. `F'(λ) = E_{P_λ}[ΔU]` and `F''(λ) = -β Var_{P_λ}(ΔU) ≤ 0` (exact concavity of `F`),
2. Exact Thermodynamic Integration: `F(1) - F(0) = ∫ λ in 0..1, E_{P_λ}[ΔU]`,
3. If `Var_{P_λ}(β ΔU) ≤ V` on `[λ₁, λ₂]` (`λ₁ ≤ λ₂`), then the single-window KL obeys
   `KL(P_{λ₂} ‖ P_{λ₁}) ≤ (1/2) V (λ₂ - λ₁)²`,
4. Across `M ≥ 1` stages with steps `δ : Fin M → ℝ` (`∑ δ_k = 1`), the SURROGATE total staging
   KL bound `(1/2) V ∑ δ_k²` satisfies `≥ V / (2 M)`, with equality iff `δ_k = 1/M` for all `k`
   (when `V > 0`). This is optimality and uniqueness of equal spacing for the surrogate
   objective only; the true total KL is not shown to be minimized by equal spacing. -/
theorem alchemical_ti_and_staging {α : Type*} [Fintype α] [Nonempty α] {β : ℝ} (hβ : 0 < β)
    (U₀ U₁ : α → ℝ) :
    let ΔU : α → ℝ := fun x => U₁ x - U₀ x
    let Ulam : ℝ → α → ℝ := fun l x => U₀ x + l * ΔU x
    let Plam : ℝ → α → ℝ := fun l => boltzPMF β (Ulam l)
    let Flam : ℝ → ℝ := fun l => helmholtzF β (Ulam l)
    (∀ l : ℝ, HasDerivAt Flam (finMean (Plam l) ΔU) l)
      ∧ (∀ l : ℝ, HasDerivAt (fun t => finMean (Plam t) ΔU) (-β * finVar (Plam l) ΔU) l)
      ∧ (Flam 1 - Flam 0 = ∫ l in (0 : ℝ)..1, finMean (Plam l) ΔU)
      ∧ (∀ l₁ l₂ V : ℝ, l₁ ≤ l₂ → (∀ l ∈ Set.Icc l₁ l₂, finVar (Plam l) (fun x => β * ΔU x) ≤ V) →
            finKL (Plam l₂) (Plam l₁) ≤ (1 / 2) * V * (l₂ - l₁) ^ 2)
      ∧ (∀ (M : ℕ), 0 < M → ∀ (V : ℝ), 0 ≤ V → ∀ (δ : Fin M → ℝ), ∑ k : Fin M, δ k = 1 →
            (1 / 2) * V / (M : ℝ) ≤ ∑ k : Fin M, (1 / 2) * V * δ k ^ 2
              ∧ (0 < V → (∑ k : Fin M, (1 / 2) * V * δ k ^ 2 = (1 / 2) * V / (M : ℝ)
                  ↔ ∀ k, δ k = 1 / (M : ℝ)))) := by
  intro ΔU Ulam Plam Flam
  -- Notice Plam l = gibbsTilt (boltzPMF β U₀) (fun x => -β * ΔU x) l!
  let P₀ := boltzPMF β U₀
  let g : α → ℝ := fun x => -β * ΔU x
  have hP₀_pos : ∀ x, 0 < P₀ x := boltzPMF_pos β U₀
  have hP₀_sum : ∑ x, P₀ x = 1 := boltzPMF_sum β U₀
  have hPlam_eq : ∀ l, Plam l = gibbsTilt P₀ g l := by
    intro l; ext x
    dsimp only [Plam, Ulam, P₀, g]; unfold boltzPMF gibbsTilt finMGF
    have hZ₀ : partFn β U₀ ≠ 0 := ne_of_gt (partFn_pos β U₀)
    have hnum : Real.exp (-β * U₀ x) / partFn β U₀ * Real.exp (l * (-β * ΔU x))
        = Real.exp (-β * (U₀ x + l * ΔU x)) / partFn β U₀ := by
      rw [div_mul_eq_mul_div, ← Real.exp_add]; congr 2; ring
    have hden : ∑ y, Real.exp (-β * U₀ y) / partFn β U₀ * Real.exp (l * (-β * ΔU y))
        = partFn β (Ulam l) / partFn β U₀ := by
      unfold partFn; dsimp only [Ulam]; rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun y _ => by rw [div_mul_eq_mul_div, ← Real.exp_add]; congr 2; ring
    dsimp only
    rw [hnum, hden, div_div_div_cancel_right₀ hZ₀]
  have hFlam_eq : ∀ l, Flam l = helmholtzF β U₀ - (1 / β) * finCGF P₀ g l := by
    intro l
    dsimp only [Flam, Ulam, P₀, g]; unfold helmholtzF finCGF finMGF boltzPMF partFn
    have hZ₀ : 0 < partFn β U₀ := partFn_pos β U₀
    have hZl : 0 < partFn β (Ulam l) := partFn_pos β (Ulam l)
    have hM : ∑ y, Real.exp (-β * U₀ y) / partFn β U₀ * Real.exp (l * (-β * ΔU y))
        = partFn β (Ulam l) / partFn β U₀ := by
      unfold partFn; dsimp only [Ulam]; rw [Finset.sum_div]
      refine Finset.sum_congr rfl fun y _ => by rw [div_mul_eq_mul_div, ← Real.exp_add]; congr 2; ring
    change -(1 / β) * Real.log (partFn β (Ulam l))
      = -(1 / β) * Real.log (partFn β U₀)
        - (1 / β) * Real.log (∑ y, Real.exp (-β * U₀ y) / partFn β U₀ * Real.exp (l * (-β * ΔU y)))
    rw [hM, Real.log_div (ne_of_gt hZl) (ne_of_gt hZ₀)]
    ring
  -- 1. F'(l) = E_{P_l}[ΔU]
  have hF_deriv : ∀ l : ℝ, HasDerivAt Flam (finMean (Plam l) ΔU) l := by
    intro l
    have hfd := (gibbs_fluctuation_dissipation (g := g) (u := ΔU) hP₀_pos hP₀_sum l).1
    have hfun : Flam = fun t => helmholtzF β U₀ - (1 / β) * finCGF P₀ g t := funext hFlam_eq
    rw [hfun]
    convert (hfd.const_mul (1 / β)).const_sub (helmholtzF β U₀) using 1
    rw [hPlam_eq l]
    unfold finMean; dsimp only [g]
    have hmul : ∑ x, gibbsTilt P₀ (fun y => -β * ΔU y) l x * (-β * ΔU x)
        = -β * ∑ x, gibbsTilt P₀ (fun y => -β * ΔU y) l x * ΔU x := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x _ => by ring
    rw [hmul]; field_simp [ne_of_gt hβ]
  -- 2. (d/dl) E_{P_l}[ΔU] = -β Var_{P_l}(ΔU)
  have hU_deriv : ∀ l : ℝ, HasDerivAt (fun t => finMean (Plam t) ΔU) (-β * finVar (Plam l) ΔU) l := by
    intro l
    have hfd := (gibbs_fluctuation_dissipation (g := g) (u := ΔU) hP₀_pos hP₀_sum l).2.1
    have hfun : (fun t => finMean (Plam t) ΔU) = fun t => finMean (gibbsTilt P₀ g t) ΔU :=
      funext fun t => by rw [hPlam_eq t]
    rw [hfun]
    convert hfd using 1
    rw [hPlam_eq l]
    unfold finCov finVar finMean; dsimp only [g]
    have hm : ∑ x, gibbsTilt P₀ (fun y => -β * ΔU y) l x * (-β * ΔU x)
        = -β * ∑ x, gibbsTilt P₀ (fun y => -β * ΔU y) l x * ΔU x := by
      rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x _ => by ring
    rw [hm, Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => by ring
  -- 3. Exact Thermodynamic Integration via FTC
  have hti : Flam 1 - Flam 0 = ∫ l in (0 : ℝ)..1, finMean (Plam l) ΔU := by
    have hcont : Continuous (fun l => finMean (Plam l) ΔU) :=
      continuous_iff_continuousAt.mpr fun l => (hU_deriv l).continuousAt
    exact (intervalIntegral.integral_eq_sub_of_hasDerivAt
      (fun l _ => hF_deriv l) (hcont.intervalIntegrable 0 1)).symm
  -- 4. Per-window KL bound: KL(P_{l₂} ‖ P_{l₁}) ≤ (1/2) V (l₂ - l₁)² via MVT on shifted curve
  have hkl_win : ∀ l₁ l₂ V : ℝ, l₁ ≤ l₂ →
      (∀ l ∈ Set.Icc l₁ l₂, finVar (Plam l) (fun x => β * ΔU x) ≤ V) →
      finKL (Plam l₂) (Plam l₁) ≤ (1 / 2) * V * (l₂ - l₁) ^ 2 := by
    intro l₁ l₂ V hl hV
    rcases eq_or_lt_of_le hl with rfl | hlt
    · have hzero : finKL (Plam l₁) (Plam l₁) = 0 := by
        unfold finKL
        exact Finset.sum_eq_zero fun x _ => by
          rw [div_self (ne_of_gt (boltzPMF_pos β (Ulam l₁) x)), Real.log_one, mul_zero]
      rw [hzero]; simp
    · -- Parameterize s ↦ Plam (l₁ + s) = gibbsTilt (Plam l₁) g s!
      have hshift : ∀ s : ℝ, Plam (l₁ + s) = gibbsTilt (Plam l₁) g s := by
        intro s; ext x
        dsimp only [Plam, Ulam, g]; unfold boltzPMF gibbsTilt finMGF
        have hZ1 : partFn β (Ulam l₁) ≠ 0 := ne_of_gt (partFn_pos β (Ulam l₁))
        have hnum : Real.exp (-β * (U₀ x + l₁ * ΔU x)) / partFn β (Ulam l₁) * Real.exp (s * (-β * ΔU x))
            = Real.exp (-β * (U₀ x + (l₁ + s) * ΔU x)) / partFn β (Ulam l₁) := by
          rw [div_mul_eq_mul_div, ← Real.exp_add]; congr 2; ring
        have hden : ∑ y, Real.exp (-β * (U₀ y + l₁ * ΔU y)) / partFn β (Ulam l₁) * Real.exp (s * (-β * ΔU y))
            = partFn β (Ulam (l₁ + s)) / partFn β (Ulam l₁) := by
          unfold partFn; dsimp only [Ulam]; rw [Finset.sum_div]
          refine Finset.sum_congr rfl fun y _ => by
            rw [div_mul_eq_mul_div, ← Real.exp_add]; congr 2; ring
        dsimp only [Ulam]
        rw [hnum, hden, div_div_div_cancel_right₀ hZ1]
      let φ : ℝ → ℝ := fun s => (1 / 2) * V * s ^ 2 - finKL (gibbsTilt (Plam l₁) g s) (Plam l₁)
      have hφ_deriv : ∀ s : ℝ, HasDerivAt φ
          (V * s - s * finVar (gibbsTilt (Plam l₁) g s) g) s := fun s => by
        have h1 : HasDerivAt (fun t : ℝ => (1 / 2) * V * t ^ 2) (V * s) s := by
          have := ((hasDerivAt_pow 2 s).const_mul ((1 / 2) * V))
          convert this using 1; ring
        have h2 := (gibbs_fluctuation_dissipation (g := g) (u := g)
          (boltzPMF_pos β (Ulam l₁)) (boltzPMF_sum β (Ulam l₁)) s).2.2.2
        exact h1.sub h2
      have hφ0 : φ 0 = 0 := by
        dsimp only [φ]
        rw [gibbsTilt_zero (boltzPMF_sum β (Ulam l₁))]
        have hz : finKL (Plam l₁) (Plam l₁) = 0 := by
          unfold finKL
          exact Finset.sum_eq_zero fun x _ => by
            rw [div_self (ne_of_gt (boltzPMF_pos β (Ulam l₁) x)), Real.log_one, mul_zero]
        rw [hz]; ring
      have hcont : ContinuousOn φ (Set.Icc 0 (l₂ - l₁)) := fun s _ =>
        (hφ_deriv s).continuousAt.continuousWithinAt
      have hdiff : DifferentiableOn ℝ φ (Set.Ioo 0 (l₂ - l₁)) := fun s _ =>
        (hφ_deriv s).differentiableAt.differentiableWithinAt
      obtain ⟨c, hc_mem, hc_eq⟩ := exists_deriv_eq_slope φ (sub_pos.mpr hlt) hcont hdiff
      have hdc : deriv φ c = V * c - c * finVar (gibbsTilt (Plam l₁) g c) g := (hφ_deriv c).deriv
      have hvar_neg : finVar (Plam (l₁ + c)) g = finVar (Plam (l₁ + c)) (fun x => β * ΔU x) := by
        unfold finVar finMean; dsimp only [g]
        have hm : ∑ x, Plam (l₁ + c) x * (-β * ΔU x) = -(∑ x, Plam (l₁ + c) x * (β * ΔU x)) := by
          rw [← Finset.sum_neg_distrib]; refine Finset.sum_congr rfl fun x _ => by ring
        rw [hm]
        refine Finset.sum_congr rfl fun x _ => by ring
      have hc_in : l₁ + c ∈ Set.Icc l₁ l₂ := ⟨by linarith [hc_mem.1], by linarith [hc_mem.2]⟩
      have hVc : finVar (gibbsTilt (Plam l₁) g c) g ≤ V := by
        rw [← hshift c, hvar_neg]; exact hV (l₁ + c) hc_in
      have hdc_nn : 0 ≤ deriv φ c := by
        rw [hdc]
        have : c * finVar (gibbsTilt (Plam l₁) g c) g ≤ c * V :=
          mul_le_mul_of_nonneg_left hVc (le_of_lt hc_mem.1)
        linarith
      rw [hφ0, sub_zero, sub_zero] at hc_eq
      have hφ_nn : 0 ≤ φ (l₂ - l₁) := by
        have hdiv_nn : 0 ≤ φ (l₂ - l₁) / (l₂ - l₁) := by linarith
        exact (div_nonneg_iff.mp hdiv_nn).elim (fun h => h.1) (fun h => by linarith)
      dsimp only [φ] at hφ_nn
      have hend : gibbsTilt (Plam l₁) g (l₂ - l₁) = Plam l₂ := by
        rw [← hshift (l₂ - l₁)]; congr 1; ring
      rw [hend] at hφ_nn
      linarith
  -- 5. Equal-spacing optimality and uniqueness for the surrogate bound (1/2) V ∑ δ_k²
  have hstage : ∀ (M : ℕ), 0 < M → ∀ (V : ℝ), 0 ≤ V → ∀ (δ : Fin M → ℝ), ∑ k : Fin M, δ k = 1 →
      (1 / 2) * V / (M : ℝ) ≤ ∑ k : Fin M, (1 / 2) * V * δ k ^ 2
        ∧ (0 < V → (∑ k : Fin M, (1 / 2) * V * δ k ^ 2 = (1 / 2) * V / (M : ℝ)
            ↔ ∀ k, δ k = 1 / (M : ℝ))) := by
    intro M hM V hV δ hδ
    have hM_pos : (0 : ℝ) < (M : ℝ) := Nat.cast_pos.mpr hM
    -- ∑ δ² = 1/M + ∑ (δ - 1/M)²
    have hid : ∑ k : Fin M, δ k ^ 2 = 1 / (M : ℝ) + ∑ k : Fin M, (δ k - 1 / (M : ℝ)) ^ 2 := by
      have hexp : ∑ k : Fin M, (δ k - 1 / (M : ℝ)) ^ 2
          = ∑ k : Fin M, δ k ^ 2 - 2 * (1 / (M : ℝ)) * ∑ k : Fin M, δ k
            + (M : ℝ) * (1 / (M : ℝ)) ^ 2 := by
        have hk : ∀ k : Fin M, (δ k - 1 / (M : ℝ)) ^ 2
            = δ k ^ 2 - (2 * (1 / (M : ℝ))) * δ k + (1 / (M : ℝ)) ^ 2 := fun k => by ring
        rw [Finset.sum_congr rfl (fun k _ => hk k), Finset.sum_add_distrib, Finset.sum_sub_distrib,
          ← Finset.mul_sum]
        simp
      rw [hexp, hδ]
      field_simp
      ring
    have hsq_nn : 0 ≤ ∑ k : Fin M, (δ k - 1 / (M : ℝ)) ^ 2 :=
      Finset.sum_nonneg fun k _ => sq_nonneg _
    have hfac : ∑ k : Fin M, (1 / 2) * V * δ k ^ 2 = (1 / 2) * V * ∑ k : Fin M, δ k ^ 2 := by
      rw [Finset.mul_sum]
    refine ⟨?_, fun hVpos => ?_⟩
    · rw [hfac, hid]
      have : (1 / 2) * V * (1 / (M : ℝ)) = (1 / 2) * V / (M : ℝ) := by ring
      nlinarith [mul_nonneg (show 0 ≤ (1 / 2) * V by positivity) hsq_nn]
    · rw [hfac, hid]
      have h1 : (1 / 2) * V * (1 / (M : ℝ)) = (1 / 2) * V / (M : ℝ) := by ring
      constructor
      · intro heq
        have hz : (1 / 2) * V * ∑ k : Fin M, (δ k - 1 / (M : ℝ)) ^ 2 = 0 := by
          rw [mul_add, h1] at heq; linarith
        have hz2 : ∑ k : Fin M, (δ k - 1 / (M : ℝ)) ^ 2 = 0 := by
          rcases mul_eq_zero.mp hz with h | h
          · exact absurd h (by positivity)
          · exact h
        intro k
        have := (Finset.sum_eq_zero_iff_of_nonneg (fun k _ => sq_nonneg (δ k - 1 / (M : ℝ)))).mp
          hz2 k (Finset.mem_univ k)
        have := pow_eq_zero_iff (two_ne_zero) |>.mp this
        linarith
      · intro hk
        have : ∑ k : Fin M, (δ k - 1 / (M : ℝ)) ^ 2 = 0 :=
          Finset.sum_eq_zero fun k _ => by rw [hk k]; ring
        rw [this, mul_add, h1]; ring
  exact ⟨hF_deriv, hU_deriv, hti, hkl_win, hstage⟩

end Solved.Physics.Jarzynski
