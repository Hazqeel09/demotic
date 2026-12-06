import Formal.Stats.Divergence
import Formal.Stats.GoodhartBounds
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic

/-!
# Conformational pre-organization, rigidification, and CS kinetics: formal statements

Lean 4 / Mathlib statements for finite Boltzmann conformational ensembles and a three-state
conformational-selection (CS) scheme. These are re-derivations of known results; see
`results/preorganization-binding-barriers/PROOF.md` for attributions (Gibbs variational principle,
Mobley-Dill 2009 on strain and entropy in binding, Vogt-Di Cera 2012 on the sign of `dk_obs/d[L]`
in conformational selection, Hammes-Chang-Oas 2009 on pathway flux).

1. `reorganization_kl_decomp`: `ΔF_bind = E_{P₁}[V] + β⁻¹ KL(P₁ ‖ P₀)` and the strain-entropy
   identity for `β⁻¹ KL(P₁ ‖ P₀)`, with `KL ≥ 0`.
2. `rigidification_gain_and_penalty`: restricting to a subset `A` changes the binding free energy
   by `β⁻¹ ln(p_A / q_A)`; the KL splitting `KL(P₁ ‖ P₀) = ln(1/p_A) + KL(P₁ ‖ P₀^A)` when `P₁`
   is supported on `A`; and `binKL(q_A ‖ p_A) ≤ KL(P₁ ‖ P₀)`.
3. `cs_generator_charpoly`, `csSlowRate_isRoot`: the closed form `csSlowRate` is the smaller
   nonzero root of the characteristic polynomial of the explicit 3x3 rate matrix.
   `cs_relaxation_tricotomy`: dependence of that root on `c` according to `k_off` versus `k₁`.
4. `series_pathway_ratio_crossover`: crossover of the ratio of two series-pathway rates in a
   simplified model (see its docstring); this is not Hammes-Chang-Oas's general flux expression.
5. `reorganization_variance_ceiling`: `β⁻¹ KL(P₁ ‖ P₀) ≤ β σ_V² / 2` when `Var_{P_λ}(V) ≤ σ_V²`
   for all `λ ∈ [0,1]` (thermodynamic-integration bound).
-/

open scoped BigOperators

namespace Solved.Biophysics.Preorg

open Solved.Stats Solved.Stats.Goodhart

/-! ### Part 1: Conformational Reorganization & Subspace Rigidification Conservation Laws -/

/-- Partition function `Z(E, β) = ∑ x, exp(-β E(x))`. -/
noncomputable def partFn {α : Type*} [Fintype α] (E : α → ℝ) (β : ℝ) : ℝ :=
  ∑ x, Real.exp (-β * E x)

/-- Boltzmann distribution `P(E, β)(x) = exp(-β E(x)) / Z(E, β)`. -/
noncomputable def boltzDist {α : Type*} [Fintype α] (E : α → ℝ) (β : ℝ) (x : α) : ℝ :=
  Real.exp (-β * E x) / partFn E β

/-- Helmholtz free energy `F(E, β) = -β⁻¹ ln Z(E, β)`. -/
noncomputable def freeEnergy {α : Type*} [Fintype α] (E : α → ℝ) (β : ℝ) : ℝ :=
  -(1 / β) * Real.log (partFn E β)

/-- Shannon entropy `H(p) = -∑ x, p x * ln(p x)`. -/
noncomputable def shannonEnt {α : Type*} [Fintype α] (p : α → ℝ) : ℝ :=
  -∑ x, p x * Real.log (p x)

private lemma partFn_pos {α : Type*} [Fintype α] [Nonempty α] (E : α → ℝ) (β : ℝ) :
    0 < partFn E β := by
  obtain ⟨x₀⟩ := ‹Nonempty α›
  unfold partFn
  exact Finset.sum_pos' (fun x _ => le_of_lt (Real.exp_pos _))
    ⟨x₀, Finset.mem_univ x₀, Real.exp_pos _⟩

private lemma boltzDist_pos {α : Type*} [Fintype α] [Nonempty α] (E : α → ℝ) (β : ℝ) (x : α) :
    0 < boltzDist E β x :=
  div_pos (Real.exp_pos _) (partFn_pos E β)

private lemma boltzDist_sum {α : Type*} [Fintype α] [Nonempty α] (E : α → ℝ) (β : ℝ) :
    ∑ x, boltzDist E β x = 1 := by
  unfold boltzDist
  rw [← Finset.sum_div]
  exact div_self (ne_of_gt (partFn_pos E β))

/-- **Theorem 1 (Exact conformational reorganization KL & strain–entropy decomposition)**:
For unbound energy `E₀`, binding interaction energy `V`, and `β > 0`, let `P₀ = boltzDist E₀ β`
and `P₁ = boltzDist (E₀ + V) β`. Then:
1. `F(E₀ + V, β) - F(E₀, β) = E_{P₁}[V] + β⁻¹ KL(P₁ ‖ P₀)`,
2. `β⁻¹ KL(P₁ ‖ P₀) = (E_{P₁}[E₀] - E_{P₀}[E₀]) + β⁻¹ (H(P₀) - H(P₁))` (exact strain–entropy
   conservation law),
3. `0 ≤ β⁻¹ KL(P₁ ‖ P₀)`. -/
theorem reorganization_kl_decomp {α : Type*} [Fintype α] [Nonempty α]
    (E₀ V : α → ℝ) {β : ℝ} (hβ : 0 < β) :
    let E₁ : α → ℝ := fun x => E₀ x + V x
    let P₀ := boltzDist E₀ β
    let P₁ := boltzDist E₁ β
    freeEnergy E₁ β - freeEnergy E₀ β = finMean P₁ V + (1 / β) * finKL P₁ P₀
      ∧ (1 / β) * finKL P₁ P₀
          = (finMean P₁ E₀ - finMean P₀ E₀) + (1 / β) * (shannonEnt P₀ - shannonEnt P₁)
      ∧ 0 ≤ (1 / β) * finKL P₁ P₀ := by
  intro E₁ P₀ P₁
  have hZ0 : 0 < partFn E₀ β := partFn_pos E₀ β
  have hZ1 : 0 < partFn E₁ β := partFn_pos E₁ β
  have hP0_sum : ∑ x, P₀ x = 1 := boltzDist_sum E₀ β
  have hP1_sum : ∑ x, P₁ x = 1 := boltzDist_sum E₁ β
  have hlog_ratio : ∀ x, Real.log (P₁ x / P₀ x) = -β * V x - Real.log (partFn E₁ β) + Real.log (partFn E₀ β) := by
    intro x
    have hdiv : P₁ x / P₀ x = Real.exp (-β * V x) * (partFn E₀ β / partFn E₁ β) := by
      dsimp only [P₁, P₀, boltzDist, E₁]
      have hexp : Real.exp (-β * (E₀ x + V x)) = Real.exp (-β * E₀ x) * Real.exp (-β * V x) := by
        rw [← Real.exp_add]; congr 1; ring
      rw [hexp]
      field_simp [ne_of_gt hZ0, ne_of_gt hZ1, ne_of_gt (Real.exp_pos (-β * E₀ x))]
    rw [hdiv, Real.log_mul (ne_of_gt (Real.exp_pos _)) (ne_of_gt (div_pos hZ0 hZ1)),
      Real.log_exp, Real.log_div (ne_of_gt hZ0) (ne_of_gt hZ1)]
    ring
  have hkl_eq : finKL P₁ P₀ = -β * finMean P₁ V - Real.log (partFn E₁ β) + Real.log (partFn E₀ β) := by
    unfold finKL finMean
    simp_rw [hlog_ratio]
    have hpt : ∀ x, P₁ x * (-β * V x - Real.log (partFn E₁ β) + Real.log (partFn E₀ β))
        = -β * (P₁ x * V x) - Real.log (partFn E₁ β) * P₁ x + Real.log (partFn E₀ β) * P₁ x :=
      fun x => by ring
    simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hP1_sum, mul_one]
  have hdecomp : freeEnergy E₁ β - freeEnergy E₀ β = finMean P₁ V + (1 / β) * finKL P₁ P₀ := by
    unfold freeEnergy; rw [hkl_eq]; field_simp [ne_of_gt hβ]; ring
  have hH0 : shannonEnt P₀ = β * finMean P₀ E₀ + Real.log (partFn E₀ β) := by
    unfold shannonEnt finMean
    have hpt : ∀ x, P₀ x * Real.log (P₀ x) = -β * (P₀ x * E₀ x) - Real.log (partFn E₀ β) * P₀ x := by
      intro x; dsimp only [P₀, boltzDist]
      rw [Real.log_div (ne_of_gt (Real.exp_pos _)) (ne_of_gt hZ0), Real.log_exp]; ring
    simp_rw [hpt, Finset.sum_sub_distrib, ← Finset.mul_sum, hP0_sum, mul_one]; ring
  have hkl_ent : finKL P₁ P₀ = β * finMean P₁ E₀ + Real.log (partFn E₀ β) - shannonEnt P₁ := by
    unfold finKL shannonEnt finMean
    have hpt : ∀ x, P₁ x * Real.log (P₁ x / P₀ x)
        = P₁ x * Real.log (P₁ x) + β * (P₁ x * E₀ x) + Real.log (partFn E₀ β) * P₁ x := by
      intro x
      have h1 := Real.log_div (ne_of_gt (boltzDist_pos E₁ β x)) (ne_of_gt (boltzDist_pos E₀ β x))
      have h2 : Real.log (P₀ x) = -β * E₀ x - Real.log (partFn E₀ β) := by
        dsimp only [P₀, boltzDist]
        rw [Real.log_div (ne_of_gt (Real.exp_pos _)) (ne_of_gt hZ0), Real.log_exp]
      rw [h1, h2]; ring
    simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum, hP1_sum, mul_one]; ring
  have hstrain : (1 / β) * finKL P₁ P₀
      = (finMean P₁ E₀ - finMean P₀ E₀) + (1 / β) * (shannonEnt P₀ - shannonEnt P₁) := by
    rw [hkl_ent, hH0]; field_simp [ne_of_gt hβ]; ring
  have hnn : 0 ≤ (1 / β) * finKL P₁ P₀ :=
    mul_nonneg (by positivity)
      (finKL_nonneg (fun x => le_of_lt (boltzDist_pos E₁ β x))
        (fun x => le_of_lt (boltzDist_pos E₀ β x)) hP1_sum hP0_sum
        (fun x _ => boltzDist_pos E₀ β x))
  exact ⟨hdecomp, hstrain, hnn⟩

/-- **Theorem 2 (Exact subspace rigidification / macrocyclization gain-and-penalty law)**:
Restricting a conformational ensemble `α` to a nonempty subset `A : Finset α` with unbound mass
`p_A = ∑_{x ∈ A} P₀(x) > 0` and bound mass `q_A = ∑_{x ∈ A} P₁(x) > 0` yields restricted
binding free energy `ΔF_bind(A) = -β⁻¹ ln(Z₁(A) / Z₀(A))`. Then:
1. **Exact rigidification shift:** `ΔF_bind(A) - ΔF_bind(α) = β⁻¹ ln(p_A / q_A)`,
   so rigidification strictly improves binding (`ΔF_bind(A) < ΔF_bind(α)`) iff `p_A < q_A` and
   strictly hurts binding (over-rigidification penalty!) iff `q_A < p_A`.
2. **Exact residual reorganization conservation:** Letting `P₀^A(x) = P₀(x) / p_A`, when `P₁` is
   supported inside `A`:
   `KL(P₁ ‖ P₀) = ln(1 / p_A) + ∑_{x ∈ A} P₁(x) ln(P₁(x) / P₀^A(x))`.
3. **General binary-KL ceiling:** Whenever `p_A < 1` and `q_A < 1`,
   `binKL q_A p_A ≤ KL(P₁ ‖ P₀)`. -/
theorem rigidification_gain_and_penalty {α : Type*} [Fintype α] [Nonempty α] [DecidableEq α]
    (E₀ V : α → ℝ) {β : ℝ} (hβ : 0 < β) (A : Finset α) (hA : A.Nonempty) :
    let E₁ : α → ℝ := fun x => E₀ x + V x
    let P₀ := boltzDist E₀ β
    let P₁ := boltzDist E₁ β
    let Z₀A := ∑ x ∈ A, Real.exp (-β * E₀ x)
    let Z₁A := ∑ x ∈ A, Real.exp (-β * E₁ x)
    let p_A := ∑ x ∈ A, P₀ x
    let q_A := ∑ x ∈ A, P₁ x
    let ΔF_full := freeEnergy E₁ β - freeEnergy E₀ β
    let ΔF_sub := -(1 / β) * Real.log (Z₁A / Z₀A)
    (ΔF_sub - ΔF_full = (1 / β) * Real.log (p_A / q_A))
      ∧ (ΔF_sub < ΔF_full ↔ p_A < q_A)
      ∧ (∀ (_hsub : ∀ x, x ∉ A → P₁ x = 0),
          finKL P₁ P₀ = Real.log (1 / p_A) + ∑ x ∈ A, P₁ x * Real.log (P₁ x / (P₀ x / p_A)))
      ∧ (p_A < 1 → q_A < 1 → binKL q_A p_A ≤ finKL P₁ P₀) := by
  intro E₁ P₀ P₁ Z₀A Z₁A p_A q_A ΔF_full ΔF_sub
  have hZ0 : 0 < partFn E₀ β := partFn_pos E₀ β
  have hZ1 : 0 < partFn E₁ β := partFn_pos E₁ β
  obtain ⟨x₀, hx₀⟩ := hA
  have hZ0A : 0 < Z₀A :=
    Finset.sum_pos' (fun x _ => le_of_lt (Real.exp_pos _)) ⟨x₀, hx₀, Real.exp_pos _⟩
  have hZ1A : 0 < Z₁A :=
    Finset.sum_pos' (fun x _ => le_of_lt (Real.exp_pos _)) ⟨x₀, hx₀, Real.exp_pos _⟩
  have hpA_eq : p_A = Z₀A / partFn E₀ β := by
    dsimp only [p_A, P₀, boltzDist, Z₀A]; rw [← Finset.sum_div]
  have hqA_eq : q_A = Z₁A / partFn E₁ β := by
    dsimp only [q_A, P₁, boltzDist, Z₁A]; rw [← Finset.sum_div]
  have hpA_pos : 0 < p_A := by rw [hpA_eq]; exact div_pos hZ0A hZ0
  have hqA_pos : 0 < q_A := by rw [hqA_eq]; exact div_pos hZ1A hZ1
  have hshift : ΔF_sub - ΔF_full = (1 / β) * Real.log (p_A / q_A) := by
    dsimp only [ΔF_sub, ΔF_full]; unfold freeEnergy
    have hrat : p_A / q_A = (Z₀A / Z₁A) * (partFn E₁ β / partFn E₀ β) := by
      rw [hpA_eq, hqA_eq]; field_simp [ne_of_gt hZ0, ne_of_gt hZ1, ne_of_gt hZ0A, ne_of_gt hZ1A]
    rw [hrat,
      Real.log_mul (ne_of_gt (div_pos hZ0A hZ1A)) (ne_of_gt (div_pos hZ1 hZ0)),
      Real.log_div (ne_of_gt hZ0A) (ne_of_gt hZ1A),
      Real.log_div (ne_of_gt hZ1A) (ne_of_gt hZ0A),
      Real.log_div (ne_of_gt hZ1) (ne_of_gt hZ0)]
    ring
  have hiff : ΔF_sub < ΔF_full ↔ p_A < q_A := by
    constructor
    · intro hlt
      have hneg : (1 / β) * Real.log (p_A / q_A) < 0 := by linarith [hshift]
      have hlog : Real.log (p_A / q_A) < 0 := by nlinarith [show 0 < 1 / β by positivity]
      have hdiv : p_A / q_A < 1 := (Real.log_neg_iff (div_pos hpA_pos hqA_pos)).mp hlog
      exact (div_lt_one hqA_pos).mp hdiv
    · intro hlt
      have hdiv : p_A / q_A < 1 := (div_lt_one hqA_pos).mpr hlt
      have hlog : Real.log (p_A / q_A) < 0 := (Real.log_neg_iff (div_pos hpA_pos hqA_pos)).mpr hdiv
      have hneg : (1 / β) * Real.log (p_A / q_A) < 0 := mul_neg_of_pos_of_neg (by positivity) hlog
      linarith [hshift]
  have hcons : ∀ (hsub : ∀ x, x ∉ A → P₁ x = 0),
      finKL P₁ P₀ = Real.log (1 / p_A) + ∑ x ∈ A, P₁ x * Real.log (P₁ x / (P₀ x / p_A)) := by
    intro hsub
    have hqA1 : q_A = 1 := by
      have h1 := boltzDist_sum E₁ β
      have hsplit : ∑ x, P₁ x = (∑ x ∈ A, P₁ x) + ∑ x ∈ Finset.univ \ A, P₁ x := by
        rw [← Finset.sum_sdiff (Finset.subset_univ A)]; ring
      have hrest : ∑ x ∈ Finset.univ \ A, P₁ x = 0 :=
        Finset.sum_eq_zero fun x hx => hsub x (Finset.mem_sdiff.mp hx).2
      dsimp only [q_A]; linarith
    unfold finKL
    have hrestrict : ∑ x, P₁ x * Real.log (P₁ x / P₀ x) = ∑ x ∈ A, P₁ x * Real.log (P₁ x / P₀ x) := by
      rw [← Finset.sum_subset (Finset.subset_univ A)]
      intro x _ hnot; rw [hsub x hnot, zero_mul]
    rw [hrestrict]
    have hpt : ∀ x ∈ A, P₁ x * Real.log (P₁ x / P₀ x)
        = P₁ x * Real.log (1 / p_A) + P₁ x * Real.log (P₁ x / (P₀ x / p_A)) := by
      intro x _
      have hrew : P₁ x / P₀ x = (1 / p_A) * (P₁ x / (P₀ x / p_A)) := by
        field_simp [ne_of_gt hpA_pos, ne_of_gt (boltzDist_pos E₀ β x)]
      rw [hrew, Real.log_mul (ne_of_gt (div_pos zero_lt_one hpA_pos))
        (ne_of_gt (div_pos (boltzDist_pos E₁ β x) (div_pos (boltzDist_pos E₀ β x) hpA_pos)))]
      ring
    dsimp only [q_A] at hqA1
    rw [Finset.sum_congr rfl hpt, Finset.sum_add_distrib, ← Finset.sum_mul, hqA1, one_mul]
  have hbin : p_A < 1 → q_A < 1 → binKL q_A p_A ≤ finKL P₁ P₀ := by
    intro hp1 hq1
    have hdp := binKL_le_finKL (p := P₁) (q := P₀) (φ := fun x => if x ∈ A then (1 : ℝ) else 0)
      (fun x => le_of_lt (boltzDist_pos E₁ β x)) (fun x => le_of_lt (boltzDist_pos E₀ β x))
      (boltzDist_sum E₁ β) (boltzDist_sum E₀ β)
      (fun x _ => boltzDist_pos E₀ β x)
      (fun x => by split_ifs <;> norm_num)
      (fun x => by split_ifs <;> norm_num)
    have hsum1 : ∑ x, (if x ∈ A then (1 : ℝ) else 0) * P₁ x = q_A := by
      dsimp only [q_A]
      have hfilt : Finset.univ.filter (fun x => x ∈ A) = A := by ext x; simp
      have hrew : ∑ x, (if x ∈ A then (1 : ℝ) else 0) * P₁ x = ∑ x, if x ∈ A then P₁ x else 0 :=
        Finset.sum_congr rfl fun x _ => by split_ifs <;> ring
      rw [hrew, ← Finset.sum_filter, hfilt]
    have hsum0 : ∑ x, (if x ∈ A then (1 : ℝ) else 0) * P₀ x = p_A := by
      dsimp only [p_A]
      have hfilt : Finset.univ.filter (fun x => x ∈ A) = A := by ext x; simp
      have hrew : ∑ x, (if x ∈ A then (1 : ℝ) else 0) * P₀ x = ∑ x, if x ∈ A then P₀ x else 0 :=
        Finset.sum_congr rfl fun x _ => by split_ifs <;> ring
      rw [hrew, ← Finset.sum_filter, hfilt]
    rw [hsum1, hsum0] at hdp
    exact hdp hpA_pos hp1
  exact ⟨hshift, hiff, hcons, hbin⟩

/-! ### Part 2: Exact Global Tricotomy for Conformational-Selection Slow Relaxation Rate -/

/-- Closed form of the smaller nonzero root of `λ² - Σλ + Δ`, the characteristic polynomial of the
3-state Conformational Selection scheme `E₁ ⇌ E₂ ⇌ E₂L` (rates `k₁, k₋₁, k_on, k_off > 0`,
ligand concentration `c ≥ 0`); see `cs_generator_charpoly` and `csSlowRate_isRoot`. -/
noncomputable def csSlowRate (k₁ km₁ kon koff c : ℝ) : ℝ :=
  ((k₁ + km₁ + kon * c + koff) -
    Real.sqrt ((k₁ + km₁ + kon * c + koff) ^ 2 - 4 * (k₁ * kon * c + (k₁ + km₁) * koff))) / 2

/-- Rate matrix (column convention `ṗ = Q p`) of `E₁ ⇌ E₂ ⇌ E₂L` at ligand concentration `c`. -/
def csGenerator (k₁ km₁ kon koff c : ℝ) : Matrix (Fin 3) (Fin 3) ℝ :=
  !![-k₁, km₁, 0; k₁, -(km₁ + kon * c), koff; 0, kon * c, -koff]

/-- The characteristic polynomial of `-Q` (whose eigenvalues are the relaxation rates), `det(λ I + Q)`, factors as
`λ (λ² - Σ λ + Δ)` with `Σ = k₁ + k₋₁ + k_on c + k_off`, `Δ = k₁ k_on c + (k₁ + k₋₁) k_off`. -/
theorem cs_generator_charpoly (k₁ km₁ kon koff c lam : ℝ) :
    (lam • (1 : Matrix (Fin 3) (Fin 3) ℝ) + csGenerator k₁ km₁ kon koff c).det
      = lam * (lam ^ 2 - (k₁ + km₁ + kon * c + koff) * lam
          + (k₁ * kon * c + (k₁ + km₁) * koff)) := by
  rw [Matrix.det_fin_three]
  simp [csGenerator]
  ring

/-- For `c ≥ 0` and `k₋₁, k_on ≥ 0`, `csSlowRate` is a root of `λ² - Σλ + Δ` and is the smaller of
its two real roots (the discriminant equals `(k₁ + k₋₁ - k_on c - k_off)² + 4 k₋₁ k_on c ≥ 0`). -/
theorem csSlowRate_isRoot {k₁ km₁ kon koff c : ℝ} (hkm₁ : 0 ≤ km₁) (hkon : 0 ≤ kon) (hc : 0 ≤ c) :
    csSlowRate k₁ km₁ kon koff c ^ 2
        - (k₁ + km₁ + kon * c + koff) * csSlowRate k₁ km₁ kon koff c
        + (k₁ * kon * c + (k₁ + km₁) * koff) = 0
      ∧ csSlowRate k₁ km₁ kon koff c
        ≤ ((k₁ + km₁ + kon * c + koff)
            + Real.sqrt ((k₁ + km₁ + kon * c + koff) ^ 2
              - 4 * (k₁ * kon * c + (k₁ + km₁) * koff))) / 2 := by
  have hd : 0 ≤ (k₁ + km₁ + kon * c + koff) ^ 2 - 4 * (k₁ * kon * c + (k₁ + km₁) * koff) := by
    have : (k₁ + km₁ + kon * c + koff) ^ 2 - 4 * (k₁ * kon * c + (k₁ + km₁) * koff)
        = (k₁ + km₁ - kon * c - koff) ^ 2 + 4 * km₁ * (kon * c) := by ring
    rw [this]; have : 0 ≤ km₁ * (kon * c) := by positivity
    nlinarith [sq_nonneg (k₁ + km₁ - kon * c - koff)]
  have hs := Real.sq_sqrt hd
  unfold csSlowRate
  constructor
  · nlinarith [hs]
  · have := Real.sqrt_nonneg ((k₁ + km₁ + kon * c + koff) ^ 2
      - 4 * (k₁ * kon * c + (k₁ + km₁) * koff))
    linarith


/-- **Theorem 3 (dependence of the slow CS rate on `c`; known qualitatively from Vogt–Di Cera 2012)**:
For any positive rates `k₁, k₋₁, k_on, k_off > 0` and any concentrations `0 ≤ c₁ < c₂`:
1. **Exact concentration invariance:** `k_off = k₁ → k_obs(c) = k₁` for every `c ≥ 0`,
2. **Kinetic reversal (mimicking Induced Fit!):** `k_off < k₁ → k_obs(c₁) < k_obs(c₂)` and
   `k_off ≤ k_obs(c₁) < k₁`,
3. **Classical hyperbolic decrease:** `k₁ < k_off → k_obs(c₂) < k_obs(c₁)` and
   `k₁ < k_obs(c₂)`. -/
theorem cs_relaxation_tricotomy {k₁ km₁ kon koff : ℝ}
    (hkm₁ : 0 < km₁) (hkon : 0 < kon) :
    (koff = k₁ → ∀ c : ℝ, 0 ≤ c → csSlowRate k₁ km₁ kon koff c = k₁)
    ∧ (koff < k₁ → ∀ c₁ c₂ : ℝ, 0 ≤ c₁ → c₁ < c₂ →
        csSlowRate k₁ km₁ kon koff c₁ < csSlowRate k₁ km₁ kon koff c₂
          ∧ koff ≤ csSlowRate k₁ km₁ kon koff c₁
          ∧ csSlowRate k₁ km₁ kon koff c₁ < k₁)
    ∧ (k₁ < koff → ∀ c₁ c₂ : ℝ, 0 ≤ c₁ → c₁ < c₂ →
        csSlowRate k₁ km₁ kon koff c₂ < csSlowRate k₁ km₁ kon koff c₁
          ∧ k₁ < csSlowRate k₁ km₁ kon koff c₂) := by
  let u : ℝ → ℝ := fun c => km₁ - k₁ + kon * c + koff
  let D : ℝ := 4 * km₁ * (koff - k₁)
  -- Exact universal discriminant identity: Σ² - 4Δ = u(c)² - D = (k₁ + km₁ - kon c - koff)² + 4 km₁ kon c ≥ 0
  have hdisc_u : ∀ c : ℝ,
      (k₁ + km₁ + kon * c + koff) ^ 2 - 4 * (k₁ * kon * c + (k₁ + km₁) * koff) = u c ^ 2 - D := by
    intro c; dsimp only [u, D]; ring
  have hdisc_nn : ∀ c : ℝ, 0 ≤ c → 0 ≤ u c ^ 2 - D := fun c hc => by
    have h2 : u c ^ 2 - D = (k₁ + km₁ - kon * c - koff) ^ 2 + 4 * km₁ * kon * c := by
      dsimp only [u, D]; ring
    rw [h2]; positivity
  have hrat_form : ∀ c : ℝ, 0 ≤ c → 0 < u c + Real.sqrt (u c ^ 2 - D) →
      csSlowRate k₁ km₁ kon koff c = k₁ + D / (2 * (u c + Real.sqrt (u c ^ 2 - D))) := by
    intro c hc hden
    unfold csSlowRate
    rw [hdisc_u c]
    have hSigma : k₁ + km₁ + kon * c + koff = 2 * k₁ + u c := by dsimp only [u]; ring
    rw [hSigma]
    have hdiff : (u c - Real.sqrt (u c ^ 2 - D)) * (u c + Real.sqrt (u c ^ 2 - D)) = D := by
      have hsq : Real.sqrt (u c ^ 2 - D) ^ 2 = u c ^ 2 - D := Real.sq_sqrt (hdisc_nn c hc)
      nlinarith
    field_simp [ne_of_gt hden]
    linarith
  -- Case 1: koff = k₁ → D = 0, u(c) = km₁ + kon c > 0 → k_obs(c) = k₁
  have hcase1 : koff = k₁ → ∀ c : ℝ, 0 ≤ c → csSlowRate k₁ km₁ kon koff c = k₁ := by
    intro heq c hc
    unfold csSlowRate; rw [hdisc_u c]
    have hD0 : D = 0 := by dsimp only [D]; rw [heq]; ring
    have hu_pos : 0 < u c := by dsimp only [u]; rw [heq]; nlinarith
    rw [hD0, sub_zero, Real.sqrt_sq (le_of_lt hu_pos)]
    dsimp only [u]; rw [heq]; ring
  -- Case 2: koff < k₁ → D < 0 → u + √(u² - D) > 0 and strictly increasing in c!
  have hcase2 : koff < k₁ → ∀ c₁ c₂ : ℝ, 0 ≤ c₁ → c₁ < c₂ →
      csSlowRate k₁ km₁ kon koff c₁ < csSlowRate k₁ km₁ kon koff c₂
        ∧ koff ≤ csSlowRate k₁ km₁ kon koff c₁
        ∧ csSlowRate k₁ km₁ kon koff c₁ < k₁ := by
    intro hlt c₁ c₂ hc₁ h12
    have hD_neg : D < 0 := by dsimp only [D]; nlinarith
    have hden_pos : ∀ c : ℝ, 0 ≤ c → 0 < u c + Real.sqrt (u c ^ 2 - D) := fun c hc => by
      have hlt_sq : u c ^ 2 < u c ^ 2 - D := by linarith
      have hsqrt_gt : |u c| < Real.sqrt (u c ^ 2 - D) := by
        rw [← Real.sqrt_sq_eq_abs]; exact Real.sqrt_lt_sqrt (sq_nonneg _) hlt_sq
      have habs : -u c ≤ |u c| := neg_le_abs (u c)
      linarith
    have hu_lt : u c₁ < u c₂ := by dsimp only [u]; nlinarith
    have hden_lt : u c₁ + Real.sqrt (u c₁ ^ 2 - D) < u c₂ + Real.sqrt (u c₂ ^ 2 - D) := by
      -- Compare s₁ = u₁ + √(u₁² + a) vs s₂ = u₂ + √(u₂² + a) via s₂ - s₁ > 0!
      have hprod1 : (Real.sqrt (u c₁ ^ 2 - D) - u c₁) * (u c₁ + Real.sqrt (u c₁ ^ 2 - D)) = -D := by
        nlinarith [Real.sq_sqrt (hdisc_nn c₁ hc₁)]
      have hprod2 : (Real.sqrt (u c₂ ^ 2 - D) - u c₂) * (u c₂ + Real.sqrt (u c₂ ^ 2 - D)) = -D := by
        nlinarith [Real.sq_sqrt (hdisc_nn c₂ (by linarith))]
      by_contra hle; push Not at hle
      have hs1_pos := hden_pos c₁ hc₁
      have hs2_pos := hden_pos c₂ (by linarith)
      have h1 : Real.sqrt (u c₁ ^ 2 - D) - u c₁ ≤ Real.sqrt (u c₂ ^ 2 - D) - u c₂ := by
        have hinv := div_le_div_of_nonneg_left (show 0 ≤ -D by linarith) hs2_pos hle
        have heq1 : Real.sqrt (u c₁ ^ 2 - D) - u c₁ = -D / (u c₁ + Real.sqrt (u c₁ ^ 2 - D)) :=
          (eq_div_iff (ne_of_gt hs1_pos)).mpr hprod1
        have heq2 : Real.sqrt (u c₂ ^ 2 - D) - u c₂ = -D / (u c₂ + Real.sqrt (u c₂ ^ 2 - D)) :=
          (eq_div_iff (ne_of_gt hs2_pos)).mpr hprod2
        linarith
      -- Adding hle (s₂ ≤ s₁) and h1 gives -u₁ + u₂ ≤ 0? Wait:
      -- s₂ - s₁ = (u₂ - u₁) + (√₂ - √₁) ≤ 0 and (√₁ - u₁) - (√₂ - u₂) = (u₂ - u₁) - (√₂ - √₁) ≤ 0!
      -- Summing those two gives 2(u₂ - u₁) ≤ 0, contradicting u₁ < u₂!!
      linarith
    have hr1 := hrat_form c₁ hc₁ (hden_pos c₁ hc₁)
    have hr2 := hrat_form c₂ (by linarith) (hden_pos c₂ (by linarith))
    have hinc : csSlowRate k₁ km₁ kon koff c₁ < csSlowRate k₁ km₁ kon koff c₂ := by
      rw [hr1, hr2]
      have hdiv : (-D) / (2 * (u c₂ + Real.sqrt (u c₂ ^ 2 - D)))
          < (-D) / (2 * (u c₁ + Real.sqrt (u c₁ ^ 2 - D))) :=
        div_lt_div_of_pos_left (by linarith) (by linarith [hden_pos c₁ hc₁]) (by linarith)
      have hneg1 : D / (2 * (u c₁ + Real.sqrt (u c₁ ^ 2 - D)))
          = -((-D) / (2 * (u c₁ + Real.sqrt (u c₁ ^ 2 - D)))) := by ring
      have hneg2 : D / (2 * (u c₂ + Real.sqrt (u c₂ ^ 2 - D)))
          = -((-D) / (2 * (u c₂ + Real.sqrt (u c₂ ^ 2 - D)))) := by ring
      linarith
    have hlt_k1 : csSlowRate k₁ km₁ kon koff c₁ < k₁ := by
      rw [hr1]
      have hneg : D / (2 * (u c₁ + Real.sqrt (u c₁ ^ 2 - D))) < 0 :=
        div_neg_of_neg_of_pos hD_neg (by linarith [hden_pos c₁ hc₁])
      linarith
    -- Also show koff ≤ k_obs(0) ≤ k_obs(c₁): at c = 0, k_obs(0) = koff since koff < k₁ < k₁ + km₁!
    have hkoff_le : koff ≤ csSlowRate k₁ km₁ kon koff c₁ := by
      have h0 : csSlowRate k₁ km₁ kon koff 0 = koff := by
        unfold csSlowRate
        have hsq : (k₁ + km₁ + kon * 0 + koff) ^ 2 - 4 * (k₁ * kon * 0 + (k₁ + km₁) * koff)
            = (k₁ + km₁ - koff) ^ 2 := by ring
        rw [hsq, Real.sqrt_sq (by linarith)]; ring
      rcases eq_or_lt_of_le hc₁ with rfl | hc1_pos
      · rw [h0]
      · -- Repeat monotonicity from 0 to c₁
        have hu0_lt : u 0 < u c₁ := by dsimp only [u]; nlinarith
        have hden0_lt : u 0 + Real.sqrt (u 0 ^ 2 - D) < u c₁ + Real.sqrt (u c₁ ^ 2 - D) := by
          have hprod0 : (Real.sqrt (u 0 ^ 2 - D) - u 0) * (u 0 + Real.sqrt (u 0 ^ 2 - D)) = -D := by
            nlinarith [Real.sq_sqrt (hdisc_nn 0 le_rfl)]
          have hprod1 : (Real.sqrt (u c₁ ^ 2 - D) - u c₁) * (u c₁ + Real.sqrt (u c₁ ^ 2 - D)) = -D := by
            nlinarith [Real.sq_sqrt (hdisc_nn c₁ hc₁)]
          by_contra hle; push Not at hle
          have hs0 := hden_pos 0 le_rfl
          have hs1 := hden_pos c₁ hc₁
          have hinv := div_le_div_of_nonneg_left (show 0 ≤ -D by linarith) hs1 hle
          have heq0 : Real.sqrt (u 0 ^ 2 - D) - u 0 = -D / (u 0 + Real.sqrt (u 0 ^ 2 - D)) :=
            (eq_div_iff (ne_of_gt hs0)).mpr hprod0
          have heq1 : Real.sqrt (u c₁ ^ 2 - D) - u c₁ = -D / (u c₁ + Real.sqrt (u c₁ ^ 2 - D)) :=
            (eq_div_iff (ne_of_gt hs1)).mpr hprod1
          linarith
        have hr0 := hrat_form 0 le_rfl (hden_pos 0 le_rfl)
        have hdiv : (-D) / (2 * (u c₁ + Real.sqrt (u c₁ ^ 2 - D)))
            < (-D) / (2 * (u 0 + Real.sqrt (u 0 ^ 2 - D))) :=
          div_lt_div_of_pos_left (by linarith) (by linarith [hden_pos 0 le_rfl]) (by linarith)
        have hneg0 : D / (2 * (u 0 + Real.sqrt (u 0 ^ 2 - D)))
            = -((-D) / (2 * (u 0 + Real.sqrt (u 0 ^ 2 - D)))) := by ring
        have hneg1 : D / (2 * (u c₁ + Real.sqrt (u c₁ ^ 2 - D)))
            = -((-D) / (2 * (u c₁ + Real.sqrt (u c₁ ^ 2 - D)))) := by ring
        linarith
    exact ⟨hinc, hkoff_le, hlt_k1⟩
  -- Case 3: k₁ < koff → D > 0, u(c) > 0 strictly increasing → u + √(u² - D) strictly increasing → k_obs strictly decreasing!
  have hcase3 : k₁ < koff → ∀ c₁ c₂ : ℝ, 0 ≤ c₁ → c₁ < c₂ →
      csSlowRate k₁ km₁ kon koff c₂ < csSlowRate k₁ km₁ kon koff c₁
        ∧ k₁ < csSlowRate k₁ km₁ kon koff c₂ := by
    intro hgt c₁ c₂ hc₁ h12
    have hD_pos : 0 < D := by dsimp only [D]; nlinarith
    have hu_pos : ∀ c : ℝ, 0 ≤ c → 0 < u c := fun c hc => by dsimp only [u]; nlinarith
    have hden_pos : ∀ c : ℝ, 0 ≤ c → 0 < u c + Real.sqrt (u c ^ 2 - D) := fun c hc => by
      linarith [hu_pos c hc, Real.sqrt_nonneg (u c ^ 2 - D)]
    have hu_lt : u c₁ < u c₂ := by dsimp only [u]; nlinarith
    have hsq_lt : u c₁ ^ 2 - D < u c₂ ^ 2 - D := by nlinarith [hu_pos c₁ hc₁]
    have hden_lt : u c₁ + Real.sqrt (u c₁ ^ 2 - D) < u c₂ + Real.sqrt (u c₂ ^ 2 - D) := by
      have hrt := Real.sqrt_lt_sqrt (hdisc_nn c₁ hc₁) hsq_lt
      linarith
    rw [hrat_form c₁ hc₁ (hden_pos c₁ hc₁), hrat_form c₂ (by linarith) (hden_pos c₂ (by linarith))]
    have hdec : D / (2 * (u c₂ + Real.sqrt (u c₂ ^ 2 - D)))
        < D / (2 * (u c₁ + Real.sqrt (u c₁ ^ 2 - D))) :=
      div_lt_div_of_pos_left hD_pos (by linarith [hden_pos c₁ hc₁]) (by linarith)
    have hpos2 : 0 < D / (2 * (u c₂ + Real.sqrt (u c₂ ^ 2 - D))) :=
      div_pos hD_pos (by linarith [hden_pos c₂ (by linarith)])
    exact ⟨by linarith, by linarith⟩
  exact ⟨hcase1, hcase2, hcase3⟩

/-! ### Part 3: Series-pathway ratio crossover and reorganization-variance ceiling -/

/-- Ratio of the effective rates of two series pathways with irreversible steps, at ligand
concentration `c > 0`: CS pathway `k₁ k_on2 c / (k₁ + k_on2 c)` over IF pathway
`k_on1 c k₂* / (k₂* + k_on1 c)`. This is a simplified modelling choice; it is not claimed to
reproduce the full steady-state flux expression of Hammes–Chang–Oas (2009). -/
noncomputable def csIfFluxRatio (k₁ k₂star kon₁ kon₂ c : ℝ) : ℝ :=
  (k₁ * kon₂ * (k₂star + kon₁ * c)) / (k₂star * kon₁ * (k₁ + kon₂ * c))

/-- **Theorem 4 (crossover of the series-pathway ratio)**:
For positive rates `k₁, k₂*, k_on1, k_on2 > 0` with `k_on1 < k_on2` and `k₁ < k₂*`:
1. (not claimed: monotonicity of the ratio)
2. At the unique crossover concentration `c* = k₁ k₂* (k_on2 - k_on1) / (k_on1 k_on2 (k₂* - k₁)) > 0`,
   `R_flux(c*) = 1` (equal series-pathway rates),
3. CS dominates (`R_flux(c) > 1`) for all `0 < c < c*`, and IF dominates (`R_flux(c) < 1`) for all
   `c > c*`. -/
theorem series_pathway_ratio_crossover {k₁ k₂star kon₁ kon₂ : ℝ}
    (hk₁ : 0 < k₁) (hk₂ : 0 < k₂star) (hkon₁ : 0 < kon₁) (hkon₂ : 0 < kon₂)
    (hkon_lt : kon₁ < kon₂) (hk_lt : k₁ < k₂star) :
    let cStar := k₁ * k₂star * (kon₂ - kon₁) / (kon₁ * kon₂ * (k₂star - k₁))
    0 < cStar
      ∧ csIfFluxRatio k₁ k₂star kon₁ kon₂ cStar = 1
      ∧ (∀ c : ℝ, 0 < c → c < cStar → 1 < csIfFluxRatio k₁ k₂star kon₁ kon₂ c)
      ∧ (∀ c : ℝ, cStar < c → csIfFluxRatio k₁ k₂star kon₁ kon₂ c < 1) := by
  intro cStar
  have hcStar_pos : 0 < cStar := by
    dsimp only [cStar]
    exact div_pos (mul_pos (mul_pos hk₁ hk₂) (by linarith)) (mul_pos (mul_pos hkon₁ hkon₂) (by linarith))
  have hdiff_id : ∀ c : ℝ,
      k₁ * kon₂ * (k₂star + kon₁ * c) - k₂star * kon₁ * (k₁ + kon₂ * c)
        = kon₁ * kon₂ * (k₂star - k₁) * (cStar - c) := fun c => by
    dsimp only [cStar]
    field_simp [ne_of_gt hkon₁, ne_of_gt hkon₂, ne_of_gt (show 0 < k₂star - k₁ by linarith)]
    ring
  have hden_pos : ∀ c : ℝ, 0 < c → 0 < k₂star * kon₁ * (k₁ + kon₂ * c) := fun c hc => by
    have h1 : 0 < k₁ + kon₂ * c := by nlinarith
    exact mul_pos (mul_pos hk₂ hkon₁) h1
  have hpar : csIfFluxRatio k₁ k₂star kon₁ kon₂ cStar = 1 := by
    unfold csIfFluxRatio
    rw [div_eq_one_iff_eq (ne_of_gt (hden_pos cStar hcStar_pos))]
    have h0 := hdiff_id cStar
    rw [sub_self, mul_zero] at h0
    linarith
  have hcs : ∀ c : ℝ, 0 < c → c < cStar → 1 < csIfFluxRatio k₁ k₂star kon₁ kon₂ c := by
    intro c hc hlt
    unfold csIfFluxRatio
    rw [one_lt_div (hden_pos c hc)]
    have hpos : 0 < kon₁ * kon₂ * (k₂star - k₁) * (cStar - c) :=
      mul_pos (mul_pos (mul_pos hkon₁ hkon₂) (by linarith)) (by linarith)
    linarith [hdiff_id c]
  have hif : ∀ c : ℝ, cStar < c → csIfFluxRatio k₁ k₂star kon₁ kon₂ c < 1 := by
    intro c hgt
    unfold csIfFluxRatio
    rw [div_lt_one (hden_pos c (lt_trans hcStar_pos hgt))]
    have hneg : kon₁ * kon₂ * (k₂star - k₁) * (cStar - c) < 0 :=
      mul_neg_of_pos_of_neg (mul_pos (mul_pos hkon₁ hkon₂) (by linarith)) (by linarith)
    linarith [hdiff_id c]
  exact ⟨hcStar_pos, hpar, hcs, hif⟩

/-- **Theorem 5 (thermodynamic-integration variance bound)**:
Along the coupling path `P_λ = boltzDist (E₀ + λ V) β` (`λ ∈ [0, 1]`, `β > 0`), if the
interaction-energy variance satisfies `Var_{P_λ}(V) ≤ σ_V²` for all `λ ∈ [0, 1]`, then
`β⁻¹ KL(P₁ ‖ P₀) ≤ (1 / 2) * β * σ_V²`. -/
theorem reorganization_variance_ceiling {α : Type*} [Fintype α] [Nonempty α]
    (E₀ V : α → ℝ) {β σVsq : ℝ} (hβ : 0 < β)
    (hvar : ∀ lam : ℝ, 0 ≤ lam → lam ≤ 1 →
      finVar (boltzDist (fun x => E₀ x + lam * V x) β) V ≤ σVsq) :
    (1 / β) * finKL (boltzDist (fun x => E₀ x + V x) β) (boltzDist E₀ β)
      ≤ (1 / 2 : ℝ) * β * σVsq := by
  let P₀ := boltzDist E₀ β
  let g : α → ℝ := fun x => -β * V x
  have hP0_pos : ∀ x, 0 < P₀ x := boltzDist_pos E₀ β
  have hP0_sum : ∑ x, P₀ x = 1 := boltzDist_sum E₀ β
  -- Show gibbsTilt P₀ g lam = boltzDist (E₀ + lam V) β!
  have htilt_eq : ∀ lam : ℝ, gibbsTilt P₀ g lam = boltzDist (fun x => E₀ x + lam * V x) β := by
    intro lam; ext x
    unfold gibbsTilt finMGF boltzDist partFn
    dsimp only [P₀, g, boltzDist]
    have hZ0 : 0 < partFn E₀ β := partFn_pos E₀ β
    have hexp : ∀ y, Real.exp (-β * E₀ y) / partFn E₀ β * Real.exp (lam * (-β * V y))
        = Real.exp (-β * (E₀ y + lam * V y)) / partFn E₀ β := fun y => by
      rw [div_mul_eq_mul_div, ← Real.exp_add]; congr 2; ring
    simp_rw [hexp, ← Finset.sum_div]
    have hZl : 0 < ∑ y, Real.exp (-β * (E₀ y + lam * V y)) :=
      partFn_pos (fun y => E₀ y + lam * V y) β
    field_simp [ne_of_gt hZ0, ne_of_gt hZl]
  -- Apply MVT to Φ(lam) = (1/2) β² σVsq lam² - KL(gibbsTilt P₀ g lam ‖ P₀) on [0, 1]!
  let Φ : ℝ → ℝ := fun lam => (1 / 2 : ℝ) * β ^ 2 * σVsq * lam ^ 2 - finKL (gibbsTilt P₀ g lam) P₀
  have hΦ_deriv : ∀ lam : ℝ, HasDerivAt Φ
      (β ^ 2 * σVsq * lam - lam * finVar (gibbsTilt P₀ g lam) g) lam := fun lam => by
    have h1 : HasDerivAt (fun t : ℝ => (1 / 2 : ℝ) * β ^ 2 * σVsq * t ^ 2)
        (β ^ 2 * σVsq * lam) lam := by
      convert ((hasDerivAt_pow 2 lam).const_mul ((1 / 2 : ℝ) * β ^ 2 * σVsq)) using 1; ring
    have h2 := (gibbs_fluctuation_dissipation (g := g) (u := g) hP0_pos hP0_sum lam).2.2.2
    exact h1.sub h2
  have hvar_g : ∀ lam : ℝ, finVar (gibbsTilt P₀ g lam) g
      = β ^ 2 * finVar (boltzDist (fun x => E₀ x + lam * V x) β) V := fun lam => by
    rw [htilt_eq lam]; unfold finVar finMean
    have hmean : ∑ x, boltzDist (fun y => E₀ y + lam * V y) β x * g x
        = -β * ∑ x, boltzDist (fun y => E₀ y + lam * V y) β x * V x := by
      dsimp only [g]; rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun x _ => by ring
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun x _ => by rw [hmean]; dsimp only [g]; ring
  have hmono : MonotoneOn Φ (Set.Icc 0 1) :=
    monotoneOn_of_deriv_nonneg (convex_Icc 0 1)
      (fun lam _ => (hΦ_deriv lam).continuousAt.continuousWithinAt)
      (fun lam _ => (hΦ_deriv lam).differentiableAt.differentiableWithinAt)
      (fun lam hlam => by
        rw [(hΦ_deriv lam).deriv, hvar_g lam]
        have hmem : lam ∈ Set.Icc (0 : ℝ) 1 := interior_subset hlam
        have hlo : 0 ≤ lam := hmem.1
        have hhi : lam ≤ 1 := hmem.2
        have hv := hvar lam hlo hhi
        have hnonneg : 0 ≤ β ^ 2 * lam := mul_nonneg (sq_nonneg β) hlo
        nlinarith)
  have hΦ0 : Φ 0 = 0 := by
    dsimp only [Φ]
    have ht0 : gibbsTilt P₀ g 0 = P₀ := by
      have := htilt_eq 0; simpa using this
    rw [ht0]
    have hkl0 : finKL P₀ P₀ = 0 := by
      unfold finKL; refine Finset.sum_eq_zero fun x _ => ?_
      rw [div_self (ne_of_gt (hP0_pos x)), Real.log_one, mul_zero]
    rw [hkl0]; ring
  have hΦ1 : 0 ≤ Φ 1 := by
    rw [← hΦ0]
    exact hmono (Set.mem_Icc.mpr ⟨le_rfl, zero_le_one⟩) (Set.mem_Icc.mpr ⟨zero_le_one, le_rfl⟩) zero_le_one
  have ht1 : gibbsTilt P₀ g 1 = boltzDist (fun x => E₀ x + V x) β := by
    have := htilt_eq 1; simpa using this
  dsimp only [Φ] at hΦ1
  rw [ht1, one_pow, mul_one] at hΦ1
  have hkl_le : finKL (boltzDist (fun x => E₀ x + V x) β) P₀ ≤ (1 / 2 : ℝ) * β ^ 2 * σVsq := by linarith
  have hmul := mul_le_mul_of_nonneg_left hkl_le (show 0 ≤ 1 / β by positivity)
  have hrhs : (1 / β) * ((1 / 2 : ℝ) * β ^ 2 * σVsq) = (1 / 2 : ℝ) * β * σVsq := by
    field_simp [ne_of_gt hβ]
  linarith

end Solved.Biophysics.Preorg
