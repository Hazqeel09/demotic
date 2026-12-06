import Mathlib.Analysis.InnerProductSpace.TensorProduct
import Mathlib.Analysis.InnerProductSpace.Symmetric
import Mathlib.Analysis.Matrix.Hermitian
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Robertson uncertainty, no-cloning, QFI bound, classical Fuchs-van de Graaf

Lean 4 / Mathlib results. Quantum statements are for finite-dimensional or general complex
inner product spaces; classical statements are labelled as such.

* `robertson_uncertainty`, `schrodinger_uncertainty`: for symmetric (Hermitian) operators `A, B`
  on a complex inner product space and a unit vector `ψ`,
  `Var A · Var B ≥ |⟨[A,B]⟩|² / 4` and `Var A · Var B ≥ |⟨AB⟩ - ⟨A⟩⟨B⟩|²`. Matrix form included.
* `no_cloning`: no linear isometry `U : E ⊗ A → E ⊗ (E ⊗ B)` with `U(ψ ⊗ e) = ψ ⊗ ψ ⊗ χ(ψ)` for all
  unit `ψ ∈ E` when `E` has two orthonormal vectors.
* `variance_le_quarter_range`, `ghz_qfi_attains`: for a probability law on a real interval,
  the variance is at most a quarter of the squared width; for `N` qubits, `4 Var(J_z) ≤ N²`
  with equality for the GHZ distribution (`F_Q := 4 Var`, the pure-state quantum Fisher information).
* `fuchs_van_de_graaf_classical`: classical (probability-vector) Fuchs-van de Graaf inequalities.
* `affine_fidelity_contraction`: elementary arithmetic of the affine map `(1-p)F + p/d`.
-/

open scoped BigOperators TensorProduct InnerProductSpace ComplexConjugate

namespace Formal.Physics.QuantumBounds

/-! ## Robertson and Schrodinger uncertainty relations -/

section Robertson

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℂ E]

/-- Expectation `⟨T⟩_ψ = Re ⟪ψ, T ψ⟫` of an operator in the vector `ψ`. For symmetric `T` and unit
`ψ` this is the (real) expectation value. -/
noncomputable def expect (T : E →ₗ[ℂ] E) (ψ : E) : ℝ := (⟪ψ, T ψ⟫_ℂ).re

/-- Variance `Var_ψ(T) = ‖T ψ - ⟨T⟩ ψ‖²`. For symmetric `T` and unit `ψ` this equals
`⟨T²⟩ - ⟨T⟩²`. -/
noncomputable def variance (T : E →ₗ[ℂ] E) (ψ : E) : ℝ :=
  ‖T ψ - (expect T ψ : ℂ) • ψ‖ ^ 2

theorem inner_self_eq_expect {T : E →ₗ[ℂ] E} (hT : T.IsSymmetric) (ψ : E) :
    ⟪ψ, T ψ⟫_ℂ = (expect T ψ : ℂ) := by
  have h : conj ⟪ψ, T ψ⟫_ℂ = ⟪ψ, T ψ⟫_ℂ := by
    rw [inner_conj_symm, hT]
  exact (Complex.conj_eq_iff_re.mp h).symm

theorem inner_centered {A B : E →ₗ[ℂ] E} (hA : A.IsSymmetric) (hB : B.IsSymmetric) {ψ : E}
    (hψ : ‖ψ‖ = 1) :
    ⟪A ψ - (expect A ψ : ℂ) • ψ, B ψ - (expect B ψ : ℂ) • ψ⟫_ℂ =
      ⟪A ψ, B ψ⟫_ℂ - ((expect A ψ * expect B ψ : ℝ) : ℂ) := by
  have h1 : ⟪ψ, ψ⟫_ℂ = 1 := by
    rw [inner_self_eq_norm_sq_to_K, hψ]; simp
  have h2 : ⟪A ψ, ψ⟫_ℂ = (expect A ψ : ℂ) := by rw [hA ψ ψ]; exact inner_self_eq_expect hA ψ
  have h3 : ⟪ψ, B ψ⟫_ℂ = (expect B ψ : ℂ) := inner_self_eq_expect hB ψ
  simp only [inner_sub_left, inner_sub_right, inner_smul_left, inner_smul_right, h1, h2, h3,
    Complex.conj_ofReal, Complex.ofReal_mul]
  ring

/-- **Schrodinger uncertainty relation.** For symmetric `A, B` and unit `ψ`,
`Var A · Var B ≥ ‖⟪Aψ, Bψ⟫ - ⟨A⟩⟨B⟩‖²` (covariance and commutator parts together). -/
theorem schrodinger_uncertainty {A B : E →ₗ[ℂ] E} (hA : A.IsSymmetric) (hB : B.IsSymmetric)
    {ψ : E} (hψ : ‖ψ‖ = 1) :
    ‖⟪A ψ, B ψ⟫_ℂ - ((expect A ψ * expect B ψ : ℝ) : ℂ)‖ ^ 2 ≤ variance A ψ * variance B ψ := by
  rw [← inner_centered hA hB hψ, variance, variance, ← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (norm_inner_le_norm _ _) 2

/-- **Robertson uncertainty relation** (Robertson 1929). For symmetric (Hermitian) operators `A, B`
on a complex inner product space and a unit vector `ψ`,
`‖⟪ψ, (AB - BA) ψ⟫‖² / 4 ≤ Var_ψ(A) · Var_ψ(B)`. -/
theorem robertson_uncertainty {A B : E →ₗ[ℂ] E} (hA : A.IsSymmetric) (hB : B.IsSymmetric)
    {ψ : E} (hψ : ‖ψ‖ = 1) :
    ‖⟪ψ, (A * B - B * A) ψ⟫_ℂ‖ ^ 2 / 4 ≤ variance A ψ * variance B ψ := by
  set z : ℂ := ⟪A ψ, B ψ⟫_ℂ - ((expect A ψ * expect B ψ : ℝ) : ℂ) with hz
  have hcomm : ⟪ψ, (A * B - B * A) ψ⟫_ℂ = z - conj z := by
    have e1 : ⟪ψ, (A * B - B * A) ψ⟫_ℂ = ⟪A ψ, B ψ⟫_ℂ - ⟪B ψ, A ψ⟫_ℂ := by
      simp only [LinearMap.sub_apply, Module.End.mul_apply, inner_sub_right]
      rw [← hA ψ (B ψ), ← hB ψ (A ψ)]
    rw [e1, hz, map_sub, Complex.conj_ofReal, inner_conj_symm]
    ring
  have hS := schrodinger_uncertainty hA hB hψ
  have hbd : ‖z - conj z‖ ≤ 2 * ‖z‖ := by
    calc ‖z - conj z‖ ≤ ‖z‖ + ‖conj z‖ := norm_sub_le _ _
      _ = 2 * ‖z‖ := by rw [Complex.norm_conj]; ring
  rw [hcomm]
  have h2 : ‖z - conj z‖ ^ 2 ≤ (2 * ‖z‖) ^ 2 := pow_le_pow_left₀ (norm_nonneg _) hbd 2
  nlinarith [hS, h2]

end Robertson

/-- Robertson relation for Hermitian matrices acting on `ℂ^n` (Euclidean inner product) via
`Matrix.toEuclideanLin`; the commutator is the composition of the two matrix actions, i.e. the
matrix `A * B - B * A` applied to `ψ`. -/
theorem robertson_matrix {n : Type*} [Fintype n] [DecidableEq n] {A B : Matrix n n ℂ}
    (hA : A.IsHermitian) (hB : B.IsHermitian) {ψ : EuclideanSpace ℂ n} (hψ : ‖ψ‖ = 1) :
    ‖⟪ψ, (Matrix.toEuclideanLin A) ((Matrix.toEuclideanLin B) ψ) -
        (Matrix.toEuclideanLin B) ((Matrix.toEuclideanLin A) ψ)⟫_ℂ‖ ^ 2 / 4 ≤
      variance (Matrix.toEuclideanLin A) ψ * variance (Matrix.toEuclideanLin B) ψ := by
  have := robertson_uncertainty (Matrix.isSymmetric_toEuclideanLin_iff.mpr hA)
    (Matrix.isSymmetric_toEuclideanLin_iff.mpr hB) hψ
  simpa using this

/-! ## No-cloning -/

section NoCloning

variable {E A B : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℂ E]
  [NormedAddCommGroup A] [InnerProductSpace ℂ A]
  [NormedAddCommGroup B] [InnerProductSpace ℂ B]

/-- Overlap relation forced by a cloner: if a linear isometry `U` satisfies
`U(ψ ⊗ e) = ψ ⊗ (ψ ⊗ χ ψ)` for unit `ψ, φ`, then `⟪ψ,φ⟫ = ⟪ψ,φ⟫² ⟪χψ, χφ⟫`. -/
theorem cloner_overlap (U : (E ⊗[ℂ] A) →ₗ[ℂ] (E ⊗[ℂ] (E ⊗[ℂ] B)))
    (hU : ∀ a b, ⟪U a, U b⟫_ℂ = ⟪a, b⟫_ℂ) (χ : E → B)
    (e : A) (he : ‖e‖ = 1) {ψ φ : E}
    (hψ : U (ψ ⊗ₜ[ℂ] e) = ψ ⊗ₜ[ℂ] (ψ ⊗ₜ[ℂ] χ ψ))
    (hφ : U (φ ⊗ₜ[ℂ] e) = φ ⊗ₜ[ℂ] (φ ⊗ₜ[ℂ] χ φ)) :
    ⟪ψ, φ⟫_ℂ = ⟪ψ, φ⟫_ℂ * (⟪ψ, φ⟫_ℂ * ⟪χ ψ, χ φ⟫_ℂ) := by
  have hee : ⟪e, e⟫_ℂ = 1 := by rw [inner_self_eq_norm_sq_to_K, he]; simp
  have h := hU (ψ ⊗ₜ[ℂ] e) (φ ⊗ₜ[ℂ] e)
  rw [hψ, hφ] at h
  simp only [TensorProduct.inner_tmul, hee, mul_one] at h
  exact h.symm

/-- **No-cloning theorem** (Wootters-Zurek 1982; Dieks 1982), for pure states and linear isometries.
Let `E` contain two orthonormal vectors (`dim E ≥ 2`), let `e` be a unit ancilla vector. There is
no linear map `U : E ⊗ A → E ⊗ (E ⊗ B)` preserving the inner product (a linear isometry; unitary
evolution with an ancilla) together with a map `χ : E → B` (any final state of the remaining systems) such
that `U (ψ ⊗ e) = ψ ⊗ ψ ⊗ χ ψ` for every unit vector `ψ ∈ E`. (Only inner-product preservation on
product vectors is used.) -/
theorem no_cloning (hdim : ∃ x y : E, ‖x‖ = 1 ∧ ‖y‖ = 1 ∧ ⟪x, y⟫_ℂ = 0)
    (e : A) (he : ‖e‖ = 1) :
    ¬ ∃ (U : (E ⊗[ℂ] A) →ₗ[ℂ] (E ⊗[ℂ] (E ⊗[ℂ] B))) (χ : E → B),
      (∀ a b, ⟪U a, U b⟫_ℂ = ⟪a, b⟫_ℂ) ∧
      ∀ ψ : E, ‖ψ‖ = 1 → U (ψ ⊗ₜ[ℂ] e) = ψ ⊗ₜ[ℂ] (ψ ⊗ₜ[ℂ] χ ψ) := by
  rintro ⟨U, χ, hUi, hU⟩
  obtain ⟨x, y, hx, hy, hxy⟩ := hdim
  have hyx : ⟪y, x⟫_ℂ = 0 := by rw [← inner_conj_symm, hxy]; simp
  have hx1 : ⟪x, x⟫_ℂ = 1 := by rw [inner_self_eq_norm_sq_to_K, hx]; simp
  have hy1 : ⟪y, y⟫_ℂ = 1 := by rw [inner_self_eq_norm_sq_to_K, hy]; simp
  -- φ = (3/5) x + (4/5) y is a unit vector
  set φ : E := ((3 / 5 : ℝ) : ℂ) • x + ((4 / 5 : ℝ) : ℂ) • y with hφdef
  have hφφ : ⟪φ, φ⟫_ℂ = 1 := by
    simp only [hφdef, inner_add_left, inner_add_right, inner_smul_left, inner_smul_right, hx1, hy1,
      hxy, hyx, Complex.conj_ofReal]
    norm_num [← Complex.ofReal_mul, ← Complex.ofReal_add]
  have hφ : ‖φ‖ = 1 := by
    have h : ‖φ‖ ^ 2 = 1 := by
      have := inner_self_eq_norm_sq_to_K (𝕜 := ℂ) φ
      rw [hφφ] at this
      have h2 : ((‖φ‖ : ℂ)) ^ 2 = 1 := by simpa using this.symm
      exact_mod_cast h2
    nlinarith [norm_nonneg φ]
  have hxφ : ⟪x, φ⟫_ℂ = ((3 / 5 : ℝ) : ℂ) := by
    simp only [hφdef, inner_add_right, inner_smul_right, hx1, hxy]
    ring
  -- norms of χ x, χ φ are 1
  have hχ : ∀ ψ : E, ‖ψ‖ = 1 → ‖χ ψ‖ = 1 := by
    intro ψ hψ
    have h := cloner_overlap U hUi χ e he (hU ψ hψ) (hU ψ hψ)
    have hpp : ⟪ψ, ψ⟫_ℂ = 1 := by rw [inner_self_eq_norm_sq_to_K, hψ]; simp
    rw [hpp] at h
    have h2 : ⟪χ ψ, χ ψ⟫_ℂ = 1 := by simpa using h.symm
    rw [inner_self_eq_norm_sq_to_K] at h2
    have h3 : ‖χ ψ‖ ^ 2 = 1 := by
      have h4 : ((‖χ ψ‖ ^ 2 : ℝ) : ℂ) = ((1 : ℝ) : ℂ) := by push_cast; exact h2
      exact Complex.ofReal_injective h4
    nlinarith [norm_nonneg (χ ψ)]
  have h := cloner_overlap U hUi χ e he (hU x hx) (hU φ hφ)
  rw [hxφ] at h
  have hk : ‖⟪χ x, χ φ⟫_ℂ‖ ≤ 1 := by
    calc ‖⟪χ x, χ φ⟫_ℂ‖ ≤ ‖χ x‖ * ‖χ φ‖ := norm_inner_le_norm _ _
      _ = 1 := by rw [hχ x hx, hχ φ hφ]; norm_num
  have hn := congrArg norm h
  rw [norm_mul, norm_mul] at hn
  have hc : ‖((3 / 5 : ℝ) : ℂ)‖ = 3 / 5 := by
    rw [Complex.norm_real]; norm_num
  rw [hc] at hn
  nlinarith [norm_nonneg ⟪χ x, χ φ⟫_ℂ]

end NoCloning

/-! ## Variance bound and quantum Fisher information of phase encoding -/

section Qfi

/-- Variance of the real function `d` under the probability vector `p`. -/
noncomputable def lawVar {ι : Type*} [Fintype ι] (p d : ι → ℝ) : ℝ :=
  ∑ i, p i * (d i - ∑ j, p j * d j) ^ 2

/-- **variance-range bound** (Bhatia and Davis 2000). If `p` is a probability vector and
`m ≤ d i ≤ M`, then `Var_p(d) ≤ (M - m)² / 4`. -/
theorem variance_le_quarter_range {ι : Type*} [Fintype ι] {p d : ι → ℝ} {m M : ℝ}
    (hp0 : ∀ i, 0 ≤ p i) (hp1 : ∑ i, p i = 1) (hd : ∀ i, m ≤ d i ∧ d i ≤ M) :
    lawVar p d ≤ (M - m) ^ 2 / 4 := by
  set μ := ∑ j, p j * d j with hμ
  set c := (M + m) / 2 with hc
  have hshift : ∑ i, p i * (d i - c) ^ 2 = lawVar p d + (μ - c) ^ 2 := by
    unfold lawVar
    have e1 : ∀ i, p i * (d i - c) ^ 2 =
        p i * (d i - μ) ^ 2 + (2 * (μ - c)) * (p i * d i) + (c ^ 2 - μ ^ 2) * p i := by
      intro i; ring
    have e2 : ∀ i, p i * (d i - μ) ^ 2 = p i * (d i - μ) ^ 2 := fun _ => rfl
    simp only [e1, Finset.sum_add_distrib, ← Finset.mul_sum, hp1]
    rw [← hμ]
    ring
  have hbound : ∑ i, p i * (d i - c) ^ 2 ≤ ((M - m) / 2) ^ 2 := by
    calc ∑ i, p i * (d i - c) ^ 2 ≤ ∑ i, p i * ((M - m) / 2) ^ 2 := by
          refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ (hp0 i)
          have h1 := (hd i).1
          have h2 := (hd i).2
          nlinarith
      _ = ((M - m) / 2) ^ 2 := by rw [← Finset.sum_mul, hp1, one_mul]
  nlinarith [sq_nonneg (μ - c)]

/-- Eigenvalue of `J_z = ∑ σ_z^{(i)} / 2` on the computational basis string `s : Fin N → Bool`
(`false ↦ +1/2`, `true ↦ -1/2`). -/
noncomputable def jz (N : ℕ) (s : Fin N → Bool) : ℝ :=
  ∑ i, (if s i then (-1 / 2 : ℝ) else 1 / 2)

/-- Pure-state quantum Fisher information of the phase encoding `|ψ_φ⟩ = exp(-i φ J_z) |ψ⟩`
for a state with computational-basis distribution `p`: `F_Q := 4 Var_p(J_z)`
(the identity `F_Q = 4 Var(J)` for pure states is Braunstein-Caves 1994; here it is the definition). -/
noncomputable def qfi (N : ℕ) (p : (Fin N → Bool) → ℝ) : ℝ := 4 * lawVar p (jz N)

theorem jz_bounds (N : ℕ) (s : Fin N → Bool) :
    -(N : ℝ) / 2 ≤ jz N s ∧ jz N s ≤ (N : ℝ) / 2 := by
  unfold jz
  have hb : ∀ i, (-1 / 2 : ℝ) ≤ (if s i then (-1 / 2 : ℝ) else 1 / 2) ∧
      (if s i then (-1 / 2 : ℝ) else 1 / 2) ≤ 1 / 2 := by
    intro i; split_ifs <;> constructor <;> norm_num
  constructor
  · calc -(N : ℝ) / 2 = ∑ _i : Fin N, (-1 / 2 : ℝ) := by simp; ring
      _ ≤ _ := Finset.sum_le_sum fun i _ => (hb i).1
  · calc _ ≤ ∑ _i : Fin N, (1 / 2 : ℝ) := Finset.sum_le_sum fun i _ => (hb i).2
      _ = (N : ℝ) / 2 := by simp; ring

/-- **Heisenberg-scaling bound on the phase QFI.** For every probability distribution on
`N`-qubit computational strings, `F_Q = 4 Var(J_z) ≤ N²`. -/
theorem qfi_le_sq (N : ℕ) {p : (Fin N → Bool) → ℝ} (hp0 : ∀ s, 0 ≤ p s) (hp1 : ∑ s, p s = 1) :
    qfi N p ≤ (N : ℝ) ^ 2 := by
  have h := variance_le_quarter_range (m := -(N : ℝ) / 2) (M := (N : ℝ) / 2)
    hp0 hp1 (fun s => jz_bounds N s)
  unfold qfi
  nlinarith

/-- The GHZ distribution `1/2` on all-zeros and `1/2` on all-ones. -/
noncomputable def ghz (N : ℕ) : (Fin N → Bool) → ℝ := fun s =>
  (if s = fun _ => false then 1 / 2 else 0) + (if s = fun _ => true then 1 / 2 else 0)

/-- **Attainment.** For `N ≥ 1` the GHZ distribution is a probability vector and has
`F_Q = N²`, so `qfi_le_sq` is attained. -/
theorem ghz_qfi_attains (N : ℕ) (hN : 1 ≤ N) :
    (∀ s, 0 ≤ ghz N s) ∧ ∑ s, ghz N s = 1 ∧ qfi N (ghz N) = (N : ℝ) ^ 2 := by
  have hne : (fun _ : Fin N => false) ≠ (fun _ => true) := by
    intro h
    have := congrFun h ⟨0, hN⟩
    simp at this
  have hjf : jz N (fun _ => false) = (N : ℝ) / 2 := by simp [jz]; ring
  have hjt : jz N (fun _ => true) = -(N : ℝ) / 2 := by simp [jz]; ring
  have hsum : ∀ f : (Fin N → Bool) → ℝ,
      ∑ s, ghz N s * f s = (1 / 2) * f (fun _ => false) + (1 / 2) * f (fun _ => true) := by
    intro f
    unfold ghz
    simp only [add_mul, Finset.sum_add_distrib, ite_mul, zero_mul]
    rw [Finset.sum_ite_eq' Finset.univ (fun _ : Fin N => false) (fun s => 1 / 2 * f s),
      Finset.sum_ite_eq' Finset.univ (fun _ : Fin N => true) (fun s => 1 / 2 * f s)]
    simp
  refine ⟨?_, ?_, ?_⟩
  · intro s; unfold ghz; positivity
  · have := hsum (fun _ => (1 : ℝ))
    simp only [mul_one] at this
    rw [this]; norm_num
  · have hmean : ∑ s, ghz N s * jz N s = 0 := by
      rw [hsum, hjf, hjt]; ring
    unfold qfi lawVar
    simp only [hmean]
    have := hsum (fun s => (jz N s - 0) ^ 2)
    simp only [sub_zero] at this ⊢
    rw [this, hjf, hjt]
    ring

end Qfi

/-! ## Classical Fuchs-van de Graaf -/

/-- **Classical Fuchs-van de Graaf inequalities** (Fuchs and van de Graaf 1999, the commuting case).
For finite probability distributions `p, q : ι → ℝ` (`p, q ≥ 0`, `∑ p = 1`,
`∑ q = 1`), with root-fidelity `sF = ∑ √(p_i q_i)` and total variation
`TV = (1/2) ∑ |p_i - q_i|`, the two-sided bounds hold:
`1 - sF ≤ TV` and `TV^2 ≤ 1 - sF^2` (hence `TV ≤ √(1 - sF^2)`). -/
theorem fuchs_van_de_graaf_classical {ι : Type*} [Fintype ι]
    (p q : ι → ℝ)
    (hp : ∀ i, 0 ≤ p i) (hq : ∀ i, 0 ≤ q i)
    (hp1 : ∑ i, p i = 1) (hq1 : ∑ i, q i = 1) :
    let sF := ∑ i, Real.sqrt (p i * q i)
    let tv := (1 / 2 : ℝ) * ∑ i, |p i - q i|
    (1 - sF ≤ tv) ∧
    (tv ^ 2 ≤ 1 - sF ^ 2) ∧
    (tv ≤ Real.sqrt (1 - sF ^ 2)) := by
  dsimp only
  set sF := ∑ i, Real.sqrt (p i * q i)
  set tv := (1 / 2 : ℝ) * ∑ i, |p i - q i|
  have hmin_le : ∀ i : ι, min (p i) (q i) ≤ Real.sqrt (p i * q i) := by
    intro i
    set m := min (p i) (q i)
    have hm0 : 0 ≤ m := le_min (hp i) (hq i)
    have hsq : m ^ 2 ≤ p i * q i := by
      have h1 : m ≤ p i := min_le_left _ _
      have h2 : m ≤ q i := min_le_right _ _
      nlinarith
    calc m = Real.sqrt (m ^ 2) := (Real.sqrt_sq hm0).symm
      _ ≤ Real.sqrt (p i * q i) := Real.sqrt_le_sqrt hsq
  have hsum_min : ∑ i, min (p i) (q i) = 1 - tv := by
    have hpt : ∀ i : ι, min (p i) (q i) = (p i + q i - |p i - q i|) / 2 := by
      intro i
      rw [min_eq_iff]
      by_cases h : p i ≤ q i
      · left; exact ⟨by rw [abs_of_nonpos (by linarith)]; ring, h⟩
      · right; push Not at h; exact ⟨by rw [abs_of_pos (by linarith)]; ring, le_of_lt h⟩
    simp_rw [hpt]
    have hsplit : ∑ i, (p i + q i - |p i - q i|) / 2 =
        (1 / 2 : ℝ) * (∑ i, p i + ∑ i, q i - ∑ i, |p i - q i|) := by
      simp_rw [div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_add_distrib]
      ring
    rw [hsplit, hp1, hq1]
    dsimp only [tv]
    ring
  have hlb : 1 - sF ≤ tv := by
    have hsum := Finset.sum_le_sum (s := Finset.univ) (fun i _ => hmin_le i)
    rw [hsum_min] at hsum
    linarith
  have hcs_ub : tv ^ 2 ≤ 1 - sF ^ 2 := by
    have hfac : ∀ i : ι, |p i - q i| =
        |Real.sqrt (p i) - Real.sqrt (q i)| * (Real.sqrt (p i) + Real.sqrt (q i)) := by
      intro i
      have hdiff : p i - q i =
          (Real.sqrt (p i) - Real.sqrt (q i)) * (Real.sqrt (p i) + Real.sqrt (q i)) := by
        have h1 : (Real.sqrt (p i) - Real.sqrt (q i)) * (Real.sqrt (p i) + Real.sqrt (q i)) =
            Real.sqrt (p i) ^ 2 - Real.sqrt (q i) ^ 2 := by ring
        rw [h1, Real.sq_sqrt (hp i), Real.sq_sqrt (hq i)]
      rw [hdiff, abs_mul]
      congr 1
      exact abs_of_nonneg (add_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _))
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (s := Finset.univ)
      (f := fun i => |Real.sqrt (p i) - Real.sqrt (q i)|)
      (g := fun i => Real.sqrt (p i) + Real.sqrt (q i))
    have hA : ∑ i : ι, |Real.sqrt (p i) - Real.sqrt (q i)| ^ 2 = 2 - 2 * sF := by
      have hpt : ∀ i : ι, |Real.sqrt (p i) - Real.sqrt (q i)| ^ 2 =
          p i + q i - 2 * Real.sqrt (p i * q i) := by
        intro i
        rw [sq_abs, sub_sq, Real.sq_sqrt (hp i), Real.sq_sqrt (hq i),
            Real.sqrt_mul (hp i)]
        ring
      simp_rw [hpt, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [hp1, hq1]
      dsimp only [sF]
      ring
    have hB : ∑ i : ι, (Real.sqrt (p i) + Real.sqrt (q i)) ^ 2 = 2 + 2 * sF := by
      have hpt : ∀ i : ι, (Real.sqrt (p i) + Real.sqrt (q i)) ^ 2 =
          p i + q i + 2 * Real.sqrt (p i * q i) := by
        intro i
        rw [add_sq, Real.sq_sqrt (hp i), Real.sq_sqrt (hq i), Real.sqrt_mul (hp i)]
        ring
      simp_rw [hpt, Finset.sum_add_distrib, ← Finset.mul_sum]
      rw [hp1, hq1]
      dsimp only [sF]
      ring
    have hlhs : ∑ i : ι, |p i - q i| =
        ∑ i : ι, |Real.sqrt (p i) - Real.sqrt (q i)| * (Real.sqrt (p i) + Real.sqrt (q i)) :=
      Finset.sum_congr rfl (fun i _ => hfac i)
    rw [← hlhs, hA, hB] at hcs
    have htv_sq : tv ^ 2 = (1 / 4 : ℝ) * (∑ i, |p i - q i|) ^ 2 := by
      dsimp only [tv]; ring
    nlinarith
  have hub_rt : tv ≤ Real.sqrt (1 - sF ^ 2) := by
    have htv_nn : 0 ≤ tv := mul_nonneg (by norm_num) (Finset.sum_nonneg (fun i _ => abs_nonneg _))
    calc tv = Real.sqrt (tv ^ 2) := (Real.sqrt_sq htv_nn).symm
      _ ≤ Real.sqrt (1 - sF ^ 2) := Real.sqrt_le_sqrt hcs_ub
  exact ⟨hlb, hcs_ub, hub_rt⟩


/-! ## Elementary affine contraction -/

/-- **Elementary arithmetic.** For `p ∈ (0, 1)`, `d ≥ 2` and `1 / d < Fin`, the affine map
`Fout = (1 - p) Fin + p / d` satisfies `1 / d < Fout < Fin`. This is the arithmetic of the affine
formula only; identifying it with the fidelity of a depolarizing channel is not formalized. -/
theorem affine_fidelity_contraction (p d Fin : ℝ)
    (hp0 : 0 < p) (hp1 : p < 1) (hd : 2 ≤ d) (hF : 1 / d < Fin) :
    let Fout := (1 - p) * Fin + p / d
    (1 / d < Fout) ∧ (Fout < Fin) := by
  dsimp only
  have hd_pos : 0 < d := by linarith
  have h1 : 1 / d < (1 - p) * Fin + p / d := by
    have hmul : (1 - p) * (1 / d) < (1 - p) * Fin := mul_lt_mul_of_pos_left hF (by linarith)
    have hadd : (1 - p) * (1 / d) + p / d = 1 / d := by
      field_simp [ne_of_gt hd_pos]
      ring
    linarith
  have h2 : (1 - p) * Fin + p / d < Fin := by
    have hmul : p * (1 / d) < p * Fin := mul_lt_mul_of_pos_left hF hp0
    have hsimp : p * (1 / d) = p / d := by ring
    linarith
  exact ⟨h1, h2⟩

end Formal.Physics.QuantumBounds
