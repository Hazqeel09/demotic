import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# Velocity-Verlet and Explicit Euler for the Harmonic Oscillator; Discrete Langevin Variance Balance

**Scope: the one-dimensional unit-mass harmonic oscillator `x'' = -ω² x` only**, plus an
elementary variance recursion for a discrete Ornstein–Uhlenbeck step. Nothing here concerns
general (anharmonic, many-body) molecular dynamics.

1. `euler_energy_blowup`: one explicit Euler step multiplies `E = (v² + ω² x²)/2` by `1 + ω² h²`;
   `euler_energy_iter` gives the `n`-step factor.
2. `verlet_symplectic_det`: the Velocity-Verlet one-step matrix has determinant `1`.
3. `verlet_shadow_invar`, `verlet_shadow_iter`: Velocity-Verlet preserves the quadratic form
   `H̃(x, v) = v²/2 + ω² (1 - ω² h²/4) x²/2` at every step (identity; HLW Ch. IX is the general theory).
4. `verlet_stab_cutoff`, `verlet_unstable_eigen`: `tr M = 2 - ω² h²`; `|tr M| < 2` iff `ω h < 2`;
   for `ω h > 2` there is a real eigenvalue `λ` with `|λ| > 1` and a nonzero eigenvector, so the
   corresponding iterates grow like `|λ|^n`.
5. `langevin_fdt_balance`: fixed point of the variance recursion `s ↦ γ² s + σ²` (the
   variance of `γ v + σ ξ` for independent unit-variance noise `ξ`; independence is a modelling
   assumption, not formalized).
-/

namespace Formal.Physics.SymplecticMD

/-- One-step mechanical energy of a unit-mass harmonic oscillator `E(x, v) = (v^2 + ω^2 x^2) / 2`. -/
noncomputable def mechEnergy (ω x v : ℝ) : ℝ := (v ^ 2 + ω ^ 2 * x ^ 2) / 2

/-- Velocity-Verlet position update `x' = x + h v - (1 / 2) h^2 ω^2 x`. -/
noncomputable def verletX (ω h x v : ℝ) : ℝ := (1 - ω ^ 2 * h ^ 2 / 2) * x + h * v

/-- Velocity-Verlet velocity update (after substituting `x'`; see `verletV_eq`). -/
noncomputable def verletV (ω h x v : ℝ) : ℝ := -ω ^ 2 * h * (1 - ω ^ 2 * h ^ 2 / 4) * x + (1 - ω ^ 2 * h ^ 2 / 2) * v

/-- **Theorem 1 (explicit Euler energy growth for the harmonic oscillator).**
Under explicit Euler `(x', v') = (x + h v, v - h ω^2 x)`, mechanical energy obeys the
stepwise amplification `E(x', v') = (1 + ω^2 h^2) * E(x, v)`, strictly growing whenever `ω h ≠ 0`
and `E(x, v) > 0`. -/
theorem euler_energy_blowup {ω h x v : ℝ} (hω : ω ≠ 0) (hh : h ≠ 0) :
    mechEnergy ω (x + h * v) (v - h * ω ^ 2 * x) = (1 + ω ^ 2 * h ^ 2) * mechEnergy ω x v ∧
      (0 < mechEnergy ω x v → mechEnergy ω x v < mechEnergy ω (x + h * v) (v - h * ω ^ 2 * x)) := by
  have hid : mechEnergy ω (x + h * v) (v - h * ω ^ 2 * x) =
      (1 + ω ^ 2 * h ^ 2) * mechEnergy ω x v := by
    dsimp [mechEnergy]; ring
  refine ⟨hid, ?_⟩
  intro hE
  rw [hid]
  have hpos : 0 < ω ^ 2 * h ^ 2 := mul_pos (sq_pos_of_ne_zero hω) (sq_pos_of_ne_zero hh)
  nlinarith

/-- **Theorem 2 (Velocity-Verlet one-step matrix has determinant 1).**
For all `ω, h : ℝ`, the Velocity-Verlet Jacobian matrix
`[[1 - ω^2 h^2 / 2, h], [-ω^2 h (1 - ω^2 h^2 / 4), 1 - ω^2 h^2 / 2]]` has determinant identically `1`. -/
theorem verlet_symplectic_det (ω h : ℝ) :
    (1 - ω ^ 2 * h ^ 2 / 2) * (1 - ω ^ 2 * h ^ 2 / 2) -
      h * (-ω ^ 2 * h * (1 - ω ^ 2 * h ^ 2 / 4)) = 1 := by
  ring

/-- **Theorem 3 (Velocity-Verlet conserves the modified quadratic form).**
For ALL `ω, h, x, v : ℝ`, the modified shadow Hamiltonian
`H̃(x, v) = (1 / 2) v^2 + (1 / 2) ω^2 (1 - ω^2 h^2 / 4) x^2` is conserved
under Velocity-Verlet: `H̃(verletX ω h x v, verletV ω h x v) = H̃(x, v)`. -/
theorem verlet_shadow_invar (ω h x v : ℝ) :
    let Htilde : ℝ → ℝ → ℝ := fun q p =>
      (1 / 2 : ℝ) * p ^ 2 + (1 / 2 : ℝ) * ω ^ 2 * (1 - ω ^ 2 * h ^ 2 / 4) * q ^ 2
    Htilde (verletX ω h x v) (verletV ω h x v) = Htilde x v := by
  dsimp [verletX, verletV]
  ring

/-- **Theorem 4 (trace criterion `ω h < 2` for the Velocity-Verlet matrix).**
For `ω > 0, h > 0`:
(a) Shadow-Hamiltonian stiffness `1 - ω^2 h^2 / 4 > 0` iff `ω * h < 2`;
(b) Propagator trace `tr M = 2 - ω^2 h^2` satisfies `|tr M| < 2` iff `ω * h < 2`,
    and `tr M < -2`  iff `2 < ω * h`. -/
theorem verlet_stab_cutoff {ω h : ℝ} (hω : 0 < ω) (hh : 0 < h) :
    (0 < 1 - ω ^ 2 * h ^ 2 / 4 ↔ ω * h < 2) ∧
    (|2 - ω ^ 2 * h ^ 2| < 2 ↔ ω * h < 2) ∧
    (2 - ω ^ 2 * h ^ 2 < -2 ↔ 2 < ω * h) := by
  have hprod : 0 < ω * h := mul_pos hω hh
  have hsq : ω ^ 2 * h ^ 2 = (ω * h) ^ 2 := by ring
  refine ⟨?_, ?_, ?_⟩
  · rw [hsq]
    constructor <;> intro H <;> nlinarith
  · rw [hsq, abs_lt]
    constructor
    · rintro ⟨h1, _⟩; nlinarith
    · intro hlt; constructor <;> nlinarith
  · rw [hsq]
    constructor <;> intro H <;> nlinarith

/-- **Theorem 5 (fixed point of the discrete Ornstein–Uhlenbeck variance recursion).**
For damping factor `γ` (`|γ| < 1`), thermal velocity variance `vT = k_B T / m > 0`, and noise
variance `σ2 ≥ 0`, stationary kinetic energy `γ^2 * vT + σ2 = vT` holds if and only if
`σ2 = (1 - γ^2) * vT` (strictly positive whenever `|γ| < 1`). -/
theorem langevin_fdt_balance {γ vT σ2 : ℝ} (hγ : |γ| < 1) (hvT : 0 < vT) :
    (γ ^ 2 * vT + σ2 = vT ↔ σ2 = (1 - γ ^ 2) * vT) ∧ 0 < (1 - γ ^ 2) * vT := by
  have hγ2 : γ ^ 2 < 1 := by
    have : |γ| ^ 2 < 1 := by nlinarith [abs_nonneg γ]
    rwa [sq_abs] at this
  refine ⟨?_, mul_pos (sub_pos.mpr hγ2) hvT⟩
  constructor <;> intro h <;> linarith

/-- The Velocity-Verlet velocity update agrees with its defining form
`v' = v - (h/2) ω² (x + x')`, `x' = x + h v - (h²/2) ω² x`. -/
theorem verletV_eq (ω h x v : ℝ) :
    verletV ω h x v = v - (h / 2) * ω ^ 2 * (x + verletX ω h x v) := by
  dsimp [verletV, verletX]; ring

/-- `n` Velocity-Verlet steps. -/
noncomputable def verletIter (ω h : ℝ) : ℕ → ℝ × ℝ → ℝ × ℝ
  | 0, s => s
  | n + 1, s => verletIter ω h n (verletX ω h s.1 s.2, verletV ω h s.1 s.2)

/-- The shadow quadratic form is conserved over any number of Verlet steps. -/
theorem verlet_shadow_iter (ω h : ℝ) (n : ℕ) (s : ℝ × ℝ) :
    (1 / 2 : ℝ) * (verletIter ω h n s).2 ^ 2 +
        (1 / 2 : ℝ) * ω ^ 2 * (1 - ω ^ 2 * h ^ 2 / 4) * (verletIter ω h n s).1 ^ 2 =
      (1 / 2 : ℝ) * s.2 ^ 2 + (1 / 2 : ℝ) * ω ^ 2 * (1 - ω ^ 2 * h ^ 2 / 4) * s.1 ^ 2 := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    rw [verletIter, ih]
    exact verlet_shadow_invar ω h s.1 s.2

/-- `n` explicit Euler steps. -/
def eulerIter (ω h : ℝ) : ℕ → ℝ × ℝ → ℝ × ℝ
  | 0, s => s
  | n + 1, s => eulerIter ω h n (s.1 + h * s.2, s.2 - h * ω ^ 2 * s.1)

/-- Explicit Euler multiplies the energy by `(1 + ω² h²)^n` after `n` steps. -/
theorem euler_energy_iter (ω h : ℝ) (n : ℕ) (s : ℝ × ℝ) :
    mechEnergy ω (eulerIter ω h n s).1 (eulerIter ω h n s).2 =
      (1 + ω ^ 2 * h ^ 2) ^ n * mechEnergy ω s.1 s.2 := by
  induction n generalizing s with
  | zero => simp [eulerIter]
  | succ n ih =>
    rw [eulerIter, ih, pow_succ]
    dsimp [mechEnergy]; ring

/-- **Instability for `ω h > 2`.** For `ω, h > 0` with `2 < ω h` there is a real `λ` with `|λ| > 1`
and the nonzero vector `(h, λ - c)`, `c = 1 - ω² h²/2`, which one Velocity-Verlet step multiplies by
`λ`; hence its `n`-th iterate is `λ^n` times itself and grows geometrically. -/
theorem verlet_unstable_eigen {ω h : ℝ} (_hω : 0 < ω) (_hh : 0 < h) (hωh : 2 < ω * h) :
    ∃ lam : ℝ, 1 < |lam| ∧
      verletX ω h h (lam - (1 - ω ^ 2 * h ^ 2 / 2)) = lam * h ∧
      verletV ω h h (lam - (1 - ω ^ 2 * h ^ 2 / 2)) =
        lam * (lam - (1 - ω ^ 2 * h ^ 2 / 2)) := by
  set c : ℝ := 1 - ω ^ 2 * h ^ 2 / 2 with hc
  have hprod : 4 < (ω * h) ^ 2 := by nlinarith
  have hcl : c < -1 := by
    have : ω ^ 2 * h ^ 2 = (ω * h) ^ 2 := by ring
    rw [hc, this]; linarith
  have hs0 : 0 ≤ c ^ 2 - 1 := by nlinarith
  set s : ℝ := Real.sqrt (c ^ 2 - 1) with hs
  have hss : s ^ 2 = c ^ 2 - 1 := Real.sq_sqrt hs0
  have hsnn : 0 ≤ s := Real.sqrt_nonneg _
  refine ⟨c - s, ?_, ?_, ?_⟩
  · have : c - s < -1 := by linarith
    rw [abs_of_neg (by linarith)]; linarith
  · dsimp [verletX]; rw [← hc]; ring
  · dsimp [verletV]
    have hd : -ω ^ 2 * h * (1 - ω ^ 2 * h ^ 2 / 4) * h = c ^ 2 - 1 := by
      rw [hc]; ring
    have e : -ω ^ 2 * h * (1 - ω ^ 2 * h ^ 2 / 4) * h + c * (-s) = (c - s) * (-s) := by
      rw [hd]; nlinarith [hss]
    calc -ω ^ 2 * h * (1 - ω ^ 2 * h ^ 2 / 4) * h + (1 - ω ^ 2 * h ^ 2 / 2) * (c - s - (1 - ω ^ 2 * h ^ 2 / 2))
        = -ω ^ 2 * h * (1 - ω ^ 2 * h ^ 2 / 4) * h + c * (-s) := by rw [← hc]; ring
      _ = (c - s) * (-s) := e
      _ = (c - s) * (c - s - (1 - ω ^ 2 * h ^ 2 / 2)) := by rw [← hc]; ring

theorem verletIter_succ (ω h : ℝ) (n : ℕ) (s : ℝ × ℝ) :
    verletIter ω h (n + 1) s =
      (verletX ω h (verletIter ω h n s).1 (verletIter ω h n s).2,
        verletV ω h (verletIter ω h n s).1 (verletIter ω h n s).2) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih => rw [verletIter, ih (_), verletIter]

/-- An eigenvector of one Verlet step is scaled by `lam^n` after `n` steps. -/
theorem verletIter_eigen {ω h lam x v : ℝ} (hx : verletX ω h x v = lam * x)
    (hv : verletV ω h x v = lam * v) (n : ℕ) :
    verletIter ω h n (x, v) = (lam ^ n * x, lam ^ n * v) := by
  induction n with
  | zero => simp [verletIter]
  | succ n ih =>
    rw [verletIter_succ, ih]
    simp only [verletX, verletV] at hx hv ⊢
    refine Prod.ext ?_ ?_
    · simp only []
      rw [pow_succ]; linear_combination lam ^ n * hx
    · simp only []
      rw [pow_succ]; linear_combination lam ^ n * hv

end Formal.Physics.SymplecticMD
