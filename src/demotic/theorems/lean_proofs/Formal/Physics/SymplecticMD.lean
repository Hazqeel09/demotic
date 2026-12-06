import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# Symplectic Velocity-Verlet Conservation, Euler Energy Blow-Up, and Langevin FDT Balance

Five exact geometric-numerical-integration and molecular-dynamics theorems for the harmonic
oscillator (`x'' = -ω^2 x`):
1. `euler_energy_blowup`: Explicit forward Euler `(x', v') = (x + h v, v - h ω^2 x)` inflates
   exact mechanical energy at EVERY step by `E(x', v') = (1 + ω^2 h^2) E(x, v) > E(x, v)`.
2. `verlet_symplectic_det`: Velocity-Verlet linear propagator matrix
   `M = [[1 - ω^2 h^2 / 2, h], [-ω^2 h (1 - ω^2 h^2 / 4), 1 - ω^2 h^2 / 2]]` has exact
   determinant `det M = 1` for EVERY `ω, h : ℝ` (exact symplectic phase-space volume conservation!).
3. `verlet_shadow_invar`: Velocity-Verlet preserves the exact modified shadow Hamiltonian
   `H̃(x, v) = (1 / 2) v^2 + (1 / 2) ω^2 (1 - ω^2 h^2 / 4) x^2` **identically** at every step
   `H̃(x', v') = H̃(x, v)`!
4. `verlet_stab_cutoff`: Shadow Hamiltonian `H̃` is strictly positive definite (bounded oscillation)
   if and only if `ω * h < 2` (`(ω h)^2 < 4`), whereas at `ω * h > 2` trace `|tr M| > 2` triggers
   exponential instability!
5. `langevin_fdt_balance`: Ornstein–Uhlenbeck / BAOAB Langevin thermostat velocity step
   `v' = γ v + σ ξ` (`γ ∈ (-1, 1)`, `E[ξ^2] = 1`) preserves equilibrium kinetic temperature
   `γ^2 (kT / m) + σ^2 = kT / m` if and only if `σ^2 = (1 - γ^2) (kT / m)` (exact discrete FDT!).
-/

namespace Formal.Physics.SymplecticMD

/-- Exact 1-step mechanical energy of a unit-mass harmonic oscillator `E(x, v) = (v^2 + ω^2 x^2) / 2`. -/
noncomputable def mechEnergy (ω x v : ℝ) : ℝ := (v ^ 2 + ω ^ 2 * x ^ 2) / 2

/-- Exact Velocity-Verlet position update `x' = x + h v - (1 / 2) h^2 ω^2 x`. -/
noncomputable def verletX (ω h x v : ℝ) : ℝ := (1 - ω ^ 2 * h ^ 2 / 2) * x + h * v

/-- Exact Velocity-Verlet velocity update `v' = v - (h / 2) ω^2 (x + x')`. -/
noncomputable def verletV (ω h x v : ℝ) : ℝ := -ω ^ 2 * h * (1 - ω ^ 2 * h ^ 2 / 4) * x + (1 - ω ^ 2 * h ^ 2 / 2) * v

/-- **Theorem 1 (Explicit Forward Euler Unconditional Energy Explosion).**
Under explicit Euler `(x', v') = (x + h v, v - h ω^2 x)`, mechanical energy obeys the exact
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

/-- **Theorem 2 (Velocity-Verlet Exact Unit Symplectic Determinant `det M = 1`).**
For ALL `ω, h : ℝ`, the Velocity-Verlet Jacobian matrix
`[[1 - ω^2 h^2 / 2, h], [-ω^2 h (1 - ω^2 h^2 / 4), 1 - ω^2 h^2 / 2]]` has determinant identically `1`. -/
theorem verlet_symplectic_det (ω h : ℝ) :
    (1 - ω ^ 2 * h ^ 2 / 2) * (1 - ω ^ 2 * h ^ 2 / 2) -
      h * (-ω ^ 2 * h * (1 - ω ^ 2 * h ^ 2 / 4)) = 1 := by
  ring

/-- **Theorem 3 (Velocity-Verlet Exact Shadow-Hamiltonian Conservation).**
For ALL `ω, h, x, v : ℝ`, the modified shadow Hamiltonian
`H̃(x, v) = (1 / 2) v^2 + (1 / 2) ω^2 (1 - ω^2 h^2 / 4) x^2` is conserved **identically**
under Velocity-Verlet: `H̃(verletX ω h x v, verletV ω h x v) = H̃(x, v)`. -/
theorem verlet_shadow_invar (ω h x v : ℝ) :
    let Htilde : ℝ → ℝ → ℝ := fun q p =>
      (1 / 2 : ℝ) * p ^ 2 + (1 / 2 : ℝ) * ω ^ 2 * (1 - ω ^ 2 * h ^ 2 / 4) * q ^ 2
    Htilde (verletX ω h x v) (verletV ω h x v) = Htilde x v := by
  dsimp [verletX, verletV]
  ring

/-- **Theorem 4 (Sharp Velocity-Verlet `ω h < 2` Stability Phase Transition).**
For `ω > 0, h > 0`:
(a) Shadow-Hamiltonian stiffness `1 - ω^2 h^2 / 4 > 0` iff `ω * h < 2`;
(b) Propagator trace `tr M = 2 - ω^2 h^2` satisfies `|tr M| < 2` iff `ω * h < 2`,
    and `tr M < -2` (exponential instability!) iff `2 < ω * h`. -/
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

/-- **Theorem 5 (Discrete Langevin Fluctuation–Dissipation Theorem Balance).**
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

end Formal.Physics.SymplecticMD
