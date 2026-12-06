import Formal.Physics.JarzynskiBounds
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Analysis.SpecialFunctions.Exp

/-!
# Jarzynski equality for a finite-state, discrete-time driven Markov protocol

Setting (Jarzynski 1997, discrete-time version as in e.g. Crooks 1998/1999 and Jarzynski 2011):
a finite state space `α`, inverse temperature `β`, a sequence of Hamiltonians `U t : α → ℝ`, and
Markov kernels `K t` (`t ≥ 1`) that each leave the Boltzmann distribution of `U t` invariant.
The system starts in the Boltzmann distribution of `U 0`.  At each step `t → t + 1` the
Hamiltonian is switched from `U t` to `U (t + 1)` with the state frozen (work
`U (t+1) (x t) - U t (x t)`), and then the state relaxes by `K (t+1)`.  The path probability is
the explicit Markov product and the total work is the sum of the switching works.

Proved here (no assumption of the conclusion):
* `pathProb_sum_eq_one`: the path measure is normalized;
* `jarzynski_equality_markov_protocol`: `E[exp(-β W)] = Z_n / Z_0 = exp(-β ΔF)`;
* `second_law_markov_protocol`: `ΔF ≤ E[W]` (Jensen);
* `jarzynski_estimator_bias_nonneg`: for the exponential-average estimator built from i.i.d.
  protocol runs, the dimensionless bias `jarzBias` is nonnegative.

Not formalized: the Crooks fluctuation theorem for the protocol, continuous-time or
continuous-state versions.
-/

open scoped BigOperators

namespace Solved.Physics.Jarzynski

open Solved.Stats Solved.Stats.Goodhart

set_option linter.unusedSectionVars false

section Protocol

variable {α : Type*} [Fintype α] [Nonempty α]

/-- Probability of the path `x 0, ..., x n`: `π_0(x 0) ∏_{t<n} K_{t+1}(x t, x (t+1))`,
defined by recursion on the number of steps. -/
noncomputable def pathProb (β : ℝ) (U : ℕ → α → ℝ) (K : ℕ → α → α → ℝ) :
    (n : ℕ) → (Fin (n + 1) → α) → ℝ
  | 0, x => boltzPMF β (U 0) (x 0)
  | n + 1, x =>
      pathProb β U K n (Fin.init x) *
        K (n + 1) (x (Fin.last n).castSucc) (x (Fin.last (n + 1)))

/-- Total work of the path: `∑_{t<n} (U_{t+1}(x t) - U_t(x t))`, defined by recursion. -/
def pathWork (U : ℕ → α → ℝ) : (n : ℕ) → (Fin (n + 1) → α) → ℝ
  | 0, _ => 0
  | n + 1, x =>
      pathWork U n (Fin.init x) +
        (U (n + 1) (x (Fin.last n).castSucc) - U n (x (Fin.last n).castSucc))

/-- Summing over paths of length `n + 2` splits into the last point and the first `n + 1`. -/
lemma sum_path_succ {n : ℕ} (F : (Fin (n + 2) → α) → ℝ) :
    ∑ x, F x = ∑ y : Fin (n + 1) → α, ∑ a : α, F (Fin.snoc y a) := by
  rw [← (Fin.snocEquiv (fun _ : Fin (n + 2) => α)).sum_comp, Fintype.sum_prod_type_right]
  rfl

lemma pathProb_snoc (β : ℝ) (U : ℕ → α → ℝ) (K : ℕ → α → α → ℝ) (n : ℕ)
    (y : Fin (n + 1) → α) (a : α) :
    pathProb β U K (n + 1) (Fin.snoc y a) = pathProb β U K n y * K (n + 1) (y (Fin.last n)) a := by
  simp [pathProb]

lemma pathWork_snoc (U : ℕ → α → ℝ) (n : ℕ) (y : Fin (n + 1) → α) (a : α) :
    pathWork U (n + 1) (Fin.snoc y a)
      = pathWork U n y + (U (n + 1) (y (Fin.last n)) - U n (y (Fin.last n))) := by
  simp [pathWork]

/-- Total probability of all paths is `1` when each `K t` is a stochastic kernel. -/
theorem pathProb_sum_eq_one (β : ℝ) (U : ℕ → α → ℝ) (K : ℕ → α → α → ℝ)
    (hK1 : ∀ t x, ∑ y, K t x y = 1) (n : ℕ) : ∑ x, pathProb β U K n x = 1 := by
  induction n with
  | zero =>
    rw [← (Equiv.funUnique (Fin 1) α).symm.sum_comp]
    simpa [pathProb] using boltzPMF_sum β (U 0)
  | succ n ih =>
    rw [sum_path_succ]
    simp_rw [pathProb_snoc, ← Finset.mul_sum, hK1, mul_one]
    exact ih

lemma pathProb_nonneg (β : ℝ) (U : ℕ → α → ℝ) (K : ℕ → α → α → ℝ)
    (hK0 : ∀ t x y, 0 ≤ K t x y) (n : ℕ) (x : Fin (n + 1) → α) :
    0 ≤ pathProb β U K n x := by
  induction n with
  | zero => exact (boltzPMF_pos β (U 0) _).le
  | succ n ih => exact mul_nonneg (ih _) (hK0 _ _ _)

/-- Gibbs invariance in unnormalized form. -/
lemma inv_unnorm {β : ℝ} {U : α → ℝ} {K : α → α → ℝ}
    (hinv : ∀ a, ∑ c, boltzPMF β U c * K c a = boltzPMF β U a) (a : α) :
    ∑ c, Real.exp (-β * U c) * K c a = Real.exp (-β * U a) := by
  have hZ : partFn β U ≠ 0 := (partFn_pos β U).ne'
  have h := hinv a
  unfold boltzPMF at h
  simp_rw [div_mul_eq_mul_div, ← Finset.sum_div] at h
  rwa [div_left_inj' hZ] at h

/-- Key induction: the work-weighted path sum, tracked together with an arbitrary test function
of the final state, equals the unnormalized Boltzmann weight of `U n` over `Z_0`. -/
theorem weighted_marginal (β : ℝ) (U : ℕ → α → ℝ) (K : ℕ → α → α → ℝ)
    (hinv : ∀ t a, ∑ c, boltzPMF β (U t) c * K t c a = boltzPMF β (U t) a)
    (n : ℕ) (g : α → ℝ) :
    ∑ x : Fin (n + 1) → α,
        pathProb β U K n x * Real.exp (-β * pathWork U n x) * g (x (Fin.last n))
      = (∑ a, Real.exp (-β * U n a) * g a) / partFn β (U 0) := by
  induction n generalizing g with
  | zero =>
    rw [← (Equiv.funUnique (Fin 1) α).symm.sum_comp, Finset.sum_div]
    refine Finset.sum_congr rfl fun a _ => ?_
    simp [pathProb, pathWork, boltzPMF]
    ring
  | succ n ih =>
    rw [sum_path_succ]
    have hstep : ∀ y : Fin (n + 1) → α,
        ∑ a, pathProb β U K (n + 1) (Fin.snoc y a)
            * Real.exp (-β * pathWork U (n + 1) (Fin.snoc y a))
            * g ((Fin.snoc y a : Fin (n + 2) → α) (Fin.last (n + 1)))
          = pathProb β U K n y * Real.exp (-β * pathWork U n y)
            * (Real.exp (-β * (U (n + 1) (y (Fin.last n)) - U n (y (Fin.last n))))
                * ∑ a, K (n + 1) (y (Fin.last n)) a * g a) := by
      intro y
      rw [Finset.mul_sum, Finset.mul_sum]
      refine Finset.sum_congr rfl fun a _ => ?_
      rw [pathProb_snoc, pathWork_snoc, Fin.snoc_last,
        show -β * (pathWork U n y + (U (n + 1) (y (Fin.last n)) - U n (y (Fin.last n))))
          = -β * pathWork U n y + -β * (U (n + 1) (y (Fin.last n)) - U n (y (Fin.last n))) by ring,
        Real.exp_add]
      ring
    simp_rw [hstep]
    rw [ih (fun c => Real.exp (-β * (U (n + 1) c - U n c)) * ∑ a, K (n + 1) c a * g a)]
    congr 1
    have hexp : ∀ c, Real.exp (-β * U n c) * Real.exp (-β * (U (n + 1) c - U n c))
        = Real.exp (-β * U (n + 1) c) := fun c => by
      rw [← Real.exp_add]; congr 1; ring
    calc ∑ c, Real.exp (-β * U n c) *
            (Real.exp (-β * (U (n + 1) c - U n c)) * ∑ a, K (n + 1) c a * g a)
        = ∑ c, ∑ a, Real.exp (-β * U (n + 1) c) * K (n + 1) c a * g a := by
          refine Finset.sum_congr rfl fun c _ => ?_
          rw [← mul_assoc, hexp, Finset.mul_sum]
          refine Finset.sum_congr rfl fun a _ => by ring
      _ = ∑ a, (∑ c, Real.exp (-β * U (n + 1) c) * K (n + 1) c a) * g a := by
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [Finset.sum_mul]
      _ = ∑ a, Real.exp (-β * U (n + 1) a) * g a := by
          refine Finset.sum_congr rfl fun a _ => ?_
          rw [inv_unnorm (hinv (n + 1)) a]

/-- **Jarzynski equality for a finite-state discrete-time Markov protocol.**
Under the stated modelling assumptions (stochastic kernels `K t`, each leaving the Boltzmann
distribution of `U t` invariant, initial state Boltzmann for `U 0`),
`E[exp(-β W)] = Z_n / Z_0`, where the expectation is over the path measure `pathProb`
and `W = pathWork`. -/
theorem jarzynski_equality_markov_protocol (β : ℝ) (U : ℕ → α → ℝ) (K : ℕ → α → α → ℝ)
    (hinv : ∀ t a, ∑ c, boltzPMF β (U t) c * K t c a = boltzPMF β (U t) a) (n : ℕ) :
    ∑ x, pathProb β U K n x * Real.exp (-β * pathWork U n x)
      = partFn β (U n) / partFn β (U 0) := by
  have h := weighted_marginal β U K hinv n (fun _ => 1)
  simpa [partFn] using h

/-- Jarzynski equality in free-energy form: `E[exp(-β W)] = exp(-β ΔF)` with
`ΔF = F(U n) - F(U 0)`, for `β > 0`. -/
theorem jarzynski_equality_free_energy {β : ℝ} (hβ : 0 < β) (U : ℕ → α → ℝ)
    (K : ℕ → α → α → ℝ)
    (hinv : ∀ t a, ∑ c, boltzPMF β (U t) c * K t c a = boltzPMF β (U t) a) (n : ℕ) :
    ∑ x, pathProb β U K n x * Real.exp (-β * pathWork U n x)
      = Real.exp (-β * (helmholtzF β (U n) - helmholtzF β (U 0))) := by
  rw [jarzynski_equality_markov_protocol β U K hinv n]
  have hn := partFn_pos β (U n)
  have h0 := partFn_pos β (U 0)
  have : -β * (helmholtzF β (U n) - helmholtzF β (U 0))
      = Real.log (partFn β (U n) / partFn β (U 0)) := by
    unfold helmholtzF
    rw [Real.log_div hn.ne' h0.ne']
    field_simp
    ring
  rw [this, Real.exp_log (div_pos hn h0)]

/-- **Second law for the protocol** (Jensen applied to the Jarzynski equality):
`ΔF ≤ E[W]`. -/
theorem second_law_markov_protocol {β : ℝ} (hβ : 0 < β) (U : ℕ → α → ℝ)
    (K : ℕ → α → α → ℝ) (hK0 : ∀ t x y, 0 ≤ K t x y) (hK1 : ∀ t x, ∑ y, K t x y = 1)
    (hinv : ∀ t a, ∑ c, boltzPMF β (U t) c * K t c a = boltzPMF β (U t) a) (n : ℕ) :
    helmholtzF β (U n) - helmholtzF β (U 0)
      ≤ ∑ x, pathProb β U K n x * pathWork U n x := by
  have hJ := convexOn_exp.map_sum_le (t := Finset.univ) (w := pathProb β U K n)
    (p := fun x => -β * pathWork U n x)
    (fun x _ => pathProb_nonneg β U K hK0 n x) (pathProb_sum_eq_one β U K hK1 n)
    (fun _ _ => Set.mem_univ _)
  simp only [smul_eq_mul] at hJ
  have hsum : ∑ x, pathProb β U K n x * (-β * pathWork U n x)
      = -β * ∑ x, pathProb β U K n x * pathWork U n x := by
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun x _ => by ring
  rw [hsum] at hJ
  have hle := (Real.exp_le_exp.mp (by
    calc Real.exp (-β * ∑ x, pathProb β U K n x * pathWork U n x)
        ≤ ∑ x, pathProb β U K n x * Real.exp (-β * pathWork U n x) := hJ
      _ = Real.exp (-β * (helmholtzF β (U n) - helmholtzF β (U 0))) :=
          jarzynski_equality_free_energy hβ U K hinv n))
  nlinarith

/-- **Bias of the exponential-average estimator on protocol runs.**
With `Y = exp(-β (W - ΔF))` (so `E[Y] = 1` by the Jarzynski equality) and `N ≥ 1` independent
protocol runs, the dimensionless bias `jarzBias N p Y = β (E[ΔF_hat] - ΔF) ≥ 0`. -/
theorem jarzynski_estimator_bias_nonneg {β : ℝ} (hβ : 0 < β) (U : ℕ → α → ℝ)
    (K : ℕ → α → α → ℝ) (hK0 : ∀ t x y, 0 ≤ K t x y) (hK1 : ∀ t x, ∑ y, K t x y = 1)
    (hinv : ∀ t a, ∑ c, boltzPMF β (U t) c * K t c a = boltzPMF β (U t) a)
    (n : ℕ) {N : ℕ} (hN : 0 < N) :
    0 ≤ jarzBias N (pathProb β U K n)
      (fun x => Real.exp (-β * (pathWork U n x - (helmholtzF β (U n) - helmholtzF β (U 0))))) := by
  refine jarzynski_bias_nonneg hN (pathProb_nonneg β U K hK0 n)
    (pathProb_sum_eq_one β U K hK1 n) (fun x => Real.exp_pos _) ?_
  unfold finMean
  have hJ := jarzynski_equality_free_energy hβ U K hinv n
  have : ∀ x, pathProb β U K n x
      * Real.exp (-β * (pathWork U n x - (helmholtzF β (U n) - helmholtzF β (U 0))))
      = (pathProb β U K n x * Real.exp (-β * pathWork U n x))
        * Real.exp (β * (helmholtzF β (U n) - helmholtzF β (U 0))) := fun x => by
    rw [mul_assoc, ← Real.exp_add]
    congr 2; ring
  simp_rw [this, ← Finset.sum_mul, hJ, ← Real.exp_add]
  simp

end Protocol

end Solved.Physics.Jarzynski
