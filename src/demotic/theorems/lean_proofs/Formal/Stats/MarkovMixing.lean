import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Matrix.Mul
import Mathlib.Tactic

/-!
# Finite reversible Markov chains: L²(π) contraction and total-variation mixing

A finite reversible Markov chain is a record `RevChain n`: a row-stochastic matrix `P` on
`Fin n`, a strictly positive probability vector `π` and detailed balance `π i * P i j = π j * P j i`.

Results (Levin–Peres–Wilmer, *Markov Chains and Mixing Times*, 2nd ed., Ch. 12–13):

* `l2_step_contraction`, `l2_contraction_pow`: if `|⟨g, P g⟩_π| ≤ c ‖g‖²_π` for every `π`-mean-zero
  `g` (that is, `c` bounds the spectral radius of `P` on the mean-zero subspace, stated
  variationally), then `‖P^t f − π f‖²_π ≤ c^{2t} ‖f − π f‖²_π`.
* `tv_bound_pow`: `(∑_y |P^t(x,y) − π y|)² ≤ c^{2t} (1/π x − 1)` (the Cauchy–Schwarz
  step `tv_l2_cauchy_schwarz` plus reversibility).
* `gapVar_le_dirichlet`/`lazy_spectral_bound`: for a lazy chain (`P i i ≥ 1/2`) with variational
  Dirichlet gap `γ`, one may take `c = 1 − γ`.
* `tv_mixing_time`: `t ≥ ln(1/(2 ε √π_min))/γ` implies `TV(P^t(x,·), π) ≤ ε`.
* `two_state_gap`: the lazy two-state chain has Dirichlet gap exactly `2p` and eigenvalue `1 − 2p`.

The Cheeger inequality for such chains is in `Formal.Stats.MarkovCheeger`.
Eigenvalues are never used: all spectral quantities are variational.
-/

namespace Formal.Stats.MarkovMixing

open scoped BigOperators
open Matrix

/-- A finite reversible Markov chain on `Fin n` with stationary distribution `pi`. -/
structure RevChain (n : ℕ) where
  /-- Transition matrix. -/
  P : Matrix (Fin n) (Fin n) ℝ
  /-- Stationary distribution. -/
  pi : Fin n → ℝ
  nonneg : ∀ i j, 0 ≤ P i j
  row_sum : ∀ i, ∑ j, P i j = 1
  pi_pos : ∀ i, 0 < pi i
  pi_sum : ∑ i, pi i = 1
  /-- Detailed balance. -/
  rev : ∀ i j, pi i * P i j = pi j * P j i

variable {n : ℕ} (C : RevChain n)

/-- The inner product `⟨f, g⟩_π = ∑ π_i f_i g_i`. -/
noncomputable def ip (f g : Fin n → ℝ) : ℝ := ∑ i, C.pi i * (f i * g i)

/-- The mean `π f = ∑ π_i f_i`. -/
noncomputable def mean (f : Fin n → ℝ) : ℝ := ∑ i, C.pi i * f i

/-- The centred function `f − π f`. -/
noncomputable def dev (f : Fin n → ℝ) : Fin n → ℝ := fun i => f i - mean C f

/-- The variance `‖f − π f‖²_π`. -/
noncomputable def var (f : Fin n → ℝ) : ℝ := ip C (dev C f) (dev C f)

/-- The Dirichlet form `ℰ(f) = ½ ∑_{i,j} π_i P_{ij} (f_i − f_j)²`. -/
noncomputable def dirichlet (f : Fin n → ℝ) : ℝ :=
  (1 / 2) * ∑ i, ∑ j, C.pi i * C.P i j * (f i - f j) ^ 2

lemma ip_comm (f g : Fin n → ℝ) : ip C f g = ip C g f :=
  Finset.sum_congr rfl fun i _ => by ring

lemma ip_nonneg (f : Fin n → ℝ) : 0 ≤ ip C f f :=
  Finset.sum_nonneg fun i _ => mul_nonneg (C.pi_pos i).le (mul_self_nonneg _)

lemma dirichlet_nonneg (f : Fin n → ℝ) : 0 ≤ dirichlet C f :=
  mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ =>
    mul_nonneg (mul_nonneg (C.pi_pos i).le (C.nonneg i j)) (sq_nonneg _))

/-- Stationarity: `∑_i π_i P_{ij} = π_j`. -/
lemma stationary (j : Fin n) : ∑ i, C.pi i * C.P i j = C.pi j := by
  have : ∀ i, C.pi i * C.P i j = C.pi j * C.P j i := fun i => C.rev i j
  simp_rw [this, ← Finset.mul_sum, C.row_sum, mul_one]

lemma P_const (m : ℝ) : C.P.mulVec (fun _ => m) = fun _ => m := by
  funext i
  simp only [Matrix.mulVec, dotProduct, ← Finset.sum_mul, C.row_sum, one_mul]

lemma mean_step (f : Fin n → ℝ) : mean C (C.P.mulVec f) = mean C f := by
  unfold mean
  simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  have h := stationary C j
  calc ∑ i, C.pi i * (C.P i j * f j) = (∑ i, C.pi i * C.P i j) * f j := by
        rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun i _ => by ring
    _ = C.pi j * f j := by rw [h]

/-- Self-adjointness of `P` in `L²(π)` (detailed balance). -/
lemma ip_step (f g : Fin n → ℝ) :
    ip C (C.P.mulVec f) g = ip C f (C.P.mulVec g) := by
  unfold ip
  simp only [Matrix.mulVec, dotProduct, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  have := C.rev j i
  calc C.pi j * (C.P j i * f i * g j) = (C.pi j * C.P j i) * (f i * g j) := by ring
    _ = (C.pi i * C.P i j) * (f i * g j) := by rw [this]
    _ = C.pi i * (f i * (C.P i j * g j)) := by ring

lemma mean_dev (f : Fin n → ℝ) : mean C (dev C f) = 0 := by
  have h : ∑ i, C.pi i * (f i - mean C f) = (∑ i, C.pi i * f i) - (∑ i, C.pi i) * mean C f := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  show ∑ i, C.pi i * (f i - mean C f) = 0
  rw [h, C.pi_sum, one_mul]
  exact sub_self _

lemma dev_step (f : Fin n → ℝ) : dev C (C.P.mulVec f) = C.P.mulVec (dev C f) := by
  funext i
  have h1 : C.P.mulVec (dev C f) = C.P.mulVec f - C.P.mulVec (fun _ => mean C f) := by
    rw [← Matrix.mulVec_sub]; rfl
  rw [h1, P_const]
  simp [dev, mean_step]

/-- Core Hilbert-space step: a two-sided form bound `|⟨g,Pg⟩| ≤ c‖g‖²` on the mean-zero subspace
gives the operator-norm bound `‖Pg‖² ≤ c²‖g‖²` (polarisation + self-adjointness). -/
theorem l2_step_contraction (c : ℝ) (hc0 : 0 ≤ c)
    (hc : ∀ g, mean C g = 0 → |ip C g (C.P.mulVec g)| ≤ c * ip C g g)
    (g : Fin n → ℝ) (hg : mean C g = 0) :
    ip C (C.P.mulVec g) (C.P.mulVec g) ≤ c ^ 2 * ip C g g := by
  set a := ip C (C.P.mulVec g) (C.P.mulVec g) with ha
  set b := ip C g g with hb
  have hPg : mean C (C.P.mulVec g) = 0 := by rw [mean_step, hg]
  -- for every real `s`, `2 s a ≤ c (b + s² a)`
  have key : ∀ s : ℝ, 2 * s * a ≤ c * (b + s ^ 2 * a) := by
    intro s
    set h : Fin n → ℝ := fun i => s * C.P.mulVec g i with hh
    have hmh : mean C h = 0 := by
      have : mean C h = s * mean C (C.P.mulVec g) := by
        unfold mean; rw [Finset.mul_sum]
        exact Finset.sum_congr rfl fun i _ => by simp only [hh]; ring
      rw [this, hPg, mul_zero]
    set u : Fin n → ℝ := fun i => g i + h i with hu
    set v : Fin n → ℝ := fun i => g i - h i with hv
    have hmu : mean C u = 0 := by
      unfold mean at *
      simp only [hu, mul_add, Finset.sum_add_distrib]; rw [hg, hmh]; ring
    have hmv : mean C v = 0 := by
      unfold mean at *
      simp only [hv, mul_sub, Finset.sum_sub_distrib]; rw [hg, hmh]; ring
    have hPh : C.P.mulVec h = fun i => s * C.P.mulVec (C.P.mulVec g) i := by
      have : h = s • C.P.mulVec g := rfl
      rw [this, Matrix.mulVec_smul]; rfl
    have hPu : C.P.mulVec u = fun i => C.P.mulVec g i + C.P.mulVec h i := by
      have : u = g + h := rfl
      rw [this, Matrix.mulVec_add]; rfl
    have hPv : C.P.mulVec v = fun i => C.P.mulVec g i - C.P.mulVec h i := by
      have : v = g - h := rfl
      rw [this, Matrix.mulVec_sub]; rfl
    have hcross : ip C g (C.P.mulVec h) = s * a := by
      rw [hPh, ha]
      unfold ip
      have e := ip_step C g (C.P.mulVec g)
      unfold ip at e
      rw [Finset.mul_sum]
      calc ∑ i, C.pi i * (g i * (s * C.P.mulVec (C.P.mulVec g) i))
          = s * ∑ i, C.pi i * (g i * C.P.mulVec (C.P.mulVec g) i) := by
            rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
        _ = s * ∑ i, C.pi i * (C.P.mulVec g i * C.P.mulVec g i) := by rw [← e]
        _ = ∑ i, s * (C.pi i * (C.P.mulVec g i * C.P.mulVec g i)) := by rw [Finset.mul_sum]
    have hcross' : ip C h (C.P.mulVec g) = s * a := by
      rw [ha]; unfold ip
      rw [Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by simp only [hh]; ring
    -- the quadratic forms
    have hdiff : ip C u (C.P.mulVec u) - ip C v (C.P.mulVec v) = 4 * (s * a) := by
      have e1 : ip C u (C.P.mulVec u) - ip C v (C.P.mulVec v) =
          2 * ip C g (C.P.mulVec h) + 2 * ip C h (C.P.mulVec g) := by
        unfold ip
        rw [hPu, hPv, ← Finset.sum_sub_distrib, Finset.mul_sum, Finset.mul_sum,
          ← Finset.sum_add_distrib]
        refine Finset.sum_congr rfl fun i _ => ?_
        simp only [hu, hv]
        ring
      rw [e1, hcross, hcross']; ring
    have hsum : ip C u u + ip C v v = 2 * b + 2 * (s ^ 2 * a) := by
      unfold ip
      simp only [hu, hv, hb, ha, hh, ip, ← Finset.sum_add_distrib, Finset.mul_sum]
      refine Finset.sum_congr rfl fun i _ => ?_
      ring
    have hu1 := (abs_le.mp (hc u hmu)).2
    have hv1 := (abs_le.mp (hc v hmv)).1
    nlinarith [hu1, hv1, hdiff, hsum]
  rcases hc0.eq_or_lt with h0 | hpos
  · have := key 1
    rw [← h0] at this ⊢
    nlinarith [ip_nonneg C (C.P.mulVec g)]
  · have := key (1 / c)
    have hc' : c ≠ 0 := hpos.ne'
    have e : c * (b + (1 / c) ^ 2 * a) = c * b + a / c := by field_simp
    have e2 : 2 * (1 / c) * a = 2 * a / c := by field_simp
    rw [e, e2] at this
    have : a / c ≤ c * b := by
      have : 2 * a / c = a / c + a / c := by ring
      linarith
    rw [div_le_iff₀ hpos] at this
    nlinarith

/-- One-step variance contraction for an arbitrary function. -/
theorem var_step (c : ℝ) (hc0 : 0 ≤ c)
    (hc : ∀ g, mean C g = 0 → |ip C g (C.P.mulVec g)| ≤ c * ip C g g)
    (f : Fin n → ℝ) : var C (C.P.mulVec f) ≤ c ^ 2 * var C f := by
  unfold var
  rw [dev_step]
  exact l2_step_contraction C c hc0 hc (dev C f) (mean_dev C f)

/-- **L²(π) contraction.** Under the variational spectral-radius bound `c`, the variance of
`P^t f` decays like `c^{2t}`: `‖P^t f − π f‖²_π ≤ (c²)^t ‖f − π f‖²_π`. -/
theorem l2_contraction_pow (c : ℝ) (hc0 : 0 ≤ c)
    (hc : ∀ g, mean C g = 0 → |ip C g (C.P.mulVec g)| ≤ c * ip C g g)
    (f : Fin n → ℝ) (t : ℕ) :
    var C ((C.P ^ t).mulVec f) ≤ (c ^ 2) ^ t * var C f := by
  induction t with
  | zero => simp
  | succ k ih =>
    have e : (C.P ^ (k + 1)).mulVec f = C.P.mulVec ((C.P ^ k).mulVec f) := by
      rw [pow_succ', Matrix.mulVec_mulVec]
    rw [e, pow_succ']
    calc var C (C.P.mulVec ((C.P ^ k).mulVec f))
        ≤ c ^ 2 * var C ((C.P ^ k).mulVec f) := var_step C c hc0 hc _
      _ ≤ c ^ 2 * ((c ^ 2) ^ k * var C f) :=
          mul_le_mul_of_nonneg_left ih (sq_nonneg c)
      _ = c ^ 2 * (c ^ 2) ^ k * var C f := by ring

/-- Detailed balance for all powers. -/
lemma pow_rev (t : ℕ) (i j : Fin n) :
    C.pi i * (C.P ^ t) i j = C.pi j * (C.P ^ t) j i := by
  induction t generalizing i j with
  | zero =>
    by_cases h : i = j
    · subst h; rfl
    · simp [h, Ne.symm h]
  | succ k ih =>
    have e1 : (C.P ^ (k + 1)) i j = ∑ l, C.P i l * (C.P ^ k) l j := by
      rw [pow_succ', Matrix.mul_apply]
    have e2 : (C.P ^ (k + 1)) j i = ∑ l, (C.P ^ k) j l * C.P l i := by
      rw [pow_succ, Matrix.mul_apply]
    rw [e1, e2, Finset.mul_sum, Finset.mul_sum]
    refine Finset.sum_congr rfl fun l _ => ?_
    have h1 := C.rev i l
    have h2 := ih l j
    have h3 := ih j l
    calc C.pi i * (C.P i l * (C.P ^ k) l j) = (C.pi i * C.P i l) * (C.P ^ k) l j := by ring
      _ = (C.pi l * C.P l i) * (C.P ^ k) l j := by rw [h1]
      _ = C.P l i * (C.pi l * (C.P ^ k) l j) := by ring
      _ = C.P l i * (C.pi j * (C.P ^ k) j l) := by rw [h2]
      _ = C.pi j * ((C.P ^ k) j l * C.P l i) := by ring

/-- **Cauchy–Schwarz bridge** (total variation vs. chi-square): for `π > 0` summing to 1 and any
`μ`, `(∑ |μ_i − π_i|)² ≤ ∑ π_i (μ_i/π_i − 1)²`. -/
theorem tv_l2_cauchy_schwarz {ι : Type*} [Fintype ι]
    (pi mu : ι → ℝ) (hpi : ∀ i, 0 < pi i) (hpi1 : ∑ i, pi i = 1) :
    (∑ i, |mu i - pi i|) ^ 2 ≤ ∑ i, pi i * (mu i / pi i - 1) ^ 2 := by
  have hrew : ∀ i : ι, |mu i - pi i| =
      Real.sqrt (pi i) * (Real.sqrt (pi i) * |mu i / pi i - 1|) := by
    intro i
    have hpos := hpi i
    have hsq : Real.sqrt (pi i) * Real.sqrt (pi i) = pi i := Real.mul_self_sqrt (le_of_lt hpos)
    have hfac : mu i - pi i = pi i * (mu i / pi i - 1) := by
      field_simp [ne_of_gt hpos]
    calc |mu i - pi i| = pi i * |mu i / pi i - 1| := by rw [hfac, abs_mul, abs_of_pos hpos]
      _ = (Real.sqrt (pi i) * Real.sqrt (pi i)) * |mu i / pi i - 1| := by rw [hsq]
      _ = Real.sqrt (pi i) * (Real.sqrt (pi i) * |mu i / pi i - 1|) := by ring
  simp_rw [hrew]
  have hcs := Finset.sum_mul_sq_le_sq_mul_sq (s := Finset.univ)
    (f := fun i => Real.sqrt (pi i))
    (g := fun i => Real.sqrt (pi i) * |mu i / pi i - 1|)
  have hf : ∑ i : ι, Real.sqrt (pi i) ^ 2 = 1 := by
    simp_rw [Real.sq_sqrt (le_of_lt (hpi _))]
    exact hpi1
  have hg : ∑ i : ι, (Real.sqrt (pi i) * |mu i / pi i - 1|) ^ 2 =
      ∑ i : ι, pi i * (mu i / pi i - 1) ^ 2 := by
    apply Finset.sum_congr rfl
    intro i _
    rw [mul_pow, Real.sq_sqrt (le_of_lt (hpi i)), sq_abs]
  rw [hf, one_mul, hg] at hcs
  exact hcs

/-- **Total-variation bound** (Levin–Peres–Wilmer, 2nd ed., Lemma 12.18(i) and the proof of Thm 12.4): for every start `x`
and `t`, `(∑_y |P^t(x,y) − π_y|)² ≤ (c²)^t (1/π_x − 1)`, where `c` is a variational spectral
bound as in `l2_contraction_pow`.  (`∑_y |·| = 2 TV`.) -/
theorem tv_bound_pow (c : ℝ) (hc0 : 0 ≤ c)
    (hc : ∀ g, mean C g = 0 → |ip C g (C.P.mulVec g)| ≤ c * ip C g g)
    (x : Fin n) (t : ℕ) :
    (∑ y, |(C.P ^ t) x y - C.pi y|) ^ 2 ≤ (c ^ 2) ^ t * (1 / C.pi x - 1) := by
  classical
  set f : Fin n → ℝ := fun y => if y = x then 1 / C.pi x else 0 with hf
  have hpx := C.pi_pos x
  have hmean : mean C f = 1 := by
    unfold mean
    rw [Finset.sum_eq_single x]
    · simp [hf]; field_simp
    · intro y _ hy; simp [hf, hy]
    · intro h; exact absurd (Finset.mem_univ x) h
  have hfx : f x = 1 / C.pi x := by simp [hf]
  have hfy : ∀ y, y ≠ x → f y = 0 := fun y hy => by simp [hf, hy]
  have hvar : var C f = 1 / C.pi x - 1 := by
    unfold var dev ip
    rw [hmean]
    have : ∀ y, C.pi y * ((f y - 1) * (f y - 1)) =
        C.pi y + (if y = x then 1 / C.pi x - 2 else 0) := by
      intro y
      by_cases hy : y = x
      · subst hy
        simp only [↓reduceIte, hfx]
        field_simp
        ring
      · simp only [hy, ↓reduceIte, hfy y hy]; ring
    simp_rw [this]
    rw [Finset.sum_add_distrib, C.pi_sum]
    simp
    ring
  -- mean is preserved by powers
  have hmean_pow : ∀ k : ℕ, mean C ((C.P ^ k).mulVec f) = mean C f := by
    intro k
    induction k with
    | zero => simp
    | succ k ih =>
      rw [pow_succ', ← Matrix.mulVec_mulVec, mean_step, ih]
  set g : Fin n → ℝ := (C.P ^ t).mulVec f with hg
  have hgy : ∀ y, g y = (C.P ^ t) x y / C.pi y := by
    intro y
    have hy := C.pi_pos y
    simp only [hg, Matrix.mulVec, dotProduct]
    rw [Finset.sum_eq_single x]
    · rw [hfx]
      have := pow_rev C t x y
      field_simp
      linarith
    · intro z _ hz; rw [hfy z hz, mul_zero]
    · intro h; exact absurd (Finset.mem_univ x) h
  have hvg : var C g = ∑ y, C.pi y * ((C.P ^ t) x y / C.pi y - 1) ^ 2 := by
    unfold var dev ip
    rw [hg, hmean_pow t, hmean]
    refine Finset.sum_congr rfl fun y _ => ?_
    show C.pi y * ((g y - 1) * (g y - 1)) = _
    rw [hgy y]; ring
  calc (∑ y, |(C.P ^ t) x y - C.pi y|) ^ 2
      ≤ ∑ y, C.pi y * ((C.P ^ t) x y / C.pi y - 1) ^ 2 :=
        tv_l2_cauchy_schwarz C.pi (fun y => (C.P ^ t) x y) C.pi_pos C.pi_sum
    _ = var C g := hvg.symm
    _ ≤ (c ^ 2) ^ t * var C f := l2_contraction_pow C c hc0 hc f t
    _ = (c ^ 2) ^ t * (1 / C.pi x - 1) := by rw [hvar]

/-- Spectral mixing-time ceiling (real-variable algebra):
`exp(-tγ)/(2√p) ≤ ε ↔ ln(1/(2ε√p))/γ ≤ t`. -/
theorem mixing_time_ceiling (gam pmin eps t : ℝ)
    (hgam : 0 < gam) (hp : 0 < pmin) (heps : 0 < eps) :
    Real.exp (-t * gam) / (2 * Real.sqrt pmin) ≤ eps ↔
      Real.log (1 / (2 * eps * Real.sqrt pmin)) / gam ≤ t := by
  have hs : 0 < Real.sqrt pmin := Real.sqrt_pos.mpr hp
  have h2s : 0 < 2 * Real.sqrt pmin := by positivity
  have hprod : 0 < 2 * eps * Real.sqrt pmin := by positivity
  have hlog_inv : Real.log (1 / (2 * eps * Real.sqrt pmin)) =
      -Real.log (2 * eps * Real.sqrt pmin) := by
    rw [one_div, Real.log_inv]
  rw [div_le_iff₀ h2s, hlog_inv, div_le_iff₀ hgam]
  have hrhs : eps * (2 * Real.sqrt pmin) = 2 * eps * Real.sqrt pmin := by ring
  rw [hrhs]
  constructor
  · intro h
    have h1 := Real.log_le_log (Real.exp_pos _) h
    rw [Real.log_exp] at h1
    linarith
  · intro h
    have h1 : -t * gam ≤ Real.log (2 * eps * Real.sqrt pmin) := by linarith
    have h2 := Real.exp_le_exp.mpr h1
    rwa [Real.exp_log hprod] at h2

/-- **Total-variation mixing time** for a chain with variational spectral bound `1 − γ`:
if `t ≥ ln(1/(2 ε √p)) / γ` (with `p ≤ π_x` for all `x`) then
`TV(P^t(x,·), π) = ½ ∑_y |P^t(x,y) − π_y| ≤ ε`. -/
theorem tv_mixing_time (γ pmin eps : ℝ) (hγ0 : 0 < γ) (hγ1 : γ ≤ 1)
    (hsp : ∀ g, mean C g = 0 → |ip C g (C.P.mulVec g)| ≤ (1 - γ) * ip C g g)
    (hp : 0 < pmin) (hpx : ∀ x, pmin ≤ C.pi x) (heps : 0 < eps)
    (x : Fin n) (t : ℕ)
    (ht : Real.log (1 / (2 * eps * Real.sqrt pmin)) / γ ≤ (t : ℝ)) :
    (1 / 2) * ∑ y, |(C.P ^ t) x y - C.pi y| ≤ eps := by
  have hc0 : 0 ≤ 1 - γ := by linarith
  have hS := tv_bound_pow C (1 - γ) hc0 hsp x t
  have hS0 : 0 ≤ ∑ y, |(C.P ^ t) x y - C.pi y| := Finset.sum_nonneg fun _ _ => abs_nonneg _
  have hpx0 := C.pi_pos x
  have hspm := Real.sqrt_pos.mpr hp
  set S := ∑ y, |(C.P ^ t) x y - C.pi y| with hSdef
  set e := Real.exp (-(t : ℝ) * γ) with he
  have hdec : (1 - γ) ^ t ≤ e := by
    have h1 : 1 - γ ≤ Real.exp (-γ) := by linarith [Real.add_one_le_exp (-γ)]
    have := pow_le_pow_left₀ hc0 h1 t
    rw [← Real.exp_nat_mul] at this
    have harg : (t : ℝ) * -γ = -(t : ℝ) * γ := by ring
    rwa [harg] at this
  have hinv : 1 / C.pi x - 1 ≤ 1 / pmin := by
    have : 1 / C.pi x ≤ 1 / pmin := one_div_le_one_div_of_le hp (hpx x)
    linarith
  have hS2 : S ^ 2 * pmin ≤ e ^ 2 := by
    have h1 : ((1 - γ) ^ 2) ^ t = ((1 - γ) ^ t) ^ 2 := by rw [← pow_mul, ← pow_mul, mul_comm]
    have h2 : ((1 - γ) ^ t) ^ 2 ≤ e ^ 2 := pow_le_pow_left₀ (pow_nonneg hc0 t) hdec 2
    have h3 : (1 / C.pi x - 1) ≤ 1 / pmin := hinv
    have h4 : S ^ 2 ≤ e ^ 2 * (1 / pmin) := by
      calc S ^ 2 ≤ ((1 - γ) ^ 2) ^ t * (1 / C.pi x - 1) := hS
        _ ≤ ((1 - γ) ^ 2) ^ t * (1 / pmin) :=
            mul_le_mul_of_nonneg_left h3 (pow_nonneg (sq_nonneg _) t)
        _ ≤ e ^ 2 * (1 / pmin) := by
            rw [h1]; exact mul_le_mul_of_nonneg_right h2 (by positivity)
    calc S ^ 2 * pmin ≤ e ^ 2 * (1 / pmin) * pmin := mul_le_mul_of_nonneg_right h4 hp.le
      _ = e ^ 2 := by field_simp
  have hS3 : S * Real.sqrt pmin ≤ e := by
    have : (S * Real.sqrt pmin) ^ 2 ≤ e ^ 2 := by
      rw [mul_pow, Real.sq_sqrt hp.le]; exact hS2
    exact (pow_le_pow_iff_left₀ (by positivity) (Real.exp_pos _).le (by norm_num)).mp this
  have hceil := (mixing_time_ceiling γ pmin eps (t : ℝ) hγ0 hp heps).mpr ht
  have hS4 : S / 2 ≤ e / (2 * Real.sqrt pmin) := by
    rw [div_le_div_iff₀ (by norm_num) (by positivity)]
    nlinarith
  linarith

/-! ### Dirichlet form, variational gap, laziness -/

/-- The three double sums behind the Dirichlet form. -/
lemma sum_A (f : Fin n → ℝ) : ∑ i, ∑ j, C.pi i * C.P i j * f i ^ 2 = ip C f f := by
  unfold ip
  refine Finset.sum_congr rfl fun i _ => ?_
  calc ∑ j, C.pi i * C.P i j * f i ^ 2 = (C.pi i * ∑ j, C.P i j) * f i ^ 2 := by
        rw [Finset.mul_sum, Finset.sum_mul]
    _ = C.pi i * (f i * f i) := by rw [C.row_sum]; ring

lemma sum_B (f : Fin n → ℝ) : ∑ i, ∑ j, C.pi i * C.P i j * f j ^ 2 = ip C f f := by
  unfold ip
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  calc ∑ i, C.pi i * C.P i j * f j ^ 2 = (∑ i, C.pi i * C.P i j) * f j ^ 2 := by
        rw [Finset.sum_mul]
    _ = C.pi j * (f j * f j) := by rw [stationary]; ring

lemma sum_C (f : Fin n → ℝ) :
    ∑ i, ∑ j, C.pi i * C.P i j * (f i * f j) = ip C f (C.P.mulVec f) := by
  unfold ip
  simp only [Matrix.mulVec, dotProduct, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
  ring

/-- `ℰ(f) = ‖f‖² − ⟨f, P f⟩`. -/
theorem dirichlet_eq (f : Fin n → ℝ) :
    dirichlet C f = ip C f f - ip C f (C.P.mulVec f) := by
  have h : ∀ i j, C.pi i * C.P i j * (f i - f j) ^ 2 =
      C.pi i * C.P i j * f i ^ 2 - 2 * (C.pi i * C.P i j * (f i * f j))
        + C.pi i * C.P i j * f j ^ 2 := fun i j => by ring
  unfold dirichlet
  simp_rw [h, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
  rw [sum_A, sum_B, sum_C]
  ring

/-- `⟨g, P g⟩ ≥ −‖g‖²` for every reversible chain. -/
theorem neg_ip_le (g : Fin n → ℝ) : -ip C g g ≤ ip C g (C.P.mulVec g) := by
  have h0 : 0 ≤ ∑ i, ∑ j, C.pi i * C.P i j * (g i + g j) ^ 2 :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ =>
      mul_nonneg (mul_nonneg (C.pi_pos i).le (C.nonneg i j)) (sq_nonneg _)
  have h : ∀ i j, C.pi i * C.P i j * (g i + g j) ^ 2 =
      C.pi i * C.P i j * g i ^ 2 + 2 * (C.pi i * C.P i j * (g i * g j))
        + C.pi i * C.P i j * g j ^ 2 := fun i j => by ring
  simp_rw [h, Finset.sum_add_distrib, ← Finset.mul_sum] at h0
  rw [sum_A, sum_B, sum_C] at h0
  linarith

/-- The un-lazified chain `2P − I` of a lazy chain `P` (`P i i ≥ 1/2`) is again a reversible chain. -/
noncomputable def unlazy (hlazy : ∀ i, 1 / 2 ≤ C.P i i) : RevChain n where
  P := (2 : ℝ) • C.P - 1
  pi := C.pi
  nonneg := fun i j => by
    by_cases h : i = j
    · subst h; simp; linarith [hlazy i]
    · simpa [Matrix.one_apply_ne h] using C.nonneg i j
  row_sum := fun i => by
    simp [Matrix.one_apply, Finset.sum_sub_distrib, ← Finset.mul_sum, C.row_sum]
    norm_num
  pi_pos := C.pi_pos
  pi_sum := C.pi_sum
  rev := fun i j => by
    by_cases h : i = j
    · subst h; rfl
    · simp [h, Ne.symm h, mul_left_comm, C.rev i j]

/-- A lazy reversible chain is positive semidefinite in `L²(π)`: `⟨g, P g⟩ ≥ 0`. -/
theorem lazy_ip_nonneg (hlazy : ∀ i, 1 / 2 ≤ C.P i i) (g : Fin n → ℝ) :
    0 ≤ ip C g (C.P.mulVec g) := by
  have h := neg_ip_le (unlazy C hlazy) g
  have e : (unlazy C hlazy).P.mulVec g = fun i => 2 * C.P.mulVec g i - g i := by
    funext i
    simp [unlazy, Matrix.sub_mulVec, Matrix.smul_mulVec]
  have e2 : ip (unlazy C hlazy) g ((unlazy C hlazy).P.mulVec g) =
      2 * ip C g (C.P.mulVec g) - ip C g g := by
    rw [e]
    show ∑ i, C.pi i * (g i * (2 * C.P.mulVec g i - g i)) =
      2 * ∑ i, C.pi i * (g i * C.P.mulVec g i) - ∑ i, C.pi i * (g i * g i)
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  have e3 : ip (unlazy C hlazy) g g = ip C g g := rfl
  linarith

/-- The variational Dirichlet gap
`γ = inf { ℰ(f) / ‖f‖²_π : π f = 0, ‖f‖²_π > 0 }` (the infimum of the empty set is `0`). -/
noncomputable def gapVar : ℝ :=
  sInf {r | ∃ f : Fin n → ℝ, mean C f = 0 ∧ 0 < ip C f f ∧ r = dirichlet C f / ip C f f}

lemma gapVar_nonneg : 0 ≤ gapVar C := by
  apply Real.sInf_nonneg
  rintro r ⟨f, _, hf, rfl⟩
  exact div_nonneg (dirichlet_nonneg C f) hf.le

/-- Poincaré inequality for the variational gap: `γ ‖f‖² ≤ ℰ(f)` on mean-zero `f`. -/
theorem gapVar_le_dirichlet (f : Fin n → ℝ) (hf : mean C f = 0) :
    gapVar C * ip C f f ≤ dirichlet C f := by
  rcases (ip_nonneg C f).eq_or_lt with h0 | hpos
  · rw [← h0, mul_zero]; exact dirichlet_nonneg C f
  · have hb : BddBelow {r | ∃ f : Fin n → ℝ, mean C f = 0 ∧ 0 < ip C f f ∧
        r = dirichlet C f / ip C f f} := by
      refine ⟨0, ?_⟩
      rintro r ⟨g, _, hg, rfl⟩
      exact div_nonneg (dirichlet_nonneg C g) hg.le
    have := csInf_le hb ⟨f, hf, hpos, rfl⟩
    rwa [le_div_iff₀ hpos] at this

/-- **Spectral bound from the gap for lazy chains.** If `P i i ≥ 1/2` and `γ ‖g‖² ≤ ℰ(g)` on
mean-zero `g`, then `|⟨g, P g⟩| ≤ (1 − γ) ‖g‖²`. -/
theorem lazy_spectral_bound (hlazy : ∀ i, 1 / 2 ≤ C.P i i) (γ : ℝ)
    (hγ : ∀ g, mean C g = 0 → γ * ip C g g ≤ dirichlet C g) :
    ∀ g, mean C g = 0 → |ip C g (C.P.mulVec g)| ≤ (1 - γ) * ip C g g := by
  intro g hg
  have h1 := hγ g hg
  rw [dirichlet_eq] at h1
  have h2 := lazy_ip_nonneg C hlazy g
  rw [abs_of_nonneg h2]
  linarith

/-- **Lazy-chain mixing in total variation, from the variational gap.** For a lazy reversible
chain with `0 < γ := gapVar` `≤ 1`, `t ≥ ln(1/(2ε√p))/γ` implies `TV ≤ ε`. -/
theorem lazy_tv_mixing_time (hlazy : ∀ i, 1 / 2 ≤ C.P i i)
    (hγ0 : 0 < gapVar C) (hγ1 : gapVar C ≤ 1)
    (pmin eps : ℝ) (hp : 0 < pmin) (hpx : ∀ x, pmin ≤ C.pi x) (heps : 0 < eps)
    (x : Fin n) (t : ℕ)
    (ht : Real.log (1 / (2 * eps * Real.sqrt pmin)) / gapVar C ≤ (t : ℝ)) :
    (1 / 2) * ∑ y, |(C.P ^ t) x y - C.pi y| ≤ eps :=
  tv_mixing_time C (gapVar C) pmin eps hγ0 hγ1
    (lazy_spectral_bound C hlazy _ (gapVar_le_dirichlet C)) hp hpx heps x t ht

/-! ### The lazy two-state chain -/

/-- The symmetric two-state chain `[[1-p, p], [p, 1-p]]` with uniform stationary law. -/
noncomputable def twoState (p : ℝ) (h0 : 0 < p) (h1 : p ≤ 1 / 2) : RevChain 2 where
  P := !![1 - p, p; p, 1 - p]
  pi := fun _ => 1 / 2
  nonneg := fun i j => by
    fin_cases i <;> fin_cases j <;> simp <;> linarith
  row_sum := fun i => by
    fin_cases i <;> simp
  pi_pos := fun _ => by norm_num
  pi_sum := by simp
  rev := fun i j => by
    fin_cases i <;> fin_cases j <;> simp

/-- Eigenpairs of the two-state chain: `P 1 = 1` and `P (1,−1) = (1 − 2p)(1,−1)`;
(Informal remark, not proved in Lean: as the trace is `2 − 2p`, the spectrum is `{1, 1 − 2p}`.) -/
theorem two_state_eigen (p : ℝ) (h0 : 0 < p) (h1 : p ≤ 1 / 2) :
    (twoState p h0 h1).P.mulVec ![1, 1] = ![1, 1] ∧
    (twoState p h0 h1).P.mulVec ![1, -1] = (1 - 2 * p) • ![1, -1] := by
  constructor
  · ext i; fin_cases i <;> simp [twoState, Matrix.mulVec, dotProduct, Fin.sum_univ_two]
  · ext i; fin_cases i <;> simp [twoState, Matrix.mulVec, dotProduct, Fin.sum_univ_two] <;> ring

/-- **Exact gap of the two-state chain**: the variational Dirichlet gap is `2p`. -/
theorem two_state_gap (p : ℝ) (h0 : 0 < p) (h1 : p ≤ 1 / 2) :
    gapVar (twoState p h0 h1) = 2 * p := by
  unfold gapVar
  have hset : {r | ∃ f : Fin 2 → ℝ, mean (twoState p h0 h1) f = 0 ∧
      0 < ip (twoState p h0 h1) f f ∧
      r = dirichlet (twoState p h0 h1) f / ip (twoState p h0 h1) f f} = {2 * p} := by
    ext r
    simp only [Set.mem_ofPred_eq, Set.mem_singleton_iff]
    constructor
    · rintro ⟨f, hm, hpos, rfl⟩
      simp only [mean, ip, dirichlet, twoState, Fin.sum_univ_two] at hm hpos ⊢
      simp at hm hpos ⊢
      have hf1 : f 1 = -f 0 := by linarith
      rw [hf1] at hpos ⊢
      have hne : f 0 ≠ 0 := by
        intro h; rw [h] at hpos; simp at hpos
      field_simp
      ring
    · rintro rfl
      refine ⟨![1, -1], ?_, ?_, ?_⟩
      · simp [mean, twoState, Fin.sum_univ_two]
      · simp [ip, twoState, Fin.sum_univ_two]
      · simp [ip, dirichlet, twoState, Fin.sum_univ_two]; ring
  rw [hset, csInf_singleton]

end Formal.Stats.MarkovMixing
