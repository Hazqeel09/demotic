import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Formal.Stats.Divergence

/-!
# Wald's identity and the SPRT expected-sample-size lower bound (finite alphabet, bounded horizon)

Setting.  Observations are i.i.d. draws from a probability mass function `q` on a finite type `X`.
A deterministic (non-randomised) sequential procedure with horizon `T` is a map `stop : List X → Bool`
of the history observed so far (newest observation first); sampling stops at the first history with
`stop h = true`, or at length `T`, whichever comes first.  `seqE q stop n h F` is the expectation of
`F (stopped history)` when `n` more draws are allowed from history `h`; it is the standard
backward-induction (decision-tree) form of the expectation over the i.i.d. product space,
and every bounded stopping time of the coordinate filtration on `X^T` is of this form (not proved in Lean).  Randomised rules are not covered.

Results.
1. `wald_identity`: `E[S_τ] = μ E[τ]` with `S_n = ∑_{i ≤ n} z(X_i)` and `μ = ∑ q z`.
2. `sprt_asn_lower_bound`: for i.i.d. laws `q1, q0` with full support, any stopping rule and any
   decision event `A` determined by the stopped history,
   `binKL (P1 A) (P0 A) ≤ KL(q1 ‖ q0) · E1[τ]`  (Wald's lower bound on the expected sample size, obtained
   without assuming Wald's identity).
3. `binKL_floor`: `a log(1/b) - log 2 ≤ binKL a b` for `a, b ∈ (0,1)`.
4. `sprt_asn_lower_bound_error_form`: the same bound in `(α, β)` form.
-/

open scoped BigOperators

namespace Formal.Stats.WaldSequential

open Solved.Stats

variable {X : Type*} [Fintype X]

/-- Expectation of `F` at the stopped history when at most `n` further i.i.d. draws from `q` are
allowed, starting from history `h`, under the stopping rule `stop`. -/
noncomputable def seqE (q : X → ℝ) (stop : List X → Bool) : ℕ → List X → (List X → ℝ) → ℝ
  | 0, h, F => F h
  | n + 1, h, F => if stop h then F h else ∑ x, q x * seqE q stop n (x :: h) F

lemma seqE_const {q : X → ℝ} (hq : ∑ x, q x = 1) (stop : List X → Bool) (c : ℝ) :
    ∀ (n : ℕ) (h : List X), seqE q stop n h (fun _ => c) = c := by
  intro n
  induction n with
  | zero => intro h; rfl
  | succ n ih =>
    intro h
    simp only [seqE]
    split_ifs
    · rfl
    · simp only [ih]; rw [← Finset.sum_mul, hq, one_mul]

lemma seqE_sub_smul (q : X → ℝ) (stop : List X → Bool) (F G : List X → ℝ) (c : ℝ) :
    ∀ (n : ℕ) (h : List X),
      seqE q stop n h (fun g => F g - c * G g) = seqE q stop n h F - c * seqE q stop n h G := by
  intro n
  induction n with
  | zero => intro h; rfl
  | succ n ih =>
    intro h
    simp only [seqE]
    split_ifs
    · rfl
    · have : ∀ x, q x * seqE q stop n (x :: h) (fun g => F g - c * G g) =
          q x * seqE q stop n (x :: h) F - c * (q x * seqE q stop n (x :: h) G) := by
        intro x; rw [ih]; ring
      simp_rw [this]
      rw [Finset.sum_sub_distrib, ← Finset.mul_sum]

/-- Partial sum of the increments `z` along a history. -/
def partialSum (z : X → ℝ) (g : List X) : ℝ := (g.map z).sum

/-- **Wald's identity** (i.i.d. increments on a finite alphabet, bounded stopping time):
`E[S_τ - μ τ] = 0`, i.e. `E[S_τ] = μ E[τ]`, for every stopping rule `stop` and horizon `T`.
(Wald 1944; see Durrett, *Probability: Theory and Examples*, the section on Wald's equation, numbering edition-dependent; it also follows from Doob optional stopping, Williams, *Probability with Martingales*, 10.10.) -/
theorem wald_identity {q : X → ℝ} (hq : ∑ x, q x = 1) (z : X → ℝ) (stop : List X → Bool)
    (T : ℕ) :
    seqE q stop T [] (fun g => partialSum z g) =
      (∑ x, q x * z x) * seqE q stop T [] (fun g => (g.length : ℝ)) := by
  set μ := ∑ x, q x * z x with hμ
  have key : ∀ (n : ℕ) (h : List X),
      seqE q stop n h (fun g => partialSum z g - μ * (g.length : ℝ)) =
        partialSum z h - μ * (h.length : ℝ) := by
    intro n
    induction n with
    | zero => intro h; rfl
    | succ n ih =>
      intro h
      simp only [seqE]
      split_ifs
      · rfl
      · simp only [ih]
        have : ∀ x, q x * (partialSum z (x :: h) - μ * ((x :: h).length : ℝ)) =
            q x * z x + (partialSum z h - μ * (h.length : ℝ) - μ) * q x := by
          intro x; simp only [partialSum, List.map_cons, List.sum_cons, List.length_cons]; push_cast; ring
        simp_rw [this]
        rw [Finset.sum_add_distrib, ← Finset.mul_sum, hq, ← hμ]
        ring
  have h0 := key T []
  rw [seqE_sub_smul] at h0
  simp [partialSum] at h0
  linarith

/-- Support/range invariant relating the two success probabilities of a decision event. -/
def Inv (a b : ℝ) : Prop :=
  0 ≤ a ∧ a ≤ 1 ∧ 0 ≤ b ∧ b ≤ 1 ∧ (a = 0 ↔ b = 0) ∧ (a = 1 ↔ b = 1)

lemma sum_eq_zero_iff_pos {q c : X → ℝ} (hq : ∀ x, 0 < q x) (hc : ∀ x, 0 ≤ c x) :
    ∑ x, q x * c x = 0 ↔ ∀ x, c x = 0 := by
  rw [Finset.sum_eq_zero_iff_of_nonneg (fun x _ => mul_nonneg (hq x).le (hc x))]
  refine ⟨fun h x => ?_, fun h x _ => by simp [h x]⟩
  have := h x (Finset.mem_univ x)
  rcases mul_eq_zero.mp this with h1 | h1
  · exact absurd h1 (hq x).ne'
  · exact h1

lemma inv_step {q1 q0 : X → ℝ} (hq1 : ∀ x, 0 < q1 x) (hq0 : ∀ x, 0 < q0 x)
    (h1 : ∑ x, q1 x = 1) (h0 : ∑ x, q0 x = 1) {a1 a0 : X → ℝ}
    (hI : ∀ x, Inv (a1 x) (a0 x)) :
    Inv (∑ x, q1 x * a1 x) (∑ x, q0 x * a0 x) := by
  have bounds : ∀ (q a : X → ℝ), (∀ x, 0 < q x) → ∑ x, q x = 1 → (∀ x, 0 ≤ a x) →
      (∀ x, a x ≤ 1) → 0 ≤ ∑ x, q x * a x ∧ ∑ x, q x * a x ≤ 1 := by
    intro q a hq hs ha0 ha1
    refine ⟨Finset.sum_nonneg fun x _ => mul_nonneg (hq x).le (ha0 x), ?_⟩
    calc ∑ x, q x * a x ≤ ∑ x, q x * 1 :=
          Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (ha1 x) (hq x).le
      _ = 1 := by simp [hs]
  obtain ⟨b1, b1'⟩ := bounds q1 a1 hq1 h1 (fun x => (hI x).1) (fun x => (hI x).2.1)
  obtain ⟨b0, b0'⟩ := bounds q0 a0 hq0 h0 (fun x => (hI x).2.2.1) (fun x => (hI x).2.2.2.1)
  refine ⟨b1, b1', b0, b0', ?_, ?_⟩
  · rw [sum_eq_zero_iff_pos hq1 (fun x => (hI x).1), sum_eq_zero_iff_pos hq0 (fun x => (hI x).2.2.1)]
    exact forall_congr' fun x => (hI x).2.2.2.2.1
  · have e1 : ∑ x, q1 x * a1 x = 1 ↔ ∑ x, q1 x * (1 - a1 x) = 0 := by
      have : ∑ x, q1 x * (1 - a1 x) = 1 - ∑ x, q1 x * a1 x := by
        simp_rw [mul_sub, mul_one]; rw [Finset.sum_sub_distrib, h1]
      rw [this]; constructor <;> intro h <;> linarith
    have e0 : ∑ x, q0 x * a0 x = 1 ↔ ∑ x, q0 x * (1 - a0 x) = 0 := by
      have : ∑ x, q0 x * (1 - a0 x) = 1 - ∑ x, q0 x * a0 x := by
        simp_rw [mul_sub, mul_one]; rw [Finset.sum_sub_distrib, h0]
      rw [this]; constructor <;> intro h <;> linarith
    rw [e1, e0, sum_eq_zero_iff_pos hq1 (fun x => sub_nonneg.mpr (hI x).2.1),
      sum_eq_zero_iff_pos hq0 (fun x => sub_nonneg.mpr (hI x).2.2.2.1)]
    refine forall_congr' fun x => ?_
    have := (hI x).2.2.2.2.2
    constructor <;> intro h
    · have : a1 x = 1 := by linarith
      have := this ▸ (hI x).2.2.2.2.2.mp this
      linarith [(hI x).2.2.2.2.2.mp (by linarith : a1 x = 1)]
    · have : a0 x = 1 := by linarith
      linarith [(hI x).2.2.2.2.2.mpr this]

/-- Log-sum inequality without the positivity of the total mass of `v`. -/
lemma log_sum_ineq' {u v : X → ℝ} (hu : ∀ x, 0 ≤ u x) (hv : ∀ x, 0 ≤ v x)
    (habs : ∀ x, u x ≠ 0 → 0 < v x) :
    (∑ x, u x) * Real.log ((∑ x, u x) / (∑ x, v x)) ≤ ∑ x, u x * Real.log (u x / v x) := by
  by_cases hV : 0 < ∑ x, v x
  · exact log_sum_ineq hu hv habs hV
  · have hV0 : ∑ x, v x = 0 :=
      le_antisymm (not_lt.mp hV) (Finset.sum_nonneg fun x _ => hv x)
    have hv0 : ∀ x, v x = 0 :=
      fun x => (Finset.sum_eq_zero_iff_of_nonneg (fun x _ => hv x)).mp hV0 x (Finset.mem_univ x)
    have hu0 : ∀ x, u x = 0 := by
      intro x; by_contra hne; have := habs x hne; rw [hv0 x] at this; exact lt_irrefl _ this
    simp [hu0]

lemma part_split (q1 q0 a b : ℝ) (hq1 : 0 < q1) (hq0 : 0 < q0) (h : a = 0 ↔ b = 0) :
    q1 * a * Real.log (q1 * a / (q0 * b)) = q1 * a * (Real.log (q1 / q0) + Real.log (a / b)) := by
  by_cases ha : a = 0
  · simp [ha]
  · have hb : b ≠ 0 := fun hb => ha (h.mpr hb)
    have : q1 * a / (q0 * b) = (q1 / q0) * (a / b) := by field_simp
    rw [this, Real.log_mul (div_pos hq1 hq0).ne' (div_ne_zero ha hb)]

/-- Chain rule / data-processing step: grouping the next observation `x` with the conditional
decision probabilities `a1 x`, `a0 x` can only lose divergence. -/
lemma chain_step {q1 q0 : X → ℝ} (hq1 : ∀ x, 0 < q1 x) (hq0 : ∀ x, 0 < q0 x)
    (h1 : ∑ x, q1 x = 1) (h0 : ∑ x, q0 x = 1) {a1 a0 : X → ℝ}
    (hI : ∀ x, Inv (a1 x) (a0 x)) :
    binKL (∑ x, q1 x * a1 x) (∑ x, q0 x * a0 x) ≤
      ∑ x, q1 x * (Real.log (q1 x / q0 x) + binKL (a1 x) (a0 x)) := by
  have hA : ∑ x, q1 x * (1 - a1 x) = 1 - ∑ x, q1 x * a1 x := by
    simp_rw [mul_sub, mul_one]; rw [Finset.sum_sub_distrib, h1]
  have hB : ∑ x, q0 x * (1 - a0 x) = 1 - ∑ x, q0 x * a0 x := by
    simp_rw [mul_sub, mul_one]; rw [Finset.sum_sub_distrib, h0]
  have p1 := log_sum_ineq' (u := fun x => q1 x * a1 x) (v := fun x => q0 x * a0 x)
    (fun x => mul_nonneg (hq1 x).le (hI x).1) (fun x => mul_nonneg (hq0 x).le (hI x).2.2.1)
    (fun x hx => by
      have : a1 x ≠ 0 := fun h => hx (by simp [h])
      have : a0 x ≠ 0 := fun h => this ((hI x).2.2.2.2.1.mpr h)
      exact mul_pos (hq0 x) (lt_of_le_of_ne (hI x).2.2.1 (Ne.symm this)))
  have p2 := log_sum_ineq' (u := fun x => q1 x * (1 - a1 x)) (v := fun x => q0 x * (1 - a0 x))
    (fun x => mul_nonneg (hq1 x).le (sub_nonneg.mpr (hI x).2.1))
    (fun x => mul_nonneg (hq0 x).le (sub_nonneg.mpr (hI x).2.2.2.1))
    (fun x hx => by
      have : 1 - a1 x ≠ 0 := fun h => hx (by simp [h])
      have : 1 - a0 x ≠ 0 := fun h => this (by
        have : a0 x = 1 := by linarith
        have := (hI x).2.2.2.2.2.mpr this
        linarith)
      exact mul_pos (hq0 x) (lt_of_le_of_ne (sub_nonneg.mpr (hI x).2.2.2.1) (Ne.symm this)))
  rw [hA, hB] at p2
  have hsplit : ∀ x, q1 x * a1 x * Real.log (q1 x * a1 x / (q0 x * a0 x)) +
      q1 x * (1 - a1 x) * Real.log (q1 x * (1 - a1 x) / (q0 x * (1 - a0 x))) =
      q1 x * (Real.log (q1 x / q0 x) + binKL (a1 x) (a0 x)) := by
    intro x
    rw [part_split _ _ _ _ (hq1 x) (hq0 x) (hI x).2.2.2.2.1,
      part_split _ _ _ _ (hq1 x) (hq0 x) (by
        have := (hI x).2.2.2.2.2
        constructor <;> intro h <;> [have := this.mp (by linarith); have := this.mpr (by linarith)] <;> linarith)]
    unfold binKL
    by_cases hz : (1 - a1 x) = 0
    · have : a1 x = 1 := by linarith
      have hb : a0 x = 1 := (hI x).2.2.2.2.2.mp this
      simp [this, hb]
    · ring
  have hsum := Finset.sum_congr rfl (fun x (_ : x ∈ Finset.univ) => hsplit x)
  rw [Finset.sum_add_distrib] at hsum
  simp only [binKL] at hsum ⊢
  linarith

/-- The invariant and the divergence lower bound hold for every state of the sampling tree. -/
theorem seqE_tree {q1 q0 : X → ℝ} (hq1 : ∀ x, 0 < q1 x) (hq0 : ∀ x, 0 < q0 x)
    (h1 : ∑ x, q1 x = 1) (h0 : ∑ x, q0 x = 1) (stop : List X → Bool) (A : List X → Bool) :
    ∀ (n : ℕ) (h : List X),
      Inv (seqE q1 stop n h (fun g => if A g then 1 else 0))
          (seqE q0 stop n h (fun g => if A g then 1 else 0)) ∧
      binKL (seqE q1 stop n h (fun g => if A g then 1 else 0))
          (seqE q0 stop n h (fun g => if A g then 1 else 0)) ≤
        seqE q1 stop n h (fun g => partialSum (fun x => Real.log (q1 x / q0 x)) g) -
          partialSum (fun x => Real.log (q1 x / q0 x)) h := by
  intro n
  induction n with
  | zero =>
    intro h
    have hb : ∀ c : ℝ, (c = 0 ∨ c = 1) → Inv c c ∧ binKL c c = 0 := by
      intro c hc
      rcases hc with rfl | rfl <;> simp [Inv, binKL]
    have := hb (if A h then 1 else 0) (by split_ifs <;> simp)
    simp only [seqE]
    exact ⟨this.1, by rw [this.2]; simp⟩
  | succ n ih =>
    intro h
    by_cases hs : stop h = true
    · have hb : ∀ c : ℝ, (c = 0 ∨ c = 1) → Inv c c ∧ binKL c c = 0 := by
        intro c hc
        rcases hc with rfl | rfl <;> simp [Inv, binKL]
      have := hb (if A h then 1 else 0) (by split_ifs <;> simp)
      simp only [seqE, hs, ite_true]
      exact ⟨this.1, by rw [this.2]; simp⟩
    · have hs' : stop h = false := by simpa using hs
      simp only [seqE, hs', Bool.false_eq_true, ite_false]
      refine ⟨inv_step hq1 hq0 h1 h0 (fun x => (ih (x :: h)).1), ?_⟩
      refine le_trans (chain_step hq1 hq0 h1 h0 (fun x => (ih (x :: h)).1)) ?_
      -- right-hand side: Σ q1 x (z x + E_x[S - S(x::h)]) = E[S] - S h
      have hE : ∑ x, q1 x * seqE q1 stop n (x :: h)
            (fun g => partialSum (fun x => Real.log (q1 x / q0 x)) g) -
          partialSum (fun x => Real.log (q1 x / q0 x)) h =
          ∑ x, q1 x * (Real.log (q1 x / q0 x) +
            (seqE q1 stop n (x :: h) (fun g => partialSum (fun x => Real.log (q1 x / q0 x)) g) -
              partialSum (fun x => Real.log (q1 x / q0 x)) (x :: h))) := by
        have : ∀ x, q1 x * (Real.log (q1 x / q0 x) +
            (seqE q1 stop n (x :: h)
                (fun g => partialSum (fun x => Real.log (q1 x / q0 x)) g) -
              partialSum (fun x => Real.log (q1 x / q0 x)) (x :: h))) =
            q1 x * seqE q1 stop n (x :: h)
                (fun g => partialSum (fun x => Real.log (q1 x / q0 x)) g) -
              partialSum (fun x => Real.log (q1 x / q0 x)) h * q1 x := by
          intro x; simp only [partialSum, List.map_cons, List.sum_cons]; ring
        simp_rw [this]
        rw [Finset.sum_sub_distrib, ← Finset.mul_sum, h1]; ring
      rw [hE]
      exact Finset.sum_le_sum fun x _ =>
        mul_le_mul_of_nonneg_left (add_le_add le_rfl (ih (x :: h)).2) (hq1 x).le

/-- **Wald's lower bound on the expected sample size of a sequential test** (finite alphabet,
bounded horizon `T`; no assumption of Wald's identity).
For i.i.d. laws `q1` (alternative) and `q0` (null) with full support, any stopping rule `stop`
and any decision event `A` (a function of the stopped history),
`binKL (P1 A) (P0 A) ≤ KL(q1 ‖ q0) · E1[τ]`. -/
theorem sprt_asn_lower_bound {q1 q0 : X → ℝ} (hq1 : ∀ x, 0 < q1 x) (hq0 : ∀ x, 0 < q0 x)
    (h1 : ∑ x, q1 x = 1) (h0 : ∑ x, q0 x = 1) (stop : List X → Bool) (A : List X → Bool)
    (T : ℕ) :
    binKL (seqE q1 stop T [] (fun g => if A g then 1 else 0))
        (seqE q0 stop T [] (fun g => if A g then 1 else 0)) ≤
      finKL q1 q0 * seqE q1 stop T [] (fun g => (g.length : ℝ)) := by
  have hw := wald_identity h1 (fun x => Real.log (q1 x / q0 x)) stop T
  have ht := (seqE_tree hq1 hq0 h1 h0 stop A T []).2
  simp only [partialSum, List.map_nil, List.sum_nil, sub_zero] at ht hw
  have hμ : (∑ x, q1 x * Real.log (q1 x / q0 x)) = finKL q1 q0 := rfl
  rw [hμ] at hw
  simpa [partialSum, hw] using ht

/-- Elementary floor: for `a, b ∈ (0,1)`, `a log (1/b) - log 2 ≤ binKL a b`. -/
theorem binKL_floor {a b : ℝ} (ha0 : 0 < a) (ha1 : a < 1) (hb0 : 0 < b) (hb1 : b < 1) :
    a * Real.log (1 / b) - Real.log 2 ≤ binKL a b := by
  have h1a : 0 < 1 - a := sub_pos.mpr ha1
  have hent : -Real.log 2 ≤ a * Real.log a + (1 - a) * Real.log (1 - a) := by
    have e1 : Real.log (1 / (2 * a)) ≤ 1 / (2 * a) - 1 :=
      Real.log_le_sub_one_of_pos (by positivity)
    have e2 : Real.log (1 / (2 * (1 - a))) ≤ 1 / (2 * (1 - a)) - 1 :=
      Real.log_le_sub_one_of_pos (by positivity)
    have l1 : Real.log (1 / (2 * a)) = -Real.log 2 - Real.log a := by
      rw [one_div, Real.log_inv, Real.log_mul (by norm_num) ha0.ne']; ring
    have l2 : Real.log (1 / (2 * (1 - a))) = -Real.log 2 - Real.log (1 - a) := by
      rw [one_div, Real.log_inv, Real.log_mul (by norm_num) h1a.ne']; ring
    have m1 : a * (-Real.log 2 - Real.log a) ≤ 1 / 2 - a := by
      have hm := mul_le_mul_of_nonneg_left (by linarith : -Real.log 2 - Real.log a ≤
        1 / (2 * a) - 1) ha0.le
      have hc : a * (1 / (2 * a) - 1) = 1 / 2 - a := by field_simp
      linarith
    have m2 : (1 - a) * (-Real.log 2 - Real.log (1 - a)) ≤ 1 / 2 - (1 - a) := by
      have hm := mul_le_mul_of_nonneg_left (by linarith : -Real.log 2 - Real.log (1 - a) ≤
        1 / (2 * (1 - a)) - 1) h1a.le
      have hc : (1 - a) * (1 / (2 * (1 - a)) - 1) = 1 / 2 - (1 - a) := by field_simp
      linarith
    nlinarith
  have hnn : 0 ≤ (1 - a) * (-Real.log (1 - b)) :=
    mul_nonneg h1a.le (neg_nonneg.mpr (Real.log_nonpos (by linarith) (by linarith)))
  have l1 : Real.log (1 / b) = -Real.log b := by rw [one_div, Real.log_inv]
  unfold binKL
  rw [Real.log_div ha0.ne' hb0.ne', Real.log_div h1a.ne' (by linarith : (1 - b) ≠ 0), l1]
  nlinarith

/-- **Expected sample size lower bound in error-probability form.**
If the decision event `A` ("accept `H1`") has `P0 A = α ∈ (0,1)` (type I error) and
`P1 A = 1 - β` with `β ∈ (0,1)` (type II error), and `KL(q1‖q0) > 0`, then
`((1 - β) log (1/α) - log 2) / KL(q1‖q0) ≤ E1[τ]`. -/
theorem sprt_asn_lower_bound_error_form {q1 q0 : X → ℝ} (hq1 : ∀ x, 0 < q1 x)
    (hq0 : ∀ x, 0 < q0 x) (h1 : ∑ x, q1 x = 1) (h0 : ∑ x, q0 x = 1) (stop : List X → Bool)
    (A : List X → Bool) (T : ℕ) {α β : ℝ}
    (hα : seqE q0 stop T [] (fun g => if A g then 1 else 0) = α)
    (hβ : seqE q1 stop T [] (fun g => if A g then 1 else 0) = 1 - β)
    (hα0 : 0 < α) (hα1 : α < 1) (hβ0 : 0 < β) (hβ1 : β < 1) (hD : 0 < finKL q1 q0) :
    ((1 - β) * Real.log (1 / α) - Real.log 2) / finKL q1 q0 ≤
      seqE q1 stop T [] (fun g => (g.length : ℝ)) := by
  have h := sprt_asn_lower_bound hq1 hq0 h1 h0 stop A T
  rw [hα, hβ] at h
  have hf := binKL_floor (a := 1 - β) (b := α) (by linarith) (by linarith) hα0 hα1
  rw [div_le_iff₀ hD, mul_comm]
  linarith

end Formal.Stats.WaldSequential
