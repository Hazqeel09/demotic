import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Log.Deriv
import Mathlib.Tactic

/-!
# Noisy search, betting test martingales on finite spaces, and e-value peeking costs

Kernel-checked Lean 4.34.1 / Mathlib development.

* Noiseless binary search (`Strategy`, `bisect_query_tight`): `k` adaptive yes/no queries
  identify every `x < N` iff `N ≤ 2^k`.
* `union_bound` and `noisy_bisect_union`: finite-space union bound and the `delta / k`
  allocation over `k` steps.
* `log_wealth_quad_lb`: `u - u^2 ≤ log (1 + u)` for `u ≥ -1/2` (elementary calculus).
* A finite-space i.i.d. model `FinProb`, `iterE`, with the betting wealth process `wealth`:
  `iterE_wealth` (it is a martingale with `E K_n = 1`), `wealth_markov` (level-`alpha` test at
  a fixed time), `expected_log_wealth_ge` and `power_chebyshev` (growth rate, expected log
  wealth and a Chebyshev lower bound on the rejection probability under an alternative).
* `exposure_bonferroni`: `M` e-variables tested at the threshold `M / alpha` give familywise
  error at most `alpha`.
Ville's maximal inequality for test martingales is proved elsewhere in the repository
(`Formal.Stats.Reliability.ville_maximal_inequality`) and is not re-proved here.
-/

namespace Formal.Stats.NoisyBisect

open scoped BigOperators
open Classical

/-! ### Noiseless binary search -/

/-- A deterministic adaptive strategy with `k` yes/no queries: a binary decision tree of
depth `k` whose internal nodes are queries `ℕ → Bool` and whose leaves are guesses. -/
inductive Strategy : ℕ → Type
  | guess : ℕ → Strategy 0
  | ask {k : ℕ} : (ℕ → Bool) → Strategy k → Strategy k → Strategy (k + 1)

/-- The guess reached when the hidden item is `x` and the oracle answers truthfully. -/
def Strategy.run : {k : ℕ} → Strategy k → ℕ → ℕ
  | _, .guess g, _ => g
  | _, .ask q s0 s1, x => if q x then s1.run x else s0.run x

theorem Strategy.image_card_le : ∀ {k : ℕ} (σ : Strategy k) (S : Finset ℕ),
    (S.image σ.run).card ≤ 2 ^ k
  | _, .guess g, S => by
      have : S.image (Strategy.guess g).run ⊆ {g} := by
        intro y hy
        obtain ⟨x, _, rfl⟩ := Finset.mem_image.mp hy
        simp [Strategy.run]
      simpa using (Finset.card_le_card this).trans (by simp)
  | _, .ask q s0 s1, S => by
      have hsub : S.image (Strategy.ask q s0 s1).run ⊆ S.image s0.run ∪ S.image s1.run := by
        intro y hy
        obtain ⟨x, hx, rfl⟩ := Finset.mem_image.mp hy
        by_cases hq : q x = true
        · simp only [Strategy.run, hq, if_true]
          exact Finset.mem_union_right _ (Finset.mem_image_of_mem _ hx)
        · simp only [Strategy.run, hq]
          exact Finset.mem_union_left _ (Finset.mem_image_of_mem _ hx)
      calc (S.image (Strategy.ask q s0 s1).run).card
          ≤ (S.image s0.run ∪ S.image s1.run).card := Finset.card_le_card hsub
        _ ≤ (S.image s0.run).card + (S.image s1.run).card := Finset.card_union_le _ _
        _ ≤ 2 ^ _ + 2 ^ _ := add_le_add (Strategy.image_card_le s0 S) (Strategy.image_card_le s1 S)
        _ = 2 ^ (_ + 1) := by ring

/-- Bisection strategy on the window `[lo, lo + 2^k)`. -/
theorem exists_bisect_strategy : ∀ (k lo : ℕ),
    ∃ σ : Strategy k, ∀ x, lo ≤ x → x < lo + 2 ^ k → σ.run x = x
  | 0, lo => ⟨.guess lo, fun x h1 h2 => by simp [Strategy.run] at *; omega⟩
  | k + 1, lo => by
      obtain ⟨σ0, h0⟩ := exists_bisect_strategy k lo
      obtain ⟨σ1, h1⟩ := exists_bisect_strategy k (lo + 2 ^ k)
      refine ⟨.ask (fun x => decide (lo + 2 ^ k ≤ x)) σ0 σ1, fun x hx1 hx2 => ?_⟩
      by_cases hq : lo + 2 ^ k ≤ x
      · simp only [Strategy.run, hq, decide_true, if_true]
        exact h1 x hq (by rw [pow_succ] at hx2; omega)
      · simp only [Strategy.run, hq, decide_false, Bool.false_eq_true, if_false]
        exact h0 x hx1 (by omega)

/-- Noiseless binary search: `k` adaptive yes/no queries identify every item `x < N` iff
`N ≤ 2 ^ k`. The lower bound is a counting argument over the decision tree, the upper bound
is bisection. -/
theorem bisect_query_tight (k N : ℕ) :
    (∃ σ : Strategy k, ∀ x, x < N → σ.run x = x) ↔ N ≤ 2 ^ k := by
  constructor
  · rintro ⟨σ, hσ⟩
    have himg : (Finset.range N).image σ.run = Finset.range N := by
      ext y
      simp only [Finset.mem_image, Finset.mem_range]
      constructor
      · rintro ⟨x, hx, rfl⟩; rw [hσ x hx]; exact hx
      · intro hy; exact ⟨y, hy, hσ y hy⟩
    have := σ.image_card_le (Finset.range N)
    rwa [himg, Finset.card_range] at this
  · intro h
    obtain ⟨σ, hσ⟩ := exists_bisect_strategy k 0
    exact ⟨σ, fun x hx => hσ x (Nat.zero_le _) (by omega)⟩

/-! ### Finite probability spaces -/

/-- A finite probability space: nonnegative weights summing to one. -/
structure FinProb (Ω : Type) [Fintype Ω] where
  w : Ω → ℝ
  nonneg : ∀ ω, 0 ≤ w ω
  sum_one : ∑ ω, w ω = 1

namespace FinProb

variable {Ω : Type} [Fintype Ω]

/-- Expectation. -/
def E (P : FinProb Ω) (f : Ω → ℝ) : ℝ := ∑ ω, P.w ω * f ω

theorem E_mono (P : FinProb Ω) {f g : Ω → ℝ} (h : ∀ ω, f ω ≤ g ω) : P.E f ≤ P.E g :=
  Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left (h ω) (P.nonneg ω)

theorem E_const (P : FinProb Ω) (c : ℝ) : P.E (fun _ => c) = c := by
  simp [E, ← Finset.sum_mul, P.sum_one]

theorem E_add (P : FinProb Ω) (f g : Ω → ℝ) : P.E (fun ω => f ω + g ω) = P.E f + P.E g := by
  simp [E, mul_add, Finset.sum_add_distrib]

theorem E_sub (P : FinProb Ω) (f g : Ω → ℝ) : P.E (fun ω => f ω - g ω) = P.E f - P.E g := by
  simp [E, mul_sub, Finset.sum_sub_distrib]

theorem E_mul_const (P : FinProb Ω) (c : ℝ) (f : Ω → ℝ) :
    P.E (fun ω => c * f ω) = c * P.E f := by
  simp only [E, Finset.mul_sum]
  exact Finset.sum_congr rfl fun ω _ => by ring

/-- Union bound for events on a finite probability space. -/
theorem union_bound {ι : Type} [Fintype ι] (P : FinProb Ω) (A : ι → Ω → Prop) :
    P.E (fun ω => if ∃ i, A i ω then 1 else 0) ≤ ∑ i, P.E (fun ω => if A i ω then 1 else 0) := by
  have hpt : ∀ ω, (if ∃ i, A i ω then (1 : ℝ) else 0) ≤ ∑ i, (if A i ω then (1 : ℝ) else 0) := by
    intro ω
    by_cases h : ∃ i, A i ω
    · obtain ⟨i, hi⟩ := h
      rw [if_pos ⟨i, hi⟩]
      calc (1 : ℝ) = if A i ω then 1 else 0 := by simp [hi]
        _ ≤ ∑ i, (if A i ω then (1 : ℝ) else 0) :=
          Finset.single_le_sum (f := fun i => if A i ω then (1 : ℝ) else 0)
            (fun j _ => by split_ifs <;> norm_num) (Finset.mem_univ i)
    · rw [if_neg h]
      exact Finset.sum_nonneg fun i _ => by split_ifs <;> norm_num
  calc P.E (fun ω => if ∃ i, A i ω then 1 else 0)
      ≤ P.E (fun ω => ∑ i, (if A i ω then (1 : ℝ) else 0)) := P.E_mono hpt
    _ = ∑ i, P.E (fun ω => if A i ω then 1 else 0) := by
      simp only [E, Finset.mul_sum]
      exact Finset.sum_comm

/-- Allocating error probability at most `delta / k` to each of `k ≥ 1` steps keeps the
probability that some step errs at most `delta` (union bound over the `k` error events). -/
theorem noisy_bisect_union (P : FinProb Ω) (k : ℕ) (hk : 0 < k) (delta : ℝ)
    (A : Fin k → Ω → Prop)
    (hA : ∀ i, P.E (fun ω => if A i ω then 1 else 0) ≤ delta / k) :
    P.E (fun ω => if ∃ i, A i ω then 1 else 0) ≤ delta := by
  have h1 := union_bound P A
  have h2 : ∑ i, P.E (fun ω => if A i ω then 1 else 0) ≤ ∑ _i : Fin k, delta / (k : ℝ) :=
    Finset.sum_le_sum fun i _ => hA i
  rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at h2
  have hk_pos : (0 : ℝ) < (k : ℝ) := Nat.cast_pos.mpr hk
  have : (k : ℝ) * (delta / (k : ℝ)) = delta := mul_div_cancel₀ delta (ne_of_gt hk_pos)
  convert h1.trans (h2.trans this.le) using 3
  congr

/-- Exposure ledger: `M ≥ 1` e-variables `e j ≥ 0` with `E (e j) ≤ 1` (arbitrary dependence),
each tested at the threshold `M / alpha`, give familywise error probability at most `alpha`
(Markov plus union bound). With the unadjusted threshold `1 / alpha` this argument only gives
`M * alpha`. -/
theorem exposure_bonferroni (P : FinProb Ω) (M : ℕ) (hM : 0 < M) (alpha : ℝ) (ha : 0 < alpha)
    (e : Fin M → Ω → ℝ) (he0 : ∀ j ω, 0 ≤ e j ω) (he1 : ∀ j, P.E (e j) ≤ 1) :
    P.E (fun ω => if ∃ j, (M : ℝ) / alpha ≤ e j ω then 1 else 0) ≤ alpha := by
  have hMpos : (0 : ℝ) < M := Nat.cast_pos.mpr hM
  have hpt : ∀ ω, (if ∃ j, (M : ℝ) / alpha ≤ e j ω then (1 : ℝ) else 0) ≤
      alpha / M * ∑ j, e j ω := by
    intro ω
    by_cases h : ∃ j, (M : ℝ) / alpha ≤ e j ω
    · obtain ⟨j, hj⟩ := h
      rw [if_pos ⟨j, hj⟩]
      have h1 : e j ω ≤ ∑ j, e j ω :=
        Finset.single_le_sum (f := fun j => e j ω) (fun i _ => he0 i ω) (Finset.mem_univ j)
      have h2 : (M : ℝ) / alpha ≤ ∑ j, e j ω := le_trans hj h1
      rw [div_le_iff₀ ha] at h2
      have : 1 ≤ alpha / M * ∑ j, e j ω := by
        rw [div_mul_eq_mul_div, le_div_iff₀ hMpos]; linarith
      exact this
    · rw [if_neg h]
      exact mul_nonneg (by positivity) (Finset.sum_nonneg fun j _ => he0 j ω)
  calc P.E (fun ω => if ∃ j, (M : ℝ) / alpha ≤ e j ω then 1 else 0)
      ≤ P.E (fun ω => alpha / M * ∑ j, e j ω) := P.E_mono hpt
    _ = alpha / M * ∑ j, P.E (e j) := by
      rw [E_mul_const]
      congr 1
      simp only [E, Finset.mul_sum]
      exact Finset.sum_comm
    _ ≤ alpha / M * ∑ _j : Fin M, (1 : ℝ) :=
      mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun j _ => he1 j) (by positivity)
    _ = alpha := by
      simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, mul_one]
      field_simp

/-! ### I.i.d. sampling and betting wealth -/

/-- Expectation, for i.i.d. draws from `P`, of a function of the history after `n` more
draws. A history is a list of outcomes, newest first; `iterE P n h F` averages `F` over all
extensions of `h` by `n` independent draws. -/
noncomputable def iterE (P : FinProb Ω) : ℕ → List Ω → (List Ω → ℝ) → ℝ
  | 0, h, F => F h
  | n + 1, h, F => ∑ ω, P.w ω * iterE P n (ω :: h) F

theorem iterE_peel (P : FinProb Ω) :
    ∀ (n : ℕ) (h : List Ω) (F : List Ω → ℝ),
      iterE P (n + 1) h F = iterE P n h (fun h' => ∑ ω, P.w ω * F (ω :: h'))
  | 0, h, F => by simp [iterE]
  | n + 1, h, F => by
      rw [iterE]
      simp_rw [iterE_peel P n _ F]
      rfl

theorem iterE_mono (P : FinProb Ω) {F G : List Ω → ℝ} :
    ∀ (n : ℕ) (h : List Ω), (∀ h', h'.length = h.length + n → F h' ≤ G h') →
      iterE P n h F ≤ iterE P n h G
  | 0, h, hFG => hFG h (by simp)
  | n + 1, h, hFG => by
      simp only [iterE]
      exact Finset.sum_le_sum fun ω _ => mul_le_mul_of_nonneg_left
        (iterE_mono P n (ω :: h) fun h' hl => hFG h' (by simp at hl ⊢; omega)) (P.nonneg ω)

theorem iterE_const (P : FinProb Ω) (c : ℝ) :
    ∀ (n : ℕ) (h : List Ω), iterE P n h (fun _ => c) = c
  | 0, h => rfl
  | n + 1, h => by
      simp only [iterE, iterE_const P c n]
      rw [← Finset.sum_mul, P.sum_one, one_mul]

theorem iterE_mul_const (P : FinProb Ω) (c : ℝ) (F : List Ω → ℝ) :
    ∀ (n : ℕ) (h : List Ω), iterE P n h (fun h' => c * F h') = c * iterE P n h F
  | 0, h => rfl
  | n + 1, h => by
      simp only [iterE, iterE_mul_const P c F n, Finset.mul_sum]
      exact Finset.sum_congr rfl fun ω _ => by ring

/-- Additive functionals: the expected sum of `g` over `n` further i.i.d. draws is `n * E g`. -/
theorem iterE_sum (P : FinProb Ω) (g : Ω → ℝ) :
    ∀ (n : ℕ) (h : List Ω),
      iterE P n h (fun h' => (h'.map g).sum) = n * P.E g + (h.map g).sum
  | 0, h => by simp [iterE]
  | n + 1, h => by
      simp only [iterE, iterE_sum P g n, List.map_cons, List.sum_cons]
      have : ∀ ω, P.w ω * (↑n * P.E g + (g ω + (h.map g).sum)) =
          P.w ω * (↑n * P.E g + (h.map g).sum) + P.w ω * g ω := fun ω => by ring
      simp_rw [this]
      rw [Finset.sum_add_distrib, ← Finset.sum_mul, P.sum_one]
      simp only [one_mul, E]
      push_cast
      ring

/-- Second moment of centred additive functionals: with `g0 = E Z` and `V = E (Z - g0)^2`,
the expected squared deviation of `∑ Z - len * g0` after `n` further draws is
`(current deviation)^2 + n * V`. -/
theorem iterE_second_moment (P : FinProb Ω) (Z : Ω → ℝ) :
    ∀ (n : ℕ) (h : List Ω),
      iterE P n h (fun h' => ((h'.map Z).sum - h'.length * P.E Z) ^ 2) =
        ((h.map Z).sum - h.length * P.E Z) ^ 2 +
          n * P.E (fun ω => (Z ω - P.E Z) ^ 2)
  | 0, h => by simp [iterE]
  | n + 1, h => by
      simp only [iterE, iterE_second_moment P Z n]
      set a := (h.map Z).sum - h.length * P.E Z with ha
      set V := P.E (fun ω => (Z ω - P.E Z) ^ 2) with hV
      have hterm : ∀ ω, P.w ω * (((List.map Z (ω :: h)).sum - ((ω :: h).length : ℝ) * P.E Z) ^ 2
          + n * V) = P.w ω * a ^ 2 + 2 * a * (P.w ω * (Z ω - P.E Z)) +
            P.w ω * (Z ω - P.E Z) ^ 2 + P.w ω * (n * V) := by
        intro ω
        simp only [List.map_cons, List.sum_cons, List.length_cons, ha]
        push_cast
        ring
      simp_rw [hterm]
      have hz : ∑ ω, P.w ω * (Z ω - P.E Z) = 0 := by
        rw [show ∑ ω, P.w ω * (Z ω - P.E Z) =
            ∑ ω, P.w ω * Z ω - (∑ ω, P.w ω) * P.E Z by
          simp [mul_sub, Finset.sum_sub_distrib, Finset.sum_mul]]
        rw [P.sum_one]
        simp [E]
      have hVsum : ∑ ω, P.w ω * (Z ω - P.E Z) ^ 2 = V := rfl
      simp only [Finset.sum_add_distrib, ← Finset.sum_mul, P.sum_one, ← Finset.mul_sum, hz]
      rw [hVsum]
      push_cast
      ring

/-- Betting wealth: after history `h` (newest first) the bettor stakes the fraction `b h` on
`Y - mu`; the wealth is multiplied by `1 + b h * (Y ω - mu)`. -/
def wealth (b : List Ω → ℝ) (Y : Ω → ℝ) (mu : ℝ) : List Ω → ℝ
  | [] => 1
  | ω :: h => wealth b Y mu h * (1 + b h * (Y ω - mu))

theorem wealth_nonneg (b : List Ω → ℝ) (Y : Ω → ℝ) (mu : ℝ)
    (hb : ∀ h ω, 0 ≤ 1 + b h * (Y ω - mu)) : ∀ h, 0 ≤ wealth b Y mu h
  | [] => by simp [wealth]
  | ω :: h => by
      simp only [wealth]
      exact mul_nonneg (wealth_nonneg b Y mu hb h) (hb h ω)

/-- Under the null (`E Y = mu`), the betting wealth is a martingale with respect to the
history filtration: `E [K_n] = K_0 = 1`, and more generally the expectation of the wealth
after `n` more draws equals the current wealth. -/
theorem iterE_wealth (P : FinProb Ω) (b : List Ω → ℝ) (Y : Ω → ℝ) (mu : ℝ)
    (hmean : P.E Y = mu) :
    ∀ (n : ℕ) (h : List Ω), iterE P n h (wealth b Y mu) = wealth b Y mu h
  | 0, h => rfl
  | n + 1, h => by
      have hstep : (fun h' => ∑ ω, P.w ω * wealth b Y mu (ω :: h')) = wealth b Y mu := by
        funext h'
        simp only [wealth]
        have : ∀ ω, P.w ω * (wealth b Y mu h' * (1 + b h' * (Y ω - mu))) =
            wealth b Y mu h' * (P.w ω + b h' * (P.w ω * Y ω - mu * P.w ω)) := fun ω => by ring
        simp_rw [this]
        rw [← Finset.mul_sum, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_sub_distrib,
          ← Finset.mul_sum, P.sum_one]
        have hE : ∑ ω, P.w ω * Y ω = mu := hmean
        rw [hE]
        ring
      rw [iterE_peel, hstep]
      exact iterE_wealth P b Y mu hmean n h

/-- Level-`alpha` test at a fixed time: if the bets keep the wealth nonnegative and
`E Y = mu`, then the probability that the wealth after `n` draws reaches `1 / alpha` is at
most `alpha` (Markov's inequality applied to the martingale of `iterE_wealth`).
Anytime-valid versions (Ville's inequality) are in `Formal.Stats.Reliability`. -/
theorem wealth_markov (P : FinProb Ω) (b : List Ω → ℝ) (Y : Ω → ℝ) (mu : ℝ)
    (hmean : P.E Y = mu) (hb : ∀ h ω, 0 ≤ 1 + b h * (Y ω - mu))
    (alpha : ℝ) (ha : 0 < alpha) (n : ℕ) :
    iterE P n [] (fun h => if 1 / alpha ≤ wealth b Y mu h then 1 else 0) ≤ alpha := by
  have hpt : ∀ h, (if 1 / alpha ≤ wealth b Y mu h then (1 : ℝ) else 0) ≤
      alpha * wealth b Y mu h := by
    intro h
    have hK := wealth_nonneg b Y mu hb h
    by_cases hc : 1 / alpha ≤ wealth b Y mu h
    · rw [if_pos hc]
      rw [div_le_iff₀ ha] at hc
      linarith
    · rw [if_neg hc]; exact mul_nonneg ha.le hK
  calc iterE P n [] (fun h => if 1 / alpha ≤ wealth b Y mu h then 1 else 0)
      ≤ iterE P n [] (fun h => alpha * wealth b Y mu h) :=
        iterE_mono P n [] fun h' _ => hpt h'
    _ = alpha * wealth b Y mu [] := by
      rw [iterE_mul_const, iterE_wealth P b Y mu hmean]
    _ = alpha := by simp [wealth]

/-- Constant bets `lam`: the wealth is the product of the factors `1 + lam * (Y - mu)`, and
its logarithm is the sum of the logarithms (all factors positive). -/
theorem log_wealth_const (Y : Ω → ℝ) (mu lam : ℝ) (hpos : ∀ ω, 0 < 1 + lam * (Y ω - mu)) :
    ∀ h : List Ω, Real.log (wealth (fun _ => lam) Y mu h) =
      (h.map (fun ω => Real.log (1 + lam * (Y ω - mu)))).sum ∧
      0 < wealth (fun _ => lam) Y mu h
  | [] => by simp [wealth]
  | ω :: h => by
      obtain ⟨h1, h2⟩ := log_wealth_const Y mu lam hpos h
      simp only [wealth, List.map_cons, List.sum_cons]
      refine ⟨?_, mul_pos h2 (hpos ω)⟩
      rw [Real.log_mul h2.ne' (hpos ω).ne', h1]
      ring

end FinProb

/-- Elementary inequality behind the betting-wealth bounds: for every real `u ≥ -1/2`,
`u - u^2 ≤ log (1 + u)`. -/
theorem log_wealth_quad_lb (u : ℝ) (hu : -(1 / 2 : ℝ) ≤ u) :
    u - u ^ 2 ≤ Real.log (1 + u) := by
  let f : ℝ → ℝ := fun t => Real.log (1 + t) - t + t ^ 2
  have hf0 : f 0 = 0 := by simp [f]
  have hderiv : ∀ t : ℝ, -(1 / 2 : ℝ) ≤ t →
      HasDerivAt f (t * (2 * t + 1) / (1 + t)) t := by
    intro t ht
    have h1t : (1 : ℝ) + t ≠ 0 := by linarith
    have h1 : HasDerivAt (fun x : ℝ => 1 + x) 1 t := by
      have := (hasDerivAt_const t (1 : ℝ)).fun_add (hasDerivAt_id t)
      simpa using this
    have h2 : HasDerivAt (fun x : ℝ => Real.log (1 + x)) (1 / (1 + t)) t := h1.log h1t
    have h3 : HasDerivAt (fun x : ℝ => x ^ 2) (2 * t) t := by
      simpa using hasDerivAt_pow 2 t
    have h4 : HasDerivAt f (1 / (1 + t) - 1 + 2 * t) t :=
      (h2.fun_sub (hasDerivAt_id t)).fun_add h3
    convert h4 using 1
    field_simp [h1t]
    ring
  have hf_ge0 : 0 ≤ f u := by
    by_cases hle0 : u ≤ 0
    · have hanti : AntitoneOn f (Set.Icc (-(1 / 2 : ℝ)) 0) := by
        apply antitoneOn_of_deriv_nonpos (convex_Icc _ _)
        · intro x hx
          exact (hderiv x hx.1).continuousAt.continuousWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          exact (hderiv x (le_of_lt hx.1)).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Icc] at hx
          rw [(hderiv x (le_of_lt hx.1)).deriv]
          have hnum : x * (2 * x + 1) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (le_of_lt hx.2) (by linarith [hx.1])
          exact div_nonpos_of_nonpos_of_nonneg hnum (by linarith [hx.1])
      have h0mem : (0 : ℝ) ∈ Set.Icc (-(1 / 2 : ℝ)) 0 := ⟨by norm_num, le_rfl⟩
      have humem : u ∈ Set.Icc (-(1 / 2 : ℝ)) 0 := ⟨hu, hle0⟩
      have := hanti humem h0mem hle0
      linarith [hf0]
    · push Not at hle0
      have hmono : MonotoneOn f (Set.Ici (0 : ℝ)) := by
        apply monotoneOn_of_deriv_nonneg (convex_Ici 0)
        · intro x hx
          exact (hderiv x (by linarith [Set.mem_Ici.mp hx])).continuousAt.continuousWithinAt
        · intro x hx
          exact (hderiv x (by linarith [Set.mem_Ici.mp (interior_subset hx)])).differentiableAt.differentiableWithinAt
        · intro x hx
          rw [interior_Ici] at hx
          rw [(hderiv x (by linarith [Set.mem_Ioi.mp hx])).deriv]
          have hx0 : 0 < x := Set.mem_Ioi.mp hx
          have hnum : 0 ≤ x * (2 * x + 1) := by nlinarith
          exact div_nonneg hnum (by linarith)
      have h0mem : (0 : ℝ) ∈ Set.Ici (0 : ℝ) := Set.mem_Ici.mpr le_rfl
      have humem : u ∈ Set.Ici (0 : ℝ) := le_of_lt hle0
      have := hmono h0mem humem (le_of_lt hle0)
      linarith [hf0]
  dsimp only [f] at hf_ge0
  linarith


namespace FinProb

variable {Ω : Type} [Fintype Ω]

/-- The one-step growth proxy `Z = u - u^2` with `u = lam * (Y - mu)`. -/
def growthProxy (Y : Ω → ℝ) (mu lam : ℝ) (ω : Ω) : ℝ :=
  lam * (Y ω - mu) - (lam * (Y ω - mu)) ^ 2

/-- Pathwise: with constant bets `lam` such that `|lam * (Y - mu)| ≤ 1/2`, the log wealth of
every history dominates the sum of the proxies `Z`. -/
theorem log_wealth_ge_proxy (Y : Ω → ℝ) (mu lam : ℝ) (hbd : ∀ ω, |lam * (Y ω - mu)| ≤ 1 / 2)
    (h : List Ω) :
    (h.map (growthProxy Y mu lam)).sum ≤ Real.log (wealth (fun _ => lam) Y mu h) := by
  have hpos : ∀ ω, 0 < 1 + lam * (Y ω - mu) := fun ω => by
    have := (abs_le.mp (hbd ω)).1; linarith
  rw [(log_wealth_const Y mu lam hpos h).1]
  apply List.sum_le_sum
  intro ω _
  exact log_wealth_quad_lb _ (abs_le.mp (hbd ω)).1

/-- Mean of the proxy: `E Z = lam * delta - lam^2 * V` where `delta = E Y - mu` and
`V = E (Y - mu)^2`. -/
theorem E_growthProxy (P : FinProb Ω) (Y : Ω → ℝ) (mu lam : ℝ) :
    P.E (growthProxy Y mu lam) =
      lam * (P.E Y - mu) - lam ^ 2 * P.E (fun ω => (Y ω - mu) ^ 2) := by
  have h1 : growthProxy Y mu lam =
      fun ω => lam * (Y ω - mu) - lam ^ 2 * (Y ω - mu) ^ 2 := by
    funext ω; simp only [growthProxy]; ring
  rw [h1, E_sub, E_mul_const, E_mul_const, E_sub, E_const]

/-- Growth rate: under any law `P` of `Y` (the alternative), with constant bets `lam` such
that `|lam * (Y - mu)| ≤ 1/2`, the expected log wealth after `n` i.i.d. draws is at least
`n * (lam * delta - lam^2 * V)` with `delta = E Y - mu`, `V = E (Y - mu)^2`. -/
theorem expected_log_wealth_ge (P : FinProb Ω) (Y : Ω → ℝ) (mu lam : ℝ)
    (hbd : ∀ ω, |lam * (Y ω - mu)| ≤ 1 / 2) (n : ℕ) :
    n * (lam * (P.E Y - mu) - lam ^ 2 * P.E (fun ω => (Y ω - mu) ^ 2)) ≤
      iterE P n [] (fun h => Real.log (wealth (fun _ => lam) Y mu h)) := by
  have hpos : ∀ ω, 0 < 1 + lam * (Y ω - mu) := fun ω => by
    have := (abs_le.mp (hbd ω)).1; linarith
  have h1 := iterE_sum P (growthProxy Y mu lam) n []
  have h2 : iterE P n [] (fun h => (h.map (growthProxy Y mu lam)).sum) ≤
      iterE P n [] (fun h => Real.log (wealth (fun _ => lam) Y mu h)) :=
    iterE_mono P n [] fun h' _ => log_wealth_ge_proxy Y mu lam hbd h'
  rw [h1, E_growthProxy] at h2
  simpa using h2

/-- Sample size for expected log wealth: if the growth rate `g = lam * delta - lam^2 * V` is
positive and `n ≥ log (1 / alpha) / g`, then the expected log wealth after `n` draws is at
least `log (1 / alpha)`. This is a statement about the mean of `log K_n`, not about the
probability of rejection (see `power_chebyshev`). -/
theorem sample_size_expected_log (P : FinProb Ω) (Y : Ω → ℝ) (mu lam alpha : ℝ)
    (hbd : ∀ ω, |lam * (Y ω - mu)| ≤ 1 / 2)
    (hg : 0 < lam * (P.E Y - mu) - lam ^ 2 * P.E (fun ω => (Y ω - mu) ^ 2))
    (n : ℕ)
    (hn : Real.log (1 / alpha) / (lam * (P.E Y - mu) - lam ^ 2 * P.E (fun ω => (Y ω - mu) ^ 2))
      ≤ n) :
    Real.log (1 / alpha) ≤
      iterE P n [] (fun h => Real.log (wealth (fun _ => lam) Y mu h)) := by
  have h1 := expected_log_wealth_ge P Y mu lam hbd n
  rw [div_le_iff₀ hg] at hn
  linarith

/-- Rejection probability under the alternative (Chebyshev). Let `Z` be the proxy, `g = E Z`
and `v = E (Z - g)^2`. If `log (1 / alpha) < n * g`, then the probability that the wealth
after `n` i.i.d. draws stays below `1 / alpha` is at most `n * v / (n * g - log (1 / alpha))^2`.
(`g` equals `lam * delta - lam^2 * V`, see `E_growthProxy`.) -/
theorem power_chebyshev (P : FinProb Ω) (Y : Ω → ℝ) (mu lam alpha : ℝ)
    (hbd : ∀ ω, |lam * (Y ω - mu)| ≤ 1 / 2) (n : ℕ)
    (hn : Real.log (1 / alpha) < n * P.E (growthProxy Y mu lam)) :
    iterE P n [] (fun h => if wealth (fun _ => lam) Y mu h < 1 / alpha then 1 else 0) ≤
      n * P.E (fun ω => (growthProxy Y mu lam ω - P.E (growthProxy Y mu lam)) ^ 2) /
        (n * P.E (growthProxy Y mu lam) - Real.log (1 / alpha)) ^ 2 := by
  set Z := growthProxy Y mu lam with hZ
  set g := P.E Z with hg
  set c := Real.log (1 / alpha) with hc
  set d := (n : ℝ) * g - c with hd
  have hdpos : 0 < d := by rw [hd]; linarith
  have hpos : ∀ ω, 0 < 1 + lam * (Y ω - mu) := fun ω => by
    have := (abs_le.mp (hbd ω)).1; linarith
  have hpt : ∀ h : List Ω, h.length = 0 + n →
      (if wealth (fun _ => lam) Y mu h < 1 / alpha then (1 : ℝ) else 0) ≤
        ((h.map Z).sum - h.length * g) ^ 2 / d ^ 2 := by
    intro h hl
    by_cases hlt : wealth (fun _ => lam) Y mu h < 1 / alpha
    · rw [if_pos hlt]
      have hK := log_wealth_const Y mu lam hpos h
      have hlog : Real.log (wealth (fun _ => lam) Y mu h) < c := by
        rw [hc]; exact Real.log_lt_log hK.2 hlt
      have hS := log_wealth_ge_proxy Y mu lam hbd h
      have hS' : (h.map Z).sum < c := lt_of_le_of_lt hS hlog
      have hlen : (h.length : ℝ) = n := by rw [hl]; simp
      rw [hlen]
      rw [le_div_iff₀ (by positivity)]
      have : d < (n : ℝ) * g - (h.map Z).sum := by rw [hd]; linarith
      nlinarith
    · rw [if_neg hlt]; positivity
  calc iterE P n [] (fun h => if wealth (fun _ => lam) Y mu h < 1 / alpha then 1 else 0)
      ≤ iterE P n [] (fun h => (1 / d ^ 2) * ((h.map Z).sum - h.length * g) ^ 2) :=
        iterE_mono P n [] fun h' hl => by
          have := hpt h' hl
          calc _ ≤ _ := this
            _ = _ := by ring
    _ = (1 / d ^ 2) * iterE P n [] (fun h => ((h.map Z).sum - h.length * g) ^ 2) :=
        iterE_mul_const P _ _ n []
    _ = n * P.E (fun ω => (Z ω - g) ^ 2) / d ^ 2 := by
        rw [iterE_second_moment]
        simp
        ring

end FinProb

end Formal.Stats.NoisyBisect
