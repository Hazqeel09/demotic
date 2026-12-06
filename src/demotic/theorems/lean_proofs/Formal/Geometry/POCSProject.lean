import Mathlib.Basic.Real.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.InnerProductSpace.Projection.Basic
import Mathlib.Analysis.InnerProductSpace.Projection.Minimal
import Mathlib.Analysis.InnerProductSpace.Projection.FiniteDimensional
import Mathlib.Tactic

/-!
# Alternating Projections onto Subspaces (von Neumann), and Projection Inequalities

Formalized in this module (real inner-product spaces):

* `fejer_proj_contraction`, `fejer_of_nearest`: Fejér-type inequality for a projection onto a
  convex set, first from the variational inequality and then from the defining
  nearest-point property (via Mathlib's characterization of nearest points).
* `proj_nonexpansive`: firm nonexpansiveness of convex projections, from the variational
  inequalities of the two projections.
* `relaxed_pocs_rate`, `relaxed_coeff_eq_one_iff`: descent for relaxed projections and the
  maximality of the coefficient `ω (2 - ω)` exactly at `ω = 1`.
* `alt_proj_geometric_rate`, `alt_proj_tendsto`: **von Neumann's alternating projection theorem for two
  subspaces of a finite-dimensional real inner-product space**, with the geometric rate
  `‖(P_B P_A)^k x - P_{A ∩ B} x‖ ≤ c^k ‖x‖`, `c = ‖P_B P_A - P_{A ∩ B}‖ < 1`.
* `alt_proj_gap_antitone`: for alternating nearest-point maps onto two sets, the gap
  `‖a_k - b_k‖` is nonincreasing and bounded below by the set separation.
* `geometric_decay_of_step`: elementary recursion `e_{k+1} ≤ q e_k ⇒ e_k ≤ q^k e_0`.

Not formalized: identification of `c` with the cosine of the Friedrichs angle, convergence of
alternating projections onto general (non-subspace) closed convex sets, and convergence of the
gap to the distance between the sets.
-/

namespace Formal.Geometry.POCSProject

/-- **Fejér inequality for a convex projection (from the variational inequality).**
In a real inner product space, if `⟪x - p, y - p⟫ ≤ 0` then
`‖p - y‖^2 + ‖x - p‖^2 ≤ ‖x - y‖^2`. -/
theorem fejer_proj_contraction {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x p y : E) (hvi : inner ℝ (x - p) (y - p) ≤ 0) :
    ‖p - y‖ ^ 2 + ‖x - p‖ ^ 2 ≤ ‖x - y‖ ^ 2 := by
  have heq : x - y = (x - p) - (y - p) := by abel
  have hexp : ‖x - y‖ ^ 2 = ‖x - p‖ ^ 2 - 2 * inner ℝ (x - p) (y - p) + ‖y - p‖ ^ 2 := by
    rw [heq, norm_sub_sq_real]
  rw [norm_sub_rev p y]
  linarith

/-- **Fejér inequality for a nearest point of a convex set.** If `C` is convex, `p ∈ C` and
`‖x - p‖ ≤ ‖x - w‖` for all `w ∈ C` (so `p` is a nearest point of `C` to `x`), then for all
`y ∈ C`, `‖p - y‖^2 + ‖x - p‖^2 ≤ ‖x - y‖^2`. The variational inequality is derived from
Mathlib's characterization `norm_eq_iInf_iff_real_inner_le_zero`. -/
theorem fejer_of_nearest {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {C : Set E} (hC : Convex ℝ C) {x p : E} (hp : p ∈ C)
    (hnear : ∀ w ∈ C, ‖x - p‖ ≤ ‖x - w‖) {y : E} (hy : y ∈ C) :
    ‖p - y‖ ^ 2 + ‖x - p‖ ^ 2 ≤ ‖x - y‖ ^ 2 := by
  have hinf : ‖x - p‖ = ⨅ w : C, ‖x - (w : E)‖ := by
    have : Nonempty C := ⟨⟨p, hp⟩⟩
    refine le_antisymm (le_ciInf fun w => hnear w w.2) ?_
    exact ciInf_le (⟨0, Set.forall_mem_range.mpr fun w => norm_nonneg _⟩ : BddBelow (Set.range fun w : C => ‖x - (w : E)‖)) ⟨p, hp⟩
  exact fejer_proj_contraction x p y ((norm_eq_iInf_iff_real_inner_le_zero hC hp).mp hinf y hy)

/-- Elementary recursion: if `0 ≤ q` and `e (k+1) ≤ q * e k` for all `k`, then `e k ≤ q^k * e 0`;
if moreover `q < 1` and `0 < e 0` then `e k < e 0` for `k > 0`. (This is only the recursion; the
alternating-projection contraction itself is `alt_proj_geometric_rate`.) -/
theorem geometric_decay_of_step (e : ℕ → ℝ) {q : ℝ} (hq0 : 0 ≤ q) (hq1 : q < 1)
    (hstep : ∀ k : ℕ, e (k + 1) ≤ q * e k) (k : ℕ) :
    e k ≤ q ^ k * e 0 ∧ (0 < k → 0 < e 0 → e k < e 0) := by
  have hgeom : ∀ n : ℕ, e n ≤ q ^ n * e 0 := by
    intro n
    induction n with
    | zero => simp
    | succ m ih =>
      calc e (m + 1) ≤ q * e m := hstep m
        _ ≤ q * (q ^ m * e 0) := mul_le_mul_of_nonneg_left ih hq0
        _ = q ^ (m + 1) * e 0 := by ring
  refine ⟨hgeom k, ?_⟩
  intro hk hpos
  have hpow_lt : q ^ k < 1 := pow_lt_one₀ hq0 hq1 (by omega)
  have hmul : q ^ k * e 0 < 1 * e 0 := mul_lt_mul_of_pos_right hpow_lt hpos
  linarith [hgeom k]

/-- The alternating sequence `b_0`, `b_{k+1} = PB (PA b_k)`. -/
def altB {E : Type*} (PA PB : E → E) (b₀ : E) : ℕ → E
  | 0 => b₀
  | k + 1 => PB (PA (altB PA PB b₀ k))

/-- **Nonincreasing gap of alternating nearest-point maps.** Let `PA`, `PB` be nearest-point maps
onto `A`, `B` (`PA x ∈ A` and `‖x - PA x‖ ≤ ‖x - a‖` for `a ∈ A`; same for `B`). With `g_k = ‖PA b_k - PB (PA b_k)‖`, `g` is nonincreasing, and `δ ≤ g_k` whenever `δ ≤ ‖a - b‖` for all `a ∈ A`, `b ∈ B`. -/
theorem alt_proj_gap_antitone {E : Type*} [SeminormedAddCommGroup E] (A B : Set E)
    (PA PB : E → E)
    (hPA : ∀ x, PA x ∈ A ∧ ∀ a ∈ A, ‖x - PA x‖ ≤ ‖x - a‖)
    (hPB : ∀ x, PB x ∈ B ∧ ∀ b ∈ B, ‖x - PB x‖ ≤ ‖x - b‖) (b₀ : E) {δ : ℝ}
    (hsep : ∀ a ∈ A, ∀ b ∈ B, δ ≤ ‖a - b‖) :
    (∀ k, ‖PA (altB PA PB b₀ (k + 1)) - PB (PA (altB PA PB b₀ (k + 1)))‖ ≤
        ‖PA (altB PA PB b₀ k) - PB (PA (altB PA PB b₀ k))‖) ∧
    (∀ k, δ ≤ ‖PA (altB PA PB b₀ k) - PB (PA (altB PA PB b₀ k))‖) := by
  refine ⟨fun k => ?_, fun k => hsep _ (hPA _).1 _ (hPB _).1⟩
  set b := altB PA PB b₀ k with hb
  set a := PA b with ha
  set b' := PB a with hb'
  -- altB (k+1) = b'
  have hk1 : altB PA PB b₀ (k + 1) = b' := rfl
  rw [hk1]
  have s1 : ‖PA b' - PB (PA b')‖ ≤ ‖PA b' - b'‖ := (hPB (PA b')).2 b' (hPB a).1
  have s2 : ‖b' - PA b'‖ ≤ ‖b' - a‖ := (hPA b').2 a (hPA b).1
  calc ‖PA b' - PB (PA b')‖ ≤ ‖PA b' - b'‖ := s1
    _ = ‖b' - PA b'‖ := norm_sub_rev _ _
    _ ≤ ‖b' - a‖ := s2
    _ = ‖a - b'‖ := norm_sub_rev _ _

/-- **Firm Non-Expansiveness and 1-Lipschitz Contraction of Convex Projections.**
If `p = P_C x` and `q = P_C y` satisfy the mutual variational inequalities
`inner ℝ (x - p) (q - p) ≤ 0` and `inner ℝ (y - q) (p - q) ≤ 0`, then
(a) `‖p - q‖^2 ≤ inner ℝ (x - y) (p - q)`; (b) `‖p - q‖ ≤ ‖x - y‖`. -/
theorem proj_nonexpansive {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x y p q : E)
    (hp : inner ℝ (x - p) (q - p) ≤ 0) (hq : inner ℝ (y - q) (p - q) ≤ 0) :
    ‖p - q‖ ^ 2 ≤ inner ℝ (x - y) (p - q) ∧ ‖p - q‖ ≤ ‖x - y‖ := by
  have hdecomp : inner ℝ (x - y) (p - q) - ‖p - q‖ ^ 2 =
      -inner ℝ (x - p) (q - p) - inner ℝ (y - q) (p - q) := by
    have hx : x - y = (x - p) - (y - q) + (p - q) := by abel
    rw [hx, inner_add_left, inner_sub_left, real_inner_self_eq_norm_sq]
    have hneg : inner ℝ (x - p) (p - q) = -inner ℝ (x - p) (q - p) := by
      have : p - q = -(q - p) := by abel
      rw [this, inner_neg_right]
    rw [hneg]; ring
  have hfirm : ‖p - q‖ ^ 2 ≤ inner ℝ (x - y) (p - q) := by linarith
  have hcs : inner ℝ (x - y) (p - q) ≤ ‖x - y‖ * ‖p - q‖ := real_inner_le_norm (x - y) (p - q)
  have hlip : ‖p - q‖ ≤ ‖x - y‖ := by
    by_cases h0 : ‖p - q‖ = 0
    · rw [h0]; exact norm_nonneg _
    · have hpos : 0 < ‖p - q‖ := lt_of_le_of_ne (norm_nonneg _) (Ne.symm h0)
      nlinarith
  exact ⟨hfirm, hlip⟩

/-- **Relaxed projection descent.** For `x⁺ = x + ω • (p - x)` with `ω ∈ (0, 2)` and
`inner ℝ (x - p) (y - p) ≤ 0`:
(a) `‖x⁺ - y‖^2 ≤ ‖x - y‖^2 - ω (2 - ω) ‖x - p‖^2`;
(b) `ω (2 - ω) = 1 - (ω - 1)^2 ≤ 1`. -/
theorem relaxed_pocs_rate {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x p y : E) {ω : ℝ} (hω0 : 0 < ω) (_hω2 : ω < 2)
    (hvi : inner ℝ (x - p) (y - p) ≤ 0) :
    ‖x + ω • (p - x) - y‖ ^ 2 ≤ ‖x - y‖ ^ 2 - ω * (2 - ω) * ‖x - p‖ ^ 2 ∧
      ω * (2 - ω) = 1 - (ω - 1) ^ 2 ∧ ω * (2 - ω) ≤ 1 := by
  have heq : x + ω • (p - x) - y = (x - y) - ω • (x - p) := by
    have : p - x = -(x - p) := by abel
    rw [this, smul_neg]; abel
  have hexp : ‖x + ω • (p - x) - y‖ ^ 2 =
      ‖x - y‖ ^ 2 - 2 * ω * inner ℝ (x - y) (x - p) + ω ^ 2 * ‖x - p‖ ^ 2 := by
    rw [heq, norm_sub_sq_real, real_inner_smul_right, norm_smul, Real.norm_eq_abs,
      abs_of_pos hω0, mul_pow]
    ring
  have hinner : ‖x - p‖ ^ 2 ≤ inner ℝ (x - y) (x - p) := by
    have hsplit : x - y = (x - p) - (y - p) := by abel
    rw [hsplit, inner_sub_left, real_inner_self_eq_norm_sq, real_inner_comm (x - p) (y - p)]
    linarith
  have hdesc : ‖x + ω • (p - x) - y‖ ^ 2 ≤ ‖x - y‖ ^ 2 - ω * (2 - ω) * ‖x - p‖ ^ 2 := by
    rw [hexp]; nlinarith
  refine ⟨hdesc, by ring, ?_⟩
  nlinarith [sq_nonneg (ω - 1)]

/-- The relaxation coefficient `ω (2 - ω)` equals its maximum `1` exactly when `ω = 1`. -/
theorem relaxed_coeff_eq_one_iff (ω : ℝ) : ω * (2 - ω) = 1 ↔ ω = 1 := by
  constructor
  · intro h
    have : (ω - 1) ^ 2 = 0 := by nlinarith
    have := pow_eq_zero_iff (two_ne_zero) |>.mp this
    linarith
  · rintro rfl; norm_num

/-! ### Alternating projections between two subspaces (von Neumann 1950), finite dimension -/

section TwoSubspaces

open ContinuousLinearMap Submodule

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- The alternating-projection operator `P_B ∘ P_A` for two subspaces. -/
noncomputable def altOp (A B : Submodule ℝ E) : E →L[ℝ] E := B.starProjection * A.starProjection

/-- The alternating iterates: `x₀ = x`, `x_{k+1} = P_B (P_A x_k)`. -/
noncomputable def altSeq (A B : Submodule ℝ E) (x : E) : ℕ → E
  | 0 => x
  | k + 1 => B.starProjection (A.starProjection (altSeq A B x k))

/-- The convergence factor: operator norm of `P_B P_A - P_{A ⊓ B}`. -/
noncomputable def altRate (A B : Submodule ℝ E) : ℝ :=
  ‖altOp A B - (A ⊓ B).starProjection‖

theorem altSeq_eq_pow (A B : Submodule ℝ E) (x : E) (k : ℕ) :
    altSeq A B x k = (altOp A B ^ k) x := by
  induction k with
  | zero => simp [altSeq]
  | succ k ih =>
    rw [pow_succ', mul_apply_eq_comp, ← ih]
    simp [altSeq, altOp]

private theorem proj_inf_mul_left (A B : Submodule ℝ E) :
    (A ⊓ B).starProjection * A.starProjection = (A ⊓ B).starProjection :=
  starProjection_comp_starProjection_of_le inf_le_left

private theorem proj_inf_mul_right (A B : Submodule ℝ E) :
    (A ⊓ B).starProjection * B.starProjection = (A ⊓ B).starProjection :=
  starProjection_comp_starProjection_of_le inf_le_right

private theorem proj_mul_inf_left (A B : Submodule ℝ E) :
    A.starProjection * (A ⊓ B).starProjection = (A ⊓ B).starProjection := by
  ext y
  simp only [mul_apply_eq_comp]
  exact starProjection_eq_self_iff.mpr (Submodule.mem_inf.mp (starProjection_apply_mem (A ⊓ B) y)).1

private theorem proj_mul_inf_right (A B : Submodule ℝ E) :
    B.starProjection * (A ⊓ B).starProjection = (A ⊓ B).starProjection := by
  ext y
  simp only [mul_apply_eq_comp]
  exact starProjection_eq_self_iff.mpr (Submodule.mem_inf.mp (starProjection_apply_mem (A ⊓ B) y)).2

private theorem proj_idem (A B : Submodule ℝ E) :
    (A ⊓ B).starProjection * (A ⊓ B).starProjection = (A ⊓ B).starProjection :=
  (isIdempotentElem_starProjection (A ⊓ B)).eq

private theorem alt_mul_inf (A B : Submodule ℝ E) :
    altOp A B * (A ⊓ B).starProjection = (A ⊓ B).starProjection := by
  unfold altOp
  rw [mul_assoc, proj_mul_inf_left, proj_mul_inf_right]

private theorem inf_mul_alt (A B : Submodule ℝ E) :
    (A ⊓ B).starProjection * altOp A B = (A ⊓ B).starProjection := by
  unfold altOp
  rw [← mul_assoc, proj_inf_mul_right, proj_inf_mul_left]

private theorem pow_mul_inf (A B : Submodule ℝ E) (n : ℕ) :
    altOp A B ^ (n + 1) * (A ⊓ B).starProjection = (A ⊓ B).starProjection := by
  induction n with
  | zero => simpa using alt_mul_inf A B
  | succ n ih => rw [pow_succ', mul_assoc, ih, alt_mul_inf]

/-- For `k ≥ 1`: `(P_B P_A)^k - P_{A ⊓ B} = (P_B P_A - P_{A ⊓ B})^k`. -/
theorem altOp_pow_sub (A B : Submodule ℝ E) (n : ℕ) :
    altOp A B ^ (n + 1) - (A ⊓ B).starProjection
      = (altOp A B - (A ⊓ B).starProjection) ^ (n + 1) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [pow_succ (altOp A B - (A ⊓ B).starProjection) (n + 1), ← ih, mul_sub, sub_mul, sub_mul,
      pow_mul_inf, inf_mul_alt, proj_idem, pow_succ]
    abel

/-- Strict contraction on the nonzero vectors: `‖(P_B P_A - P_{A ⊓ B}) x‖ < ‖x‖` for `x ≠ 0`. -/
theorem altDiff_norm_lt (A B : Submodule ℝ E) {x : E} (hx : x ≠ 0) :
    ‖(altOp A B - (A ⊓ B).starProjection) x‖ < ‖x‖ := by
  set P := (A ⊓ B).starProjection with hP
  have hPfix : altOp A B (P x) = P x := by
    have := congrArg (fun f => f x) (alt_mul_inf A B)
    simpa using this
  have hT : (altOp A B - P) x = altOp A B (x - P x) := by
    simp [map_sub, hPfix]
  have hperp : ‖x‖ ^ 2 = ‖P x‖ ^ 2 + ‖x - P x‖ ^ 2 := by
    have hi : inner ℝ (P x) (x - P x) = 0 := by
      rw [real_inner_comm]
      exact starProjection_inner_eq_zero x (P x) (starProjection_apply_mem _ x)
    have := norm_add_sq_eq_norm_sq_add_norm_sq_of_inner_eq_zero (P x) (x - P x) hi
    simpa [sq] using this
  have h1 : ‖altOp A B (x - P x)‖ ≤ ‖x - P x‖ := by
    unfold altOp
    rw [mul_apply_eq_comp]
    exact (norm_starProjection_apply_le B _).trans (norm_starProjection_apply_le A _)
  have h2 : ‖x - P x‖ ≤ ‖x‖ := by
    nlinarith [norm_nonneg (P x), norm_nonneg (x - P x), norm_nonneg x]
  rw [hT]
  refine lt_of_le_of_ne (h1.trans h2) ?_
  intro heq
  have hxe : ‖x - P x‖ = ‖x‖ := le_antisymm h2 (le_of_eq_of_le heq.symm h1)
  have hPx : P x = 0 := by
    have : ‖P x‖ ^ 2 = 0 := by have := hperp; rw [hxe] at this; linarith
    exact norm_eq_zero.mp (pow_eq_zero_iff two_ne_zero |>.mp this)
  have hy : x - P x = x := by rw [hPx, sub_zero]
  rw [hy] at heq
  have hBA : ‖B.starProjection (A.starProjection x)‖ = ‖x‖ := by
    have := heq; unfold altOp at this; rwa [mul_apply_eq_comp] at this
  have hA : ‖A.starProjection x‖ = ‖x‖ := by
    have e1 : ‖B.starProjection (A.starProjection x)‖ ≤ ‖A.starProjection x‖ :=
      norm_starProjection_apply_le B _
    have e2 : ‖A.starProjection x‖ ≤ ‖x‖ := norm_starProjection_apply_le A _
    linarith
  have hxA : x ∈ A := (mem_iff_norm_starProjection A x).mpr hA
  have hAx : A.starProjection x = x := starProjection_eq_self_iff.mpr hxA
  have hB : ‖B.starProjection x‖ = ‖x‖ := by rwa [hAx] at hBA
  have hxB : x ∈ B := (mem_iff_norm_starProjection B x).mpr hB
  have hxM : x ∈ A ⊓ B := ⟨hxA, hxB⟩
  have : P x = x := starProjection_eq_self_iff.mpr hxM
  exact hx (by rw [← this, hPx])

/-- The convergence factor is `< 1`. Finite dimension is used for compactness of the unit
sphere, so that the supremum of `‖T x‖` over unit `x` is attained. -/
theorem altRate_lt_one (A B : Submodule ℝ E) : altRate A B < 1 := by
  unfold altRate
  set T := altOp A B - (A ⊓ B).starProjection
  by_cases hn : Nontrivial E
  · have : Nontrivial E := hn
    obtain ⟨x₀, hx₀⟩ := (NormedSpace.sphere_nonempty (E := E) (x := (0 : E)) (r := (1 : ℝ))).mpr zero_le_one
    have hcomp : IsCompact (Metric.sphere (0 : E) 1) := isCompact_sphere 0 1
    obtain ⟨m, hm, hmax⟩ := hcomp.exists_isMaxOn ⟨x₀, hx₀⟩ T.continuous.norm.continuousOn
    have hm1 : ‖m‖ = 1 := by simpa using hm
    have hmne : m ≠ 0 := by intro h; rw [h] at hm1; simp at hm1
    have hlt : ‖T m‖ < 1 := by
      have := altDiff_norm_lt A B hmne
      rwa [hm1] at this
    refine lt_of_le_of_lt (T.opNorm_le_of_unit_norm (norm_nonneg _) fun x hx => ?_) hlt
    exact hmax (by simpa using hx)
  · have : Subsingleton E := not_nontrivial_iff_subsingleton.mp hn
    have : T = 0 := by ext y; exact Subsingleton.elim _ _
    rw [this]; simp

/-- **Von Neumann's alternating projection theorem with geometric rate** (two subspaces of a
finite-dimensional real inner-product space). With `c = ‖P_B P_A - P_{A ⊓ B}‖`, we have `0 ≤ c < 1` and
`‖(P_B P_A)^k x - P_{A ⊓ B} x‖ ≤ c^k ‖x‖` for every `x` and `k`. -/
theorem alt_proj_geometric_rate (A B : Submodule ℝ E) :
    0 ≤ altRate A B ∧ altRate A B < 1 ∧
      ∀ (x : E) (k : ℕ), ‖altSeq A B x k - (A ⊓ B).starProjection x‖ ≤ altRate A B ^ k * ‖x‖ := by
  refine ⟨norm_nonneg _, altRate_lt_one A B, fun x k => ?_⟩
  rw [altSeq_eq_pow]
  cases k with
  | zero =>
    simp only [pow_zero, one_mul, one_apply_eq_self]
    set P := (A ⊓ B).starProjection
    have hi : inner ℝ (P x) (x - P x) = 0 := by
      rw [real_inner_comm]
      exact starProjection_inner_eq_zero x (P x) (starProjection_apply_mem _ x)
    have := norm_add_sq_eq_norm_sq_add_norm_sq_of_inner_eq_zero (P x) (x - P x) hi
    simp only [add_sub_cancel] at this
    nlinarith [norm_nonneg (P x), norm_nonneg (x - P x), norm_nonneg x]
  | succ n =>
    have h := congrArg (fun f => f x) (altOp_pow_sub A B n)
    simp only [sub_apply] at h
    rw [h]
    calc ‖((altOp A B - (A ⊓ B).starProjection) ^ (n + 1)) x‖
        ≤ ‖(altOp A B - (A ⊓ B).starProjection) ^ (n + 1)‖ * ‖x‖ := le_opNorm _ _
      _ ≤ altRate A B ^ (n + 1) * ‖x‖ := by
          gcongr
          exact norm_pow_le' _ (Nat.succ_pos n)

/-- Convergence `x_k → P_{A ⊓ B} x` (von Neumann 1950). -/
theorem alt_proj_tendsto (A B : Submodule ℝ E) (x : E) :
    Filter.Tendsto (altSeq A B x) Filter.atTop (nhds ((A ⊓ B).starProjection x)) := by
  obtain ⟨h0, h1, hb⟩ := alt_proj_geometric_rate A B
  rw [tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero (fun k => norm_nonneg _) (fun k => hb x k) ?_
  simpa using (tendsto_pow_atTop_nhds_zero_of_lt_one h0 h1).mul_const ‖x‖

end TwoSubspaces

end Formal.Geometry.POCSProject
