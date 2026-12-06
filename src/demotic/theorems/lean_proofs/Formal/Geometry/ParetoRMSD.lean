import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Data.Matrix.Basic
import Mathlib.LinearAlgebra.Matrix.Adjugate
import Mathlib.LinearAlgebra.Matrix.Determinant.Basic
import Mathlib.LinearAlgebra.Matrix.NonsingularInverse
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Tactic

/-!
# Pareto scalarization, hypervolume, and rigid-body alignment (RMSD, dRMSD)

Lean 4 / Mathlib proofs of:
1. `linear_scalarization_blindness`: on the explicit three-point bi-objective front
   `{(0,1), (t,t), (1,0)}` the algebraic gap identity
   `w₁ t + w₂ t - min(w₂, w₁) = (2t-1) min(w₁, w₂) + t |w₁ - w₂|`; for `0 < t < 1` the middle
   point is strictly Pareto-optimal; for `t > 1/2` every strictly positive weight vector prefers
   another front point (so the middle point is never a minimizer of a linear scalarization); for
   `t ≤ 1/2` the weights `(1,1)` make it a minimizer.
2. `chebychev_pareto_completeness`: weighted Chebychev scalarization with inverse-margin weights
   recovers every weakly Pareto-optimal point (Bowman 1976); every global minimizer of the
   augmented Chebychev scalarization with positive weights is strictly Pareto-optimal (Steuer-Choo
   1983); and `0 < ε ≤ γ/m` is a sufficient augmentation parameter under a Chebychev gap `γ`.
3. `hypervolume_strict_monotonicity`: positivity and box ceiling of the 2D hypervolume of a
   sorted front, and the change of the strip sum `hv2D` under single-point replacement,
   including the strip `(nextX - a*) (b_j - b*)`. The strip sum equals the hypervolume only
   while the updated front stays sorted.
4. `centroid_and_rmsd_triangle`: weighted centroid Pythagorean identity in any real inner
   product space, triangle inequality for weighted coordinate RMSD, and nonnegativity, symmetry
   and triangle inequality for the optimal-superposition RMSD over any subgroup `G` of linear
   isometries (infimum over `G`, no translation part).
5. `drmsd_sqrt2_and_chiral_gap`: for probability weights, the pair-deviation variance identity
   `∑ w_i w_j ‖δ_i - δ_j‖² = 2 RMSD² - 2 ‖δ̄‖²`, the ceiling `dRMSD ≤ √2 · RMSD` (also
   against the optimal superposition of the centred clouds); the off-diagonal uniform version with
   constant `2N/(N-1)`; equality of the all-pairs ceiling and of the off-diagonal constant on an
   explicit 1D witness for every even `N = 2k`; and the regular tetrahedron `X` and `-X`:
   `dRMSD = 0` while every `SO(3)` superposition (with translation) has squared RMSD `≥ 4 r²`,
   attained.
-/

namespace Formal.Geometry.ParetoRMSD

open scoped BigOperators Matrix

/-! ## Pareto optimality notions (used in Sections 1 and 2) -/

/-- A point `x*` is weakly Pareto-optimal if no feasible `x` strictly improves all objectives
(minimization). -/
def WeaklyPareto {X : Type*} {m : ℕ} (f : X → Fin m → ℝ) (xStar : X) : Prop :=
  ∀ x : X, ¬(∀ i : Fin m, f x i < f xStar i)

/-- A point `x*` is strictly Pareto-optimal if no feasible `x` weakly improves all objectives
with at least one strict improvement (minimization). -/
def StrictlyPareto {X : Type*} {m : ℕ} (f : X → Fin m → ℝ) (xStar : X) : Prop :=
  ∀ x : X, ¬((∀ i : Fin m, f x i ≤ f xStar i) ∧ ∃ j : Fin m, f x j < f xStar j)

/-! ## Section 1: Non-Convex Linear Scalarization Blindness -/

/-- The three-point bi-objective front `{(0, 1), (t, t), (1, 0)}` (objectives to be minimized),
indexed `0, 1, 2`. -/
def threePointFront (t : ℝ) : Fin 3 → Fin 2 → ℝ := ![![0, 1], ![t, t], ![1, 0]]

/-- Linear scalarization `w₀ f₀(x) + w₁ f₁(x)` of the three-point front. -/
def linScal (w : Fin 2 → ℝ) (f : Fin 3 → Fin 2 → ℝ) (x : Fin 3) : ℝ :=
  w 0 * f x 0 + w 1 * f x 1

/-- Linear-scalarization blindness on the non-convex three-point front
`{(0, 1), (t, t), (1, 0)}` (minimization; the phenomenon that supported points of a convex hull
are the only ones reachable by positive linear weights is classical, e.g. Boyd–Vandenberghe 2004,
§4.7; Ehrgott 2005, Ch. 3). Here it is proved for this explicit front:

1. the gap identity `w₁ t + w₂ t - min w₂ w₁ = (2t-1) min w₁ w₂ + t |w₁ - w₂|`;
2. for `0 < t < 1` the middle point is strictly Pareto-optimal in the front
   (`StrictlyPareto (threePointFront t) 1`);
3. for `1/2 < t` and every strictly positive weight vector some other point of the front has a
   strictly smaller linear scalarization, so `(t, t)` is never a minimizer;
4. for `t ≤ 1/2` the uniform weights `(1, 1)` make `(t, t)` a minimizer of the scalarization
   over the front. -/
theorem linear_scalarization_blindness (t w₁ w₂ : ℝ) :
    -- (1) Algebraic gap identity for all t, w₁, w₂
    (w₁ * t + w₂ * t - min w₂ w₁ = (2 * t - 1) * min w₁ w₂ + t * |w₁ - w₂|) ∧
    -- (2) Strict Pareto optimality of (t, t) in the front whenever 0 < t < 1
    (0 < t → t < 1 → StrictlyPareto (threePointFront t) 1) ∧
    -- (3) Blindness for t > 1/2 over ALL positive weights: some other front point is strictly
    --     better for the scalarization, with explicit margin ≥ (2t - 1) min w₁ w₂
    (1 / 2 < t → 0 < w₁ → 0 < w₂ →
      (2 * t - 1) * min w₁ w₂ ≤ w₁ * t + w₂ * t - min w₂ w₁ ∧
      ∃ x : Fin 3, linScal ![w₁, w₂] (threePointFront t) x <
        linScal ![w₁, w₂] (threePointFront t) 1) ∧
    -- (4) For t ≤ 1/2, uniform weights make (t, t) a scalarization minimizer over the front
    (t ≤ 1 / 2 → ∀ x : Fin 3,
      linScal ![1, 1] (threePointFront t) 1 ≤ linScal ![1, 1] (threePointFront t) x) := by
  have hgap : w₁ * t + w₂ * t - min w₂ w₁ = (2 * t - 1) * min w₁ w₂ + t * |w₁ - w₂| := by
    by_cases h : w₁ ≤ w₂
    · rw [min_eq_right h, min_eq_left h, abs_of_nonpos (by linarith)]; ring
    · push Not at h
      rw [min_eq_left (le_of_lt h), min_eq_right (le_of_lt h), abs_of_pos (by linarith)]; ring
  refine ⟨hgap, ?_, ?_, ?_⟩
  · intro ht0 ht1 x
    rintro ⟨hle, j, hj⟩
    fin_cases x <;> fin_cases j <;>
      simp [threePointFront] at hle hj <;> (obtain ⟨h1, h2⟩ := hle; linarith)
  · intro ht_half hw₁ hw₂
    have hmin_pos : 0 < min w₁ w₂ := lt_min hw₁ hw₂
    have ht_pos : 0 < t := by linarith
    have h1 : 0 ≤ t * |w₁ - w₂| := mul_nonneg (le_of_lt ht_pos) (abs_nonneg _)
    have h2 : 0 < (2 * t - 1) * min w₁ w₂ := mul_pos (by linarith) hmin_pos
    refine ⟨by linarith, ?_⟩
    by_cases h : w₁ ≤ w₂
    · refine ⟨2, ?_⟩
      have : min w₂ w₁ = w₁ := min_eq_right h
      simp only [linScal, threePointFront]
      simp
      linarith
    · refine ⟨0, ?_⟩
      push Not at h
      have : min w₂ w₁ = w₂ := min_eq_left (le_of_lt h)
      simp only [linScal, threePointFront]
      simp
      linarith
  · intro ht x
    fin_cases x <;> simp [linScal, threePointFront] <;> linarith

/-! ## Section 2: Weighted & Augmented Chebychev Completeness -/

/-- Weighted Chebychev scalarization objective `max_i w_i (f x i - z i)`. -/
noncomputable def chebyObj {X : Type*} {m : ℕ} (hm : 0 < m)
    (w z : Fin m → ℝ) (f : X → Fin m → ℝ) (x : X) : ℝ :=
  haveI : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  Finset.univ.sup' Finset.univ_nonempty (fun i => w i * (f x i - z i))

/-- Augmented weighted Chebychev objective `max_i w_i (f x i - z i) + ε ∑_i w_i (f x i - z i)`. -/
noncomputable def augChebyObj {X : Type*} {m : ℕ} (hm : 0 < m)
    (w : Fin m → ℝ) (ε : ℝ) (z : Fin m → ℝ) (f : X → Fin m → ℝ) (x : X) : ℝ :=
  chebyObj hm w z f x + ε * ∑ i : Fin m, w i * (f x i - z i)

/-- Chebychev completeness (Bowman 1976), augmented-Chebychev strict Pareto guarantee
(Steuer-Choo 1983), and the sufficient recovery condition `ε ≤ γ / m`. -/
theorem chebychev_pareto_completeness {X : Type*} {m : ℕ} (hm : 0 < m)
    (z : Fin m → ℝ) (f : X → Fin m → ℝ) (hz : ∀ x i, z i < f x i) :
    -- (1) Universal completeness: every weakly Pareto point is a global Chebychev minimizer
    (∀ xStar : X, WeaklyPareto f xStar →
      let w : Fin m → ℝ := fun i => (f xStar i - z i)⁻¹
      (∀ i, 0 < w i) ∧ chebyObj hm w z f xStar = 1 ∧ ∀ x, 1 ≤ chebyObj hm w z f x) ∧
    -- (2) Augmented Chebychev strict Pareto guarantee for all w > 0, ε > 0
    (∀ (w : Fin m → ℝ) (ε : ℝ) (xStar : X),
      (∀ i, 0 < w i) → 0 < ε →
      (∀ x, augChebyObj hm w ε z f xStar ≤ augChebyObj hm w ε z f x) →
      StrictlyPareto f xStar) ∧
    -- (3) Sufficient augmentation parameter ε ≤ γ / m under a Chebychev gap γ
    (∀ (xStar : X) (γ ε : ℝ),
      0 < γ → 0 < ε → ε ≤ γ / (m : ℝ) →
      let w : Fin m → ℝ := fun i => (f xStar i - z i)⁻¹
      (∀ x, f x ≠ f xStar → 1 + γ ≤ chebyObj hm w z f x) →
      ∀ x, f x ≠ f xStar → augChebyObj hm w ε z f xStar < augChebyObj hm w ε z f x) := by
  have : Nonempty (Fin m) := ⟨⟨0, hm⟩⟩
  refine ⟨?_, ?_, ?_⟩
  · intro xStar hwp
    dsimp only
    set w : Fin m → ℝ := fun i => (f xStar i - z i)⁻¹
    have hw_pos : ∀ i, 0 < w i := fun i => inv_pos.mpr (sub_pos.mpr (hz xStar i))
    have hval : ∀ i, w i * (f xStar i - z i) = 1 := fun i =>
      inv_mul_cancel₀ (ne_of_gt (sub_pos.mpr (hz xStar i)))
    have hcheby_star : chebyObj hm w z f xStar = 1 := by
      unfold chebyObj
      apply le_antisymm
      · refine Finset.sup'_le _ _ (fun i _ => ?_)
        rw [hval i]
      · have hle := Finset.le_sup' (f := fun i => w i * (f xStar i - z i))
          (Finset.mem_univ (⟨0, hm⟩ : Fin m))
        simpa only [hval ⟨0, hm⟩] using hle
    refine ⟨hw_pos, hcheby_star, fun x => ?_⟩
    have hex : ∃ i : Fin m, f xStar i ≤ f x i := by
      by_contra hall
      push Not at hall
      exact hwp x hall
    obtain ⟨i, hi⟩ := hex
    have h1 : 1 ≤ w i * (f x i - z i) := by
      rw [← hval i]
      exact mul_le_mul_of_nonneg_left (by linarith) (le_of_lt (hw_pos i))
    exact le_trans h1 (Finset.le_sup' (f := fun j => w j * (f x j - z j)) (Finset.mem_univ i))
  · intro w ε xStar hw hε hmin x ⟨hle, j, hlt⟩
    have hcheby_le : chebyObj hm w z f x ≤ chebyObj hm w z f xStar := by
      unfold chebyObj
      refine Finset.sup'_le _ _ (fun i _ => ?_)
      have hterm : w i * (f x i - z i) ≤ w i * (f xStar i - z i) :=
        mul_le_mul_of_nonneg_left (by linarith [hle i]) (le_of_lt (hw i))
      exact le_trans hterm
        (Finset.le_sup' (f := fun k => w k * (f xStar k - z k)) (Finset.mem_univ i))
    have hsum_lt : ∑ i : Fin m, w i * (f x i - z i) < ∑ i : Fin m, w i * (f xStar i - z i) := by
      refine Finset.sum_lt_sum (fun i _ => ?_) ⟨j, Finset.mem_univ j, ?_⟩
      · exact mul_le_mul_of_nonneg_left (by linarith [hle i]) (le_of_lt (hw i))
      · exact mul_lt_mul_of_pos_left (by linarith) (hw j)
    have haug_lt : augChebyObj hm w ε z f x < augChebyObj hm w ε z f xStar := by
      unfold augChebyObj
      linarith [mul_lt_mul_of_pos_left hsum_lt hε]
    linarith [hmin x]
  · intro xStar γ ε hγ hε hε_le
    dsimp only
    set w : Fin m → ℝ := fun i => (f xStar i - z i)⁻¹
    intro hgap x hne
    have hw_pos : ∀ i, 0 < w i := fun i => inv_pos.mpr (sub_pos.mpr (hz xStar i))
    have hval : ∀ i, w i * (f xStar i - z i) = 1 := fun i =>
      inv_mul_cancel₀ (ne_of_gt (sub_pos.mpr (hz xStar i)))
    have hcheby_star : chebyObj hm w z f xStar = 1 := by
      unfold chebyObj
      apply le_antisymm
      · refine Finset.sup'_le _ _ (fun i _ => by rw [hval i])
      · simpa only [hval ⟨0, hm⟩] using
          Finset.le_sup' (f := fun i => w i * (f xStar i - z i)) (Finset.mem_univ (⟨0, hm⟩ : Fin m))
    have hsum_star : ∑ i : Fin m, w i * (f xStar i - z i) = (m : ℝ) := by
      simp [hval]
    have hsum_x_pos : 0 < ∑ i : Fin m, w i * (f x i - z i) := by
      refine Finset.sum_pos (fun i _ => mul_pos (hw_pos i) (sub_pos.mpr (hz x i)))
        Finset.univ_nonempty
    have hm_pos : (0 : ℝ) < (m : ℝ) := Nat.cast_pos.mpr hm
    have hεm : ε * (m : ℝ) ≤ γ := (le_div_iff₀ hm_pos).mp hε_le
    unfold augChebyObj
    rw [hcheby_star, hsum_star]
    have hεsum : 0 < ε * ∑ i : Fin m, w i * (f x i - z i) := mul_pos hε hsum_x_pos
    linarith [hgap x hne]

/-! ## Section 3: 2D Pareto hypervolume monotonicity and insertion contribution -/

/-- Right x-boundary of strip `i` in a sorted 2D Pareto front bounded by reference `r₁`. -/
def nextX {k : ℕ} (a : Fin k → ℝ) (r₁ : ℝ) (i : Fin k) : ℝ :=
  if h : i.val + 1 < k then a ⟨i.val + 1, h⟩ else r₁

/-- 2D hypervolume indicator of a sorted Pareto front `(a_i, b_i)` w.r.t. `(r₁, r₂)`. -/
def hv2D {k : ℕ} (a b : Fin k → ℝ) (r₁ r₂ : ℝ) : ℝ :=
  ∑ i : Fin k, (nextX a r₁ i - a i) * (r₂ - b i)

/-- Telescoping identity: the widths of the 2D hypervolume strips sum to `r₁ - a 0`. -/
private lemma sum_nextX_sub {k : ℕ} (hk : 0 < k) (a : Fin k → ℝ) (r₁ : ℝ) :
    ∑ i : Fin k, (nextX a r₁ i - a i) = r₁ - a ⟨0, hk⟩ := by
  induction k generalizing r₁ with
  | zero => omega
  | succ n ih =>
    cases n with
    | zero =>
      simp [nextX]
    | succ m =>
      rw [Fin.sum_univ_castSucc]
      have hlast : nextX a r₁ (Fin.last (m + 1)) = r₁ := by
        simp [nextX]
      rw [hlast]
      set a' : Fin (m + 1) → ℝ := fun i => a i.castSucc
      have hrec : ∑ i : Fin (m + 1), (nextX a r₁ i.castSucc - a i.castSucc) =
          ∑ i : Fin (m + 1), (nextX a' (a (Fin.last (m + 1))) i - a' i) := by
        refine Finset.sum_congr rfl (fun i _ => ?_)
        dsimp only [nextX, a']
        by_cases hi : i.val + 1 < m + 1
        · have hi2 : i.castSucc.val + 1 < m + 2 := by simp; omega
          simp only [hi, hi2, ↓reduceDIte]
          rfl
        · have hi2 : i.castSucc.val + 1 < m + 2 := by simp; omega
          simp only [hi, hi2, ↓reduceDIte]
          have heq : (⟨i.castSucc.val + 1, hi2⟩ : Fin (m + 2)) = Fin.last (m + 1) := by
            ext; simp; omega
          rw [heq]
      rw [hrec, ih (Nat.succ_pos m) a' (a (Fin.last (m + 1)))]
      simp only [a']
      have h0 : (⟨0, Nat.succ_pos m⟩ : Fin (m + 1)).castSucc = ⟨0, hk⟩ := rfl
      rw [h0]
      ring

/-- Properties of the strip sum `hv2D` of a sorted front: positivity, box ceiling, the
single-point replacement identity for `hv2D` (a formal identity for the strip sum; it equals the
hypervolume gain only when the updated front stays sorted, i.e. `a (j-1) < aNew` and
`b (j+1) < bNew`, which is not assumed or proved here), and the strip-splitting arithmetic. -/
theorem hypervolume_strict_monotonicity {k : ℕ} (hk : 0 < k)
    (a b : Fin k → ℝ) (r₁ r₂ : ℝ)
    (ha_inc : ∀ i j : Fin k, i < j → a i < a j)
    (hb_dec : ∀ i j : Fin k, i < j → b j < b i)
    (hbox : ∀ i : Fin k, a i < r₁ ∧ b i < r₂) :
    -- (1) Strict positivity and bounding-box ceiling
    (0 < hv2D a b r₁ r₂ ∧
      hv2D a b r₁ r₂ ≤ (r₁ - a ⟨0, hk⟩) * (r₂ - b ⟨k - 1, by omega⟩)) ∧
    -- (2) Single-point improvement gain identity and strict increase
    (∀ (j : Fin k) (aNew bNew : ℝ),
      let prevB := if h : 0 < j.val then b ⟨j.val - 1, by omega⟩ else r₂
      hv2D (Function.update a j aNew) (Function.update b j bNew) r₁ r₂ - hv2D a b r₁ r₂ =
        (a j - aNew) * (prevB - b j) + (nextX a r₁ j - aNew) * (b j - bNew)) ∧
    (∀ (j : Fin k) (aNew bNew : ℝ),
      aNew ≤ a j → bNew ≤ b j → (aNew < a j ∨ bNew < b j) →
      hv2D a b r₁ r₂ < hv2D (Function.update a j aNew) (Function.update b j bNew) r₁ r₂) ∧
    -- (3) Strip-splitting arithmetic for strip j (not an hv2D statement about a longer front)
    (∀ (j : Fin k) (aStar bStar : ℝ),
      a j < aStar → aStar < nextX a r₁ j → bStar < b j →
      (aStar - a j) * (r₂ - b j) + (nextX a r₁ j - aStar) * (r₂ - bStar) -
        (nextX a r₁ j - a j) * (r₂ - b j) = (nextX a r₁ j - aStar) * (b j - bStar) ∧
      0 < (nextX a r₁ j - aStar) * (b j - bStar)) := by
  have hwidth_pos : ∀ i : Fin k, 0 < nextX a r₁ i - a i := by
    intro i
    unfold nextX
    split_ifs with hi
    · exact sub_pos.mpr (ha_inc i ⟨i.val + 1, hi⟩ (by simp [Fin.lt_def]))
    · exact sub_pos.mpr (hbox i).1
  have hheight_pos : ∀ i : Fin k, 0 < r₂ - b i := fun i => sub_pos.mpr (hbox i).2
  -- Helper identity for part (2)
  have hupd_eq : ∀ (j : Fin k) (aNew bNew : ℝ),
      let prevB := if h : 0 < j.val then b ⟨j.val - 1, by omega⟩ else r₂
      hv2D (Function.update a j aNew) (Function.update b j bNew) r₁ r₂ - hv2D a b r₁ r₂ =
        (a j - aNew) * (prevB - b j) + (nextX a r₁ j - aNew) * (b j - bNew) := by
    intro j aNew bNew
    dsimp only
    set a' := Function.update a j aNew
    set b' := Function.update b j bNew
    unfold hv2D
    rw [← Finset.sum_sub_distrib]
    have hnext_j : nextX a' r₁ j = nextX a r₁ j := by
      unfold nextX
      split_ifs with hj
      · have hne : (⟨j.val + 1, hj⟩ : Fin k) ≠ j := by
          intro heq; have := congrArg Fin.val heq; simp at this
        exact Function.update_of_ne hne aNew a
      · rfl
    by_cases hj0 : 0 < j.val
    · simp only [hj0, ↓reduceDIte]
      set jm1 : Fin k := ⟨j.val - 1, by omega⟩
      have hne_jm1_j : jm1 ≠ j := by
        intro heq; have := congrArg Fin.val heq; simp [jm1] at this; omega
      have hpair_zero : ∀ i : Fin k, i ≠ j → i ≠ jm1 →
          (nextX a' r₁ i - a' i) * (r₂ - b' i) - (nextX a r₁ i - a i) * (r₂ - b i) = 0 := by
        intro i hij hijm1
        have hai : a' i = a i := Function.update_of_ne hij aNew a
        have hbi : b' i = b i := Function.update_of_ne hij bNew b
        have hni : nextX a' r₁ i = nextX a r₁ i := by
          unfold nextX
          split_ifs with hi
          · have hne : (⟨i.val + 1, hi⟩ : Fin k) ≠ j := by
              intro heq
              apply hijm1
              ext
              have := congrArg Fin.val heq
              simp [jm1] at this ⊢
              omega
            exact Function.update_of_ne hne aNew a
          · rfl
        rw [hai, hbi, hni, sub_self]
      have hsum_pair :
          ∑ i : Fin k, ((nextX a' r₁ i - a' i) * (r₂ - b' i) - (nextX a r₁ i - a i) * (r₂ - b i)) =
          ((nextX a' r₁ j - a' j) * (r₂ - b' j) - (nextX a r₁ j - a j) * (r₂ - b j)) +
          ((nextX a' r₁ jm1 - a' jm1) * (r₂ - b' jm1) - (nextX a r₁ jm1 - a jm1) * (r₂ - b jm1)) := by
        rw [← Finset.sum_subset (s₁ := {j, jm1}) (Finset.subset_univ _)]
        · rw [Finset.sum_pair hne_jm1_j.symm]
        · intro i _ hi
          simp only [Finset.mem_insert, Finset.mem_singleton, not_or] at hi
          exact hpair_zero i hi.1 hi.2
      rw [hsum_pair, hnext_j]
      have haj : a' j = aNew := Function.update_self j aNew a
      have hbj : b' j = bNew := Function.update_self j bNew b
      have hajm1 : a' jm1 = a jm1 := Function.update_of_ne hne_jm1_j aNew a
      have hbjm1 : b' jm1 = b jm1 := Function.update_of_ne hne_jm1_j bNew b
      have hnjm1_lt : jm1.val + 1 < k := by simp [jm1]; omega
      have hnjm1_eq : (⟨jm1.val + 1, hnjm1_lt⟩ : Fin k) = j := by
        ext; simp [jm1]; omega
      have hnext_jm1' : nextX a' r₁ jm1 = aNew := by
        unfold nextX
        simp only [hnjm1_lt, ↓reduceDIte, hnjm1_eq]
        exact haj
      have hnext_jm1 : nextX a r₁ jm1 = a j := by
        unfold nextX
        simp only [hnjm1_lt, ↓reduceDIte, hnjm1_eq]
      rw [haj, hbj, hajm1, hbjm1, hnext_jm1', hnext_jm1]
      ring
    · simp only [hj0, ↓reduceDIte]
      have hother_zero : ∀ i : Fin k, i ≠ j →
          (nextX a' r₁ i - a' i) * (r₂ - b' i) - (nextX a r₁ i - a i) * (r₂ - b i) = 0 := by
        intro i hij
        have hai : a' i = a i := Function.update_of_ne hij aNew a
        have hbi : b' i = b i := Function.update_of_ne hij bNew b
        have hni : nextX a' r₁ i = nextX a r₁ i := by
          unfold nextX
          split_ifs with hi
          · have hne : (⟨i.val + 1, hi⟩ : Fin k) ≠ j := by
              intro heq; have := congrArg Fin.val heq; simp at this; omega
            exact Function.update_of_ne hne aNew a
          · rfl
        rw [hai, hbi, hni, sub_self]
      rw [Finset.sum_eq_single j (fun i _ hij => hother_zero i hij) (fun h => (h (Finset.mem_univ j)).elim)]
      rw [hnext_j]
      dsimp only [a', b']
      rw [Function.update_self, Function.update_self]
      ring
  refine ⟨⟨?_, ?_⟩, hupd_eq, ?_, ?_⟩
  · unfold hv2D
    exact Finset.sum_pos (fun i _ => mul_pos (hwidth_pos i) (hheight_pos i))
      ⟨⟨0, hk⟩, Finset.mem_univ _⟩
  · unfold hv2D
    have hle_term : ∀ i : Fin k,
        (nextX a r₁ i - a i) * (r₂ - b i) ≤
          (nextX a r₁ i - a i) * (r₂ - b ⟨k - 1, by omega⟩) := by
      intro i
      refine mul_le_mul_of_nonneg_left ?_ (le_of_lt (hwidth_pos i))
      by_cases hi : i = ⟨k - 1, by omega⟩
      · rw [hi]
      · have hlt : i < ⟨k - 1, by omega⟩ := by
          rw [Fin.lt_def]
          dsimp only
          have : i.val ≠ k - 1 := fun h => hi (Fin.ext h)
          omega
        linarith [hb_dec i ⟨k - 1, by omega⟩ hlt]
    calc ∑ i : Fin k, (nextX a r₁ i - a i) * (r₂ - b i)
        ≤ ∑ i : Fin k, (nextX a r₁ i - a i) * (r₂ - b ⟨k - 1, by omega⟩) :=
          Finset.sum_le_sum (fun i _ => hle_term i)
      _ = (∑ i : Fin k, (nextX a r₁ i - a i)) * (r₂ - b ⟨k - 1, by omega⟩) := by
          rw [← Finset.sum_mul]
      _ = (r₁ - a ⟨0, hk⟩) * (r₂ - b ⟨k - 1, by omega⟩) := by
          rw [sum_nextX_sub hk a r₁]
  · intro j aNew bNew ha_le hb_le hstrict
    have hdiff := hupd_eq j aNew bNew
    dsimp only at hdiff
    have hprevB_gt : b j < (if h : 0 < j.val then b ⟨j.val - 1, by omega⟩ else r₂) := by
      split_ifs with hj0
      · exact hb_dec ⟨j.val - 1, by omega⟩ j (by rw [Fin.lt_def]; simp; omega)
      · exact (hbox j).2
    have hnext_gt : aNew < nextX a r₁ j := by
      linarith [hwidth_pos j]
    have ht1 : 0 ≤ (a j - aNew) * ((if h : 0 < j.val then b ⟨j.val - 1, by omega⟩ else r₂) - b j) :=
      mul_nonneg (by linarith) (by linarith)
    have ht2 : 0 ≤ (nextX a r₁ j - aNew) * (b j - bNew) :=
      mul_nonneg (by linarith) (by linarith)
    rcases hstrict with ha_lt | hb_lt
    · have hpos : 0 < (a j - aNew) * ((if h : 0 < j.val then b ⟨j.val - 1, by omega⟩ else r₂) - b j) :=
        mul_pos (by linarith) (by linarith)
      linarith
    · have hpos : 0 < (nextX a r₁ j - aNew) * (b j - bNew) :=
        mul_pos (by linarith) (by linarith)
      linarith
  · intro j aStar bStar _ ha2 hb
    constructor
    · ring
    · exact mul_pos (by linarith) (by linarith)

/-! ## Section 4: Weighted Centroid Optimality & Rigid-Body Superposition RMSD Metric -/

/-- Weighted centroid of a point cloud in a real inner product space. -/
def centroid {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (X : Fin N → E) : E :=
  ∑ i : Fin N, w i • X i

/-- Weighted mean squared coordinate deviation. -/
def rmsdSq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (X Y : Fin N → E) : ℝ :=
  ∑ i : Fin N, w i * ‖X i - Y i‖ ^ 2

/-- Weighted coordinate RMSD. -/
noncomputable def rmsd {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (X Y : Fin N → E) : ℝ :=
  Real.sqrt (rmsdSq w X Y)

/-- Optimal rigid-body superposition RMSD over any subgroup `G` of linear isometries
(e.g., `O(d)` or `SO(d)`). -/
noncomputable def optRmsd {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (G : Subgroup (E ≃ₗᵢ[ℝ] E)) (w : Fin N → ℝ) (X Y : Fin N → E) : ℝ :=
  sInf { r : ℝ | ∃ R ∈ G, r = rmsd w X (fun i => R (Y i)) }

private lemma rmsdSq_nonneg {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (X Y : Fin N → E) :
    0 ≤ rmsdSq w X Y :=
  Finset.sum_nonneg (fun i _ => mul_nonneg (hw i) (sq_nonneg _))

private lemma rmsd_nonneg {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (X Y : Fin N → E) :
    0 ≤ rmsd w X Y :=
  Real.sqrt_nonneg _

private lemma rmsd_triangle_aux {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (X Y Z : Fin N → E) :
    rmsd w X Z ≤ rmsd w X Y + rmsd w Y Z := by
  have hsq_xy : rmsd w X Y ^ 2 = rmsdSq w X Y := Real.sq_sqrt (rmsdSq_nonneg w hw X Y)
  have hsq_yz : rmsd w Y Z ^ 2 = rmsdSq w Y Z := Real.sq_sqrt (rmsdSq_nonneg w hw Y Z)
  have hcs : (∑ i : Fin N, w i * ‖X i - Y i‖ * ‖Y i - Z i‖) ≤ rmsd w X Y * rmsd w Y Z := by
    have h1 : (∑ i : Fin N, (Real.sqrt (w i) * ‖X i - Y i‖) * (Real.sqrt (w i) * ‖Y i - Z i‖)) ^ 2 ≤
        (∑ i : Fin N, (Real.sqrt (w i) * ‖X i - Y i‖) ^ 2) *
        (∑ i : Fin N, (Real.sqrt (w i) * ‖Y i - Z i‖) ^ 2) :=
      Finset.sum_mul_sq_le_sq_mul_sq Finset.univ _ _
    have hsimpL : ∀ i : Fin N,
        (Real.sqrt (w i) * ‖X i - Y i‖) * (Real.sqrt (w i) * ‖Y i - Z i‖) =
        w i * ‖X i - Y i‖ * ‖Y i - Z i‖ := by
      intro i
      have : Real.sqrt (w i) * Real.sqrt (w i) = w i := Real.mul_self_sqrt (hw i)
      calc (Real.sqrt (w i) * ‖X i - Y i‖) * (Real.sqrt (w i) * ‖Y i - Z i‖)
          = (Real.sqrt (w i) * Real.sqrt (w i)) * ‖X i - Y i‖ * ‖Y i - Z i‖ := by ring
        _ = w i * ‖X i - Y i‖ * ‖Y i - Z i‖ := by rw [this]
    have hsimpR1 : ∀ i : Fin N, (Real.sqrt (w i) * ‖X i - Y i‖) ^ 2 = w i * ‖X i - Y i‖ ^ 2 := by
      intro i; rw [mul_pow, Real.sq_sqrt (hw i)]
    have hsimpR2 : ∀ i : Fin N, (Real.sqrt (w i) * ‖Y i - Z i‖) ^ 2 = w i * ‖Y i - Z i‖ ^ 2 := by
      intro i; rw [mul_pow, Real.sq_sqrt (hw i)]
    simp_rw [hsimpL, hsimpR1, hsimpR2] at h1
    have h1' : (∑ i : Fin N, w i * ‖X i - Y i‖ * ‖Y i - Z i‖) ^ 2 ≤
        (rmsd w X Y * rmsd w Y Z) ^ 2 := by
      rw [mul_pow, hsq_xy, hsq_yz]
      exact h1
    have hnn_r : 0 ≤ rmsd w X Y * rmsd w Y Z := mul_nonneg (rmsd_nonneg w X Y) (rmsd_nonneg w Y Z)
    nlinarith [sq_nonneg ((∑ i : Fin N, w i * ‖X i - Y i‖ * ‖Y i - Z i‖) - rmsd w X Y * rmsd w Y Z)]
  have hsq_le : rmsdSq w X Z ≤ (rmsd w X Y + rmsd w Y Z) ^ 2 := by
    have hpt : ∀ i : Fin N,
        w i * ‖X i - Z i‖ ^ 2 ≤
          w i * ‖X i - Y i‖ ^ 2 + 2 * (w i * ‖X i - Y i‖ * ‖Y i - Z i‖) + w i * ‖Y i - Z i‖ ^ 2 := by
      intro i
      have htri : ‖X i - Z i‖ ≤ ‖X i - Y i‖ + ‖Y i - Z i‖ := by
        simpa [sub_add_sub_cancel] using norm_add_le (X i - Y i) (Y i - Z i)
      have hsq : ‖X i - Z i‖ ^ 2 ≤ (‖X i - Y i‖ + ‖Y i - Z i‖) ^ 2 :=
        pow_le_pow_left₀ (norm_nonneg _) htri 2
      have := mul_le_mul_of_nonneg_left hsq (hw i)
      linarith
    calc rmsdSq w X Z
        ≤ ∑ i : Fin N, (w i * ‖X i - Y i‖ ^ 2 + 2 * (w i * ‖X i - Y i‖ * ‖Y i - Z i‖) +
            w i * ‖Y i - Z i‖ ^ 2) := Finset.sum_le_sum (fun i _ => hpt i)
      _ = rmsdSq w X Y + 2 * (∑ i : Fin N, w i * ‖X i - Y i‖ * ‖Y i - Z i‖) + rmsdSq w Y Z := by
          simp only [rmsdSq, Finset.sum_add_distrib, ← Finset.mul_sum]
      _ ≤ rmsd w X Y ^ 2 + 2 * (rmsd w X Y * rmsd w Y Z) + rmsd w Y Z ^ 2 := by
          rw [hsq_xy, hsq_yz]; linarith
      _ = (rmsd w X Y + rmsd w Y Z) ^ 2 := by ring
  calc rmsd w X Z
      = Real.sqrt (rmsdSq w X Z) := rfl
    _ ≤ Real.sqrt ((rmsd w X Y + rmsd w Y Z) ^ 2) := Real.sqrt_le_sqrt hsq_le
    _ = rmsd w X Y + rmsd w Y Z :=
        Real.sqrt_sq (add_nonneg (rmsd_nonneg w X Y) (rmsd_nonneg w Y Z))

private lemma rmsd_isometry_left {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (R : E ≃ₗᵢ[ℝ] E) (X Y : Fin N → E) :
    rmsd w (fun i => R (X i)) (fun i => R (Y i)) = rmsd w X Y := by
  unfold rmsd rmsdSq
  congr 1
  refine Finset.sum_congr rfl (fun i _ => ?_)
  rw [← map_sub, R.norm_map]

/-- Weighted centroid translation identity, coordinate RMSD triangle inequality,
and optimal rigid-body superposition RMSD symmetry and triangle inequality for any isometric
subgroup `G` (including both `O(d)` and `SO(d)`). -/
theorem centroid_and_rmsd_triangle
    {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (G : Subgroup (E ≃ₗᵢ[ℝ] E))
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (hwsum : ∑ i : Fin N, w i = 1)
    (X Y Z : Fin N → E) :
    -- (1) Weighted centroid Pythagorean optimality for every translation t
    (∀ t : E,
      rmsdSq w X (fun i => Y i + t) =
        rmsdSq w (fun i => X i - centroid w X) (fun i => Y i - centroid w Y) +
          ‖t - (centroid w X - centroid w Y)‖ ^ 2) ∧
    -- (2) Weighted coordinate RMSD triangle inequality
    (rmsd w X Z ≤ rmsd w X Y + rmsd w Y Z) ∧
    -- (3) Optimal-superposition RMSD non-negativity, symmetry, and triangle inequality
    (0 ≤ optRmsd G w X Y ∧
      optRmsd G w X Y = optRmsd G w Y X ∧
      optRmsd G w X Z ≤ optRmsd G w X Y + optRmsd G w Y Z) := by
  have hcen_zero : ∑ i : Fin N, w i • ((X i - centroid w X) - (Y i - centroid w Y)) = 0 := by
    simp only [smul_sub, Finset.sum_sub_distrib, ← Finset.sum_smul, hwsum, one_smul]
    unfold centroid
    abel
  refine ⟨?_, rmsd_triangle_aux w hw X Y Z, ?_, ?_, ?_⟩
  · intro t
    set c : E := t - (centroid w X - centroid w Y)
    set u : Fin N → E := fun i => (X i - centroid w X) - (Y i - centroid w Y)
    have hrew : ∀ i : Fin N, X i - (Y i + t) = u i - c := by
      intro i; dsimp only [u, c]; abel
    have hexp : ∀ i : Fin N,
        w i * ‖X i - (Y i + t)‖ ^ 2 =
          w i * ‖u i‖ ^ 2 - 2 * inner ℝ (w i • u i) c + w i * ‖c‖ ^ 2 := by
      intro i
      rw [hrew i, norm_sub_sq_real, real_inner_smul_left]
      ring
    unfold rmsdSq
    simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum,
      ← Finset.sum_mul, ← sum_inner]
    rw [hcen_zero, inner_zero_left, hwsum]
    ring
  · apply Real.sInf_nonneg
    rintro r ⟨R, _, rfl⟩
    exact rmsd_nonneg w X _
  · unfold optRmsd
    congr 1
    ext r
    simp only [Set.mem_ofPred_eq]
    constructor <;> rintro ⟨R, hR, rfl⟩
    · refine ⟨R⁻¹, G.inv_mem hR, ?_⟩
      have h1 := rmsd_isometry_left w R⁻¹ X (fun i => R (Y i))
      have hsimp : (fun i => R⁻¹ (R (Y i))) = Y := by
        funext i; exact R.symm_apply_apply (Y i)
      rw [hsimp] at h1
      rw [← h1]
      unfold rmsd rmsdSq
      congr 1
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [norm_sub_rev]
    · refine ⟨R⁻¹, G.inv_mem hR, ?_⟩
      have h1 := rmsd_isometry_left w R⁻¹ Y (fun i => R (X i))
      have hsimp : (fun i => R⁻¹ (R (X i))) = X := by
        funext i; exact R.symm_apply_apply (X i)
      rw [hsimp] at h1
      rw [← h1]
      unfold rmsd rmsdSq
      congr 1
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [norm_sub_rev]
  · set Sxy := { r : ℝ | ∃ R ∈ G, r = rmsd w X (fun i => R (Y i)) }
    set Syz := { r : ℝ | ∃ R ∈ G, r = rmsd w Y (fun i => R (Z i)) }
    set Sxz := { r : ℝ | ∃ R ∈ G, r = rmsd w X (fun i => R (Z i)) }
    have hSxy_ne : Sxy.Nonempty := ⟨rmsd w X Y, 1, G.one_mem, rfl⟩
    have hSyz_ne : Syz.Nonempty := ⟨rmsd w Y Z, 1, G.one_mem, rfl⟩
    have hSxz_bdd : BddBelow Sxz := ⟨0, by rintro r ⟨R, _, rfl⟩; exact rmsd_nonneg w X _⟩
    have hstep : ∀ R₁ ∈ G, ∀ R₂ ∈ G,
        optRmsd G w X Z ≤ rmsd w X (fun i => R₁ (Y i)) + rmsd w Y (fun i => R₂ (Z i)) := by
      intro R₁ hR₁ R₂ hR₂
      have hmem : rmsd w X (fun i => (R₁ * R₂) (Z i)) ∈ Sxz := ⟨R₁ * R₂, G.mul_mem hR₁ hR₂, rfl⟩
      have hinf : optRmsd G w X Z ≤ rmsd w X (fun i => (R₁ * R₂) (Z i)) := csInf_le hSxz_bdd hmem
      have htri := rmsd_triangle_aux w hw X (fun i => R₁ (Y i)) (fun i => R₁ (R₂ (Z i)))
      have hiso := rmsd_isometry_left w R₁ Y (fun i => R₂ (Z i))
      have hmul : (fun i => (R₁ * R₂) (Z i)) = (fun i => R₁ (R₂ (Z i))) := rfl
      rw [hmul] at hinf
      linarith
    have hstep1 : ∀ R₁ ∈ G, optRmsd G w X Z - rmsd w X (fun i => R₁ (Y i)) ≤ optRmsd G w Y Z := by
      intro R₁ hR₁
      refine le_csInf hSyz_ne ?_
      rintro r ⟨R₂, hR₂, rfl⟩
      linarith [hstep R₁ hR₁ R₂ hR₂]
    have hstep2 : optRmsd G w X Z - optRmsd G w Y Z ≤ optRmsd G w X Y := by
      refine le_csInf hSxy_ne ?_
      rintro r ⟨R₁, hR₁, rfl⟩
      linarith [hstep1 R₁ hR₁]
    linarith

/-! ## Section 5: √2 dRMSD-vs-RMSD ceiling, finite-N scaling, 3D chiral example -/

/-- Weighted all-pairs distance-matrix mean squared deviation `dRMSD²`. -/
def drmsdSq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (X Y : Fin N → E) : ℝ :=
  ∑ i : Fin N, ∑ j : Fin N, w i * w j * (‖X i - X j‖ - ‖Y i - Y j‖) ^ 2

/-- Weighted all-pairs distance-matrix RMSD `dRMSD`. -/
noncomputable def drmsd {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (X Y : Fin N → E) : ℝ :=
  Real.sqrt (drmsdSq w X Y)

/-- Uniform weights `1 / N` on `Fin N`. -/
noncomputable def unifW (N : ℕ) : Fin N → ℝ := fun _ => (N : ℝ)⁻¹

/-- Off-diagonal uniform `dRMSD² = (1/(N(N-1))) ∑_{i,j} (‖X_i - X_j‖ - ‖Y_i - Y_j‖)²`
(diagonal terms vanish identically). -/
noncomputable def drmsdOffdiagSq {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (X Y : Fin N → E) : ℝ :=
  ((N : ℝ) * ((N : ℝ) - 1))⁻¹ * ∑ i : Fin N, ∑ j : Fin N, (‖X i - X j‖ - ‖Y i - Y j‖) ^ 2

/-- Centered regular tetrahedron in `ℝ³` of scale `r`. -/
def regTet (r : ℝ) : Fin 4 → (Fin 3 → ℝ)
  | 0 => ![r, r, r]
  | 1 => ![r, -r, -r]
  | 2 => ![-r, r, -r]
  | 3 => ![-r, -r, r]

/-- Elementary algebraic trace barrier for every proper 3D rotation `R ∈ SO(3)`:
`(R₁₁ + R₂₂)² + (R₁₂ - R₂₁)² = (1 + R₀₀)²` and hence `-1 ≤ tr(R)`. -/
private lemma so3_trace_ge_neg_one (R : Matrix (Fin 3) (Fin 3) ℝ)
    (horth : Rᵀ * R = 1) (hdet : R.det = 1) :
    (R 1 1 + R 2 2) ^ 2 + (R 1 2 - R 2 1) ^ 2 = (1 + R 0 0) ^ 2 ∧
    -1 ≤ R 0 0 + R 1 1 + R 2 2 := by
  have horthR : R * Rᵀ = 1 := mul_eq_one_comm.mp horth
  have hadj : R.adjugate = Rᵀ := by
    have h1 : R.adjugate * R = 1 := by
      simpa [hdet] using Matrix.adjugate_mul R
    calc R.adjugate = R.adjugate * (R * Rᵀ) := by rw [horthR, Matrix.mul_one]
      _ = (R.adjugate * R) * Rᵀ := by rw [Matrix.mul_assoc]
      _ = Rᵀ := by rw [h1, Matrix.one_mul]
  have hcol0 : R 0 0 ^ 2 + R 1 0 ^ 2 + R 2 0 ^ 2 = 1 := by
    have h := congrFun (congrFun horth 0) 0
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq, Fin.sum_univ_three] at h
    linarith
  have hrow1 : R 1 0 ^ 2 + R 1 1 ^ 2 + R 1 2 ^ 2 = 1 := by
    have h := congrFun (congrFun horthR 1) 1
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq, Fin.sum_univ_three] at h
    linarith
  have hrow2 : R 2 0 ^ 2 + R 2 1 ^ 2 + R 2 2 ^ 2 = 1 := by
    have h := congrFun (congrFun horthR 2) 2
    simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq, Fin.sum_univ_three] at h
    linarith
  have hcof00 : R 0 0 = R 1 1 * R 2 2 - R 1 2 * R 2 1 := by
    have h := congrFun (congrFun hadj 0) 0
    simp only [Matrix.transpose_apply, Matrix.adjugate_apply, Matrix.updateRow_apply,
      Matrix.det_fin_three, Pi.single_apply] at h
    simpa [Fin.isValue] using h.symm
  have hid : (R 1 1 + R 2 2) ^ 2 + (R 1 2 - R 2 1) ^ 2 = (1 + R 0 0) ^ 2 := by
    nlinarith
  refine ⟨hid, ?_⟩
  have hr0_le : R 0 0 ^ 2 ≤ 1 := by nlinarith [sq_nonneg (R 1 0), sq_nonneg (R 2 0)]
  have h1r0_nn : 0 ≤ 1 + R 0 0 := by nlinarith
  have hsq : (R 1 1 + R 2 2) ^ 2 ≤ (1 + R 0 0) ^ 2 := by nlinarith [sq_nonneg (R 1 2 - R 2 1)]
  nlinarith

private lemma pairwise_disp_var_id {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (hwsum : ∑ i : Fin N, w i = 1) (X Y : Fin N → E) :
    ∑ i : Fin N, ∑ j : Fin N, w i * w j * ‖(X i - Y i) - (X j - Y j)‖ ^ 2 =
      2 * rmsdSq w X Y - 2 * ‖centroid w X - centroid w Y‖ ^ 2 := by
  set δ : Fin N → E := fun i => X i - Y i
  have hcen_sub : centroid w X - centroid w Y = ∑ i : Fin N, w i • δ i := by
    simp only [centroid, δ, smul_sub, Finset.sum_sub_distrib]
  have hexp : ∀ i j : Fin N,
      w i * w j * ‖δ i - δ j‖ ^ 2 =
        (w i * ‖δ i‖ ^ 2) * w j - 2 * inner ℝ (w i • δ i) (w j • δ j) +
          w i * (w j * ‖δ j‖ ^ 2) := by
    intro i j
    rw [norm_sub_sq_real, real_inner_smul_left, real_inner_smul_right]
    ring
  change ∑ i : Fin N, ∑ j : Fin N, w i * w j * ‖δ i - δ j‖ ^ 2 = _
  simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib]
  have hterm1 : ∑ i : Fin N, ∑ j : Fin N, (w i * ‖δ i‖ ^ 2) * w j = rmsdSq w X Y := by
    simp_rw [← Finset.mul_sum, hwsum, mul_one]; rfl
  have hterm3 : ∑ i : Fin N, ∑ j : Fin N, w i * (w j * ‖δ j‖ ^ 2) = rmsdSq w X Y := by
    simp_rw [← Finset.mul_sum, ← Finset.sum_mul, hwsum, one_mul]; rfl
  have hterm2 : ∑ i : Fin N, ∑ j : Fin N, 2 * inner ℝ (w i • δ i) (w j • δ j) =
      2 * ‖centroid w X - centroid w Y‖ ^ 2 := by
    simp_rw [← Finset.mul_sum, ← inner_sum, ← sum_inner, ← hcen_sub, real_inner_self_eq_norm_sq]
  rw [hterm1, hterm2, hterm3]
  ring

private lemma drmsdSq_le_pairwise_disp {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
    (w : Fin N → ℝ) (hw : ∀ i, 0 ≤ w i) (X Y : Fin N → E) :
    drmsdSq w X Y ≤ ∑ i : Fin N, ∑ j : Fin N, w i * w j * ‖(X i - Y i) - (X j - Y j)‖ ^ 2 := by
  unfold drmsdSq
  refine Finset.sum_le_sum (fun i _ => Finset.sum_le_sum (fun j _ => ?_))
  refine mul_le_mul_of_nonneg_left ?_ (mul_nonneg (hw i) (hw j))
  have hrev : |‖X i - X j‖ - ‖Y i - Y j‖| ≤ ‖(X i - Y i) - (X j - Y j)‖ := by
    have heq : (X i - X j) - (Y i - Y j) = (X i - Y i) - (X j - Y j) := by abel
    rw [← heq]
    exact abs_norm_sub_norm_le (X i - X j) (Y i - Y j)
  have hsq := pow_le_pow_left₀ (abs_nonneg _) hrev 2
  simpa [sq_abs] using hsq

/-- `√2` dRMSD-vs-RMSD ceiling with the pair-deviation variance identity, the off-diagonal
finite-`N` constant `2N/(N-1)`, equality on an explicit witness for every even `N = 2k`, and the
regular-tetrahedron chirality example (`dRMSD = 0`, `SO(3)` superposition RMSD `≥ 2r`, attained). -/
theorem drmsd_sqrt2_and_chiral_gap :
    -- (1) √2 bound with the translation-defect identity in ANY real inner product space
    (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}
      (G : Subgroup (E ≃ₗᵢ[ℝ] E))
      (w : Fin N → ℝ), (∀ i, 0 ≤ w i) → (∑ i : Fin N, w i = 1) →
      ∀ (X Y : Fin N → E),
      let Xc : Fin N → E := fun i => X i - centroid w X
      let Yc : Fin N → E := fun i => Y i - centroid w Y
      (∑ i : Fin N, ∑ j : Fin N, w i * w j * ‖(X i - Y i) - (X j - Y j)‖ ^ 2 =
        2 * rmsdSq w X Y - 2 * ‖centroid w X - centroid w Y‖ ^ 2) ∧
      drmsdSq w X Y ≤ 2 * rmsdSq w X Y - 2 * ‖centroid w X - centroid w Y‖ ^ 2 ∧
      drmsd w X Y ≤ Real.sqrt 2 * optRmsd G w Xc Yc ∧
      drmsd w X Y ≤ Real.sqrt 2 * rmsd w X Y) ∧
    -- (2) Finite-N off-diagonal scaling √(2N/(N-1)) for all N ≥ 2
    (∀ {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] {N : ℕ}, 2 ≤ N →
      ∀ (X Y : Fin N → E),
      drmsdOffdiagSq X Y ≤
        (2 * (N : ℝ) / ((N : ℝ) - 1)) *
          rmsdSq (unifW N) (fun i => X i - centroid (unifW N) X)
            (fun i => Y i - centroid (unifW N) Y)) ∧
    -- (3) Equality of √2 (all-pairs) and √(2N/(N-1)) (off-diagonal) for EVERY even N = 2k
    (∀ k : ℕ, 0 < k →
      let N := 2 * k
      let X : Fin N → ℝ := fun i => if i.val < k then 0 else 2
      let Y : Fin N → ℝ := fun _ => 1
      rmsdSq (unifW N) X Y = 1 ∧
      drmsdSq (unifW N) X Y = 2 * rmsdSq (unifW N) X Y ∧
      drmsdOffdiagSq X Y = (2 * (N : ℝ) / ((N : ℝ) - 1)) * rmsdSq (unifW N) X Y) ∧
    -- (4) 3D chiral example on the regular tetrahedron: dRMSD = 0, SO(3)-RMSD = 2r
    (∀ r : ℝ, 0 < r →
      (∀ i j : Fin 4,
        ∑ c : Fin 3, (regTet r i c - regTet r j c) ^ 2 =
        ∑ c : Fin 3, (-(regTet r i c) - -(regTet r j c)) ^ 2) ∧
      (∀ (R : Matrix (Fin 3) (Fin 3) ℝ) (t : Fin 3 → ℝ),
        Rᵀ * R = 1 → R.det = 1 →
        4 * r ^ 2 ≤
          (1 / 4 : ℝ) * ∑ i : Fin 4, ∑ c : Fin 3,
            (regTet r i c - ((R *ᵥ (fun d => -(regTet r i d))) c + t c)) ^ 2) ∧
      (let R0 : Matrix (Fin 3) (Fin 3) ℝ := Matrix.diagonal ![1, -1, -1];
        R0ᵀ * R0 = 1 ∧ R0.det = 1 ∧
        (1 / 4 : ℝ) * ∑ i : Fin 4, ∑ c : Fin 3,
          (regTet r i c - ((R0 *ᵥ (fun d => -(regTet r i d))) c + (0 : Fin 3 → ℝ) c)) ^ 2 =
          4 * r ^ 2)) := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro E _ _ N G w hw hwsum X Y
    dsimp only
    set Xc : Fin N → E := fun i => X i - centroid w X
    set Yc : Fin N → E := fun i => Y i - centroid w Y
    have hvid := pairwise_disp_var_id w hwsum X Y
    have hle1 : drmsdSq w X Y ≤ 2 * rmsdSq w X Y - 2 * ‖centroid w X - centroid w Y‖ ^ 2 := by
      rw [← hvid]; exact drmsdSq_le_pairwise_disp w hw X Y
    have hdrmsd_le_rmsd : ∀ (A B : Fin N → E), drmsd w A B ≤ Real.sqrt 2 * rmsd w A B := by
      intro A B
      have hsq : drmsdSq w A B ≤ 2 * rmsdSq w A B := by
        have hv := pairwise_disp_var_id w hwsum A B
        have hl := drmsdSq_le_pairwise_disp w hw A B
        have hnn : 0 ≤ ‖centroid w A - centroid w B‖ ^ 2 := sq_nonneg _
        linarith
      calc drmsd w A B = Real.sqrt (drmsdSq w A B) := rfl
        _ ≤ Real.sqrt (2 * rmsdSq w A B) := Real.sqrt_le_sqrt hsq
        _ = Real.sqrt 2 * rmsd w A B := Real.sqrt_mul (by norm_num) _
    have hdrmsd_inv : ∀ (R : E ≃ₗᵢ[ℝ] E), drmsd w X Y = drmsd w Xc (fun i => R (Yc i)) := by
      intro R
      unfold drmsd drmsdSq
      congr 1
      refine Finset.sum_congr rfl (fun i _ => Finset.sum_congr rfl (fun j _ => ?_))
      have hx : Xc i - Xc j = X i - X j := by dsimp only [Xc]; abel
      have hy : R (Yc i) - R (Yc j) = R (Y i - Y j) := by
        rw [← map_sub]; congr 1; dsimp only [Yc]; abel
      rw [hx, hy, R.norm_map]
    have hopt_bound : drmsd w X Y ≤ Real.sqrt 2 * optRmsd G w Xc Yc := by
      have hs2_pos : 0 < Real.sqrt 2 := Real.sqrt_pos.mpr (by norm_num)
      have hne : { r : ℝ | ∃ R ∈ G, r = rmsd w Xc (fun i => R (Yc i)) }.Nonempty :=
        ⟨rmsd w Xc Yc, 1, G.one_mem, rfl⟩
      have hle_div : drmsd w X Y / Real.sqrt 2 ≤ optRmsd G w Xc Yc := by
        refine le_csInf hne ?_
        rintro r ⟨R, _, rfl⟩
        rw [div_le_iff₀ hs2_pos]
        have h := hdrmsd_le_rmsd Xc (fun i => R (Yc i))
        rw [← hdrmsd_inv R] at h
        linarith
      linarith [(div_le_iff₀ hs2_pos).mp hle_div]
    exact ⟨hvid, hle1, hopt_bound, hdrmsd_le_rmsd X Y⟩
  · intro E _ _ N hN X Y
    have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
    have hN1_pos : (0 : ℝ) < (N : ℝ) - 1 := by
      have : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast hN
      linarith
    have hw : ∀ i : Fin N, 0 ≤ unifW N i := fun _ => inv_nonneg.mpr (le_of_lt hN_pos)
    have hwsum : ∑ i : Fin N, unifW N i = 1 := by
      simp [unifW, Finset.sum_const, nsmul_eq_mul, mul_inv_cancel₀ (ne_of_gt hN_pos)]
    have hcen_eq :
        rmsdSq (unifW N) X Y - ‖centroid (unifW N) X - centroid (unifW N) Y‖ ^ 2 =
          rmsdSq (unifW N) (fun i => X i - centroid (unifW N) X)
            (fun i => Y i - centroid (unifW N) Y) := by
      have hpy := (centroid_and_rmsd_triangle (⊤ : Subgroup (E ≃ₗᵢ[ℝ] E)) (unifW N) hw hwsum X Y Y).1 0
      simp only [add_zero, zero_sub, norm_neg] at hpy
      linarith
    have hall : drmsdSq (unifW N) X Y ≤
        2 * rmsdSq (unifW N) (fun i => X i - centroid (unifW N) X)
              (fun i => Y i - centroid (unifW N) Y) := by
      have hv := pairwise_disp_var_id (unifW N) hwsum X Y
      have hl := drmsdSq_le_pairwise_disp (unifW N) hw X Y
      linarith
    have hscale : drmsdOffdiagSq X Y = ((N : ℝ) / ((N : ℝ) - 1)) * drmsdSq (unifW N) X Y := by
      unfold drmsdOffdiagSq drmsdSq unifW
      simp_rw [← Finset.mul_sum]
      field_simp [ne_of_gt hN_pos, ne_of_gt hN1_pos]
    rw [hscale]
    have hfac_nn : 0 ≤ (N : ℝ) / ((N : ℝ) - 1) := div_nonneg (le_of_lt hN_pos) (le_of_lt hN1_pos)
    calc ((N : ℝ) / ((N : ℝ) - 1)) * drmsdSq (unifW N) X Y
        ≤ ((N : ℝ) / ((N : ℝ) - 1)) *
            (2 * rmsdSq (unifW N) (fun i => X i - centroid (unifW N) X)
              (fun i => Y i - centroid (unifW N) Y)) :=
          mul_le_mul_of_nonneg_left hall hfac_nn
      _ = (2 * (N : ℝ) / ((N : ℝ) - 1)) *
            rmsdSq (unifW N) (fun i => X i - centroid (unifW N) X)
              (fun i => Y i - centroid (unifW N) Y) := by ring
  · intro k hk
    dsimp only
    set N := 2 * k
    have hN_pos : (0 : ℝ) < (N : ℝ) := Nat.cast_pos.mpr (by omega)
    have hN1_pos : (0 : ℝ) < (N : ℝ) - 1 := by
      have : (2 : ℝ) ≤ (N : ℝ) := by exact_mod_cast (show 2 ≤ N by omega)
      linarith
    set X : Fin N → ℝ := fun i => if i.val < k then 0 else 2
    set Y : Fin N → ℝ := fun _ => 1
    have hrmsd1 : rmsdSq (unifW N) X Y = 1 := by
      unfold rmsdSq unifW
      have hterm : ∀ i : Fin N, ((N : ℝ)⁻¹) * ‖X i - Y i‖ ^ 2 = (N : ℝ)⁻¹ := by
        intro i
        dsimp only [X, Y]
        split_ifs <;> norm_num
      simp_rw [hterm, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
        mul_inv_cancel₀ (ne_of_gt hN_pos)]
    have hcard_lt : (Finset.univ.filter (fun i : Fin N => i.val < k)).card = k := by
      have hbij : (Finset.univ.filter (fun i : Fin N => i.val < k)).card =
          (Finset.univ : Finset (Fin k)).card := by
        refine Finset.card_bij (fun i hi => ⟨i.val, (Finset.mem_filter.mp hi).2⟩)
          (fun _ _ => Finset.mem_univ _)
          (fun a _ b _ h => Fin.ext (by simpa using congrArg Fin.val h))
          (fun j _ => ⟨⟨j.val, by omega⟩, Finset.mem_filter.mpr ⟨Finset.mem_univ _, j.isLt⟩, rfl⟩)
      simpa using hbij
    have hcard_ge : (Finset.univ.filter (fun i : Fin N => k ≤ i.val)).card = k := by
      have hadd := Finset.card_filter_add_card_filter_not (s := (Finset.univ : Finset (Fin N)))
        (p := fun i : Fin N => i.val < k)
      simp only [Finset.card_univ, Fintype.card_fin, hcard_lt, not_lt] at hadd
      omega
    have hsum_raw : ∑ i : Fin N, ∑ j : Fin N, (‖X i - X j‖ - ‖Y i - Y j‖) ^ 2 = 8 * (k : ℝ) ^ 2 := by
      have hinner : ∀ i : Fin N,
          ∑ j : Fin N, (‖X i - X j‖ - ‖Y i - Y j‖) ^ 2 = 4 * (k : ℝ) := by
        intro i
        by_cases hi : i.val < k
        · have hterm : ∀ j : Fin N,
              (‖X i - X j‖ - ‖Y i - Y j‖) ^ 2 = if ¬j.val < k then 4 else 0 := by
            intro j
            dsimp only [X, Y]
            by_cases hj : j.val < k <;> (simp [hi, hj]; try norm_num)
          simp_rw [hterm]
          simp [Finset.sum_ite, hcard_ge]
          ring
        · have hterm : ∀ j : Fin N,
              (‖X i - X j‖ - ‖Y i - Y j‖) ^ 2 = if j.val < k then 4 else 0 := by
            intro j
            dsimp only [X, Y]
            by_cases hj : j.val < k <;> (simp [hi, hj]; try norm_num)
          simp_rw [hterm]
          simp [Finset.sum_ite, hcard_lt]
          ring
      simp_rw [hinner, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hNcast : (N : ℝ) = 2 * (k : ℝ) := by simp [N]
      rw [hNcast]
      ring
    have hdrmsd2 : drmsdSq (unifW N) X Y = 2 := by
      unfold drmsdSq unifW
      simp_rw [← Finset.mul_sum, hsum_raw]
      have hNcast : (N : ℝ) = 2 * (k : ℝ) := by simp [N]
      have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      rw [hNcast]
      field_simp [hk_ne]
      ring
    have hoff : drmsdOffdiagSq X Y = 2 * (N : ℝ) / ((N : ℝ) - 1) := by
      unfold drmsdOffdiagSq
      rw [hsum_raw]
      have hNcast : (N : ℝ) = 2 * (k : ℝ) := by simp [N]
      have hk_ne : (k : ℝ) ≠ 0 := Nat.cast_ne_zero.mpr (by omega)
      rw [hNcast]
      field_simp [hk_ne, ne_of_gt (by rw [← hNcast]; exact hN1_pos : (0 : ℝ) < 2 * (k : ℝ) - 1)]
      ring
    rw [hrmsd1, hdrmsd2, hoff]
    exact ⟨rfl, by ring, by ring⟩
  · intro r hr
    refine ⟨?_, ?_, ?_⟩
    · intro i j
      refine Finset.sum_congr rfl (fun c _ => ?_)
      ring
    · intro R t horth hdet
      have htr := (so3_trace_ge_neg_one R horth hdet).2
      have hcol : ∀ c : Fin 3,
          (R 0 c) ^ 2 + (R 1 c) ^ 2 + (R 2 c) ^ 2 = 1 := by
        intro c
        have h := congrFun (congrFun horth c) c
        simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_eq, Fin.sum_univ_three] at h
        linarith
      have hcol01 : R 0 0 * R 0 1 + R 1 0 * R 1 1 + R 2 0 * R 2 1 = 0 := by
        have h := congrFun (congrFun horth 0) 1
        simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_ne (by decide : (0 : Fin 3) ≠ 1),
          Fin.sum_univ_three] at h
        linarith
      have hcol02 : R 0 0 * R 0 2 + R 1 0 * R 1 2 + R 2 0 * R 2 2 = 0 := by
        have h := congrFun (congrFun horth 0) 2
        simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_ne (by decide : (0 : Fin 3) ≠ 2),
          Fin.sum_univ_three] at h
        linarith
      have hcol12 : R 0 1 * R 0 2 + R 1 1 * R 1 2 + R 2 1 * R 2 2 = 0 := by
        have h := congrFun (congrFun horth 1) 2
        simp only [Matrix.mul_apply, Matrix.transpose_apply, Matrix.one_apply_ne (by decide : (1 : Fin 3) ≠ 2),
          Fin.sum_univ_three] at h
        linarith
      have hexact :
          (1 / 4 : ℝ) * ∑ i : Fin 4, ∑ c : Fin 3,
            (regTet r i c - ((R *ᵥ (fun d => -(regTet r i d))) c + t c)) ^ 2 =
          (6 + 2 * (R 0 0 + R 1 1 + R 2 2)) * r ^ 2 + (t 0 ^ 2 + t 1 ^ 2 + t 2 ^ 2) := by
        simp only [Fin.sum_univ_four, Fin.sum_univ_three, regTet, Matrix.mulVec, dotProduct,
          Matrix.cons_val_zero, Matrix.cons_val_one, Matrix.cons_val_two, Matrix.head_cons,
          Matrix.tail_cons]
        have hc0 := hcol 0
        have hc1 := hcol 1
        have hc2 := hcol 2
        linear_combination
          r ^ 2 * hc0 + r ^ 2 * hc1 + r ^ 2 * hc2
      rw [hexact]
      have ht_nn : 0 ≤ t 0 ^ 2 + t 1 ^ 2 + t 2 ^ 2 := by positivity
      nlinarith [sq_nonneg r]
    · dsimp only
      set R0 : Matrix (Fin 3) (Fin 3) ℝ := Matrix.diagonal ![1, -1, -1]
      refine ⟨?_, ?_, ?_⟩
      · ext i j
        fin_cases i <;> fin_cases j <;>
          simp [R0, Matrix.mul_apply, Fin.sum_univ_three]
      · simp [R0, Matrix.det_diagonal, Fin.prod_univ_three]
      · simp [R0, Fin.sum_univ_four, Fin.sum_univ_three, regTet, Matrix.mulVec, dotProduct]
        ring

end Formal.Geometry.ParetoRMSD
