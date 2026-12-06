import Mathlib

/-!
# Discrete Backbone Kinematics, Loop-Closure Rigidity, and Fenchel Curvature

Formalizes necessary reachability bounds (with attained endpoints) for fixed-bond-length chains,
two-link cosine loop closure, three-bond fixed-angle dihedral span, the discrete
Fenchel total-turning-angle theorem (`∑ θ_i ≥ 2π`) in any real inner-product space,
and the chord displacement bound for a planar rotation (dihedral lever arm). Classical results.
-/

open scoped BigOperators
open Finset

namespace Formal.Geometry.BackboneKin

/-- **Theorem 1 (Necessary reachability bounds for a fixed-bond-length chain).**
For any finite `n`-link chain of step vectors `v : Fin n → E` with fixed bond lengths
`b i = ‖v i‖`, the end-to-end span `R = ‖∑ i, v i‖` satisfies both the outer triangle
ceiling `R ≤ ∑ i, b i` and the inner reverse-triangle obstruction
`2 * b k - ∑ i, b i ≤ R` for every link `k`. In particular, a closed loop (`R = 0`)
is geometrically impossible whenever some single link exceeds half the perimeter. -/
theorem chain_reachability_bounds {E : Type*} [SeminormedAddCommGroup E]
    {n : ℕ} (v : Fin n → E) :
    ‖∑ i : Fin n, v i‖ ≤ ∑ i : Fin n, ‖v i‖ ∧
      ∀ k : Fin n, 2 * ‖v k‖ - ∑ i : Fin n, ‖v i‖ ≤ ‖∑ i : Fin n, v i‖ := by
  constructor
  · exact norm_sum_le Finset.univ v
  · intro k
    have hsplit : v k = (∑ i : Fin n, v i) - ∑ i ∈ Finset.univ.erase k, v i := by
      have h := Finset.add_sum_erase Finset.univ v (Finset.mem_univ k)
      exact eq_sub_of_add_eq h
    have htri : ‖v k‖ ≤ ‖∑ i : Fin n, v i‖ + ‖∑ i ∈ Finset.univ.erase k, v i‖ := by
      calc
        ‖v k‖ = ‖(∑ i : Fin n, v i) - ∑ i ∈ Finset.univ.erase k, v i‖ := by rw [hsplit]
        _ ≤ ‖∑ i : Fin n, v i‖ + ‖∑ i ∈ Finset.univ.erase k, v i‖ := norm_sub_le _ _
    have herase : ‖∑ i ∈ Finset.univ.erase k, v i‖ ≤ ∑ i ∈ Finset.univ.erase k, ‖v i‖ :=
      norm_sum_le _ _
    have hsum : ‖v k‖ + ∑ i ∈ Finset.univ.erase k, ‖v i‖ = ∑ i : Fin n, ‖v i‖ :=
      Finset.add_sum_erase Finset.univ (fun i => ‖v i‖) (Finset.mem_univ k)
    linarith


/-- **Both endpoints of the reachability bounds are attained (collinear configurations).**
In a real inner-product space containing a unit vector `e`, for any lengths `b i ≥ 0` there is a
chain with `‖v i‖ = b i` and `‖∑ v i‖ = ∑ b i`; and if `b k ≥ ∑_{i ≠ k} b i`, a chain with
`‖v i‖ = b i` and `‖∑ v i‖ = 2 b k - ∑ b i`. So the upper bound is always attained, and the lower
bound `2 b k - ∑ b i` is attained exactly in the situation `b k ≥ ∑_{i ≠ k} b i` (when no bond
dominates, that lower bound is negative and the true minimum, `0`, is NOT formalized).
Intermediate values are NOT
formalized here (for the two-link chain see `two_link_cosine_closure`). -/
theorem chain_reachability_endpoints {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (e : E) (he : ‖e‖ = 1) {n : ℕ} (b : Fin n → ℝ) (hb : ∀ i, 0 ≤ b i) :
    (∃ v : Fin n → E, (∀ i, ‖v i‖ = b i) ∧ ‖∑ i : Fin n, v i‖ = ∑ i : Fin n, b i) ∧
    (∀ k : Fin n, ∑ i ∈ Finset.univ.erase k, b i ≤ b k →
      ∃ v : Fin n → E, (∀ i, ‖v i‖ = b i) ∧
        ‖∑ i : Fin n, v i‖ = 2 * b k - ∑ i : Fin n, b i) := by
  constructor
  · refine ⟨fun i => b i • e, fun i => ?_, ?_⟩
    · rw [norm_smul, he, mul_one, Real.norm_eq_abs, abs_of_nonneg (hb i)]
    · rw [← Finset.sum_smul, norm_smul, he, mul_one, Real.norm_eq_abs,
        abs_of_nonneg (Finset.sum_nonneg fun i _ => hb i)]
  · intro k hk
    let c : Fin n → ℝ := fun i => if i = k then b k else -b i
    refine ⟨fun i => c i • e, fun i => ?_, ?_⟩
    · by_cases h : i = k
      · subst h
        simp only [c, ite_true]
        rw [norm_smul, he, mul_one, Real.norm_eq_abs, abs_of_nonneg (hb i)]
      · simp only [c, h, ite_false]
        rw [norm_smul, he, mul_one, Real.norm_eq_abs, abs_neg, abs_of_nonneg (hb i)]
    · have hsplitc : ∑ i : Fin n, c i = b k - ∑ i ∈ Finset.univ.erase k, b i := by
        rw [← Finset.add_sum_erase Finset.univ c (Finset.mem_univ k)]
        have h1 : c k = b k := by simp [c]
        have h2 : ∑ i ∈ Finset.univ.erase k, c i = -∑ i ∈ Finset.univ.erase k, b i := by
          rw [← Finset.sum_neg_distrib]
          refine Finset.sum_congr rfl fun i hi => ?_
          have : i ≠ k := (Finset.mem_erase.mp hi).1
          simp [c, this]
        rw [h1, h2]; ring
      have hsum : b k + ∑ i ∈ Finset.univ.erase k, b i = ∑ i : Fin n, b i :=
        Finset.add_sum_erase Finset.univ b (Finset.mem_univ k)
      rw [← Finset.sum_smul, norm_smul, he, mul_one, Real.norm_eq_abs, hsplitc,
        abs_of_nonneg (by linarith)]
      linarith

/-- **Theorem 2 (Two-link cosine loop-closure criterion; law of cosines).**
Given fixed bond lengths `b₁, b₂ > 0` and target end-to-end distance `R ≥ 0`, there exists
an interior bond angle `θ ∈ [0, π]` realizing the triangle law `R² = b₁² + b₂² - 2 b₁ b₂ cos θ`
if and only if `|b₁ - b₂| ≤ R ≤ b₁ + b₂`. -/
theorem two_link_cosine_closure {b₁ b₂ R : ℝ} (hb₁ : 0 < b₁) (hb₂ : 0 < b₂) (hR : 0 ≤ R) :
    (∃ θ : ℝ, 0 ≤ θ ∧ θ ≤ Real.pi ∧ R ^ 2 = b₁ ^ 2 + b₂ ^ 2 - 2 * b₁ * b₂ * Real.cos θ) ↔
      (|b₁ - b₂| ≤ R ∧ R ≤ b₁ + b₂) := by
  have h2b : 0 < 2 * b₁ * b₂ := by positivity
  constructor
  · rintro ⟨θ, _, _, hlaw⟩
    have hcos_lo : -1 ≤ Real.cos θ := Real.neg_one_le_cos θ
    have hcos_hi : Real.cos θ ≤ 1 := Real.cos_le_one θ
    have h1 : (b₁ - b₂) ^ 2 ≤ R ^ 2 := by nlinarith
    have h2 : R ^ 2 ≤ (b₁ + b₂) ^ 2 := by nlinarith
    have habs : |b₁ - b₂| ≤ R := by
      have : |b₁ - b₂| ^ 2 ≤ R ^ 2 := by rw [sq_abs]; exact h1
      nlinarith [abs_nonneg (b₁ - b₂)]
    have hsum : R ≤ b₁ + b₂ := by nlinarith
    exact ⟨habs, hsum⟩
  · rintro ⟨hlo, hhi⟩
    let c : ℝ := (b₁ ^ 2 + b₂ ^ 2 - R ^ 2) / (2 * b₁ * b₂)
    have hsq_lo : (b₁ - b₂) ^ 2 ≤ R ^ 2 := by
      have : |b₁ - b₂| ^ 2 ≤ R ^ 2 := sq_le_sq' (by linarith [abs_nonneg (b₁ - b₂)]) hlo
      rwa [sq_abs] at this
    have hsq_hi : R ^ 2 ≤ (b₁ + b₂) ^ 2 :=
      sq_le_sq' (by linarith) hhi
    have hc_lo : -1 ≤ c := by
      dsimp [c]
      rw [le_div_iff₀ h2b]
      nlinarith
    have hc_hi : c ≤ 1 := by
      dsimp [c]
      rw [div_le_iff₀ h2b]
      nlinarith
    refine ⟨Real.arccos c, Real.arccos_nonneg c, Real.arccos_le_pi c, ?_⟩
    rw [Real.cos_arccos hc_lo hc_hi]
    dsimp [c]
    field_simp [ne_of_gt h2b]
    ring

/-- End-to-end squared distance of a 3-bond fixed-length, fixed-angle chain as a function
of the central dihedral torsion angle `φ`. Here `b₁, b₂, b₃` are bond lengths,
`θ₁, θ₂` are the supplementary turning angles (`α₁ = π - θ₁`, `α₂ = π - θ₂`), so the
bond vectors in the central-bond frame are:
`v₁ = (-b₁ sin θ₁, 0, b₁ cos θ₁)`, `v₂ = (0, 0, b₂)`,
`v₃ = (b₃ sin θ₂ cos φ, b₃ sin θ₂ sin φ, b₃ cos θ₂)`. -/
noncomputable def threeBondSqDist (b₁ b₂ b₃ θ₁ θ₂ φ : ℝ) : ℝ :=
  (b₃ * Real.sin θ₂ * Real.cos φ - b₁ * Real.sin θ₁) ^ 2 +
    (b₃ * Real.sin θ₂ * Real.sin φ) ^ 2 +
    (b₁ * Real.cos θ₁ + b₂ + b₃ * Real.cos θ₂) ^ 2

/-- **Theorem 3 (Three-bond fixed-angle chain: end-to-end distance as a function of the dihedral).**
For fixed bond lengths `b₁, b₂, b₃ ≥ 0` and turning angles `θ₁, θ₂ ∈ [0, π]`, the squared
end-to-end distance `R²(φ)` satisfies the exact cosine law `R²(φ) = A - B cos φ` with
`B = 2 b₁ b₃ sin θ₁ sin θ₂ ≥ 0`, and attains its exact cis (`φ = 0`) minimum and
trans (`φ = π`) maximum: `R²(0) ≤ R²(φ) ≤ R²(π)` for all `φ ∈ ℝ`. -/
theorem fixed_angle_torsion_span {b₁ b₂ b₃ θ₁ θ₂ : ℝ}
    (hb₁ : 0 ≤ b₁) (hb₃ : 0 ≤ b₃)
    (hθ₁ : 0 ≤ θ₁ ∧ θ₁ ≤ Real.pi) (hθ₂ : 0 ≤ θ₂ ∧ θ₂ ≤ Real.pi) :
    let B := 2 * b₁ * b₃ * Real.sin θ₁ * Real.sin θ₂
    let A := (b₁ * Real.sin θ₁) ^ 2 + (b₃ * Real.sin θ₂) ^ 2 +
      (b₁ * Real.cos θ₁ + b₂ + b₃ * Real.cos θ₂) ^ 2
    0 ≤ B ∧
      (∀ φ : ℝ, threeBondSqDist b₁ b₂ b₃ θ₁ θ₂ φ = A - B * Real.cos φ) ∧
      (∀ φ : ℝ, threeBondSqDist b₁ b₂ b₃ θ₁ θ₂ 0 ≤ threeBondSqDist b₁ b₂ b₃ θ₁ θ₂ φ ∧
        threeBondSqDist b₁ b₂ b₃ θ₁ θ₂ φ ≤ threeBondSqDist b₁ b₂ b₃ θ₁ θ₂ Real.pi) := by
  have hs₁ : 0 ≤ Real.sin θ₁ := Real.sin_nonneg_of_nonneg_of_le_pi hθ₁.1 hθ₁.2
  have hs₂ : 0 ≤ Real.sin θ₂ := Real.sin_nonneg_of_nonneg_of_le_pi hθ₂.1 hθ₂.2
  have hB : 0 ≤ 2 * b₁ * b₃ * Real.sin θ₁ * Real.sin θ₂ := by positivity
  have hform : ∀ φ : ℝ, threeBondSqDist b₁ b₂ b₃ θ₁ θ₂ φ =
      ((b₁ * Real.sin θ₁) ^ 2 + (b₃ * Real.sin θ₂) ^ 2 +
        (b₁ * Real.cos θ₁ + b₂ + b₃ * Real.cos θ₂) ^ 2) -
      (2 * b₁ * b₃ * Real.sin θ₁ * Real.sin θ₂) * Real.cos φ := by
    intro φ
    unfold threeBondSqDist
    have htrig : (Real.cos φ) ^ 2 + (Real.sin φ) ^ 2 = 1 := Real.cos_sq_add_sin_sq φ
    nlinarith
  refine ⟨hB, hform, fun φ => ?_⟩
  rw [hform 0, hform φ, hform Real.pi, Real.cos_zero, Real.cos_pi]
  have hlo : -1 ≤ Real.cos φ := Real.neg_one_le_cos φ
  have hhi : Real.cos φ ≤ 1 := Real.cos_le_one φ
  constructor <;> nlinarith

/-- Spherical geodesic distance `θ(u, v) = arccos ⟪u, v⟫` on the unit sphere of an inner
product space. -/
noncomputable def sphDist {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (u v : E) : ℝ :=
  Real.arccos (@inner ℝ E _ u v)

/-- Helper: Cauchy-Schwarz spherical triangle inequality on the unit sphere of any real
inner-product space. -/
lemma sphDist_triangle {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {a b c : E} (ha : ‖a‖ = 1) (hb : ‖b‖ = 1) (hc : ‖c‖ = 1) :
    sphDist a c ≤ sphDist a b + sphDist b c := by
  unfold sphDist
  set α := Real.arccos (@inner ℝ E _ a b)
  set β := Real.arccos (@inner ℝ E _ b c)
  have hab_le : |@inner ℝ E _ a b| ≤ 1 := by
    calc |@inner ℝ E _ a b| ≤ ‖a‖ * ‖b‖ := abs_real_inner_le_norm a b
      _ = 1 := by rw [ha, hb, mul_one]
  have hbc_le : |@inner ℝ E _ b c| ≤ 1 := by
    calc |@inner ℝ E _ b c| ≤ ‖b‖ * ‖c‖ := abs_real_inner_le_norm b c
      _ = 1 := by rw [hb, hc, mul_one]
  have hac_le : |@inner ℝ E _ a c| ≤ 1 := by
    calc |@inner ℝ E _ a c| ≤ ‖a‖ * ‖c‖ := abs_real_inner_le_norm a c
      _ = 1 := by rw [ha, hc, mul_one]
  by_cases hsum : Real.pi ≤ α + β
  · exact le_trans (Real.arccos_le_pi _) hsum
  · push Not at hsum
    have hα_nn : 0 ≤ α := Real.arccos_nonneg _
    have hβ_nn : 0 ≤ β := Real.arccos_nonneg _
    have hcos_α : Real.cos α = @inner ℝ E _ a b :=
      Real.cos_arccos (abs_le.mp hab_le).1 (abs_le.mp hab_le).2
    have hcos_β : Real.cos β = @inner ℝ E _ b c :=
      Real.cos_arccos (abs_le.mp hbc_le).1 (abs_le.mp hbc_le).2
    let p := a - (@inner ℝ E _ a b) • b
    let q := c - (@inner ℝ E _ b c) • b
    have hbb : @inner ℝ E _ b b = 1 := by
      rw [real_inner_self_eq_norm_sq, hb, one_pow]
    have haa : @inner ℝ E _ a a = 1 := by
      rw [real_inner_self_eq_norm_sq, ha, one_pow]
    have hcc : @inner ℝ E _ c c = 1 := by
      rw [real_inner_self_eq_norm_sq, hc, one_pow]
    have hp_sq : ‖p‖ ^ 2 = (Real.sin α) ^ 2 := by
      rw [← real_inner_self_eq_norm_sq]
      dsimp [p]
      rw [inner_sub_left, inner_sub_right, inner_sub_right, inner_smul_left, inner_smul_right,
        inner_smul_left, inner_smul_right, real_inner_comm a b, haa, hbb, ← hcos_α]
      have hsc := Real.sin_sq_add_cos_sq α
      simp only [conj_trivial]
      linarith
    have hq_sq : ‖q‖ ^ 2 = (Real.sin β) ^ 2 := by
      rw [← real_inner_self_eq_norm_sq]
      dsimp [q]
      rw [inner_sub_left, inner_sub_right, inner_sub_right, inner_smul_left, inner_smul_right,
        inner_smul_left, inner_smul_right, real_inner_comm b c, hcc, hbb, ← hcos_β]
      have hsc := Real.sin_sq_add_cos_sq β
      simp only [conj_trivial]
      linarith
    have hsin_α : 0 ≤ Real.sin α := Real.sin_nonneg_of_nonneg_of_le_pi hα_nn (Real.arccos_le_pi _)
    have hsin_β : 0 ≤ Real.sin β := Real.sin_nonneg_of_nonneg_of_le_pi hβ_nn (Real.arccos_le_pi _)
    have hp_norm : ‖p‖ = Real.sin α := by
      nlinarith [norm_nonneg p]
    have hq_norm : ‖q‖ = Real.sin β := by
      nlinarith [norm_nonneg q]
    have hpq : @inner ℝ E _ p q = @inner ℝ E _ a c - Real.cos α * Real.cos β := by
      dsimp [p, q]
      rw [inner_sub_left, inner_sub_right, inner_sub_right, inner_smul_left, inner_smul_right,
        inner_smul_left, inner_smul_right, hbb, ← hcos_α, ← hcos_β]
      simp only [conj_trivial]
      ring
    have hcs : -(Real.sin α * Real.sin β) ≤ @inner ℝ E _ p q := by
      have := (abs_le.mp (abs_real_inner_le_norm p q)).1
      rw [hp_norm, hq_norm] at this
      exact this
    have hineq : Real.cos (α + β) ≤ @inner ℝ E _ a c := by
      rw [Real.cos_add]
      linarith
    have hmono := Real.arccos_le_arccos hineq
    rwa [Real.arccos_cos (by linarith) (le_of_lt hsum)] at hmono

/-- Helper: cyclic index successor on `Fin n` (for `n ≥ 1`). -/
def nextIdx {n : ℕ} (hn : 0 < n) (i : Fin n) : Fin n :=
  ⟨(i.val + 1) % n, Nat.mod_lt _ hn⟩

/-- **Theorem 4 (Discrete Fenchel theorem: total turning angle of a closed polygon, any inner-product space; Fenchel 1929, Milnor 1950).**
For any closed polygonal loop of `n ≥ 2` segments in any real inner-product space with
positive bond lengths `b i > 0`, unit tangent directions `‖u i‖ = 1`, and loop closure
`∑ i, b i • u i = 0`, the total turning angle satisfies `2π ≤ ∑ i, arccos ⟪u i, u (i+1)⟫`. -/
theorem discrete_fenchel_closed {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {n : ℕ} (hn : 2 ≤ n) (b : Fin n → ℝ) (u : Fin n → E)
    (hb : ∀ i, 0 < b i) (hu : ∀ i, ‖u i‖ = 1)
    (hclose : ∑ i : Fin n, b i • u i = 0) :
    2 * Real.pi ≤ ∑ i : Fin n, sphDist (u i) (u (nextIdx (by omega) i)) := by
  have hn0 : 0 < n := by omega
  by_contra hlt
  push Not at hlt
  let θ : ℕ → ℝ := fun i =>
    if h : i < n then sphDist (u ⟨i, h⟩) (u (nextIdx hn0 ⟨i, h⟩)) else 0
  let S : ℕ → ℝ := fun k => ∑ j ∈ Finset.range k, θ j
  have hS_n : S n = ∑ i : Fin n, sphDist (u i) (u (nextIdx hn0 i)) := by
    dsimp [S]
    rw [← Fin.sum_univ_eq_sum_range θ n]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp [θ, i.isLt]
  set L := S n
  have hL_lt : L < 2 * Real.pi := by rw [← hS_n] at hlt; exact hlt
  have hθ_nn : ∀ j, 0 ≤ θ j := fun j => by
    dsimp [θ]; split_ifs
    · exact Real.arccos_nonneg _
    · exact le_rfl
  have hS_mono : ∀ a c, a ≤ c → S a ≤ S c := by
    intro a c hac
    dsimp [S]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.range_mono hac) (fun j _ _ => hθ_nn j)
  have hL_nn : 0 ≤ L := by
    have := hS_mono 0 n (Nat.zero_le n)
    simpa [S] using this
  -- Triangular distance bound along any chain segment `[a, c]`
  have hchain : ∀ a c (ha : a < n) (hc : c ≤ n), a ≤ c →
      sphDist (u ⟨a, ha⟩) (u (if h : c < n then ⟨c, h⟩ else ⟨0, hn0⟩)) ≤ S c - S a := by
    intro a c ha hc hac
    induction c with
    | zero =>
        have : a = 0 := by omega
        subst this
        simp only [S, Finset.range_zero, Finset.sum_empty, sub_self, hn0, ↓reduceDIte]
        unfold sphDist
        have h1 : @inner ℝ E _ (u ⟨0, hn0⟩) (u ⟨0, hn0⟩) = 1 := by
          rw [real_inner_self_eq_norm_sq, hu, one_pow]
        rw [h1, Real.arccos_one]
    | succ m ih =>
        by_cases ham : a = m + 1
        · subst ham
          simp only [ha, ↓reduceDIte, sub_self]
          unfold sphDist
          have h1 : @inner ℝ E _ (u ⟨m + 1, ha⟩) (u ⟨m + 1, ha⟩) = 1 := by
            rw [real_inner_self_eq_norm_sq, hu, one_pow]
          rw [h1, Real.arccos_one]
        · have ham' : a ≤ m := by omega
          have hm : m < n := by omega
          have hprev := ih (by omega) ham'
          simp only [hm, ↓reduceDIte] at hprev
          have hstep_eq : nextIdx hn0 ⟨m, hm⟩ =
              if h : m + 1 < n then ⟨m + 1, h⟩ else ⟨0, hn0⟩ := by
            ext
            dsimp [nextIdx]
            split_ifs with hlt1
            · exact Nat.mod_eq_of_lt hlt1
            · have heq : m + 1 = n := by omega
              rw [heq, Nat.mod_self]
          have htri := sphDist_triangle (hu ⟨a, ha⟩) (hu ⟨m, hm⟩) (hu (nextIdx hn0 ⟨m, hm⟩))
          rw [hstep_eq] at htri
          have hSm : S (m + 1) = S m + θ m := by
            dsimp [S]; rw [Finset.sum_range_succ]
          have hθm : θ m = sphDist (u ⟨m, hm⟩) (if h : m + 1 < n then u ⟨m + 1, h⟩ else u ⟨0, hn0⟩) := by
            simp only [θ, hm, ↓reduceDIte, hstep_eq]
            split_ifs <;> rfl
          have htri' : sphDist (u ⟨a, ha⟩) (u (if h : m + 1 < n then ⟨m + 1, h⟩ else ⟨0, hn0⟩)) ≤
              sphDist (u ⟨a, ha⟩) (u ⟨m, hm⟩) + θ m := by
            rw [hθm]
            split_ifs at htri ⊢ <;> exact htri
          linarith
  -- Find the unique step k where S k ≤ L / 2 ≤ S (k + 1)
  have hS0 : S 0 ≤ L / 2 := by simp [S]; linarith
  have hex : ∃ k < n, S k ≤ L / 2 ∧ L / 2 ≤ S (k + 1) := by
    -- Pick the largest k < n with S k ≤ L / 2
    let P := (Finset.range n).filter (fun k => S k ≤ L / 2)
    have hPne : P.Nonempty := ⟨0, Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hn0, hS0⟩⟩
    let k := P.max' hPne
    have hk_mem : k ∈ P := Finset.max'_mem P hPne
    have hk_lt : k < n := Finset.mem_range.mp (Finset.mem_filter.mp hk_mem).1
    have hk_le : S k ≤ L / 2 := (Finset.mem_filter.mp hk_mem).2
    refine ⟨k, hk_lt, hk_le, ?_⟩
    by_cases hkn : k + 1 = n
    · rw [hkn]; linarith
    · have hk1_lt : k + 1 < n := by omega
      by_contra hgt
      push Not at hgt
      have hmem1 : k + 1 ∈ P :=
        Finset.mem_filter.mpr ⟨Finset.mem_range.mpr hk1_lt, le_of_lt hgt⟩
      have hle := Finset.le_max' P (k + 1) hmem1
      omega
  rcases hex with ⟨k, hk_lt, hk_le, hk1_ge⟩
  -- Define geodesic midpoint p between u_k and u_{k+1} at distance δ = L/2 - S k from u_k
  let uk := u ⟨k, hk_lt⟩
  let uk1 := u (nextIdx hn0 ⟨k, hk_lt⟩)
  let α := sphDist uk uk1
  have hSk1 : S (k + 1) = S k + α := by
    dsimp [S, α, uk, uk1]; rw [Finset.sum_range_succ]; simp [θ, hk_lt]
  have hα_lt_pi : α < Real.pi := by
    -- If α = π, then the complementary chain from k+1 to k has length ≥ π, contradicting L < 2π
    by_contra hge
    push Not at hge
    have hα_eq : α = Real.pi := le_antisymm (Real.arccos_le_pi _) hge
    have hcos_neg : @inner ℝ E _ uk uk1 = -1 := by
      have h1 : |@inner ℝ E _ uk uk1| ≤ 1 := by
        calc |@inner ℝ E _ uk uk1| ≤ ‖uk‖ * ‖uk1‖ := abs_real_inner_le_norm _ _
          _ = 1 := by rw [hu, hu, mul_one]
      have := Real.cos_arccos (abs_le.mp h1).1 (abs_le.mp h1).2
      change Real.cos α = @inner ℝ E _ uk uk1 at this
      rw [hα_eq, Real.cos_pi] at this
      exact this.symm
    have huk1_eq : uk1 = -uk := by
      have hnorm : ‖uk1 + uk‖ ^ 2 = 0 := by
        rw [← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_add_right,
          real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, hu, hu,
          real_inner_comm uk uk1, hcos_neg]
        norm_num
      have h0 : ‖uk1 + uk‖ = 0 := by nlinarith [norm_nonneg (uk1 + uk)]
      exact eq_neg_of_add_eq_zero_left (norm_eq_zero.mp h0)
    -- Bound sphDist uk1 uk = π via chain through 0
    have h1 : sphDist (u ⟨0, hn0⟩) uk ≤ S k := by
      have := hchain 0 k hn0 (le_of_lt hk_lt) (Nat.zero_le k)
      simp only [hk_lt, ↓reduceDIte, S, Finset.range_zero, Finset.sum_empty, sub_zero] at this
      exact this
    have h2 : sphDist uk1 (u ⟨0, hn0⟩) ≤ L - S (k + 1) := by
      by_cases hkn : k + 1 < n
      · have := hchain (k + 1) n hkn le_rfl (le_of_lt hkn)
        have hnx : nextIdx hn0 ⟨k, hk_lt⟩ = ⟨k + 1, hkn⟩ := by
          ext; dsimp [nextIdx]; exact Nat.mod_eq_of_lt hkn
        simp only [lt_irrefl, ↓reduceDIte] at this
        simpa [uk1, hnx, L] using this
      · have hkeq : k + 1 = n := by omega
        have hnx : nextIdx hn0 ⟨k, hk_lt⟩ = ⟨0, hn0⟩ := by
          ext; dsimp [nextIdx]; rw [hkeq, Nat.mod_self]
        rw [hkeq, sub_self]
        change sphDist (u (nextIdx hn0 ⟨k, hk_lt⟩)) (u ⟨0, hn0⟩) ≤ 0
        rw [hnx]; unfold sphDist
        rw [real_inner_self_eq_norm_sq, hu, one_pow, Real.arccos_one]
    have htri := sphDist_triangle (hu (nextIdx hn0 ⟨k, hk_lt⟩)) (hu ⟨0, hn0⟩) (hu ⟨k, hk_lt⟩)
    have hsym : sphDist uk1 uk = Real.pi := by
      unfold sphDist; rw [real_inner_comm]; exact hα_eq
    change sphDist uk1 uk ≤ sphDist uk1 (u ⟨0, hn0⟩) + sphDist (u ⟨0, hn0⟩) uk at htri
    linarith
  -- Construct geodesic interpolant p between uk and uk1 at distance δ = L/2 - S k from uk
  let δ := L / 2 - S k
  have hδ_nn : 0 ≤ δ := by dsimp [δ]; linarith
  have hδ_le : δ ≤ α := by dsimp [δ]; linarith
  have hex_p : ∃ p : E, ‖p‖ = 1 ∧ sphDist uk p = δ ∧ sphDist p uk1 = α - δ := by
    by_cases hα0 : α = 0
    · have hδ0 : δ = 0 := by linarith
      have huk_eq : uk = uk1 := by
        have h1 : |@inner ℝ E _ uk uk1| ≤ 1 := by
          calc |@inner ℝ E _ uk uk1| ≤ ‖uk‖ * ‖uk1‖ := abs_real_inner_le_norm _ _
            _ = 1 := by rw [hu, hu, mul_one]
        have hcos : @inner ℝ E _ uk uk1 = 1 := by
          have := Real.cos_arccos (abs_le.mp h1).1 (abs_le.mp h1).2
          change Real.cos α = @inner ℝ E _ uk uk1 at this
          rw [hα0, Real.cos_zero] at this
          exact this.symm
        have hnorm : ‖uk - uk1‖ ^ 2 = 0 := by
          rw [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_sub_right,
            real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq, hu, hu,
            real_inner_comm uk uk1, hcos]
          norm_num
        have h0 : ‖uk - uk1‖ = 0 := by nlinarith [norm_nonneg (uk - uk1)]
        exact sub_eq_zero.mp (norm_eq_zero.mp h0)
      refine ⟨uk, hu _, ?_, ?_⟩
      · unfold sphDist; rw [real_inner_self_eq_norm_sq, hu, one_pow, Real.arccos_one, hδ0]
      · unfold sphDist; rw [huk_eq, real_inner_self_eq_norm_sq, hu, one_pow, Real.arccos_one,
          hα0, hδ0, sub_self]
    · have hα_pos : 0 < α := lt_of_le_of_ne (Real.arccos_nonneg _) (Ne.symm hα0)
      have hsin_pos : 0 < Real.sin α := Real.sin_pos_of_pos_of_lt_pi hα_pos hα_lt_pi
      let c1 := Real.sin (α - δ) / Real.sin α
      let c2 := Real.sin δ / Real.sin α
      let p : E := c1 • uk + c2 • uk1
      have hcos_α : @inner ℝ E _ uk uk1 = Real.cos α := by
        have h1 : |@inner ℝ E _ uk uk1| ≤ 1 := by
          calc |@inner ℝ E _ uk uk1| ≤ ‖uk‖ * ‖uk1‖ := abs_real_inner_le_norm _ _
            _ = 1 := by rw [hu, hu, mul_one]
        exact (Real.cos_arccos (abs_le.mp h1).1 (abs_le.mp h1).2).symm
      have htrig1 : Real.sin (α - δ) + Real.sin δ * Real.cos α = Real.sin α * Real.cos δ := by
        rw [Real.sin_sub]; ring
      have htrig2 : Real.sin (α - δ) * Real.cos α + Real.sin δ = Real.sin α * Real.cos (α - δ) := by
        have haux : ∀ x y : ℝ, Real.sin (x - y) * Real.cos x + Real.sin y =
            Real.sin x * Real.cos (x - y) := fun x y => by
          rw [Real.sin_sub, Real.cos_sub]
          have hkey := congrArg (fun t => Real.sin y * t) (Real.sin_sq_add_cos_sq x)
          linarith
        exact haux α δ
      have hip_uk : @inner ℝ E _ uk p = Real.cos δ := by
        dsimp [p]
        rw [inner_add_right, inner_smul_right, inner_smul_right, real_inner_self_eq_norm_sq,
          hu, one_pow, mul_one, hcos_α]
        dsimp [c1, c2]
        field_simp [ne_of_gt hsin_pos]
        linarith
      have hip_uk1 : @inner ℝ E _ p uk1 = Real.cos (α - δ) := by
        dsimp [p]
        rw [inner_add_left, inner_smul_left, inner_smul_left, real_inner_self_eq_norm_sq,
          hu, one_pow, mul_one, hcos_α]
        simp only [conj_trivial]
        dsimp [c1, c2]
        field_simp [ne_of_gt hsin_pos]
        linarith
      have hp_norm_sq : ‖p‖ ^ 2 = 1 := by
        rw [← real_inner_self_eq_norm_sq]
        have h1 : @inner ℝ E _ p p = c1 * @inner ℝ E _ uk p + c2 * @inner ℝ E _ p uk1 := by
          have hp_def : @inner ℝ E _ p p = @inner ℝ E _ (c1 • uk + c2 • uk1) p := rfl
          rw [hp_def, inner_add_left, inner_smul_left, inner_smul_left, real_inner_comm uk1 p]
          simp only [conj_trivial]
        rw [h1, hip_uk, hip_uk1]
        dsimp [c1, c2]
        have hadd : Real.sin (α - δ) * Real.cos δ + Real.sin δ * Real.cos (α - δ) = Real.sin α := by
          have h := Real.sin_add (α - δ) δ
          rw [sub_add_cancel] at h
          linarith
        field_simp [ne_of_gt hsin_pos]
        linarith
      have hp_norm : ‖p‖ = 1 := by nlinarith [norm_nonneg p]
      refine ⟨p, hp_norm, ?_, ?_⟩
      · unfold sphDist; rw [hip_uk, Real.arccos_cos hδ_nn (by linarith)]
      · unfold sphDist; rw [hip_uk1, Real.arccos_cos (by linarith) (by linarith)]
  rcases hex_p with ⟨p, hp_norm, hdist_uk_p, hdist_p_uk1⟩
  -- For every vertex i, sphDist (u 0) (u i) + sphDist (u i) p ≤ L / 2 < π
  have hsum_lt_pi : ∀ i : Fin n, sphDist (u ⟨0, hn0⟩) (u i) + sphDist (u i) p < Real.pi := by
    intro i
    by_cases hik : i.val ≤ k
    · have h0i : sphDist (u ⟨0, hn0⟩) (u i) ≤ S i.val := by
        have := hchain 0 i.val hn0 (le_of_lt i.isLt) (Nat.zero_le _)
        simp only [i.isLt, ↓reduceDIte, S, Finset.range_zero, Finset.sum_empty, sub_zero] at this
        exact this
      have hik_d : sphDist (u i) uk ≤ S k - S i.val := by
        have := hchain i.val k i.isLt (le_of_lt hk_lt) hik
        simp only [hk_lt, ↓reduceDIte] at this
        exact this
      have htri := sphDist_triangle (hu i) (hu ⟨k, hk_lt⟩) hp_norm
      change sphDist (u i) p ≤ sphDist (u i) uk + sphDist uk p at htri
      dsimp [δ] at hdist_uk_p
      linarith
    · have hik1 : k + 1 ≤ i.val := by omega
      have hk1_lt : k + 1 < n := by omega
      have hnx : nextIdx hn0 ⟨k, hk_lt⟩ = ⟨k + 1, hk1_lt⟩ := by
        ext; dsimp [nextIdx]; exact Nat.mod_eq_of_lt hk1_lt
      have hk1i : sphDist uk1 (u i) ≤ S i.val - S (k + 1) := by
        have := hchain (k + 1) i.val hk1_lt (le_of_lt i.isLt) hik1
        simp only [i.isLt, ↓reduceDIte] at this
        simpa [uk1, hnx] using this
      have hi0 : sphDist (u i) (u ⟨0, hn0⟩) ≤ L - S i.val := by
        have := hchain i.val n i.isLt le_rfl (le_of_lt i.isLt)
        simp only [lt_irrefl, ↓reduceDIte] at this
        exact this
      have hsym0 : sphDist (u ⟨0, hn0⟩) (u i) = sphDist (u i) (u ⟨0, hn0⟩) := by
        unfold sphDist; rw [real_inner_comm]
      have hsymp : sphDist (u i) p = sphDist p (u i) := by
        unfold sphDist; rw [real_inner_comm]
      have htri := sphDist_triangle hp_norm (hu (nextIdx hn0 ⟨k, hk_lt⟩)) (hu i)
      change sphDist p (u i) ≤ sphDist p uk1 + sphDist uk1 (u i) at htri
      dsimp [δ] at hdist_p_uk1
      linarith
  -- Hence ⟪u i, u 0 + p⟫ > 0 for EVERY i ∈ Fin n!
  have hpos_ip : ∀ i : Fin n, 0 < @inner ℝ E _ (u i) (u ⟨0, hn0⟩ + p) := by
    intro i
    rw [inner_add_right]
    set t1 := sphDist (u ⟨0, hn0⟩) (u i)
    set t2 := sphDist (u i) p
    have ht1_nn : 0 ≤ t1 := Real.arccos_nonneg _
    have ht2_nn : 0 ≤ t2 := Real.arccos_nonneg _
    have hsum := hsum_lt_pi i
    have h1 : @inner ℝ E _ (u i) (u ⟨0, hn0⟩) = Real.cos t1 := by
      have hab : |@inner ℝ E _ (u ⟨0, hn0⟩) (u i)| ≤ 1 := by
        calc |@inner ℝ E _ (u ⟨0, hn0⟩) (u i)| ≤ ‖u ⟨0, hn0⟩‖ * ‖u i‖ := abs_real_inner_le_norm _ _
          _ = 1 := by rw [hu, hu, mul_one]
      rw [real_inner_comm]
      exact (Real.cos_arccos (abs_le.mp hab).1 (abs_le.mp hab).2).symm
    have h2 : @inner ℝ E _ (u i) p = Real.cos t2 := by
      have hab : |@inner ℝ E _ (u i) p| ≤ 1 := by
        calc |@inner ℝ E _ (u i) p| ≤ ‖u i‖ * ‖p‖ := abs_real_inner_le_norm _ _
          _ = 1 := by rw [hu, hp_norm, mul_one]
      exact (Real.cos_arccos (abs_le.mp hab).1 (abs_le.mp hab).2).symm
    rw [h1, h2, Real.cos_add_cos]
    have hc1 : 0 < Real.cos ((t1 + t2) / 2) :=
      Real.cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩
    have hc2 : 0 < Real.cos ((t1 - t2) / 2) :=
      Real.cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩
    positivity
  -- Contradict loop closure ∑ b i • u i = 0
  have hzero : @inner ℝ E _ (∑ i : Fin n, b i • u i) (u ⟨0, hn0⟩ + p) = 0 := by
    rw [hclose, inner_zero_left]
  rw [sum_inner] at hzero
  have hstrict : 0 < ∑ i : Fin n, @inner ℝ E _ (b i • u i) (u ⟨0, hn0⟩ + p) := by
    refine Finset.sum_pos (fun i _ => ?_) (Finset.univ_nonempty_iff.mpr ⟨⟨0, hn0⟩⟩)
    rw [inner_smul_left]
    simp only [conj_trivial]
    exact mul_pos (hb i) (hpos_ip i)
  linarith

/-- **Theorem 5 (Chord displacement of a rotation in a plane: lever-arm bound).**
For `r = r_∥ + r_⊥` and `r' = r_∥ + cos Δφ • r_⊥ + sin Δφ • e` with `e ⊥ r_⊥` and
`‖e‖ = ‖r_⊥‖` (in `ℝ³`, `e = a × r_⊥` is Rodrigues' rotation about a unit axis `a`; no axis is
part of this statement), the chord is `‖r' - r‖ = 2 ‖r_⊥‖ |sin (Δφ / 2)| ≤ ‖r_⊥‖ |Δφ|`. -/
theorem torsion_lever_arm_bound {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (r_par r_perp e_orth : E) (Δφ : ℝ)
    (h1 : @inner ℝ E _ r_perp e_orth = 0) (h2 : ‖e_orth‖ = ‖r_perp‖) :
    let r := r_par + r_perp
    let r' := r_par + (Real.cos Δφ) • r_perp + (Real.sin Δφ) • e_orth
    ‖r' - r‖ = 2 * ‖r_perp‖ * |Real.sin (Δφ / 2)| ∧
      ‖r' - r‖ ≤ ‖r_perp‖ * |Δφ| := by
  intro r r'
  have hdiff : r' - r = (Real.cos Δφ - 1) • r_perp + (Real.sin Δφ) • e_orth := by
    dsimp [r, r']
    rw [sub_smul, one_smul]
    abel
  have hsq : ‖r' - r‖ ^ 2 = (2 * ‖r_perp‖ * |Real.sin (Δφ / 2)|) ^ 2 := by
    rw [hdiff, ← real_inner_self_eq_norm_sq, inner_add_left, inner_add_right, inner_add_right,
      inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right,
      inner_smul_left, inner_smul_right, inner_smul_left, inner_smul_right,
      real_inner_comm r_perp e_orth, h1, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq,
      h2]
    simp only [conj_trivial, mul_zero, add_zero, zero_add]
    have hcos2 : Real.cos Δφ = 1 - 2 * (Real.sin (Δφ / 2)) ^ 2 := by
      have h := Real.cos_two_mul (Δφ / 2)
      have hsc := Real.sin_sq_add_cos_sq (Δφ / 2)
      have : 2 * (Δφ / 2) = Δφ := by ring
      rw [this] at h
      linarith
    have hsin2 : Real.sin Δφ = 2 * Real.sin (Δφ / 2) * Real.cos (Δφ / 2) := by
      have h := Real.sin_two_mul (Δφ / 2)
      have : 2 * (Δφ / 2) = Δφ := by ring
      rwa [this] at h
    have hsc := Real.sin_sq_add_cos_sq (Δφ / 2)
    rw [hcos2, hsin2, mul_pow, mul_pow, sq_abs]
    have hkey := congrArg (fun t => 4 * ‖r_perp‖ ^ 2 * Real.sin (Δφ / 2) ^ 2 * t) hsc
    linarith
  have heq : ‖r' - r‖ = 2 * ‖r_perp‖ * |Real.sin (Δφ / 2)| := by
    have hnn1 : 0 ≤ ‖r' - r‖ := norm_nonneg _
    have hnn2 : 0 ≤ 2 * ‖r_perp‖ * |Real.sin (Δφ / 2)| := by positivity
    nlinarith
  refine ⟨heq, ?_⟩
  rw [heq]
  have hsin_le : |Real.sin (Δφ / 2)| ≤ |Δφ / 2| := Real.abs_sin_le_abs
  have habs_half : 2 * |Δφ / 2| = |Δφ| := by
    rw [abs_div, abs_of_pos (by norm_num : (0 : ℝ) < 2)]
    ring
  have hmul : 2 * ‖r_perp‖ * |Real.sin (Δφ / 2)| ≤ 2 * ‖r_perp‖ * |Δφ / 2| := by
    have : 0 ≤ 2 * ‖r_perp‖ := by positivity
    exact mul_le_mul_of_nonneg_left hsin_le this
  linarith [show 2 * ‖r_perp‖ * |Δφ / 2| = ‖r_perp‖ * (2 * |Δφ / 2|) by ring,
    show ‖r_perp‖ * (2 * |Δφ / 2|) = ‖r_perp‖ * |Δφ| by rw [habs_half]]

end Formal.Geometry.BackboneKin
