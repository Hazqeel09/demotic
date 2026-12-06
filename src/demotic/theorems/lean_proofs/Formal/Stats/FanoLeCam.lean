import Formal.Stats.Divergence
import Mathlib.Analysis.SpecialFunctions.BinaryEntropy
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# Le Cam, Pinsker, Fano and Assouad Minimax Lower Bounds on Finite Spaces

Lean 4 / Mathlib proofs, on finite observation spaces (`Fintype`) with probability mass
functions given as `α → ℝ`, of

* Le Cam's two-point bound (`lecam_two_point_lb`);
* Le Cam combined with Pinsker's inequality, with Pinsker taken from
  `Solved.Stats.two_mul_finTV_sq_le_finKL` (`lecam_pinsker_kl`);
* Fano's inequality for `M`-ary testing under the uniform prior, proved from the data
  processing inequality `Solved.Stats.binKL_le_finKL` and the bound `h(a) ≤ ln 2`
  (`fano_inequality`);
* Assouad's lemma on the hypercube `{0,1}^d` with Hamming loss, proved from Le Cam's
  inequality applied to every coordinate and every edge of the cube (`assouad_hypercube`);
* an `n`-sample Le Cam bound with KL tensorization and a sample-size consequence
  (`lecam_iid_pinsker`, `kl_sample_wall`).

Primary sources: Le Cam (1973), Assouad (1983), Fano (1961), Pinsker (1964),
Tsybakov (2009), Cover and Thomas (2006, Thm 2.10.1).
-/

namespace Formal.Stats.FanoLeCam

open scoped BigOperators
open Solved.Stats

/-- Le Cam's two-point lower bound (Le Cam 1973; Tsybakov 2009, Thm 2.2) for risk
indicators.  For probability distributions `p, q : ι → ℝ` on a finite set, `Δ > 0` and
complementary risk indicators `e0 x + e1 x ≥ 1`,
`max (Δ ∑ p x e0 x) (Δ ∑ q x e1 x) ≥ (Δ / 2) * (1 - TV(p, q))` where
`TV(p, q) = (1/2) ∑ |p x - q x|`. -/
theorem lecam_two_point_lb {ι : Type*} [Fintype ι]
    (p q e0 e1 : ι → ℝ) (delta : ℝ)
    (hp : ∀ x, 0 ≤ p x) (hq : ∀ x, 0 ≤ q x)
    (hp1 : ∑ x, p x = 1) (hq1 : ∑ x, q x = 1)
    (hdel : 0 < delta)
    (he0 : ∀ x, 0 ≤ e0 x) (he1 : ∀ x, 0 ≤ e1 x)
    (hsep : ∀ x, 1 ≤ e0 x + e1 x) :
    let tv := (1 / 2 : ℝ) * ∑ x, |p x - q x|
    (delta / 2) * (1 - tv) ≤
      max (delta * ∑ x, p x * e0 x) (delta * ∑ x, q x * e1 x) := by
  dsimp only
  have hmin_id : ∀ x : ι, min (p x) (q x) = (p x + q x - |p x - q x|) / 2 := by
    intro x
    rw [min_eq_iff]
    by_cases h : p x ≤ q x
    · left
      exact ⟨by rw [abs_of_nonpos (by linarith)]; ring, h⟩
    · right
      push Not at h
      exact ⟨by rw [abs_of_pos (by linarith)]; ring, le_of_lt h⟩
  have hsum_min : ∑ x, min (p x) (q x) = 1 - (1 / 2 : ℝ) * ∑ x, |p x - q x| := by
    simp_rw [hmin_id]
    have hsplit : ∑ x, (p x + q x - |p x - q x|) / 2 =
        (1 / 2 : ℝ) * (∑ x, p x + ∑ x, q x - ∑ x, |p x - q x|) := by
      simp_rw [div_eq_mul_inv, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_add_distrib]
      ring
    rw [hsplit, hp1, hq1]
    ring
  have hpair : ∑ x, min (p x) (q x) ≤ (∑ x, p x * e0 x) + (∑ x, q x * e1 x) := by
    rw [← Finset.sum_add_distrib]
    apply Finset.sum_le_sum
    intro x _
    have h1 : min (p x) (q x) * e0 x ≤ p x * e0 x :=
      mul_le_mul_of_nonneg_right (min_le_left _ _) (he0 x)
    have h2 : min (p x) (q x) * e1 x ≤ q x * e1 x :=
      mul_le_mul_of_nonneg_right (min_le_right _ _) (he1 x)
    have h3 : min (p x) (q x) ≤ min (p x) (q x) * (e0 x + e1 x) := by
      have hm : 0 ≤ min (p x) (q x) := le_min (hp x) (hq x)
      nlinarith [hsep x]
    linarith
  have havg : (delta / 2) * (∑ x, min (p x) (q x)) ≤
      max (delta * ∑ x, p x * e0 x) (delta * ∑ x, q x * e1 x) := by
    have h1 := le_max_left (delta * ∑ x, p x * e0 x) (delta * ∑ x, q x * e1 x)
    have h2 := le_max_right (delta * ∑ x, p x * e0 x) (delta * ∑ x, q x * e1 x)
    nlinarith
  rw [hsum_min] at havg
  exact havg

/-! ### Le Cam combined with Pinsker -/

/-- Le Cam + Pinsker (Tsybakov 2009, Thm 2.2 and Lemma 2.5): for distributions `p, q` on a
finite set with `q x > 0` wherever `p x ≠ 0`, every randomized test `φ : α → [0,1]` has
`1 - √(KL(p ‖ q) / 2) ≤ ∑ (1 - φ) p + ∑ φ q`.  Pinsker's inequality is the repository theorem
`Solved.Stats.two_mul_finTV_sq_le_finKL`, not a hypothesis. -/
theorem lecam_pinsker_kl {α : Type*} [Fintype α] {p q φ : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (habs : ∀ x, p x ≠ 0 → 0 < q x)
    (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1) :
    1 - Real.sqrt (finKL p q / 2) ≤ ∑ x, (1 - φ x) * p x + ∑ x, φ x * q x := by
  have hpin := two_mul_finTV_sq_le_finKL hp0 hq0 hp hq habs
  have htv : finTV p q ≤ Real.sqrt (finKL p q / 2) :=
    Real.le_sqrt_of_sq_le (by linarith)
  have hlc := le_cam_two_point hp hq hφ0 hφ1
  linarith

/-! ### Fano's inequality -/

/-- Binary relative entropy lower bound: for `a ∈ [0,1]` and `b ∈ (0,1)`,
`a ln (1/b) - ln 2 ≤ kl(a ‖ b)`.  It follows from `h(a) ≤ ln 2` (Mathlib
`Real.binEntropy_le_log_two`) and `(1-a) ln (1/(1-b)) ≥ 0`. -/
theorem binKL_ge_mul_log_sub_log_two {a b : ℝ} (ha0 : 0 ≤ a) (ha1 : a ≤ 1)
    (hb0 : 0 < b) (hb1 : b < 1) :
    a * Real.log b⁻¹ - Real.log 2 ≤ binKL a b := by
  have key : ∀ x y : ℝ, 0 ≤ x → 0 < y →
      x * Real.log (x / y) = -(x * Real.log x⁻¹) + x * Real.log y⁻¹ := by
    intro x y hx hy
    rcases hx.eq_or_lt with h | h
    · simp [← h]
    · rw [Real.log_div h.ne' hy.ne', Real.log_inv, Real.log_inv]
      ring
  have hlog1 : 0 ≤ Real.log (1 - b)⁻¹ := by
    apply Real.log_nonneg
    rw [one_le_inv₀ (by linarith)]
    linarith
  have h1 := key a b ha0 hb0
  have h2 := key (1 - a) (1 - b) (by linarith) (by linarith)
  have hent := Real.binEntropy_le_log_two (p := a)
  unfold Real.binEntropy at hent
  unfold binKL
  have hnn : 0 ≤ (1 - a) * Real.log (1 - b)⁻¹ := mul_nonneg (by linarith) hlog1
  linarith

/-- Mixture `p̄(y) = (1/M) ∑ᵢ pᵢ(y)` of `M` distributions on `Y`. -/
noncomputable def mixture {Y : Type*} [Fintype Y] (M : ℕ) (p : Fin M → Y → ℝ) : Y → ℝ :=
  fun y => (1 / (M : ℝ)) * ∑ i, p i y

/-- Mutual information `I(V; Y) = (1/M) ∑ᵢ KL(pᵢ ‖ p̄)` between a uniform label `V ∈ Fin M` and an
observation `Y | V = i ∼ pᵢ`. -/
noncomputable def mutualInfo {Y : Type*} [Fintype Y] (M : ℕ) (p : Fin M → Y → ℝ) : ℝ :=
  (1 / (M : ℝ)) * ∑ i, finKL (p i) (mixture M p)

/-- Average error probability `(1/M) ∑ᵢ pᵢ(ψ(Y) ≠ i)` of the decision rule `ψ : Y → Fin M`. -/
noncomputable def avgError {Y : Type*} [Fintype Y] (M : ℕ) (p : Fin M → Y → ℝ)
    (ψ : Y → Fin M) : ℝ :=
  (1 / (M : ℝ)) * ∑ i, ∑ y, p i y * (if ψ y = i then 0 else 1)

/-- **Fano's inequality** for finite `M`-ary hypothesis testing under the uniform prior
(Fano 1961; Cover and Thomas 2006, Thm 2.10.1; Tsybakov 2009, Cor. 2.6).
For `M ≥ 2` distributions `pᵢ` on a finite set `Y` and any decision rule `ψ : Y → Fin M`,
`1 - (I + ln 2) / ln M ≤ avgError`, with `I = (1/M) ∑ᵢ KL(pᵢ ‖ p̄)`.
Proof: data processing (`binKL_le_finKL`) for the event `{ψ(y) = i}` between the joint law and the
product of marginals, whose probabilities are `1 - avgError` and `1/M`, then
`binKL_ge_mul_log_sub_log_two`. -/
theorem fano_inequality {Y : Type*} [Fintype Y] (M : ℕ) (hM : 2 ≤ M) (p : Fin M → Y → ℝ)
    (hp0 : ∀ i y, 0 ≤ p i y) (hp1 : ∀ i, ∑ y, p i y = 1) (ψ : Y → Fin M) :
    1 - (mutualInfo M p + Real.log 2) / Real.log (M : ℝ) ≤ avgError M p ψ := by
  classical
  have hMr : (2 : ℝ) ≤ (M : ℝ) := by exact_mod_cast hM
  have hMpos : (0 : ℝ) < (M : ℝ) := by linarith
  have hlogM : 0 < Real.log (M : ℝ) := Real.log_pos (by linarith)
  -- joint law and product of marginals on `Fin M × Y`
  set pb : Y → ℝ := mixture M p with hpb
  have hpb0 : ∀ y, 0 ≤ pb y := fun y =>
    mul_nonneg (by positivity) (Finset.sum_nonneg fun i _ => hp0 i y)
  have hpb1 : ∑ y, pb y = 1 := by
    simp only [hpb, mixture]
    rw [← Finset.mul_sum, Finset.sum_comm]
    simp_rw [hp1]
    simp
    field_simp
  let J : Fin M × Y → ℝ := fun z => p z.1 z.2 / M
  let Q : Fin M × Y → ℝ := fun z => pb z.2 / M
  have hJ0 : ∀ z, 0 ≤ J z := fun z => div_nonneg (hp0 _ _) hMpos.le
  have hQ0 : ∀ z, 0 ≤ Q z := fun z => div_nonneg (hpb0 _) hMpos.le
  have hJ1 : ∑ z, J z = 1 := by
    simp only [J]
    rw [Fintype.sum_prod_type]
    simp_rw [← Finset.sum_div, hp1]
    simp [hMpos.ne']
  have hQ1 : ∑ z, Q z = 1 := by
    simp only [Q]
    rw [Fintype.sum_prod_type]
    simp_rw [← Finset.sum_div, hpb1]
    simp [hMpos.ne']
  have habs : ∀ z, J z ≠ 0 → 0 < Q z := by
    intro z hz
    have hpz : 0 < p z.1 z.2 := by
      rcases (hp0 z.1 z.2).eq_or_lt with h | h
      · exact absurd (by simp [J, ← h]) hz
      · exact h
    have hle : p z.1 z.2 ≤ ∑ i, p i z.2 :=
      Finset.single_le_sum (f := fun i => p i z.2) (fun i _ => hp0 i z.2) (Finset.mem_univ z.1)
    have : 0 < pb z.2 := by
      simp only [hpb, mixture]
      have : 0 < ∑ i, p i z.2 := lt_of_lt_of_le hpz hle
      positivity
    exact div_pos this hMpos
  -- the test `φ(i, y) = 1[ψ y = i]`
  let φ : Fin M × Y → ℝ := fun z => if ψ z.2 = z.1 then 1 else 0
  have hφ0 : ∀ z, 0 ≤ φ z := fun z => by simp only [φ]; split_ifs <;> norm_num
  have hφ1 : ∀ z, φ z ≤ 1 := fun z => by simp only [φ]; split_ifs <;> norm_num
  have hφJ : ∑ z, φ z * J z = 1 - avgError M p ψ := by
    simp only [φ, J, avgError]
    rw [Fintype.sum_prod_type]
    have : ∀ i : Fin M, ∑ y, (if ψ y = i then (1 : ℝ) else 0) * (p i y / M)
        = (1 / (M : ℝ)) * ∑ y, p i y - (1 / (M : ℝ)) * ∑ y, p i y * (if ψ y = i then 0 else 1) := by
      intro i
      calc _ = ∑ y, ((1 / (M : ℝ)) * p i y - (1 / (M : ℝ)) * (p i y * (if ψ y = i then 0 else 1))) :=
            Finset.sum_congr rfl fun y _ => by split_ifs <;> ring
        _ = _ := by rw [Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum]
    simp_rw [this, Finset.sum_sub_distrib, ← Finset.mul_sum, hp1]
    simp [hMpos.ne']
  have hφQ : ∑ z, φ z * Q z = (M : ℝ)⁻¹ := by
    simp only [φ, Q]
    rw [Fintype.sum_prod_type, Finset.sum_comm]
    have : ∀ y : Y, ∑ i : Fin M, (if ψ y = i then (1 : ℝ) else 0) * (pb y / M) = pb y / M := by
      intro y
      simp
    simp_rw [this, ← Finset.sum_div, hpb1]
    simp
  have hb0 : (0 : ℝ) < (M : ℝ)⁻¹ := inv_pos.mpr hMpos
  have hb1 : (M : ℝ)⁻¹ < 1 := by
    rw [inv_lt_one₀ hMpos]; linarith
  have hdp := binKL_le_finKL (p := J) (q := Q) (φ := φ) hJ0 hQ0 hJ1 hQ1 habs hφ0 hφ1
    (by rw [hφQ]; exact hb0) (by rw [hφQ]; exact hb1)
  rw [hφJ, hφQ] at hdp
  -- identify the KL between the joint and the product with the mutual information
  have hKL : finKL J Q = mutualInfo M p := by
    unfold finKL mutualInfo
    rw [Fintype.sum_prod_type, Finset.mul_sum]
    refine Finset.sum_congr rfl fun i _ => ?_
    unfold finKL
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun y _ => ?_
    simp only [J, Q]
    rw [div_div_div_cancel_right₀ hMpos.ne']
    ring
  rw [hKL] at hdp
  have hPe0 : 0 ≤ ∑ z, φ z * J z := Finset.sum_nonneg fun z _ => mul_nonneg (hφ0 z) (hJ0 z)
  have hPe1 : ∑ z, φ z * J z ≤ 1 := by
    rw [← hJ1]
    exact Finset.sum_le_sum fun z _ => by nlinarith [hφ1 z, hJ0 z, hφ0 z]
  rw [hφJ] at hPe0 hPe1
  have hlow := binKL_ge_mul_log_sub_log_two (a := 1 - avgError M p ψ) (b := (M : ℝ)⁻¹)
    (by linarith) (by linarith) hb0 hb1
  rw [inv_inv] at hlow
  have hmain : (1 - avgError M p ψ) * Real.log (M : ℝ) ≤ mutualInfo M p + Real.log 2 := by
    linarith
  have hfin := (le_div_iff₀ hlogM).mpr hmain
  linarith

/-! ### Assouad's lemma -/

/-- Hamming loss `∑ⱼ 1[ψ(y)ⱼ ≠ ωⱼ]` of a hypercube estimate. -/
def hamming {d : ℕ} (a b : Fin d → Bool) : ℝ :=
  ∑ j, (if a j = b j then 0 else 1)

/-- Hamming risk `E_ω ρ_H(ψ(Y), ω) = ∑ᵧ P_ω(y) · #{j : ψ(y)ⱼ ≠ ωⱼ}` of an estimator
`ψ : Y → {0,1}^d` under the law `P_ω`. -/
noncomputable def hammingRisk {d : ℕ} {Y : Type*} [Fintype Y] (P : (Fin d → Bool) → Y → ℝ)
    (ψ : Y → (Fin d → Bool)) (ω : Fin d → Bool) : ℝ :=
  ∑ y, P ω y * hamming (ψ y) ω

/-- Flip coordinate `j` of `ω ∈ {0,1}^d`. -/
def flipAt {d : ℕ} (j : Fin d) (ω : Fin d → Bool) : Fin d → Bool :=
  Function.update ω j (!ω j)

theorem flipAt_involutive {d : ℕ} (j : Fin d) : Function.Involutive (flipAt (d := d) j) := by
  intro ω
  funext k
  by_cases h : k = j
  · subst h; simp [flipAt]
  · simp [flipAt, h]

/-- **Assouad's lemma** (Assouad 1983; Tsybakov 2009, Thm 2.12 / Lemma 2.12).
Let `P_ω`, `ω ∈ {0,1}^d`, be probability mass functions on a finite set `Y`.  If
`δ ≤ 1 - TV(P_ω, P_ω')` whenever `ω, ω'` differ in exactly one coordinate, then every estimator
`ψ : Y → {0,1}^d` has some `ω` with Hamming risk at least `(d/2) δ`.  (The maximum over `ω` is at
least the average over `ω`, and the per-coordinate bound is Le Cam's `le_cam_two_point`.) -/
theorem assouad_hypercube {d : ℕ} {Y : Type*} [Fintype Y]
    (P : (Fin d → Bool) → Y → ℝ) (_hP0 : ∀ ω y, 0 ≤ P ω y) (hP1 : ∀ ω, ∑ y, P ω y = 1)
    (δ : ℝ) (hδ : ∀ ω j, δ ≤ 1 - finTV (P ω) (P (flipAt j ω)))
    (ψ : Y → (Fin d → Bool)) :
    ∃ ω, (d : ℝ) / 2 * δ ≤ hammingRisk P ψ ω := by
  classical
  -- coordinate-wise risk
  let A : Fin d → (Fin d → Bool) → ℝ := fun j ω =>
    ∑ y, P ω y * (if ψ y j = ω j then 0 else 1)
  have hsplit : ∀ ω, hammingRisk P ψ ω = ∑ j, A j ω := by
    intro ω
    simp only [hammingRisk, hamming, A]
    simp_rw [Finset.mul_sum]
    rw [Finset.sum_comm]
  -- pair each vertex with its neighbour in direction j
  have hpair : ∀ j ω, δ ≤ A j ω + A j (flipAt j ω) := by
    intro j ω
    let φ : Y → ℝ := fun y => if ψ y j = ω j then 1 else 0
    have hφ0 : ∀ y, 0 ≤ φ y := fun y => by simp only [φ]; split_ifs <;> norm_num
    have hφ1 : ∀ y, φ y ≤ 1 := fun y => by simp only [φ]; split_ifs <;> norm_num
    have hlc := le_cam_two_point (p := P ω) (q := P (flipAt j ω)) (φ := φ)
      (hP1 ω) (hP1 _) hφ0 hφ1
    have e1 : ∑ y, (1 - φ y) * P ω y = A j ω := by
      refine Finset.sum_congr rfl fun y _ => ?_
      simp only [φ]; split_ifs <;> ring
    have e2 : ∑ y, φ y * P (flipAt j ω) y = A j (flipAt j ω) := by
      refine Finset.sum_congr rfl fun y _ => ?_
      have hflip : flipAt j ω j = !ω j := by simp [flipAt]
      simp only [φ, hflip]
      cases h1 : ψ y j <;> cases h2 : ω j <;> simp
    have := hδ ω j
    linarith
  -- sum over the cube
  have hj : ∀ j, (Fintype.card (Fin d → Bool) : ℝ) * δ / 2 ≤ ∑ ω, A j ω := by
    intro j
    have hsw : ∑ ω, A j (flipAt j ω) = ∑ ω, A j ω :=
      Equiv.sum_comp (flipAt_involutive j).toPerm (fun ω => A j ω)
    have : (Fintype.card (Fin d → Bool) : ℝ) * δ ≤ ∑ ω, (A j ω + A j (flipAt j ω)) := by
      have := Finset.sum_le_sum (s := Finset.univ) (fun ω _ => hpair j ω)
      simpa using this
    rw [Finset.sum_add_distrib, hsw] at this
    linarith
  have htot : (Fintype.card (Fin d → Bool) : ℝ) * ((d : ℝ) / 2 * δ) ≤
      ∑ ω, hammingRisk P ψ ω := by
    simp_rw [hsplit]
    rw [Finset.sum_comm]
    have := Finset.sum_le_sum (s := (Finset.univ : Finset (Fin d))) (fun j _ => hj j)
    simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at this
    nlinarith [this]
  by_contra hcon
  push Not at hcon
  have hcard : (0 : ℝ) < Fintype.card (Fin d → Bool) := by
    exact_mod_cast Fintype.card_pos
  have : ∑ ω, hammingRisk P ψ ω < ∑ _ω : Fin d → Bool, ((d : ℝ) / 2 * δ) :=
    Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty (fun ω _ => hcon ω)
  simp only [Finset.sum_const, Finset.card_univ, nsmul_eq_mul] at this
  linarith

/-! ### `n`-sample Le Cam bound and the `1/Δ²` sample wall -/

/-- `n`-sample Le Cam + Pinsker + KL tensorization: for `p, q` on a finite set with `q x > 0`
wherever `p x ≠ 0`, any test `φ` of the `n`-fold product laws satisfies
`1 - √(n KL(p ‖ q) / 2) ≤ ∑ (1 - φ) p^{⊗n} + ∑ φ q^{⊗n}`.  Uses `finKL_iid`. -/
theorem lecam_iid_pinsker {α : Type*} [Fintype α] (n : ℕ) {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (habs : ∀ x, p x ≠ 0 → 0 < q x)
    {φ : (Fin n → α) → ℝ} (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1) :
    1 - Real.sqrt ((n : ℝ) * finKL p q / 2) ≤
      ∑ x, (1 - φ x) * iidLaw n p x + ∑ x, φ x * iidLaw n q x := by
  have hkl := finKL_iid n hp0 hp habs
  have habs' : ∀ x, iidLaw n p x ≠ 0 → 0 < iidLaw n q x := by
    intro xs hxs
    unfold iidLaw at hxs ⊢
    exact Finset.prod_pos fun i _ => habs (xs i) fun h0 =>
      hxs (Finset.prod_eq_zero (Finset.mem_univ i) h0)
  have := lecam_pinsker_kl (p := iidLaw n p) (q := iidLaw n q) (φ := φ)
    (iidLaw_nonneg n hp0) (iidLaw_nonneg n hq0) (iidLaw_sum_eq_one n hp)
    (iidLaw_sum_eq_one n hq) habs' hφ0 hφ1
  rwa [hkl] at this

/-- Sample-size wall (a consequence of Le Cam + Pinsker + KL tensorization).
If `KL(p ‖ q) ≤ κ Δ²` with `κ, Δ > 0` and a test of the `n`-fold product laws has type I error plus type II error (the SUM, not each)
`∑ (1 - φ) p^{⊗n} + ∑ φ q^{⊗n} ≤ 1/2`, then `n ≥ 1 / (2 κ Δ²)`. -/
theorem kl_sample_wall {α : Type*} [Fintype α] (n : ℕ) {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (hp : ∑ x, p x = 1) (hq : ∑ x, q x = 1)
    (habs : ∀ x, p x ≠ 0 → 0 < q x)
    {κ Δ : ℝ} (hκ : 0 < κ) (hΔ : 0 < Δ) (hkl : finKL p q ≤ κ * Δ ^ 2)
    {φ : (Fin n → α) → ℝ} (hφ0 : ∀ x, 0 ≤ φ x) (hφ1 : ∀ x, φ x ≤ 1)
    (herr : ∑ x, (1 - φ x) * iidLaw n p x + ∑ x, φ x * iidLaw n q x ≤ 1 / 2) :
    1 / (2 * (κ * Δ ^ 2)) ≤ (n : ℝ) := by
  have hmain := lecam_iid_pinsker n hp0 hq0 hp hq habs hφ0 hφ1 (φ := φ)
  have hden : 0 < κ * Δ ^ 2 := mul_pos hκ (pow_pos hΔ 2)
  have hhalf : (1 / 2 : ℝ) ≤ Real.sqrt ((n : ℝ) * finKL p q / 2) := by linarith
  have hsq : (1 / 2 : ℝ) ^ 2 ≤ (n : ℝ) * finKL p q / 2 :=
    (Real.le_sqrt' (by norm_num)).mp hhalf
  have hn0 : (0 : ℝ) ≤ n := Nat.cast_nonneg n
  have hle : (n : ℝ) * finKL p q ≤ (n : ℝ) * (κ * Δ ^ 2) := mul_le_mul_of_nonneg_left hkl hn0
  rw [div_le_iff₀ (by positivity)]
  nlinarith

end Formal.Stats.FanoLeCam
