import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Tactic

/-!
# Weighted-graph Laplacian identities, a cut-indicator Rayleigh quotient, and a sweep lemma

For symmetric nonnegative weights on `Fin n`:
1. `laplacian_quadratic_psd`: `∑_i x_i ∑_j w_{ij}(x_i - x_j) = (1/2) ∑_{i,j} w_{ij}(x_i - x_j)^2 ≥ 0`,
   with the zero-energy characterization.
2. `cut_indicator_rayleigh`: the degree-centred cut indicator `x_S` is orthogonal to `d`, has
   `∑ d x_S² = 1/vol(S) + 1/vol(Sᶜ)` and Rayleigh quotient `cut(S)(1/vol(S) + 1/vol(Sᶜ))`,
   which is `≤ 2 cut(S)/min(vol S, vol Sᶜ)`. (Test vector used for the easy Cheeger direction.)
3. `normalized_laplacian_le2`: `E(x) ≤ 2 ∑ d_i x_i²`, with equality iff `x_i + x_j = 0` on every
   positive-weight edge.
4. `rayleigh_edge_monotone`: `w ≤ w'` entrywise implies `E_w(x) ≤ E_{w'}(x)`.
5. `cheeger_coarea_sweep`: sweep lemma (discrete coarea + Cauchy–Schwarz): for a nonincreasing
   nonnegative `f` with `f_last = 0`, if `φ vol(S_k) ≤ cut(S_k)` for every prefix `S_k` at which
   `f` strictly drops, then `φ²/2 ≤ E(f)/∑ d f²`.
The Cheeger inequalities themselves (with `λ₂` and the Cheeger constant) are in
`Formal.Geometry.SpectralCheeger`.
-/

namespace Formal.Geometry.SpectralGraph

open scoped BigOperators

/-- **Theorem 1 (Laplacian quadratic form identity and zero-energy characterization).**
For symmetric nonnegative weights `w : Fin n → Fin n → ℝ`,
`∑ i, x i * (∑ j, w i j * (x i - x j)) = (1/2) * ∑ i, ∑ j, w i j * (x i - x j)^2 ≥ 0`,
and the energy vanishes iff `x i = x j` across every edge with `0 < w i j`. -/
theorem laplacian_quadratic_psd {n : ℕ} (w : Fin n → Fin n → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i) (x : Fin n → ℝ) :
    let E : ℝ := (1 / 2) * ∑ i : Fin n, ∑ j : Fin n, w i j * (x i - x j) ^ 2
    (∑ i : Fin n, x i * (∑ j : Fin n, w i j * (x i - x j))) = E ∧
      0 ≤ E ∧ (E = 0 ↔ ∀ i j : Fin n, 0 < w i j → x i = x j) := by
  intro E
  have h1 : ∑ i : Fin n, x i * (∑ j : Fin n, w i j * (x i - x j)) =
      ∑ i : Fin n, ∑ j : Fin n, w i j * x i * (x i - x j) := by
    apply Finset.sum_congr rfl
    intro i _
    rw [Finset.mul_sum]
    exact Finset.sum_congr rfl fun j _ => by ring
  have h2 : ∑ i : Fin n, ∑ j : Fin n, w i j * x i * (x i - x j) =
      ∑ i : Fin n, ∑ j : Fin n, w i j * x j * (x j - x i) := by
    rw [Finset.sum_comm]
    apply Finset.sum_congr rfl
    intro i _
    apply Finset.sum_congr rfl
    intro j _
    rw [hw_sym j i]
  have hdouble : 2 * (∑ i : Fin n, x i * (∑ j : Fin n, w i j * (x i - x j))) =
      ∑ i : Fin n, ∑ j : Fin n, w i j * (x i - x j) ^ 2 := by
    rw [h1]
    calc 2 * ∑ i : Fin n, ∑ j : Fin n, w i j * x i * (x i - x j)
        = (∑ i : Fin n, ∑ j : Fin n, w i j * x i * (x i - x j)) +
          (∑ i : Fin n, ∑ j : Fin n, w i j * x j * (x j - x i)) := by rw [← h2]; ring
      _ = ∑ i : Fin n, ∑ j : Fin n, (w i j * x i * (x i - x j) + w i j * x j * (x j - x i)) := by
          simp_rw [← Finset.sum_add_distrib]
      _ = ∑ i : Fin n, ∑ j : Fin n, w i j * (x i - x j) ^ 2 := by
          apply Finset.sum_congr rfl
          intro i _
          apply Finset.sum_congr rfl
          intro j _
          ring
  have hE_eq : (∑ i : Fin n, x i * (∑ j : Fin n, w i j * (x i - x j))) = E := by
    dsimp [E]; linarith
  have hterm_nn : ∀ i j : Fin n, 0 ≤ w i j * (x i - x j) ^ 2 := fun i j =>
    mul_nonneg (hw_nn i j) (sq_nonneg _)
  have hE_nn : 0 ≤ E := by
    dsimp [E]
    exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ =>
      Finset.sum_nonneg fun j _ => hterm_nn i j)
  refine ⟨hE_eq, hE_nn, ⟨?_, ?_⟩⟩
  · intro hE0 i j hwij
    have hsum0 : ∑ a : Fin n, ∑ b : Fin n, w a b * (x a - x b) ^ 2 = 0 := by
      dsimp [E] at hE0; linarith
    have hi0 := (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
      Finset.sum_nonneg fun b _ => hterm_nn a b).mp hsum0 i (Finset.mem_univ i)
    have hij0 := (Finset.sum_eq_zero_iff_of_nonneg fun b _ =>
      hterm_nn i b).mp hi0 j (Finset.mem_univ j)
    rcases mul_eq_zero.mp hij0 with hw0 | hsq0
    · linarith
    · exact sub_eq_zero.mp (sq_eq_zero_iff.mp hsq0)
  · intro hconst
    dsimp [E]
    have hsum0 : ∑ i : Fin n, ∑ j : Fin n, w i j * (x i - x j) ^ 2 = 0 := by
      apply Finset.sum_eq_zero
      intro i _
      apply Finset.sum_eq_zero
      intro j _
      rcases eq_or_lt_of_le (hw_nn i j) with hw0 | hwpos
      · rw [← hw0, zero_mul]
      · rw [hconst i j hwpos, sub_self, sq, mul_zero, mul_zero]
    rw [hsum0, mul_zero]

/-- **Theorem 2 (Rayleigh quotient of the degree-centred cut indicator).**
For symmetric nonnegative weights `w`, vertex degrees `d i = ∑ j, w i j`, and a cut `S` with
positive volumes `volS = ∑ i ∈ S, d i > 0` and `volSc = ∑ i ∈ Sᶜ, d i > 0`, the test vector
`xS i = if i ∈ S then 1 / volS else -1 / volSc` is orthogonal to `d` and achieves
`E(xS) / (∑ i, d i * (xS i)^2) = cut(S) * (1 / volS + 1 / volSc) ≤ 2 * (cut(S) / min volS volSc)`. -/
theorem cut_indicator_rayleigh {n : ℕ} (w : Fin n → Fin n → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i) (S : Finset (Fin n))
    (hvolS : 0 < ∑ i ∈ S, ∑ j : Fin n, w i j)
    (hvolSc : 0 < ∑ i ∈ Sᶜ, ∑ j : Fin n, w i j) :
    let d : Fin n → ℝ := fun i => ∑ j : Fin n, w i j
    let volS : ℝ := ∑ i ∈ S, d i
    let volSc : ℝ := ∑ i ∈ Sᶜ, d i
    let cutS : ℝ := ∑ i ∈ S, ∑ j ∈ Sᶜ, w i j
    let xS : Fin n → ℝ := fun i => if i ∈ S then 1 / volS else -(1 / volSc)
    let E : ℝ := (1 / 2) * ∑ i : Fin n, ∑ j : Fin n, w i j * (xS i - xS j) ^ 2
    let D : ℝ := ∑ i : Fin n, d i * (xS i) ^ 2
    (∑ i : Fin n, d i * xS i) = 0 ∧
      D = 1 / volS + 1 / volSc ∧
      E / D = cutS * (1 / volS + 1 / volSc) ∧
      E / D ≤ 2 * (cutS / min volS volSc) := by
  intro d volS volSc cutS xS E D
  have hS_ne : volS ≠ 0 := ne_of_gt hvolS
  have hSc_ne : volSc ≠ 0 := ne_of_gt hvolSc
  have hsplit_univ : ∀ f : Fin n → ℝ, ∑ i : Fin n, f i = (∑ i ∈ S, f i) + (∑ i ∈ Sᶜ, f i) := by
    intro f
    have h := Finset.sum_add_sum_compl S f
    linarith
  have horth : ∑ i : Fin n, d i * xS i = 0 := by
    rw [hsplit_univ]
    have h1 : ∑ i ∈ S, d i * xS i = 1 := by
      have hcongr : ∑ i ∈ S, d i * xS i = ∑ i ∈ S, d i * (1 / volS) :=
        Finset.sum_congr rfl fun i hi => by simp [xS, hi]
      rw [hcongr, ← Finset.sum_mul]
      have hne : ∑ i ∈ S, d i ≠ 0 := hS_ne
      change (∑ i ∈ S, d i) * (1 / (∑ i ∈ S, d i)) = 1
      field_simp [hne]
    have h2 : ∑ i ∈ Sᶜ, d i * xS i = -1 := by
      have hcongr : ∑ i ∈ Sᶜ, d i * xS i = ∑ i ∈ Sᶜ, d i * (-(1 / volSc)) :=
        Finset.sum_congr rfl fun i hi => by
          have hnot : i ∉ S := Finset.mem_compl.mp hi
          simp [xS, hnot]
      rw [hcongr, ← Finset.sum_mul]
      have hne : ∑ i ∈ Sᶜ, d i ≠ 0 := hSc_ne
      change (∑ i ∈ Sᶜ, d i) * (-(1 / (∑ i ∈ Sᶜ, d i))) = -1
      field_simp [hne]
    linarith
  have hD_eq : D = 1 / volS + 1 / volSc := by
    dsimp [D]
    rw [hsplit_univ]
    have h1 : ∑ i ∈ S, d i * (xS i) ^ 2 = 1 / volS := by
      have hcongr : ∑ i ∈ S, d i * (xS i) ^ 2 = ∑ i ∈ S, d i * (1 / volS) ^ 2 :=
        Finset.sum_congr rfl fun i hi => by simp [xS, hi]
      rw [hcongr, ← Finset.sum_mul]
      dsimp [volS]; field_simp [hS_ne]
    have h2 : ∑ i ∈ Sᶜ, d i * (xS i) ^ 2 = 1 / volSc := by
      have hcongr : ∑ i ∈ Sᶜ, d i * (xS i) ^ 2 = ∑ i ∈ Sᶜ, d i * (-(1 / volSc)) ^ 2 :=
        Finset.sum_congr rfl fun i hi => by
          have hnot : i ∉ S := Finset.mem_compl.mp hi
          simp [xS, hnot]
      rw [hcongr, ← Finset.sum_mul]
      dsimp [volSc]; field_simp [hSc_ne]
    linarith
  have hE_eq : E = cutS * (1 / volS + 1 / volSc) ^ 2 := by
    dsimp [E]
    have hinner : ∀ i : Fin n, ∑ j : Fin n, w i j * (xS i - xS j) ^ 2 =
        (∑ j ∈ S, w i j * (xS i - xS j) ^ 2) + (∑ j ∈ Sᶜ, w i j * (xS i - xS j) ^ 2) :=
      fun i => hsplit_univ _
    simp_rw [hinner]
    rw [hsplit_univ]
    have hSS : ∑ i ∈ S, (∑ j ∈ S, w i j * (xS i - xS j) ^ 2) = 0 :=
      Finset.sum_eq_zero fun i hi => Finset.sum_eq_zero fun j hj => by simp [xS, hi, hj]
    have hScSc : ∑ i ∈ Sᶜ, (∑ j ∈ Sᶜ, w i j * (xS i - xS j) ^ 2) = 0 :=
      Finset.sum_eq_zero fun i hi => Finset.sum_eq_zero fun j hj => by
        have h1 : i ∉ S := Finset.mem_compl.mp hi
        have h2 : j ∉ S := Finset.mem_compl.mp hj
        simp [xS, h1, h2]
    have hSSc : ∑ i ∈ S, (∑ j ∈ Sᶜ, w i j * (xS i - xS j) ^ 2) =
        cutS * (1 / volS + 1 / volSc) ^ 2 := by
      have hcongr : ∑ i ∈ S, (∑ j ∈ Sᶜ, w i j * (xS i - xS j) ^ 2) =
          ∑ i ∈ S, (∑ j ∈ Sᶜ, w i j * (1 / volS + 1 / volSc) ^ 2) := by
        apply Finset.sum_congr rfl
        intro i hi
        apply Finset.sum_congr rfl
        intro j hj
        have hnot : j ∉ S := Finset.mem_compl.mp hj
        simp only [xS, hi, hnot, ↓reduceIte]
        ring
      rw [hcongr]
      simp_rw [← Finset.sum_mul]
      rfl
    have hScS : ∑ i ∈ Sᶜ, (∑ j ∈ S, w i j * (xS i - xS j) ^ 2) =
        cutS * (1 / volS + 1 / volSc) ^ 2 := by
      rw [Finset.sum_comm]
      have hcongr : ∑ j ∈ S, (∑ i ∈ Sᶜ, w i j * (xS i - xS j) ^ 2) =
          ∑ j ∈ S, (∑ i ∈ Sᶜ, w j i * (1 / volS + 1 / volSc) ^ 2) := by
        apply Finset.sum_congr rfl
        intro j hj
        apply Finset.sum_congr rfl
        intro i hi
        have hnot : i ∉ S := Finset.mem_compl.mp hi
        simp only [xS, hj, hnot, ↓reduceIte, hw_sym i j]
        ring
      rw [hcongr]
      simp_rw [← Finset.sum_mul]
      rfl
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib, hSS, hScSc, hSSc, hScS]
    ring
  have hD_pos : 0 < D := by
    rw [hD_eq]
    exact add_pos (div_pos one_pos hvolS) (div_pos one_pos hvolSc)
  have hquot : E / D = cutS * (1 / volS + 1 / volSc) := by
    rw [hE_eq, hD_eq]
    have hne : 1 / volS + 1 / volSc ≠ 0 := ne_of_gt (by rw [← hD_eq]; exact hD_pos)
    field_simp [hne]
  refine ⟨horth, hD_eq, hquot, ?_⟩
  rw [hquot]
  have hcut_nn : 0 ≤ cutS :=
    Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => hw_nn i j
  have hmin_pos : 0 < min volS volSc := lt_min hvolS hvolSc
  have hinv1 : 1 / volS ≤ 1 / min volS volSc :=
    one_div_le_one_div_of_le hmin_pos (min_le_left _ _)
  have hinv2 : 1 / volSc ≤ 1 / min volS volSc :=
    one_div_le_one_div_of_le hmin_pos (min_le_right _ _)
  have hmul : cutS * (1 / volS + 1 / volSc) ≤ cutS * (2 / min volS volSc) := by
    apply mul_le_mul_of_nonneg_left _ hcut_nn
    have h2 : 1 / min volS volSc + 1 / min volS volSc = 2 / min volS volSc := by ring
    linarith
  have hrhs : cutS * (2 / min volS volSc) = 2 * (cutS / min volS volSc) := by ring
  linarith

/-- **Theorem 3 (Normalized Laplacian Spectral Ceiling `λ_max ≤ 2` and Bipartite Rigidity).**
For symmetric nonnegative weights `w` with degrees `d i = ∑ j, w i j`:
`E(x) = (1/2) ∑_{i,j} w_{ij} (x_i - x_j)^2 ≤ 2 ∑_i d_i x_i^2`,
with equality iff `x_i + x_j = 0` on every edge with `0 < w_{ij}`. -/
theorem normalized_laplacian_le2 {n : ℕ} (w : Fin n → Fin n → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i) (x : Fin n → ℝ) :
    let d : Fin n → ℝ := fun i => ∑ j : Fin n, w i j
    let E : ℝ := (1 / 2) * ∑ i : Fin n, ∑ j : Fin n, w i j * (x i - x j) ^ 2
    E ≤ 2 * ∑ i : Fin n, d i * (x i) ^ 2 ∧
      (E = 2 * ∑ i : Fin n, d i * (x i) ^ 2 ↔ ∀ i j : Fin n, 0 < w i j → x i + x j = 0) := by
  intro d E
  have hD_sym : 2 * ∑ i : Fin n, d i * (x i) ^ 2 =
      ∑ i : Fin n, ∑ j : Fin n, w i j * ((x i) ^ 2 + (x j) ^ 2) := by
    have h1 : ∑ i : Fin n, d i * (x i) ^ 2 = ∑ i : Fin n, ∑ j : Fin n, w i j * (x i) ^ 2 := by
      apply Finset.sum_congr rfl
      intro i _
      dsimp [d]; rw [Finset.sum_mul]
    have h2 : ∑ i : Fin n, ∑ j : Fin n, w i j * (x i) ^ 2 =
        ∑ i : Fin n, ∑ j : Fin n, w i j * (x j) ^ 2 := by
      rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by rw [hw_sym j i]
    rw [h1]
    calc 2 * ∑ i : Fin n, ∑ j : Fin n, w i j * (x i) ^ 2
        = (∑ i : Fin n, ∑ j : Fin n, w i j * (x i) ^ 2) +
          (∑ i : Fin n, ∑ j : Fin n, w i j * (x j) ^ 2) := by rw [← h2]; ring
      _ = ∑ i : Fin n, ∑ j : Fin n, w i j * ((x i) ^ 2 + (x j) ^ 2) := by
          simp_rw [← Finset.sum_add_distrib]
          exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have hgap : 2 * ∑ i : Fin n, d i * (x i) ^ 2 - E =
      (1 / 2) * ∑ i : Fin n, ∑ j : Fin n, w i j * (x i + x j) ^ 2 := by
    rw [hD_sym]
    dsimp [E]
    have halg : (∑ i : Fin n, ∑ j : Fin n, w i j * ((x i) ^ 2 + (x j) ^ 2)) -
        (1 / 2) * (∑ i : Fin n, ∑ j : Fin n, w i j * (x i - x j) ^ 2) =
        (1 / 2) * ∑ i : Fin n, ∑ j : Fin n,
          (2 * (w i j * ((x i) ^ 2 + (x j) ^ 2)) - w i j * (x i - x j) ^ 2) := by
      simp_rw [Finset.sum_sub_distrib, ← Finset.mul_sum]; ring
    rw [halg]
    congr 1
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => by ring
  have hterm_nn : ∀ i j : Fin n, 0 ≤ w i j * (x i + x j) ^ 2 := fun i j =>
    mul_nonneg (hw_nn i j) (sq_nonneg _)
  have hgap_nn : 0 ≤ (1 / 2) * ∑ i : Fin n, ∑ j : Fin n, w i j * (x i + x j) ^ 2 :=
    mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ =>
      Finset.sum_nonneg fun j _ => hterm_nn i j)
  refine ⟨by linarith, ⟨?_, ?_⟩⟩
  · intro heq i j hwij
    have hsum0 : ∑ a : Fin n, ∑ b : Fin n, w a b * (x a + x b) ^ 2 = 0 := by linarith
    have hi0 := (Finset.sum_eq_zero_iff_of_nonneg fun a _ =>
      Finset.sum_nonneg fun b _ => hterm_nn a b).mp hsum0 i (Finset.mem_univ i)
    have hij0 := (Finset.sum_eq_zero_iff_of_nonneg fun b _ =>
      hterm_nn i b).mp hi0 j (Finset.mem_univ j)
    rcases mul_eq_zero.mp hij0 with hw0 | hsq0
    · linarith
    · exact sq_eq_zero_iff.mp hsq0
  · intro hbip
    have hsum0 : ∑ i : Fin n, ∑ j : Fin n, w i j * (x i + x j) ^ 2 = 0 := by
      apply Finset.sum_eq_zero
      intro i _
      apply Finset.sum_eq_zero
      intro j _
      rcases eq_or_lt_of_le (hw_nn i j) with hw0 | hwpos
      · rw [← hw0, zero_mul]
      · rw [hbip i j hwpos, sq, mul_zero, mul_zero]
    linarith

/-- **Theorem 4 (Rayleigh Edge-Weight Monotonicity).**
Increasing any nonnegative edge weights (`0 ≤ w i j ≤ w' i j`) monotonically increases the
Laplacian quadratic energy `E_w(x) ≤ E_{w'}(x)` for every vector `x`. -/
theorem rayleigh_edge_monotone {n : ℕ} (w w' : Fin n → Fin n → ℝ)
    (hle : ∀ i j, w i j ≤ w' i j) (x : Fin n → ℝ) :
    (1 / 2) * ∑ i : Fin n, ∑ j : Fin n, w i j * (x i - x j) ^ 2 ≤
      (1 / 2) * ∑ i : Fin n, ∑ j : Fin n, w' i j * (x i - x j) ^ 2 := by
  apply mul_le_mul_of_nonneg_left _ (by norm_num)
  exact Finset.sum_le_sum fun i _ => Finset.sum_le_sum fun j _ =>
    mul_le_mul_of_nonneg_right (hle i j) (sq_nonneg _)

/-- **Theorem 5 (Sweep lemma via discrete coarea and Cauchy–Schwarz).**
Let `w : Fin (m + 1) → Fin (m + 1) → ℝ` be symmetric nonnegative weights with degrees
`d i = ∑ j, w i j`. Let `f : Fin (m + 1) → ℝ` be nonnegative, nonincreasing
(`i ≤ j → f j ≤ f i`), with `f (Fin.last m) = 0` and `0 < ∑ i, d i * (f i)^2`.
If every prefix sweep cut `S_k = {i | i.val ≤ k}` (`k < m`) at which `f` strictly drops
(`f (k+1) < f k`) satisfies, for `φ ≥ 0`,
`φ * (∑ i with i.val ≤ k, d i) ≤ ∑ i with i.val ≤ k, ∑ j with k < j.val, w i j`,
then the Rayleigh quotient satisfies the lower bound
`φ^2 / 2 ≤ ((1 / 2) * ∑ i, ∑ j, w i j * (f i - f j)^2) / (∑ i, d i * (f i)^2)`. -/
theorem cheeger_coarea_sweep {m : ℕ} (w : Fin (m + 1) → Fin (m + 1) → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i)
    (f : Fin (m + 1) → ℝ) (hf_nn : ∀ i, 0 ≤ f i)
    (hf_anti : ∀ i j : Fin (m + 1), i ≤ j → f j ≤ f i)
    (hf_last : f (Fin.last m) = 0)
    {φ : ℝ} (hφ : 0 ≤ φ)
    (hD_pos : 0 < ∑ i : Fin (m + 1), (∑ j : Fin (m + 1), w i j) * (f i) ^ 2)
    (hsweep : ∀ k : Fin m, f k.succ < f k.castSucc →
      φ * (∑ i : Fin (m + 1), if i.val ≤ k.val then ∑ j : Fin (m + 1), w i j else 0) ≤
        ∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
          if i.val ≤ k.val ∧ k.val < j.val then w i j else 0) :
    φ ^ 2 / 2 ≤
      ((1 / 2) * ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (f i - f j) ^ 2) /
        (∑ i : Fin (m + 1), (∑ j : Fin (m + 1), w i j) * (f i) ^ 2) := by
  let d : Fin (m + 1) → ℝ := fun i => ∑ j : Fin (m + 1), w i j
  let gap : Fin m → ℝ := fun k => (f k.castSucc) ^ 2 - (f k.succ) ^ 2
  have hgap_nn : ∀ k : Fin m, 0 ≤ gap k := by
    intro k
    dsimp [gap]
    have hle : f k.succ ≤ f k.castSucc := hf_anti k.castSucc k.succ (Fin.castSucc_le_succ k)
    have hsq : (f k.succ) ^ 2 ≤ (f k.castSucc) ^ 2 :=
      pow_le_pow_left₀ (hf_nn k.succ) hle 2
    linarith
  -- Telescoping helper: for any a ≤ b in Fin (m+1), f a^2 - f b^2 = ∑ k with a ≤ k < b, gap k
  have hteles : ∀ a b : Fin (m + 1), a ≤ b →
      (f a) ^ 2 - (f b) ^ 2 = ∑ k : Fin m, if a.val ≤ k.val ∧ k.val < b.val then gap k else 0 := by
    intro a b hab
    have hnat : ∀ t : ℕ, ∀ (ht : a.val + t < m + 1),
        (f a) ^ 2 - (f ⟨a.val + t, ht⟩) ^ 2 =
          ∑ k : Fin m, if a.val ≤ k.val ∧ k.val < a.val + t then gap k else 0 := by
      intro t
      induction t with
      | zero =>
        intro ht
        have ha : (⟨a.val + 0, ht⟩ : Fin (m + 1)) = a := Fin.ext (Nat.add_zero _)
        rw [ha, sub_self]
        symm
        apply Finset.sum_eq_zero
        intro k _
        simp only [Nat.add_zero, ite_eq_right_iff]
        intro ⟨h1, h2⟩
        omega
      | succ t ih =>
        intro ht
        have ht0 : a.val + t < m + 1 := by omega
        have hk_lt : a.val + t < m := by omega
        let k0 : Fin m := ⟨a.val + t, hk_lt⟩
        have hstep := ih ht0
        have hcast : k0.castSucc = ⟨a.val + t, ht0⟩ := Fin.ext rfl
        have hsucc : k0.succ = ⟨a.val + (t + 1), ht⟩ := Fin.ext rfl
        have hsplit : (∑ k : Fin m, if a.val ≤ k.val ∧ k.val < a.val + (t + 1) then gap k else 0) =
            (∑ k : Fin m, if a.val ≤ k.val ∧ k.val < a.val + t then gap k else 0) + gap k0 := by
          have hadd : ∀ k : Fin m,
              (if a.val ≤ k.val ∧ k.val < a.val + (t + 1) then gap k else 0) =
              (if a.val ≤ k.val ∧ k.val < a.val + t then gap k else 0) +
                (if k = k0 then gap k else 0) := by
            intro k
            by_cases hk : k = k0
            · subst hk
              have h1 : a.val ≤ k0.val ∧ k0.val < a.val + (t + 1) := by dsimp [k0]; omega
              have h2 : ¬(k0.val < a.val + t) := by dsimp [k0]; omega
              simp [h1, h2]
            · have hne : k.val ≠ a.val + t := fun heq => hk (Fin.ext heq)
              have hiff : (a.val ≤ k.val ∧ k.val < a.val + (t + 1)) ↔
                  (a.val ≤ k.val ∧ k.val < a.val + t) := by omega
              simp [hk, hiff]
          simp_rw [hadd, Finset.sum_add_distrib]
          simp
        rw [hsplit, ← hstep]
        dsimp [gap]
        rw [hcast, hsucc]
        ring
    have hd : a.val + (b.val - a.val) = b.val := Nat.add_sub_of_le hab
    have hlt : a.val + (b.val - a.val) < m + 1 := by rw [hd]; exact b.isLt
    have hres := hnat (b.val - a.val) hlt
    have hb_eq : (⟨a.val + (b.val - a.val), hlt⟩ : Fin (m + 1)) = b := Fin.ext hd
    rw [hb_eq] at hres
    simpa [hd] using hres
  -- Coarea 1: ∑ i, d i * (f i)^2 = ∑ k : Fin m, gap k * vol(S_k)
  have hcoarea_vol : ∑ i : Fin (m + 1), d i * (f i) ^ 2 =
      ∑ k : Fin m, gap k * (∑ i : Fin (m + 1), if i.val ≤ k.val then d i else 0) := by
    have hfi : ∀ i : Fin (m + 1), (f i) ^ 2 = ∑ k : Fin m, if i.val ≤ k.val then gap k else 0 := by
      intro i
      have h := hteles i (Fin.last m) (Fin.le_last i)
      rw [hf_last, zero_pow (by norm_num), sub_zero] at h
      rw [h]
      apply Finset.sum_congr rfl
      intro k _
      simp
    calc ∑ i : Fin (m + 1), d i * (f i) ^ 2
        = ∑ i : Fin (m + 1), d i * (∑ k : Fin m, if i.val ≤ k.val then gap k else 0) :=
          Finset.sum_congr rfl fun i _ => by rw [hfi i]
      _ = ∑ i : Fin (m + 1), ∑ k : Fin m, (if i.val ≤ k.val then d i * gap k else 0) := by
          apply Finset.sum_congr rfl
          intro i _
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun k _ => by split_ifs <;> ring
      _ = ∑ k : Fin m, ∑ i : Fin (m + 1), (if i.val ≤ k.val then d i * gap k else 0) :=
          Finset.sum_comm
      _ = ∑ k : Fin m, gap k * (∑ i : Fin (m + 1), if i.val ≤ k.val then d i else 0) := by
          apply Finset.sum_congr rfl
          intro k _
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun i _ => by split_ifs <;> ring
  -- Coarea 2: ∑_{i < j} w i j * (f i^2 - f j^2) = ∑ k : Fin m, gap k * cut(S_k)
  have hcoarea_cut : (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
      if i.val < j.val then w i j * ((f i) ^ 2 - (f j) ^ 2) else 0) =
      ∑ k : Fin m, gap k * (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
        if i.val ≤ k.val ∧ k.val < j.val then w i j else 0) := by
    have h1 : (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
        if i.val < j.val then w i j * ((f i) ^ 2 - (f j) ^ 2) else 0) =
        ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), ∑ k : Fin m,
          if i.val ≤ k.val ∧ k.val < j.val then gap k * w i j else 0 := by
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      by_cases hij : i.val < j.val
      · simp only [hij, ↓reduceIte]
        rw [hteles i j (le_of_lt hij), Finset.mul_sum]
        exact Finset.sum_congr rfl fun k _ => by split_ifs <;> ring
      · simp only [hij, ↓reduceIte]
        symm
        apply Finset.sum_eq_zero
        intro k _
        have hnot : ¬(i.val ≤ k.val ∧ k.val < j.val) := by omega
        simp [hnot]
    rw [h1]
    calc ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), ∑ k : Fin m,
          (if i.val ≤ k.val ∧ k.val < j.val then gap k * w i j else 0)
        = ∑ i : Fin (m + 1), ∑ k : Fin m, ∑ j : Fin (m + 1),
          (if i.val ≤ k.val ∧ k.val < j.val then gap k * w i j else 0) :=
          Finset.sum_congr rfl fun i _ => Finset.sum_comm
      _ = ∑ k : Fin m, ∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
          (if i.val ≤ k.val ∧ k.val < j.val then gap k * w i j else 0) := Finset.sum_comm
      _ = ∑ k : Fin m, gap k * (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
          if i.val ≤ k.val ∧ k.val < j.val then w i j else 0) := by
          apply Finset.sum_congr rfl
          intro k _
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro i _
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun j _ => by split_ifs <;> ring
  -- Combine with sweep-cut conductance hypothesis
  let D : ℝ := ∑ i : Fin (m + 1), d i * (f i) ^ 2
  let S_edge : ℝ := ∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
    if i.val < j.val then w i j * ((f i) ^ 2 - (f j) ^ 2) else 0
  have hphi_le : φ * D ≤ S_edge := by
    dsimp [D, S_edge]
    rw [hcoarea_vol, hcoarea_cut, Finset.mul_sum]
    apply Finset.sum_le_sum
    intro k _
    by_cases hlt : f k.succ < f k.castSucc
    · have hk := hsweep k hlt
      have hmul := mul_le_mul_of_nonneg_left hk (hgap_nn k)
      linarith
    · have hle : f k.castSucc ≤ f k.succ := not_lt.mp hlt
      have hge : f k.succ ≤ f k.castSucc := hf_anti k.castSucc k.succ (Fin.castSucc_le_succ k)
      have heq : f k.succ = f k.castSucc := le_antisymm hge hle
      have hg0 : gap k = 0 := by dsimp [gap]; rw [heq]; ring
      rw [hg0]
      simp
  -- Cauchy-Schwarz over pairs (i, j) with i < j
  let A_sum : ℝ := ∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
    if i.val < j.val then w i j * (f i - f j) ^ 2 else 0
  let B_sum : ℝ := ∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
    if i.val < j.val then w i j * (f i + f j) ^ 2 else 0
  have hCS : S_edge ^ 2 ≤ A_sum * B_sum := by
    let p_fn : Fin (m + 1) × Fin (m + 1) → ℝ := fun e =>
      if e.1.val < e.2.val then Real.sqrt (w e.1 e.2) * (f e.1 - f e.2) else 0
    let q_fn : Fin (m + 1) × Fin (m + 1) → ℝ := fun e =>
      if e.1.val < e.2.val then Real.sqrt (w e.1 e.2) * (f e.1 + f e.2) else 0
    have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin (m + 1) × Fin (m + 1)))
      p_fn q_fn
    have hS_eq : ∑ e : Fin (m + 1) × Fin (m + 1), p_fn e * q_fn e = S_edge := by
      rw [Fintype.sum_prod_type]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      dsimp [p_fn, q_fn]
      split_ifs with h
      · have hsq : Real.sqrt (w i j) * Real.sqrt (w i j) = w i j :=
          Real.mul_self_sqrt (hw_nn i j)
        calc Real.sqrt (w i j) * (f i - f j) * (Real.sqrt (w i j) * (f i + f j))
            = (Real.sqrt (w i j) * Real.sqrt (w i j)) * ((f i) ^ 2 - (f j) ^ 2) := by ring
          _ = w i j * ((f i) ^ 2 - (f j) ^ 2) := by rw [hsq]
      · ring
    have hA_eq : ∑ e : Fin (m + 1) × Fin (m + 1), (p_fn e) ^ 2 = A_sum := by
      rw [Fintype.sum_prod_type]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      dsimp [p_fn]
      split_ifs with h
      · rw [mul_pow, Real.sq_sqrt (hw_nn i j)]
      · ring
    have hB_eq : ∑ e : Fin (m + 1) × Fin (m + 1), (q_fn e) ^ 2 = B_sum := by
      rw [Fintype.sum_prod_type]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      dsimp [q_fn]
      split_ifs with h
      · rw [mul_pow, Real.sq_sqrt (hw_nn i j)]
      · ring
    rw [hS_eq, hA_eq, hB_eq] at hcs
    exact hcs
  -- Show A_sum = E(f) and B_sum ≤ 2 * D
  have hA_eq_E : A_sum = (1 / 2) * ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (f i - f j) ^ 2 := by
    have hswap : (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
        if j.val < i.val then w i j * (f i - f j) ^ 2 else 0) = A_sum := by
      rw [Finset.sum_comm]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      rw [hw_sym j i]
      split_ifs <;> ring
    have hfull : (∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (f i - f j) ^ 2) =
        A_sum + (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
          if j.val < i.val then w i j * (f i - f j) ^ 2 else 0) := by
      dsimp [A_sum]
      simp_rw [← Finset.sum_add_distrib]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      rcases lt_trichotomy i.val j.val with hlt | heq | hgt
      · have hnot : ¬(j.val < i.val) := by omega
        simp [hlt, hnot]
      · have hij : i = j := Fin.ext heq
        subst hij
        simp
      · have hnot : ¬(i.val < j.val) := by omega
        simp [hgt, hnot]
    linarith
  have hB_le : B_sum ≤ 2 * D := by
    have hpt : B_sum ≤ (1 / 2) * ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (f i + f j) ^ 2 := by
      have hswap : (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
          if j.val < i.val then w i j * (f i + f j) ^ 2 else 0) = B_sum := by
        rw [Finset.sum_comm]
        apply Finset.sum_congr rfl
        intro i _
        apply Finset.sum_congr rfl
        intro j _
        rw [hw_sym j i]
        split_ifs <;> ring
      have hle_full : B_sum + (∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
          if j.val < i.val then w i j * (f i + f j) ^ 2 else 0) ≤
          ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (f i + f j) ^ 2 := by
        dsimp [B_sum]
        simp_rw [← Finset.sum_add_distrib]
        apply Finset.sum_le_sum
        intro i _
        apply Finset.sum_le_sum
        intro j _
        rcases lt_trichotomy i.val j.val with hlt | heq | hgt
        · have hnot : ¬(j.val < i.val) := by omega
          simp [hlt, hnot]
        · have hij : i = j := Fin.ext heq
          subst hij
          simp [mul_nonneg (hw_nn i i) (sq_nonneg _)]
        · have hnot : ¬(i.val < j.val) := by omega
          simp [hgt, hnot]
      linarith
    have hnorm2 : (1 / 2) * ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (f i + f j) ^ 2 ≤ 2 * D := by
      have hsum_sq : (1 / 2) * ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (f i + f j) ^ 2 ≤
          ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * ((f i) ^ 2 + (f j) ^ 2) := by
        have hstep : ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (f i + f j) ^ 2 ≤
            ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (2 * ((f i) ^ 2 + (f j) ^ 2)) := by
          apply Finset.sum_le_sum
          intro i _
          apply Finset.sum_le_sum
          intro j _
          exact mul_le_mul_of_nonneg_left (by nlinarith [sq_nonneg (f i - f j)]) (hw_nn i j)
        have h2 : ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (2 * ((f i) ^ 2 + (f j) ^ 2)) =
            2 * ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * ((f i) ^ 2 + (f j) ^ 2) := by
          rw [Finset.mul_sum]
          apply Finset.sum_congr rfl
          intro i _
          rw [Finset.mul_sum]
          exact Finset.sum_congr rfl fun j _ => by ring
        linarith
      have h2D : ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * ((f i) ^ 2 + (f j) ^ 2) = 2 * D := by
        have h1 : ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (f i) ^ 2 = D := by
          dsimp [D, d]
          exact Finset.sum_congr rfl fun i _ => (Finset.sum_mul _ _ _).symm
        have h2 : ∑ i : Fin (m + 1), ∑ j : Fin (m + 1), w i j * (f j) ^ 2 = D := by
          rw [Finset.sum_comm]
          calc ∑ j : Fin (m + 1), ∑ i : Fin (m + 1), w i j * (f j) ^ 2
              = ∑ j : Fin (m + 1), ∑ i : Fin (m + 1), w j i * (f j) ^ 2 :=
                Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun i _ => by rw [hw_sym i j]
            _ = D := h1
        simp_rw [mul_add, Finset.sum_add_distrib]
        linarith
      linarith
    linarith
  have hA_nn : 0 ≤ A_sum := by
    rw [hA_eq_E]
    exact mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ =>
      Finset.sum_nonneg fun j _ => mul_nonneg (hw_nn i j) (sq_nonneg _))
  have hchain : (φ * D) ^ 2 ≤ A_sum * (2 * D) := by
    have hsq : (φ * D) ^ 2 ≤ S_edge ^ 2 :=
      pow_le_pow_left₀ (mul_nonneg hφ (le_of_lt hD_pos)) hphi_le 2
    have hAB : A_sum * B_sum ≤ A_sum * (2 * D) := mul_le_mul_of_nonneg_left hB_le hA_nn
    linarith
  rw [le_div_iff₀ hD_pos]
  rw [← hA_eq_E]
  nlinarith

end Formal.Geometry.SpectralGraph
