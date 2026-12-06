import Formal.Geometry.SpectralGraph
import Mathlib.Data.Fin.Tuple.Sort
import Mathlib.Analysis.SpecialFunctions.Sqrt
import Mathlib.Tactic

/-!
# Cheeger inequalities for a finite weighted graph (variational `λ₂`)

For a symmetric nonnegative weight matrix `w : Fin n → Fin n → ℝ` this module proves the
two-sided Cheeger inequality
`λ₂ / 2 ≤ h ≤ √(2 λ₂)`
(Alon–Milman 1985; Dodziuk 1984; Chung 1997, Theorem 2.2), where

* `h = cheegerConst w` is the conductance `inf { cut(S)/vol(S) | 0 < vol S, 2 vol S ≤ vol V }`, and
* `λ₂ = lambda2 w` is the infimum of the Rayleigh quotient `E(x)/∑ d_i x_i²` over vectors `x`
  with `∑ d_i x_i = 0` and `∑ d_i x_i² > 0`.

`lambda2` is a *variational* definition. That it coincides with the second-smallest eigenvalue of
the normalized Laplacian (Courant–Fischer) is not formalized here and is not needed for the
inequalities. The hard direction uses a weighted median shift, a positive/negative part split,
a sort of the vertices and the sweep lemma `Formal.Geometry.SpectralGraph.cheeger_coarea_sweep`.
-/

namespace Formal.Geometry.SpectralCheeger

open scoped BigOperators

noncomputable section

variable {n : ℕ}

/-- Weighted degree `d_i = ∑_j w_{ij}`. -/
def deg (w : Fin n → Fin n → ℝ) (i : Fin n) : ℝ := ∑ j, w i j

/-- Volume `vol(S) = ∑_{i ∈ S} d_i`. -/
def vol (w : Fin n → Fin n → ℝ) (S : Finset (Fin n)) : ℝ := ∑ i ∈ S, deg w i

/-- Cut weight `cut(S) = ∑_{i ∈ S} ∑_{j ∉ S} w_{ij}`. -/
def cutW (w : Fin n → Fin n → ℝ) (S : Finset (Fin n)) : ℝ := ∑ i ∈ S, ∑ j ∈ Sᶜ, w i j

/-- Dirichlet energy `E(x) = (1/2) ∑_{i,j} w_{ij} (x_i - x_j)²`. -/
def energy (w : Fin n → Fin n → ℝ) (x : Fin n → ℝ) : ℝ :=
  (1 / 2) * ∑ i, ∑ j, w i j * (x i - x j) ^ 2

/-- Degree-weighted squared norm `∑_i d_i x_i²`. -/
def dnorm (w : Fin n → Fin n → ℝ) (x : Fin n → ℝ) : ℝ := ∑ i, deg w i * (x i) ^ 2

/-- The set of Rayleigh quotients of vectors orthogonal to the degree vector. -/
def rayleighSet (w : Fin n → Fin n → ℝ) : Set ℝ :=
  {r | ∃ x : Fin n → ℝ, ∑ i, deg w i * x i = 0 ∧ 0 < dnorm w x ∧ r = energy w x / dnorm w x}

/-- Variational second eigenvalue of the normalized Laplacian:
`λ₂ = inf { E(x) / ∑ d x² | ∑ d x = 0, ∑ d x² > 0 }`. -/
def lambda2 (w : Fin n → Fin n → ℝ) : ℝ := sInf (rayleighSet w)

/-- The set of conductances `cut(S)/vol(S)` of sets with `0 < vol S ≤ vol(V)/2`. -/
def condSet (w : Fin n → Fin n → ℝ) : Set ℝ :=
  {r | ∃ S : Finset (Fin n), 0 < vol w S ∧ 2 * vol w S ≤ vol w Finset.univ ∧
    r = cutW w S / vol w S}

/-- The Cheeger constant (edge expansion / conductance) of the weighted graph. -/
def cheegerConst (w : Fin n → Fin n → ℝ) : ℝ := sInf (condSet w)

/-- The degree-centred cut indicator `1/vol(S)` on `S`, `-1/vol(Sᶜ)` off `S`. -/
def cutVec (w : Fin n → Fin n → ℝ) (S : Finset (Fin n)) : Fin n → ℝ :=
  fun i => if i ∈ S then 1 / vol w S else -(1 / vol w Sᶜ)

section helpers

variable (w : Fin n → Fin n → ℝ)

lemma deg_nonneg (hw_nn : ∀ i j, 0 ≤ w i j) (i : Fin n) : 0 ≤ deg w i :=
  Finset.sum_nonneg fun j _ => hw_nn i j

lemma energy_nonneg (hw_nn : ∀ i j, 0 ≤ w i j) (x : Fin n → ℝ) : 0 ≤ energy w x :=
  mul_nonneg (by norm_num) (Finset.sum_nonneg fun i _ =>
    Finset.sum_nonneg fun j _ => mul_nonneg (hw_nn i j) (sq_nonneg _))

lemma dnorm_nonneg (hw_nn : ∀ i j, 0 ≤ w i j) (x : Fin n → ℝ) : 0 ≤ dnorm w x :=
  Finset.sum_nonneg fun i _ => mul_nonneg (deg_nonneg w hw_nn i) (sq_nonneg _)

lemma cutW_nonneg (hw_nn : ∀ i j, 0 ≤ w i j) (S : Finset (Fin n)) : 0 ≤ cutW w S :=
  Finset.sum_nonneg fun i _ => Finset.sum_nonneg fun j _ => hw_nn i j

lemma vol_compl_add (S : Finset (Fin n)) : vol w Sᶜ + vol w S = vol w Finset.univ :=
  Finset.sum_compl_add_sum S (deg w)

lemma vol_eq_ite (S : Finset (Fin n)) :
    vol w S = ∑ i, if i ∈ S then deg w i else 0 := by
  unfold vol
  rw [Finset.sum_ite_mem, Finset.univ_inter]

lemma cutW_eq_ite (S : Finset (Fin n)) :
    cutW w S = ∑ i, ∑ j, if i ∈ S ∧ j ∉ S then w i j else 0 := by
  unfold cutW
  symm
  have hG : ∀ i : Fin n, (∑ j, if i ∈ S ∧ j ∉ S then w i j else 0) =
      if i ∈ S then ∑ j ∈ Sᶜ, w i j else 0 := by
    intro i
    by_cases hi : i ∈ S
    · simp only [hi, true_and, ite_true]
      rw [← Finset.sum_filter]
      apply Finset.sum_congr _ (fun _ _ => rfl)
      ext j; simp
    · simp [hi]
  simp_rw [hG]
  rw [Finset.sum_ite_mem, Finset.univ_inter]

end helpers

lemma sum_perm2 (σ : Equiv.Perm (Fin n)) (F : Fin n → Fin n → ℝ) :
    ∑ i, ∑ j, F (σ i) (σ j) = ∑ i, ∑ j, F i j := by
  calc ∑ i, ∑ j, F (σ i) (σ j) = ∑ i, ∑ j, F (σ i) j :=
        Finset.sum_congr rfl fun i _ => Equiv.sum_comp σ (fun j => F (σ i) j)
    _ = ∑ i, ∑ j, F i j := Equiv.sum_comp σ (fun a => ∑ j, F a j)

/-- Sweep step for a nonnegative vector in arbitrary vertex order: if the conductance-type
inequality `φ vol(S) ≤ cut(S)` holds for every vertex set `S` on which `h` is positive, and `h`
vanishes somewhere, then `(φ²/2) ∑ d h² ≤ E(h)`. The vertices are sorted by `h` and
`SpectralGraph.cheeger_coarea_sweep` is applied. -/
theorem sweep_nonneg_small (w : Fin n → Fin n → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i)
    (h : Fin n → ℝ) (hh : ∀ i, 0 ≤ h i) (hzero : ∃ i0, h i0 = 0) {φ : ℝ} (hφ : 0 ≤ φ)
    (hS : ∀ S : Finset (Fin n), (∀ i ∈ S, 0 < h i) → φ * vol w S ≤ cutW w S)
    (hD : 0 < dnorm w h) :
    φ ^ 2 / 2 * dnorm w h ≤ energy w h := by
  obtain ⟨i0, hi0⟩ := hzero
  rcases n with _ | m
  · exact i0.elim0
  set σ : Equiv.Perm (Fin (m + 1)) := Tuple.sort (fun i => -h i) with hσ
  have hmono : Monotone ((fun i => -h i) ∘ σ) := Tuple.monotone_sort _
  have hanti : ∀ i j : Fin (m + 1), i ≤ j → h (σ j) ≤ h (σ i) := by
    intro i j hij
    have := hmono hij
    simp only [Function.comp] at this
    linarith
  let w' : Fin (m + 1) → Fin (m + 1) → ℝ := fun i j => w (σ i) (σ j)
  let f : Fin (m + 1) → ℝ := fun i => h (σ i)
  have hdeg' : ∀ i, ∑ j, w' i j = deg w (σ i) := fun i =>
    Equiv.sum_comp σ (fun j => w (σ i) j)
  have hD' : ∑ i, (∑ j, w' i j) * (f i) ^ 2 = dnorm w h := by
    unfold dnorm
    calc ∑ i, (∑ j, w' i j) * (f i) ^ 2 = ∑ i, deg w (σ i) * (h (σ i)) ^ 2 :=
          Finset.sum_congr rfl fun i _ => by rw [hdeg' i]
      _ = ∑ i, deg w i * (h i) ^ 2 := Equiv.sum_comp σ (fun i => deg w i * (h i) ^ 2)
  have hE' : (1 / 2) * ∑ i, ∑ j, w' i j * (f i - f j) ^ 2 = energy w h := by
    unfold energy
    congr 1
    exact sum_perm2 σ (fun i j => w i j * (h i - h j) ^ 2)
  have hlast : f (Fin.last m) = 0 := by
    have h1 : h (σ (Fin.last m)) ≤ h (σ (σ.symm i0)) := hanti (σ.symm i0) (Fin.last m)
      (Fin.le_last _)
    rw [Equiv.apply_symm_apply, hi0] at h1
    exact le_antisymm h1 (hh _)
  have hsweep : ∀ k : Fin m, f k.succ < f k.castSucc →
      φ * (∑ i : Fin (m + 1), if i.val ≤ k.val then ∑ j : Fin (m + 1), w' i j else 0) ≤
        ∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
          if i.val ≤ k.val ∧ k.val < j.val then w' i j else 0 := by
    intro k hlt
    let S : Finset (Fin (m + 1)) := Finset.univ.filter (fun x => (σ.symm x).val ≤ k.val)
    have hmem : ∀ i, σ i ∈ S ↔ i.val ≤ k.val := by
      intro i; simp [S]
    have hpos : ∀ x ∈ S, 0 < h x := by
      intro x hx
      have hx' : (σ.symm x).val ≤ k.val := by simpa [S] using hx
      have hle : σ.symm x ≤ k.castSucc := by
        rw [Fin.le_def]; simpa using hx'
      have h1 := hanti _ _ hle
      rw [Equiv.apply_symm_apply] at h1
      have h2 : 0 ≤ h (σ k.succ) := hh _
      have h3 : h (σ k.succ) < h (σ k.castSucc) := hlt
      linarith
    have key := hS S hpos
    have hvol : vol w S = ∑ i : Fin (m + 1), if i.val ≤ k.val then ∑ j, w' i j else 0 := by
      rw [vol_eq_ite]
      rw [← Equiv.sum_comp σ (fun x => if x ∈ S then deg w x else 0)]
      apply Finset.sum_congr rfl
      intro i _
      by_cases hi : i.val ≤ k.val
      · simp [(hmem i).mpr hi, hi, hdeg']
      · simp [mt (hmem i).mp hi, hi]
    have hcut : cutW w S = ∑ i : Fin (m + 1), ∑ j : Fin (m + 1),
        if i.val ≤ k.val ∧ k.val < j.val then w' i j else 0 := by
      rw [cutW_eq_ite]
      rw [← sum_perm2 σ (fun x y => if x ∈ S ∧ y ∉ S then w x y else 0)]
      apply Finset.sum_congr rfl
      intro i _
      apply Finset.sum_congr rfl
      intro j _
      have e1 := hmem i
      have e2 := hmem j
      by_cases hc : i.val ≤ k.val ∧ k.val < j.val
      · have : σ i ∈ S ∧ σ j ∉ S := ⟨e1.mpr hc.1, fun hj => by
          have := e2.mp hj; omega⟩
        simp [this, hc, w']
      · have : ¬ (σ i ∈ S ∧ σ j ∉ S) := by
          rintro ⟨a, b⟩
          apply hc
          refine ⟨e1.mp a, ?_⟩
          by_contra hjk
          exact b (e2.mpr (by omega))
        simp [this, hc]
    rw [hvol, hcut] at key
    exact key
  have hfnn : ∀ i, 0 ≤ f i := fun i => hh _
  have hD'' : 0 < ∑ i, (∑ j, w' i j) * (f i) ^ 2 := by rw [hD']; exact hD
  have hres := SpectralGraph.cheeger_coarea_sweep w' (fun i j => hw_nn _ _)
    (fun i j => hw_sym _ _) f hfnn (fun i j hij => hanti i j hij) hlast hφ hD'' hsweep
  rw [hE', hD'] at hres
  exact (le_div_iff₀ hD).mp hres

/-- Weighted median: for nonnegative weights `d` there is a level `c` such that both
`{f > c}` and `{f < c}` carry at most half of the total weight. -/
lemma exists_median (d f : Fin n → ℝ) (hd : ∀ i, 0 ≤ d i) (hne : Nonempty (Fin n)) :
    ∃ c : ℝ, 2 * ∑ i ∈ Finset.univ.filter (fun i => c < f i), d i ≤ ∑ i, d i ∧
      2 * ∑ i ∈ Finset.univ.filter (fun i => f i < c), d i ≤ ∑ i, d i := by
  classical
  set V := ∑ i, d i with hV
  have hV0 : 0 ≤ V := Finset.sum_nonneg fun i _ => hd i
  let T : Finset ℝ := (Finset.univ.image f).filter
    (fun t => V ≤ 2 * ∑ i ∈ Finset.univ.filter (fun i => f i ≤ t), d i)
  have hTne : T.Nonempty := by
    obtain ⟨i1, _, hi1⟩ := Finset.exists_max_image Finset.univ f
      ⟨Classical.arbitrary (Fin n), Finset.mem_univ _⟩
    refine ⟨f i1, Finset.mem_filter.mpr ⟨Finset.mem_image_of_mem f (Finset.mem_univ _), ?_⟩⟩
    have : Finset.univ.filter (fun i => f i ≤ f i1) = Finset.univ := by
      ext i; simp only [Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
      exact hi1 i (Finset.mem_univ _)
    rw [this]; linarith
  set c := T.min' hTne with hc
  have hcT : c ∈ T := Finset.min'_mem T hTne
  have hc_prop : V ≤ 2 * ∑ i ∈ Finset.univ.filter (fun i => f i ≤ c), d i :=
    (Finset.mem_filter.mp hcT).2
  refine ⟨c, ?_, ?_⟩
  · have h := Finset.sum_filter_add_sum_filter_not Finset.univ (fun i => f i ≤ c) d
    simp only [not_le] at h
    linarith
  · by_contra hcon
    push Not at hcon
    set A := Finset.univ.filter (fun i => f i < c) with hA
    have hAne : A.Nonempty := by
      by_contra hemp
      rw [Finset.not_nonempty_iff_eq_empty] at hemp
      rw [hemp] at hcon
      simp at hcon
      linarith
    obtain ⟨i1, hi1A, hi1max⟩ := Finset.exists_max_image A f hAne
    have hi1c : f i1 < c := by simpa [A] using hi1A
    have hset : Finset.univ.filter (fun i => f i ≤ f i1) = A := by
      ext i
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, A]
      constructor
      · intro hi; linarith
      · intro hi
        exact hi1max i (by simpa [A] using hi)
    have htT : f i1 ∈ T := by
      refine Finset.mem_filter.mpr ⟨Finset.mem_image_of_mem f (Finset.mem_univ _), ?_⟩
      rw [hset]; linarith
    have := Finset.min'_le T _ htT
    linarith

lemma pq_ineq (a b : ℝ) :
    (max a 0 - max b 0) ^ 2 + (max (-a) 0 - max (-b) 0) ^ 2 ≤ (a - b) ^ 2 := by
  rcases le_total a 0 with ha | ha <;> rcases le_total b 0 with hb | hb
  · rw [max_eq_right ha, max_eq_right hb, max_eq_left (by linarith : (0:ℝ) ≤ -a),
      max_eq_left (by linarith : (0:ℝ) ≤ -b)]
    nlinarith
  · rw [max_eq_right ha, max_eq_left hb, max_eq_left (by linarith : (0:ℝ) ≤ -a),
      max_eq_right (by linarith : -b ≤ 0)]
    nlinarith
  · rw [max_eq_left ha, max_eq_right hb, max_eq_right (by linarith : -a ≤ 0),
      max_eq_left (by linarith : (0:ℝ) ≤ -b)]
    nlinarith
  · rw [max_eq_left ha, max_eq_left hb, max_eq_right (by linarith : -a ≤ 0),
      max_eq_right (by linarith : -b ≤ 0)]
    nlinarith

/-- A nonnegative vector supported on a set of volume at most `vol V / 2`. -/
theorem small_support_bound (w : Fin n → Fin n → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i) {φ : ℝ} (hφ : 0 ≤ φ)
    (hcond : ∀ S : Finset (Fin n), 0 < vol w S → 2 * vol w S ≤ vol w Finset.univ →
      φ * vol w S ≤ cutW w S)
    (h : Fin n → ℝ) (hh : ∀ i, 0 ≤ h i)
    (hsupp : 2 * ∑ i ∈ Finset.univ.filter (fun i => 0 < h i), deg w i ≤ vol w Finset.univ)
    (hV : 0 < vol w Finset.univ) :
    φ ^ 2 / 2 * dnorm w h ≤ energy w h := by
  by_cases hD : 0 < dnorm w h
  · apply sweep_nonneg_small w hw_nn hw_sym h hh _ hφ _ hD
    · by_contra hno
      push Not at hno
      have hall : Finset.univ.filter (fun i => 0 < h i) = Finset.univ := by
        ext i
        simp only [Finset.mem_filter, Finset.mem_univ, true_and, iff_true]
        exact lt_of_le_of_ne (hh i) (Ne.symm (hno i))
      rw [hall] at hsupp
      change 2 * vol w Finset.univ ≤ vol w Finset.univ at hsupp
      linarith
    · intro S hS
      have hsub : S ⊆ Finset.univ.filter (fun i => 0 < h i) := fun i hi => by
        simp only [Finset.mem_filter, Finset.mem_univ, true_and]; exact hS i hi
      have hle : vol w S ≤ ∑ i ∈ Finset.univ.filter (fun i => 0 < h i), deg w i :=
        Finset.sum_le_sum_of_subset_of_nonneg hsub (fun i _ _ => deg_nonneg w hw_nn i)
      by_cases hvS : 0 < vol w S
      · exact hcond S hvS (by linarith)
      · have : vol w S ≤ 0 := not_lt.mp hvS
        have := mul_nonpos_of_nonneg_of_nonpos hφ this
        linarith [cutW_nonneg w hw_nn S]
  · have hD0 : dnorm w h = 0 := le_antisymm (not_lt.mp hD) (dnorm_nonneg w hw_nn h)
    rw [hD0, mul_zero]
    exact energy_nonneg w hw_nn h

/-- Core of the hard direction: for every vector orthogonal to the degrees,
`(φ²/2) ∑ d f² ≤ E(f)` whenever `φ` is a lower bound for the conductance of all sets of
at most half volume. -/
theorem cheeger_core (w : Fin n → Fin n → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i) {φ : ℝ} (hφ : 0 ≤ φ)
    (hcond : ∀ S : Finset (Fin n), 0 < vol w S → 2 * vol w S ≤ vol w Finset.univ →
      φ * vol w S ≤ cutW w S)
    (f : Fin n → ℝ) (horth : ∑ i, deg w i * f i = 0) (hD : 0 < dnorm w f) :
    φ ^ 2 / 2 * dnorm w f ≤ energy w f := by
  have hne : Nonempty (Fin n) := by
    rcases Nat.eq_zero_or_pos n with h0 | hpos
    · subst h0; simp [dnorm] at hD
    · exact ⟨⟨0, hpos⟩⟩
  have hdeg_nn := deg_nonneg w hw_nn
  have hVpos : 0 < vol w Finset.univ := by
    by_contra hneg
    have hV0 : vol w Finset.univ ≤ 0 := not_lt.mp hneg
    have hzero : ∀ i, deg w i = 0 := fun i => by
      have := Finset.single_le_sum (f := deg w) (fun i _ => hdeg_nn i) (Finset.mem_univ i)
      have h2 : deg w i ≤ 0 := le_trans this hV0
      exact le_antisymm h2 (hdeg_nn i)
    have : dnorm w f = 0 := Finset.sum_eq_zero fun i _ => by rw [hzero i, zero_mul]
    linarith
  obtain ⟨c, hc1, hc2⟩ := exists_median (deg w) f hdeg_nn hne
  set V := vol w Finset.univ with hVdef
  let g : Fin n → ℝ := fun i => f i - c
  let p : Fin n → ℝ := fun i => max (g i) 0
  let q : Fin n → ℝ := fun i => max (-(g i)) 0
  have hp_nn : ∀ i, 0 ≤ p i := fun i => le_max_right _ _
  have hq_nn : ∀ i, 0 ≤ q i := fun i => le_max_right _ _
  have hp_supp : Finset.univ.filter (fun i => 0 < p i) =
      Finset.univ.filter (fun i => c < f i) := by
    ext i; simp [p, g, sub_pos]
  have hq_supp : Finset.univ.filter (fun i => 0 < q i) =
      Finset.univ.filter (fun i => f i < c) := by
    ext i; simp [q, g, sub_pos]
  have hpb := small_support_bound w hw_nn hw_sym hφ hcond p hp_nn
    (by rw [hp_supp]; exact hc1) hVpos
  have hqb := small_support_bound w hw_nn hw_sym hφ hcond q hq_nn
    (by rw [hq_supp]; exact hc2) hVpos
  -- energies and norms of g
  have hEg : energy w g = energy w f := by
    unfold energy; congr 1
    refine Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ => ?_
    simp only [g]; ring
  have hDg : dnorm w g = dnorm w f + c ^ 2 * V := by
    unfold dnorm
    have h1 : ∀ i, deg w i * (g i) ^ 2 =
        deg w i * (f i) ^ 2 - 2 * c * (deg w i * f i) + c ^ 2 * deg w i := fun i => by
      simp only [g]; ring
    rw [Finset.sum_congr rfl (fun i _ => h1 i), Finset.sum_add_distrib, Finset.sum_sub_distrib,
      ← Finset.mul_sum, ← Finset.mul_sum, horth]
    simp [hVdef, vol]
  have hDpq : dnorm w g = dnorm w p + dnorm w q := by
    unfold dnorm
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [p, q]
    rcases le_total (g i) 0 with h | h
    · rw [max_eq_right h, max_eq_left (by linarith : (0:ℝ) ≤ -g i)]; ring
    · rw [max_eq_left h, max_eq_right (by linarith : -g i ≤ 0)]; ring
  have hEpq : energy w p + energy w q ≤ energy w g := by
    unfold energy
    rw [← mul_add]
    apply mul_le_mul_of_nonneg_left _ (by norm_num)
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun j _ => ?_
    rw [← mul_add]
    exact mul_le_mul_of_nonneg_left (pq_ineq (g i) (g j)) (hw_nn i j)
  have hK : 0 ≤ φ ^ 2 / 2 := by positivity
  have hc2V : 0 ≤ c ^ 2 * V := mul_nonneg (sq_nonneg c) hVpos.le
  have hmono : φ ^ 2 / 2 * dnorm w f ≤ φ ^ 2 / 2 * dnorm w g :=
    mul_le_mul_of_nonneg_left (by rw [hDg]; linarith) hK
  have hsplit : φ ^ 2 / 2 * dnorm w g = φ ^ 2 / 2 * dnorm w p + φ ^ 2 / 2 * dnorm w q := by
    rw [hDpq]; ring
  linarith

lemma rayleigh_bdd (w : Fin n → Fin n → ℝ) (hw_nn : ∀ i j, 0 ≤ w i j) :
    BddBelow (rayleighSet w) := by
  refine ⟨0, ?_⟩
  rintro r ⟨x, _, hD, rfl⟩
  exact div_nonneg (energy_nonneg w hw_nn x) hD.le

lemma cond_bdd (w : Fin n → Fin n → ℝ) (hw_nn : ∀ i j, 0 ≤ w i j) :
    BddBelow (condSet w) := by
  refine ⟨0, ?_⟩
  rintro r ⟨S, hS, _, rfl⟩
  exact div_nonneg (cutW_nonneg w hw_nn S) hS.le

/-- For a set `S` of positive volume at most half, the cut indicator is an admissible test
vector and its Rayleigh quotient is at most `2 cut(S)/vol(S)`. -/
lemma cut_vec_member (w : Fin n → Fin n → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i) (S : Finset (Fin n))
    (hvS : 0 < vol w S) (h2 : 2 * vol w S ≤ vol w Finset.univ) :
    energy w (cutVec w S) / dnorm w (cutVec w S) ∈ rayleighSet w ∧
      energy w (cutVec w S) / dnorm w (cutVec w S) ≤ 2 * (cutW w S / vol w S) := by
  have hcompl := vol_compl_add w S
  have hvSc : 0 < vol w Sᶜ := by linarith
  have key : (∑ i, deg w i * cutVec w S i = 0) ∧
      dnorm w (cutVec w S) = 1 / vol w S + 1 / vol w Sᶜ ∧
      energy w (cutVec w S) / dnorm w (cutVec w S) = cutW w S * (1 / vol w S + 1 / vol w Sᶜ) ∧
      energy w (cutVec w S) / dnorm w (cutVec w S) ≤
        2 * (cutW w S / min (vol w S) (vol w Sᶜ)) :=
    SpectralGraph.cut_indicator_rayleigh w hw_nn hw_sym S hvS hvSc
  obtain ⟨horth, hD, _, hle⟩ := key
  have hDpos : 0 < dnorm w (cutVec w S) := by
    rw [hD]; exact add_pos (by positivity) (by positivity)
  have hmin : min (vol w S) (vol w Sᶜ) = vol w S := min_eq_left (by linarith)
  rw [hmin] at hle
  exact ⟨⟨cutVec w S, horth, hDpos, rfl⟩, hle⟩

/-- **Easy direction of Cheeger's inequality.** If some set has positive volume at most half the
total volume, then `λ₂ / 2 ≤ h`. -/
theorem cheeger_easy (w : Fin n → Fin n → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i)
    (hex : ∃ S : Finset (Fin n), 0 < vol w S ∧ 2 * vol w S ≤ vol w Finset.univ) :
    lambda2 w / 2 ≤ cheegerConst w := by
  obtain ⟨S0, hS0, hS0'⟩ := hex
  have hne : (condSet w).Nonempty := ⟨_, S0, hS0, hS0', rfl⟩
  apply le_csInf hne
  rintro r ⟨S, hvS, h2, rfl⟩
  obtain ⟨hmem, hle⟩ := cut_vec_member w hw_nn hw_sym S hvS h2
  have h1 : lambda2 w ≤ _ := csInf_le (rayleigh_bdd w hw_nn) hmem
  linarith

/-- **Hard direction of Cheeger's inequality** (`h²/2 ≤ λ₂`, equivalently `h ≤ √(2 λ₂)`). -/
theorem cheeger_hard (w : Fin n → Fin n → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i)
    (hex : ∃ S : Finset (Fin n), 0 < vol w S ∧ 2 * vol w S ≤ vol w Finset.univ) :
    cheegerConst w ^ 2 / 2 ≤ lambda2 w ∧ cheegerConst w ≤ Real.sqrt (2 * lambda2 w) := by
  obtain ⟨S0, hS0, hS0'⟩ := hex
  have hne : (condSet w).Nonempty := ⟨_, S0, hS0, hS0', rfl⟩
  have hφ0 : 0 ≤ cheegerConst w := by
    apply le_csInf hne
    rintro r ⟨S, hvS, _, rfl⟩
    exact div_nonneg (cutW_nonneg w hw_nn S) hvS.le
  have hcond : ∀ S : Finset (Fin n), 0 < vol w S → 2 * vol w S ≤ vol w Finset.univ →
      cheegerConst w * vol w S ≤ cutW w S := by
    intro S hvS h2
    have h1 : cheegerConst w ≤ cutW w S / vol w S :=
      csInf_le (cond_bdd w hw_nn) ⟨S, hvS, h2, rfl⟩
    rwa [le_div_iff₀ hvS] at h1
  have hRne : (rayleighSet w).Nonempty :=
    ⟨_, (cut_vec_member w hw_nn hw_sym S0 hS0 hS0').1⟩
  have hhard : cheegerConst w ^ 2 / 2 ≤ lambda2 w := by
    apply le_csInf hRne
    rintro r ⟨x, horth, hD, rfl⟩
    rw [le_div_iff₀ hD]
    exact cheeger_core w hw_nn hw_sym hφ0 hcond x horth hD
  refine ⟨hhard, ?_⟩
  have hsq : cheegerConst w ^ 2 ≤ 2 * lambda2 w := by linarith
  exact le_trans (le_abs_self _) (Real.abs_le_sqrt hsq)

/-- **Cheeger's inequality** for a finite weighted graph (symmetric nonnegative weights),
with `λ₂` the variational second eigenvalue of the normalized Laplacian and `h` the
conductance constant: `λ₂ / 2 ≤ h ≤ √(2 λ₂)`. -/
theorem cheeger_inequality (w : Fin n → Fin n → ℝ)
    (hw_nn : ∀ i j, 0 ≤ w i j) (hw_sym : ∀ i j, w i j = w j i)
    (hex : ∃ S : Finset (Fin n), 0 < vol w S ∧ 2 * vol w S ≤ vol w Finset.univ) :
    lambda2 w / 2 ≤ cheegerConst w ∧ cheegerConst w ≤ Real.sqrt (2 * lambda2 w) :=
  ⟨cheeger_easy w hw_nn hw_sym hex, (cheeger_hard w hw_nn hw_sym hex).2⟩

end

end Formal.Geometry.SpectralCheeger
