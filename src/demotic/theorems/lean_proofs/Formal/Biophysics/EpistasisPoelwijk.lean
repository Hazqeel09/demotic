import Formal.Biophysics.Epistasis

/-!
# Poelwijk et al. (2011): two peaks force reciprocal sign epistasis (Boolean hypercube)

Formalizes, on `Genotype L = Fin L → Bool`, the theorem of Poelwijk, Tănase-Nicola, Kiviet and
Tans (J. Theor. Biol. 272 (2011) 141-144), "Reciprocal sign epistasis is a necessary condition
for multi-peaked fitness landscapes": a landscape with two distinct local maxima contains a
square (a pair of loci `i ≠ j` and a background `z`) with reciprocal sign epistasis.

Precise setting used here.
* `noNeutralEdges f`: `f` takes different values at any two genotypes at Hamming distance 1.
  This genericity assumption is needed: `neutral_edges_counterexample` proves it: `f = 10` on `0^3` and `1^3`,
  `f = 1` elsewhere has two strict local maxima and no reciprocal sign-epistatic square.
* Reciprocal sign epistasis at `(i, j, z)`: `Δ_i f(z) · Δ_i f(z ⊕ e_j) < 0` and
  `Δ_j f(z) · Δ_j f(z ⊕ e_i) < 0`, `i ≠ j`, where `Δ_i f(x) = f(x ⊕ e_i) - f(x)`.
* Local maximum: strict local maximum of `isStrictLocalMax` (all `L` neighbours strictly lower);
  with `noNeutralEdges` this is the same as a weak local maximum.

The proof is by strong induction on the dimension of a face (subcube) containing both maxima.
-/

namespace Formal.Biophysics.Epistasis

open Classical

variable {L : ℕ}

/-- Reciprocal sign epistasis at loci `i ≠ j` on the square through background `z`:
the effect of `i` changes sign when `j` is flipped, and vice versa. -/
def hasReciprocalSignEpistasisAt (f : Genotype L → ℝ) (i j : Fin L) (z : Genotype L) : Prop :=
  i ≠ j ∧ mutEffect f i z * mutEffect f i (flip z j) < 0 ∧
    mutEffect f j z * mutEffect f j (flip z i) < 0

/-- The landscape has a square with reciprocal sign epistasis. -/
def hasReciprocalSignEpistasis (f : Genotype L → ℝ) : Prop :=
  ∃ (i j : Fin L) (z : Genotype L), hasReciprocalSignEpistasisAt f i j z

/-- No two genotypes at Hamming distance 1 have equal fitness. -/
def noNeutralEdges (f : Genotype L → ℝ) : Prop := ∀ (x : Genotype L) (i : Fin L), f (flip x i) ≠ f x

/-- `z` lies in the face of the cube spanned by the loci `D` through `b`. -/
def inFace (b : Genotype L) (D : Finset (Fin L)) (z : Genotype L) : Prop := ∀ k, k ∉ D → z k = b k

/-- `z` is a strict local maximum for flips inside `D`. -/
def isPeakIn (f : Genotype L → ℝ) (D : Finset (Fin L)) (z : Genotype L) : Prop :=
  ∀ i ∈ D, f (flip z i) < f z

lemma flip_apply_self (x : Genotype L) (i : Fin L) : flip x i i = !x i := by
  simp [flip]

lemma flip_apply_ne (x : Genotype L) {i k : Fin L} (h : k ≠ i) : flip x i k = x k := by
  simp [flip, Function.update_of_ne h]

lemma flip_comm (x : Genotype L) (i j : Fin L) : flip (flip x i) j = flip (flip x j) i := by
  rcases eq_or_ne i j with rfl | hij
  · rfl
  · funext k
    by_cases hki : k = i
    · subst hki
      rw [flip_apply_ne _ hij, flip_apply_self, flip_apply_self]
      rw [flip_apply_ne _ hij]
    · by_cases hkj : k = j
      · subst hkj
        rw [flip_apply_self, flip_apply_ne _ hki, flip_apply_ne _ hki, flip_apply_self]
      · rw [flip_apply_ne _ hkj, flip_apply_ne _ hki, flip_apply_ne _ hki, flip_apply_ne _ hkj]

lemma inFace_flip {b : Genotype L} {D : Finset (Fin L)} {z : Genotype L} (hz : inFace b D z)
    {i : Fin L} (hi : i ∈ D) : inFace b D (flip z i) := by
  intro k hk
  have : k ≠ i := fun h => hk (h ▸ hi)
  rw [flip_apply_ne _ this, hz k hk]

lemma bool_eq_not_of_ne {a b : Bool} (h : a ≠ b) : b = !a := by
  cases a <;> cases b <;> simp_all

/-- Two peaks of `f` in the same face force a reciprocally sign-epistatic square
(strong induction on the dimension of the face). -/
theorem two_peaks_in_face_force_rse {f : Genotype L → ℝ} (hf : noNeutralEdges f) :
    ∀ (n : ℕ) (D : Finset (Fin L)), D.card = n → ∀ (b x y : Genotype L),
      inFace b D x → inFace b D y → isPeakIn f D x → isPeakIn f D y → x ≠ y →
        hasReciprocalSignEpistasis f := by
  intro n
  induction n using Nat.strong_induction_on with
  | _ n ih =>
  intro D hD b x y hxD hyD hxp hyp hne
  -- shrinking the face if the peaks agree on a locus of `D`
  have reduce : ∀ (x y : Genotype L), inFace b D x → inFace b D y → isPeakIn f D x →
      isPeakIn f D y → x ≠ y → ∀ k ∈ D, x k = y k → hasReciprocalSignEpistasis f := by
    intro x y hxD hyD hxp hyp hne k hk hxy
    refine ih (D.erase k).card (by rw [← hD]; exact Finset.card_erase_lt_of_mem hk)
      (D.erase k) rfl x x y (fun _ _ => rfl) ?_ (fun i hi => hxp i (Finset.mem_of_mem_erase hi))
      (fun i hi => hyp i (Finset.mem_of_mem_erase hi)) hne
    intro m hm
    by_cases hmk : m = k
    · subst hmk; exact hxy.symm
    · have hmD : m ∉ D := fun h => hm (Finset.mem_erase.mpr ⟨hmk, h⟩)
      rw [hyD m hmD, hxD m hmD]
  by_cases hagree : ∃ k ∈ D, x k = y k
  · obtain ⟨k, hk, hxy⟩ := hagree
    exact reduce x y hxD hyD hxp hyp hne k hk hxy
  push Not at hagree
  -- the peaks differ at every locus of `D`
  have hy_not : ∀ k ∈ D, y k = !x k := fun k hk => bool_eq_not_of_ne (hagree k hk)
  have hdiff_exists : ∃ k, x k ≠ y k := by
    by_contra hall; push Not at hall; exact hne (funext hall)
  obtain ⟨k0, hk0⟩ := hdiff_exists
  have hk0D : k0 ∈ D := by
    by_contra h; exact hk0 (by rw [hxD k0 h, hyD k0 h])
  have hcard : 1 ≤ D.card := Finset.card_pos.mpr ⟨k0, hk0D⟩
  have hcase : D.card = 1 ∨ D.card = 2 ∨ 3 ≤ D.card := by omega
  rcases hcase with h1 | h2 | h3
  · -- one-dimensional face: two adjacent peaks, impossible
    obtain ⟨k, hkD⟩ := Finset.card_eq_one.mp h1
    have hyk : y = flip x k := by
      funext m
      by_cases hm : m = k
      · subst hm; rw [flip_apply_self]; exact hy_not m (by rw [hkD]; simp)
      · rw [flip_apply_ne _ hm]
        have hmD : m ∉ D := by rw [hkD]; simpa using hm
        rw [hyD m hmD, hxD m hmD]
    have hkmem : k ∈ D := by rw [hkD]; simp
    have h1' := hxp k hkmem
    have h2' := hyp k hkmem
    have hfy : flip y k = x := by rw [hyk, flip_flip]
    rw [hfy] at h2'
    rw [← hyk] at h1'
    linarith
  · -- two-dimensional face: the antipodal peaks give reciprocal sign epistasis
    obtain ⟨i, j, hij, hDij⟩ := Finset.card_eq_two.mp h2
    have hiD : i ∈ D := by rw [hDij]; simp
    have hjD : j ∈ D := by rw [hDij]; simp
    have hy : y = flip (flip x i) j := by
      funext m
      by_cases hmj : m = j
      · subst hmj; rw [flip_apply_self, flip_apply_ne _ hij.symm]; exact hy_not m hjD
      · by_cases hmi : m = i
        · subst hmi; rw [flip_apply_ne _ hmj, flip_apply_self]; exact hy_not m hiD
        · rw [flip_apply_ne _ hmj, flip_apply_ne _ hmi]
          have hmD : m ∉ D := by rw [hDij]; simp [hmi, hmj]
          rw [hyD m hmD, hxD m hmD]
    have hy' : y = flip (flip x j) i := by rw [hy, flip_comm]
    refine ⟨i, j, x, hij, ?_, ?_⟩
    · apply mul_neg_of_neg_of_pos
      · unfold mutEffect; linarith [hxp i hiD]
      · unfold mutEffect
        have h := hyp i hiD
        have hfi : flip y i = flip x j := by rw [hy', flip_flip]
        rw [hfi] at h
        rw [← hy']
        linarith
    · apply mul_neg_of_neg_of_pos
      · unfold mutEffect; linarith [hxp j hjD]
      · unfold mutEffect
        have h := hyp j hjD
        have hfj : flip y j = flip x i := by rw [hy, flip_flip]
        rw [hfj] at h
        rw [← hy]
        linarith
  · -- at least three dimensions: a maximal third genotype produces a smaller face with two peaks
    -- helper: three distinct loci witness
    have third : ∀ i j : Fin L, ∃ m ∈ D, m ≠ i ∧ m ≠ j := by
      intro i j
      have hc : 1 ≤ ((D.erase i).erase j).card := by
        have a := Finset.pred_card_le_card_erase (s := D) (a := i)
        have c := Finset.pred_card_le_card_erase (s := D.erase i) (a := j)
        omega
      obtain ⟨m, hm⟩ := Finset.card_pos.mp hc
      simp only [Finset.mem_erase] at hm
      exact ⟨m, hm.2.2, hm.2.1, hm.1⟩
    have second : ∀ i : Fin L, ∃ m ∈ D, m ≠ i := by
      intro i
      obtain ⟨m, hm, h1, _⟩ := third i i
      exact ⟨m, hm, h1⟩
    -- key step: a maximizer `w` adjacent to the peak `x`
    have step : ∀ (x y : Genotype L), inFace b D x → inFace b D y → isPeakIn f D x →
        isPeakIn f D y → (∀ k ∈ D, y k = !x k) → ∀ (w : Genotype L) (i : Fin L), i ∈ D →
          inFace b D w → w = flip x i →
          (∀ z, inFace b D z → z ≠ x → z ≠ y → f z ≤ f w) → hasReciprocalSignEpistasis f := by
      intro x y hxD hyD hxp hyp hyn w i hiD hwD hw hmax
      have hiy : y i = !x i := hyn i hiD
      refine ih (D.erase i).card (by rw [← hD]; exact Finset.card_erase_lt_of_mem hiD)
        (D.erase i) rfl w w y (fun _ _ => rfl) ?_ ?_ (fun j hj => hyp j (Finset.mem_of_mem_erase hj)) ?_
      · intro m hm
        by_cases hmi : m = i
        · subst hmi; rw [hw, flip_apply_self, hiy]
        · have hmD : m ∉ D := fun h => hm (Finset.mem_erase.mpr ⟨hmi, h⟩)
          rw [hyD m hmD, hw, flip_apply_ne _ hmi, hxD m hmD]
      · intro j hj
        have hji : j ≠ i := (Finset.mem_erase.mp hj).1
        have hjD : j ∈ D := (Finset.mem_erase.mp hj).2
        have hfw : inFace b D (flip w j) := inFace_flip hwD hjD
        have hne_x : flip w j ≠ x := by
          intro h
          have := congrFun h j
          rw [flip_apply_self, hw, flip_apply_ne _ hji] at this
          cases hx : x j <;> simp [hx] at this
        have hne_y : flip w j ≠ y := by
          intro h
          obtain ⟨m, hmD, hmi, hmj⟩ := third i j
          have := congrFun h m
          rw [flip_apply_ne _ hmj, hw, flip_apply_ne _ hmi, hyn m hmD] at this
          cases hx : x m <;> simp [hx] at this
        exact lt_of_le_of_ne (hmax _ hfw hne_x hne_y) (hf w j)
      · intro h
        obtain ⟨m, hmD, hmi⟩ := second i
        have := congrFun h m
        rw [hw, flip_apply_ne _ hmi, hyn m hmD] at this
        cases hx : x m <;> simp [hx] at this
    -- the set of genotypes of the face other than `x`, `y`
    let S : Finset (Genotype L) := Finset.univ.filter (fun z => inFace b D z ∧ z ≠ x ∧ z ≠ y)
    have hSne : S.Nonempty := by
      refine ⟨flip x k0, ?_⟩
      simp only [S, Finset.mem_filter, Finset.mem_univ, true_and]
      refine ⟨inFace_flip hxD hk0D, ?_, ?_⟩
      · intro h
        have := congrFun h k0
        rw [flip_apply_self] at this
        cases hx : x k0 <;> simp [hx] at this
      · intro h
        obtain ⟨m, hmD, hmk⟩ := second k0
        have := congrFun h m
        rw [flip_apply_ne _ hmk, hy_not m hmD] at this
        cases hx : x m <;> simp [hx] at this
    obtain ⟨w, hwS, hwmax⟩ := Finset.exists_max_image S f hSne
    simp only [S, Finset.mem_filter, Finset.mem_univ, true_and] at hwS hwmax
    obtain ⟨hwD, hwx, hwy⟩ := hwS
    have hmax : ∀ z, inFace b D z → z ≠ x → z ≠ y → f z ≤ f w :=
      fun z hz hzx hzy => hwmax z ⟨hz, hzx, hzy⟩
    by_cases hwpeak : isPeakIn f D w
    · -- a third peak: it must agree with `x` somewhere, otherwise it equals `y`
      by_cases hag : ∃ k ∈ D, x k = w k
      · obtain ⟨k, hk, hxw⟩ := hag
        exact reduce x w hxD hwD hxp hwpeak hwx.symm k hk hxw
      · push Not at hag
        exfalso; apply hwy
        funext m
        by_cases hm : m ∈ D
        · rw [hy_not m hm, bool_eq_not_of_ne (hag m hm)]
        · rw [hwD m hm, hyD m hm]
    · -- not a peak: there is a strictly better neighbour, necessarily `x` or `y`
      unfold isPeakIn at hwpeak; push Not at hwpeak
      obtain ⟨i, hiD, hi⟩ := hwpeak
      have hlt : f w < f (flip w i) := lt_of_le_of_ne hi (fun h => hf w i h.symm)
      have hfi : inFace b D (flip w i) := inFace_flip hwD hiD
      by_cases hix : flip w i = x
      · exact step x y hxD hyD hxp hyp hy_not w i hiD hwD
          (by rw [← hix, flip_flip]) hmax
      · by_cases hiy : flip w i = y
        · have hyx : ∀ k ∈ D, x k = !y k := fun k hk => by rw [hy_not k hk]; simp
          exact step y x hyD hxD hyp hxp hyx w i hiD hwD (by rw [← hiy, flip_flip])
            (fun z hz hzy hzx => hmax z hz hzx hzy)
        · exact absurd (hmax _ hfi hix hiy) (not_le.mpr hlt)

/-- **Poelwijk et al. (2011), Boolean hypercube version.** If `f` has no two adjacent genotypes of
equal fitness and two distinct genotypes `x ≠ y` are strict local maxima, then some square has
reciprocal sign epistasis. -/
theorem two_peaks_force_reciprocal_sign_epistasis {f : Genotype L → ℝ} (hf : noNeutralEdges f)
    {x y : Genotype L} (hx : isStrictLocalMax f x) (hy : isStrictLocalMax f y) (hne : x ≠ y) :
    hasReciprocalSignEpistasis f :=
  two_peaks_in_face_force_rse hf _ Finset.univ rfl x x y (fun k hk => absurd (Finset.mem_univ k) hk)
    (fun k hk => absurd (Finset.mem_univ k) hk) (fun i _ => hx i) (fun i _ => hy i) hne


/-! ### The hypothesis "no neutral edges" cannot be dropped -/

/-- Integer-valued tie example on `Q_3`: fitness `10` at `000` and `111`, fitness `1` elsewhere. -/
def tieExample : Genotype 3 → ℤ := fun x => if x = (fun _ => false) ∨ x = (fun _ => true) then 10 else 1

/-- The landscape `tieExample` (cast to `ℝ`) has two distinct strict local maxima (`000` and `111`),
has neutral edges, and has NO reciprocal sign epistasis. So `noNeutralEdges` is necessary in
`two_peaks_force_reciprocal_sign_epistasis`. -/
theorem neutral_edges_counterexample :
    let f : Genotype 3 → ℝ := fun x => (tieExample x : ℝ)
    ¬ noNeutralEdges f ∧ isStrictLocalMax f (fun _ => false) ∧ isStrictLocalMax f (fun _ => true) ∧
      (fun _ => false : Genotype 3) ≠ (fun _ => true) ∧ ¬ hasReciprocalSignEpistasis f := by
  intro f
  have hmax0 : ∀ i : Fin 3, tieExample (flip (fun _ => false) i) < tieExample (fun _ => false) := by
    decide
  have hmax1 : ∀ i : Fin 3, tieExample (flip (fun _ => true) i) < tieExample (fun _ => true) := by
    decide
  have hnorse : ∀ (i j : Fin 3) (z : Genotype 3), ¬ (i ≠ j ∧
      (tieExample (flip z i) - tieExample z) *
          (tieExample (flip (flip z j) i) - tieExample (flip z j)) < 0 ∧
      (tieExample (flip z j) - tieExample z) *
          (tieExample (flip (flip z i) j) - tieExample (flip z i)) < 0) := by
    decide
  have htie : tieExample (flip (fun k : Fin 3 => decide (k = 0)) 1)
      = tieExample (fun k : Fin 3 => decide (k = 0)) := by decide
  refine ⟨?_, ?_, ?_, ?_, ?_⟩
  · intro h
    exact h (fun k : Fin 3 => decide (k = 0)) 1 (by simp only [f]; exact_mod_cast htie)
  · intro i; simp only [f]; exact_mod_cast hmax0 i
  · intro i; simp only [f]; exact_mod_cast hmax1 i
  · intro h
    have := congrFun h 0
    simp at this
  · rintro ⟨i, j, z, hij, h1, h2⟩
    refine hnorse i j z ⟨hij, ?_, ?_⟩
    · have : ((tieExample (flip z i) - tieExample z : ℤ) : ℝ) *
          ((tieExample (flip (flip z j) i) - tieExample (flip z j) : ℤ) : ℝ) < 0 := by
        simpa [mutEffect, f] using h1
      exact_mod_cast this
    · have : ((tieExample (flip z j) - tieExample z : ℤ) : ℝ) *
          ((tieExample (flip (flip z i) j) - tieExample (flip z i) : ℤ) : ℝ) < 0 := by
        simpa [mutEffect, f] using h2
      exact_mod_cast this

/-! ### The Dirichlet sandwich is attained -/

/-- For a pure interaction `f = χ_T` with `|T| ≥ 2`: `V_epi(f) = 1` and `E(f) - V(f) = |T| - 1`.
So the lower side `V_epi ≤ E - V` holds with equality for `|T| = 2`, and the upper side
`E - V ≤ (L - 1) V_epi` holds with equality for `T` = all `L` loci (`L ≥ 2`). -/
theorem sandwich_extremal (T : Finset (Fin L)) (hT : 2 ≤ T.card) :
    epistaticVar (walsh T) = 1 ∧
      dirichletEnergy (walsh T) - totalVar (walsh T) = (T.card : ℝ) - 1 := by
  have hc : ∀ S, walshCoeff (walsh T) S = if T = S then 1 else 0 := fun S => walsh_orthonormal T S
  have hTmem : T ∈ Finset.univ.filter (fun S : Finset (Fin L) => 2 ≤ S.card) := by simp [hT]
  constructor
  · unfold epistaticVar
    rw [Finset.sum_eq_single T]
    · simp [hc]
    · intro S _ hS; simp [hc, Ne.symm hS]
    · intro h; exact absurd hTmem h
  · rw [(spectral_dirichlet_epi_gap (walsh T)).2.1, Finset.sum_eq_single T]
    · simp [hc]
    · intro S _ hS; simp [hc, Ne.symm hS]
    · intro h; exact absurd hTmem h

end Formal.Biophysics.Epistasis
