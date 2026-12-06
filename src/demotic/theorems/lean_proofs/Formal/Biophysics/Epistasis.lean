import Mathlib.Data.Fintype.Pi
import Mathlib.Data.Fintype.Powerset
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Analysis.SpecialFunctions.Sqrt

/-!
# Walsh–Hadamard Epistasis, Wild-Type Extrapolation Bias, and Spectral Ruggedness

Lean 4 / Mathlib formalization of harmonic-analytic identities on the Boolean genotype hypercube
`Q_L = Fin L → Bool`:

1. `walsh_parseval_additive_floor`: Walsh–Hadamard orthonormality, Fourier inversion, Parseval
   identity, and the `L^2` distance of `f` to any additive model
   `‖f - g‖² = V_epi(f) + (f̂(∅) - c_0)² + ∑_i (f̂({i}) - c_i)²`, so the best additive
   approximation error is `V_epi(f) = ∑_{|S| ≥ 2} f̂(S)^2`, attained exactly at
   `c_0 = f̂(∅)`, `c_i = f̂({i})`.
2. `wt_vs_bg_epistasis_penalty`: closed-form `L^2` error of the wild-type single-mutant additive
   predictor `g_WT(x) = f(0) + ∑_{i : x_i = true} (f(e_i) - f(0))`, namely `V_epi(f)` plus a
   nonnegative reference-bias term, equal to `k^2 - k + 2` on a pure `k`-way interaction.
3. `spectral_dirichlet_epi_gap`: Dirichlet edge energy `E(f) = ∑_S |S| f̂(S)^2` and the sandwich
   `V_epi ≤ E - V ≤ (L - 1) V_epi`; the extremal landscapes attaining each side are in
   `sandwich_extremal` (module `EpistasisPoelwijk`).
4. `dirichlet_sign_epistasis_cert`: a sign-epistasis-free locus `i` with step bound `M_i` has
   `I_i(f) ≤ (M_i / 2) |f̂({i})|`; a globally sign-epistasis-free landscape with Lipschitz
   constant `M` has `E(f) ≤ (M / 2) ∑_i |f̂({i})| ≤ (M √L / 2) √V_add`. Tightness is not claimed.
5. `multipeak_sign_epistasis`: if two strict local maxima `x, y` exist then every locus where they
   differ has (single-locus) sign epistasis, hence at least `d_H(x, y)` sign-epistatic loci. This
   is weaker than Poelwijk et al. (2011), which asserts RECIPROCAL sign epistasis; that theorem
   is proved in `Formal.Biophysics.EpistasisPoelwijk` (`two_peaks_force_reciprocal_sign_epistasis`).
   The theorem also records the `Q_2` characterization: two strict maxima iff an antipodal pair.
-/

namespace Formal.Biophysics.Epistasis

open Finset

/-! ### Boolean Hypercube & Walsh–Hadamard Basis -/

/-- Boolean genotype `x : Fin L → Bool`. -/
abbrev Genotype (L : ℕ) := Fin L → Bool

/-- Spin encoding of a single allele (`false ↦ +1`, `true ↦ -1`). -/
def spin (b : Bool) : ℝ := if b then -1 else 1

/-- Walsh–Hadamard character `χ_S(x) = ∏_{i ∈ S} spin(x i)`. -/
def walsh {L : ℕ} (S : Finset (Fin L)) (x : Genotype L) : ℝ :=
  ∏ i ∈ S, spin (x i)

/-- Single-locus mutation flipping bit `i`. -/
def flip {L : ℕ} (x : Genotype L) (i : Fin L) : Genotype L :=
  Function.update x i (!x i)

/-- Wild-type (all-`false`) genotype. -/
def wildType (L : ℕ) : Genotype L := fun _ => false

/-- Single-mutant genotype carrying only mutation `i`. -/
def singleMut {L : ℕ} (i : Fin L) : Genotype L := flip (wildType L) i

/-- Normalized Walsh–Hadamard (background-averaged Fourier) coefficient `f̂(S)`. -/
noncomputable def walshCoeff {L : ℕ} (f : Genotype L → ℝ) (S : Finset (Fin L)) : ℝ :=
  (∑ x : Genotype L, f x * walsh S x) / (2 : ℝ) ^ L

/-- Normalized `L^2` inner product `⟨f, g⟩ = 2^(-L) ∑_x f(x) g(x)`. -/
noncomputable def l2Inner {L : ℕ} (f g : Genotype L → ℝ) : ℝ :=
  (∑ x : Genotype L, f x * g x) / (2 : ℝ) ^ L

/-- Normalized `L^2` squared norm `‖f‖_2^2 = 2^(-L) ∑_x f(x)^2`. -/
noncomputable def l2NormSq {L : ℕ} (f : Genotype L → ℝ) : ℝ :=
  (∑ x : Genotype L, f x ^ 2) / (2 : ℝ) ^ L

/-- Single-mutant effect `Δ_i f(x) = f(flip x i) - f(x)`. -/
def mutEffect {L : ℕ} (f : Genotype L → ℝ) (i : Fin L) (x : Genotype L) : ℝ :=
  f (flip x i) - f x

/-- Locus-`i` influence `I_i(f) = (1 / (4 * 2^L)) ∑_x (f(flip x i) - f(x))^2`. -/
noncomputable def locusInfluence {L : ℕ} (f : Genotype L → ℝ) (i : Fin L) : ℝ :=
  (∑ x : Genotype L, mutEffect f i x ^ 2) / (4 * (2 : ℝ) ^ L)

/-- Normalized Dirichlet edge energy `E(f) = ∑_i I_i(f)`. -/
noncomputable def dirichletEnergy {L : ℕ} (f : Genotype L → ℝ) : ℝ :=
  ∑ i : Fin L, locusInfluence f i

/-- Total variance `V(f) = ∑_{S ≠ ∅} f̂(S)^2`. -/
noncomputable def totalVar {L : ℕ} (f : Genotype L → ℝ) : ℝ :=
  ∑ S ∈ (Finset.univ.filter (fun S : Finset (Fin L) => S ≠ ∅)), walshCoeff f S ^ 2

/-- Additive (order-1) variance `V_add(f) = ∑_i f̂({i})^2`. -/
noncomputable def additiveVar {L : ℕ} (f : Genotype L → ℝ) : ℝ :=
  ∑ i : Fin L, walshCoeff f {i} ^ 2

/-- Epistatic (order `≥ 2`) variance `V_epi(f) = ∑_{|S| ≥ 2} f̂(S)^2`. -/
noncomputable def epistaticVar {L : ℕ} (f : Genotype L → ℝ) : ℝ :=
  ∑ S ∈ (Finset.univ.filter (fun S : Finset (Fin L) => 2 ≤ S.card)), walshCoeff f S ^ 2

/-- Additive landscape `g(x) = c_0 + ∑_i c_i χ_{i}(x)`. -/
def additiveModel {L : ℕ} (c0 : ℝ) (c : Fin L → ℝ) (x : Genotype L) : ℝ :=
  c0 + ∑ i : Fin L, c i * spin (x i)

/-- Wild-type single-mutant additive extrapolation `g_WT(x) = f(0) + ∑_{i : x_i} (f(e_i) - f(0))`. -/
def wtAdditive {L : ℕ} (f : Genotype L → ℝ) (x : Genotype L) : ℝ :=
  f (wildType L) + ∑ i : Fin L, if x i then f (singleMut i) - f (wildType L) else 0

/-- Strict sign epistasis at locus `i`: there exist wild-type-at-`i` backgrounds with opposite
strict signs of `Δ_i f`. -/
def hasStrictSignEpistasis {L : ℕ} (f : Genotype L → ℝ) (i : Fin L) : Prop :=
  (∃ x : Genotype L, x i = false ∧ 0 < mutEffect f i x) ∧
  (∃ y : Genotype L, y i = false ∧ mutEffect f i y < 0)

/-- Sign-epistasis-free (monotone) locus `i`: `Δ_i f` never changes sign on `{x | x i = false}`. -/
def signEpistasisFreeAt {L : ℕ} (f : Genotype L → ℝ) (i : Fin L) : Prop :=
  (∀ x : Genotype L, x i = false → 0 ≤ mutEffect f i x) ∨
  (∀ x : Genotype L, x i = false → mutEffect f i x ≤ 0)

/-- Strict local maximum on the Hamming cube: strictly higher fitness than all `L` single mutants. -/
def isStrictLocalMax {L : ℕ} (f : Genotype L → ℝ) (x : Genotype L) : Prop :=
  ∀ i : Fin L, f (flip x i) < f x

/-! ### Core Lemmas on Bit-Flips and Walsh Characters -/

lemma spin_sq (b : Bool) : spin b ^ 2 = 1 := by cases b <;> simp [spin]

lemma spin_not (b : Bool) : spin (!b) = -spin b := by cases b <;> simp [spin]

lemma spin_false : spin false = 1 := rfl

lemma spin_true : spin true = -1 := rfl

lemma flip_invol {L : ℕ} (i : Fin L) : Function.Involutive (fun x : Genotype L => flip x i) := by
  intro x
  funext j
  unfold flip
  by_cases h : j = i
  · subst h; simp
  · simp [h]

lemma flip_flip {L : ℕ} (x : Genotype L) (i : Fin L) : flip (flip x i) i = x :=
  flip_invol i x

lemma walsh_sq {L : ℕ} (S : Finset (Fin L)) (x : Genotype L) : walsh S x ^ 2 = 1 := by
  unfold walsh
  rw [← Finset.prod_pow]
  exact Finset.prod_eq_one (fun i _ => spin_sq (x i))

lemma walsh_wildType {L : ℕ} (S : Finset (Fin L)) : walsh S (wildType L) = 1 := by
  unfold walsh wildType
  exact Finset.prod_eq_one (fun _ _ => spin_false)

lemma walsh_empty {L : ℕ} (x : Genotype L) : walsh (∅ : Finset (Fin L)) x = 1 := by
  simp [walsh]

lemma walsh_singleton {L : ℕ} (i : Fin L) (x : Genotype L) : walsh {i} x = spin (x i) := by
  simp [walsh]

lemma walsh_flip {L : ℕ} (S : Finset (Fin L)) (x : Genotype L) (i : Fin L) :
    walsh S (flip x i) = (if i ∈ S then -1 else 1) * walsh S x := by
  unfold walsh
  by_cases hi : i ∈ S
  · simp only [hi, ↓reduceIte]
    rw [← Finset.mul_prod_erase S _ hi, ← Finset.mul_prod_erase S _ hi]
    have hself : spin (flip x i i) = -spin (x i) := by
      unfold flip; simp [spin_not]
    have hother : ∏ j ∈ S.erase i, spin (flip x i j) = ∏ j ∈ S.erase i, spin (x j) := by
      refine Finset.prod_congr rfl (fun j hj => ?_)
      have hne : j ≠ i := (Finset.mem_erase.mp hj).1
      unfold flip; simp [hne]
    rw [hself, hother]; ring
  · simp only [hi, ↓reduceIte, one_mul]
    refine Finset.prod_congr rfl (fun j hj => ?_)
    have hne : j ≠ i := fun heq => hi (heq ▸ hj)
    unfold flip; simp [hne]

lemma walsh_mul {L : ℕ} (S T : Finset (Fin L)) (x : Genotype L) :
    walsh S x * walsh T x = walsh (symmDiff S T) x := by
  have hS : S = (S \ T) ∪ (S ∩ T) := (Finset.sdiff_union_inter S T).symm
  have hT : T = (T \ S) ∪ (S ∩ T) := by
    rw [Finset.inter_comm]; exact (Finset.sdiff_union_inter T S).symm
  have hSD : symmDiff S T = (S \ T) ∪ (T \ S) := by
    ext a; simp [Finset.mem_symmDiff]
  have hd1 : Disjoint (S \ T) (S ∩ T) := Finset.disjoint_sdiff_inter S T
  have hd2 : Disjoint (T \ S) (S ∩ T) := by
    rw [Finset.inter_comm]; exact Finset.disjoint_sdiff_inter T S
  have hd3 : Disjoint (S \ T) (T \ S) :=
    Finset.disjoint_left.mpr (fun _ h1 h2 => (Finset.mem_sdiff.mp h1).2 (Finset.mem_sdiff.mp h2).1)
  have hP1 : walsh S x = (∏ i ∈ S \ T, spin (x i)) * (∏ i ∈ S ∩ T, spin (x i)) := by
    unfold walsh; conv_lhs => rw [hS]; exact Finset.prod_union hd1
  have hP2 : walsh T x = (∏ i ∈ T \ S, spin (x i)) * (∏ i ∈ S ∩ T, spin (x i)) := by
    unfold walsh; conv_lhs => rw [hT]; exact Finset.prod_union hd2
  have hPSD : walsh (symmDiff S T) x = (∏ i ∈ S \ T, spin (x i)) * (∏ i ∈ T \ S, spin (x i)) := by
    unfold walsh; rw [hSD, Finset.prod_union hd3]
  have hinter : (∏ i ∈ S ∩ T, spin (x i)) * (∏ i ∈ S ∩ T, spin (x i)) = 1 := by
    rw [← Finset.prod_mul_distrib]
    exact Finset.prod_eq_one (fun i _ => by rw [← sq]; exact spin_sq (x i))
  rw [hP1, hP2, hPSD]
  calc (∏ i ∈ S \ T, spin (x i)) * (∏ i ∈ S ∩ T, spin (x i)) *
        ((∏ i ∈ T \ S, spin (x i)) * (∏ i ∈ S ∩ T, spin (x i)))
      = (∏ i ∈ S \ T, spin (x i)) * (∏ i ∈ T \ S, spin (x i)) *
        ((∏ i ∈ S ∩ T, spin (x i)) * (∏ i ∈ S ∩ T, spin (x i))) := by ring
    _ = (∏ i ∈ S \ T, spin (x i)) * (∏ i ∈ T \ S, spin (x i)) := by rw [hinter, mul_one]

lemma sum_walsh_eq_zero {L : ℕ} {S : Finset (Fin L)} (hS : S ≠ ∅) :
    ∑ x : Genotype L, walsh S x = 0 := by
  obtain ⟨i, hi⟩ := Finset.nonempty_iff_ne_empty.mpr hS
  have hinv := Fintype.sum_equiv (Equiv.ofBijective (fun x : Genotype L => flip x i)
    (flip_invol i).bijective) (fun x => walsh S (flip x i)) (fun x => walsh S x) (fun _ => rfl)
  have hneg : ∑ x : Genotype L, walsh S (flip x i) = -∑ x : Genotype L, walsh S x := by
    rw [← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl (fun x _ => ?_)
    rw [walsh_flip S x i]; simp [hi]
  linarith

lemma card_genotype (L : ℕ) : (Fintype.card (Genotype L) : ℝ) = (2 : ℝ) ^ L := by
  simp [Genotype]

lemma walsh_orthonormal {L : ℕ} (S T : Finset (Fin L)) :
    l2Inner (walsh S) (walsh T) = if S = T then 1 else 0 := by
  unfold l2Inner
  have hmul : ∑ x : Genotype L, walsh S x * walsh T x = ∑ x : Genotype L, walsh (symmDiff S T) x :=
    Finset.sum_congr rfl (fun x _ => walsh_mul S T x)
  rw [hmul]
  by_cases hST : S = T
  · subst hST
    simp only [symmDiff_self, Finset.bot_eq_empty, walsh_empty, Finset.sum_const,
      Finset.card_univ, nsmul_eq_mul, mul_one, card_genotype, ↓reduceIte]
    exact div_self (pow_ne_zero L two_ne_zero)
  · simp only [hST, ↓reduceIte]
    have hne : symmDiff S T ≠ ∅ := by
      intro hemp
      exact hST (symmDiff_eq_bot.mp hemp)
    rw [sum_walsh_eq_zero hne, zero_div]

lemma walsh_dual_sum {L : ℕ} (x y : Genotype L) :
    ∑ S : Finset (Fin L), walsh S x * walsh S y = if x = y then (2 : ℝ) ^ L else 0 := by
  have hprod : ∑ S : Finset (Fin L), walsh S x * walsh S y =
      ∏ i : Fin L, (1 + spin (x i) * spin (y i)) := by
    have h1 : ∀ S : Finset (Fin L), walsh S x * walsh S y = ∏ i ∈ S, (spin (x i) * spin (y i)) :=
      fun S => by unfold walsh; rw [← Finset.prod_mul_distrib]
    simp_rw [h1]
    have hpo := Finset.prod_one_add (s := (Finset.univ : Finset (Fin L)))
      (f := fun i => spin (x i) * spin (y i))
    rw [Finset.powerset_univ] at hpo
    exact hpo.symm
  rw [hprod]
  by_cases hxy : x = y
  · subst hxy
    simp only [↓reduceIte]
    have hterm : ∀ i : Fin L, (1 : ℝ) + spin (x i) * spin (x i) = 2 := by
      intro i; rw [← sq, spin_sq]; norm_num
    simp_rw [hterm]
    simp [Finset.prod_const]
  · simp only [hxy, ↓reduceIte]
    have hex : ∃ i : Fin L, x i ≠ y i := by
      by_contra hall
      push Not at hall
      exact hxy (funext hall)
    obtain ⟨i, hi⟩ := hex
    have hzero : 1 + spin (x i) * spin (y i) = 0 := by
      cases hx : x i <;> cases hy : y i <;> simp_all [spin]
    exact Finset.prod_eq_zero (Finset.mem_univ i) hzero

lemma walsh_inversion {L : ℕ} (f : Genotype L → ℝ) (x : Genotype L) :
    f x = ∑ S : Finset (Fin L), walshCoeff f S * walsh S x := by
  unfold walshCoeff
  symm
  calc ∑ S : Finset (Fin L), (∑ y : Genotype L, f y * walsh S y) / (2 : ℝ) ^ L * walsh S x
      = (∑ S : Finset (Fin L), ∑ y : Genotype L, f y * (walsh S y * walsh S x)) / (2 : ℝ) ^ L := by
          rw [Finset.sum_div]
          refine Finset.sum_congr rfl (fun S _ => ?_)
          rw [div_mul_eq_mul_div, Finset.sum_mul]
          congr 1; exact Finset.sum_congr rfl (fun y _ => by ring)
    _ = (∑ y : Genotype L, f y * ∑ S : Finset (Fin L), walsh S y * walsh S x) / (2 : ℝ) ^ L := by
          congr 1
          rw [Finset.sum_comm]
          refine Finset.sum_congr rfl (fun y _ => by rw [← Finset.mul_sum])
    _ = (∑ y : Genotype L, f y * (if y = x then (2 : ℝ) ^ L else 0)) / (2 : ℝ) ^ L := by
          congr 1
          refine Finset.sum_congr rfl (fun y _ => by rw [walsh_dual_sum])
    _ = (f x * (2 : ℝ) ^ L) / (2 : ℝ) ^ L := by
          congr 1
          rw [Finset.sum_eq_single x]
          · simp
          · intro y _ hyx; simp [hyx]
          · intro hx; exact absurd (Finset.mem_univ x) hx
    _ = f x := mul_div_cancel_right₀ _ (pow_ne_zero L two_ne_zero)

lemma walsh_parseval {L : ℕ} (f g : Genotype L → ℝ) :
    l2Inner f g = ∑ S : Finset (Fin L), walshCoeff f S * walshCoeff g S := by
  have h1 : ∀ x : Genotype L, f x * g x =
      ∑ S : Finset (Fin L), walshCoeff f S * (walsh S x * g x) := by
    intro x
    conv_lhs => rw [walsh_inversion f x]
    rw [Finset.sum_mul]
    exact Finset.sum_congr rfl (fun S _ => by ring)
  unfold l2Inner
  simp_rw [h1]
  rw [Finset.sum_comm, Finset.sum_div]
  refine Finset.sum_congr rfl (fun S _ => ?_)
  rw [← Finset.mul_sum, mul_div_assoc]
  unfold walshCoeff
  congr 2
  exact Finset.sum_congr rfl (fun x _ => by ring)

/-! ### Theorem 18.1: Parseval Identity & Exact Additive-Model L^2 Floor -/

/-- **Theorem 18.1 (Walsh–Hadamard Parseval Identity & Additive-Model `L^2` Floor).**
For every fitness landscape `f : Genotype L → ℝ` and every additive model
`g(x) = c_0 + ∑_i c_i spin(x_i)`:
1. Parseval: `‖f‖_2^2 = ∑_S f̂(S)^2`;
2. Exact additive-approximation error decomposition:
   `‖f - g‖_2^2 = V_epi(f) + (f̂(∅) - c_0)^2 + ∑_i (f̂({i}) - c_i)^2`;
3. Floor: `V_epi(f) ≤ ‖f - g‖_2^2`, with equality iff `c_0 = f̂(∅)` and `c_i = f̂({i})`. -/
theorem walsh_parseval_additive_floor {L : ℕ} (f : Genotype L → ℝ) (c0 : ℝ) (c : Fin L → ℝ) :
    l2NormSq f = ∑ S : Finset (Fin L), walshCoeff f S ^ 2 ∧
    l2NormSq (fun x => f x - additiveModel c0 c x) =
      epistaticVar f + (walshCoeff f ∅ - c0) ^ 2 + ∑ i : Fin L, (walshCoeff f {i} - c i) ^ 2 ∧
    epistaticVar f ≤ l2NormSq (fun x => f x - additiveModel c0 c x) ∧
    (l2NormSq (fun x => f x - additiveModel c0 c x) = epistaticVar f ↔
      c0 = walshCoeff f ∅ ∧ ∀ i : Fin L, c i = walshCoeff f {i}) := by
  have hparseval : ∀ h : Genotype L → ℝ, l2NormSq h = ∑ S : Finset (Fin L), walshCoeff h S ^ 2 := by
    intro h
    have hp := walsh_parseval h h
    unfold l2NormSq
    unfold l2Inner at hp
    simpa [sq] using hp
  have hadd_coeff : ∀ S : Finset (Fin L),
      walshCoeff (additiveModel c0 c) S =
        (if S = ∅ then c0 else 0) + ∑ i : Fin L, if S = {i} then c i else 0 := by
    intro S
    have hlin : walshCoeff (additiveModel c0 c) S =
        c0 * l2Inner (walsh ∅) (walsh S) + ∑ i : Fin L, c i * l2Inner (walsh {i}) (walsh S) := by
      unfold walshCoeff l2Inner additiveModel
      simp_rw [add_mul, Finset.sum_add_distrib, Finset.sum_mul]
      rw [add_div]
      congr 1
      · rw [← Finset.mul_sum, mul_div_assoc]
        congr 2; exact Finset.sum_congr rfl (fun x _ => by simp [walsh_empty])
      · rw [Finset.sum_comm, Finset.sum_div]
        refine Finset.sum_congr rfl (fun i _ => ?_)
        simp_rw [mul_assoc, ← Finset.mul_sum, mul_div_assoc]
        congr 2; exact Finset.sum_congr rfl (fun x _ => by rw [walsh_singleton])
    rw [hlin]
    rw [walsh_orthonormal ∅ S]
    congr 1
    · by_cases h : S = ∅ <;> simp [h, eq_comm]
    · refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [walsh_orthonormal {i} S]
      by_cases h : S = {i} <;> simp [h, eq_comm]
  have hsub_coeff : ∀ S : Finset (Fin L),
      walshCoeff (fun x => f x - additiveModel c0 c x) S =
        walshCoeff f S - walshCoeff (additiveModel c0 c) S := by
    intro S
    unfold walshCoeff
    simp_rw [sub_mul]
    rw [Finset.sum_sub_distrib, sub_div]
  have hdecomp : l2NormSq (fun x => f x - additiveModel c0 c x) =
      epistaticVar f + (walshCoeff f ∅ - c0) ^ 2 + ∑ i : Fin L, (walshCoeff f {i} - c i) ^ 2 := by
    rw [hparseval]
    -- Partition Finset (Fin L) into card = 0, card = 1, and card ≥ 2
    let s0 : Finset (Finset (Fin L)) := {∅}
    let s1 : Finset (Finset (Fin L)) := Finset.univ.image (fun i : Fin L => ({i} : Finset (Fin L)))
    let s2 : Finset (Finset (Fin L)) := Finset.univ.filter (fun S : Finset (Fin L) => 2 ≤ S.card)
    have hunion : (Finset.univ : Finset (Finset (Fin L))) = (s0 ∪ s1) ∪ s2 := by
      ext S
      simp only [Finset.mem_univ, Finset.mem_union, Finset.mem_singleton, Finset.mem_image,
        Finset.mem_filter, true_and, true_iff, s0, s1, s2]
      by_cases h0 : S.card = 0
      · left; left; exact Finset.card_eq_zero.mp h0
      · by_cases h1 : S.card = 1
        · left; right
          obtain ⟨i, rfl⟩ := Finset.card_eq_one.mp h1
          exact ⟨i, rfl⟩
        · right; omega
    have hd01 : Disjoint s0 s1 := by
      rw [Finset.disjoint_left]
      intro S hS0 hS1
      simp only [Finset.mem_singleton, s0] at hS0
      simp only [Finset.mem_image, Finset.mem_univ, true_and, s1] at hS1
      obtain ⟨i, hi⟩ := hS1
      exact Finset.singleton_ne_empty i (hi.trans hS0)
    have hd012 : Disjoint (s0 ∪ s1) s2 := by
      rw [Finset.disjoint_left]
      intro S hS01 hS2
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, s2] at hS2
      simp only [Finset.mem_union, Finset.mem_singleton, Finset.mem_image, Finset.mem_univ,
        true_and, s0, s1] at hS01
      rcases hS01 with rfl | ⟨i, rfl⟩ <;> simp at hS2
    conv_lhs => rw [hunion, Finset.sum_union hd012, Finset.sum_union hd01]
    have hsum0 : ∑ S ∈ s0, walshCoeff (fun x => f x - additiveModel c0 c x) S ^ 2 =
        (walshCoeff f ∅ - c0) ^ 2 := by
      simp only [s0, Finset.sum_singleton, hsub_coeff, hadd_coeff, ↓reduceIte]
      have hzero : ∑ i : Fin L, (if (∅ : Finset (Fin L)) = {i} then c i else 0) = 0 :=
        Finset.sum_eq_zero (fun i _ => by simp [(Finset.singleton_ne_empty i).symm])
      rw [hzero, add_zero]
    have hsum1 : ∑ S ∈ s1, walshCoeff (fun x => f x - additiveModel c0 c x) S ^ 2 =
        ∑ i : Fin L, (walshCoeff f {i} - c i) ^ 2 := by
      rw [Finset.sum_image (fun i _ j _ hij => Finset.singleton_injective hij)]
      refine Finset.sum_congr rfl (fun i _ => ?_)
      rw [hsub_coeff, hadd_coeff]
      simp only [Finset.singleton_ne_empty, ↓reduceIte, zero_add]
      have hpick : ∑ j : Fin L, (if ({i} : Finset (Fin L)) = {j} then c j else 0) = c i := by
        rw [Finset.sum_eq_single i]
        · simp
        · intro j _ hji
          have hne : ({i} : Finset (Fin L)) ≠ {j} :=
            fun heq => hji (Finset.singleton_injective heq).symm
          simp [hne]
        · intro hi; exact absurd (Finset.mem_univ i) hi
      rw [hpick]
    have hsum2 : ∑ S ∈ s2, walshCoeff (fun x => f x - additiveModel c0 c x) S ^ 2 =
        epistaticVar f := by
      unfold epistaticVar
      refine Finset.sum_congr rfl (fun S hS => ?_)
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hS
      rw [hsub_coeff, hadd_coeff]
      have hne0 : S ≠ ∅ := by intro h; subst h; simp at hS
      have hne1 : ∀ i : Fin L, S ≠ {i} := fun i h => by subst h; simp at hS
      simp [hne0, hne1]
    rw [hsum0, hsum1, hsum2]; ring
  refine ⟨hparseval f, hdecomp, ?_, ?_⟩
  · rw [hdecomp]
    have h1 : 0 ≤ (walshCoeff f ∅ - c0) ^ 2 := sq_nonneg _
    have h2 : 0 ≤ ∑ i : Fin L, (walshCoeff f {i} - c i) ^ 2 :=
      Finset.sum_nonneg (fun _ _ => sq_nonneg _)
    linarith
  · rw [hdecomp]
    constructor
    · intro heq
      have h1 : 0 ≤ (walshCoeff f ∅ - c0) ^ 2 := sq_nonneg _
      have h2 : 0 ≤ ∑ i : Fin L, (walshCoeff f {i} - c i) ^ 2 :=
        Finset.sum_nonneg (fun _ _ => sq_nonneg _)
      have hz0 : (walshCoeff f ∅ - c0) ^ 2 = 0 := by linarith
      have hz1 : ∑ i : Fin L, (walshCoeff f {i} - c i) ^ 2 = 0 := by linarith
      have hc0 : c0 = walshCoeff f ∅ := by linarith [sq_eq_zero_iff.mp hz0]
      have hci : ∀ i : Fin L, c i = walshCoeff f {i} := by
        intro i
        have hi0 := (Finset.sum_eq_zero_iff_of_nonneg (fun j _ => sq_nonneg _)).mp hz1
          i (Finset.mem_univ i)
        linarith [sq_eq_zero_iff.mp hi0]
      exact ⟨hc0, hci⟩
    · rintro ⟨hc0, hci⟩
      rw [hc0]
      have hsum0 : ∑ i : Fin L, (walshCoeff f {i} - c i) ^ 2 = 0 :=
        Finset.sum_eq_zero (fun i _ => by rw [hci i]; ring)
      rw [hsum0]; ring

/-! ### Theorem 18.2: Exact Wild-Type vs. Background-Averaged Epistasis Discrepancy Law -/

/-- **Theorem 18.2 (Exact Wild-Type Single-Mutant Extrapolation Penalty Law).**
For any landscape `f : Genotype L → ℝ`, the wild-type single-mutant additive predictor
`g_WT(x) = f(0) + ∑_{i : x_i = true} (f(e_i) - f(0))` incurs the exact `L^2` error:
`‖f - g_WT‖_2^2 = V_epi(f) + (∑_{|S|≥2} (|S| - 1) f̂(S))^2 + ∑_i (∑_{|S|≥2, i∈S} f̂(S))^2`.
On a pure `k`-way interaction `f = χ_T` (`|T| = k ≥ 2`), this amplifies the `L^2` error from
the irreducible background-averaged floor `1` to `k^2 - k + 2` (quadratic blowup in `k`). -/
theorem wt_vs_bg_epistasis_penalty {L : ℕ} (f : Genotype L → ℝ) :
    let epiSet := Finset.univ.filter (fun S : Finset (Fin L) => 2 ≤ S.card)
    l2NormSq (fun x => f x - wtAdditive f x) =
      epistaticVar f +
      (∑ S ∈ epiSet, ((S.card : ℝ) - 1) * walshCoeff f S) ^ 2 +
      ∑ i : Fin L, (∑ S ∈ epiSet.filter (fun S => i ∈ S), walshCoeff f S) ^ 2 ∧
    (∀ T : Finset (Fin L), 2 ≤ T.card →
      l2NormSq (fun x => walsh T x - wtAdditive (walsh T) x) =
        (T.card : ℝ) ^ 2 - (T.card : ℝ) + 2) := by
  intro epiSet
  have hwt_val : f (wildType L) = ∑ S : Finset (Fin L), walshCoeff f S := by
    rw [walsh_inversion f (wildType L)]
    exact Finset.sum_congr rfl (fun S _ => by rw [walsh_wildType, mul_one])
  have hsm_diff : ∀ i : Fin L,
      f (singleMut i) - f (wildType L) =
        -2 * ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => i ∈ S), walshCoeff f S := by
    intro i
    rw [walsh_inversion f (singleMut i), walsh_inversion f (wildType L), ← Finset.sum_sub_distrib]
    have hterm : ∀ S : Finset (Fin L),
        walshCoeff f S * walsh S (singleMut i) - walshCoeff f S * walsh S (wildType L) =
          if i ∈ S then -2 * walshCoeff f S else 0 := by
      intro S
      unfold singleMut
      rw [walsh_flip, walsh_wildType]
      by_cases hi : i ∈ S
      · simp [hi]; ring
      · simp [hi]
    simp_rw [hterm]
    rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, ← Finset.mul_sum]
  let c0 : ℝ := f (wildType L) + (∑ i : Fin L, (f (singleMut i) - f (wildType L))) / 2
  let c : Fin L → ℝ := fun i => -(f (singleMut i) - f (wildType L)) / 2
  have hwt_eq : wtAdditive f = additiveModel c0 c := by
    funext x
    unfold wtAdditive additiveModel
    dsimp only [c0, c]
    have hbit : ∀ i : Fin L,
        (if x i then f (singleMut i) - f (wildType L) else 0) =
          (f (singleMut i) - f (wildType L)) / 2 +
          (-(f (singleMut i) - f (wildType L)) / 2) * spin (x i) := by
      intro i; cases x i <;> simp [spin] <;> ring
    simp_rw [hbit]
    rw [Finset.sum_add_distrib, Finset.sum_div]
    ring
  have hci_diff : ∀ i : Fin L,
      walshCoeff f {i} - c i =
        -∑ S ∈ epiSet.filter (fun S => i ∈ S), walshCoeff f S := by
    intro i
    dsimp only [c]
    rw [hsm_diff i]
    have hsimp : -(-2 * ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => i ∈ S),
        walshCoeff f S) / 2 =
        ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => i ∈ S), walshCoeff f S := by ring
    rw [hsimp]
    -- Split {S | i ∈ S} into {i} and {S | 2 ≤ |S| ∧ i ∈ S}
    have hsplit : Finset.univ.filter (fun S : Finset (Fin L) => i ∈ S) =
        insert ({i} : Finset (Fin L)) (epiSet.filter (fun S => i ∈ S)) := by
      ext S
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, Finset.mem_insert, epiSet]
      constructor
      · intro hi
        by_cases hcard : S.card = 1
        · left
          obtain ⟨j, rfl⟩ := Finset.card_eq_one.mp hcard
          simp only [Finset.mem_singleton] at hi
          subst hi; rfl
        · right
          have hpos : 0 < S.card := Finset.card_pos.mpr ⟨i, hi⟩
          exact ⟨by omega, hi⟩
      · rintro (rfl | ⟨_, hi⟩)
        · exact Finset.mem_singleton_self i
        · exact hi
    have hnotmem : ({i} : Finset (Fin L)) ∉ epiSet.filter (fun S => i ∈ S) := by
      simp [epiSet]
    rw [hsplit, Finset.sum_insert hnotmem]
    ring
  have hc0_diff :
      walshCoeff f ∅ - c0 = ∑ S ∈ epiSet, ((S.card : ℝ) - 1) * walshCoeff f S := by
    have hsum_sm : (∑ i : Fin L, (f (singleMut i) - f (wildType L))) / 2 =
        -∑ S : Finset (Fin L), (S.card : ℝ) * walshCoeff f S := by
      simp_rw [hsm_diff]
      rw [← Finset.mul_sum]
      have hswap : ∑ i : Fin L, ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => i ∈ S),
          walshCoeff f S = ∑ S : Finset (Fin L), (S.card : ℝ) * walshCoeff f S := by
        have hite : ∀ i : Fin L,
            ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => i ∈ S), walshCoeff f S =
              ∑ S : Finset (Fin L), if i ∈ S then walshCoeff f S else 0 := by
          intro i; rw [Finset.sum_filter]
        simp_rw [hite]
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl (fun S _ => ?_)
        rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul]
      rw [hswap]; ring
    dsimp only [c0]
    rw [hsum_sm, hwt_val]
    have hall : (∑ S : Finset (Fin L), walshCoeff f S) +
        -∑ S : Finset (Fin L), (S.card : ℝ) * walshCoeff f S =
        ∑ S : Finset (Fin L), (1 - (S.card : ℝ)) * walshCoeff f S := by
      rw [← sub_eq_add_neg, ← Finset.sum_sub_distrib]
      exact Finset.sum_congr rfl (fun S _ => by ring)
    rw [hall]
    have hsplit : ∑ S : Finset (Fin L), (1 - (S.card : ℝ)) * walshCoeff f S =
        walshCoeff f ∅ + ∑ S ∈ epiSet, (1 - (S.card : ℝ)) * walshCoeff f S := by
      have hsub : walshCoeff f ∅ = (1 - ((∅ : Finset (Fin L)).card : ℝ)) * walshCoeff f ∅ := by
        simp
      have huniv : ∑ S : Finset (Fin L), (1 - (S.card : ℝ)) * walshCoeff f S =
          ∑ S ∈ insert (∅ : Finset (Fin L)) epiSet, (1 - (S.card : ℝ)) * walshCoeff f S := by
        symm
        refine Finset.sum_subset (Finset.subset_univ _) (fun S _ hnot => ?_)
        simp only [Finset.mem_insert, Finset.mem_filter, Finset.mem_univ, true_and, epiSet] at hnot
        push Not at hnot
        have hcard1 : S.card = 1 := by
          have hne0 : S.card ≠ 0 := Finset.card_ne_zero.mpr hnot.1
          omega
        simp [hcard1]
      have h0not : (∅ : Finset (Fin L)) ∉ epiSet := by simp [epiSet]
      rw [huniv, Finset.sum_insert h0not, ← hsub]
    rw [hsplit]
    have hneg : -(∑ S ∈ epiSet, (1 - (S.card : ℝ)) * walshCoeff f S) =
        ∑ S ∈ epiSet, ((S.card : ℝ) - 1) * walshCoeff f S := by
      rw [← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl (fun S _ => by ring)
    linarith
  have hmain : l2NormSq (fun x => f x - wtAdditive f x) =
      epistaticVar f +
      (∑ S ∈ epiSet, ((S.card : ℝ) - 1) * walshCoeff f S) ^ 2 +
      ∑ i : Fin L, (∑ S ∈ epiSet.filter (fun S => i ∈ S), walshCoeff f S) ^ 2 := by
    rw [hwt_eq, (walsh_parseval_additive_floor f c0 c).2.1, hc0_diff]
    congr 1
    refine Finset.sum_congr rfl (fun i _ => ?_)
    rw [hci_diff i, neg_sq]
  refine ⟨hmain, ?_⟩
  intro T hT2
  have hcoeff_T : ∀ S : Finset (Fin L), walshCoeff (walsh T) S = if T = S then 1 else 0 := by
    intro S
    have ho := walsh_orthonormal T S
    unfold l2Inner at ho
    exact ho
  have hsm_diff' : ∀ i : Fin L,
      walsh T (singleMut i) - walsh T (wildType L) = if i ∈ T then -2 else 0 := by
    intro i
    unfold singleMut
    rw [walsh_flip, walsh_wildType]
    by_cases hi : i ∈ T
    · simp [hi]; ring
    · simp [hi]
  let c0T : ℝ := 1 + (∑ i : Fin L, if i ∈ T then (-2 : ℝ) else 0) / 2
  let cT : Fin L → ℝ := fun i => -(if i ∈ T then (-2 : ℝ) else 0) / 2
  have hwt_eq' : wtAdditive (walsh T) = additiveModel c0T cT := by
    funext x
    unfold wtAdditive additiveModel
    dsimp only [c0T, cT]
    simp_rw [hsm_diff']
    rw [walsh_wildType T]
    have hbit : ∀ i : Fin L,
        (if x i then (if i ∈ T then (-2 : ℝ) else 0) else 0) =
          (if i ∈ T then (-2 : ℝ) else 0) / 2 +
          (-(if i ∈ T then (-2 : ℝ) else 0) / 2) * spin (x i) := by
      intro i; cases x i <;> simp [spin] <;> ring
    simp_rw [hbit]
    rw [Finset.sum_add_distrib, Finset.sum_div]; ring
  rw [hwt_eq', (walsh_parseval_additive_floor (walsh T) c0T cT).2.1]
  have hTne0 : T ≠ ∅ := by intro h; subst h; simp at hT2
  have hTne1 : ∀ i : Fin L, T ≠ {i} := fun i h => by subst h; simp at hT2
  have hc0T_val : c0T = 1 - (T.card : ℝ) := by
    dsimp only [c0T]
    rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul]; ring
  have hepi_T : epistaticVar (walsh T) = 1 := by
    unfold epistaticVar
    have hTmem : T ∈ Finset.univ.filter (fun S : Finset (Fin L) => 2 ≤ S.card) :=
      Finset.mem_filter.mpr ⟨Finset.mem_univ T, hT2⟩
    rw [Finset.sum_eq_single T]
    · simp [hcoeff_T]
    · intro S _ hST; simp [hcoeff_T, hST.symm]
    · intro hnot; exact absurd hTmem hnot
  have hterm1 : (walshCoeff (walsh T) ∅ - c0T) ^ 2 = ((T.card : ℝ) - 1) ^ 2 := by
    simp [hcoeff_T, hTne0, hc0T_val]
  have hterm2 : ∑ i : Fin L, (walshCoeff (walsh T) {i} - cT i) ^ 2 = (T.card : ℝ) := by
    have hpt : ∀ i : Fin L, (walshCoeff (walsh T) {i} - cT i) ^ 2 = if i ∈ T then 1 else 0 := by
      intro i
      simp only [hcoeff_T, hTne1 i, ↓reduceIte]
      dsimp only [cT]
      by_cases hi : i ∈ T <;> simp [hi]
    simp_rw [hpt]
    rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul, mul_one]
  rw [hepi_T, hterm1, hterm2]; ring

/-! ### Theorem 18.3: Dirichlet Energy & Spectral Epistasis Sandwich -/

lemma locusInfluence_spectral {L : ℕ} (f : Genotype L → ℝ) (i : Fin L) :
    locusInfluence f i =
      ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => i ∈ S), walshCoeff f S ^ 2 := by
  have hcoeff : ∀ S : Finset (Fin L),
      walshCoeff (mutEffect f i) S = if i ∈ S then -2 * walshCoeff f S else 0 := by
    intro S
    unfold walshCoeff mutEffect
    simp_rw [sub_mul]
    rw [Finset.sum_sub_distrib, sub_div]
    have hrev : ∑ x : Genotype L, f (flip x i) * walsh S x =
        (if i ∈ S then -1 else 1) * ∑ x : Genotype L, f x * walsh S x := by
      have heq := Fintype.sum_equiv (Equiv.ofBijective (fun x : Genotype L => flip x i)
        (flip_invol i).bijective)
        (fun x => f (flip x i) * walsh S x)
        (fun x => f x * walsh S (flip x i))
        (fun x => by simp [flip_flip x i])
      rw [heq, Finset.mul_sum]
      refine Finset.sum_congr rfl (fun x _ => ?_)
      rw [walsh_flip S x i]; ring
    rw [hrev]
    by_cases hi : i ∈ S
    · simp [hi]; ring
    · simp [hi]
  have hp := (walsh_parseval_additive_floor (mutEffect f i) 0 (fun _ => 0)).1
  unfold locusInfluence
  have hnorm : (∑ x : Genotype L, mutEffect f i x ^ 2) / (4 * (2 : ℝ) ^ L) =
      l2NormSq (mutEffect f i) / 4 := by
    unfold l2NormSq; ring
  rw [hnorm, hp]
  simp_rw [hcoeff]
  have hsq : ∀ S : Finset (Fin L),
      (if i ∈ S then -2 * walshCoeff f S else 0) ^ 2 =
        if i ∈ S then 4 * walshCoeff f S ^ 2 else 0 := by
    intro S
    by_cases hi : i ∈ S
    · simp [hi]; ring
    · simp [hi]
  simp_rw [hsq]
  rw [Finset.sum_ite, Finset.sum_const_zero, add_zero, ← Finset.mul_sum]
  ring

/-- **Theorem 18.3 (Dirichlet Edge Energy Identity & Epistatic-Variance Sandwich).**
For any fitness landscape `f : Genotype L → ℝ`:
1. Exact spectral Dirichlet energy: `E(f) = ∑_S |S| f̂(S)^2`;
2. Exact excess ruggedness: `E(f) - V(f) = ∑_{|S| ≥ 2} (|S| - 1) f̂(S)^2`;
3. Two-sided sandwich (attained: see `sandwich_extremal`): `V_epi(f) ≤ E(f) - V(f) ≤ ((L : ℝ) - 1) * V_epi(f)` (for `L ≥ 1`),
   so `E(f) = V(f)` iff `f` is purely additive (`V_epi(f) = 0`), and any excess edge energy
   `E(f) > V(f)` certifies `V_epi(f) ≥ (E(f) - V(f)) / (L - 1)` when `L ≥ 2`. -/
theorem spectral_dirichlet_epi_gap {L : ℕ} (f : Genotype L → ℝ) :
    dirichletEnergy f = ∑ S : Finset (Fin L), (S.card : ℝ) * walshCoeff f S ^ 2 ∧
    dirichletEnergy f - totalVar f =
      ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => 2 ≤ S.card),
        ((S.card : ℝ) - 1) * walshCoeff f S ^ 2 ∧
    epistaticVar f ≤ dirichletEnergy f - totalVar f ∧
    (1 ≤ L → dirichletEnergy f - totalVar f ≤ ((L : ℝ) - 1) * epistaticVar f) := by
  have hE : dirichletEnergy f = ∑ S : Finset (Fin L), (S.card : ℝ) * walshCoeff f S ^ 2 := by
    unfold dirichletEnergy
    simp_rw [locusInfluence_spectral]
    have hite : ∀ i : Fin L,
        ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => i ∈ S), walshCoeff f S ^ 2 =
          ∑ S : Finset (Fin L), if i ∈ S then walshCoeff f S ^ 2 else 0 :=
      fun i => Finset.sum_filter _ _
    simp_rw [hite]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun S _ => ?_)
    rw [Finset.sum_ite_mem, Finset.univ_inter, Finset.sum_const, nsmul_eq_mul]
  have hdiff : dirichletEnergy f - totalVar f =
      ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => 2 ≤ S.card),
        ((S.card : ℝ) - 1) * walshCoeff f S ^ 2 := by
    rw [hE]
    unfold totalVar
    have hE' : ∑ S : Finset (Fin L), (S.card : ℝ) * walshCoeff f S ^ 2 =
        ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => S ≠ ∅),
          (S.card : ℝ) * walshCoeff f S ^ 2 := by
      symm
      refine Finset.sum_subset (Finset.filter_subset _ _) (fun S _ hnot => ?_)
      simp only [Finset.mem_filter, Finset.mem_univ, true_and, not_not] at hnot
      subst hnot; simp
    rw [hE', ← Finset.sum_sub_distrib]
    have hsub : Finset.univ.filter (fun S : Finset (Fin L) => 2 ≤ S.card) ⊆
        Finset.univ.filter (fun S : Finset (Fin L) => S ≠ ∅) := by
      intro S hS
      simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hS ⊢
      intro h0; subst h0; simp at hS
    symm
    calc ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => 2 ≤ S.card),
            ((S.card : ℝ) - 1) * walshCoeff f S ^ 2
        = ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => 2 ≤ S.card),
            ((S.card : ℝ) * walshCoeff f S ^ 2 - walshCoeff f S ^ 2) :=
            Finset.sum_congr rfl (fun S _ => by ring)
      _ = ∑ S ∈ Finset.univ.filter (fun S : Finset (Fin L) => S ≠ ∅),
            ((S.card : ℝ) * walshCoeff f S ^ 2 - walshCoeff f S ^ 2) := by
            refine Finset.sum_subset hsub (fun S hS hnot => ?_)
            simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hS hnot
            have hcard1 : S.card = 1 := by
              have hne0 : S.card ≠ 0 := fun h0 => hS (Finset.card_eq_zero.mp h0)
              omega
            simp [hcard1]
  refine ⟨hE, hdiff, ?_, ?_⟩
  · rw [hdiff]
    unfold epistaticVar
    refine Finset.sum_le_sum (fun S hS => ?_)
    have h2 : (2 : ℝ) ≤ (S.card : ℝ) := by
      exact_mod_cast (Finset.mem_filter.mp hS).2
    nlinarith [sq_nonneg (walshCoeff f S)]
  · intro hL1
    rw [hdiff]
    unfold epistaticVar
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum (fun S _ => ?_)
    have hle : (S.card : ℝ) ≤ (L : ℝ) := by
      have : S.card ≤ Fintype.card (Fin L) := Finset.card_le_univ S
      simp only [Fintype.card_fin] at this
      exact_mod_cast this
    nlinarith [sq_nonneg (walshCoeff f S)]

/-! ### Theorem 18.4: Spectral-Dirichlet Sign-Epistasis Certificate -/

/-- **Theorem 18.4 (Spectral-Dirichlet Sign-Epistasis Impossibility Certificate).**
Let `f : Genotype L → ℝ` be a fitness landscape.
1. **Per-locus certificate:** If locus `i` is sign-epistasis-free and obeys `|Δ_i f(x)| ≤ M_i`
   for all `x` with `x i = false` (`M_i ≥ 0`), then `I_i(f) ≤ (M_i / 2) * |f̂({i})|`.
   Consequently, `I_i(f) > (M_i / 2) * |f̂({i})|` deterministically certifies strict sign
   epistasis at locus `i`.
2. **Global Dirichlet-energy certificate:** If `f` is sign-epistasis-free at every locus and
   has Hamming Lipschitz bound `|Δ_i f(x)| ≤ M` (`M ≥ 0`), then
   `E(f) ≤ (M / 2) * ∑_i |f̂({i})| ≤ (M * √L / 2) * √(V_add(f))`. -/
theorem dirichlet_sign_epistasis_cert {L : ℕ} (f : Genotype L → ℝ) :
    (∀ (i : Fin L) (Mi : ℝ), 0 ≤ Mi →
      (∀ x : Genotype L, x i = false → |mutEffect f i x| ≤ Mi) →
      signEpistasisFreeAt f i →
      locusInfluence f i ≤ (Mi / 2) * |walshCoeff f {i}|) ∧
    (∀ (M : ℝ), 0 ≤ M →
      (∀ (i : Fin L) (x : Genotype L), x i = false → |mutEffect f i x| ≤ M) →
      (∀ i : Fin L, signEpistasisFreeAt f i) →
      dirichletEnergy f ≤ (M / 2) * ∑ i : Fin L, |walshCoeff f {i}| ∧
      (M / 2) * ∑ i : Fin L, |walshCoeff f {i}| ≤
        (M * Real.sqrt (L : ℝ) / 2) * Real.sqrt (additiveVar f)) := by
  have hlocus : ∀ (i : Fin L) (Mi : ℝ), 0 ≤ Mi →
      (∀ x : Genotype L, x i = false → |mutEffect f i x| ≤ Mi) →
      signEpistasisFreeAt f i →
      locusInfluence f i ≤ (Mi / 2) * |walshCoeff f {i}| := by
    intro i Mi hMi hlip hfree
    let half : Finset (Genotype L) := Finset.univ.filter (fun x : Genotype L => x i = false)
    have hcoeff_half : walshCoeff f {i} =
        -(∑ x ∈ half, mutEffect f i x) / (2 : ℝ) ^ L := by
      unfold walshCoeff
      have hsplit : ∑ x : Genotype L, f x * walsh {i} x =
          (∑ x ∈ half, f x) - ∑ x ∈ Finset.univ.filter (fun x : Genotype L => x i = true), f x := by
        have hpart : (Finset.univ : Finset (Genotype L)) =
            half ∪ Finset.univ.filter (fun x : Genotype L => x i = true) := by
          ext x; simp [half]
        have hdisj : Disjoint half (Finset.univ.filter (fun x : Genotype L => x i = true)) := by
          rw [Finset.disjoint_left]; intro x hx1 hx2
          simp [half] at hx1; simp at hx2; rw [hx1] at hx2; exact Bool.false_ne_true hx2
        conv_lhs => rw [hpart, Finset.sum_union hdisj]
        have h1 : ∑ x ∈ half, f x * walsh {i} x = ∑ x ∈ half, f x := by
          refine Finset.sum_congr rfl (fun x hx => ?_)
          have hxf : x i = false := (Finset.mem_filter.mp hx).2
          rw [walsh_singleton, hxf, spin_false, mul_one]
        have h2 : ∑ x ∈ Finset.univ.filter (fun x : Genotype L => x i = true),
            f x * walsh {i} x =
            -∑ x ∈ Finset.univ.filter (fun x : Genotype L => x i = true), f x := by
          rw [← Finset.sum_neg_distrib]
          refine Finset.sum_congr rfl (fun x hx => ?_)
          have hxt : x i = true := (Finset.mem_filter.mp hx).2
          rw [walsh_singleton, hxt, spin_true]; ring
        rw [h1, h2]; ring
      have hbij : ∑ x ∈ Finset.univ.filter (fun x : Genotype L => x i = true), f x =
          ∑ x ∈ half, f (flip x i) := by
        symm
        refine Finset.sum_bij (fun x _ => flip x i) ?_ ?_ ?_ ?_
        · intro x hx
          have hxf : x i = false := (Finset.mem_filter.mp hx).2
          simp [flip, hxf]
        · intro x _ y _ hxy
          have := congrArg (fun z => flip z i) hxy
          simpa [flip_invol i x, flip_invol i y] using this
        · intro y hy
          have hyt : y i = true := (Finset.mem_filter.mp hy).2
          refine ⟨flip y i, ?_, flip_invol i y⟩
          simp [half, flip, hyt]
        · intro _ _; rfl
      rw [hsplit, hbij, ← Finset.sum_sub_distrib]
      have hneg : ∑ x ∈ half, (f x - f (flip x i)) = -∑ x ∈ half, mutEffect f i x := by
        rw [← Finset.sum_neg_distrib]
        exact Finset.sum_congr rfl (fun x _ => by unfold mutEffect; ring)
      rw [hneg]
    have hinf_half : locusInfluence f i =
        (∑ x ∈ half, mutEffect f i x ^ 2) / (2 * (2 : ℝ) ^ L) := by
      unfold locusInfluence
      have hpart : (Finset.univ : Finset (Genotype L)) =
          half ∪ Finset.univ.filter (fun x : Genotype L => x i = true) := by
        ext x; simp [half]
      have hdisj : Disjoint half (Finset.univ.filter (fun x : Genotype L => x i = true)) := by
        rw [Finset.disjoint_left]; intro x hx1 hx2
        simp [half] at hx1; simp at hx2; rw [hx1] at hx2; exact Bool.false_ne_true hx2
      have hbij : ∑ x ∈ Finset.univ.filter (fun x : Genotype L => x i = true),
          mutEffect f i x ^ 2 = ∑ x ∈ half, mutEffect f i x ^ 2 := by
        symm
        refine Finset.sum_bij (fun x _ => flip x i) ?_ ?_ ?_ ?_
        · intro x hx
          have hxf : x i = false := (Finset.mem_filter.mp hx).2
          simp [flip, hxf]
        · intro x _ y _ hxy
          have := congrArg (fun z => flip z i) hxy
          simpa [flip_flip x i, flip_flip y i] using this
        · intro y hy
          have hyt : y i = true := (Finset.mem_filter.mp hy).2
          refine ⟨flip y i, ?_, flip_flip y i⟩
          simp [half, flip, hyt]
        · intro x _
          unfold mutEffect
          rw [flip_flip x i]; ring
      conv_lhs => rw [hpart, Finset.sum_union hdisj, hbij]
      ring
    have habs_sum : |∑ x ∈ half, mutEffect f i x| = ∑ x ∈ half, |mutEffect f i x| := by
      rcases hfree with hpos | hneg
      · rw [abs_of_nonneg (Finset.sum_nonneg (fun x hx => hpos x (Finset.mem_filter.mp hx).2))]
        exact Finset.sum_congr rfl (fun x hx => (abs_of_nonneg (hpos x (Finset.mem_filter.mp hx).2)).symm)
      · rw [abs_of_nonpos (Finset.sum_nonpos (fun x hx => hneg x (Finset.mem_filter.mp hx).2)),
            ← Finset.sum_neg_distrib]
        exact Finset.sum_congr rfl (fun x hx => (abs_of_nonpos (hneg x (Finset.mem_filter.mp hx).2)).symm)
    have hsum_sq_le : ∑ x ∈ half, mutEffect f i x ^ 2 ≤ Mi * ∑ x ∈ half, |mutEffect f i x| := by
      rw [Finset.mul_sum]
      refine Finset.sum_le_sum (fun x hx => ?_)
      have hle := hlip x (Finset.mem_filter.mp hx).2
      have hsq : mutEffect f i x ^ 2 = |mutEffect f i x| * |mutEffect f i x| := by
        rw [← sq, sq_abs]
      rw [hsq]
      exact mul_le_mul_of_nonneg_right hle (abs_nonneg _)
    have h2L : (0 : ℝ) < (2 : ℝ) ^ L := pow_pos two_pos L
    rw [hinf_half, hcoeff_half, abs_div, abs_neg, abs_of_pos h2L, habs_sum]
    calc (∑ x ∈ half, mutEffect f i x ^ 2) / (2 * (2 : ℝ) ^ L)
        ≤ (Mi * ∑ x ∈ half, |mutEffect f i x|) / (2 * (2 : ℝ) ^ L) :=
            div_le_div_of_nonneg_right hsum_sq_le (by positivity)
      _ = Mi / 2 * ((∑ x ∈ half, |mutEffect f i x|) / (2 : ℝ) ^ L) := by ring
  refine ⟨hlocus, ?_⟩
  intro M hM hlip hall
  constructor
  · unfold dirichletEnergy
    rw [Finset.mul_sum]
    exact Finset.sum_le_sum (fun i _ => hlocus i M hM (hlip i) (hall i))
  · have hcs := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin L))
      (fun _ => (1 : ℝ)) (fun i => |walshCoeff f {i}|)
    have h1 : (∑ i : Fin L, (1 : ℝ) * |walshCoeff f {i}|) ^ 2 =
        (∑ i : Fin L, |walshCoeff f {i}|) ^ 2 := by simp
    have h2 : ∑ _i : Fin L, (1 : ℝ) ^ 2 = (L : ℝ) := by simp
    have h3 : ∑ i : Fin L, |walshCoeff f {i}| ^ 2 = additiveVar f := by
      unfold additiveVar
      exact Finset.sum_congr rfl (fun i _ => sq_abs _)
    rw [h1, h2, h3] at hcs
    have hsqrt_le : ∑ i : Fin L, |walshCoeff f {i}| ≤
        Real.sqrt (L : ℝ) * Real.sqrt (additiveVar f) := by
      have hnn : 0 ≤ ∑ i : Fin L, |walshCoeff f {i}| := Finset.sum_nonneg (fun _ _ => abs_nonneg _)
      have hadd_nn : 0 ≤ additiveVar f := Finset.sum_nonneg (fun _ _ => sq_nonneg _)
      rw [← Real.sqrt_mul (Nat.cast_nonneg L)]
      exact Real.le_sqrt_of_sq_le hcs
    have hmul := mul_le_mul_of_nonneg_left hsqrt_le (div_nonneg hM zero_le_two)
    linarith [show M / 2 * (Real.sqrt (L : ℝ) * Real.sqrt (additiveVar f)) =
      M * Real.sqrt (L : ℝ) / 2 * Real.sqrt (additiveVar f) by ring]

/-! ### Theorem 18.5: Quantitative Multi-Peak Sign-Epistasis & 2-Locus Reciprocity -/

/-- **Theorem 18.5 (Multi-Peak Single-Locus Sign Epistasis & 2-Locus Reciprocity).**
This is NOT Poelwijk et al.'s reciprocal-sign-epistasis theorem for general `L` (see
`two_peaks_force_reciprocal_sign_epistasis`); part 1 shows only (non-reciprocal) sign epistasis.
1. On `{0, 1}^L` for any `L`, if `x` and `y` are strict local maxima of `f`, then EVERY locus
   `i` where `x i ≠ y i` exhibits strict sign epistasis. Hence a landscape with two strict
   local maxima at Hamming distance `d` has at least `d` distinct sign-epistatic loci, and
   any globally sign-epistasis-free landscape has at most one strict local maximum.
2. On the 2-locus square `Q_2`, `f` has two distinct strict local maxima iff it has an antipodal
   pair of strict local maxima. (This is the maxima characterization only; reciprocal sign
   epistasis proper is in `two_peaks_force_reciprocal_sign_epistasis`.) -/
theorem multipeak_sign_epistasis {L : ℕ} (f : Genotype L → ℝ) :
    (∀ x y : Genotype L, isStrictLocalMax f x → isStrictLocalMax f y →
      ∀ i : Fin L, x i ≠ y i → hasStrictSignEpistasis f i) ∧
    ((∀ i : Fin L, signEpistasisFreeAt f i) →
      ∀ x y : Genotype L, isStrictLocalMax f x → isStrictLocalMax f y → x = y) ∧
    (∀ g : Genotype 2 → ℝ,
      (∃ x y : Genotype 2, x ≠ y ∧ isStrictLocalMax g x ∧ isStrictLocalMax g y) ↔
      (∃ x : Genotype 2, isStrictLocalMax g x ∧ isStrictLocalMax g (fun i => !x i))) := by
  have hdiff_se : ∀ x y : Genotype L, isStrictLocalMax f x → isStrictLocalMax f y →
      ∀ i : Fin L, x i ≠ y i → hasStrictSignEpistasis f i := by
    intro x y hx hy i hne
    cases hxi : x i <;> cases hyi : y i
    · exact absurd (hxi.trans hyi.symm) hne
    · refine ⟨⟨flip y i, ?_, ?_⟩, ⟨x, hxi, ?_⟩⟩
      · unfold flip; simp [hyi]
      · unfold mutEffect; rw [flip_flip y i]; linarith [hy i]
      · unfold mutEffect; linarith [hx i]
    · refine ⟨⟨flip x i, ?_, ?_⟩, ⟨y, hyi, ?_⟩⟩
      · unfold flip; simp [hxi]
      · unfold mutEffect; rw [flip_flip x i]; linarith [hx i]
      · unfold mutEffect; linarith [hy i]
    · exact absurd (hxi.trans hyi.symm) hne
  refine ⟨hdiff_se, ?_, ?_⟩
  · intro hfree x y hx hy
    by_contra hxy
    have hex : ∃ i : Fin L, x i ≠ y i := by
      by_contra hall; push Not at hall; exact hxy (funext hall)
    obtain ⟨i, hi⟩ := hex
    obtain ⟨⟨a, haf, hapos⟩, ⟨b, hbf, hbneg⟩⟩ := hdiff_se x y hx hy i hi
    rcases hfree i with hge | hle
    · linarith [hge b hbf]
    · linarith [hle a haf]
  · intro g
    constructor
    · rintro ⟨x, y, hxy, hx, hy⟩
      refine ⟨x, hx, ?_⟩
      -- Since x and y are distinct strict local maxima on Q_2, they cannot be adjacent (distance 1),
      -- so they must differ at BOTH coordinates 0 and 1, i.e., y = fun i => !x i!
      have hy_eq : y = fun i => !x i := by
        funext i
        by_contra hne
        have hsame : y i = x i := by
          cases h1 : y i <;> cases h2 : x i <;> simp_all
        -- Then y must differ from x at the other coordinate j ≠ i, making y = flip x j!
        let j : Fin 2 := if i = 0 then 1 else 0
        have hji : j ≠ i := by fin_cases i <;> decide
        have hyj : y j ≠ x j := by
          intro hsamej
          apply hxy
          funext k
          fin_cases k <;> fin_cases i <;> simp_all [j]
        have hy_flip : y = flip x j := by
          funext k
          unfold flip
          fin_cases k <;> fin_cases i
          · simp [j]; exact hsame
          · simp [j]; cases h1 : x 0 <;> cases h2 : y 0 <;> simp_all [j]
          · simp [j]; cases h1 : x 1 <;> cases h2 : y 1 <;> simp_all [j]
          · simp [j]; exact hsame
        have hlt1 : g y < g x := hy_flip ▸ hx j
        have hlt2 : g x < g y := by
          have hxf : x = flip y j := by rw [hy_flip, flip_flip x j]
          exact hxf ▸ hy j
        linarith
      rwa [← hy_eq]
    · rintro ⟨x, hx, hnotx⟩
      refine ⟨x, fun i => !x i, ?_, hx, hnotx⟩
      intro heq
      have h0 := congrFun heq 0
      cases h : x 0 <;> rw [h] at h0 <;> simp at h0

end Formal.Biophysics.Epistasis
