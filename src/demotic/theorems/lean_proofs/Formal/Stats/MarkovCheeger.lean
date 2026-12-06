import Formal.Stats.MarkovMixing
import Formal.Geometry.SpectralCheeger

/-!
# Cheeger inequality for finite reversible Markov chains

For a finite reversible chain `(P, π)` (`Formal.Stats.MarkovMixing.RevChain`), put
`w i j = π i * P i j` (the edge measure `Q(i,j)`).  This is a symmetric nonnegative weight matrix
with degrees `deg i = π i`, so the variational second eigenvalue `lambda2 w` of
`Formal.Geometry.SpectralCheeger` equals the Dirichlet gap `gapVar` of the chain, and
`cheegerConst w = inf_{π(S) ≤ 1/2} Q(S, Sᶜ)/π(S)` is the bottleneck ratio `Φ*` of Levin–Peres–Wilmer
(§7.2).  The weighted-graph Cheeger inequality (proved in `SpectralCheeger`) then gives
`γ/2 ≤ Φ* ≤ √(2γ)` for the chain.  No eigenvalue theory is used; `γ` is the variational gap.
-/

namespace Formal.Stats.MarkovCheeger

open scoped BigOperators
open Formal.Stats.MarkovMixing


variable {n : ℕ} (C : RevChain n)

/-- The edge measure `Q(i,j) = π_i P_{ij}`. -/
noncomputable def edgeW : Fin n → Fin n → ℝ := fun i j => C.pi i * C.P i j

lemma edgeW_nonneg : ∀ i j, 0 ≤ edgeW C i j := fun i j =>
  mul_nonneg (C.pi_pos i).le (C.nonneg i j)

lemma edgeW_symm : ∀ i j, edgeW C i j = edgeW C j i := fun i j => C.rev i j

lemma deg_edgeW (i : Fin n) : Formal.Geometry.SpectralCheeger.deg (edgeW C) i = C.pi i := by
  unfold Formal.Geometry.SpectralCheeger.deg edgeW
  rw [← Finset.mul_sum, C.row_sum, mul_one]

lemma energy_edgeW (f : Fin n → ℝ) :
    Formal.Geometry.SpectralCheeger.energy (edgeW C) f = dirichlet C f := rfl

lemma dnorm_edgeW (f : Fin n → ℝ) :
    Formal.Geometry.SpectralCheeger.dnorm (edgeW C) f = ip C f f := by
  unfold Formal.Geometry.SpectralCheeger.dnorm ip
  exact Finset.sum_congr rfl fun i _ => by rw [deg_edgeW]; ring

lemma orth_edgeW (f : Fin n → ℝ) :
    ∑ i, Formal.Geometry.SpectralCheeger.deg (edgeW C) i * f i = mean C f := by
  unfold mean
  exact Finset.sum_congr rfl fun i _ => by rw [deg_edgeW]

lemma vol_edgeW (S : Finset (Fin n)) :
    Formal.Geometry.SpectralCheeger.vol (edgeW C) S = ∑ i ∈ S, C.pi i := by
  unfold Formal.Geometry.SpectralCheeger.vol
  exact Finset.sum_congr rfl fun i _ => deg_edgeW C i

/-- The chain's variational Dirichlet gap is the variational `λ₂` of the weighted graph `Q`. -/
theorem gapVar_eq_lambda2 :
    gapVar C = Formal.Geometry.SpectralCheeger.lambda2 (edgeW C) := by
  unfold gapVar Formal.Geometry.SpectralCheeger.lambda2 Formal.Geometry.SpectralCheeger.rayleighSet
  congr 1
  ext r
  simp only [Set.mem_ofPred_eq, orth_edgeW, dnorm_edgeW, energy_edgeW]

/-- Some state set has `0 < π(S) ≤ 1/2` as soon as the chain has two states. -/
lemma exists_half_set (hn : 2 ≤ n) :
    ∃ S : Finset (Fin n), 0 < Formal.Geometry.SpectralCheeger.vol (edgeW C) S ∧
      2 * Formal.Geometry.SpectralCheeger.vol (edgeW C) S ≤
        Formal.Geometry.SpectralCheeger.vol (edgeW C) Finset.univ := by
  have h0 : (0 : ℕ) < n := by omega
  let a : Fin n := ⟨0, h0⟩
  let b : Fin n := ⟨1, by omega⟩
  have hab : a ≠ b := by
    intro h; have := congrArg Fin.val h; simp [a, b] at this
  have hvol : Formal.Geometry.SpectralCheeger.vol (edgeW C) Finset.univ = 1 := by
    rw [vol_edgeW, C.pi_sum]
  have hpair : C.pi a + C.pi b ≤ 1 := by
    rw [← C.pi_sum, ← Finset.sum_pair hab]
    exact Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _)
      fun i _ _ => (C.pi_pos i).le
  by_cases h : C.pi a ≤ 1 / 2
  · refine ⟨{a}, ?_, ?_⟩
    · rw [vol_edgeW, Finset.sum_singleton]; exact C.pi_pos a
    · rw [vol_edgeW, Finset.sum_singleton, hvol]; linarith
  · refine ⟨{b}, ?_, ?_⟩
    · rw [vol_edgeW, Finset.sum_singleton]; exact C.pi_pos b
    · rw [vol_edgeW, Finset.sum_singleton, hvol]
      linarith [C.pi_pos a, not_le.mp h]

/-- **Cheeger inequality for a finite reversible chain** (`n ≥ 2`):
with `Φ* = inf_{0 < π(S) ≤ 1/2} Q(S,Sᶜ)/π(S)` and `γ` the variational Dirichlet gap,
`γ/2 ≤ Φ*` and `Φ* ≤ √(2γ)` (equivalently `Φ*²/2 ≤ γ`). -/
theorem chain_cheeger (hn : 2 ≤ n) :
    gapVar C / 2 ≤ Formal.Geometry.SpectralCheeger.cheegerConst (edgeW C) ∧
    Formal.Geometry.SpectralCheeger.cheegerConst (edgeW C) ^ 2 / 2 ≤ gapVar C ∧
    Formal.Geometry.SpectralCheeger.cheegerConst (edgeW C) ≤ Real.sqrt (2 * gapVar C) := by
  have hex := exists_half_set C hn
  rw [gapVar_eq_lambda2]
  exact ⟨Formal.Geometry.SpectralCheeger.cheeger_easy _ (edgeW_nonneg C) (edgeW_symm C) hex,
    (Formal.Geometry.SpectralCheeger.cheeger_hard _ (edgeW_nonneg C) (edgeW_symm C) hex)⟩

/-- **Relaxation-time sandwich** from the Cheeger inequality: if `Φ*, γ > 0`
then `1/(2Φ*) ≤ 1/γ ≤ 2/Φ*²`. -/
theorem chain_relaxation_sandwich (hn : 2 ≤ n)
    (hphi : 0 < Formal.Geometry.SpectralCheeger.cheegerConst (edgeW C))
    (hgam : 0 < gapVar C) :
    1 / (2 * Formal.Geometry.SpectralCheeger.cheegerConst (edgeW C)) ≤ 1 / gapVar C ∧
    1 / gapVar C ≤ 2 / Formal.Geometry.SpectralCheeger.cheegerConst (edgeW C) ^ 2 := by
  obtain ⟨h1, h2, _⟩ := chain_cheeger C hn
  set phi := Formal.Geometry.SpectralCheeger.cheegerConst (edgeW C)
  constructor
  · exact div_le_div_of_nonneg_left zero_le_one hgam (by linarith)
  · rw [div_le_div_iff₀ hgam (sq_pos_of_pos hphi)]
    linarith

end Formal.Stats.MarkovCheeger
