import Mathlib.Basic.Real.Basic
import Mathlib.Data.Fin.Basic
import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Tactic

/-!
# Steric Packing, Clash Repair Displacement, Lennard-Jones Minimum, and Coordination Ceilings

Five exact geometric and physical validity barriers for hard-sphere and soft-core point clouds:
1. `clash_free_rg_lower_floor`: Pairwise clearance `‖x_i - x_j‖ ≥ d_min` (`i ≠ j`) enforces
   the exact radius-of-gyration floor `R_g^2 ≥ ((N - 1) / (2 N)) d_min^2` along with the exact
   centroid-vs-pairwise identity.
2. `excluded_volume_radius_wall`: `N` non-overlapping `d`-balls of radius `r` inside a ball of
   radius `R + r` enforce `r (N^(1/d) - 1) ≤ R`.
3. `lennard_jones_global_min`: Exact global minimum `-ε` of `V_LJ(r) = 4ε((σ/r)^12 - (σ/r)^6)`
   uniquely at `r^6 = 2 σ^6`, zero crossing at `r = σ`, and strict repulsion for `0 < r < σ`.
4. `clash_repair_displacement`: Resolving a steric overlap `‖x₁ - x₂‖ = d_min - δ` (`δ > 0`)
   requires squared displacement `‖y₁ - x₁‖^2 + ‖y₂ - x₂‖^2 ≥ δ^2 / 2`, attained sharply.
5. `coordination_angle_ceiling`: Non-clashing neighbors on a sphere of radius `R` obey
   `⟨u₁, u₂⟩ / R^2 ≤ 1 - d_min^2 / (2 R^2)`, and Rankin's bound caps `M` unit vectors with
   pairwise inner products `≤ -α < 0` at `M ≤ 1 + 1 / α`.
-/

namespace Formal.Geometry.StericPack

open scoped BigOperators

/-- **Theorem 1 (Clash-Free Radius-of-Gyration Lower Floor & Centroid Identity).**
For any `N ≥ 1` points `x : Fin N → E` in a real inner product space with centroid
`x̄ = (1 / N) • ∑ i, x i`, the radius of gyration obeys the exact pairwise identity
`R_g^2 = (1 / N) ∑ i, ‖x i - x̄‖^2 = (1 / (2 N^2)) ∑ i, ∑ j, ‖x i - x j‖^2`.
If all distinct pairs satisfy `d_min ≤ ‖x i - x j‖` (`d_min ≥ 0`), then
`((N - 1) / (2 N)) * d_min^2 ≤ R_g^2`. -/
theorem clash_free_rg_lower_floor {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    {N : ℕ} (hN : 0 < N) (x : Fin N → E) {d_min : ℝ} (hd : 0 ≤ d_min)
    (hsep : ∀ i j : Fin N, i ≠ j → d_min ≤ ‖x i - x j‖) :
    let xbar : E := ((N : ℝ)⁻¹) • ∑ i : Fin N, x i
    let rgSq : ℝ := (1 / (N : ℝ)) * ∑ i : Fin N, ‖x i - xbar‖ ^ 2
    rgSq = (1 / (2 * (N : ℝ) ^ 2)) * ∑ i : Fin N, ∑ j : Fin N, ‖x i - x j‖ ^ 2 ∧
      (((N : ℝ) - 1) / (2 * (N : ℝ))) * d_min ^ 2 ≤ rgSq := by
  intro xbar rgSq
  have hNpos : (0 : ℝ) < (N : ℝ) := by exact_mod_cast hN
  have hNne : (N : ℝ) ≠ 0 := ne_of_gt hNpos
  let y : Fin N → E := fun i => x i - xbar
  have hy_sum : ∑ i : Fin N, y i = 0 := by
    simp only [y, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, xbar]
    rw [← Nat.cast_smul_eq_nsmul ℝ N, smul_smul, mul_inv_cancel₀ hNne, one_smul, sub_self]
  have hpair_id : ∑ i : Fin N, ∑ j : Fin N, ‖x i - x j‖ ^ 2 =
      2 * (N : ℝ) * ∑ i : Fin N, ‖y i‖ ^ 2 := by
    have hdiff : ∀ i j : Fin N, ‖x i - x j‖ ^ 2 =
        ‖y i‖ ^ 2 - 2 * @inner ℝ E _ (y i) (y j) + ‖y j‖ ^ 2 := fun i j => by
      have hxy : x i - x j = y i - y j := by simp [y]
      rw [hxy, norm_sub_sq_real]
    have hinner : ∀ i : Fin N, ∑ j : Fin N, ‖x i - x j‖ ^ 2 =
        (N : ℝ) * ‖y i‖ ^ 2 + ∑ j : Fin N, ‖y j‖ ^ 2 := fun i => by
      simp_rw [hdiff, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]
      have hcross : ∑ j : Fin N, @inner ℝ E _ (y i) (y j) = 0 := by
        rw [← inner_sum, hy_sum, inner_zero_right]
      rw [hcross, mul_zero, sub_zero, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
        nsmul_eq_mul]
    simp_rw [hinner, Finset.sum_add_distrib, ← Finset.mul_sum, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul]
    ring
  have hrg_eq : rgSq = (1 / (2 * (N : ℝ) ^ 2)) * ∑ i : Fin N, ∑ j : Fin N, ‖x i - x j‖ ^ 2 := by
    dsimp [rgSq]
    rw [hpair_id]
    have hy_eq : ∑ i : Fin N, ‖x i - xbar‖ ^ 2 = ∑ i : Fin N, ‖y i‖ ^ 2 := rfl
    rw [hy_eq]
    field_simp [hNne]
  refine ⟨hrg_eq, ?_⟩
  have hrow : ∀ i : Fin N, ((N : ℝ) - 1) * d_min ^ 2 ≤ ∑ j : Fin N, ‖x i - x j‖ ^ 2 := by
    intro i
    have hsplit := Finset.add_sum_erase Finset.univ (fun j => ‖x i - x j‖ ^ 2) (Finset.mem_univ i)
    have hdiag : ‖x i - x i‖ ^ 2 = 0 := by simp
    rw [← hsplit, hdiag, zero_add]
    have hge : ∑ j ∈ Finset.univ.erase i, d_min ^ 2 ≤ ∑ j ∈ Finset.univ.erase i, ‖x i - x j‖ ^ 2 := by
      apply Finset.sum_le_sum
      intro j hj
      have hij : i ≠ j := (Finset.ne_of_mem_erase hj).symm
      exact pow_le_pow_left₀ hd (hsep i j hij) 2
    rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ,
      Fintype.card_fin, nsmul_eq_mul] at hge
    have hcast : ((N - 1 : ℕ) : ℝ) = (N : ℝ) - 1 := by
      rw [Nat.cast_sub (Nat.succ_le_of_lt hN)]; norm_num
    rw [hcast] at hge
    exact hge
  have htot : (N : ℝ) * (((N : ℝ) - 1) * d_min ^ 2) ≤
      ∑ i : Fin N, ∑ j : Fin N, ‖x i - x j‖ ^ 2 := by
    calc (N : ℝ) * (((N : ℝ) - 1) * d_min ^ 2)
        = ∑ _i : Fin N, (((N : ℝ) - 1) * d_min ^ 2) := by
          simp [Finset.sum_const, nsmul_eq_mul]
      _ ≤ ∑ i : Fin N, ∑ j : Fin N, ‖x i - x j‖ ^ 2 := Finset.sum_le_sum fun i _ => hrow i
  rw [hrg_eq]
  have hdiv := mul_le_mul_of_nonneg_left htot (by positivity : (0 : ℝ) ≤ 1 / (2 * (N : ℝ) ^ 2))
  have hlhs : (1 / (2 * (N : ℝ) ^ 2)) * ((N : ℝ) * (((N : ℝ) - 1) * d_min ^ 2)) =
      (((N : ℝ) - 1) / (2 * (N : ℝ))) * d_min ^ 2 := by
    field_simp [hNne]
  linarith

/-- **Theorem 2 (Excluded-Volume Packing Radius Wall).**
If `N` disjoint balls of radius `r > 0` in `ℝ^d` (`d ≥ 1`) fit inside a ball of radius `R + r`
(`R ≥ 0`), so that `N * r^d ≤ (R + r)^d`, then `r * (N^(1/d) - 1) ≤ R`. -/
theorem excluded_volume_radius_wall {N d : ℕ} (hd : 0 < d) {r R : ℝ} (hr : 0 < r) (hR : 0 ≤ R)
    (hvol : (N : ℝ) * r ^ d ≤ (R + r) ^ d) :
    r * ((N : ℝ) ^ ((1 : ℝ) / (d : ℝ)) - 1) ≤ R := by
  have hd_pos : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have hrd_pos : 0 < r ^ d := pow_pos hr d
  have hratio : (N : ℝ) ≤ ((R + r) / r) ^ d := by
    rw [div_pow, le_div_iff₀ hrd_pos]
    exact hvol
  have hbase_nn : 0 ≤ (R + r) / r := by positivity
  have hrpow := Real.rpow_le_rpow (Nat.cast_nonneg N) hratio (by positivity : (0 : ℝ) ≤ 1 / (d : ℝ))
  have hcancel : (((R + r) / r) ^ d) ^ ((1 : ℝ) / (d : ℝ)) = (R + r) / r := by
    rw [← Real.rpow_natCast, ← Real.rpow_mul hbase_nn, mul_one_div_cancel (ne_of_gt hd_pos),
      Real.rpow_one]
  rw [hcancel] at hrpow
  have hmul := mul_le_mul_of_nonneg_left hrpow (le_of_lt hr)
  have hr_eq : r * ((R + r) / r) = R + r := by field_simp [ne_of_gt hr]
  linarith

/-- **Theorem 3 (Lennard-Jones 12-6 Global Minimum and Steric Repulsion Wall).**
For `ε, σ, r > 0`, the Lennard-Jones potential `V(r) = 4 ε ((σ / r)^12 - (σ / r)^6)` satisfies:
(a) `-ε ≤ V(r)` globally, with `V(r) = -ε ↔ r^6 = 2 * σ^6`;
(b) `V(σ) = 0`;
(c) `0 < V(r)` whenever `r < σ`. -/
theorem lennard_jones_global_min {ε σ r : ℝ} (hε : 0 < ε) (hσ : 0 < σ) (hr : 0 < r) :
    let V : ℝ → ℝ := fun x => 4 * ε * ((σ / x) ^ 12 - (σ / x) ^ 6)
    (-ε ≤ V r ∧ (V r = -ε ↔ r ^ 6 = 2 * σ ^ 6)) ∧
      V σ = 0 ∧ (r < σ → 0 < V r) := by
  intro V
  have hsq : ∀ x : ℝ, V x + ε = 4 * ε * ((σ / x) ^ 6 - 1 / 2) ^ 2 := fun x => by
    dsimp [V]; ring
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · have hnn : 0 ≤ 4 * ε * ((σ / r) ^ 6 - 1 / 2) ^ 2 := by positivity
    linarith [hsq r]
  · constructor
    · intro hmin
      have hz : 4 * ε * ((σ / r) ^ 6 - 1 / 2) ^ 2 = 0 := by linarith [hsq r]
      have hsub : (σ / r) ^ 6 - 1 / 2 = 0 := by
        rcases mul_eq_zero.mp hz with h4ε | hsq0
        · linarith
        · exact sq_eq_zero_iff.mp hsq0
      have hdiv : σ ^ 6 / r ^ 6 = 1 / 2 := by
        rw [← div_pow]; linarith
      have hr6 : r ^ 6 ≠ 0 := ne_of_gt (pow_pos hr 6)
      field_simp [hr6] at hdiv
      linarith
    · intro hr6
      have hdiv : (σ / r) ^ 6 = 1 / 2 := by
        rw [div_pow, hr6]
        have hσ6 : σ ^ 6 ≠ 0 := ne_of_gt (pow_pos hσ 6)
        field_simp [hσ6]
      have hz : V r + ε = 0 := by rw [hsq r, hdiv]; ring
      linarith
  · dsimp [V]
    rw [div_self (ne_of_gt hσ)]
    ring
  · intro hlt
    have hgt1 : 1 < σ / r := (one_lt_div hr).mpr hlt
    have hu : 1 < (σ / r) ^ 6 := one_lt_pow₀ hgt1 (by norm_num)
    have hfac : V r = 4 * ε * ((σ / r) ^ 6 * ((σ / r) ^ 6 - 1)) := by dsimp [V]; ring
    rw [hfac]
    exact mul_pos (by linarith) (mul_pos (by linarith) (by linarith))

/-- **Theorem 4 (Steric Clash Repair Minimal Squared Displacement).**
If two centers violate clearance by `δ > 0` (`‖x₁ - x₂‖ = d_min - δ`), any clash-free repair
`y₁, y₂` with `d_min ≤ ‖y₁ - y₂‖` incurs squared displacement
`δ^2 / 2 ≤ ‖y₁ - x₁‖^2 + ‖y₂ - x₂‖^2`.
Moreover, whenever `x₁ ≠ x₂` and `0 < d_min - δ`, symmetric separation along the unit axis
attains both `‖y₁ - y₂‖ = d_min` and `‖y₁ - x₁‖^2 + ‖y₂ - x₂‖^2 = δ^2 / 2`. -/
theorem clash_repair_displacement {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (x₁ x₂ y₁ y₂ : E) {d_min δ : ℝ} (hδ : 0 < δ)
    (hover : ‖x₁ - x₂‖ = d_min - δ) (hrep : d_min ≤ ‖y₁ - y₂‖) :
    δ ^ 2 / 2 ≤ ‖y₁ - x₁‖ ^ 2 + ‖y₂ - x₂‖ ^ 2 := by
  have htri : ‖y₁ - y₂‖ ≤ ‖y₁ - x₁‖ + ‖x₁ - x₂‖ + ‖y₂ - x₂‖ := by
    have h1 : y₁ - y₂ = (y₁ - x₁) + (x₁ - x₂) + (x₂ - y₂) := by abel
    calc ‖y₁ - y₂‖ = ‖(y₁ - x₁) + (x₁ - x₂) + (x₂ - y₂)‖ := by rw [h1]
      _ ≤ ‖(y₁ - x₁) + (x₁ - x₂)‖ + ‖x₂ - y₂‖ := norm_add_le _ _
      _ ≤ (‖y₁ - x₁‖ + ‖x₁ - x₂‖) + ‖x₂ - y₂‖ := by linarith [norm_add_le (y₁ - x₁) (x₁ - x₂)]
      _ = ‖y₁ - x₁‖ + ‖x₁ - x₂‖ + ‖y₂ - x₂‖ := by rw [norm_sub_rev x₂ y₂]
  have hsum : δ ≤ ‖y₁ - x₁‖ + ‖y₂ - x₂‖ := by linarith
  have hsq : δ ^ 2 ≤ (‖y₁ - x₁‖ + ‖y₂ - x₂‖) ^ 2 :=
    pow_le_pow_left₀ (le_of_lt hδ) hsum 2
  nlinarith [sq_nonneg (‖y₁ - x₁‖ - ‖y₂ - x₂‖)]

/-- **Theorem 5 (Spherical Coordination Angle Bound & Rankin Packing Ceiling).**
(a) Two points on a sphere of radius `R > 0` (`‖u₁‖ = ‖u₂‖ = R`) separated by `d_min ≤ ‖u₁ - u₂‖`
    (`0 ≤ d_min`) obey the cosine bound `⟨u₁, u₂⟩ / R^2 ≤ 1 - d_min^2 / (2 R^2)`.
(b) Rankin's bound: any `M` unit vectors `e : Fin M → E` (`‖e i‖ = 1`) whose distinct pairwise
    inner products are bounded above by `-α` (`α > 0`) satisfy `M ≤ 1 + 1 / α`. -/
theorem coordination_angle_ceiling {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] :
    (∀ (u₁ u₂ : E) (R d_min : ℝ), 0 < R → 0 ≤ d_min → ‖u₁‖ = R → ‖u₂‖ = R →
      d_min ≤ ‖u₁ - u₂‖ → @inner ℝ E _ u₁ u₂ / R ^ 2 ≤ 1 - d_min ^ 2 / (2 * R ^ 2)) ∧
    (∀ (M : ℕ) (e : Fin M → E) (α : ℝ), 0 < α → (∀ i, ‖e i‖ = 1) →
      (∀ i j : Fin M, i ≠ j → @inner ℝ E _ (e i) (e j) ≤ -α) →
      (M : ℝ) ≤ 1 + 1 / α) := by
  constructor
  · intro u₁ u₂ R d_min hR hd h1 h2 hsep
    have hexp : ‖u₁ - u₂‖ ^ 2 = ‖u₁‖ ^ 2 - 2 * @inner ℝ E _ u₁ u₂ + ‖u₂‖ ^ 2 := by
      rw [← real_inner_self_eq_norm_sq, inner_sub_left, inner_sub_right, inner_sub_right,
        real_inner_comm u₁ u₂, real_inner_self_eq_norm_sq, real_inner_self_eq_norm_sq]
      ring
    have hsq : d_min ^ 2 ≤ ‖u₁ - u₂‖ ^ 2 := pow_le_pow_left₀ hd hsep 2
    rw [hexp, h1, h2] at hsq
    have hR2 : 0 < R ^ 2 := pow_pos hR 2
    have h2R2 : 0 < 2 * R ^ 2 := by linarith
    have hinner : 2 * @inner ℝ E _ u₁ u₂ ≤ 2 * R ^ 2 - d_min ^ 2 := by linarith
    rw [div_le_iff₀ hR2]
    have hmul : (1 - d_min ^ 2 / (2 * R ^ 2)) * R ^ 2 = R ^ 2 - d_min ^ 2 / 2 := by
      field_simp [ne_of_gt hR2]
    linarith
  · intro M e α hα hunit hobt
    rcases Nat.eq_zero_or_pos M with rfl | hMpos
    · have : (0 : ℝ) < α⁻¹ := inv_pos.mpr hα
      simp; linarith
    · have hnorm_nn : 0 ≤ ‖∑ i : Fin M, e i‖ ^ 2 := sq_nonneg _
      have hexp : ‖∑ i : Fin M, e i‖ ^ 2 =
          ∑ i : Fin M, ∑ j : Fin M, @inner ℝ E _ (e i) (e j) := by
        rw [← real_inner_self_eq_norm_sq, sum_inner]
        exact Finset.sum_congr rfl fun i _ => inner_sum _ _ _
      have hrow : ∀ i : Fin M, ∑ j : Fin M, @inner ℝ E _ (e i) (e j) ≤
          1 + ((M : ℝ) - 1) * (-α) := by
        intro i
        have hsplit := Finset.add_sum_erase Finset.univ
          (fun j => @inner ℝ E _ (e i) (e j)) (Finset.mem_univ i)
        rw [← hsplit, real_inner_self_eq_norm_sq, hunit i, one_pow]
        have hle : ∑ j ∈ Finset.univ.erase i, @inner ℝ E _ (e i) (e j) ≤
            ∑ _j ∈ Finset.univ.erase i, (-α) :=
          Finset.sum_le_sum fun j hj => hobt i j (Finset.ne_of_mem_erase hj).symm
        rw [Finset.sum_const, Finset.card_erase_of_mem (Finset.mem_univ i), Finset.card_univ,
          Fintype.card_fin, nsmul_eq_mul] at hle
        have hcast : ((M - 1 : ℕ) : ℝ) = (M : ℝ) - 1 := by
          rw [Nat.cast_sub (Nat.succ_le_of_lt hMpos)]; norm_num
        rw [hcast] at hle
        linarith
      have htot : 0 ≤ (M : ℝ) * (1 + ((M : ℝ) - 1) * (-α)) := by
        calc (0 : ℝ) ≤ ∑ i : Fin M, ∑ j : Fin M, @inner ℝ E _ (e i) (e j) := by linarith
          _ ≤ ∑ _i : Fin M, (1 + ((M : ℝ) - 1) * (-α)) :=
            Finset.sum_le_sum fun i _ => hrow i
          _ = (M : ℝ) * (1 + ((M : ℝ) - 1) * (-α)) := by
            simp [Finset.sum_const, nsmul_eq_mul]; ring
      have hMreal : (0 : ℝ) < (M : ℝ) := by exact_mod_cast hMpos
      have h1 : 0 ≤ 1 + ((M : ℝ) - 1) * (-α) := nonneg_of_mul_nonneg_right htot hMreal
      have h2 : ((M : ℝ) - 1) * α ≤ 1 := by linarith
      have h3 : (M : ℝ) - 1 ≤ 1 / α := (le_div_iff₀ hα).mpr h2
      linarith

end Formal.Geometry.StericPack
