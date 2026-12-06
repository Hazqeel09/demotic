import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic

/-!
# InfoNCE Mutual-Information Caps, Alignment-Uniformity, EWC Pareto, and KV-Cache Drift

Kernel-checked Lean 4.34.1 / Mathlib theorems for the InfoNCE ln(K) ceiling,
Wang-Isola alignment-uniformity cosine-Euclidean identity, Kirkpatrick EWC
Fisher-quadratic forgetting-vs-plasticity Pareto optimizer, KV-cache low-rank
attention-logit drift bound, and attention-sink mass conservation floor.
-/

namespace Formal.Stats.ContrastiveInfo

open scoped BigOperators

/-- Theorem 1 (InfoNCE ln(K) Ceiling and Nonnegativity):
For `K ≥ 1` candidate logits `s : Fin K → ℝ` containing positive index `i0`,
InfoNCE loss `L = ln (∑ j, exp(s j - s i0))` is always nonnegative, equals
exact `ln K` when all logits tie (`s j = s i0`), and bounds mutual-information
surplus `ln K - L ≤ ln K`. -/
theorem infonce_logk_cap (K : ℕ) (_hK : 1 ≤ K) (s : Fin K → ℝ) (i0 : Fin K) :
    let L := Real.log (∑ j : Fin K, Real.exp (s j - s i0))
    (0 ≤ L) ∧
    (Real.log (K : ℝ) - L ≤ Real.log (K : ℝ)) ∧
    ((∀ j, s j = s i0) → L = Real.log (K : ℝ)) := by
  dsimp only
  have hge1 : 1 ≤ ∑ j : Fin K, Real.exp (s j - s i0) := by
    have hmem := Finset.single_le_sum (f := fun j : Fin K => Real.exp (s j - s i0))
      (fun j _ => le_of_lt (Real.exp_pos _)) (Finset.mem_univ i0)
    simpa using hmem
  have hL0 : 0 ≤ Real.log (∑ j : Fin K, Real.exp (s j - s i0)) := Real.log_nonneg hge1
  refine ⟨hL0, by linarith, ?_⟩
  intro htie
  have hsum : ∑ j : Fin K, Real.exp (s j - s i0) = (K : ℝ) := by
    simp [htie]
  rw [hsum]

/-- Theorem 2 (Wang-Isola Alignment-Uniformity Cosine-Euclidean Identity):
For unit embeddings `‖u‖ = 1, ‖v‖ = 1` in any real inner product space and
temperature `τ > 0`, `-inner ℝ u v / τ = (‖u - v‖^2 - 2) / (2 τ)`. -/
theorem align_unif_decomp {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (u v : E) (tau : ℝ) (hu : ‖u‖ = 1) (hv : ‖v‖ = 1) (htau : 0 < tau) :
    -inner ℝ u v / tau = (‖u - v‖ ^ 2 - 2) / (2 * tau) := by
  have hsq : ‖u - v‖ ^ 2 = 2 - 2 * inner ℝ u v := by
    rw [norm_sub_sq_real, hu, hv]
    ring
  rw [hsq]
  field_simp [ne_of_gt htau]
  ring

/-- Theorem 3 (Kirkpatrick EWC Fisher-Quadratic Forgetting-Plasticity Pareto Floor):
For task-2 curvature `h2 > 0`, EWC Fisher penalty `F > 0`, and optima `θ1, θ2`,
`J(θ) = (h2 / 2)(θ - θ2)^2 + (F / 2)(θ - θ1)^2` is uniquely minimized at
`θ* = (h2 θ2 + F θ1) / (h2 + F)`, obeying exact irreducible trade-off floor
`J(θ*) = (1 / 2) * (h2 * F / (h2 + F)) * (θ2 - θ1)^2`. -/
theorem ewc_pareto_opt (h2 F th1 th2 th : ℝ) (hh : 0 < h2) (hF : 0 < F) :
    let thStar := (h2 * th2 + F * th1) / (h2 + F)
    let J := fun x => (h2 / 2) * (x - th2) ^ 2 + (F / 2) * (x - th1) ^ 2
    let Jmin := (1 / 2 : ℝ) * (h2 * F / (h2 + F)) * (th2 - th1) ^ 2
    (J th = Jmin + ((h2 + F) / 2) * (th - thStar) ^ 2) ∧
    (Jmin ≤ J th) ∧
    (th1 ≠ th2 → 0 < Jmin) := by
  dsimp only
  have hsum : 0 < h2 + F := by linarith
  have hid : (h2 / 2) * (th - th2) ^ 2 + (F / 2) * (th - th1) ^ 2 =
      (1 / 2 : ℝ) * (h2 * F / (h2 + F)) * (th2 - th1) ^ 2 +
      ((h2 + F) / 2) * (th - (h2 * th2 + F * th1) / (h2 + F)) ^ 2 := by
    field_simp [ne_of_gt hsum]
    ring
  have hle : (1 / 2 : ℝ) * (h2 * F / (h2 + F)) * (th2 - th1) ^ 2 ≤
      (h2 / 2) * (th - th2) ^ 2 + (F / 2) * (th - th1) ^ 2 := by
    rw [hid]
    nlinarith [sq_nonneg (th - (h2 * th2 + F * th1) / (h2 + F))]
  refine ⟨hid, hle, ?_⟩
  intro hne
  have hsq : 0 < (th2 - th1) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne.symm)
  positivity

/-- Theorem 4 (KV-Cache Compressed-Key Attention-Logit Drift Bound):
In any real inner product space, approximating key `k` by `kHat` with
`‖k - kHat‖ ≤ ε` Perturbs scaled attention logit `inner ℝ q k / √d` (`d > 0`)
by at most `‖q‖ * ε / √d`. -/
theorem kv_cache_logit_err {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]
    (q k kHat : E) (d eps : ℝ) (hd : 0 < d) (herr : ‖k - kHat‖ ≤ eps) :
    |inner ℝ q k / Real.sqrt d - inner ℝ q kHat / Real.sqrt d| ≤
      ‖q‖ * eps / Real.sqrt d := by
  have hsd : 0 < Real.sqrt d := Real.sqrt_pos.mpr hd
  rw [← sub_div, ← inner_sub_right, abs_div, abs_of_pos hsd]
  apply div_le_div_of_nonneg_right _ (le_of_lt hsd)
  calc |inner ℝ q (k - kHat)| ≤ ‖q‖ * ‖k - kHat‖ := abs_real_inner_le_norm q (k - kHat)
    _ ≤ ‖q‖ * eps := mul_le_mul_of_nonneg_left herr (norm_nonneg q)

/-- Theorem 5 (Attention-Sink Probability Mass Conservation Floor):
For normalized attention weights `a : ι → ℝ` (`∑ i, a i = 1`), if all non-sink
tokens `i ≠ s` carry total mass at most `1 - m`, then the sink token `s`
necessarily absorbs at least mass `m ≤ a s`. -/
theorem attn_sink_floor {ι : Type*} [Fintype ι] [DecidableEq ι]
    (a : ι → ℝ) (s : ι) (m : ℝ)
    (hsum : ∑ i, a i = 1)
    (hnon : ∑ i ∈ Finset.univ.erase s, a i ≤ 1 - m) :
    m ≤ a s := by
  have hsplit : a s + ∑ i ∈ Finset.univ.erase s, a i = ∑ i, a i :=
    Finset.add_sum_erase Finset.univ a (Finset.mem_univ s)
  linarith

end Formal.Stats.ContrastiveInfo
