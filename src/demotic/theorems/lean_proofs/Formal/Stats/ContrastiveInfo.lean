import Mathlib.Analysis.InnerProductSpace.Basic
import Mathlib.Analysis.SpecialFunctions.Log.Basic
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Tactic
import Formal.Stats.Divergence

/-!
# InfoNCE lower bound on mutual information, and four elementary identities

* **Genuine result.** `infonce_lower_bound`: for a finite joint law `P` on `X × Y` with positive
  marginals and every critic `f`, `log K - L_InfoNCE(f) ≤ I(X;Y)`, with `L_InfoNCE` the loss over one
  positive and `K - 1` independent negatives (van den Oord, Li and Vinyals 2018; Poole et al. 2019).
  Also `infoNCE_nonneg` and `infoNCE_const_critic`.
* **Elementary identities (labelled as such).** `infonce_sample_loss_basic` (per-sample softmax loss
  is `≥ 0` and `= log K` at tied logits), `align_unif_decomp` (unit-vector identity),
  `ewc_quadratic_minimizer` (completing the square), `kv_cache_logit_err` (Cauchy-Schwarz),
  `attn_sink_floor` (arithmetic).
-/

namespace Formal.Stats.ContrastiveInfo

open scoped BigOperators

/-- **Elementary.** For `K ≥ 1` logits `s : Fin K → ℝ` and positive index `i0`, the per-sample
loss `L = log (∑ j, exp (s j - s i0))` is nonnegative, and equals `log K` when all logits tie.
(`log K - L ≤ log K` is `L ≥ 0`; this is a statement about the loss, not about mutual
information; for the mutual-information bound see `infonce_lower_bound`.) -/
theorem infonce_sample_loss_basic (K : ℕ) (_hK : 1 ≤ K) (s : Fin K → ℝ) (i0 : Fin K) :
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

/-- **Elementary identity** (used in Wang and Isola 2020, Section 3). For unit embeddings `‖u‖ = 1, ‖v‖ = 1` in any real inner product space and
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

/-- **Elementary (completing the square).** For `h2 > 0`, `F > 0` and `θ1, θ2`, the quadratic
`J(θ) = (h2 / 2)(θ - θ2)^2 + (F / 2)(θ - θ1)^2` satisfies
`J θ = Jmin + ((h2 + F) / 2)(θ - θ*)^2` with `θ* = (h2 θ2 + F θ1) / (h2 + F)` and
`Jmin = (1 / 2)(h2 F / (h2 + F))(θ2 - θ1)^2`; hence `θ*` is the unique minimizer
(`J θ = Jmin → θ = θ*`) and `Jmin > 0` iff `θ1 ≠ θ2`. This is the weighted-sum (EWC-style
quadratic) minimizer only; no Pareto-front statement is made. -/
theorem ewc_quadratic_minimizer (h2 F th1 th2 th : ℝ) (hh : 0 < h2) (hF : 0 < F) :
    let thStar := (h2 * th2 + F * th1) / (h2 + F)
    let J := fun x => (h2 / 2) * (x - th2) ^ 2 + (F / 2) * (x - th1) ^ 2
    let Jmin := (1 / 2 : ℝ) * (h2 * F / (h2 + F)) * (th2 - th1) ^ 2
    (J th = Jmin + ((h2 + F) / 2) * (th - thStar) ^ 2) ∧
    (Jmin ≤ J th) ∧
    (th1 ≠ th2 → 0 < Jmin) ∧
    (J th = Jmin → th = thStar) := by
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
  refine ⟨hid, hle, ?_, ?_⟩
  · intro hne
    have hsq : 0 < (th2 - th1) ^ 2 := sq_pos_of_ne_zero (sub_ne_zero.mpr hne.symm)
    positivity
  · intro heq
    rw [hid] at heq
    have h0 : ((h2 + F) / 2) * (th - (h2 * th2 + F * th1) / (h2 + F)) ^ 2 = 0 := by linarith
    have h1 : (th - (h2 * th2 + F * th1) / (h2 + F)) ^ 2 = 0 := by
      rcases mul_eq_zero.mp h0 with h | h
      · exact absurd h (by positivity)
      · exact h
    have := pow_eq_zero_iff (two_ne_zero) |>.mp h1
    linarith

/-- **Elementary (Cauchy-Schwarz).**
In any real inner product space, approximating key `k` by `kHat` with
`‖k - kHat‖ ≤ ε` perturbs scaled attention logit `inner ℝ q k / √d` (`d > 0`)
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

/-- **Elementary arithmetic.**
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


/-! ## InfoNCE lower bound on mutual information (finite spaces) -/

section InfoNCE

variable {X Y : Type*} [Fintype X] [Fintype Y]

/-- Marginal of `P` on `X`. -/
noncomputable def pX (P : X → Y → ℝ) (x : X) : ℝ := ∑ y, P x y

/-- Marginal of `P` on `Y`. -/
noncomputable def pY (P : X → Y → ℝ) (y : Y) : ℝ := ∑ x, P x y

/-- Mutual information `I(X;Y) = ∑ P log (P / (P_X P_Y))` (nats). -/
noncomputable def mi (P : X → Y → ℝ) : ℝ :=
  ∑ x, ∑ y, P x y * Real.log (P x y / (pX P x * pY P y))

/-- Product of the marginal weights of the `K - 1` negatives (all slots except `k`). -/
noncomputable def negW {K : ℕ} (P : X → Y → ℝ) (k : Fin K) (ys : Fin K → Y) : ℝ :=
  ∏ j ∈ Finset.univ.erase k, pY P (ys j)

/-- Probability of the sample `(x, ys)` when the positive `y ~ P(· | x)` sits in slot `k` and the
other `K - 1` slots hold independent draws from the marginal `P_Y`. -/
noncomputable def slotProb {K : ℕ} (P : X → Y → ℝ) (k : Fin K) (x : X) (ys : Fin K → Y) : ℝ :=
  P x (ys k) * negW P k ys

/-- Softmax of the critic `f(x, ·)` over the `K` candidates, evaluated at slot `k`. -/
noncomputable def critSoftmax {K : ℕ} (f : X → Y → ℝ) (k : Fin K) (x : X) (ys : Fin K → Y) : ℝ :=
  Real.exp (f x (ys k)) / ∑ j, Real.exp (f x (ys j))

/-- InfoNCE loss with critic `f` and `K` candidates (one positive, `K - 1` negatives), averaged
over the slot `k` of the positive (all slots give the same value by symmetry):
`L = -(1/K) ∑_k E_{slotProb k} [log softmax_k]`. -/
noncomputable def infoNCE {K : ℕ} (P : X → Y → ℝ) (f : X → Y → ℝ) : ℝ :=
  -(1 / (K : ℝ)) * ∑ k : Fin K, ∑ x, ∑ ys : Fin K → Y,
    slotProb P k x ys * Real.log (critSoftmax f k x ys)

/-- Slot marginalisation for independent draws. -/
theorem sum_slot_marginal {K : ℕ} (k : Fin K) (w h : Y → ℝ) (hw : ∑ y, w y = 1) :
    ∑ ys : Fin K → Y, h (ys k) * ∏ j ∈ Finset.univ.erase k, w (ys j) = ∑ y, h y := by
  classical
  let g : Fin K → Y → ℝ := fun j y => if j = k then h y else w y
  have e1 : ∀ ys : Fin K → Y,
      h (ys k) * ∏ j ∈ Finset.univ.erase k, w (ys j) = ∏ j, g j (ys j) := by
    intro ys
    rw [← Finset.mul_prod_erase Finset.univ (fun j => g j (ys j)) (Finset.mem_univ k)]
    congr 1
    · simp [g]
    · refine Finset.prod_congr rfl fun j hj => ?_
      simp [g, Finset.ne_of_mem_erase hj]
  simp_rw [e1]
  have h2 := Finset.prod_univ_sum (fun _ : Fin K => (Finset.univ : Finset Y)) (fun j y => g j y)
  rw [Fintype.piFinset_univ] at h2
  rw [← h2, ← Finset.mul_prod_erase Finset.univ (fun j => ∑ y, g j y) (Finset.mem_univ k)]
  have h3 : ∀ j ∈ Finset.univ.erase k, ∑ y, g j y = 1 := by
    intro j hj
    simp [g, Finset.ne_of_mem_erase hj, hw]
  rw [Finset.prod_congr rfl h3]
  simp [g]

/-- `∑_ys ∏_j w (ys j) = 1` for a probability vector `w`. -/
theorem sum_pi_prod {K : ℕ} (w : Y → ℝ) (hw : ∑ y, w y = 1) :
    ∑ ys : Fin K → Y, ∏ j, w (ys j) = 1 := by
  have h2 := Finset.prod_univ_sum (fun _ : Fin K => (Finset.univ : Finset Y)) (fun _ y => w y)
  rw [Fintype.piFinset_univ] at h2
  rw [← h2]
  simp [hw]

variable {K : ℕ}

theorem pX_pos_of {P : X → Y → ℝ} {x : X} (hP : ∀ x y, 0 ≤ P x y) {y : Y} (h : 0 < P x y) :
    0 < pX P x := lt_of_lt_of_le h
  (Finset.single_le_sum (f := fun y => P x y) (fun y _ => hP x y) (Finset.mem_univ y))

theorem negW_nonneg {P : X → Y → ℝ} (hP : ∀ x y, 0 ≤ P x y) (k : Fin K) (ys : Fin K → Y) :
    0 ≤ negW P k ys :=
  Finset.prod_nonneg fun j _ => Finset.sum_nonneg fun x _ => hP x (ys j)

theorem slotProb_nonneg {P : X → Y → ℝ} (hP : ∀ x y, 0 ≤ P x y) (k : Fin K) (x : X)
    (ys : Fin K → Y) : 0 ≤ slotProb P k x ys :=
  mul_nonneg (hP _ _) (negW_nonneg hP k ys)

/-- Reference product law of `x` and `K` independent draws from the marginals. -/
noncomputable def refProb (P : X → Y → ℝ) (x : X) (ys : Fin K → Y) : ℝ :=
  pX P x * ∏ j, pY P (ys j)

/-- Likelihood ratio at slot `k`. -/
noncomputable def ratio (P : X → Y → ℝ) (k : Fin K) (x : X) (ys : Fin K → Y) : ℝ :=
  P x (ys k) / (pX P x * pY P (ys k))

theorem slotProb_eq {P : X → Y → ℝ} (hX : ∀ x, 0 < pX P x) (hY : ∀ y, 0 < pY P y)
    (k : Fin K) (x : X) (ys : Fin K → Y) :
    slotProb P k x ys = refProb P x ys * ratio P k x ys := by
  unfold slotProb refProb ratio negW
  rw [← Finset.mul_prod_erase Finset.univ (fun j => pY P (ys j)) (Finset.mem_univ k)]
  have := hX x
  have := hY (ys k)
  field_simp

theorem sum_slotProb {P : X → Y → ℝ} (hP1 : ∑ x, ∑ y, P x y = 1)
    (hY1 : ∑ y, pY P y = 1) (k : Fin K) :
    ∑ x, ∑ ys : Fin K → Y, slotProb P k x ys = 1 := by
  have h : ∀ x, ∑ ys : Fin K → Y, slotProb P k x ys = ∑ y, P x y := fun x =>
    sum_slot_marginal k (pY P) (fun y => P x y) hY1
  simp_rw [h]
  exact hP1

theorem sum_refProb {P : X → Y → ℝ} (hX1 : ∑ x, pX P x = 1) (hY1 : ∑ y, pY P y = 1) :
    ∑ x, ∑ ys : Fin K → Y, refProb P x ys = 1 := by
  unfold refProb
  simp_rw [← Finset.mul_sum, sum_pi_prod (pY P) hY1, mul_one]
  exact hX1

theorem sum_slotProb_log_ratio {P : X → Y → ℝ} (hY1 : ∑ y, pY P y = 1) (k : Fin K) :
    ∑ x, ∑ ys : Fin K → Y, slotProb P k x ys * Real.log (ratio P k x ys) = mi P := by
  unfold mi
  refine Finset.sum_congr rfl fun x _ => ?_
  have h := sum_slot_marginal k (pY P) (fun y => P x y * Real.log (P x y / (pX P x * pY P y))) hY1
  rw [← h]
  refine Finset.sum_congr rfl fun ys _ => ?_
  unfold slotProb ratio negW
  ring

end InfoNCE

section InfoNCEMain

variable {X Y : Type*} [Fintype X] [Fintype Y] {K : ℕ}

/-- Unnormalised Gibbs inequality: `∑ a log (b / a) ≤ ∑ b - ∑ a` for `a, b ≥ 0`, `b > 0` where
`a ≠ 0`. -/
theorem sum_mul_log_div_le {ι : Type*} [Fintype ι] {a b : ι → ℝ}
    (ha : ∀ x, 0 ≤ a x) (hb : ∀ x, 0 ≤ b x) (hab : ∀ x, a x ≠ 0 → 0 < b x) :
    ∑ x, a x * Real.log (b x / a x) ≤ ∑ x, b x - ∑ x, a x := by
  rw [← Finset.sum_sub_distrib]
  refine Finset.sum_le_sum fun x _ => ?_
  by_cases h : a x = 0
  · simp [h, hb x]
  · have hapos : 0 < a x := lt_of_le_of_ne (ha x) (Ne.symm h)
    have hl := Real.log_le_sub_one_of_pos (div_pos (hab x h) hapos)
    have hm := mul_le_mul_of_nonneg_left hl hapos.le
    have e : a x * (b x / a x - 1) = b x - a x := by field_simp
    linarith

/-- Cross-entropy against a softmax is at least the entropy of the posterior:
for `a ≥ 0` and a positive probability vector `s`,
`∑ a log s ≤ ∑ a (log a - log ∑ a)`. -/
theorem sum_mul_log_le_posterior {ι : Type*} [Fintype ι] {a s : ι → ℝ}
    (ha : ∀ i, 0 ≤ a i) (hs : ∀ i, 0 < s i) (hs1 : ∑ i, s i = 1) :
    ∑ i, a i * Real.log (s i) ≤ ∑ i, a i * (Real.log (a i) - Real.log (∑ j, a j)) := by
  set W := ∑ j, a j with hW
  by_cases hW0 : W = 0
  · have : ∀ i, a i = 0 := fun i => by
      have h := Finset.single_le_sum (f := a) (fun j _ => ha j) (Finset.mem_univ i)
      have : a i ≤ 0 := by rw [← hW0]; exact h
      exact le_antisymm this (ha i)
    simp [this]
  · have hWpos : 0 < W := lt_of_le_of_ne (Finset.sum_nonneg fun i _ => ha i) (Ne.symm hW0)
    have h1 := sum_mul_log_div_le (a := a) (b := fun i => W * s i) ha
      (fun i => (mul_pos hWpos (hs i)).le) (fun i _ => mul_pos hWpos (hs i))
    have h2 : ∑ i, W * s i = W := by rw [← Finset.mul_sum, hs1, mul_one]
    rw [h2, ← hW, sub_self] at h1
    have key : ∀ i, a i * Real.log (W * s i / a i) =
        a i * Real.log (s i) + a i * (Real.log W - Real.log (a i)) := by
      intro i
      by_cases h : a i = 0
      · simp [h]
      · have hpos : 0 < a i := lt_of_le_of_ne (ha i) (Ne.symm h)
        rw [Real.log_div (mul_pos hWpos (hs i)).ne' h, Real.log_mul hWpos.ne' (hs i).ne']
        ring
    simp only [key, Finset.sum_add_distrib] at h1
    have e : ∀ i, a i * (Real.log (a i) - Real.log W) =
        -(a i * (Real.log W - Real.log (a i))) := fun i => by ring
    simp only [e, Finset.sum_neg_distrib]
    linarith

theorem sum_kxy_comm (F : Fin K → X → (Fin K → Y) → ℝ) :
    ∑ k, ∑ x, ∑ ys, F k x ys = ∑ x, ∑ ys, ∑ k, F k x ys := by
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [Finset.sum_comm]

/-- Total slot weight at `(x, ys)`. -/
noncomputable def totalProb (P : X → Y → ℝ) (x : X) (ys : Fin K → Y) : ℝ :=
  ∑ k, slotProb P k x ys

theorem refProb_pos {P : X → Y → ℝ} (hX : ∀ x, 0 < pX P x) (hY : ∀ y, 0 < pY P y)
    (x : X) (ys : Fin K → Y) : 0 < refProb P x ys :=
  mul_pos (hX x) (Finset.prod_pos fun j _ => hY (ys j))

/-- Per-term identity `Q (log Q - log W) = Q log r - Q (log W - log P0)`. -/
theorem slot_term_identity {P : X → Y → ℝ} (hP : ∀ x y, 0 ≤ P x y)
    (hX : ∀ x, 0 < pX P x) (hY : ∀ y, 0 < pY P y) (k : Fin K) (x : X) (ys : Fin K → Y)
    (W : ℝ) :
    slotProb P k x ys * (Real.log (slotProb P k x ys) - Real.log W) =
      slotProb P k x ys * Real.log (ratio P k x ys) -
        slotProb P k x ys * (Real.log W - Real.log (refProb P x ys)) := by
  by_cases h : slotProb P k x ys = 0
  · simp [h]
  · have hQ : 0 < slotProb P k x ys := lt_of_le_of_ne (slotProb_nonneg hP k x ys) (Ne.symm h)
    have hP0 := refProb_pos hX hY (K := K) x ys
    have hr : 0 < ratio P k x ys := by
      have := slotProb_eq hX hY k x ys
      rw [this] at hQ
      exact pos_of_mul_pos_right hQ hP0.le
    have hlog : Real.log (slotProb P k x ys) =
        Real.log (refProb P x ys) + Real.log (ratio P k x ys) := by
      rw [slotProb_eq hX hY k x ys, Real.log_mul hP0.ne' hr.ne']
    rw [hlog]
    ring

/-- Gibbs step: `∑ W (log W - log P0) ≥ K log K`. -/
theorem total_gibbs {P : X → Y → ℝ} (hK : 1 ≤ K) (hP : ∀ x y, 0 ≤ P x y)
    (hP1 : ∑ x, ∑ y, P x y = 1) (hX : ∀ x, 0 < pX P x) (hY : ∀ y, 0 < pY P y)
    (hX1 : ∑ x, pX P x = 1) (hY1 : ∑ y, pY P y = 1) :
    (K : ℝ) * Real.log (K : ℝ) ≤
      ∑ x, ∑ ys : Fin K → Y, totalProb P x ys *
        (Real.log (totalProb P x ys) - Real.log (refProb P x ys)) := by
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  set W : X × (Fin K → Y) → ℝ := fun z => totalProb P z.1 z.2 with hWdef
  set q : X × (Fin K → Y) → ℝ := fun z => refProb P z.1 z.2 with hqdef
  have hW0 : ∀ z, 0 ≤ W z := fun z =>
    Finset.sum_nonneg fun k _ => slotProb_nonneg hP k z.1 z.2
  have hWsum : ∑ z, W z = K := by
    simp only [hWdef, Fintype.sum_prod_type]
    unfold totalProb
    have : ∑ x, ∑ ys : Fin K → Y, ∑ k, slotProb P k x ys =
        ∑ k, ∑ x, ∑ ys : Fin K → Y, slotProb P k x ys := (sum_kxy_comm _).symm
    rw [this]
    simp [sum_slotProb hP1 hY1]
  have hq0 : ∀ z, 0 < q z := fun z => refProb_pos hX hY z.1 z.2
  have hq1 : ∑ z, q z = 1 := by
    simp only [hqdef, Fintype.sum_prod_type]
    exact sum_refProb hX1 hY1
  have hp1 : ∑ z, W z / K = 1 := by
    rw [← Finset.sum_div, hWsum]; exact div_self hKpos.ne'
  have hkl := Solved.Stats.finKL_nonneg (p := fun z => W z / K) (q := q)
    (fun z => div_nonneg (hW0 z) hKpos.le) (fun z => (hq0 z).le) hp1 hq1 (fun z _ => hq0 z)
  unfold Solved.Stats.finKL at hkl
  have hterm : ∀ z, W z / K * Real.log (W z / K / q z) =
      (1 / K) * (W z * (Real.log (W z) - Real.log (q z))) - W z / K * Real.log K := by
    intro z
    by_cases h : W z = 0
    · simp [h]
    · have hpos : 0 < W z := lt_of_le_of_ne (hW0 z) (Ne.symm h)
      rw [Real.log_div (div_pos hpos hKpos).ne' (hq0 z).ne', Real.log_div hpos.ne' hKpos.ne']
      field_simp
      ring
  simp only [hterm, Finset.sum_sub_distrib, ← Finset.mul_sum] at hkl
  have hsplit : ∑ z, W z / (K : ℝ) * Real.log K = Real.log K := by
    rw [← Finset.sum_mul, hp1, one_mul]
  rw [hsplit] at hkl
  have hKne : (K : ℝ) ≠ 0 := hKpos.ne'
  have h2 : Real.log K ≤ (1 / K) * ∑ z, W z * (Real.log (W z) - Real.log (q z)) := by
    have : (K : ℝ) / K = 1 := div_self hKne
    linarith [hkl]
  have h3 : (K : ℝ) * Real.log K ≤ ∑ z, W z * (Real.log (W z) - Real.log (q z)) := by
    have := mul_le_mul_of_nonneg_left h2 hKpos.le
    have e : (K : ℝ) * ((1 / K) * ∑ z, W z * (Real.log (W z) - Real.log (q z))) =
        ∑ z, W z * (Real.log (W z) - Real.log (q z)) := by field_simp
    linarith
  simpa [hWdef, hqdef, Fintype.sum_prod_type] using h3

/-- **InfoNCE lower bound on mutual information** (van den Oord, Li and Vinyals 2018;
Poole et al. 2019), finite version, for an arbitrary critic `f`.
Let `P` be a joint law on `X × Y` with strictly positive marginals, `K ≥ 1`. For every critic
`f : X → Y → ℝ`, `log K - L_InfoNCE(f) ≤ I(X;Y)`, where `L_InfoNCE` is the loss with one positive
and `K - 1` independent negatives drawn from the marginal `P_Y`. -/
theorem infonce_lower_bound (hK : 1 ≤ K) {P : X → Y → ℝ} (hP : ∀ x y, 0 ≤ P x y)
    (hP1 : ∑ x, ∑ y, P x y = 1) (hX : ∀ x, 0 < pX P x) (hY : ∀ y, 0 < pY P y)
    (f : X → Y → ℝ) :
    Real.log (K : ℝ) - infoNCE (K := K) P f ≤ mi P := by
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  have hX1 : ∑ x, pX P x = 1 := hP1
  have hY1 : ∑ y, pY P y = 1 := by
    unfold pY; rw [Finset.sum_comm]; exact hP1
  -- pointwise Gibbs step
  have hpt : ∀ (x : X) (ys : Fin K → Y),
      ∑ k, slotProb P k x ys * Real.log (critSoftmax f k x ys) ≤
        ∑ k, slotProb P k x ys * (Real.log (slotProb P k x ys) -
          Real.log (totalProb P x ys)) := by
    intro x ys
    have hden : 0 < ∑ j, Real.exp (f x (ys j)) := by
      have : Nonempty (Fin K) := ⟨⟨0, hK⟩⟩
      exact Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
    have hs : ∀ k, 0 < critSoftmax f k x ys := fun k => div_pos (Real.exp_pos _) hden
    have hs1 : ∑ k, critSoftmax f k x ys = 1 := by
      unfold critSoftmax
      rw [← Finset.sum_div]; exact div_self hden.ne'
    exact sum_mul_log_le_posterior (a := fun k => slotProb P k x ys) (s := fun k => critSoftmax f k x ys)
      (fun k => slotProb_nonneg hP k x ys) hs hs1
  have hA : ∑ k, ∑ x, ∑ ys : Fin K → Y, slotProb P k x ys * Real.log (critSoftmax f k x ys) ≤
      ∑ x, ∑ ys : Fin K → Y, ∑ k, slotProb P k x ys *
        (Real.log (slotProb P k x ys) - Real.log (totalProb P x ys)) := by
    rw [sum_kxy_comm]
    exact Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun ys _ => hpt x ys
  have hB : ∑ x, ∑ ys : Fin K → Y, ∑ k, slotProb P k x ys *
        (Real.log (slotProb P k x ys) - Real.log (totalProb P x ys)) =
      (K : ℝ) * mi P - ∑ x, ∑ ys : Fin K → Y, totalProb P x ys *
        (Real.log (totalProb P x ys) - Real.log (refProb P x ys)) := by
    have e1 : ∀ x (ys : Fin K → Y), ∑ k, slotProb P k x ys *
        (Real.log (slotProb P k x ys) - Real.log (totalProb P x ys)) =
        ∑ k, slotProb P k x ys * Real.log (ratio P k x ys) -
          totalProb P x ys * (Real.log (totalProb P x ys) - Real.log (refProb P x ys)) := by
      intro x ys
      simp only [slot_term_identity hP hX hY, Finset.sum_sub_distrib, ← Finset.sum_mul]
      rfl
    simp only [e1, Finset.sum_sub_distrib]
    congr 1
    have : ∑ x, ∑ ys : Fin K → Y, ∑ k, slotProb P k x ys * Real.log (ratio P k x ys) =
        ∑ k, ∑ x, ∑ ys : Fin K → Y, slotProb P k x ys * Real.log (ratio P k x ys) :=
      (sum_kxy_comm _).symm
    rw [this]
    simp [sum_slotProb_log_ratio hY1]
  have hG := total_gibbs hK hP hP1 hX hY hX1 hY1
  have hL : infoNCE (K := K) P f = -(1 / (K : ℝ)) * ∑ k, ∑ x, ∑ ys : Fin K → Y,
      slotProb P k x ys * Real.log (critSoftmax f k x ys) := rfl
  rw [hL]
  have hle : ∑ k, ∑ x, ∑ ys : Fin K → Y, slotProb P k x ys * Real.log (critSoftmax f k x ys) ≤
      (K : ℝ) * mi P - (K : ℝ) * Real.log K := by linarith
  have h2 : -(1 / (K : ℝ)) * ((K : ℝ) * mi P - (K : ℝ) * Real.log K) =
      Real.log K - mi P := by field_simp; ring
  have h3 : -(1 / (K : ℝ)) * ((K : ℝ) * mi P - (K : ℝ) * Real.log K) ≤
      -(1 / (K : ℝ)) * ∑ k, ∑ x, ∑ ys : Fin K → Y,
        slotProb P k x ys * Real.log (critSoftmax f k x ys) :=
    mul_le_mul_of_nonpos_left hle (by
      have : 0 < 1 / (K : ℝ) := by positivity
      linarith)
  linarith

/-- The InfoNCE loss is nonnegative (each softmax is at most `1`). -/
theorem infoNCE_nonneg (hK : 1 ≤ K) {P : X → Y → ℝ} (hP : ∀ x y, 0 ≤ P x y) (f : X → Y → ℝ) :
    0 ≤ infoNCE (K := K) P f := by
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  unfold infoNCE
  have hsum : ∑ k, ∑ x, ∑ ys : Fin K → Y, slotProb P k x ys * Real.log (critSoftmax f k x ys)
      ≤ 0 := by
    refine Finset.sum_nonpos fun k _ => Finset.sum_nonpos fun x _ =>
      Finset.sum_nonpos fun ys _ => ?_
    have hden : 0 < ∑ j, Real.exp (f x (ys j)) := by
      have : Nonempty (Fin K) := ⟨⟨0, hK⟩⟩
      exact Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty
    have hle : critSoftmax f k x ys ≤ 1 := by
      unfold critSoftmax
      rw [div_le_one hden]
      exact Finset.single_le_sum (f := fun j => Real.exp (f x (ys j)))
        (fun j _ => (Real.exp_pos _).le) (Finset.mem_univ k)
    have hpos : 0 < critSoftmax f k x ys := div_pos (Real.exp_pos _) hden
    exact mul_nonpos_of_nonneg_of_nonpos (slotProb_nonneg hP k x ys)
      (Real.log_nonpos hpos.le hle)
  have : 0 ≤ (1 / (K : ℝ)) := by positivity
  nlinarith

/-- A constant critic is uninformative: the loss is exactly `log K`, so the bound reads
`0 ≤ I(X;Y)` (strictly slack when `I > 0`). -/
theorem infoNCE_const_critic (hK : 1 ≤ K) {P : X → Y → ℝ} (hP1 : ∑ x, ∑ y, P x y = 1)
    (c : ℝ) :
    infoNCE (K := K) P (fun _ _ => c) = Real.log K := by
  have hKpos : (0 : ℝ) < K := by exact_mod_cast hK
  have hY1 : ∑ y, pY P y = 1 := by
    unfold pY; rw [Finset.sum_comm]; exact hP1
  have hsm : ∀ (k : Fin K) (x : X) (ys : Fin K → Y),
      critSoftmax (fun _ _ => c) k x ys = 1 / K := by
    intro k x ys
    unfold critSoftmax
    simp
    field_simp
  unfold infoNCE
  simp only [hsm]
  simp_rw [← Finset.sum_mul]
  have h1 : ∀ k : Fin K, ∑ x, ∑ ys : Fin K → Y, slotProb P k x ys = 1 :=
    fun k => sum_slotProb hP1 hY1 k
  simp only [h1]
  simp [Real.log_div, Real.log_inv]
  field_simp

end InfoNCEMain

end Formal.Stats.ContrastiveInfo
