import Formal.Stats.Divergence
import Formal.Stats.GoodhartBounds

/-!
# Non-Asymptotic Distribution-Shift Generalization, Importance-Weight Variance, and Multi-Target Conflict

Machine-checked Lean 4 / Mathlib formalization of finite-space distribution-shift bounds,
covariate-shift importance weighting, active target-domain anchoring, Kantorovich–Rubinstein
coupling envelopes, and multi-target Bayes-conflict lower bounds on finite spaces.

## Main theorems
1. `tv_risk_shift_envelope`: oscillation total-variation risk-shift bound
   `|E_Q[ℓ] - E_P[ℓ]| ≤ (b - a) * TV(P, Q)` for `ℓ ∈ [a, b]`, with an explicit two-level witness
   attaining equality for every `P, Q`.
2. `iw_variance_explosion`: exact covariate-shift importance-weighted risk unbiasedness, second-moment
   identity `E_P[(w ℓ)²] = E_Q[w ℓ²]`, variance decomposition
   `Var_P(w ℓ) = E_Q[(w - 1) ℓ²] + Var_Q(ℓ)`, two-sided second-moment/variance bounds
   `c² (1 + χ²(Q ‖ P)) ≤ E_P[(w ℓ)²]` and `c² (1 + χ²(Q ‖ P)) - (E_Q[ℓ])² ≤ Var_P(w ℓ)` for
   `0 ≤ c ≤ ℓ`, and exact Kish effective-sample variance factor `Var_P(w) = χ²(Q ‖ P)`.
3. `tv_domain_adapt_bound`: a total-variation triangle-inequality bound (NOT the `d_{HΔH}` bound of
   Ben-David et al.)
   `R_Q(h) ≤ R_P(h) + TV(P, Q) + (R_P(h*) + R_Q(h*))` for `[0, 1]`-valued `h, h*` with absolute loss,
   the covariate-shift specialization, and the concept-drift lower bound
   `R_P(h) + R_Q(h) ≥ ∑ x, min(P x, Q x) * |f_P x - f_Q x|` with an attaining witness;
   `covariate_shift_tv_attained`: the constant `1` in front of `TV` is attained for covariate shift;
   `ben_david_hdh_bound`: the d_{HΔH} bound of Ben-David et al. (2010; Lemma 3 with the proof of Thm 2, pp. 157-158) for a finite class `H` of
   `{0,1}`-valued hypotheses on a finite space with `0-1` risk.
4. `wasserstein1_risk_shift`: general Kantorovich–Rubinstein coupling shift bound
   `|E_Q[ℓ] - E_P[ℓ]| ≤ L * ∑ x, ∑ y, π(x, y) d(x, y)` for any coupling `π` and `L`-Lipschitz loss,
   plus an explicit optimal `0`-`1` coupling attaining cost `TV(P, Q)`.
5. `multi_target_bayes_conflict`: exact multi-target Pythagorean risk decomposition
   `∑ s, π_s E_{P_s}[(h - y_s)²] = E_{P̄}[(h - ȳ)²] + C(π, P, y)`, universal mixture and worst-case
   minimax risk floor `max_s R_s(h) ≥ C(π, P, y)`, and the closed-form shared-marginal pairwise
   conflict formula `C(π, P, y) = (1/2) ∑ s, ∑ t, π_s π_t E_P[(y_s - y_t)²]`.
6. `active_anchoring_chi2_collapse`: for any mixture source `P_λ = (1 - λ) P + λ Q` (`λ ∈ (0, 1]`),
   universal support-independent variance cap `χ²(Q ‖ P_λ) ≤ (1 - λ) / λ` (equality iff disjoint
   supports `∀ x, P x * Q x = 0` for `λ < 1`), linear contraction
   `χ²(Q ‖ P_{λ₂}) ≤ ((1 - λ₂) / (1 - λ₁)) χ²(Q ‖ P_{λ₁})` for `0 < λ₁ ≤ λ₂ ≤ 1`, and
   `χ²(Q ‖ P_λ) ≤ (1 - λ) χ²(Q ‖ P)` whenever `P > 0`.
7. `clipped_iw_bias_variance_tradeoff`: clipped importance-weighting bias and variance bounds
   for `w_M = min(Q / P, M)` (`M > 0`, `0 ≤ ℓ ≤ B`):
   `0 ≤ E_Q[ℓ] - E_P[w_M ℓ] ≤ (B / (4 M)) (1 + χ²(Q ‖ P))` and
   `Var_P(w_M ℓ) ≤ E_P[(w_M ℓ)²] ≤ B² M`.
8. `shift_envelope_hierarchy`: unified TV / Pinsker / Popoviciu / `χ²` shift-envelope hierarchy.
-/

open scoped BigOperators

namespace Solved.Stats.Shift

open Solved.Stats Solved.Stats.Goodhart

/-! ### Helper identities on finite spaces -/

private lemma finMean_sub_const {α : Type*} [Fintype α] {p : α → ℝ} (hp1 : ∑ x, p x = 1)
    (f : α → ℝ) (c : ℝ) :
    finMean p (fun x => f x - c) = finMean p f - c := by
  unfold finMean
  simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp1, one_mul]

private lemma finVar_eq_second_moment_sub_sq {α : Type*} [Fintype α] {p : α → ℝ}
    (hp1 : ∑ x, p x = 1) (f : α → ℝ) :
    finVar p f = finMean p (fun x => f x ^ 2) - finMean p f ^ 2 := by
  unfold finVar finMean
  have hexp : ∀ x, p x * (f x - ∑ y, p y * f y) ^ 2
      = p x * f x ^ 2 - 2 * (∑ y, p y * f y) * (p x * f x) + (∑ y, p y * f y) ^ 2 * p x := by
    intro x; ring
  simp_rw [hexp, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hp1, mul_one]
  ring

private lemma popoviciu_var_bound {α : Type*} [Fintype α] {p : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1)
    {ℓ : α → ℝ} {a b : ℝ} (hlo : ∀ x, a ≤ ℓ x) (hhi : ∀ x, ℓ x ≤ b) :
    finVar p ℓ ≤ (b - a) ^ 2 / 4 := by
  let m : ℝ := (a + b) / 2
  have hshift : finVar p ℓ ≤ ∑ x, p x * (ℓ x - m) ^ 2 := by
    have hident : ∑ x, p x * (ℓ x - m) ^ 2 = finVar p ℓ + (finMean p ℓ - m) ^ 2 := by
      unfold finVar finMean
      have hexp : ∀ x, p x * (ℓ x - m) ^ 2
          = p x * (ℓ x - ∑ y, p y * ℓ y) ^ 2
            + 2 * (∑ y, p y * ℓ y - m) * (p x * (ℓ x - ∑ y, p y * ℓ y))
            + (∑ y, p y * ℓ y - m) ^ 2 * p x := by
        intro x; ring
      simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum, hp1, mul_one]
      have hzero : ∑ x, p x * (ℓ x - ∑ y, p y * ℓ y) = 0 := by
        simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hp1, one_mul, sub_self]
      rw [hzero, mul_zero, add_zero]
    nlinarith [sq_nonneg (finMean p ℓ - m)]
  have hpt : ∀ x, p x * (ℓ x - m) ^ 2 ≤ p x * ((b - a) ^ 2 / 4) := fun x => by
    have hsq : (ℓ x - m) ^ 2 ≤ (b - a) ^ 2 / 4 := by
      have h1 : -(b - a) / 2 ≤ ℓ x - m := by dsimp only [m]; linarith [hlo x]
      have h2 : ℓ x - m ≤ (b - a) / 2 := by dsimp only [m]; linarith [hhi x]
      nlinarith
    exact mul_le_mul_of_nonneg_left hsq (hp0 x)
  calc finVar p ℓ ≤ ∑ x, p x * (ℓ x - m) ^ 2 := hshift
    _ ≤ ∑ x, p x * ((b - a) ^ 2 / 4) := Finset.sum_le_sum fun x _ => hpt x
    _ = (b - a) ^ 2 / 4 := by rw [← Finset.sum_mul, hp1, one_mul]

private lemma chi2_eq_sum_sq_div_sub_one {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp1 : ∑ x, p x = 1) (hq1 : ∑ x, q x = 1)
    (habs : ∀ x, p x = 0 → q x = 0) :
    finChi2 q p = (∑ x, q x ^ 2 / p x) - 1 := by
  unfold finChi2
  have hterm : ∀ x, p x * (q x / p x - 1) ^ 2 = q x ^ 2 / p x - 2 * q x + p x := by
    intro x
    by_cases hpz : p x = 0
    · have hqz := habs x hpz
      simp [hpz, hqz]
    · field_simp [hpz]; ring
  simp_rw [hterm, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hq1, hp1]
  ring

/-! ### Theorem 1: TV oscillation risk-shift envelope with attaining loss -/

/-- **Theorem 1 (Total-variation risk-shift envelope & attaining loss)**:
For any finite distributions `p, q` and any loss `ℓ` bounded in `[a, b]`:
1. `|E_q[ℓ] - E_p[ℓ]| ≤ (b - a) * TV(p, q)`,
2. The two-level loss `ℓ*(x) = if p x ≤ q x then b else a` lies in `[a, b]` and attains exact
   equality `E_q[ℓ*] - E_p[ℓ*] = (b - a) * TV(p, q)`. -/
theorem tv_risk_shift_envelope {α : Type*} [Fintype α]
    {p q : α → ℝ} (hp1 : ∑ x, p x = 1) (hq1 : ∑ x, q x = 1)
    {a b : ℝ} (hab : a ≤ b) :
    (∀ ℓ : α → ℝ, (∀ x, a ≤ ℓ x) → (∀ x, ℓ x ≤ b) →
      |finMean q ℓ - finMean p ℓ| ≤ (b - a) * finTV p q)
    ∧ (let ℓstar : α → ℝ := fun x => if p x ≤ q x then b else a;
        (∀ x, a ≤ ℓstar x ∧ ℓstar x ≤ b)
          ∧ finMean q ℓstar - finMean p ℓstar = (b - a) * finTV p q) := by
  have hbound : ∀ ℓ : α → ℝ, (∀ x, a ≤ ℓ x) → (∀ x, ℓ x ≤ b) →
      |finMean q ℓ - finMean p ℓ| ≤ (b - a) * finTV p q := by
    intro ℓ hlo hhi
    let m : ℝ := (a + b) / 2
    have hdiff : finMean q ℓ - finMean p ℓ = ∑ x, (q x - p x) * (ℓ x - m) := by
      have h1 := finMean_sub_const hq1 ℓ m
      have h2 := finMean_sub_const hp1 ℓ m
      have : finMean q ℓ - finMean p ℓ
          = finMean q (fun x => ℓ x - m) - finMean p (fun x => ℓ x - m) := by linarith
      rw [this]
      unfold finMean
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun x _ => by ring
    rw [hdiff]
    calc |∑ x, (q x - p x) * (ℓ x - m)|
        ≤ ∑ x, |(q x - p x) * (ℓ x - m)| := Finset.abs_sum_le_sum_abs _ _
      _ = ∑ x, |q x - p x| * |ℓ x - m| := by simp_rw [abs_mul]
      _ ≤ ∑ x, |q x - p x| * ((b - a) / 2) := by
          refine Finset.sum_le_sum fun x _ => mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
          rw [abs_le]
          constructor <;> dsimp only [m] <;> linarith [hlo x, hhi x]
      _ = (b - a) * finTV p q := by
          unfold finTV
          rw [← Finset.sum_mul]
          have hsym : ∑ x, |q x - p x| = ∑ x, |p x - q x| :=
            Finset.sum_congr rfl fun x _ => abs_sub_comm (q x) (p x)
          rw [hsym]; ring
  refine ⟨hbound, ?_⟩
  let ℓstar : α → ℝ := fun x => if p x ≤ q x then b else a
  have hrange : ∀ x, a ≤ ℓstar x ∧ ℓstar x ≤ b := fun x => by
    dsimp only [ℓstar]; split_ifs <;> exact ⟨by linarith, by linarith⟩
  have hatt : finMean q ℓstar - finMean p ℓstar = (b - a) * finTV p q := by
    let m : ℝ := (a + b) / 2
    have hdiff : finMean q ℓstar - finMean p ℓstar = ∑ x, (q x - p x) * (ℓstar x - m) := by
      have h1 := finMean_sub_const hq1 ℓstar m
      have h2 := finMean_sub_const hp1 ℓstar m
      have : finMean q ℓstar - finMean p ℓstar
          = finMean q (fun x => ℓstar x - m) - finMean p (fun x => ℓstar x - m) := by linarith
      rw [this]; unfold finMean; rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun x _ => by ring
    rw [hdiff]
    have hpt : ∀ x, (q x - p x) * (ℓstar x - m) = ((b - a) / 2) * |p x - q x| := fun x => by
      dsimp only [ℓstar, m]
      split_ifs with h
      · rw [abs_of_nonpos (sub_nonpos.mpr h)]; ring
      · push Not at h
        rw [abs_of_nonneg (sub_nonneg.mpr (le_of_lt h))]; ring
    simp_rw [hpt, ← Finset.mul_sum]
    unfold finTV; ring
  exact ⟨hrange, hatt⟩

/-! ### Theorem 2: Exact covariate-shift importance-weighted variance explosion -/

/-- **Theorem 2 (Exact covariate-shift importance-weighted variance explosion)**:
Under covariate shift with importance weights `w(x) = q(x) / p(x)` (`p > 0`):
1. Unbiasedness: `E_p[w * ℓ] = E_q[ℓ]`,
2. Exact second-moment identity: `E_p[(w * ℓ)²] = E_q[w * ℓ²]`,
3. Exact variance decomposition: `Var_p(w * ℓ) = E_q[(w - 1) * ℓ²] + Var_q(ℓ)`,
4. Universal second-moment and variance explosion bounds: if `0 ≤ c ≤ ℓ(x)` for all `x`, then
   `c² * (1 + χ²(q ‖ p)) ≤ E_p[(w * ℓ)²]` and
   `c² * (1 + χ²(q ‖ p)) - (E_q[ℓ])² ≤ Var_p(w * ℓ)`,
5. Exact Kish effective-sample variance factor: `Var_p(w) = χ²(q ‖ p)`. -/
theorem iw_variance_explosion {α : Type*} [Fintype α]
    {p q : α → ℝ} (hp : ∀ x, 0 < p x) (hp1 : ∑ x, p x = 1)
    (hq0 : ∀ x, 0 ≤ q x) (hq1 : ∑ x, q x = 1) (ℓ : α → ℝ) :
    let w : α → ℝ := fun x => q x / p x
    finMean p (fun x => w x * ℓ x) = finMean q ℓ
      ∧ finMean p (fun x => (w x * ℓ x) ^ 2) = finMean q (fun x => w x * ℓ x ^ 2)
      ∧ finVar p (fun x => w x * ℓ x)
          = finMean q (fun x => (w x - 1) * ℓ x ^ 2) + finVar q ℓ
      ∧ (∀ c : ℝ, 0 ≤ c → (∀ x, c ≤ ℓ x) →
          c ^ 2 * (1 + finChi2 q p) ≤ finMean p (fun x => (w x * ℓ x) ^ 2)
            ∧ c ^ 2 * (1 + finChi2 q p) - finMean q ℓ ^ 2 ≤ finVar p (fun x => w x * ℓ x))
      ∧ finVar p w = finChi2 q p := by
  intro w
  have hunb : finMean p (fun x => w x * ℓ x) = finMean q ℓ := by
    unfold finMean; refine Finset.sum_congr rfl fun x _ => ?_
    dsimp only [w]; field_simp [ne_of_gt (hp x)]
  have hsec : finMean p (fun x => (w x * ℓ x) ^ 2) = finMean q (fun x => w x * ℓ x ^ 2) := by
    unfold finMean; refine Finset.sum_congr rfl fun x _ => ?_
    dsimp only [w]; field_simp [ne_of_gt (hp x)]
  have hvar : finVar p (fun x => w x * ℓ x)
      = finMean q (fun x => (w x - 1) * ℓ x ^ 2) + finVar q ℓ := by
    rw [finVar_eq_second_moment_sub_sq hp1, finVar_eq_second_moment_sub_sq hq1, hunb, hsec]
    have hsub : finMean q (fun x => w x * ℓ x ^ 2) - finMean q (fun x => ℓ x ^ 2)
        = finMean q (fun x => (w x - 1) * ℓ x ^ 2) := by
      unfold finMean; rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun x _ => by ring
    linarith
  have h1chi2 : 1 + finChi2 q p = finMean q w := by
    rw [chi2_eq_sum_sq_div_sub_one hp1 hq1 (fun x h0 => absurd h0 (ne_of_gt (hp x)))]
    unfold finMean
    have hpt : ∀ x, q x * w x = q x ^ 2 / p x := fun x => by
      dsimp only [w]; ring
    simp_rw [hpt]; ring
  have hfloor : ∀ c : ℝ, 0 ≤ c → (∀ x, c ≤ ℓ x) →
      c ^ 2 * (1 + finChi2 q p) ≤ finMean p (fun x => (w x * ℓ x) ^ 2)
        ∧ c ^ 2 * (1 + finChi2 q p) - finMean q ℓ ^ 2 ≤ finVar p (fun x => w x * ℓ x) := by
    intro c hc hge
    have hsq_ge : ∀ x, c ^ 2 ≤ ℓ x ^ 2 := fun x => by nlinarith [hge x]
    have hsec_ge : c ^ 2 * (1 + finChi2 q p) ≤ finMean p (fun x => (w x * ℓ x) ^ 2) := by
      rw [hsec, h1chi2]
      unfold finMean; rw [Finset.mul_sum]
      refine Finset.sum_le_sum fun x _ => ?_
      have hqw : 0 ≤ q x * w x := mul_nonneg (hq0 x) (div_nonneg (hq0 x) (le_of_lt (hp x)))
      calc c ^ 2 * (q x * w x) = (q x * w x) * c ^ 2 := by ring
        _ ≤ (q x * w x) * ℓ x ^ 2 := mul_le_mul_of_nonneg_left (hsq_ge x) hqw
        _ = q x * (w x * ℓ x ^ 2) := by ring
    have hvar_ge : c ^ 2 * (1 + finChi2 q p) - finMean q ℓ ^ 2 ≤ finVar p (fun x => w x * ℓ x) := by
      rw [finVar_eq_second_moment_sub_sq hp1, hunb]
      linarith
    exact ⟨hsec_ge, hvar_ge⟩
  have hkish : finVar p w = finChi2 q p := by
    have hmean_w : finMean p w = 1 := by
      unfold finMean
      have hw1 : ∑ x, p x * w x = ∑ x, q x := Finset.sum_congr rfl fun x _ => by
        dsimp only [w]; field_simp [ne_of_gt (hp x)]
      rw [hw1, hq1]
    unfold finVar finChi2; rw [hmean_w]
  exact ⟨hunb, hsec, hvar, hfloor, hkish⟩

/-! ### Theorem 3: TV domain-adaptation bound, attainment, concept-drift floor, and Ben-David d_HΔH bound -/

/-- Absolute-loss risk `R_p(h, f) = E_p[|h - f|]`. -/
def absRisk {α : Type*} [Fintype α] (p h f : α → ℝ) : ℝ :=
  finMean p (fun x => |h x - f x|)

/-- **Theorem 3 (TV domain-adaptation bound & concept-drift impossibility floor)**.
This is a total-variation triangle-inequality argument for absolute loss; it is *not* the
`d_{HΔH}` bound of Ben-David et al. (see `ben_david_hdh_bound` for that).
For finite distributions `p, q` and target functions `f_p, f_q`:
1. For any hypotheses `h, h* : α → [0, 1]`,
   `R_q(h, f_q) ≤ R_p(h, f_p) + TV(p, q) + (R_p(h*, f_p) + R_q(h*, f_q))`,
2. Under pure covariate shift (`f_p = f_q`) with `h, f_p : α → [0, 1]`,
   `R_q(h, f_p) ≤ R_p(h, f_p) + TV(p, q)`,
3. **Concept-drift impossibility floor:** For EVERY hypothesis `h : α → ℝ`,
   `∑ x, min(p x, q x) * |f_p x - f_q x| ≤ R_p(h, f_p) + R_q(h, f_q)`,
   attained exactly by `h_opt(x) = if q x ≤ p x then f_p x else f_q x`. -/
theorem tv_domain_adapt_bound {α : Type*} [Fintype α]
    {p q : α → ℝ} (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1)
    (hq0 : ∀ x, 0 ≤ q x) (hq1 : ∑ x, q x = 1) (fP fQ : α → ℝ) :
    (∀ h hstar : α → ℝ, (∀ x, 0 ≤ h x ∧ h x ≤ 1) → (∀ x, 0 ≤ hstar x ∧ hstar x ≤ 1) →
      absRisk q h fQ ≤ absRisk p h fP + finTV p q + (absRisk p hstar fP + absRisk q hstar fQ))
    ∧ (∀ h : α → ℝ, (∀ x, 0 ≤ h x ∧ h x ≤ 1) → (∀ x, 0 ≤ fP x ∧ fP x ≤ 1) →
        absRisk q h fP ≤ absRisk p h fP + finTV p q)
    ∧ (∀ h : α → ℝ,
        ∑ x, min (p x) (q x) * |fP x - fQ x| ≤ absRisk p h fP + absRisk q h fQ)
    ∧ (let hOpt : α → ℝ := fun x => if q x ≤ p x then fP x else fQ x;
        absRisk p hOpt fP + absRisk q hOpt fQ = ∑ x, min (p x) (q x) * |fP x - fQ x|) := by
  have hbd : ∀ h hstar : α → ℝ,
      (∀ x, 0 ≤ h x ∧ h x ≤ 1) → (∀ x, 0 ≤ hstar x ∧ hstar x ≤ 1) →
      absRisk q h fQ ≤ absRisk p h fP + finTV p q + (absRisk p hstar fP + absRisk q hstar fQ) := by
    intro h hstar hh hhstar
    have htri_q : absRisk q h fQ ≤ finMean q (fun x => |h x - hstar x|) + absRisk q hstar fQ := by
      unfold absRisk finMean
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun x _ => ?_
      have ht : |h x - fQ x| ≤ |h x - hstar x| + |hstar x - fQ x| := abs_sub_le (h x) (hstar x) (fQ x)
      nlinarith [hq0 x]
    have htri_p : finMean p (fun x => |h x - hstar x|) ≤ absRisk p h fP + absRisk p hstar fP := by
      unfold absRisk finMean
      rw [← Finset.sum_add_distrib]
      refine Finset.sum_le_sum fun x _ => ?_
      have ht : |h x - hstar x| ≤ |h x - fP x| + |fP x - hstar x| := abs_sub_le (h x) (fP x) (hstar x)
      rw [abs_sub_comm (fP x) (hstar x)] at ht
      nlinarith [hp0 x]
    have htv := (tv_risk_shift_envelope hp1 hq1 (show (0 : ℝ) ≤ 1 by norm_num)).1
      (fun x => |h x - hstar x|)
      (fun x => abs_nonneg _)
      (fun x => by
        rw [abs_le]
        constructor <;> linarith [(hh x).1, (hh x).2, (hhstar x).1, (hhstar x).2])
    have hdiff : finMean q (fun x => |h x - hstar x|) - finMean p (fun x => |h x - hstar x|)
        ≤ finTV p q := by
      have := (abs_le.mp htv).2
      linarith
    linarith
  have hcov : ∀ h : α → ℝ, (∀ x, 0 ≤ h x ∧ h x ≤ 1) → (∀ x, 0 ≤ fP x ∧ fP x ≤ 1) →
      absRisk q h fP ≤ absRisk p h fP + finTV p q := by
    intro h hh hfP
    have htv := (tv_risk_shift_envelope hp1 hq1 (show (0 : ℝ) ≤ 1 by norm_num)).1
      (fun x => |h x - fP x|)
      (fun x => abs_nonneg _)
      (fun x => by
        rw [abs_le]
        constructor <;> linarith [(hh x).1, (hh x).2, (hfP x).1, (hfP x).2])
    have := (abs_le.mp htv).2
    unfold absRisk; linarith
  have hdrift : ∀ h : α → ℝ,
      ∑ x, min (p x) (q x) * |fP x - fQ x| ≤ absRisk p h fP + absRisk q h fQ := by
    intro h
    unfold absRisk finMean
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun x _ => ?_
    have hmin_nn : 0 ≤ min (p x) (q x) := le_min (hp0 x) (hq0 x)
    have htri : |fP x - fQ x| ≤ |h x - fP x| + |h x - fQ x| := by
      calc |fP x - fQ x| ≤ |fP x - h x| + |h x - fQ x| := abs_sub_le (fP x) (h x) (fQ x)
        _ = |h x - fP x| + |h x - fQ x| := by rw [abs_sub_comm]
    calc min (p x) (q x) * |fP x - fQ x|
        ≤ min (p x) (q x) * (|h x - fP x| + |h x - fQ x|) := mul_le_mul_of_nonneg_left htri hmin_nn
      _ = min (p x) (q x) * |h x - fP x| + min (p x) (q x) * |h x - fQ x| := by ring
      _ ≤ p x * |h x - fP x| + q x * |h x - fQ x| :=
          add_le_add (mul_le_mul_of_nonneg_right (min_le_left _ _) (abs_nonneg _))
            (mul_le_mul_of_nonneg_right (min_le_right _ _) (abs_nonneg _))
  have hatt : let hOpt : α → ℝ := fun x => if q x ≤ p x then fP x else fQ x
      absRisk p hOpt fP + absRisk q hOpt fQ = ∑ x, min (p x) (q x) * |fP x - fQ x| := by
    intro hOpt
    unfold absRisk finMean
    rw [← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    dsimp only [hOpt]
    split_ifs with h
    · rw [min_eq_right h, sub_self, abs_zero, mul_zero, zero_add]
    · push Not at h
      rw [min_eq_left (le_of_lt h), sub_self, abs_zero, mul_zero, add_zero, abs_sub_comm]
  exact ⟨hbd, hcov, hdrift, hatt⟩

/-- **Attainment of the constant `1` in front of `TV` (covariate shift).** For all finite
distributions `p, q` there are `[0, 1]`-valued `h, f` with
`R_q(h, f) = R_p(h, f) + TV(p, q)`, so the covariate-shift bound
`R_q(h, f) ≤ R_p(h, f) + c * TV(p, q)` of `tv_domain_adapt_bound` fails for every `c < 1`
whenever `TV(p, q) > 0`. -/
theorem covariate_shift_tv_attained {α : Type*} [Fintype α]
    {p q : α → ℝ} (hp1 : ∑ x, p x = 1) (hq1 : ∑ x, q x = 1) :
    ∃ h f : α → ℝ, (∀ x, 0 ≤ h x ∧ h x ≤ 1) ∧ (∀ x, 0 ≤ f x ∧ f x ≤ 1) ∧
      absRisk q h f = absRisk p h f + finTV p q := by
  obtain ⟨hrange, hatt⟩ := (tv_risk_shift_envelope hp1 hq1 (show (0 : ℝ) ≤ 1 by norm_num)).2
  refine ⟨fun x => if p x ≤ q x then 1 else 0, fun _ => 0, hrange, fun _ => ⟨le_refl _, zero_le_one⟩, ?_⟩
  have habs : ∀ x, |(if p x ≤ q x then (1 : ℝ) else 0) - 0| = if p x ≤ q x then 1 else 0 := by
    intro x; split_ifs <;> simp
  unfold absRisk
  simp_rw [habs]
  simp only [sub_zero, one_mul] at hatt
  linarith

/-! ### Ben-David et al. `d_{HΔH}` bound (finite class, finite space, `0-1` risk) -/

/-- `P(g ≠ g')`: the `p`-probability that two `Bool`-valued hypotheses disagree. -/
def disagree {α : Type*} [Fintype α] (p : α → ℝ) (g g' : α → Bool) : ℝ :=
  ∑ x, if g x = g' x then 0 else p x

/-- `(1/2) d_{HΔH}(p, q) = max_{g, g' ∈ H} |P_q(g ≠ g') - P_p(g ≠ g')|`
(Ben-David et al. 2010 define `d_{HΔH} = 2 sup_{A ∈ HΔH} |Pr_p(A) - Pr_q(A)|`, where the sets
of `HΔH` are exactly the disagreement sets `{x | g x ≠ g' x}`, `g, g' ∈ H`). -/
noncomputable def halfDHH {α : Type*} [Fintype α] (H : Finset (α → Bool)) (hne : H.Nonempty)
    (p q : α → ℝ) : ℝ :=
  (H ×ˢ H).sup' (hne.product hne) (fun gg => |disagree q gg.1 gg.2 - disagree p gg.1 gg.2|)

lemma disagree_tri {α : Type*} [Fintype α] {p : α → ℝ} (hp0 : ∀ x, 0 ≤ p x)
    (a b c : α → Bool) : disagree p a c ≤ disagree p a b + disagree p b c := by
  unfold disagree
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun x _ => ?_
  have := hp0 x
  split_ifs <;> first | linarith | (exfalso; simp_all)

lemma disagree_comm {α : Type*} [Fintype α] (p : α → ℝ) (a b : α → Bool) :
    disagree p a b = disagree p b a := by
  unfold disagree
  exact Finset.sum_congr rfl fun x _ => by simp [eq_comm]

/-- **Ben-David, Blitzer, Crammer, Kulesza, Pereira, Vaughan (2010), Lemma 3 combined with the proof of
Theorem 2 (pp. 157-158)** (the population `d_{HΔH} + λ` bound; their Theorem 1 is the `d₁` bound), for a finite
hypothesis class `H` of `Bool`-valued hypotheses on a finite space, source/target distributions
`p, q` and labelling functions `fP, fQ`, with `0-1` risks `ε_p(h) = P_p(h ≠ fP)`,
`ε_q(h) = P_q(h ≠ fQ)`: for every `h ∈ H` and every `h* ∈ H`,
`ε_q(h) ≤ ε_p(h) + (1/2) d_{HΔH}(p, q) + (ε_p(h*) + ε_q(h*))`.
(Taking `h*` a minimiser gives the usual `λ = min_{h* ∈ H} (ε_p(h*) + ε_q(h*))`.) -/
theorem ben_david_hdh_bound {α : Type*} [Fintype α] {p q : α → ℝ}
    (hp0 : ∀ x, 0 ≤ p x) (hq0 : ∀ x, 0 ≤ q x)
    (H : Finset (α → Bool)) (hne : H.Nonempty) (fP fQ : α → Bool)
    {h hs : α → Bool} (hh : h ∈ H) (hhs : hs ∈ H) :
    disagree q h fQ ≤ disagree p h fP + halfDHH H hne p q
      + (disagree p hs fP + disagree q hs fQ) := by
  have hd : |disagree q h hs - disagree p h hs| ≤ halfDHH H hne p q :=
    Finset.le_sup' (f := fun gg : (α → Bool) × (α → Bool) =>
      |disagree q gg.1 gg.2 - disagree p gg.1 gg.2|) (b := (h, hs))
      (Finset.mem_product.mpr ⟨hh, hhs⟩)
  have h1 := disagree_tri hq0 h hs fQ
  have h2 := (abs_le.mp hd).2
  have h3 := disagree_tri hp0 h fP hs
  rw [disagree_comm p fP hs] at h3
  linarith

/-! ### Theorem 4: Kantorovich–Rubinstein coupling shift bound & optimal discrete coupling -/

/-- **Theorem 4 (Kantorovich–Rubinstein coupling shift bound & discrete TV coupling attainment)**:
1. For any coupling `π : α → α → ℝ` (`π ≥ 0`, row marginals `p`, column marginals `q`), any
   cost function `d : α → α → ℝ`, and any `L`-Lipschitz loss `|ℓ x - ℓ y| ≤ L * d x y`:
   `|E_q[ℓ] - E_p[ℓ]| ≤ L * ∑ x, ∑ y, π x y * d x y`.
2. For any finite distributions `p, q`, there exists an explicit coupling `π* ≥ 0` with marginals
   `p, q` whose discrete `0`-`1` transport cost `∑ x, ∑ y, π*(x, y) * (if x = y then 0 else 1)`
   equals `TV(p, q)` identically. -/
theorem wasserstein1_risk_shift {α : Type*} [Fintype α] [DecidableEq α]
    {p q : α → ℝ} (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1)
    (hq0 : ∀ x, 0 ≤ q x) (hq1 : ∑ x, q x = 1) :
    (∀ (π d : α → α → ℝ) (ℓ : α → ℝ) (L : ℝ),
      (∀ x y, 0 ≤ π x y) →
      (∀ x, ∑ y, π x y = p x) →
      (∀ y, ∑ x, π x y = q y) →
      (∀ x y, |ℓ y - ℓ x| ≤ L * d x y) →
      |finMean q ℓ - finMean p ℓ| ≤ L * ∑ x, ∑ y, π x y * d x y)
    ∧ (∃ π : α → α → ℝ,
        (∀ x y, 0 ≤ π x y)
          ∧ (∀ x, ∑ y, π x y = p x)
          ∧ (∀ y, ∑ x, π x y = q y)
          ∧ (∑ x, ∑ y, π x y * (if x = y then (0 : ℝ) else 1)) = finTV p q) := by
  constructor
  · intro π d ℓ L hπ0 hrow hcol hlip
    have hdiff : finMean q ℓ - finMean p ℓ = ∑ x, ∑ y, π x y * (ℓ y - ℓ x) := by
      have h1 : finMean q ℓ = ∑ x, ∑ y, π x y * ℓ y := by
        unfold finMean
        rw [Finset.sum_comm]
        refine Finset.sum_congr rfl fun y _ => ?_
        rw [← Finset.sum_mul, hcol y]
      have h2 : finMean p ℓ = ∑ x, ∑ y, π x y * ℓ x := by
        unfold finMean
        refine Finset.sum_congr rfl fun x _ => ?_
        rw [← Finset.sum_mul, hrow x]
      rw [h1, h2, ← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun x _ => ?_
      rw [← Finset.sum_sub_distrib]
      refine Finset.sum_congr rfl fun y _ => by ring
    rw [hdiff]
    calc |∑ x, ∑ y, π x y * (ℓ y - ℓ x)|
        ≤ ∑ x, |∑ y, π x y * (ℓ y - ℓ x)| := Finset.abs_sum_le_sum_abs _ _
      _ ≤ ∑ x, ∑ y, |π x y * (ℓ y - ℓ x)| := Finset.sum_le_sum fun x _ => Finset.abs_sum_le_sum_abs _ _
      _ = ∑ x, ∑ y, π x y * |ℓ y - ℓ x| := by
          refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun y _ => ?_
          rw [abs_mul, abs_of_nonneg (hπ0 x y)]
      _ ≤ ∑ x, ∑ y, π x y * (L * d x y) :=
          Finset.sum_le_sum fun x _ => Finset.sum_le_sum fun y _ =>
            mul_le_mul_of_nonneg_left (hlip x y) (hπ0 x y)
      _ = L * ∑ x, ∑ y, π x y * d x y := by
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun x _ => ?_
          rw [Finset.mul_sum]
          refine Finset.sum_congr rfl fun y _ => by ring
  · -- Explicit optimal coupling π*(x, y) = min(p x, q x) δ_{x=y} + (p x - q x)₊ (q y - p y)₊ / TV
    let T : ℝ := finTV p q
    have hT_eq : T = 1 - ∑ x, min (p x) (q x) := finTV_eq_one_sub_sum_min hp1 hq1
    have hpos_sum : ∑ x, max (p x - q x) 0 = T := by
      have hpt : ∀ x, max (p x - q x) 0 = p x - min (p x) (q x) := fun x => by
        rcases le_total (p x) (q x) with h | h
        · rw [max_eq_right (sub_nonpos.mpr h), min_eq_left h, sub_self]
        · rw [max_eq_left (sub_nonneg.mpr h), min_eq_right h]
      simp_rw [hpt, Finset.sum_sub_distrib, hp1, hT_eq]
    have hneg_sum : ∑ y, max (q y - p y) 0 = T := by
      have hpt : ∀ y, max (q y - p y) 0 = q y - min (p y) (q y) := fun y => by
        rcases le_total (p y) (q y) with h | h
        · rw [max_eq_left (sub_nonneg.mpr h), min_eq_left h]
        · rw [max_eq_right (sub_nonpos.mpr h), min_eq_right h, sub_self]
      simp_rw [hpt, Finset.sum_sub_distrib, hq1, hT_eq]
    by_cases hT0 : T = 0
    · -- p = q everywhere: diagonal coupling π*(x, y) = if x = y then p x else 0
      have hpq : ∀ x, p x = q x := by
        have habs0 : ∑ x, |p x - q x| = 0 := by
          have : T = (1 / 2 : ℝ) * ∑ x, |p x - q x| := rfl
          linarith
        intro x
        have hle := Finset.single_le_sum (f := fun z => |p z - q z|)
          (fun z _ => abs_nonneg _) (Finset.mem_univ x)
        have h0 : |p x - q x| = 0 := le_antisymm (by linarith) (abs_nonneg _)
        exact sub_eq_zero.mp (abs_eq_zero.mp h0)
      refine ⟨fun x y => if x = y then p x else 0, ?_, ?_, ?_, ?_⟩
      · intro x y; dsimp only; split_ifs; exact hp0 x; exact le_rfl
      · intro x; simp
      · intro y; simp [hpq y]
      · dsimp only [T] at hT0
        rw [hT0]
        refine Finset.sum_eq_zero fun x _ => Finset.sum_eq_zero fun y _ => ?_
        dsimp only; split_ifs <;> simp
    · have hT_pos : 0 < T := lt_of_le_of_ne (finTV_nonneg p q) (Ne.symm hT0)
      let π : α → α → ℝ := fun x y =>
        (if x = y then min (p x) (q x) else 0) + max (p x - q x) 0 * max (q y - p y) 0 / T
      refine ⟨π, ?_, ?_, ?_, ?_⟩
      · intro x y
        dsimp only [π]
        have h1 : 0 ≤ (if x = y then min (p x) (q x) else 0) := by
          split_ifs; exact le_min (hp0 x) (hq0 x); exact le_rfl
        have h2 : 0 ≤ max (p x - q x) 0 * max (q y - p y) 0 / T :=
          div_nonneg (mul_nonneg (le_max_right _ _) (le_max_right _ _)) (le_of_lt hT_pos)
        linarith
      · intro x
        dsimp only [π]
        rw [Finset.sum_add_distrib]
        have hdiag : ∑ y, (if x = y then min (p x) (q x) else 0) = min (p x) (q x) := by
          simp
        have hoff : ∑ y, max (p x - q x) 0 * max (q y - p y) 0 / T = max (p x - q x) 0 := by
          simp_rw [mul_div_assoc, ← Finset.mul_sum, ← Finset.sum_div, hneg_sum,
            div_self (ne_of_gt hT_pos), mul_one]
        rw [hdiag, hoff]
        rcases le_total (p x) (q x) with h | h
        · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h), add_zero]
        · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h)]; ring
      · intro y
        dsimp only [π]
        rw [Finset.sum_add_distrib]
        have hdiag : ∑ x, (if x = y then min (p x) (q x) else 0) = min (p y) (q y) := by
          simp
        have hoff : ∑ x, max (p x - q x) 0 * max (q y - p y) 0 / T = max (q y - p y) 0 := by
          have hrew : ∀ x, max (p x - q x) 0 * max (q y - p y) 0 / T
              = max (p x - q x) 0 * (max (q y - p y) 0 / T) := fun x => by ring
          simp_rw [hrew, ← Finset.sum_mul, hpos_sum]
          field_simp [ne_of_gt hT_pos]
        rw [hdiag, hoff]
        rcases le_total (p y) (q y) with h | h
        · rw [min_eq_left h, max_eq_left (sub_nonneg.mpr h)]; ring
        · rw [min_eq_right h, max_eq_right (sub_nonpos.mpr h), add_zero]
      · -- Off-diagonal mass equals 1 - ∑ x, π(x, x) = 1 - ∑ x, min(p x, q x) = T!
        have htot : ∑ x, ∑ y, π x y = 1 := by
          have hrow : ∀ x, ∑ y, π x y = p x := by
            intro x; dsimp only [π]; rw [Finset.sum_add_distrib]
            have hdiag : ∑ y, (if x = y then min (p x) (q x) else 0) = min (p x) (q x) := by simp
            have hoff : ∑ y, max (p x - q x) 0 * max (q y - p y) 0 / T = max (p x - q x) 0 := by
              simp_rw [mul_div_assoc, ← Finset.mul_sum, ← Finset.sum_div, hneg_sum,
                div_self (ne_of_gt hT_pos), mul_one]
            rw [hdiag, hoff]
            rcases le_total (p x) (q x) with h | h
            · rw [min_eq_left h, max_eq_right (sub_nonpos.mpr h), add_zero]
            · rw [min_eq_right h, max_eq_left (sub_nonneg.mpr h)]; ring
          simp_rw [hrow, hp1]
        have hdiag_eq : ∑ x, π x x = ∑ x, min (p x) (q x) := by
          refine Finset.sum_congr rfl fun x _ => ?_
          dsimp only [π]; simp only [↓reduceIte]
          have hprod0 : max (p x - q x) 0 * max (q x - p x) 0 = 0 := by
            rcases le_total (p x) (q x) with h | h
            · rw [max_eq_right (sub_nonpos.mpr h), zero_mul]
            · rw [max_eq_right (sub_nonpos.mpr h), mul_zero]
          rw [hprod0, zero_div, add_zero]
        have hsplit : ∑ x, ∑ y, π x y * (if x = y then (0 : ℝ) else 1)
            = (∑ x, ∑ y, π x y) - ∑ x, π x x := by
          rw [← Finset.sum_sub_distrib]
          refine Finset.sum_congr rfl fun x _ => ?_
          have hterm : ∑ y, π x y * (if x = y then (0 : ℝ) else 1)
              = ∑ y, (π x y - if x = y then π x y else 0) :=
            Finset.sum_congr rfl fun y _ => by split_ifs <;> ring
          rw [hterm, Finset.sum_sub_distrib]
          simp
        rw [hsplit, htot, hdiag_eq, ← hT_eq]

/-! ### Theorem 5: Multi-target / multi-serotype Bayes-conflict floor -/

/-- Pooled marginal distribution `P̄(x) = ∑ s, π s * P s x`. -/
def pooledMarginal {α β : Type*} [Fintype β] (π : β → ℝ) (P : β → α → ℝ) (x : α) : ℝ :=
  ∑ s, π s * P s x

/-- Pooled Bayes-optimal consensus target `ȳ(x) = (∑ s, π s * P s x * y s x) / P̄(x)`. -/
noncomputable def consensusTarget {α β : Type*} [Fintype β]
    (π : β → ℝ) (P : β → α → ℝ) (y : β → α → ℝ) (x : α) : ℝ :=
  (∑ s, π s * P s x * y s x) / pooledMarginal π P x

/-- Irreducible multi-target conflict `C(π, P, y) = ∑ s, π s * E_{P_s}[(y_s - ȳ)²]`. -/
noncomputable def multiTargetConflict {α β : Type*} [Fintype α] [Fintype β]
    (π : β → ℝ) (P : β → α → ℝ) (y : β → α → ℝ) : ℝ :=
  ∑ s, π s * finMean (P s) (fun x => (y s x - consensusTarget π P y x) ^ 2)

/-- **Theorem 5 (Exact multi-target Pythagorean decomposition & minimax Bayes-conflict floor)**:
For any finite target/serotype index set `β` with mixture weights `π` (`π s ≥ 0`, `∑ π s = 1`),
target distributions `P s` (`P s x ≥ 0`), and target functions `y s : α → ℝ`:
1. **Exact Pythagorean decomposition:** For EVERY predictor `h : α → ℝ`,
   `∑ s, π s * E_{P_s}[(h - y_s)²] = E_{P̄}[(h - ȳ)²] + C(π, P, y)`,
2. **Universal mixture & minimax floor:**
   `C(π, P, y) ≤ ∑ s, π s * E_{P_s}[(h - y_s)²]` and
   `∃ s : β, C(π, P, y) ≤ E_{P_s}[(h - y_s)²]` (with exact equality at `h = ȳ`),
3. **Closed-form shared-marginal pairwise conflict:** When `P s = P₀` for all `s`,
   `C(π, P, y) = (1/2) * ∑ s, ∑ t, π s * π t * E_{P₀}[(y_s - y_t)²]`. -/
theorem multi_target_bayes_conflict {α β : Type*} [Fintype α] [Fintype β] [Nonempty β]
    {π : β → ℝ} (hπ0 : ∀ s, 0 ≤ π s) (hπ1 : ∑ s, π s = 1)
    {P : β → α → ℝ} (hP0 : ∀ s x, 0 ≤ P s x) (y : β → α → ℝ) :
    (∀ h : α → ℝ,
      ∑ s, π s * finMean (P s) (fun x => (h x - y s x) ^ 2)
        = finMean (pooledMarginal π P) (fun x => (h x - consensusTarget π P y x) ^ 2)
          + multiTargetConflict π P y)
    ∧ (∀ h : α → ℝ,
        multiTargetConflict π P y ≤ ∑ s, π s * finMean (P s) (fun x => (h x - y s x) ^ 2)
          ∧ ∃ s : β, multiTargetConflict π P y ≤ finMean (P s) (fun x => (h x - y s x) ^ 2))
    ∧ (∀ P₀ : α → ℝ, (∀ s, P s = P₀) →
        multiTargetConflict π P y
          = (1 / 2 : ℝ) * ∑ s, ∑ t, π s * π t * finMean P₀ (fun x => (y s x - y t x) ^ 2)) := by
  let Pbar := pooledMarginal π P
  let ybar := consensusTarget π P y
  have hPbar_nn : ∀ x, 0 ≤ Pbar x := fun x =>
    Finset.sum_nonneg fun s _ => mul_nonneg (hπ0 s) (hP0 s x)
  have hcross_zero : ∀ x, ∑ s, π s * P s x * (ybar x - y s x) = 0 := by
    intro x
    by_cases h0 : Pbar x = 0
    · have hterm0 : ∀ s, π s * P s x = 0 := fun s =>
        le_antisymm
          (by
            have hle := Finset.single_le_sum (f := fun t => π t * P t x)
              (fun t _ => mul_nonneg (hπ0 t) (hP0 t x)) (Finset.mem_univ s)
            linarith [show Pbar x = ∑ t, π t * P t x from rfl])
          (mul_nonneg (hπ0 s) (hP0 s x))
      refine Finset.sum_eq_zero fun s _ => by rw [hterm0 s, zero_mul]
    · simp_rw [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]
      have hyb : Pbar x * ybar x = ∑ s, π s * P s x * y s x := by
        dsimp only [ybar, consensusTarget, Pbar] at h0 ⊢; field_simp [h0]
      have : (∑ s, π s * P s x) * ybar x = Pbar x * ybar x := rfl
      rw [this, hyb, sub_self]
  have hpyth : ∀ h : α → ℝ,
      ∑ s, π s * finMean (P s) (fun x => (h x - y s x) ^ 2)
        = finMean Pbar (fun x => (h x - ybar x) ^ 2) + multiTargetConflict π P y := by
    intro h
    unfold multiTargetConflict finMean
    have hL' : ∑ s, π s * ∑ x, P s x * (h x - y s x) ^ 2
        = ∑ x, ∑ s, π s * P s x * (h x - y s x) ^ 2 := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun s _ => by ring
    have hC' : ∑ s, π s * ∑ x, P s x * (y s x - ybar x) ^ 2
        = ∑ x, ∑ s, π s * P s x * (y s x - ybar x) ^ 2 := by
      simp_rw [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun s _ => by ring
    rw [hL', hC', ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    have hexp : ∀ s, π s * P s x * (h x - y s x) ^ 2
        = π s * P s x * (h x - ybar x) ^ 2
          + 2 * (h x - ybar x) * (π s * P s x * (ybar x - y s x))
          + π s * P s x * (y s x - ybar x) ^ 2 := fun s => by ring
    simp_rw [hexp, Finset.sum_add_distrib, ← Finset.mul_sum, hcross_zero x, mul_zero, add_zero,
      ← Finset.sum_mul]
    rfl
  have hfloors : ∀ h : α → ℝ,
      multiTargetConflict π P y ≤ ∑ s, π s * finMean (P s) (fun x => (h x - y s x) ^ 2)
        ∧ ∃ s : β, multiTargetConflict π P y ≤ finMean (P s) (fun x => (h x - y s x) ^ 2) := by
    intro h
    have hnn : 0 ≤ finMean Pbar (fun x => (h x - ybar x) ^ 2) :=
      Finset.sum_nonneg fun x _ => mul_nonneg (hPbar_nn x) (sq_nonneg _)
    have hmix : multiTargetConflict π P y
        ≤ ∑ s, π s * finMean (P s) (fun x => (h x - y s x) ^ 2) := by
      linarith [hpyth h]
    have hmax : ∃ s : β, multiTargetConflict π P y ≤ finMean (P s) (fun x => (h x - y s x) ^ 2) := by
      by_contra hall; push Not at hall
      have hpos_s : ∃ s₀ : β, 0 < π s₀ := by
        by_contra h0; push Not at h0
        have hz : ∀ s, π s = 0 := fun s => le_antisymm (h0 s) (hπ0 s)
        linarith [Finset.sum_eq_zero (s := Finset.univ) fun s _ => hz s]
      obtain ⟨s₀, hs₀⟩ := hpos_s
      have hlt : ∑ s, π s * finMean (P s) (fun x => (h x - y s x) ^ 2)
          < ∑ s, π s * multiTargetConflict π P y :=
        Finset.sum_lt_sum (fun s _ => mul_le_mul_of_nonneg_left (le_of_lt (hall s)) (hπ0 s))
          ⟨s₀, Finset.mem_univ s₀, mul_lt_mul_of_pos_left (hall s₀) hs₀⟩
      rw [← Finset.sum_mul, hπ1, one_mul] at hlt
      linarith
    exact ⟨hmix, hmax⟩
  have hshared : ∀ P₀ : α → ℝ, (∀ s, P s = P₀) →
      multiTargetConflict π P y
        = (1 / 2 : ℝ) * ∑ s, ∑ t, π s * π t * finMean P₀ (fun x => (y s x - y t x) ^ 2) := by
    intro P₀ hPs
    unfold multiTargetConflict finMean
    have hPbar_eq : ∀ x, Pbar x = P₀ x := fun x => by
      dsimp only [Pbar, pooledMarginal]
      simp_rw [hPs, ← Finset.sum_mul, hπ1, one_mul]
    have hL : ∑ s, π s * ∑ x, P s x * (y s x - ybar x) ^ 2
        = ∑ x, P₀ x * ∑ s, π s * (y s x - ybar x) ^ 2 := by
      simp_rw [hPs, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun x _ => Finset.sum_congr rfl fun s _ => by ring
    have hR : (1 / 2 : ℝ) * ∑ s, ∑ t, π s * π t * ∑ x, P₀ x * (y s x - y t x) ^ 2
        = ∑ x, P₀ x * ((1 / 2 : ℝ) * ∑ s, ∑ t, π s * π t * (y s x - y t x) ^ 2) := by
      rw [Finset.mul_sum]
      have hswap : ∑ s, ∑ t, π s * π t * ∑ x, P₀ x * (y s x - y t x) ^ 2
          = ∑ x, P₀ x * ∑ s, ∑ t, π s * π t * (y s x - y t x) ^ 2 := by
        calc ∑ s, ∑ t, π s * π t * ∑ x, P₀ x * (y s x - y t x) ^ 2
            = ∑ s, ∑ t, ∑ x, π s * π t * (P₀ x * (y s x - y t x) ^ 2) :=
              Finset.sum_congr rfl fun s _ => Finset.sum_congr rfl fun t _ => Finset.mul_sum _ _ _
          _ = ∑ s, ∑ x, ∑ t, π s * π t * (P₀ x * (y s x - y t x) ^ 2) :=
              Finset.sum_congr rfl fun s _ => Finset.sum_comm
          _ = ∑ x, ∑ s, ∑ t, π s * π t * (P₀ x * (y s x - y t x) ^ 2) := Finset.sum_comm
          _ = ∑ x, P₀ x * ∑ s, ∑ t, π s * π t * (y s x - y t x) ^ 2 := by
              refine Finset.sum_congr rfl fun x _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun s _ => ?_
              rw [Finset.mul_sum]
              refine Finset.sum_congr rfl fun t _ => by ring
      rw [← Finset.mul_sum, hswap, Finset.mul_sum]
      refine Finset.sum_congr rfl fun x _ => by ring
    rw [hL, hR]
    refine Finset.sum_congr rfl fun x _ => ?_
    by_cases hP0z : P₀ x = 0
    · simp [hP0z]
    · congr 1
      have hybar_x : ybar x = ∑ s, π s * y s x := by
        dsimp only [ybar, consensusTarget]
        have hnum : ∑ s, π s * P s x * y s x = P₀ x * ∑ s, π s * y s x := by
          simp_rw [hPs, Finset.mul_sum]; refine Finset.sum_congr rfl fun s _ => by ring
        rw [hnum, show pooledMarginal π P x = P₀ x from hPbar_eq x]
        field_simp [hP0z]
      -- Standard pairwise variance identity ∑ π_s (y_s - μ)² = (1/2) ∑∑ π_s π_t (y_s - y_t)²
      have hexp1 : ∑ s, π s * (y s x - ybar x) ^ 2 = (∑ s, π s * y s x ^ 2) - ybar x ^ 2 := by
        have hpt : ∀ s, π s * (y s x - ybar x) ^ 2
            = π s * y s x ^ 2 - 2 * ybar x * (π s * y s x) + ybar x ^ 2 * π s := fun s => by ring
        simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, hπ1, mul_one]
        rw [← hybar_x]; ring
      have hexp2 : ∑ s, ∑ t, π s * π t * (y s x - y t x) ^ 2
          = 2 * ((∑ s, π s * y s x ^ 2) - ybar x ^ 2) := by
        have hpt : ∀ s t, π s * π t * (y s x - y t x) ^ 2
            = (π s * y s x ^ 2) * π t - 2 * ((π s * y s x) * (π t * y t x)) + π s * (π t * y t x ^ 2) :=
          fun s t => by ring
        simp_rw [hpt, Finset.sum_add_distrib, Finset.sum_sub_distrib,
          ← Finset.mul_sum, ← Finset.sum_mul, hπ1, mul_one, one_mul, ← hybar_x]
        ring
      rw [hexp1, hexp2]; ring
  exact ⟨hpyth, hfloors, hshared⟩

/-! ### Theorem 6: Active target-domain anchoring χ²-collapse theorem -/

/-- Mixture source distribution `P_λ = (1 - λ) P + λ Q`. -/
def mixDist {α : Type*} (p q : α → ℝ) (lam : ℝ) (x : α) : ℝ :=
  (1 - lam) * p x + lam * q x

/-- **Theorem 6 (Active target-domain anchoring `χ²` bounds)**: the mixture `P_λ` is the defensive
importance-sampling mixture of Hesterberg (1995), `q` being the target density; the bound
`χ²(Q ‖ P_λ) ≤ (1-λ)/λ` is the known weight bound `Q/P_λ ≤ 1/λ` in `χ²` form.
For any finite distributions `p, q` (possibly with **disjoint supports**!) and anchor mixture
`p_λ = (1 - λ) p + λ q` with `λ ∈ (0, 1]`:
1. **Universal support-independent variance cap:** `χ²(q ‖ p_λ) ≤ (1 - λ) / λ` (guaranteeing
   Kish effective sample size `n_eff ≥ λ n` regardless of the original shift),
2. **Exact sharpness characterization (for `λ < 1`):** `χ²(q ‖ p_λ) = (1 - λ) / λ` if and only if
   `p` and `q` have disjoint supports (`∀ x, p x * q x = 0`),
3. **Linear contraction in anchor fraction:** for `0 < λ₁ ≤ λ₂ ≤ 1` with `λ₁ < 1`,
   `χ²(q ‖ p_{λ₂}) ≤ ((1 - λ₂) / (1 - λ₁)) * χ²(q ‖ p_{λ₁}) ≤ χ²(q ‖ p_{λ₁})`,
4. **Contraction relative to unanchored source:** whenever `p > 0`,
   `χ²(q ‖ p_λ) ≤ (1 - λ) * χ²(q ‖ p)`. -/
theorem active_anchoring_chi2_collapse {α : Type*} [Fintype α]
    {p q : α → ℝ} (hp0 : ∀ x, 0 ≤ p x) (hp1 : ∑ x, p x = 1)
    (hq0 : ∀ x, 0 ≤ q x) (hq1 : ∑ x, q x = 1) :
    (∀ lam : ℝ, 0 < lam → lam ≤ 1 →
      finChi2 q (mixDist p q lam) ≤ (1 - lam) / lam)
    ∧ (∀ lam : ℝ, 0 < lam → lam < 1 →
        (finChi2 q (mixDist p q lam) = (1 - lam) / lam ↔ ∀ x, p x * q x = 0))
    ∧ (∀ lam₁ lam₂ : ℝ, 0 < lam₁ → lam₁ ≤ lam₂ → lam₂ ≤ 1 → lam₁ < 1 →
        finChi2 q (mixDist p q lam₂) ≤ ((1 - lam₂) / (1 - lam₁)) * finChi2 q (mixDist p q lam₁))
    ∧ ((∀ x, 0 < p x) → ∀ lam : ℝ, 0 < lam → lam ≤ 1 →
        finChi2 q (mixDist p q lam) ≤ (1 - lam) * finChi2 q p) := by
  have hmix_sum : ∀ lam : ℝ, ∑ x, mixDist p q lam x = 1 := fun lam => by
    unfold mixDist
    rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hp1, hq1]; ring
  have hmix_abs : ∀ lam : ℝ, 0 < lam → lam ≤ 1 → ∀ x, mixDist p q lam x = 0 → q x = 0 := by
    intro lam hlam0 hlam1 x h0
    have h1 : 0 ≤ (1 - lam) * p x := mul_nonneg (by linarith) (hp0 x)
    have h2 : 0 ≤ lam * q x := mul_nonneg (le_of_lt hlam0) (hq0 x)
    have hlamq : lam * q x = 0 := by dsimp only [mixDist] at h0; linarith
    exact (mul_eq_zero.mp hlamq).resolve_left (ne_of_gt hlam0)
  have hcap : ∀ lam : ℝ, 0 < lam → lam ≤ 1 → finChi2 q (mixDist p q lam) ≤ (1 - lam) / lam := by
    intro lam hlam0 hlam1
    rw [chi2_eq_sum_sq_div_sub_one (hmix_sum lam) hq1 (hmix_abs lam hlam0 hlam1)]
    have hpt : ∀ x, q x ^ 2 / mixDist p q lam x ≤ q x / lam := fun x => by
      by_cases hqz : q x = 0
      · simp [hqz]
      · have hqpos : 0 < q x := lt_of_le_of_ne (hq0 x) (Ne.symm hqz)
        have hden : lam * q x ≤ mixDist p q lam x := by
          dsimp only [mixDist]; nlinarith [hp0 x]
        have hden_pos : 0 < mixDist p q lam x := lt_of_lt_of_le (mul_pos hlam0 hqpos) hden
        rw [div_le_div_iff₀ hden_pos hlam0]
        nlinarith [hp0 x]
    have hsum : ∑ x, q x ^ 2 / mixDist p q lam x ≤ 1 / lam := by
      calc ∑ x, q x ^ 2 / mixDist p q lam x
          ≤ ∑ x, q x / lam := Finset.sum_le_sum fun x _ => hpt x
        _ = (∑ x, q x) / lam := (Finset.sum_div _ _ _).symm
        _ = 1 / lam := by rw [hq1]
    have hident : 1 / lam - 1 = (1 - lam) / lam := by field_simp [ne_of_gt hlam0]
    linarith
  have hsharp : ∀ lam : ℝ, 0 < lam → lam < 1 →
      (finChi2 q (mixDist p q lam) = (1 - lam) / lam ↔ ∀ x, p x * q x = 0) := by
    intro lam hlam0 hlam1
    rw [chi2_eq_sum_sq_div_sub_one (hmix_sum lam) hq1 (hmix_abs lam hlam0 (le_of_lt hlam1))]
    have hident : 1 / lam - 1 = (1 - lam) / lam := by field_simp [ne_of_gt hlam0]
    have hsum_q : ∑ x, q x / lam = 1 / lam := by rw [← Finset.sum_div, hq1]
    have hle : ∀ x, q x ^ 2 / mixDist p q lam x ≤ q x / lam := fun x => by
      by_cases hqz : q x = 0
      · simp [hqz]
      · have hqpos : 0 < q x := lt_of_le_of_ne (hq0 x) (Ne.symm hqz)
        have hden_pos : 0 < mixDist p q lam x := by
          dsimp only [mixDist]; nlinarith [hp0 x]
        rw [div_le_div_iff₀ hden_pos hlam0]
        dsimp only [mixDist]
        have hnn : 0 ≤ (1 - lam) * p x * q x :=
          mul_nonneg (mul_nonneg (by linarith) (hp0 x)) (le_of_lt hqpos)
        linarith
    constructor
    · intro heq x
      have hsum_eq : ∑ z, q z ^ 2 / mixDist p q lam z = ∑ z, q z / lam := by linarith
      have hdiff0 : ∑ z, (q z / lam - q z ^ 2 / mixDist p q lam z) = 0 := by
        rw [Finset.sum_sub_distrib]; linarith
      have hpt0 : q x / lam - q x ^ 2 / mixDist p q lam x = 0 :=
        le_antisymm
          (by
            have := Finset.single_le_sum (f := fun z => q z / lam - q z ^ 2 / mixDist p q lam z)
              (fun z _ => sub_nonneg.mpr (hle z)) (Finset.mem_univ x)
            linarith)
          (sub_nonneg.mpr (hle x))
      by_cases hqz : q x = 0
      · rw [hqz, mul_zero]
      · have hqpos : 0 < q x := lt_of_le_of_ne (hq0 x) (Ne.symm hqz)
        have hden_pos : 0 < mixDist p q lam x := by dsimp only [mixDist]; nlinarith [hp0 x]
        have hcross : q x ^ 2 * lam = q x * mixDist p q lam x := by
          have heq' : q x ^ 2 / mixDist p q lam x = q x / lam := by linarith
          exact (div_eq_div_iff (ne_of_gt hden_pos) (ne_of_gt hlam0)).mp heq'
        dsimp only [mixDist] at hcross
        have : (1 - lam) * (p x * q x) = 0 := by linarith
        exact (mul_eq_zero.mp this).resolve_left (by linarith)
    · intro hdisj
      have hterm : ∀ x, q x ^ 2 / mixDist p q lam x = q x / lam := fun x => by
        by_cases hqz : q x = 0
        · simp [hqz]
        · have hpz : p x = 0 := (mul_eq_zero.mp (hdisj x)).resolve_right hqz
          dsimp only [mixDist]
          rw [hpz, mul_zero, zero_add]
          field_simp [ne_of_gt hlam0, hqz]
      simp_rw [hterm, hsum_q, hident]
  -- Perspective convexity helper: for α ∈ [0, 1], a > 0, q ≥ 0:
  -- q² / (α a + (1 - α) q) ≤ α (q² / a) + (1 - α) q
  have hpersp : ∀ (α a b : ℝ), 0 ≤ α → α ≤ 1 → 0 ≤ a → 0 ≤ b → (a = 0 → b = 0) →
      b ^ 2 / (α * a + (1 - α) * b) ≤ α * (b ^ 2 / a) + (1 - α) * b := by
    intro α a b hα0 hα1 ha0 hb0 hab
    by_cases hbz : b = 0
    · simp [hbz]
    · have hb_pos : 0 < b := lt_of_le_of_ne hb0 (Ne.symm hbz)
      have ha_pos : 0 < a := lt_of_le_of_ne ha0 (fun h => hbz (hab h.symm))
      have hden_pos : 0 < α * a + (1 - α) * b := by
        by_cases hαz : α = 0
        · rw [hαz, zero_mul, zero_add, sub_zero, one_mul]; exact hb_pos
        · have hαp : 0 < α := lt_of_le_of_ne hα0 (Ne.symm hαz)
          nlinarith
      rw [div_le_iff₀ hden_pos]
      have hident : (α * (b ^ 2 / a) + (1 - α) * b) * (α * a + (1 - α) * b) - b ^ 2
          = α * (1 - α) * b * (b - a) ^ 2 / a := by
        field_simp [ne_of_gt ha_pos]; ring
      have hnn : 0 ≤ α * (1 - α) * b * (b - a) ^ 2 / a := by
        have h1 : 0 ≤ α * (1 - α) := mul_nonneg hα0 (by linarith)
        exact div_nonneg (mul_nonneg (mul_nonneg h1 hb0) (sq_nonneg _)) (le_of_lt ha_pos)
      linarith
  have hcontract : ∀ lam₁ lam₂ : ℝ, 0 < lam₁ → lam₁ ≤ lam₂ → lam₂ ≤ 1 → lam₁ < 1 →
      finChi2 q (mixDist p q lam₂) ≤ ((1 - lam₂) / (1 - lam₁)) * finChi2 q (mixDist p q lam₁) := by
    intro lam₁ lam₂ h1p h12 h21 h1lt
    let α : ℝ := (1 - lam₂) / (1 - lam₁)
    have hα0 : 0 ≤ α := div_nonneg (by linarith) (by linarith)
    have hα1 : α ≤ 1 := (div_le_one (by linarith)).mpr (by linarith)
    have hcomb : ∀ x, mixDist p q lam₂ x = α * mixDist p q lam₁ x + (1 - α) * q x := fun x => by
      dsimp only [mixDist, α]; field_simp [ne_of_gt (show 0 < 1 - lam₁ by linarith)]; ring
    rw [chi2_eq_sum_sq_div_sub_one (hmix_sum lam₂) hq1 (hmix_abs lam₂ (lt_of_lt_of_le h1p h12) h21),
      chi2_eq_sum_sq_div_sub_one (hmix_sum lam₁) hq1 (hmix_abs lam₁ h1p (le_of_lt h1lt))]
    have hsum : ∑ x, q x ^ 2 / mixDist p q lam₂ x
        ≤ α * (∑ x, q x ^ 2 / mixDist p q lam₁ x) + (1 - α) * 1 := by
      calc ∑ x, q x ^ 2 / mixDist p q lam₂ x
          = ∑ x, q x ^ 2 / (α * mixDist p q lam₁ x + (1 - α) * q x) :=
            Finset.sum_congr rfl fun x _ => by rw [hcomb x]
        _ ≤ ∑ x, (α * (q x ^ 2 / mixDist p q lam₁ x) + (1 - α) * q x) :=
            Finset.sum_le_sum fun x _ =>
              hpersp α (mixDist p q lam₁ x) (q x) hα0 hα1
                (by dsimp only [mixDist]; nlinarith [hp0 x, hq0 x])
                (hq0 x) (hmix_abs lam₁ h1p (le_of_lt h1lt) x)
        _ = α * (∑ x, q x ^ 2 / mixDist p q lam₁ x) + (1 - α) * 1 := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hq1]
    dsimp only [α] at hsum ⊢
    linarith
  have hrel : (∀ x, 0 < p x) → ∀ lam : ℝ, 0 < lam → lam ≤ 1 →
      finChi2 q (mixDist p q lam) ≤ (1 - lam) * finChi2 q p := by
    intro hp_pos lam hlam0 hlam1
    rw [chi2_eq_sum_sq_div_sub_one (hmix_sum lam) hq1 (hmix_abs lam hlam0 hlam1),
      chi2_eq_sum_sq_div_sub_one hp1 hq1 (fun x h0 => absurd h0 (ne_of_gt (hp_pos x)))]
    have hsum : ∑ x, q x ^ 2 / mixDist p q lam x
        ≤ (1 - lam) * (∑ x, q x ^ 2 / p x) + lam * 1 := by
      calc ∑ x, q x ^ 2 / mixDist p q lam x
          ≤ ∑ x, ((1 - lam) * (q x ^ 2 / p x) + (1 - (1 - lam)) * q x) :=
            Finset.sum_le_sum fun x _ => by
              have h := hpersp (1 - lam) (p x) (q x) (by linarith) (by linarith)
                (hp0 x) (hq0 x) (fun h0 => absurd h0 (ne_of_gt (hp_pos x)))
              simpa [mixDist] using h
        _ = (1 - lam) * (∑ x, q x ^ 2 / p x) + lam * 1 := by
            rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, hq1]; ring
    linarith
  exact ⟨hcap, hsharp, hcontract, hrel⟩

/-! ### Theorem 7: Clipped importance-weighting bias and variance bounds -/

/-- **Theorem 7 (Clipped importance-weighting bias and variance bounds; defensive/clipped weights as in Ionides 2008, Hesterberg 1995)**:
For source `p > 0`, target `q`, bounded nonnegative loss `0 ≤ ℓ(x) ≤ B`, and clipping threshold
`M > 0`, define the clipped weight `w_M(x) = min(q(x) / p(x), M)`. Then:
1. **Non-negative bias and `1/(4M)` tail bound (no attainment claimed):**
   `0 ≤ E_q[ℓ] - E_p[w_M * ℓ] ≤ (B / (4 * M)) * (1 + χ²(q ‖ p))`,
2. **Distribution-free clipped variance cap:**
   `Var_p(w_M * ℓ) ≤ E_p[(w_M * ℓ)²] ≤ B² * M`. -/
theorem clipped_iw_bias_variance_tradeoff {α : Type*} [Fintype α]
    {p q : α → ℝ} (hp : ∀ x, 0 < p x) (hp1 : ∑ x, p x = 1)
    (hq0 : ∀ x, 0 ≤ q x) (hq1 : ∑ x, q x = 1)
    {ℓ : α → ℝ} {B M : ℝ} (hℓ0 : ∀ x, 0 ≤ ℓ x) (hℓB : ∀ x, ℓ x ≤ B) (hM : 0 < M) :
    let wM : α → ℝ := fun x => min (q x / p x) M
    0 ≤ finMean q ℓ - finMean p (fun x => wM x * ℓ x)
      ∧ finMean q ℓ - finMean p (fun x => wM x * ℓ x) ≤ (B / (4 * M)) * (1 + finChi2 q p)
      ∧ finVar p (fun x => wM x * ℓ x) ≤ finMean p (fun x => (wM x * ℓ x) ^ 2)
      ∧ finMean p (fun x => (wM x * ℓ x) ^ 2) ≤ B ^ 2 * M := by
  intro wM
  have hB_nn : ∀ x, 0 ≤ B := fun x => le_trans (hℓ0 x) (hℓB x)
  have h1chi2 : 1 + finChi2 q p = ∑ x, p x * (q x / p x) ^ 2 := by
    rw [chi2_eq_sum_sq_div_sub_one hp1 hq1 (fun x h0 => absurd h0 (ne_of_gt (hp x)))]
    have hpt : ∀ x, p x * (q x / p x) ^ 2 = q x ^ 2 / p x := fun x => by
      field_simp [ne_of_gt (hp x)]
    simp_rw [hpt]; ring
  have hdiff : finMean q ℓ - finMean p (fun x => wM x * ℓ x)
      = ∑ x, p x * (q x / p x - wM x) * ℓ x := by
    unfold finMean
    rw [← Finset.sum_sub_distrib]
    refine Finset.sum_congr rfl fun x _ => ?_
    field_simp [ne_of_gt (hp x)]
  have hbias_nn : 0 ≤ finMean q ℓ - finMean p (fun x => wM x * ℓ x) := by
    rw [hdiff]
    refine Finset.sum_nonneg fun x _ => ?_
    have hsub : 0 ≤ q x / p x - wM x := sub_nonneg.mpr (min_le_left _ _)
    exact mul_nonneg (mul_nonneg (le_of_lt (hp x)) hsub) (hℓ0 x)
  have hbias_ub : finMean q ℓ - finMean p (fun x => wM x * ℓ x)
      ≤ (B / (4 * M)) * (1 + finChi2 q p) := by
    rw [hdiff, h1chi2, Finset.mul_sum]
    refine Finset.sum_le_sum fun x _ => ?_
    have hw_nn : 0 ≤ q x / p x := div_nonneg (hq0 x) (le_of_lt (hp x))
    have hquad : q x / p x - wM x ≤ (q x / p x) ^ 2 / (4 * M) := by
      dsimp only [wM]
      rcases le_total (q x / p x) M with h | h
      · rw [min_eq_left h, sub_self]; positivity
      · rw [min_eq_right h, le_div_iff₀ (by positivity : 0 < 4 * M)]
        nlinarith [sq_nonneg (q x / p x - 2 * M)]
    have hstep1 : p x * (q x / p x - wM x) * ℓ x ≤ p x * (q x / p x - wM x) * B :=
      mul_le_mul_of_nonneg_left (hℓB x)
        (mul_nonneg (le_of_lt (hp x)) (sub_nonneg.mpr (min_le_left _ _)))
    have hstep2 : p x * (q x / p x - wM x) * B ≤ p x * ((q x / p x) ^ 2 / (4 * M)) * B :=
      mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left hquad (le_of_lt (hp x))) (hB_nn x)
    calc p x * (q x / p x - wM x) * ℓ x
        ≤ p x * ((q x / p x) ^ 2 / (4 * M)) * B := le_trans hstep1 hstep2
      _ = B / (4 * M) * (p x * (q x / p x) ^ 2) := by ring
  have hvar_le_sec : finVar p (fun x => wM x * ℓ x) ≤ finMean p (fun x => (wM x * ℓ x) ^ 2) := by
    rw [finVar_eq_second_moment_sub_sq hp1]
    nlinarith [sq_nonneg (finMean p (fun x => wM x * ℓ x))]
  have hsec_ub : finMean p (fun x => (wM x * ℓ x) ^ 2) ≤ B ^ 2 * M := by
    unfold finMean
    have hpt : ∀ x, p x * (wM x * ℓ x) ^ 2 ≤ B ^ 2 * M * q x := fun x => by
      have hwM_nn : 0 ≤ wM x := le_min (div_nonneg (hq0 x) (le_of_lt (hp x))) (le_of_lt hM)
      have hwM_le_M : wM x ≤ M := min_le_right _ _
      have hwM_le_w : wM x ≤ q x / p x := min_le_left _ _
      have hwM_sq : wM x ^ 2 ≤ M * (q x / p x) := by nlinarith
      have hℓ_sq : ℓ x ^ 2 ≤ B ^ 2 := by nlinarith [hℓ0 x, hℓB x]
      have hmul : (wM x * ℓ x) ^ 2 ≤ B ^ 2 * M * (q x / p x) := by
        calc (wM x * ℓ x) ^ 2 = wM x ^ 2 * ℓ x ^ 2 := by ring
          _ ≤ (M * (q x / p x)) * B ^ 2 :=
              mul_le_mul hwM_sq hℓ_sq (sq_nonneg _) (mul_nonneg (le_of_lt hM) (div_nonneg (hq0 x) (le_of_lt (hp x))))
          _ = B ^ 2 * M * (q x / p x) := by ring
      calc p x * (wM x * ℓ x) ^ 2
          ≤ p x * (B ^ 2 * M * (q x / p x)) := mul_le_mul_of_nonneg_left hmul (le_of_lt (hp x))
        _ = B ^ 2 * M * q x := by field_simp [ne_of_gt (hp x)]
    calc ∑ x, p x * (wM x * ℓ x) ^ 2
        ≤ ∑ x, B ^ 2 * M * q x := Finset.sum_le_sum fun x _ => hpt x
      _ = B ^ 2 * M := by rw [← Finset.mul_sum, hq1, mul_one]
  exact ⟨hbias_nn, hbias_ub, hvar_le_sec, hsec_ub⟩

/-! ### Theorem 8: Unified TV / Pinsker / Popoviciu / χ² shift-envelope hierarchy -/

/-- **Theorem 8 (Unified distribution-shift envelope hierarchy)**:
For any finite distributions `p > 0`, `q ≥ 0` and any bounded loss `ℓ ∈ [a, b]`:
1. TV / Pinsker chain: `|E_q[ℓ] - E_p[ℓ]| ≤ (b - a) * TV(p, q) ≤ (b - a) * √((1/2) * KL(q ‖ p))`,
2. Variance / Popoviciu `χ²` chain:
   `|E_q[ℓ] - E_p[ℓ]| ≤ √(Var_p(ℓ)) * √(χ²(q ‖ p)) ≤ ((b - a) / 2) * √(χ²(q ‖ p))`. -/
theorem shift_envelope_hierarchy {α : Type*} [Fintype α]
    {p q : α → ℝ} (hp : ∀ x, 0 < p x) (hp1 : ∑ x, p x = 1)
    (hq0 : ∀ x, 0 ≤ q x) (hq1 : ∑ x, q x = 1)
    {ℓ : α → ℝ} {a b : ℝ} (hlo : ∀ x, a ≤ ℓ x) (hhi : ∀ x, ℓ x ≤ b) :
    (|finMean q ℓ - finMean p ℓ| ≤ (b - a) * finTV p q
      ∧ (b - a) * finTV p q ≤ (b - a) * Real.sqrt ((1 / 2 : ℝ) * finKL q p))
    ∧ (|finMean q ℓ - finMean p ℓ| ≤ Real.sqrt (finVar p ℓ) * Real.sqrt (finChi2 q p)
      ∧ Real.sqrt (finVar p ℓ) * Real.sqrt (finChi2 q p)
          ≤ ((b - a) / 2) * Real.sqrt (finChi2 q p)) := by
  have hab : a ≤ b := by
    have hne : Nonempty α := by
      by_contra h
      have : IsEmpty α := not_nonempty_iff.mp h
      simp at hp1
    obtain ⟨x₀⟩ := hne
    exact le_trans (hlo x₀) (hhi x₀)
  have htv := (tv_risk_shift_envelope hp1 hq1 hab).1 ℓ hlo hhi
  have hpinsker : finTV p q ≤ Real.sqrt ((1 / 2 : ℝ) * finKL q p) := by
    have htv_sym : finTV p q = finTV q p := by
      unfold finTV; congr 1; exact Finset.sum_congr rfl fun x _ => abs_sub_comm (p x) (q x)
    rw [htv_sym]
    have h2tv := two_mul_finTV_sq_le_finKL hq0 (fun x => le_of_lt (hp x)) hq1 hp1 (fun x _ => hp x)
    have hsq : finTV q p ^ 2 ≤ (1 / 2 : ℝ) * finKL q p := by linarith
    have hsqrt := Real.sqrt_le_sqrt hsq
    rwa [Real.sqrt_sq (finTV_nonneg q p)] at hsqrt
  have htv_kl : (b - a) * finTV p q ≤ (b - a) * Real.sqrt ((1 / 2 : ℝ) * finKL q p) :=
    mul_le_mul_of_nonneg_left hpinsker (by linarith)
  have hchi2 := (chi2_ess_goodhart_rescue hp hq1 hp1).1 ℓ
  have hpop := popoviciu_var_bound (fun x => le_of_lt (hp x)) hp1 hlo hhi
  have hsqrt_var : Real.sqrt (finVar p ℓ) ≤ (b - a) / 2 := by
    have h1 := Real.sqrt_le_sqrt hpop
    have hsq : (b - a) ^ 2 / 4 = ((b - a) / 2) ^ 2 := by ring
    rw [hsq, Real.sqrt_sq (by linarith)] at h1
    exact h1
  have hvar_pop : Real.sqrt (finVar p ℓ) * Real.sqrt (finChi2 q p)
      ≤ ((b - a) / 2) * Real.sqrt (finChi2 q p) :=
    mul_le_mul_of_nonneg_right hsqrt_var (Real.sqrt_nonneg _)
  exact ⟨⟨htv, htv_kl⟩, ⟨hchi2, hvar_pop⟩⟩

end Solved.Stats.Shift
