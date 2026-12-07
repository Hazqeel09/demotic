"""Censoring-Aware Gaussian Process Surrogate & Kriging-Believer Batch Active Learning for DBTL.

Implements exact, zero-heavy-dependency Bayesian optimization over Demotic biophysical
descriptors + optional sequence similarity kernels:
- **Matérn-5/2 Feature Kernel + Sequence Identity Kernel** (exact Cholesky GP with multi-start
  L-BFGS-B marginal log-likelihood optimization, Rasmussen & Williams 2006).
- **Censoring-Aware Observation Model**: handles ``right_censored`` non-binders (e.g. SPR
  ``KD > 10,000 nM``) and ``left_censored`` assay saturation without distorting GP targets
  (adjusts pseudo-target past the censoring bound with elevated observation variance).
- **Analytical Leave-One-Out Cross-Validation (LOO-CV)** (Rasmussen & Williams Eq. 5.12):
  computes exact LOO Spearman rank correlation and RMSE in O(1) extra matrix operations.
- **Kriging Believer Batch Active Learning** (Ginsbourger et al. 2010): supports Expected
  Improvement (EI), Upper Confidence Bound (UCB), Probability of Improvement (PI), and
  Thompson Sampling (TS) with sequential hallucinated variance updates + sequence diversity
  guard so an entire wet-lab synthesis plate never collapses into near-clones.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr

from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.dbtl.ledger import CensoringKind, DBTLLedger, DesignRecord
from demotic.theorems import TheoremCertificate, certify_d_optimal_batch

AcquisitionKind = Literal["ei", "ucb", "pi", "ts"]


def _kmer_spectrum_vector(seq: str, ks: tuple[int, ...] = (1, 2, 3)) -> dict[str, float]:
    """Build unit-L2-normalized multi-scale k-mer spectrum vector for a Mercer-PSD string kernel."""
    s = seq.strip().upper()
    if not s:
        return {"<EMPTY>": 1.0}
    counts: dict[str, float] = {}
    for k in ks:
        if len(s) >= k:
            for p in range(len(s) - k + 1):
                tok = f"{k}:{s[p : p + k]}"
                counts[tok] = counts.get(tok, 0.0) + 1.0
    if not counts:
        counts[f"0:{s}"] = 1.0
    norm_val = float(np.sqrt(sum(v * v for v in counts.values())))
    if norm_val <= 1e-12:
        return {"<EMPTY>": 1.0}
    inv = 1.0 / norm_val
    return {tok: v * inv for tok, v in counts.items()}


def _seq_similarity_matrix(seqs_a: Sequence[str], seqs_b: Sequence[str]) -> np.ndarray:
    """Guaranteed Mercer Positive-Semi-Definite multi-scale k-mer spectrum cosine kernel in [0, 1].

    Because ``K(s_a, s_b) = <phi(s_a), phi(s_b)>`` is an exact inner product of unit-norm feature
    vectors, the Gram matrix ``K = Phi @ Phi^T`` is mathematically PSD for ANY mix of sequence lengths.
    """
    na, nb = len(seqs_a), len(seqs_b)
    if na == 0 or nb == 0:
        return np.zeros((na, nb), dtype=np.float64)
    vecs_a = [_kmer_spectrum_vector(s) for s in seqs_a]
    vecs_b = vecs_a if seqs_a is seqs_b else [_kmer_spectrum_vector(s) for s in seqs_b]
    vocab: dict[str, int] = {}
    for v in vecs_a:
        for tok in v:
            if tok not in vocab:
                vocab[tok] = len(vocab)
    for v in vecs_b:
        for tok in v:
            if tok not in vocab:
                vocab[tok] = len(vocab)
    dim = len(vocab)
    A = np.zeros((na, dim), dtype=np.float64)
    for i, v in enumerate(vecs_a):
        for tok, val in v.items():
            A[i, vocab[tok]] = val
    B = A if seqs_a is seqs_b else np.zeros((nb, dim), dtype=np.float64)
    if seqs_a is not seqs_b:
        for j, v in enumerate(vecs_b):
            for tok, val in v.items():
                B[j, vocab[tok]] = val
    return np.clip(A @ B.T, 0.0, 1.0)


def _matern52_kernel(X1: np.ndarray, X2: np.ndarray, lengthscale: float) -> np.ndarray:
    """Exact isotropic Matérn-5/2 covariance kernel."""
    ls = max(float(lengthscale), 1e-4)
    sq_dists = (
        np.sum(X1 * X1, axis=1, keepdims=True)
        + np.sum(X2 * X2, axis=1, keepdims=True).T
        - 2.0 * (X1 @ X2.T)
    )
    r = np.sqrt(np.maximum(sq_dists, 0.0)) / ls
    sqrt5_r = np.sqrt(5.0) * r
    return (1.0 + sqrt5_r + (5.0 / 3.0) * (r * r)) * np.exp(-sqrt5_r)


class GaussianProcessSurrogate:
    """Exact Matérn-5/2 (+ optional sequence kernel) Gaussian Process with censoring support.

    Always models an internal **higher-is-better** utility ``u`` (so if the raw assay is
    lower-is-better such as ``K_D``, pass ``higher_is_better=False`` and optionally
    ``log_transform=True`` to model ``-log10(KD)`` — i.e., ``pKD``!).
    """

    def __init__(
        self,
        *,
        higher_is_better: bool = True,
        log_transform: bool = False,
        sequence_kernel_weight: float = 0.0,
        seed: int = 42,
    ) -> None:
        if not (0.0 <= sequence_kernel_weight <= 1.0):
            raise ValueError("sequence_kernel_weight must be in [0, 1].")
        self.higher_is_better = bool(higher_is_better)
        self.log_transform = bool(log_transform)
        self.sequence_kernel_weight = float(sequence_kernel_weight)
        self.seed = int(seed)

        self._fitted = False
        self._x_mean = np.zeros(1)
        self._x_std = np.ones(1)
        self._y_mean = 0.0
        self._y_std = 1.0
        self._X_train = np.zeros((0, 1))
        self._seqs_train: list[str] = []
        self._y_train_std = np.zeros(0)
        self._noise_diag = np.zeros(0)
        self._lengthscale = 1.0
        self._signal_var = 1.0
        self._noise_var = 0.05
        self._L_factor: tuple[np.ndarray, bool] | None = None
        self._alpha = np.zeros(0)
        self._loo_spearman = float("nan")
        self._loo_rmse = float("nan")

    def _to_utility(self, values: np.ndarray) -> np.ndarray:
        arr = np.asarray(values, dtype=np.float64)
        if self.log_transform:
            arr = np.log10(np.maximum(arr, 1e-12))
        return arr if self.higher_is_better else -arr

    def _from_utility(self, util: np.ndarray) -> np.ndarray:
        raw = util if self.higher_is_better else -util
        if self.log_transform:
            return np.power(10.0, raw)
        return raw

    def _kernel(
        self,
        X1: np.ndarray,
        X2: np.ndarray,
        seqs1: Sequence[str] | None,
        seqs2: Sequence[str] | None,
        lengthscale: float,
        signal_var: float,
    ) -> np.ndarray:
        k_feat = _matern52_kernel(X1, X2, lengthscale)
        if self.sequence_kernel_weight > 0.0 and seqs1 is not None and seqs2 is not None:
            k_seq = _seq_similarity_matrix(seqs1, seqs2)
            w = self.sequence_kernel_weight
            k = (1.0 - w) * k_feat + w * k_seq
        else:
            k = k_feat
        return float(signal_var) * k

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        *,
        censoring: Sequence[CensoringKind] | None = None,
        sequences: Sequence[str] | None = None,
    ) -> GaussianProcessSurrogate:
        """Fit exact GP hyperparameters via multi-start marginal log-likelihood optimization."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_raw = np.asarray(y, dtype=np.float64)
        if X_arr.ndim != 2 or len(X_arr) != len(y_raw):
            raise ValueError(f"X shape {X_arr.shape} incompatible with y length {len(y_raw)}.")
        n, d = X_arr.shape
        if n < 2:
            raise ValueError(f"GaussianProcessSurrogate requires >= 2 observations, got {n}.")

        # Standardize features safely (guard zero-variance columns)
        self._x_mean = np.mean(X_arr, axis=0)
        x_std = np.std(X_arr, axis=0)
        self._x_std = np.where(x_std > 1e-9, x_std, 1.0)
        X_norm = (X_arr - self._x_mean) / self._x_std

        # Transform target to internal higher-is-better utility space
        u = self._to_utility(y_raw)

        # Censoring-aware pseudo-target + heteroscedastic noise adjustment
        censor_list: list[CensoringKind] = (
            list(censoring) if censoring is not None else ["exact"] * n
        )
        u_scale = max(float(np.std(u)), 1e-3)
        u_adj = u.copy()
        extra_noise = np.zeros(n, dtype=np.float64)
        for i, c in enumerate(censor_list):
            if c == "exact":
                continue
            # If raw assay is lower-is-better (e.g. KD) and right_censored (>10uM), utility u=-log10(KD) is LEFT-censored (worse than bound).
            # If raw assay is higher-is-better (e.g. Tm) and left_censored (<40C), utility u is LEFT-censored (worse than bound).
            is_worse_than_bound = (c == "right_censored" and not self.higher_is_better) or (
                c == "left_censored" and self.higher_is_better
            )
            if is_worse_than_bound:
                u_adj[i] = u[i] - 0.75 * u_scale
            else:
                u_adj[i] = u[i] + 0.75 * u_scale
            extra_noise[i] = 0.35  # elevated variance reflecting inequality uncertainty

        self._y_mean = float(np.mean(u_adj))
        self._y_std = max(float(np.std(u_adj)), 1e-6)
        y_std_vec = (u_adj - self._y_mean) / self._y_std

        seqs = list(sequences) if sequences is not None else [""] * n
        self._X_train = X_norm
        self._seqs_train = seqs
        self._y_train_std = y_std_vec
        self._noise_diag = extra_noise

        # Multi-start marginal log-likelihood optimization in log-parameter space
        def neg_lml(log_params: np.ndarray) -> float:
            ls = float(np.exp(log_params[0]))
            sv = float(np.exp(log_params[1]))
            nv = float(np.exp(log_params[2]))
            K = self._kernel(X_norm, X_norm, seqs, seqs, ls, sv)
            K[np.diag_indices(n)] += nv + extra_noise + 1e-6
            try:
                L, lower = cho_factor(K, lower=True, check_finite=False)
                alpha = cho_solve((L, lower), y_std_vec, check_finite=False)
                lml = (
                    -0.5 * float(y_std_vec @ alpha)
                    - float(np.sum(np.log(np.diag(L))))
                    - 0.5 * n * np.log(2.0 * np.pi)
                )
                return -lml if np.isfinite(lml) else 1e12
            except np.linalg.LinAlgError:
                return 1e12

        bounds = [
            (np.log(0.15), np.log(max(20.0, float(np.sqrt(d)) * 10.0))),
            (np.log(0.05), np.log(10.0)),
            (np.log(1e-3), np.log(2.0)),
        ]
        inits = [
            np.log([max(1.0, float(np.sqrt(d))), 1.0, 0.08]),
            np.log([0.5, 0.8, 0.25]),
            np.log([3.0, 1.2, 0.02]),
        ]
        best_res = None
        for x0 in inits:
            x0_c = np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds])
            res = minimize(neg_lml, x0_c, method="L-BFGS-B", bounds=bounds)
            if best_res is None or res.fun < best_res.fun:
                best_res = res

        if best_res is None:
            raise RuntimeError(
                "GP hyperparameter optimization failed to produce any valid solution."
            )
        self._lengthscale = float(np.exp(best_res.x[0]))
        self._signal_var = float(np.exp(best_res.x[1]))
        self._noise_var = float(np.exp(best_res.x[2]))

        # Final Cholesky factorization + analytical LOO-CV (Rasmussen & Williams Eq. 5.12)
        K = self._kernel(X_norm, X_norm, seqs, seqs, self._lengthscale, self._signal_var)
        K[np.diag_indices(n)] += self._noise_var + extra_noise + 1e-6
        c_mat, lower_flag = cho_factor(K, lower=True, check_finite=False)
        self._L_factor = (np.asarray(c_mat, dtype=np.float64), bool(lower_flag))
        self._alpha = np.asarray(
            cho_solve(self._L_factor, y_std_vec, check_finite=False), dtype=np.float64
        )

        K_inv = cho_solve(self._L_factor, np.eye(n), check_finite=False)
        diag_kinv = np.maximum(np.diag(K_inv), 1e-12)
        loo_pred_std = y_std_vec - (self._alpha / diag_kinv)
        loo_pred_u = loo_pred_std * self._y_std + self._y_mean
        self._loo_rmse = float(np.sqrt(np.mean((loo_pred_u - u_adj) ** 2)))
        if n >= 3 and np.std(loo_pred_u) > 1e-12 and np.std(u_adj) > 1e-12:
            r_val = float(spearmanr(loo_pred_u, u_adj).statistic)
            self._loo_spearman = r_val if np.isfinite(r_val) else 0.0
        else:
            self._loo_spearman = float("nan")

        self._fitted = True
        return self

    @property
    def loo_spearman(self) -> float:
        return self._loo_spearman

    @property
    def loo_rmse(self) -> float:
        return self._loo_rmse

    def predict_utility(
        self,
        X_cand: np.ndarray,
        *,
        sequences: Sequence[str] | None = None,
        return_cov: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict posterior mean and epistemic std (or full covariance) in utility space."""
        if not self._fitted or self._L_factor is None:
            raise RuntimeError("GaussianProcessSurrogate must be fitted before calling predict().")
        X_arr = np.asarray(X_cand, dtype=np.float64)
        X_norm = (X_arr - self._x_mean) / self._x_std
        c_seqs = list(sequences) if sequences is not None else [""] * len(X_norm)

        K_star = self._kernel(
            X_norm, self._X_train, c_seqs, self._seqs_train, self._lengthscale, self._signal_var
        )
        mean_std = K_star @ self._alpha
        mean_u = mean_std * self._y_std + self._y_mean

        V = np.asarray(cho_solve(self._L_factor, K_star.T, check_finite=False), dtype=np.float64)
        if return_cov:
            K_ss = self._kernel(X_norm, X_norm, c_seqs, c_seqs, self._lengthscale, self._signal_var)
            cov_std = K_ss - K_star @ V
            cov_std = 0.5 * (cov_std + cov_std.T)
            cov_u = cov_std * (self._y_std**2)
            return mean_u, cov_u

        k_diag = np.full(len(X_norm), self._signal_var, dtype=np.float64)
        var_std = np.maximum(k_diag - np.sum(K_star * V.T, axis=1), 1e-12)
        std_u = np.sqrt(var_std) * self._y_std
        return mean_u, std_u


@dataclass(frozen=True)
class NextRoundProposal:
    """One active-learning candidate selected for the next wet-lab synthesis round."""

    rank: int
    design_id: str
    predicted_utility: float
    predicted_assay_value: float
    epistemic_std: float
    acquisition_score: float
    prob_improvement_over_best: float
    role: Literal["exploit", "balanced", "explore"]
    rationale: str

    def to_dict(self) -> dict[str, object]:
        return {
            "rank": self.rank,
            "design_id": self.design_id,
            "predicted_utility": round(self.predicted_utility, 4),
            "predicted_assay_value": round(self.predicted_assay_value, 4),
            "epistemic_std": round(self.epistemic_std, 4),
            "acquisition_score": round(self.acquisition_score, 4),
            "prob_improvement_over_best": round(self.prob_improvement_over_best, 4),
            "role": self.role,
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class ActiveLearningReport:
    """Kriging-Believer active-learning next-round synthesis recommendation report."""

    assay_name: str
    acquisition: AcquisitionKind
    n_training_points: int
    n_candidates_evaluated: int
    batch_size: int
    feature_names: tuple[str, ...]
    surrogate_loo_spearman: float
    surrogate_loo_rmse: float
    best_observed_utility: float
    proposals: list[NextRoundProposal]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "assay_name": self.assay_name,
            "acquisition": self.acquisition,
            "n_training_points": self.n_training_points,
            "n_candidates_evaluated": self.n_candidates_evaluated,
            "batch_size": self.batch_size,
            "feature_names": list(self.feature_names),
            "surrogate_loo_spearman": (
                None
                if not np.isfinite(self.surrogate_loo_spearman)
                else round(self.surrogate_loo_spearman, 4)
            ),
            "surrogate_loo_rmse": (
                None
                if not np.isfinite(self.surrogate_loo_rmse)
                else round(self.surrogate_loo_rmse, 4)
            ),
            "best_observed_utility": round(self.best_observed_utility, 4),
            "proposals": [p.to_dict() for p in self.proposals],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        rho_str = (
            f"{self.surrogate_loo_spearman:.3f}"
            if np.isfinite(self.surrogate_loo_spearman)
            else "n/a"
        )
        lines = [
            f"# Demotic DBTL Active-Learning Next-Round Proposal (`{self.assay_name}`)",
            "",
            f"- **Acquisition Strategy:** `{self.acquisition.upper()}` (Kriging Believer batch diversification)",
            f"- **Training Observations:** `{self.n_training_points}` | **Candidate Pool:** `{self.n_candidates_evaluated}` | **Selected Batch:** `{len(self.proposals)}`",
            f"- **Surrogate Analytical LOO-CV:** Spearman $\\rho$ = `{rho_str}`, RMSE = `{self.surrogate_loo_rmse:.3f}`",
            "",
            "| Rank | Design | Pred Assay | Uncertainty ($\\sigma$) | P(Improve) | Acq | Role |",
            "| ---: | :--- | ---: | ---: | ---: | ---: | :--- |",
        ]
        for p in self.proposals:
            lines.append(
                f"| {p.rank} | `{p.design_id}` | {p.predicted_assay_value:.3g} | "
                f"{p.epistemic_std:.3f} | {100.0 * p.prob_improvement_over_best:.1f}% | "
                f"{p.acquisition_score:.4f} | `{p.role}` |"
            )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _acquisition_values(
    mu: np.ndarray,
    sigma: np.ndarray,
    y_best: float,
    kind: AcquisitionKind,
    *,
    beta: float,
    rng: np.random.Generator,
    cov: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute acquisition vector and P(improvement over y_best)."""
    s = np.maximum(sigma, 1e-9)
    z = (mu - y_best) / s
    pi = norm.cdf(z)
    if kind == "ei":
        acq = (mu - y_best) * pi + s * norm.pdf(z)
    elif kind == "ucb":
        acq = mu + float(beta) * s
    elif kind == "pi":
        acq = pi
    elif kind == "ts":
        if cov is not None:
            cov_sym = 0.5 * (cov + cov.T)
            eigvals, eigvecs = np.linalg.eigh(cov_sym)
            cov_psd = (eigvecs * np.maximum(eigvals, 1e-8)) @ eigvecs.T
            L = np.linalg.cholesky(cov_psd)
            acq = mu + L @ rng.standard_normal(len(mu))
        else:
            acq = rng.normal(mu, s)
    else:
        raise ValueError(f"Unsupported acquisition kind {kind!r}; expected ei/ucb/pi/ts.")
    return np.asarray(acq, dtype=np.float64), np.asarray(pi, dtype=np.float64)


class ActiveLearningAdvisor:
    """Closed-loop Kriging-Believer Batch Active Learning Advisor over a ``DBTLLedger``."""

    def __init__(
        self,
        *,
        acquisition: AcquisitionKind = "ei",
        ucb_beta: float = 1.96,
        log_transform: bool = False,
        sequence_kernel_weight: float = 0.2,
        max_sequence_identity_in_batch: float = 0.95,
        seed: int = 42,
    ) -> None:
        self.acquisition: AcquisitionKind = acquisition
        self.ucb_beta = float(ucb_beta)
        self.log_transform = bool(log_transform)
        self.sequence_kernel_weight = float(sequence_kernel_weight)
        self.max_sequence_identity_in_batch = float(max_sequence_identity_in_batch)
        self.seed = int(seed)

    def propose_next_round(
        self,
        ledger: DBTLLedger,
        assay_name: str,
        *,
        batch_size: int = 8,
        feature_names: Sequence[str] | None = None,
        candidate_pool: Sequence[DesignRecord] | None = None,
    ) -> ActiveLearningReport:
        """Fit censoring-aware GP on tested designs in ``ledger`` and pick diverse next-round batch."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

        latest = ledger.latest_assays(assay_name)
        informative_rows: list[tuple[DesignRecord, Any]] = []
        higher_is_better: bool | None = None
        for did, meas in latest.items():
            rec = ledger.designs.get(did)
            if rec is None or not meas.is_binding_informative:
                continue
            informative_rows.append((rec, meas))
            if higher_is_better is None:
                higher_is_better = meas.higher_is_better

        if len(informative_rows) < 2:
            raise ValueError(
                f"ActiveLearningAdvisor requires >= 2 tested designs in ledger for assay {assay_name!r}, "
                f"found {len(informative_rows)}."
            )
        if higher_is_better is None:
            raise RuntimeError(
                "Could not infer assay direction (higher_is_better) from informative rows."
            )

        # Derive a physically safe worst-case censored bound for `no_detected_binding` records
        # so e.g. `value=0.0, higher_is_better=False, log_transform=True` NEVER becomes +12 super-binder!
        quant_vals = [
            float(m.value)
            for _, m in informative_rows
            if m.resolved_outcome_status != "no_detected_binding"
        ]
        train_pairs: list[tuple[DesignRecord, float, CensoringKind]] = []
        for rec, meas in informative_rows:
            if meas.resolved_outcome_status == "no_detected_binding":
                if higher_is_better:
                    fallback = (
                        float(meas.hit_threshold)
                        if meas.hit_threshold is not None
                        else (min(quant_vals) - 1.0 if quant_vals else float(meas.value))
                    )
                    val_eff = (
                        min(float(meas.value), fallback)
                        if not self.log_transform
                        else max(
                            min(float(meas.value), fallback) if float(meas.value) > 0 else fallback,
                            1e-6,
                        )
                    )
                    cens_eff: CensoringKind = "left_censored"
                else:
                    # Lower is better (e.g., KD): non-binder is WORSE than highest tested/threshold concentration
                    pos_q = [v for v in quant_vals if v > 0.0]
                    worst_hi = max(
                        [v for v in pos_q]
                        + (
                            [float(meas.hit_threshold) * 10.0]
                            if meas.hit_threshold is not None
                            else []
                        )
                        + ([float(meas.value)] if float(meas.value) > 0.0 else []),
                        default=1e5,
                    )
                    val_eff = (
                        worst_hi if float(meas.value) <= 0.0 else max(float(meas.value), worst_hi)
                    )
                    cens_eff = "right_censored"
                train_pairs.append((rec, val_eff, cens_eff))
            else:
                train_pairs.append((rec, float(meas.value), meas.censoring))

        candidates = (
            list(candidate_pool)
            if candidate_pool is not None
            else ledger.untested_designs(assay_name)
        )
        if not candidates:
            raise ValueError(
                f"No untested candidate designs available in ledger for assay {assay_name!r}."
            )

        # Determine shared numeric features across training set and candidates
        if feature_names is not None:
            feat_cols = tuple(feature_names)
        else:
            common = set(train_pairs[0][0].features.keys())
            for rec, _, _ in train_pairs[1:]:
                common &= set(rec.features.keys())
            for cand in candidates:
                common &= set(cand.features.keys())
            feat_cols = tuple(sorted(common))

        if not feat_cols:
            raise ValueError(
                "No shared numeric features found between tested designs and untested candidates."
            )

        X_train = np.array(
            [[rec.features[f] for f in feat_cols] for rec, _, _ in train_pairs], dtype=np.float64
        )
        y_train = np.array([val for _, val, _ in train_pairs], dtype=np.float64)
        censor_train = [c for _, _, c in train_pairs]
        seqs_train = [rec.sequence for rec, _, _ in train_pairs]
        has_seqs = all(bool(s) for s in seqs_train) and all(bool(c.sequence) for c in candidates)

        gp = GaussianProcessSurrogate(
            higher_is_better=higher_is_better,
            log_transform=self.log_transform,
            sequence_kernel_weight=self.sequence_kernel_weight if has_seqs else 0.0,
            seed=self.seed,
        ).fit(X_train, y_train, censoring=censor_train, sequences=seqs_train if has_seqs else None)

        # Best observed exact OR favorable-side saturated (e.g. KD < 0.1 nM left_censored) utility
        strong_censor = "right_censored" if higher_is_better else "left_censored"
        ref_list = [val for _, val, c in train_pairs if c in ("exact", strong_censor)]
        ref_vals = np.array(ref_list, dtype=np.float64) if ref_list else y_train
        y_best_u = float(np.max(gp._to_utility(ref_vals)))

        X_cand = np.array(
            [[c.features[f] for f in feat_cols] for c in candidates], dtype=np.float64
        )
        seqs_cand = [c.sequence for c in candidates]
        mu0, cov0 = gp.predict_utility(
            X_cand, sequences=seqs_cand if has_seqs else None, return_cov=True
        )
        sigma0 = np.sqrt(np.maximum(np.diag(cov0), 1e-12))

        # Kriging Believer sequential batch selection (exact Schur-complement variance update!)
        rng = np.random.default_rng(self.seed)
        mu_cur = mu0.copy()
        cov_cur = cov0.copy()
        selected_indices: list[int] = []
        proposals: list[NextRoundProposal] = []
        n_pick = min(int(batch_size), len(candidates))

        med_sigma0 = float(np.median(sigma0))
        med_mu0 = float(np.median(mu0))
        obs_noise_u2 = max(gp._noise_var * (gp._y_std**2), 1e-12 * max(gp._y_std**2, 1e-12))

        for step in range(n_pick):
            sig_cur = np.sqrt(np.maximum(np.diag(cov_cur), 1e-12))
            acq, pi = _acquisition_values(
                mu_cur,
                sig_cur,
                y_best_u,
                self.acquisition,
                beta=self.ucb_beta,
                rng=rng,
                cov=cov_cur if self.acquisition == "ts" else None,
            )
            # Mask already-selected candidates and optionally near-identical sequence clones
            acq_masked = acq.copy()
            for idx in selected_indices:
                acq_masked[idx] = -np.inf

            if has_seqs and selected_indices and self.max_sequence_identity_in_batch < 1.0:
                sel_seqs = [seqs_cand[i] for i in selected_indices]
                sim_mat = _seq_similarity_matrix(seqs_cand, sel_seqs)
                max_sim = np.max(sim_mat, axis=1)
                # Only apply sequence-clone veto if diverse alternatives remain
                diverse_mask = max_sim <= self.max_sequence_identity_in_batch
                if np.any(diverse_mask & np.isfinite(acq_masked)):
                    acq_masked[~diverse_mask] = -np.inf

            best_idx = int(np.argmax(acq_masked))
            if not np.isfinite(acq_masked[best_idx]):
                break

            selected_indices.append(best_idx)
            pred_u = float(mu0[best_idx])
            pred_raw = float(gp._from_utility(np.array([pred_u]))[0])
            ep_std = float(sigma0[best_idx])
            pi_val = float(pi[best_idx])
            acq_val = float(acq[best_idx])

            if pred_u >= med_mu0 and ep_std <= med_sigma0:
                role: Literal["exploit", "balanced", "explore"] = "exploit"
                rationale = (
                    f"High predicted performance (assay={pred_raw:.3g}) with low uncertainty "
                    f"(sigma={ep_std:.3f}); exploits validated high-affinity region."
                )
            elif ep_std > med_sigma0 and pred_u < med_mu0:
                role = "explore"
                rationale = (
                    f"High epistemic uncertainty (sigma={ep_std:.3f}) in under-sampled region; "
                    f"maximizes information gain for subsequent DBTL rounds."
                )
            else:
                role = "balanced"
                rationale = (
                    f"Strong upside (pred={pred_raw:.3g}, P(improve)={100.0 * pi_val:.1f}%) "
                    f"with informative uncertainty (sigma={ep_std:.3f})."
                )

            proposals.append(
                NextRoundProposal(
                    rank=step + 1,
                    design_id=candidates[best_idx].design_id,
                    predicted_utility=pred_u,
                    predicted_assay_value=pred_raw,
                    epistemic_std=ep_std,
                    acquisition_score=acq_val,
                    prob_improvement_over_best=pi_val,
                    role=role,
                    rationale=rationale,
                )
            )

            # Kriging Believer exact Schur-complement covariance update (hallucinating y_hat = mu_cur[best_idx]):
            # Mean remains unchanged under Kriging Believer, while covariance shrinks strictly:
            # Cov_new = Cov_cur - (c @ c^T) / (c_ii + sigma_n^2)
            c_col = cov_cur[:, best_idx : best_idx + 1]
            denom = float(cov_cur[best_idx, best_idx]) + obs_noise_u2
            cov_cur = cov_cur - (c_col @ c_col.T) / max(denom, 1e-12)
            cov_cur = 0.5 * (cov_cur + cov_cur.T)

        prov = capture_provenance(
            input_sha256=hash_payload(
                {
                    "train": [r.design_id for r, _, _ in train_pairs],
                    "candidates": [c.design_id for c in candidates],
                }
            ),
            parameters={
                "assay_name": assay_name,
                "acquisition": self.acquisition,
                "batch_size": batch_size,
                "feature_names": list(feat_cols),
                "log_transform": self.log_transform,
            },
            device="cpu",
        )
        return ActiveLearningReport(
            assay_name=assay_name,
            acquisition=self.acquisition,
            n_training_points=len(train_pairs),
            n_candidates_evaluated=len(candidates),
            batch_size=len(proposals),
            feature_names=feat_cols,
            surrogate_loo_spearman=gp.loo_spearman,
            surrogate_loo_rmse=gp.loo_rmse,
            best_observed_utility=y_best_u,
            proposals=proposals,
            provenance=prov,
        )


@dataclass(frozen=True)
class DOptimalBatchReport:
    """Kiefer-Wolfowitz D-optimal experimental batch selection report for DBTL."""

    n_candidates: int
    batch_k: int
    feature_names: tuple[str, ...]
    selected_design_ids: tuple[str, ...]
    optimal_weights: dict[str, float]
    duality_gap: float
    effective_independent_batch_size: float | None
    certificate: TheoremCertificate
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_candidates": self.n_candidates,
            "batch_k": self.batch_k,
            "feature_names": list(self.feature_names),
            "selected_design_ids": list(self.selected_design_ids),
            "optimal_weights": {k: round(v, 6) for k, v in self.optimal_weights.items()},
            "duality_gap": self.duality_gap,
            "effective_independent_batch_size": (
                None
                if self.effective_independent_batch_size is None
                else round(self.effective_independent_batch_size, 4)
            ),
            "certificate": self.certificate.to_dict(),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def select_d_optimal_batch(
    candidates: Sequence[DesignRecord] | Mapping[str, Sequence[float]],
    *,
    feature_names: Sequence[str] | None = None,
    batch_k: int = 8,
    include_intercept: bool = True,
    standardize: bool = True,
    batch_correlation_rho: float | None = None,
    snr_s: float = 4.0,
) -> DOptimalBatchReport:
    """Select an information-maximizing wet-lab batch with exact Kiefer-Wolfowitz duality certificate.

    Backed by ``Formal/Stats/ExperimentalDesign.lean`` (``certify_d_optimal_batch``): computes
    Titterington-Fedorov D-optimal experimental design weights maximizing ``log det M(w)`` and
    certifies near-optimality via the exact Kiefer-Wolfowitz duality gap ``max_x q(x) - d``.
    """
    if isinstance(batch_k, bool) or int(batch_k) < 1:
        raise ValueError(f"batch_k must be an int >= 1, got {batch_k!r}.")

    if isinstance(candidates, Mapping):
        if not candidates:
            raise ValueError("select_d_optimal_batch requires at least one candidate.")
        design_ids = [str(k) for k in candidates]
        X = np.asarray([list(v) for v in candidates.values()], dtype=np.float64)
        if X.ndim != 2 or X.shape[1] == 0:
            raise ValueError(
                f"Candidate feature vectors must form a 2D matrix, got shape {X.shape}."
            )
        if feature_names is not None:
            f_names = tuple(str(f) for f in feature_names)
            if len(f_names) != X.shape[1]:
                raise ValueError(
                    f"feature_names length ({len(f_names)}) does not match feature vector width ({X.shape[1]})."
                )
        else:
            f_names = tuple(f"f{i}" for i in range(X.shape[1]))
    else:
        recs = list(candidates)
        if not recs:
            raise ValueError("select_d_optimal_batch requires at least one DesignRecord.")
        design_ids = [r.design_id for r in recs]
        if feature_names is not None:
            f_names = tuple(str(f) for f in feature_names)
        else:
            common = set(recs[0].features.keys())
            for r in recs[1:]:
                common &= set(r.features.keys())
            f_names = tuple(sorted(common))
        if not f_names:
            raise ValueError("No shared numeric features across candidate DesignRecords.")
        X = np.asarray([[float(r.features[f]) for f in f_names] for r in recs], dtype=np.float64)

    if not np.all(np.isfinite(X)):
        raise ValueError("Candidate feature matrix must contain only finite numbers.")

    # Drop zero-variance (constant) feature columns before augmenting with intercept to avoid rank deficiency
    col_std = np.std(X, axis=0) if len(X) >= 2 else np.ones(X.shape[1], dtype=np.float64)
    active_cols = [i for i in range(X.shape[1]) if float(col_std[i]) > 1e-9]
    if not active_cols:
        raise ValueError(
            "All candidate feature columns have zero variance; cannot run D-optimal design."
        )
    X_work = X[:, active_cols].copy()
    f_names = tuple(f_names[i] for i in active_cols)

    if standardize and len(X_work) >= 2:
        mu = np.mean(X_work, axis=0)
        sd = np.std(X_work, axis=0)
        X_work = (X_work - mu) / sd

    if include_intercept:
        X_aug = np.hstack([np.ones((len(X_work), 1), dtype=np.float64), X_work])
    else:
        X_aug = X_work

    eff_k = min(int(batch_k), len(design_ids))
    cert = certify_d_optimal_batch(
        X_aug.tolist(),
        batch_k=eff_k,
        batch_correlation_rho=batch_correlation_rho,
        snr_s=snr_s,
    )
    opt_w = cert.metrics["optimal_weights"]
    sel_idx = cert.metrics["selected_indices"]
    if not isinstance(opt_w, list) or not isinstance(sel_idx, list):
        raise RuntimeError(
            "D-optimal batch certificate returned malformed optimal_weights or selected_indices."
        )
    selected_ids = tuple(design_ids[int(i)] for i in sel_idx[:eff_k])
    weight_map = {design_ids[i]: float(opt_w[i]) for i in range(len(design_ids))}
    gap = float(cert.metrics["kiefer_wolfowitz_duality_gap"])
    eff_b = cert.metrics.get("effective_independent_batch_size")
    eff_b_f = float(eff_b) if eff_b is not None else None

    summary = (
        f"Selected {len(selected_ids)}/{len(design_ids)} D-optimal DBTL candidate(s) "
        f"(Kiefer-Wolfowitz duality gap={gap:.2e}"
        + (f", effective independent batch size={eff_b_f:.2f}" if eff_b_f is not None else "")
        + ")."
    )
    prov = capture_provenance(
        input_sha256=hash_payload({"design_ids": design_ids, "features": list(f_names)}),
        parameters={"batch_k": eff_k, "include_intercept": include_intercept, "duality_gap": gap},
        device="cpu",
    )
    return DOptimalBatchReport(
        n_candidates=len(design_ids),
        batch_k=eff_k,
        feature_names=f_names,
        selected_design_ids=selected_ids,
        optimal_weights=weight_map,
        duality_gap=gap,
        effective_independent_batch_size=eff_b_f,
        certificate=cert,
        summary=summary,
        provenance=prov,
    )
