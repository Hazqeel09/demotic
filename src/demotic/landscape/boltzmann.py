"""Boltzmann Ensemble Reweighting & Conformational Thermodynamics (`demotic.landscape.boltzmann`, Layer 6).

Unifies conformational ensembles sampled by generative foundation models (OpenProtein.AI Gibbs,
Prefix-Conditioned Boltzmann Generators ``pbg``, Boltz-2 multi-draw, OpenDDE v2, or MD trajectories)
with exact statistical-mechanical Boltzmann reweighting against Demotic physics energies:

  log w_i(T) = -E_target(x_i) / (k_B T) - log q_proposal(x_i)

Computes:
  - Exact normalized Boltzmann weights ``w_i`` and Kish Effective Sample Size ``ESS = 1 / sum(w_i^2)``
    (catching importance-sampling weight collapse immediately!).
  - Exact Helmholtz free energy ``F(T)``, Boltzmann mean energy ``<E>_T``, conformational Shannon
    entropy ``S(T) = -k_B sum w_i ln w_i``, and heat capacity ``C_v(T) = Var_w(E) / (k_B T^2)``.
  - Reweighted ensemble expectations & variances for arbitrary structural observables (e.g. RMSD, Rg,
    binding dG, interface SASA, ipSAE) across arbitrary temperature sweeps.
  - Attached Lean-4 ``FeynmanKacSMC.lean`` (ESS collapse wall) and ``EnsembleBlend.lean``
    (Krogh-Vedelsby ambiguity) certificates.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.scoring.score_function import ScoreFunction, get_fa_scorefxn
from demotic.theorems import (
    TheoremCertificate,
    certify_ensemble_diversity,
    certify_info_thermo,
    certify_markov_mixing,
    certify_smc_steering,
)

# Exact gas constant k_B in kcal / (mol * K) (CODATA 2018)
KB_KCAL_MOL_K: float = 0.00198720425864083


@dataclass(frozen=True)
class BoltzmannStateWeight:
    """Single conformation entry with target energy, log proposal density, and Boltzmann weight."""

    state_id: str
    energy_kcal_mol: float
    log_proposal_density: float
    log_unnormalized_weight: float
    boltzmann_weight: float

    def to_dict(self) -> dict[str, object]:
        return {
            "state_id": self.state_id,
            "energy_kcal_mol": round(self.energy_kcal_mol, 4),
            "log_proposal_density": round(self.log_proposal_density, 4),
            "log_unnormalized_weight": round(self.log_unnormalized_weight, 4),
            "boltzmann_weight": round(self.boltzmann_weight, 6),
        }


@dataclass(frozen=True)
class BoltzmannEnsembleReport:
    """Complete Boltzmann-reweighted thermodynamic & ESS-audited conformational ensemble report."""

    n_states: int
    temperature_K: float
    kT_kcal_mol: float
    free_energy_F_kcal_mol: float
    mean_energy_kcal_mol: float
    energy_std_kcal_mol: float
    conformational_entropy_kcal_mol_K: (
        float  # Discrete sample-weight Shannon entropy (-k_B sum w ln w <= k_B ln N)
    )
    heat_capacity_Cv_kcal_mol_K: float
    kish_ess: float
    ess_fraction: float
    max_weight: float
    weight_collapsed: bool
    states: tuple[BoltzmannStateWeight, ...]
    reweighted_observables: dict[str, dict[str, float]]
    smc_ess_certificate: TheoremCertificate
    diversity_certificate: TheoremCertificate
    summary: str
    sampling_mode: Literal[
        "unweighted_energies", "boltzmann_at_temperature", "importance_with_proposal"
    ] = "unweighted_energies"
    weight_shannon_entropy_nats: float = 0.0
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_states": self.n_states,
            "temperature_K": self.temperature_K,
            "kT_kcal_mol": round(self.kT_kcal_mol, 6),
            "sampling_mode": self.sampling_mode,
            "free_energy_F_kcal_mol": round(self.free_energy_F_kcal_mol, 5),
            "mean_energy_kcal_mol": round(self.mean_energy_kcal_mol, 5),
            "energy_std_kcal_mol": round(self.energy_std_kcal_mol, 5),
            "conformational_entropy_kcal_mol_K": round(self.conformational_entropy_kcal_mol_K, 6),
            "weight_shannon_entropy_nats": round(self.weight_shannon_entropy_nats, 6),
            "heat_capacity_Cv_kcal_mol_K": round(self.heat_capacity_Cv_kcal_mol_K, 6),
            "kish_ess": round(self.kish_ess, 4),
            "ess_fraction": round(self.ess_fraction, 5),
            "max_weight": round(self.max_weight, 5),
            "weight_collapsed": self.weight_collapsed,
            "states": [s.to_dict() for s in self.states],
            "reweighted_observables": dict(self.reweighted_observables),
            "smc_ess_certificate": self.smc_ess_certificate.to_dict(),
            "diversity_certificate": self.diversity_certificate.to_dict(),
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


SamplingMode = Literal[
    "unweighted_energies", "boltzmann_at_temperature", "importance_with_proposal"
]


def reweight_boltzmann_ensemble(
    energies_kcal_mol: Sequence[float] | None = None,
    *,
    poses: Sequence[Pose] | None = None,
    state_ids: Sequence[str] | None = None,
    log_proposal_densities: Sequence[float] | None = None,
    sampling_mode: SamplingMode = "unweighted_energies",
    proposal_temperature_K: float | None = None,
    observables: Mapping[str, Sequence[float]] | None = None,
    temperature_K: float = 300.0,
    min_ess_fraction: float = 0.10,
    scorefxn: ScoreFunction | None = None,
) -> BoltzmannEnsembleReport:
    """Importance-reweight a conformational ensemble onto the Boltzmann distribution at ``temperature_K``.

    Sampling-mode contract (prevents accidental double-counting of the Boltzmann factor):
      - ``log_proposal_densities`` supplied (or ``sampling_mode="importance_with_proposal"``):
        computes consistent self-normalized importance weights ``log w_i = -E_i/(k_B T) - log q(x_i)``
        (note: self-normalized IS is consistent with ``O(1/N)`` finite-sample bias).
      - ``sampling_mode="boltzmann_at_temperature"`` or ``proposal_temperature_K`` supplied:
        assumes samples were ALREADY drawn from the Boltzmann distribution at ``T_0 = proposal_temperature_K``
        (defaulting to ``temperature_K``). At ``T == T_0`` weights are strictly uniform ``1/N`` (never
        double-counting ``exp(-E/kT)``!); for ``T != T_0`` applies exact Ferrenberg-Swendsen temperature
        reweighting ``log w_i = -(1/(k_B T) - 1/(k_B T_0)) * E_i``.
      - ``sampling_mode="unweighted_energies"`` (default for discrete state tables / uniform grids):
        applies ``log w_i = -E_i/(k_B T)``. Do NOT use this mode on MD/MCMC frames already sampled at ``T``.

    Note: ``weight_shannon_entropy_nats`` (and ``conformational_entropy_kcal_mol_K = k_B * H(w)``)
    is the discrete sample-weight Shannon entropy bounded by ``ln N``, NOT an absolute thermodynamic
    conformational entropy.
    """
    if temperature_K <= 0.0 or not math.isfinite(temperature_K):
        raise ValueError(f"temperature_K must be > 0 and finite, got {temperature_K}.")
    if proposal_temperature_K is not None and (
        proposal_temperature_K <= 0.0 or not math.isfinite(proposal_temperature_K)
    ):
        raise ValueError(
            f"proposal_temperature_K must be > 0 and finite, got {proposal_temperature_K}."
        )
    if not (0.0 < float(min_ess_fraction) <= 1.0):
        raise ValueError(f"min_ess_fraction must lie in (0, 1], got {min_ess_fraction}.")

    if energies_kcal_mol is None:
        if not poses:
            raise ValueError(
                "Provide either `energies_kcal_mol` or a non-empty sequence of `poses`."
            )
        sfxn = scorefxn if scorefxn is not None else get_fa_scorefxn(device=poses[0].device)
        e_arr = np.array([float(sfxn(p)) for p in poses], dtype=np.float64)
        ids = [str(p.name) if p.name else f"state_{i}" for i, p in enumerate(poses)]
    else:
        e_arr = np.asarray(energies_kcal_mol, dtype=np.float64)
        if e_arr.ndim != 1:
            raise ValueError("energies_kcal_mol must be a 1D sequence of length >= 2.")
        ids = (
            [str(s) for s in state_ids]
            if state_ids is not None
            else [f"state_{i}" for i in range(e_arr.size)]
        )

    n = int(e_arr.size)
    if n < 2:
        raise ValueError(
            f"Boltzmann reweighting requires at least 2 conformational states, got {n}."
        )
    if len(ids) != n:
        raise ValueError(f"state_ids length ({len(ids)}) must match number of states ({n}).")
    if not np.all(np.isfinite(e_arr)):
        raise ValueError("energies_kcal_mol contains non-finite values.")

    kT = KB_KCAL_MOL_K * float(temperature_K)
    if log_proposal_densities is not None:
        eff_mode: Literal[
            "unweighted_energies", "boltzmann_at_temperature", "importance_with_proposal"
        ] = "importance_with_proposal"
        log_q = np.asarray(log_proposal_densities, dtype=np.float64)
        if log_q.shape != (n,) or not np.all(np.isfinite(log_q)):
            raise ValueError(f"log_proposal_densities must be finite of shape ({n},).")
        log_w_raw = -(e_arr / kT) - log_q
    elif sampling_mode == "importance_with_proposal":
        raise ValueError(
            "sampling_mode='importance_with_proposal' requires `log_proposal_densities`."
        )
    elif sampling_mode == "boltzmann_at_temperature" or proposal_temperature_K is not None:
        eff_mode = "boltzmann_at_temperature"
        t0 = (
            float(proposal_temperature_K)
            if proposal_temperature_K is not None
            else float(temperature_K)
        )
        kT0 = KB_KCAL_MOL_K * t0
        log_q = -(e_arr / kT0)
        if abs(t0 - float(temperature_K)) <= 1e-12:
            # Already Boltzmann-distributed at target temperature -> exact uniform weights (NO double counting!)
            log_w_raw = np.zeros(n, dtype=np.float64)
        else:
            log_w_raw = -((1.0 / kT) - (1.0 / kT0)) * e_arr
    elif sampling_mode == "unweighted_energies":
        eff_mode = "unweighted_energies"
        log_q = np.zeros(n, dtype=np.float64)
        log_w_raw = -(e_arr / kT)
    else:
        raise ValueError(f"Unknown sampling_mode {sampling_mode!r}.")

    shift = float(np.max(log_w_raw))
    w_unnorm = np.exp(log_w_raw - shift)
    z_shifted = float(np.sum(w_unnorm))
    w = w_unnorm / z_shifted
    log_z = shift + math.log(z_shifted)

    # Exact statistical-mechanical observables
    free_energy_F = -kT * (log_z - math.log(float(n)))
    mean_e = float(np.sum(w * e_arr))
    var_e = float(np.sum(w * (e_arr - mean_e) ** 2))
    std_e = math.sqrt(max(0.0, var_e))
    # Discrete sample-weight Shannon entropy H(w) = -sum w_i ln w_i (bounded by ln N)
    w_pos = w[w > 0.0]
    h_nats = float(-np.sum(w_pos * np.log(w_pos)))
    entropy = float(KB_KCAL_MOL_K * h_nats)
    heat_cap = var_e / (KB_KCAL_MOL_K * (float(temperature_K) ** 2))

    # Kish Effective Sample Size & collapse detection (also catches total single-state collapse ess ~= 1)
    sum_w2 = float(np.sum(w * w))
    ess = (1.0 / sum_w2) if sum_w2 > 0.0 else 1.0
    ess_frac = ess / float(n)
    max_w = float(np.max(w))
    collapsed = (ess_frac < float(min_ess_fraction)) or (n >= 2 and ess <= 1.01)

    # Reweight any user-supplied observables (RMSD, Rg, dG, ipSAE, etc.)
    reweighted_obs: dict[str, dict[str, float]] = {}
    if observables:
        for name, vals in observables.items():
            v = np.asarray(vals, dtype=np.float64)
            if v.shape != (n,) or not np.all(np.isfinite(v)):
                raise ValueError(f"Observable {name!r} must be finite of length {n}.")
            unw_mean = float(np.mean(v))
            w_mean = float(np.sum(w * v))
            w_std = math.sqrt(max(0.0, float(np.sum(w * (v - w_mean) ** 2))))
            reweighted_obs[str(name)] = {
                "unweighted_mean": round(unw_mean, 5),
                "boltzmann_mean": round(w_mean, 5),
                "boltzmann_std": round(w_std, 5),
                "reweighting_shift": round(w_mean - unw_mean, 5),
            }

    # Lean-4 FeynmanKacSMC.lean & EnsembleBlend.lean certificates
    smc_cert = certify_smc_steering(
        log_weights=[round(float(x), 6) for x in log_w_raw],
        min_relative_ess=round(float(min_ess_fraction), 6),
    )
    div_cert = certify_ensemble_diversity(
        [round(float(x), 5) for x in e_arr],
        weights=[round(float(wi), 6) for wi in w],
    )

    state_rows = tuple(
        BoltzmannStateWeight(
            state_id=ids[i],
            energy_kcal_mol=float(e_arr[i]),
            log_proposal_density=float(log_q[i]),
            log_unnormalized_weight=float(log_w_raw[i]),
            boltzmann_weight=float(w[i]),
        )
        for i in range(n)
    )
    summary = (
        f"Boltzmann reweighting (N={n}, T={temperature_K:.1f} K): F={free_energy_F:.3f} kcal/mol, "
        f"<E>={mean_e:.3f} +/- {std_e:.3f}, Cv={heat_cap:.4f}, "
        f"Kish ESS={ess:.2f}/{n} ({100.0 * ess_frac:.1f}%{' [COLLAPSED]' if collapsed else ''})."
    )
    return BoltzmannEnsembleReport(
        n_states=n,
        temperature_K=float(temperature_K),
        kT_kcal_mol=kT,
        free_energy_F_kcal_mol=free_energy_F,
        mean_energy_kcal_mol=mean_e,
        energy_std_kcal_mol=std_e,
        conformational_entropy_kcal_mol_K=entropy,
        heat_capacity_Cv_kcal_mol_K=heat_cap,
        kish_ess=ess,
        ess_fraction=ess_frac,
        max_weight=max_w,
        weight_collapsed=collapsed,
        states=state_rows,
        reweighted_observables=reweighted_obs,
        smc_ess_certificate=smc_cert,
        diversity_certificate=div_cert,
        summary=summary,
        sampling_mode=eff_mode,
        weight_shannon_entropy_nats=h_nats,
        provenance=capture_provenance(
            input_sha256=hash_payload({"n": n, "T": temperature_K, "F": round(free_energy_F, 5)}),
            parameters={
                "n_states": n,
                "temperature_K": temperature_K,
                "min_ess_fraction": min_ess_fraction,
            },
            device="cpu",
        ),
    )


@dataclass(frozen=True)
class ConformationalEnsembleReport:
    """Multi-frame conformational diversity, Markov mixing, and constraint-adherence report (Gibbs/PBG/MD)."""

    n_frames: int
    n_residues: int
    mean_pairwise_ca_rmsd_A: float
    max_pairwise_ca_rmsd_A: float
    n_clusters: int
    cluster_cutoff_A: float
    empirical_spectral_gap: float
    constrained_region_max_rmsd_A: float | None
    constraints_satisfied: bool | None
    boltzmann_report: BoltzmannEnsembleReport | None
    mixing_certificate: TheoremCertificate
    info_thermo_certificate: TheoremCertificate | None
    summary: str
    cluster_populations: tuple[float, ...] = ()
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_frames": self.n_frames,
            "n_residues": self.n_residues,
            "mean_pairwise_ca_rmsd_A": round(self.mean_pairwise_ca_rmsd_A, 4),
            "max_pairwise_ca_rmsd_A": round(self.max_pairwise_ca_rmsd_A, 4),
            "n_clusters": self.n_clusters,
            "cluster_cutoff_A": self.cluster_cutoff_A,
            "cluster_populations": [round(float(p), 5) for p in self.cluster_populations],
            "empirical_spectral_gap": round(self.empirical_spectral_gap, 5),
            "constrained_region_max_rmsd_A": None
            if self.constrained_region_max_rmsd_A is None
            else round(self.constrained_region_max_rmsd_A, 4),
            "constraints_satisfied": self.constraints_satisfied,
            "boltzmann_report": self.boltzmann_report.to_dict() if self.boltzmann_report else None,
            "mixing_certificate": self.mixing_certificate.to_dict(),
            "info_thermo_certificate": self.info_thermo_certificate.to_dict()
            if self.info_thermo_certificate
            else None,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _kabsch_rmsd_np(p: np.ndarray, q: np.ndarray) -> float:
    pc = p - p.mean(axis=0, keepdims=True)
    qc = q - q.mean(axis=0, keepdims=True)
    u, _, vt = np.linalg.svd(pc.T @ qc)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, float(d if d != 0.0 else 1.0)]) @ u.T
    diff = (pc @ rot.T) - qc
    return float(math.sqrt(max(0.0, float(np.mean(np.sum(diff * diff, axis=-1))))))


def analyze_conformational_ensemble(
    ca_frames: Sequence[Sequence[Sequence[float]]] | Sequence[Pose],
    *,
    energies_kcal_mol: Sequence[float] | None = None,
    log_proposal_densities: Sequence[float] | None = None,
    sampling_mode: SamplingMode = "boltzmann_at_temperature",
    temperature_K: float = 300.0,
    cluster_cutoff_A: float = 2.0,
    constrained_indices_0based: Sequence[int] | None = None,
    max_constraint_rmsd_A: float = 1.0,
    target_tv_eps: float = 0.05,
) -> ConformationalEnsembleReport:
    """Analyze conformational diversity, Markov spectral mixing, and motif constraints across an ensemble.

    Accepts either a sequence of ``Pose`` objects or raw CA coordinate arrays ``[K, L, 3]`` from
    OpenProtein Gibbs, Prefix-Conditioned Boltzmann Generators (``pbg``), Boltz-2, or OpenMM MD.
    """
    if len(ca_frames) < 2:
        raise ValueError(
            f"analyze_conformational_ensemble requires at least 2 frames, got {len(ca_frames)}."
        )

    coords_list: list[np.ndarray] = []
    for f in ca_frames:
        if isinstance(f, Pose):
            arr = f.to_atom_array()
            ca = arr.coord[arr.atom_name == "CA"].astype(np.float64)
        else:
            ca = np.asarray(f, dtype=np.float64)
        if ca.ndim != 2 or ca.shape[1] != 3 or ca.shape[0] < 3:
            raise ValueError("Each frame must provide CA coordinates of shape [L, 3] with L >= 3.")
        coords_list.append(ca)

    n_res = coords_list[0].shape[0]
    if any(c.shape[0] != n_res for c in coords_list):
        raise ValueError("All ensemble frames must share identical CA residue count L.")

    k = len(coords_list)
    rmsd_mat = np.zeros((k, k), dtype=np.float64)
    upper_vals: list[float] = []
    for i in range(k):
        for j in range(i + 1, k):
            d = _kabsch_rmsd_np(coords_list[i], coords_list[j])
            rmsd_mat[i, j] = rmsd_mat[j, i] = d
            upper_vals.append(d)

    mean_rmsd = float(np.mean(upper_vals))
    max_rmsd = float(np.max(upper_vals))

    # Deterministic leader clustering at cluster_cutoff_A
    cluster_centers: list[int] = []
    cluster_ids = np.zeros(k, dtype=int)
    for i in range(k):
        assigned = -1
        for cid, ctr in enumerate(cluster_centers):
            if rmsd_mat[i, ctr] <= float(cluster_cutoff_A):
                assigned = cid
                break
        if assigned < 0:
            assigned = len(cluster_centers)
            cluster_centers.append(i)
        cluster_ids[i] = assigned
    n_clusters = len(cluster_centers)

    # Reversible transition matrix over conformational states (or similarity kernel for i.i.d. frames)
    if n_clusters >= 2:
        counts = np.full((n_clusters, n_clusters), 0.1, dtype=np.float64)
        for i in range(k - 1):
            a, b = int(cluster_ids[i]), int(cluster_ids[i + 1])
            counts[a, b] += 1.0
            counts[b, a] += 1.0
        row_sums = counts.sum(axis=1, keepdims=True)
        t_mat = counts / np.maximum(row_sums, 1e-12)
        pi = row_sums[:, 0] / float(np.sum(row_sums))
        # Symmetrized similarity matrix D^{1/2} T D^{-1/2} for real reversible eigenvalues
        sq = np.sqrt(np.maximum(pi, 1e-12))
        sym = (sq[:, None] * t_mat) / sq[None, :]
        eigs = np.sort(np.linalg.eigvalsh(sym))[::-1]
        lam2 = float(eigs[1]) if eigs.size >= 2 else 0.0
        gap = max(1e-4, min(1.0, 1.0 - max(0.0, lam2)))
        pi_min = max(1e-6, float(np.min(pi)))
    else:
        gap = 1.0
        pi_min = 1.0

    mix_cert = certify_markov_mixing(
        spectral_gap_gamma=round(gap, 5),
        pi_min=round(pi_min, 5),
        target_tv_eps=target_tv_eps,
        observed_steps=k,
    )

    # Optional constraint-conditioned region check (matching Gibbs frozen-motif sampling)
    cons_max: float | None = None
    cons_ok: bool | None = None
    if constrained_indices_0based is not None and len(constrained_indices_0based) >= 3:
        cidx = [int(i) for i in constrained_indices_0based]
        if any(i < 0 or i >= n_res for i in cidx):
            raise ValueError(f"constrained_indices_0based out of bounds for L={n_res}.")
        ref_sub = coords_list[0][cidx]
        sub_rmsds = [_kabsch_rmsd_np(c[cidx], ref_sub) for c in coords_list[1:]]
        cons_max = float(max(sub_rmsds)) if sub_rmsds else 0.0
        cons_ok = cons_max <= float(max_constraint_rmsd_A)

    boltz_rep: BoltzmannEnsembleReport | None = None
    info_cert: TheoremCertificate | None = None
    if energies_kcal_mol is not None:
        eff_sampling_mode: SamplingMode = (
            "importance_with_proposal"
            if (log_proposal_densities is not None and sampling_mode == "boltzmann_at_temperature")
            else sampling_mode
        )
        boltz_rep = reweight_boltzmann_ensemble(
            energies_kcal_mol,
            log_proposal_densities=log_proposal_densities,
            sampling_mode=eff_sampling_mode,
            temperature_K=temperature_K,
        )
        # Estimate conformational feedback mutual information from entropy drop vs uniform
        mi_nats = max(
            0.0, math.log(float(k)) - boltz_rep.conformational_entropy_kcal_mol_K / KB_KCAL_MOL_K
        )
        info_cert = certify_info_thermo(
            delta_f_kcal_mol=round(boltz_rep.free_energy_F_kcal_mol, 5),
            temperature_K=temperature_K,
            mutual_info_nats=round(mi_nats, 5),
        )

    summary = (
        f"Conformational ensemble (K={k} frames, L={n_res} aa): mean/max CA RMSD={mean_rmsd:.2f}/{max_rmsd:.2f} A, "
        f"{n_clusters} cluster(s) at {cluster_cutoff_A:.1f} A, spectral_gap={gap:.3f} ({mix_cert.verdict})"
        + (
            f", constrained_max_RMSD={cons_max:.3f} A ({'OK' if cons_ok else 'VIOLATED'})."
            if cons_max is not None
            else "."
        )
    )
    cluster_pops = tuple(
        float(c) / float(k) for c in (np.bincount(cluster_ids, minlength=n_clusters).tolist())
    )
    return ConformationalEnsembleReport(
        n_frames=k,
        n_residues=n_res,
        mean_pairwise_ca_rmsd_A=mean_rmsd,
        max_pairwise_ca_rmsd_A=max_rmsd,
        n_clusters=n_clusters,
        cluster_cutoff_A=float(cluster_cutoff_A),
        empirical_spectral_gap=gap,
        constrained_region_max_rmsd_A=cons_max,
        constraints_satisfied=cons_ok,
        boltzmann_report=boltz_rep,
        mixing_certificate=mix_cert,
        info_thermo_certificate=info_cert,
        summary=summary,
        cluster_populations=cluster_pops,
        provenance=capture_provenance(
            input_sha256=hash_payload({"k": k, "L": n_res, "mean_rmsd": round(mean_rmsd, 4)}),
            parameters={
                "n_frames": k,
                "cluster_cutoff_A": cluster_cutoff_A,
                "temperature_K": temperature_K,
            },
            device="cpu",
        ),
    )
