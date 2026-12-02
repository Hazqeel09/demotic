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

import numpy as np

from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.scoring.score_function import ScoreFunction, get_fa_scorefxn
from demotic.theorems import (
    TheoremCertificate,
    certify_ensemble_diversity,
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
    conformational_entropy_kcal_mol_K: float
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
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_states": self.n_states,
            "temperature_K": self.temperature_K,
            "kT_kcal_mol": round(self.kT_kcal_mol, 6),
            "free_energy_F_kcal_mol": round(self.free_energy_F_kcal_mol, 5),
            "mean_energy_kcal_mol": round(self.mean_energy_kcal_mol, 5),
            "energy_std_kcal_mol": round(self.energy_std_kcal_mol, 5),
            "conformational_entropy_kcal_mol_K": round(self.conformational_entropy_kcal_mol_K, 6),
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


def reweight_boltzmann_ensemble(
    energies_kcal_mol: Sequence[float] | None = None,
    *,
    poses: Sequence[Pose] | None = None,
    state_ids: Sequence[str] | None = None,
    log_proposal_densities: Sequence[float] | None = None,
    observables: Mapping[str, Sequence[float]] | None = None,
    temperature_K: float = 300.0,
    min_ess_fraction: float = 0.10,
    scorefxn: ScoreFunction | None = None,
) -> BoltzmannEnsembleReport:
    """Importance-reweight a conformational ensemble (Gibbs/PBG/Boltz/MD) onto the Boltzmann distribution.

    Accepts either pre-computed target energies ``energies_kcal_mol`` (e.g. from OpenMM GBn2, HyFF/MLIP,
    or beta2016) or a sequence of ``Pose`` objects (scored via ``scorefxn`` / ``beta2016``).
    When ``log_proposal_densities`` (``log q(x_i)`` from a Boltzmann Generator / flow model) is provided,
    computes exact unbiased importance weights ``log w_i = -E_i/(k_B T) - log q(x_i)``.
    """
    if temperature_K <= 0.0 or not math.isfinite(temperature_K):
        raise ValueError(f"temperature_K must be > 0 and finite, got {temperature_K}.")
    if not (0.0 < float(min_ess_fraction) <= 1.0):
        raise ValueError(f"min_ess_fraction must lie in (0, 1], got {min_ess_fraction}.")

    if energies_kcal_mol is None:
        if not poses:
            raise ValueError("Provide either `energies_kcal_mol` or a non-empty sequence of `poses`.")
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
        raise ValueError(f"Boltzmann reweighting requires at least 2 conformational states, got {n}.")
    if len(ids) != n:
        raise ValueError(f"state_ids length ({len(ids)}) must match number of states ({n}).")
    if not np.all(np.isfinite(e_arr)):
        raise ValueError("energies_kcal_mol contains non-finite values.")

    if log_proposal_densities is None:
        log_q = np.zeros(n, dtype=np.float64)
    else:
        log_q = np.asarray(log_proposal_densities, dtype=np.float64)
        if log_q.shape != (n,) or not np.all(np.isfinite(log_q)):
            raise ValueError(f"log_proposal_densities must be finite of shape ({n},).")

    kT = KB_KCAL_MOL_K * float(temperature_K)
    log_w_raw = -(e_arr / kT) - log_q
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
    # Conformational Shannon entropy S = -k_B sum w_i ln w_i
    w_pos = w[w > 0.0]
    entropy = float(-KB_KCAL_MOL_K * np.sum(w_pos * np.log(w_pos)))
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
        provenance=capture_provenance(
            input_sha256=hash_payload({"n": n, "T": temperature_K, "F": round(free_energy_F, 5)}),
            parameters={"n_states": n, "temperature_K": temperature_K, "min_ess_fraction": min_ess_fraction},
        ),
    )
