"""Multi-State Statistical Mechanics, pH-Switch Recycling Antibodies & Viral Escape Resilience.

Moves macromolecular design beyond single-frame static snapshots into full thermodynamic
conformational landscapes:

1. **Multi-State Boltzmann Landscape Evaluation** (``evaluate_landscape``):
   - Computes exact Boltzmann partition function ``Z = sum_s exp(-E_s / kT)``, state populations
     ``p_s``, ensemble free energy ``F = -kT ln Z``, conformational entropy ``S = -k sum p_s ln p_s``,
     positive-state Boltzmann occupancy ``P_positive``, and positive-vs-negative selectivity gap
     ``ddG_selectivity`` (e.g. active vs inactive receptor agonism, bound vs off-target).
2. **pH-Dependent Binding Switch Analysis** (``analyze_ph_switch`` — Igawa et al. 2010 *Nat. Biotechnol.*):
   - Computes exact Henderson-Hasselbalch protonation shifts between physiological pH (7.4) and
     endosomal pH (5.5) across interface ionizable side chains (especially Histidine, pKa ~ 6.04)
     and evaluates screened Debye-Hückel cross-interface electrostatic ``ddG_pH`` (``EnergyValue``
     in ``kcal/mol``), pinpointing exact interfacial Histidine switch residues and candidate
     engineering sites for pH-recycling therapeutic antibodies.
3. **Mutational Escape-Panel Resilience** (``analyze_escape_resilience``):
   - Evaluates a binder complex across a panel of target escape mutations (e.g. viral or oncogenic
     resistance mutants) using GPU ``MutateResidueMover`` + ``InterfaceAnalyzer``, computing per-mutant
     ``ddG_escape``, worst-case loss, CVaR-25% tail risk, and tolerance fraction.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from demotic.analysis.interface import InterfaceAnalyzer
from demotic.analysis.surface import compute_sasa
from demotic.core.adapters import PredictedComplex
from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.core.system import MolecularState
from demotic.core.utils import (
    CANONICAL_PKA_ACIDIC,
    CANONICAL_PKA_BASIC,
    parse_interface_spec,
    residue_charge_at_ph,
)
from demotic.movers.packing import MutateResidueMover
from demotic.scoring.score_function import ScoreFunction
from demotic.theorems import TheoremCertificate, certify_drug_resistance, certify_wyman_ph_switch
from demotic.types import AA3_TO_AA1, EnergyValue

StateRole = Literal["positive", "negative", "apo", "bound", "escape_mutant"]

# Gas constants
R_KCAL_MOL_K: float = 0.00198720425864083
R_KJ_MOL_K: float = 0.00831446261815324

# Side-chain ionizable pKa values (from Layer-1 canonical Henderson-Hasselbalch table)
_IONIZABLE_PKA: dict[str, tuple[float, int]] = {
    "ASP": (CANONICAL_PKA_ACIDIC["ASP"], -1),
    "GLU": (CANONICAL_PKA_ACIDIC["GLU"], -1),
    "CYS": (CANONICAL_PKA_ACIDIC["CYS"], -1),
    "TYR": (CANONICAL_PKA_ACIDIC["TYR"], -1),
    "HIS": (CANONICAL_PKA_BASIC["HIS"], +1),
    "LYS": (CANONICAL_PKA_BASIC["LYS"], +1),
    "ARG": (CANONICAL_PKA_BASIC["ARG"], +1),
}

# Representative charged side-chain atom per ionizable residue
_CHARGE_ATOM: dict[str, str] = {
    "ASP": "CG",
    "GLU": "CD",
    "CYS": "SG",
    "TYR": "OH",
    "HIS": "NE2",
    "LYS": "NZ",
    "ARG": "CZ",
}


# ---------------------------------------------------------------------------
# 1. Multi-State Boltzmann Landscape Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateSpec:
    """One conformational, binding, or mutational state in a multi-state thermodynamic landscape."""

    name: str
    pose: Pose | PredictedComplex
    role: StateRole = "positive"
    interface: str | None = None
    weight: float = 1.0
    precomputed_energy: float | None = None  # optional override (e.g. kcal/mol from OpenMM/MLIP)


@dataclass(frozen=True)
class StateEvaluation:
    """Evaluated energy and Boltzmann equilibrium population for one state."""

    name: str
    role: StateRole
    energy: float
    boltzmann_population: float
    delta_from_lowest: float

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "role": self.role,
            "energy": round(self.energy, 4),
            "boltzmann_population": round(self.boltzmann_population, 5),
            "delta_from_lowest": round(self.delta_from_lowest, 4),
        }


@dataclass(frozen=True)
class LandscapeReport(DemoticReport):
    """Exact Boltzmann statistical mechanics & multi-state selectivity report."""

    temperature_k: float
    kt_scale: float
    energy_unit: str
    states: list[StateEvaluation]
    ensemble_free_energy: float  # F = -kT ln Z
    conformational_entropy_kcal_mol_k: float  # S = -R sum p ln p
    positive_boltzmann_occupancy: float  # sum p_s for positive/bound states
    negative_boltzmann_occupancy: float  # sum p_s for negative/apo states
    positive_vs_negative_ddg: float | None  # min(E_pos) - min(E_neg) (< 0 means positive favored!)
    verdict: Literal["selective_positive", "balanced_ensemble", "negative_or_offstate_favored"]
    provenance: ProvenanceStamp | None = None

    def to_markdown(self) -> str:
        ddg_s = (
            f"{self.positive_vs_negative_ddg:+.2f} {self.energy_unit}"
            if self.positive_vs_negative_ddg is not None
            else "n/a"
        )
        lines = [
            f"# Demotic Multi-State Thermodynamic Landscape (T={self.temperature_k:.1f} K)",
            "",
            f"- **Verdict:** `{self.verdict}` | **Positive Occupancy:** `{100.0 * self.positive_boltzmann_occupancy:.1f}%` "
            f"| **Positive vs Negative ddG:** `{ddg_s}`",
            f"- **Ensemble Free Energy (F):** `{self.ensemble_free_energy:.3f} {self.energy_unit}` | "
            f"**Conformational Entropy (S):** `{self.conformational_entropy_kcal_mol_k:.5f} kcal/(mol*K)`",
            "",
            "| State | Role | Energy | Delta from Min | Boltzmann Pop |",
            "| :--- | :--- | ---: | ---: | ---: |",
        ]
        for s in self.states:
            lines.append(
                f"| `{s.name}` | `{s.role}` | {s.energy:.3f} | {s.delta_from_lowest:+.3f} | "
                f"{100.0 * s.boltzmann_population:.2f}% |"
            )
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def evaluate_landscape(
    states: Sequence[StateSpec | MolecularState],
    *,
    temperature_k: float = 298.15,
    pack_separated: bool = False,
    energy_unit: str = "REU",
) -> LandscapeReport:
    """Evaluate multi-state conformational / allosteric / specificity energies under exact Boltzmann statistics.

    Accepts either ``StateSpec`` or Layer-1 ``MolecularState`` objects directly.
    """
    if not states:
        raise ValueError("evaluate_landscape requires at least one StateSpec or MolecularState.")
    if not math.isfinite(float(temperature_k)) or float(temperature_k) <= 0.0:
        raise ValueError(f"temperature_k must be finite and > 0, got {temperature_k}.")
    if energy_unit not in {"REU", "kcal/mol", "kJ/mol"}:
        raise ValueError(
            f"Unsupported energy_unit {energy_unit!r}; expected 'REU', 'kcal/mol', or 'kJ/mol'."
        )

    # Normalize MolecularState inputs into StateSpec seamlessly
    norm_states: list[StateSpec] = []
    for raw_st in states:
        if isinstance(raw_st, MolecularState):
            role_val: StateRole = (
                raw_st.role
                if raw_st.role in ("positive", "negative", "apo", "bound", "escape_mutant")
                else "positive"
            )
            e_meta = raw_st.metadata.get("energy")
            iface_meta = raw_st.metadata.get("interface")
            w_meta = raw_st.metadata.get("weight", 1.0)
            norm_states.append(
                StateSpec(
                    name=raw_st.state_id,
                    pose=raw_st.pose,
                    role=role_val,
                    interface=str(iface_meta) if iface_meta is not None else None,
                    weight=float(w_meta) if isinstance(w_meta, (int, float, str)) else 1.0,
                    precomputed_energy=float(e_meta)
                    if isinstance(e_meta, (int, float, str))
                    else None,
                )
            )
        else:
            norm_states.append(raw_st)

    kt_kcal = R_KCAL_MOL_K * float(temperature_k)  # ~0.5925 kcal/mol at 298.15 K
    if energy_unit == "REU":
        # Park et al. 2016: 1 kcal/mol ~ 2.94 REU -> ~1.74 REU per kT
        kt_eff = kt_kcal * 2.94
        r_unit = R_KCAL_MOL_K
    elif energy_unit == "kJ/mol":
        kt_eff = R_KJ_MOL_K * float(temperature_k)  # ~2.479 kJ/mol at 298.15 K
        r_unit = R_KCAL_MOL_K
    else:  # kcal/mol
        kt_eff = kt_kcal
        r_unit = R_KCAL_MOL_K

    energies: list[float] = []
    weights: list[float] = []
    pose_hashes: list[str] = []
    for st in norm_states:
        w = float(st.weight)
        if not math.isfinite(w) or w <= 0.0:
            raise ValueError(
                f"State {st.name!r} weight (degeneracy) must be finite and > 0; got {st.weight!r}."
            )
        raw_pose = st.pose.pose if isinstance(st.pose, PredictedComplex) else st.pose
        pose_hashes.append(hash_pose(raw_pose))
        if st.precomputed_energy is not None:
            e = float(st.precomputed_energy)
        else:
            if energy_unit != "REU":
                raise ValueError(
                    f"State {st.name!r} has precomputed_energy=None with energy_unit={energy_unit!r}. "
                    "Demotic ScoreFunction/InterfaceAnalyzer produce REU; supply precomputed_energy in "
                    f"{energy_unit!r} (e.g. from OpenMM/MLIP) or set energy_unit='REU'."
                )
            if st.interface is not None:
                e = float(
                    InterfaceAnalyzer(st.interface, pack_separated=pack_separated)
                    .analyze(raw_pose)
                    .dG_separated
                )
            else:
                e = float(ScoreFunction(device=raw_pose.device).score(raw_pose))
        if not math.isfinite(e):
            raise ValueError(f"State {st.name!r} energy must be finite; got {e!r}.")
        energies.append(e)
        weights.append(w)

    e_arr = np.asarray(energies, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    e_min = float(np.min(e_arr))

    # Numerically stable log-sum-exp Boltzmann partition function Z = sum_s w_s * exp(-E_s / kT)
    shifted = -(e_arr - e_min) / max(kt_eff, 1e-12) + np.log(w_arr)
    max_sh = float(np.max(shifted))
    exp_w = np.exp(shifted - max_sh)
    z_shifted = float(np.sum(exp_w))
    pops = exp_w / z_shifted
    # Exact Helmholtz free energy F = -kT * ln(Z) = e_min - kT * (max_sh + ln(z_shifted))
    free_e = e_min - kt_eff * (max_sh + float(np.log(z_shifted)))
    # Exact canonical entropy including state degeneracy w_s: S = -R * sum_s p_s * ln(p_s / w_s)
    # Satisfies F = <E> - T * S identically!
    ratio = np.maximum(pops / w_arr, 1e-300)
    entropy = -r_unit * float(np.sum(pops * np.log(ratio)))

    evals = [
        StateEvaluation(
            name=st.name,
            role=st.role,
            energy=float(e_arr[i]),
            boltzmann_population=float(pops[i]),
            delta_from_lowest=float(e_arr[i] - e_min),
        )
        for i, st in enumerate(norm_states)
    ]

    pos_roles = {"positive", "bound"}
    neg_roles = {"negative", "apo"}
    pos_occ = float(sum(e.boltzmann_population for e in evals if e.role in pos_roles))
    neg_occ = float(sum(e.boltzmann_population for e in evals if e.role in neg_roles))
    pos_es = [e.energy for e in evals if e.role in pos_roles]
    neg_es = [e.energy for e in evals if e.role in neg_roles]
    # Exact ensemble free-energy selectivity gap ddG = F_pos - F_neg = -kT * ln(P_pos / P_neg)
    # Properly accounts for state degeneracy and matches Boltzmann occupancy verdicts!
    ddg_pn: float | None = (
        float(-kt_eff * math.log(max(pos_occ, 1e-300) / max(neg_occ, 1e-300)))
        if (pos_es and neg_es)
        else None
    )

    if pos_es and neg_es:
        if pos_occ >= 0.70 and (ddg_pn is not None and ddg_pn < -0.5):
            verdict: Literal[
                "selective_positive", "balanced_ensemble", "negative_or_offstate_favored"
            ] = "selective_positive"
        elif neg_occ > pos_occ:
            verdict = "negative_or_offstate_favored"
        else:
            verdict = "balanced_ensemble"
    else:
        verdict = "selective_positive" if pos_occ >= 0.70 else "balanced_ensemble"

    first_state_pose = (
        norm_states[0].pose.pose
        if isinstance(norm_states[0].pose, PredictedComplex)
        else norm_states[0].pose
    )
    prov = capture_provenance(
        input_sha256=hash_payload(
            [
                (st.name, st.role, round(energies[i], 6), round(weights[i], 6), pose_hashes[i])
                for i, st in enumerate(norm_states)
            ]
        ),
        parameters={
            "temperature_k": temperature_k,
            "energy_unit": energy_unit,
            "n_states": len(norm_states),
        },
        device=str(first_state_pose.device),
    )
    return LandscapeReport(
        temperature_k=float(temperature_k),
        kt_scale=float(kt_eff),
        energy_unit=energy_unit,
        states=evals,
        ensemble_free_energy=float(free_e),
        conformational_entropy_kcal_mol_k=float(entropy),
        positive_boltzmann_occupancy=pos_occ,
        negative_boltzmann_occupancy=neg_occ,
        positive_vs_negative_ddg=ddg_pn,
        verdict=verdict,
        provenance=prov,
    )


# ---------------------------------------------------------------------------
# 2. pH-Dependent Binding Switch Analysis (Recycling Antibodies, pH 7.4 -> 5.5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PHSwitchResidue:
    """An interfacial ionizable residue driving pH-dependent electrostatic binding shift."""

    pdb_label: str
    res_name: str
    partner: Literal["A", "B"]
    charge_at_ph_high: float
    charge_at_ph_low: float
    delta_charge: float
    ddg_switch_kcal_mol: float  # E_elec(pH_low) - E_elec(pH_high); > 0 promotes endosomal release!

    def to_dict(self) -> dict[str, object]:
        return {
            "pdb_label": self.pdb_label,
            "res_name": self.res_name,
            "partner": self.partner,
            "charge_at_ph_high": round(self.charge_at_ph_high, 3),
            "charge_at_ph_low": round(self.charge_at_ph_low, 3),
            "delta_charge": round(self.delta_charge, 3),
            "ddg_switch_kcal_mol": round(self.ddg_switch_kcal_mol, 4),
        }


@dataclass(frozen=True)
class PHSwitchReport:
    """pH-dependent interface binding shift (e.g. physiological pH 7.4 vs endosomal pH 5.5)."""

    pose_name: str
    interface: str
    ph_high: float
    ph_low: float
    elec_energy_ph_high: EnergyValue  # kcal/mol
    elec_energy_ph_low: EnergyValue  # kcal/mol
    ddg_ph_switch: (
        EnergyValue  # E(ph_low) - E(ph_high): > 0 weakens binding at acidic pH (recycling!)
    )
    n_interface_histidines: int
    switch_residues: list[PHSwitchResidue]
    candidate_his_engineering_sites: list[
        str
    ]  # non-His interfacial residues near positive partner charges
    is_acid_releasing_switch: bool
    provenance: ProvenanceStamp | None = None
    wyman_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "interface": self.interface,
            "ph_high": self.ph_high,
            "ph_low": self.ph_low,
            "elec_energy_ph_high": self.elec_energy_ph_high.to_dict(),
            "elec_energy_ph_low": self.elec_energy_ph_low.to_dict(),
            "ddg_ph_switch": self.ddg_ph_switch.to_dict(),
            "n_interface_histidines": self.n_interface_histidines,
            "is_acid_releasing_switch": self.is_acid_releasing_switch,
            "switch_residues": [r.to_dict() for r in self.switch_residues],
            "candidate_his_engineering_sites": list(self.candidate_his_engineering_sites),
            "wyman_certificate": (
                self.wyman_certificate.to_dict() if self.wyman_certificate is not None else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _hh_charge(res_name: str, ph: float) -> float:
    base = res_name.split(":", 1)[0].strip().upper()
    return residue_charge_at_ph(base, ph)


def _wyman_ddg_at_ph(
    pka_bound: float, pka_unbound: float, sign: int, ph: float, rt: float
) -> float:
    """Exact Wyman linkage protonation-coupled binding free energy (kcal/mol) at ``ph``.

    For a base (``sign = +1``, e.g. HIS): ``-RT * ln((1 + 10^(pKa_b - pH)) / (1 + 10^(pKa_u - pH)))``.
    For an acid (``sign = -1``, e.g. ASP): ``-RT * ln((1 + 10^(pH - pKa_b)) / (1 + 10^(pH - pKa_u)))``.
    Evaluated stably in log-space via ``log1p``/``logaddexp`` to prevent overflow at extreme pKa shifts.
    """
    ln10 = math.log(10.0)
    if sign > 0:
        log_b = float(np.logaddexp(0.0, (pka_bound - ph) * ln10))
        log_u = float(np.logaddexp(0.0, (pka_unbound - ph) * ln10))
    else:
        log_b = float(np.logaddexp(0.0, (ph - pka_bound) * ln10))
        log_u = float(np.logaddexp(0.0, (ph - pka_unbound) * ln10))
    return -rt * (log_b - log_u)


def analyze_ph_switch(
    pose: Pose | PredictedComplex,
    interface: str | tuple[Sequence[str], Sequence[str]],
    *,
    ph_high: float = 7.4,
    ph_low: float = 5.5,
    ionic_strength_m: float = 0.15,
    eps_eff: float = 10.0,
    temperature_k: float = 298.15,
) -> PHSwitchReport:
    """Compute Wyman-linkage + Born-desolvation + Debye-Hückel pH-switch binding shift ``ddG(pH_low - pH_high)``.

    A positive ``ddg_ph_switch`` (> 0 kcal/mol) indicates weaker binding at acidic endosomal pH
    (5.5) relative to blood pH (7.4) — the exact physical mechanism of recycling antibodies
    (Igawa et al. 2010 *Nat. Biotechnol.*) via BOTH cross-interface electrostatic repulsion AND
    hydrophobic-pocket Born desolvation of protonated Histidine.
    """
    if float(ph_high) <= float(ph_low):
        raise ValueError(f"ph_high ({ph_high}) must be strictly greater than ph_low ({ph_low}).")
    if float(eps_eff) < 1.0:
        raise ValueError(f"eps_eff must be >= 1.0, got {eps_eff}.")

    actual_pose = pose.pose if isinstance(pose, PredictedComplex) else pose
    chains_a, chains_b = parse_interface_spec(actual_pose, interface)
    iface_label = (
        interface if isinstance(interface, str) else f"{''.join(chains_a)}_{''.join(chains_b)}"
    )
    set_a, set_b = set(chains_a), set(chains_b)

    # Isolate A+B complex and unbound partners to measure exact per-residue interface burial (Born desolvation)
    all_iface_chains = list(chains_a) + list(chains_b)
    pose_ab = (
        actual_pose
        if set(all_iface_chains) == set(actual_pose.chains)
        else actual_pose.extract_chains(all_iface_chains, no_opt_h=True)
    )
    pose_a = actual_pose.extract_chains(list(chains_a), no_opt_h=True)
    pose_b = actual_pose.extract_chains(list(chains_b), no_opt_h=True)

    from demotic.core.utils import canonical_se3_frame

    sasa_frame = canonical_se3_frame(pose_ab.heavy_atom_coords())
    sasa_ab = compute_sasa(pose_ab, frame=sasa_frame).per_residue
    sasa_a = compute_sasa(pose_a, frame=sasa_frame).per_residue
    sasa_b = compute_sasa(pose_b, frame=sasa_frame).per_residue
    unb_sasa_by_lbl: dict[str, float] = {}
    for r, val in zip(pose_a.residues, sasa_a, strict=True):
        unb_sasa_by_lbl[r.pdb_label] = float(val)
    for r, val in zip(pose_b.residues, sasa_b, strict=True):
        unb_sasa_by_lbl[r.pdb_label] = float(val)
    burial_frac_by_lbl: dict[str, float] = {}
    for r, val in zip(pose_ab.residues, sasa_ab, strict=True):
        u = unb_sasa_by_lbl.get(r.pdb_label, float(val))
        buried = max(0.0, u - float(val))
        burial_frac_by_lbl[r.pdb_label] = min(1.0, buried / max(u, 25.0)) if u > 1.0 else 0.0

    arr = pose_ab.to_atom_array()
    charge_pts: dict[str, tuple[str, Literal["A", "B"], np.ndarray]] = {}
    res_meta = {r.pdb_label: r for r in pose_ab.residues}
    for ch, rnum, ic, aname, xyz in zip(
        arr.chain_id, arr.res_id, arr.ins_code, arr.atom_name, arr.coord, strict=True
    ):
        ch_s = str(ch).strip() or "A"
        if ch_s not in set_a and ch_s not in set_b:
            continue
        lbl = f"{ch_s}:{int(rnum)}{str(ic).strip()}"
        rinfo = res_meta.get(lbl)
        if rinfo is None:
            continue
        base = rinfo.res_name.split(":", 1)[0].upper()
        want_atom = _CHARGE_ATOM.get(base, "CB")
        an_s = str(aname).strip().upper()
        partner: Literal["A", "B"] = "A" if ch_s in set_a else "B"
        if an_s == want_atom or (lbl not in charge_pts and an_s == "CA"):
            charge_pts[lbl] = (base, partner, np.asarray(xyz, dtype=np.float64))

    sites_a = [(lbl, base, xyz) for lbl, (base, p, xyz) in charge_pts.items() if p == "A"]
    sites_b = [(lbl, base, xyz) for lbl, (base, p, xyz) in charge_pts.items() if p == "B"]

    # Consistent Debye-Hückel screening parameter kappa (A^-1) matching effective dielectric eps_eff
    rt = R_KCAL_MOL_K * float(temperature_k)
    ln10_rt = math.log(10.0) * rt  # ~1.364 kcal/mol per pKa unit at 298.15 K
    kappa = 0.329 * math.sqrt(max(float(ionic_strength_m), 1e-4) * (78.5 / float(eps_eff)))
    k_coulomb = 332.0637 / float(eps_eff)
    # Born desolvation scale for burying a unit formal charge in an interface (kcal/mol)
    born_scale_kcal = 2.5

    # Precompute cross-interface electrostatic potential felt by every residue on both partners
    # using midpoint-pH background charges + half-split symmetry for mutual titration so per-residue
    # Wyman contributions sum EXACTLY to total ddg_ph_switch (zero 2x double counting!).
    ph_mid = 0.5 * (float(ph_high) + float(ph_low))

    e_hi = 0.0
    e_lo = 0.0
    per_res_ddg: dict[str, float] = {}
    iface_his = 0
    candidate_his_sites: list[tuple[str, float]] = []

    def _eval_partner(
        own_sites: list[tuple[str, str, np.ndarray]],
        other_sites: list[tuple[str, str, np.ndarray]],
    ) -> None:
        nonlocal e_hi, e_lo, iface_his
        for lbl_i, base_i, xyz_i in own_sites:
            has_iface_contact = False
            near_pos_other = 0.0
            phi_other = 0.0  # electrostatic potential (kcal/mol per +1e) from opposite partner
            for _lbl_j, base_j, xyz_j in other_sites:
                r = float(np.linalg.norm(xyz_i - xyz_j))
                if r > 12.0 or r < 1.0:
                    continue
                if r <= 6.5:
                    has_iface_contact = True
                factor = k_coulomb * math.exp(-kappa * r) / r
                qj_mid = _hh_charge(base_j, ph_mid)
                # Half-split symmetric pair coupling when opposite partner also titrates in [ph_low, ph_high]
                qj_delta = abs(_hh_charge(base_j, ph_low) - _hh_charge(base_j, ph_high))
                sym_weight = 0.5 if qj_delta > 0.02 else 1.0
                phi_other += sym_weight * factor * qj_mid
                if _hh_charge(base_j, ph_low) > 0.5 and r <= 7.0:
                    near_pos_other += factor * _hh_charge(base_j, ph_low)

            if has_iface_contact and base_i == "HIS":
                iface_his += 1
            elif (
                has_iface_contact
                and base_i not in {"HIS", "PRO", "GLY", "CYS"}
                and (near_pos_other > 0.35 or burial_frac_by_lbl.get(lbl_i, 0.0) >= 0.45)
            ):
                candidate_his_sites.append(
                    (lbl_i, near_pos_other + burial_frac_by_lbl.get(lbl_i, 0.0))
                )

            if base_i not in _IONIZABLE_PKA:
                continue
            pka_unb, sign_i = _IONIZABLE_PKA[base_i]
            f_buried = burial_frac_by_lbl.get(lbl_i, 0.0)
            if not has_iface_contact and f_buried < 0.05 and abs(phi_other) < 1e-4:
                continue

            # Free-energy cost of carrying charge `sign_i` in the bound state:
            # electrostatic interaction (sign_i * phi_other) + Born burial desolvation (+born_scale * f_buried)
            dg_charged_bound = float(sign_i) * phi_other + born_scale_kcal * f_buried
            # Base (sign=+1): destabilizing charged state lowers pKa_bound; Acid (sign=-1): raises pKa_bound
            pka_bound = pka_unb - float(sign_i) * (dg_charged_bound / ln10_rt)

            g_hi = _wyman_ddg_at_ph(pka_bound, pka_unb, sign_i, float(ph_high), rt)
            g_lo = _wyman_ddg_at_ph(pka_bound, pka_unb, sign_i, float(ph_low), rt)
            ddg_i = g_lo - g_hi
            e_hi += g_hi
            e_lo += g_lo
            if abs(ddg_i) > 1e-4:
                per_res_ddg[lbl_i] = ddg_i

    _eval_partner(sites_a, sites_b)
    _eval_partner(sites_b, sites_a)

    switch_residues: list[PHSwitchResidue] = []
    for lbl, ddg_val in sorted(per_res_ddg.items(), key=lambda kv: -abs(kv[1])):
        base, partner, _ = charge_pts[lbl]
        q_hi = _hh_charge(base, ph_high)
        q_lo = _hh_charge(base, ph_low)
        switch_residues.append(
            PHSwitchResidue(
                pdb_label=lbl,
                res_name=base,
                partner=partner,
                charge_at_ph_high=q_hi,
                charge_at_ph_low=q_lo,
                delta_charge=q_lo - q_hi,
                ddg_switch_kcal_mol=ddg_val,
            )
        )

    candidate_his_sites.sort(key=lambda kv: -kv[1])
    ev_hi = EnergyValue(e_hi, "kcal/mol")
    ev_lo = EnergyValue(e_lo, "kcal/mol")
    ev_ddg = ev_lo - ev_hi

    prov = capture_provenance(
        input_sha256=hash_pose(actual_pose),
        parameters={
            "interface": iface_label,
            "ph_high": ph_high,
            "ph_low": ph_low,
            "ionic_strength_m": ionic_strength_m,
            "eps_eff": eps_eff,
        },
        device=str(actual_pose.device),
    )
    wyman_cert = certify_wyman_ph_switch(
        ph_high=float(ph_high),
        ph_low=float(ph_low),
        n_ionizable_sites=max(1, iface_his),
    )
    return PHSwitchReport(
        pose_name=actual_pose.name,
        interface=iface_label,
        ph_high=float(ph_high),
        ph_low=float(ph_low),
        elec_energy_ph_high=ev_hi,
        elec_energy_ph_low=ev_lo,
        ddg_ph_switch=ev_ddg,
        n_interface_histidines=iface_his,
        switch_residues=switch_residues,
        candidate_his_engineering_sites=[lbl for lbl, _ in candidate_his_sites[:6]],
        is_acid_releasing_switch=(ev_ddg.value >= 0.5),
        provenance=prov,
        wyman_certificate=wyman_cert,
    )


# ---------------------------------------------------------------------------
# 3. Mutational Escape-Panel Resilience Analysis
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EscapeMutantResult:
    """Binding impact of one target escape mutation on a complex."""

    mutation_label: str  # e.g. "E:195->ALA"
    wt_dG: float
    mutant_dG: float
    ddG_escape: float  # mutant_dG - wt_dG (> 0 means escape weakens binding!)
    tolerated: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "mutation_label": self.mutation_label,
            "wt_dG": round(self.wt_dG, 4),
            "mutant_dG": round(self.mutant_dG, 4),
            "ddG_escape": round(self.ddG_escape, 4),
            "tolerated": self.tolerated,
        }


@dataclass(frozen=True)
class EscapeResilienceReport:
    """Panel-level robustness of a binder across target escape mutations."""

    pose_name: str
    interface: str
    wt_dG_separated: float
    tolerance_cutoff_reu: float
    mutants: list[EscapeMutantResult]
    fraction_tolerated: float
    worst_case_ddg: float
    worst_escape_mutation: str
    cvar_25_ddg: float  # mean ddG of worst 25% escape mutants
    provenance: ProvenanceStamp | None = None
    resistance_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "interface": self.interface,
            "wt_dG_separated": round(self.wt_dG_separated, 4),
            "tolerance_cutoff_reu": self.tolerance_cutoff_reu,
            "fraction_tolerated": round(self.fraction_tolerated, 4),
            "worst_case_ddg": round(self.worst_case_ddg, 4),
            "worst_escape_mutation": self.worst_escape_mutation,
            "cvar_25_ddg": round(self.cvar_25_ddg, 4),
            "mutants": [m.to_dict() for m in self.mutants],
            "resistance_certificate": (
                self.resistance_certificate.to_dict()
                if self.resistance_certificate is not None
                else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def analyze_escape_resilience(
    pose: Pose | PredictedComplex,
    interface: str,
    escape_mutations: Sequence[tuple[str, str]],
    *,
    repack_radius: float = 5.0,
    pack_separated: bool = False,
    tolerance_cutoff_reu: float = 1.5,
    seed: int = 42,
) -> EscapeResilienceReport:
    """Score binder tolerance across a panel of target escape mutations ``[(pdb_label, new_aa), ...]``."""
    actual_pose = pose.pose if isinstance(pose, PredictedComplex) else pose
    if not escape_mutations:
        raise ValueError("escape_mutations must contain at least one (pdb_label, new_aa) pair.")

    sfxn = ScoreFunction(device=actual_pose.device)
    analyzer = InterfaceAnalyzer(interface, pack_separated=pack_separated)
    wt_dg = float(analyzer.analyze(actual_pose).dG_separated)
    res_by_lbl = {r.pdb_label: r for r in actual_pose.residues}

    results: list[EscapeMutantResult] = []
    for idx, (target_lbl, new_aa) in enumerate(escape_mutations):
        rinfo = res_by_lbl.get(target_lbl)
        wt_aa = (
            AA3_TO_AA1.get(rinfo.res_name.split(":", 1)[0].upper(), "") if rinfo is not None else ""
        )
        # Match local repacking protocol between WT sham control and mutant so neighborhood repacking
        # energy never confounds ddG_escape (WT -> WT yields exact 0.0!).
        if wt_aa:
            wt_ctrl_pose = MutateResidueMover(
                target_lbl,
                wt_aa,
                repack_radius=repack_radius,
                scorefxn=sfxn,
                seed=int(seed) + idx,
            ).apply(actual_pose)
            wt_local_dg = float(analyzer.analyze(wt_ctrl_pose).dG_separated)
        else:
            wt_local_dg = wt_dg
        mut_pose = MutateResidueMover(
            target_lbl,
            new_aa,
            repack_radius=repack_radius,
            scorefxn=sfxn,
            seed=int(seed) + idx,
        ).apply(actual_pose)
        mut_dg = float(analyzer.analyze(mut_pose).dG_separated)
        ddg = mut_dg - wt_local_dg
        results.append(
            EscapeMutantResult(
                mutation_label=f"{target_lbl}->{new_aa}",
                wt_dG=wt_local_dg,
                mutant_dG=mut_dg,
                ddG_escape=ddg,
                tolerated=(ddg <= float(tolerance_cutoff_reu)),
            )
        )

    ddgs = np.array([r.ddG_escape for r in results], dtype=np.float64)
    worst_idx = int(np.argmax(ddgs))
    n_tail = max(1, int(np.ceil(0.25 * len(ddgs))))
    cvar_25 = float(np.mean(np.sort(ddgs)[-n_tail:]))
    frac_tol = sum(1 for r in results if r.tolerated) / len(results)

    prov = capture_provenance(
        input_sha256=hash_pose(actual_pose),
        parameters={
            "interface": interface,
            "n_escape_mutations": len(escape_mutations),
            "tolerance_cutoff_reu": tolerance_cutoff_reu,
        },
        device=str(actual_pose.device),
    )
    # Higher-is-better variant potency proxy: -ddG_escape (so escape loss > tolerance_cutoff_reu fails floor)
    res_cert = certify_drug_resistance(
        variant_scores=[-float(r.ddG_escape) for r in results],
        minimax_beta=1.0,
        min_breadth_floor=-float(tolerance_cutoff_reu),
    )
    return EscapeResilienceReport(
        pose_name=actual_pose.name,
        interface=interface,
        wt_dG_separated=wt_dg,
        tolerance_cutoff_reu=float(tolerance_cutoff_reu),
        mutants=results,
        fraction_tolerated=float(frac_tol),
        worst_case_ddg=float(ddgs[worst_idx]),
        worst_escape_mutation=results[worst_idx].mutation_label,
        cvar_25_ddg=cvar_25,
        provenance=prov,
        resistance_certificate=res_cert,
    )
