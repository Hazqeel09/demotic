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

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from demotic.analysis.interface import InterfaceAnalyzer
from demotic.core.adapters import PredictedComplex
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload, hash_pose
from demotic.movers.packing import MutateResidueMover
from demotic.scoring.score_function import ScoreFunction
from demotic.types import EnergyValue

StateRole = Literal["positive", "negative", "apo", "bound", "escape_mutant"]

# Gas constant in kcal / (mol * K)
R_KCAL_MOL_K: float = 0.00198720425864083

# Side-chain ionizable pKa values (Henderson-Hasselbalch)
_IONIZABLE_PKA: dict[str, tuple[float, int]] = {
    "ASP": (3.90, -1),
    "GLU": (4.07, -1),
    "HIS": (6.04, +1),
    "LYS": (10.54, +1),
    "ARG": (12.48, +1),
}

# Representative charged side-chain atom per ionizable residue
_CHARGE_ATOM: dict[str, str] = {
    "ASP": "CG",
    "GLU": "CD",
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
class LandscapeReport:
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

    def to_dict(self) -> dict[str, object]:
        return {
            "temperature_k": self.temperature_k,
            "energy_unit": self.energy_unit,
            "ensemble_free_energy": round(self.ensemble_free_energy, 4),
            "conformational_entropy_kcal_mol_k": round(self.conformational_entropy_kcal_mol_k, 5),
            "positive_boltzmann_occupancy": round(self.positive_boltzmann_occupancy, 5),
            "negative_boltzmann_occupancy": round(self.negative_boltzmann_occupancy, 5),
            "positive_vs_negative_ddg": (
                None if self.positive_vs_negative_ddg is None else round(self.positive_vs_negative_ddg, 4)
            ),
            "verdict": self.verdict,
            "states": [s.to_dict() for s in self.states],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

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
    states: Sequence[StateSpec],
    *,
    temperature_k: float = 298.15,
    pack_separated: bool = False,
    energy_unit: str = "REU",
) -> LandscapeReport:
    """Evaluate multi-state conformational / allosteric / specificity energies under exact Boltzmann statistics."""
    if not states:
        raise ValueError("evaluate_landscape requires at least one StateSpec.")
    if temperature_k <= 0.0:
        raise ValueError(f"temperature_k must be > 0, got {temperature_k}.")

    kt = R_KCAL_MOL_K * float(temperature_k)  # ~0.592 kcal/mol at 298.15 K
    # For REU (approx 1/2.94 kcal/mol -> ~1.74 REU per kT, Park et al. 2016), scale kT accurately
    kt_eff = kt * 2.94 if energy_unit == "REU" else kt

    energies: list[float] = []
    weights: list[float] = []
    for st in states:
        if st.precomputed_energy is not None:
            e = float(st.precomputed_energy)
        else:
            raw_pose = st.pose.pose if isinstance(st.pose, PredictedComplex) else st.pose
            if st.interface is not None:
                e = float(
                    InterfaceAnalyzer(st.interface, pack_separated=pack_separated)
                    .analyze(raw_pose)
                    .dG_separated
                )
            else:
                e = float(ScoreFunction(device=raw_pose.device).score(raw_pose))
        energies.append(e)
        weights.append(max(float(st.weight), 1e-12))

    e_arr = np.asarray(energies, dtype=np.float64)
    w_arr = np.asarray(weights, dtype=np.float64)
    e_min = float(np.min(e_arr))

    # Numerically stable log-sum-exp Boltzmann partition function
    shifted = -(e_arr - e_min) / max(kt_eff, 1e-9) + np.log(w_arr)
    max_sh = float(np.max(shifted))
    exp_w = np.exp(shifted - max_sh)
    z_shifted = float(np.sum(exp_w))
    pops = exp_w / z_shifted
    # F = -kT * ln(Z) = e_min - kT * (max_sh + ln(z_shifted))
    free_e = e_min - kt_eff * (max_sh + float(np.log(z_shifted)))
    entropy = -R_KCAL_MOL_K * float(np.sum(pops * np.log(np.maximum(pops, 1e-30))))

    evals = [
        StateEvaluation(
            name=st.name,
            role=st.role,
            energy=float(e_arr[i]),
            boltzmann_population=float(pops[i]),
            delta_from_lowest=float(e_arr[i] - e_min),
        )
        for i, st in enumerate(states)
    ]

    pos_roles = {"positive", "bound"}
    neg_roles = {"negative", "apo"}
    pos_occ = float(sum(e.boltzmann_population for e in evals if e.role in pos_roles))
    neg_occ = float(sum(e.boltzmann_population for e in evals if e.role in neg_roles))
    pos_es = [e.energy for e in evals if e.role in pos_roles]
    neg_es = [e.energy for e in evals if e.role in neg_roles]
    ddg_pn: float | None = (min(pos_es) - min(neg_es)) if (pos_es and neg_es) else None

    if pos_es and neg_es:
        if pos_occ >= 0.70 and (ddg_pn is not None and ddg_pn < -0.5):
            verdict: Literal["selective_positive", "balanced_ensemble", "negative_or_offstate_favored"] = (
                "selective_positive"
            )
        elif neg_occ > pos_occ:
            verdict = "negative_or_offstate_favored"
        else:
            verdict = "balanced_ensemble"
    else:
        verdict = "selective_positive" if pos_occ >= 0.70 else "balanced_ensemble"

    prov = capture_provenance(
        input_sha256=hash_payload([st.name for st in states]),
        parameters={"temperature_k": temperature_k, "energy_unit": energy_unit, "n_states": len(states)},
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
    ddg_ph_switch: EnergyValue  # E(ph_low) - E(ph_high): > 0 weakens binding at acidic pH (recycling!)
    n_interface_histidines: int
    switch_residues: list[PHSwitchResidue]
    candidate_his_engineering_sites: list[str]  # non-His interfacial residues near positive partner charges
    is_acid_releasing_switch: bool
    provenance: ProvenanceStamp | None = None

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
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _hh_charge(res_name: str, ph: float) -> float:
    base = res_name.split(":", 1)[0].strip().upper()
    if base not in _IONIZABLE_PKA:
        return 0.0
    pka, sign = _IONIZABLE_PKA[base]
    if sign > 0:
        return 1.0 / (1.0 + 10.0 ** (ph - pka))
    return -1.0 / (1.0 + 10.0 ** (pka - ph))


def analyze_ph_switch(
    pose: Pose | PredictedComplex,
    interface: str,
    *,
    ph_high: float = 7.4,
    ph_low: float = 5.5,
    ionic_strength_m: float = 0.15,
    eps_eff: float = 10.0,
) -> PHSwitchReport:
    """Compute Debye-Hückel cross-interface electrostatic pH-switch shift ``ddG(pH_low - pH_high)``.

    A positive ``ddg_ph_switch`` (> 0 kcal/mol) indicates weaker binding at acidic endosomal pH
    (5.5) relative to blood pH (7.4) — the exact physical mechanism of recycling antibodies
    (Igawa et al. 2010 *Nat. Biotechnol.*).
    """
    actual_pose = pose.pose if isinstance(pose, PredictedComplex) else pose
    if "_" not in interface:
        raise ValueError(f"Interface must be '<chains_A>_<chains_B>', got {interface!r}.")
    lhs, rhs = interface.split("_", 1)
    set_a, set_b = set(lhs), set(rhs)

    arr = actual_pose.to_atom_array()
    # Locate representative charge-center coordinates per residue
    charge_pts: dict[str, tuple[str, Literal["A", "B"], np.ndarray]] = {}
    res_meta = {r.pdb_label: r for r in actual_pose.residues}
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

    # Debye screening parameter kappa (A^-1) at physiological ionic strength (~0.125 A^-1 at 150 mM)
    kappa = 0.329 * float(np.sqrt(max(ionic_strength_m, 1e-4)))
    k_coulomb = 332.0637 / max(float(eps_eff), 1.0)

    e_hi = 0.0
    e_lo = 0.0
    per_res_ddg: dict[str, float] = {}
    iface_his = 0
    candidate_his_sites: list[tuple[str, float]] = []

    for lbl_a, base_a, xyz_a in sites_a:
        qa_hi = _hh_charge(base_a, ph_high)
        qa_lo = _hh_charge(base_a, ph_low)
        near_pos_b = 0.0
        has_iface_contact = False
        for lbl_b, base_b, xyz_b in sites_b:
            r = float(np.linalg.norm(xyz_a - xyz_b))
            if r > 12.0 or r < 1.0:
                continue
            if r <= 6.5:
                has_iface_contact = True
            qb_hi = _hh_charge(base_b, ph_high)
            qb_lo = _hh_charge(base_b, ph_low)
            factor = k_coulomb * float(np.exp(-kappa * r)) / r
            pair_hi = factor * qa_hi * qb_hi
            pair_lo = factor * qa_lo * qb_lo
            e_hi += pair_hi
            e_lo += pair_lo
            ddg_pair = pair_lo - pair_hi
            if abs(qa_lo - qa_hi) > 0.02:
                per_res_ddg[lbl_a] = per_res_ddg.get(lbl_a, 0.0) + ddg_pair
            if abs(qb_lo - qb_hi) > 0.02:
                per_res_ddg[lbl_b] = per_res_ddg.get(lbl_b, 0.0) + ddg_pair
            if qb_lo > 0.5 and r <= 7.0:
                near_pos_b += factor * qb_lo

        if has_iface_contact and base_a == "HIS":
            iface_his += 1
        elif has_iface_contact and base_a not in {"HIS", "PRO", "GLY", "CYS"} and near_pos_b > 0.5:
            candidate_his_sites.append((lbl_a, near_pos_b))

    for _lbl_b, base_b, xyz_b in sites_b:
        if base_b == "HIS":
            for _lbl_a, _base_a, xyz_a in sites_a:
                if float(np.linalg.norm(xyz_b - xyz_a)) <= 6.5:
                    iface_his += 1
                    break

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
        parameters={"interface": interface, "ph_high": ph_high, "ph_low": ph_low},
    )
    return PHSwitchReport(
        pose_name=actual_pose.name,
        interface=interface,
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

    results: list[EscapeMutantResult] = []
    for idx, (target_lbl, new_aa) in enumerate(escape_mutations):
        mut_pose = MutateResidueMover(
            target_lbl,
            new_aa,
            repack_radius=repack_radius,
            scorefxn=sfxn,
            seed=int(seed) + idx,
        ).apply(actual_pose)
        mut_dg = float(analyzer.analyze(mut_pose).dG_separated)
        ddg = mut_dg - wt_dg
        results.append(
            EscapeMutantResult(
                mutation_label=f"{target_lbl}->{new_aa}",
                wt_dG=wt_dg,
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
    )
