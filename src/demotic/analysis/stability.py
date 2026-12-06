"""Monomer fold stability and bound-vs-unbound conformational pre-organization analysis.

Quantifies whether a designed binder folds stably in isolation AND remains pre-organized
upon target binding (preventing entropy/strain penalties where a binder must drastically
refold to engage its target):
- Monomer stability: per-residue Rosetta beta2016 energy (`EnergyValue` in REU),
  optional OpenMM AMBER/GBn2 (`EnergyValue` in kcal/mol), MolProbity clashscore,
  Ramachandran favored %, Sheffler-Baker core ``packstat``, and secondary-structure composition.
- Bound-vs-unbound comparison: CA RMSD, heavy-atom RMSD, TM-score, lDDT, SS retention %,
  and units-typed conformational reorganization strain
  ``dE_reorg = E(bound_conformation_isolated) - E(unbound_monomer)``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from demotic.analysis.metrics import (
    compute_clashscore,
    compute_lddt,
    compute_per_residue_secondary_structure,
    compute_ramachandran,
    compute_rmsd,
    compute_tm_score,
)
from demotic.analysis.surface import compute_void_packing_score
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.scoring.openmm_scoring import OpenMMScoreFunction
from demotic.scoring.score_function import ScoreFunction
from demotic.theorems import (
    TheoremCertificate,
    certify_preorganization,
    tag_certificate_input_epistemics,
)
from demotic.types import EnergyValue

MonomerVerdict = Literal["stable_folded", "marginal_stability", "unstable_or_misfolded"]
PreorgVerdict = Literal["preorganized_stable", "induced_fit_strain", "unstable_monomer"]


@dataclass(frozen=True)
class MonomerStabilityReport:
    """Intrinsic structural & energetic stability report for an unbound monomer."""

    pose_name: str
    n_residues: int
    total_energy: EnergyValue
    energy_per_residue_reu: float
    clashscore: float
    rama_favored_pct: float
    rama_outlier_pct: float
    packstat: float
    helix_pct: float
    sheet_pct: float
    coil_pct: float
    openmm_energy: EnergyValue | None
    mean_plddt: float | None
    verdict: MonomerVerdict
    explanation: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "n_residues": self.n_residues,
            "total_energy": self.total_energy.to_dict(),
            "energy_per_residue_reu": round(self.energy_per_residue_reu, 4),
            "clashscore": round(self.clashscore, 3),
            "rama_favored_pct": round(self.rama_favored_pct, 2),
            "rama_outlier_pct": round(self.rama_outlier_pct, 2),
            "packstat": round(self.packstat, 4),
            "helix_pct": round(self.helix_pct, 2),
            "sheet_pct": round(self.sheet_pct, 2),
            "coil_pct": round(self.coil_pct, 2),
            "openmm_energy": self.openmm_energy.to_dict() if self.openmm_energy else None,
            "mean_plddt": None if self.mean_plddt is None else round(self.mean_plddt, 2),
            "verdict": self.verdict,
            "explanation": self.explanation,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class BoundVsUnboundReport:
    """Conformational pre-organization and strain comparison between complexed & unbound binder."""

    complex_name: str
    monomer_name: str
    binder_chains: tuple[str, ...]
    monomer_stability: MonomerStabilityReport
    ca_rmsd_A: float
    heavy_rmsd_A: float
    tm_score: float
    lddt: float
    ss_retention_pct: float
    reorganization_strain: EnergyValue  # E(bound_isolated) - E(unbound) in REU
    openmm_reorganization_strain: EnergyValue | None  # in kcal/mol
    verdict: PreorgVerdict
    explanation: str
    provenance: ProvenanceStamp | None = None
    preorganization_certificate: TheoremCertificate | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "complex_name": self.complex_name,
            "monomer_name": self.monomer_name,
            "binder_chains": list(self.binder_chains),
            "monomer_stability": self.monomer_stability.to_dict(),
            "ca_rmsd_A": round(self.ca_rmsd_A, 4),
            "heavy_rmsd_A": round(self.heavy_rmsd_A, 4),
            "tm_score": round(self.tm_score, 4),
            "lddt": round(self.lddt, 4),
            "ss_retention_pct": round(self.ss_retention_pct, 2),
            "reorganization_strain": self.reorganization_strain.to_dict(),
            "openmm_reorganization_strain": (
                self.openmm_reorganization_strain.to_dict()
                if self.openmm_reorganization_strain
                else None
            ),
            "verdict": self.verdict,
            "explanation": self.explanation,
            "preorganization_certificate": (
                self.preorganization_certificate.to_dict()
                if self.preorganization_certificate is not None
                else None
            ),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def analyze_monomer_stability(
    pose: Pose,
    *,
    plddt: Sequence[float] | None = None,
    include_openmm: bool = False,
    relaxed: bool = False,
    scorefxn: ScoreFunction | None = None,
) -> MonomerStabilityReport:
    """Evaluate intrinsic folding & packing stability of an unbound monomer ``Pose``.

    Set ``relaxed=True`` for forcefield-minimized poses (strict ``E/res <= 0.5 REU`` gate);
    unrelaxed experimental crystal/predicted structures default to ``relaxed=False`` (calibrated
    ``E/res <= 5.0 REU`` threshold matching high-resolution PDB crystals such as 1UBQ/1BRS/2PTC).
    """
    sfxn = scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
    e_total = sfxn.score(pose)
    e_per_res = e_total / max(pose.n_residues, 1)

    clash = compute_clashscore(pose)
    heavy_clash = compute_clashscore(pose, heavy_atoms_only=True)
    rama = compute_ramachandran(pose)
    ps = compute_void_packing_score(pose)
    ss = compute_per_residue_secondary_structure(pose)
    n_ss = max(len(ss), 1)
    h_pct = 100.0 * sum(1 for c in ss if c == "H") / n_ss
    e_pct = 100.0 * sum(1 for c in ss if c == "E") / n_ss
    c_pct = 100.0 * sum(1 for c in ss if c == "C") / n_ss

    omm_e: EnergyValue | None = None
    if include_openmm:
        omm_val = OpenMMScoreFunction(solvent="gbn2").score(pose)
        omm_e = EnergyValue(omm_val, "kcal/mol")

    mean_plddt = (sum(float(x) for x in plddt) / len(plddt)) if plddt else None
    if mean_plddt is not None and mean_plddt <= 1.0:
        mean_plddt *= 100.0

    # Verdict classification: use heavy_atom_clashscore for hard misfolding rejection AND
    # distinguish unrelaxed crystal/predicted inputs (E/res <= 5.0 REU) from FastRelaxed poses (<= 0.5 REU)
    # so native high-resolution crystals (1UBQ, 1BRS A/B/D, 2PTC I) are not falsely flagged marginal!
    e_per_res_cutoff = 0.5 if relaxed else 5.0
    issues: list[str] = []
    if heavy_clash.clashscore > 15.0:
        issues.append(
            f"high heavy-atom clashscore ({heavy_clash.clashscore:.1f}; all-atom={clash.clashscore:.1f})"
        )
    elif clash.clashscore > 30.0:
        issues.append(
            f"elevated all-atom clashscore ({clash.clashscore:.1f}; heavy-atom={heavy_clash.clashscore:.1f})"
        )
    if rama.favored_pct < 90.0:
        issues.append(f"low Ramachandran favored ({rama.favored_pct:.1f}%)")
    if ps.packstat < 0.50:
        issues.append(f"poor core packing (packstat={ps.packstat:.2f})")
    if mean_plddt is not None and mean_plddt < 70.0:
        issues.append(f"low monomer pLDDT ({mean_plddt:.1f})")
    if e_per_res > e_per_res_cutoff:
        issues.append(
            f"unfavorable energy/res ({e_per_res:+.2f} REU > {e_per_res_cutoff:+.1f} REU)"
        )

    if (
        len(issues) >= 2
        or (mean_plddt is not None and mean_plddt < 65.0)
        or heavy_clash.clashscore > 25.0
    ):
        verdict: MonomerVerdict = "unstable_or_misfolded"
        expl = f"Monomer shows folding/stability liabilities: {'; '.join(issues)}."
    elif issues:
        verdict = "marginal_stability"
        expl = f"Monomer has marginal stability concern: {'; '.join(issues)}."
    else:
        verdict = "stable_folded"
        expl = (
            f"Well-folded monomer (E/res={e_per_res:.2f} REU, packstat={ps.packstat:.2f}, "
            f"Rama favored={rama.favored_pct:.1f}%, heavy-clash={heavy_clash.clashscore:.1f}, "
            f"all-atom-clash={clash.clashscore:.1f})."
        )

    return MonomerStabilityReport(
        pose_name=pose.name,
        n_residues=pose.n_residues,
        total_energy=EnergyValue(e_total, "REU"),
        energy_per_residue_reu=e_per_res,
        clashscore=clash.clashscore,
        rama_favored_pct=rama.favored_pct,
        rama_outlier_pct=rama.outlier_pct,
        packstat=ps.packstat,
        helix_pct=h_pct,
        sheet_pct=e_pct,
        coil_pct=c_pct,
        openmm_energy=omm_e,
        mean_plddt=mean_plddt,
        verdict=verdict,
        explanation=expl,
        provenance=capture_provenance(pose=pose, parameters={"include_openmm": include_openmm}),
    )


def analyze_bound_vs_unbound(
    complex_pose: Pose,
    monomer_pose: Pose,
    binder_chains: str | Sequence[str],
    *,
    monomer_plddt: Sequence[float] | None = None,
    include_openmm: bool = False,
    relaxed: bool = False,
    max_ca_rmsd_A: float = 2.0,
    max_reorg_strain_reu: float = 10.0,
    scorefxn: ScoreFunction | None = None,
) -> BoundVsUnboundReport:
    """Compare bound binder conformation inside ``complex_pose`` against unbound ``monomer_pose``.

    Measures conformational pre-organization (CA RMSD, TM-score, lDDT, SS retention) and
    reorganization strain ``dE_reorg = E(bound_isolated) - E(unbound_monomer)``.
    """
    b_chains = tuple(
        list(binder_chains) if isinstance(binder_chains, str) else [str(c) for c in binder_chains]
    )
    bound_binder = complex_pose.extract_chains(b_chains, no_opt_h=True)
    if bound_binder.n_residues != monomer_pose.n_residues:
        raise ValueError(
            f"Residue count mismatch between bound binder chains {b_chains} ({bound_binder.n_residues}) "
            f"and unbound monomer_pose ({monomer_pose.n_residues})."
        )

    sfxn = scorefxn or ScoreFunction.beta2016(
        device=complex_pose.device, param_db=complex_pose.param_db
    )
    mono_rep = analyze_monomer_stability(
        monomer_pose,
        plddt=monomer_plddt,
        include_openmm=include_openmm,
        relaxed=relaxed,
        scorefxn=sfxn,
    )

    e_bound_iso = sfxn.score(bound_binder)
    reorg_reu = EnergyValue(e_bound_iso - mono_rep.total_energy.value, "REU")

    omm_strain: EnergyValue | None = None
    if include_openmm and mono_rep.openmm_energy is not None:
        e_b_omm = OpenMMScoreFunction(solvent="gbn2").score(bound_binder)
        omm_strain = EnergyValue(e_b_omm - mono_rep.openmm_energy.value, "kcal/mol")

    ca_rmsd = float(compute_rmsd(bound_binder, monomer_pose, atom_names=("CA",)))
    heavy_rmsd = float(
        compute_rmsd(bound_binder, monomer_pose, atom_names=("N", "CA", "C", "O", "CB"))
    )
    tm = float(compute_tm_score(bound_binder, monomer_pose))
    lddt_global, _ = compute_lddt(bound_binder, monomer_pose)
    lddt = float(lddt_global)

    ss_b = compute_per_residue_secondary_structure(bound_binder)
    ss_u = compute_per_residue_secondary_structure(monomer_pose)
    ss_ret = 100.0 * sum(1 for a, b in zip(ss_b, ss_u, strict=True) if a == b) / max(len(ss_u), 1)

    # On unrelaxed crystal/predicted inputs, minor sub-0.3 A sidechain coordinate jitter causes large raw
    # fa_rep REU swings between identical crystal copies (e.g. 1BRS A vs B at 0.26 A RMSD); require either
    # relaxed=True or genuine structural reorganization / extreme per-residue strain before flagging induced fit.
    unrelaxed_geometrically_preorganized = (
        not relaxed
        and ca_rmsd <= 0.80
        and tm >= 0.95
        and lddt >= 0.90
        and abs(reorg_reu.value) / max(monomer_pose.n_residues, 1) <= 3.0
    )
    energy_strain_triggered = (
        (reorg_reu.value > max_reorg_strain_reu)
        if relaxed
        else (not unrelaxed_geometrically_preorganized and reorg_reu.value > max_reorg_strain_reu)
    )

    if mono_rep.verdict == "unstable_or_misfolded":
        verdict: PreorgVerdict = "unstable_monomer"
        expl = (
            f"Unbound monomer is unstable ({mono_rep.explanation}); design may fail to fold alone."
        )
    elif ca_rmsd > max_ca_rmsd_A or energy_strain_triggered or tm < 0.80:
        verdict = "induced_fit_strain"
        expl = (
            f"Significant bound-vs-unbound reorganization (CA RMSD={ca_rmsd:.2f} A, TM={tm:.3f}, "
            f"dE_reorg={reorg_reu.value:+.2f} REU): binding incurs conformational strain."
        )
    else:
        verdict = "preorganized_stable"
        unrelaxed_note = (
            " (unrelaxed inputs: run FastRelax before interpreting raw fa_rep dE_reorg)"
            if (not relaxed and reorg_reu.value > max_reorg_strain_reu)
            else ""
        )
        expl = (
            f"Pre-organized, stable binder (CA RMSD={ca_rmsd:.2f} A, TM={tm:.3f}, "
            f"lDDT={lddt:.3f}, dE_reorg={reorg_reu.value:+.2f} REU, SS retention={ss_ret:.1f}%){unrelaxed_note}."
        )

    # 2-state Boltzmann pre-organization certificate in k_B T units:
    # Alford et al. (2017, JCTC) / Park et al. (2016) empirical Rosetta scaling:
    # 1 kcal/mol ~= 2.94 REU => at 298 K (k_B T = 0.592 kcal/mol), 1 k_B T ~= 1.74 REU.
    strain_kbt = max(0.0, float(reorg_reu.value) / 1.74)
    preorg_cert = certify_preorganization(
        unbound_energies=[0.0, strain_kbt],
        interaction_energies=[0.0, -(strain_kbt + 5.0)],
        beta=1.0,
        max_reorg_penalty=float(max_reorg_strain_reu) / 1.74,
    )
    if not relaxed:
        preorg_cert = tag_certificate_input_epistemics(
            preorg_cert,
            input_fidelity="approximate",
            reason="Unrelaxed Rosetta REU difference used to estimate 2-state Boltzmann reorganization strain.",
        )

    return BoundVsUnboundReport(
        complex_name=complex_pose.name,
        monomer_name=monomer_pose.name,
        binder_chains=b_chains,
        monomer_stability=mono_rep,
        ca_rmsd_A=ca_rmsd,
        heavy_rmsd_A=heavy_rmsd,
        tm_score=tm,
        lddt=lddt,
        ss_retention_pct=ss_ret,
        reorganization_strain=reorg_reu,
        openmm_reorganization_strain=omm_strain,
        verdict=verdict,
        explanation=expl,
        provenance=capture_provenance(
            poses=[complex_pose, monomer_pose],
            parameters={"binder_chains": list(b_chains), "include_openmm": include_openmm},
        ),
        preorganization_certificate=preorg_cert,
    )
