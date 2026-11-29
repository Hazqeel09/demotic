"""Biologics developability profiling: 3D SAP (Chennamsetty 2009), electrostatic patches, pI, and 3D-exposed liabilities.

References
----------
- Chennamsetty, N. et al. (2009). *Design of therapeutic proteins with enhanced stability* (SAP), PNAS 106(29):11937-11942.
- Black, S. D. & Mould, D. R. (1991). *Development of hydrophobicity parameters*, Anal. Biochem. 193:72-82.
- Tien, M. Z. et al. (2013). *Maximum allowed solvent accessibilities of residues in proteins*, PLOS ONE 8(11):e80635.
- Raybould, M. I. J. et al. (2019). *Five computational developability guidelines for therapeutic antibody profiling (TAP)*, PNAS.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from demotic.analysis.interactions import find_disulfides
from demotic.analysis.surface import compute_sasa
from demotic.core.pose import Pose
from demotic.types import BACKBONE_ATOMS

# Black & Mould (1991) hydrophobicity scale normalized with Glycine = 0.0 (Chennamsetty et al. 2009)
_BLACK_MOULD_RAW: dict[str, float] = {
    "ALA": 0.616, "ARG": 0.000, "ASN": 0.236, "ASP": 0.028, "CYS": 0.680,
    "GLN": 0.251, "GLU": 0.043, "GLY": 0.501, "HIS": 0.165, "ILE": 0.943,
    "LEU": 0.943, "LYS": 0.283, "MET": 0.738, "PHE": 1.000, "PRO": 0.711,
    "SER": 0.359, "THR": 0.450, "TRP": 0.878, "TYR": 0.880, "VAL": 0.839,
}
BLACK_MOULD_GLY_ZERO: dict[str, float] = {
    aa: val - _BLACK_MOULD_RAW["GLY"] for aa, val in _BLACK_MOULD_RAW.items()
}

# Reference fully-exposed side-chain SASA (A^2, Tien et al. 2013 / Ala-X-Ala standard)
REF_SIDECHAIN_SASA: dict[str, float] = {
    "ALA": 67.0, "ARG": 196.0, "ASN": 113.0, "ASP": 106.0, "CYS": 104.0,
    "GLN": 144.0, "GLU": 138.0, "GLY": 1.0, "HIS": 151.0, "ILE": 140.0,
    "LEU": 137.0, "LYS": 167.0, "MET": 160.0, "PHE": 175.0, "PRO": 105.0,
    "SER": 80.0, "THR": 102.0, "TRP": 217.0, "TYR": 187.0, "VAL": 117.0,
}

# Standard Bjellqvist / EMBOSS ionizable side-chain & terminal pKa values
_PKA_POS: dict[str, float] = {"K": 10.54, "R": 12.48, "H": 6.04}
_PKA_NEG: dict[str, float] = {"D": 3.90, "E": 4.07, "C": 8.37, "Y": 10.46}
_PKA_NTERM = 8.00
_PKA_CTERM = 3.10


@dataclass(frozen=True, slots=True)
class ChemicalLiability:
    """Sequence + 3D-exposure chemical degradation or manufacturing liability."""

    liability_type: Literal[
        "n_glycosylation",
        "deamidation",
        "isomerization",
        "oxidation",
        "unpaired_cysteine",
    ]
    severity: Literal["high", "medium", "low"]
    pdb_label: str
    residue_index: int
    motif: str
    sidechain_sasa_A2: float
    is_exposed: bool

    def to_dict(self) -> dict[str, object]:
        return {
            "type": self.liability_type,
            "severity": self.severity,
            "pdb_label": self.pdb_label,
            "residue_index": self.residue_index,
            "motif": self.motif,
            "sidechain_sasa_A2": round(self.sidechain_sasa_A2, 2),
            "is_exposed": self.is_exposed,
        }


@dataclass(frozen=True)
class DevelopabilityReport:
    """Comprehensive biologics developability & aggregation profile."""

    net_charge: float
    ph: float
    isoelectric_point: float
    # Spatial Aggregation Propensity (Chennamsetty et al. 2009)
    sap_positive_sum_5a: float
    sap_max_5a: float
    sap_positive_sum_10a: float
    sap_max_10a: float
    per_residue_sap_5a: np.ndarray
    per_residue_sap_10a: np.ndarray
    top_aggregation_hotspots: list[tuple[str, str, float]]  # (pdb_label, aa1, sap_5a)
    # 3D Electrostatic Surface Patches (TAP-style viscosity / polyreactivity indicators)
    max_positive_patch_10a: float
    max_negative_patch_10a: float
    # Structure-aware chemical liabilities
    liabilities: list[ChemicalLiability] = field(default_factory=list)
    n_exposed_high_risk_liabilities: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "net_charge": round(self.net_charge, 3),
            "ph": self.ph,
            "isoelectric_point": round(self.isoelectric_point, 3),
            "sap_positive_sum_5a": round(self.sap_positive_sum_5a, 3),
            "sap_max_5a": round(self.sap_max_5a, 4),
            "sap_positive_sum_10a": round(self.sap_positive_sum_10a, 3),
            "sap_max_10a": round(self.sap_max_10a, 4),
            "top_aggregation_hotspots": [
                {"pdb_label": lbl, "aa": aa, "sap_5a": round(val, 4)}
                for lbl, aa, val in self.top_aggregation_hotspots
            ],
            "max_positive_patch_10a": round(self.max_positive_patch_10a, 3),
            "max_negative_patch_10a": round(self.max_negative_patch_10a, 3),
            "n_liabilities_total": len(self.liabilities),
            "n_exposed_high_risk_liabilities": self.n_exposed_high_risk_liabilities,
            "liabilities": [liab.to_dict() for liab in self.liabilities],
        }


def compute_net_charge(
    sequences: str | Sequence[str],
    *,
    ph: float = 7.4,
    disulfide_cys_count: int = 0,
) -> float:
    """Compute Henderson-Hasselbalch net charge across polymer chain(s) at target ``ph``."""
    seq_list = [sequences] if isinstance(sequences, str) else list(sequences)
    charge = 0.0
    free_cys_remaining = max(0, sum(s.count("C") for s in seq_list) - disulfide_cys_count)
    cys_counted = 0

    for seq in seq_list:
        if not seq:
            continue
        # N- and C-termini
        charge += 1.0 / (1.0 + 10.0 ** (ph - _PKA_NTERM))
        charge -= 1.0 / (1.0 + 10.0 ** (_PKA_CTERM - ph))
        for aa in seq:
            if aa in _PKA_POS:
                charge += 1.0 / (1.0 + 10.0 ** (ph - _PKA_POS[aa]))
            elif aa == "C":
                if cys_counted < free_cys_remaining:
                    charge -= 1.0 / (1.0 + 10.0 ** (_PKA_NEG["C"] - ph))
                    cys_counted += 1
            elif aa in _PKA_NEG:
                charge -= 1.0 / (1.0 + 10.0 ** (_PKA_NEG[aa] - ph))
    return float(charge)


def compute_isoelectric_point(
    sequences: str | Sequence[str],
    *,
    disulfide_cys_count: int = 0,
) -> float:
    """Compute exact isoelectric point (pI) via bisection to 1e-4 pH accuracy."""
    seq_list = [sequences] if isinstance(sequences, str) else list(sequences)
    lo, hi = 0.0, 14.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if compute_net_charge(seq_list, ph=mid, disulfide_cys_count=disulfide_cys_count) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def compute_developability(
    pose: Pose,
    *,
    ph: float = 7.4,
    exposure_sasa_cutoff: float = 15.0,
) -> DevelopabilityReport:
    """Run full 3D biologics developability assessment on ``pose``."""
    residues = pose.residues
    n_res = len(residues)
    arr = pose.to_atom_array()
    sasa_res = compute_sasa(pose, probe_radius=1.4)
    disulfides = find_disulfides(pose)
    disulfide_res_indices = {d.res_i for d in disulfides} | {d.res_j for d in disulfides}

    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in residues}
    is_heavy = ~np.isin(arr.element, ["H", "D"])
    heavy_idx = np.flatnonzero(is_heavy)

    heavy_coords = arr.coord[heavy_idx].astype(np.float64)
    heavy_sasa = sasa_res.per_atom[heavy_idx]
    heavy_res_idx = np.full(len(heavy_idx), -1, dtype=np.int64)
    heavy_is_sc = np.zeros(len(heavy_idx), dtype=bool)
    heavy_hydro_term = np.zeros(len(heavy_idx), dtype=np.float64)
    heavy_charge_term = np.zeros(len(heavy_idx), dtype=np.float64)

    per_res_sc_sasa = np.zeros(n_res, dtype=np.float64)

    # Precompute partial residue charges at target pH for 3D electrostatic patches
    res_charge = np.zeros(n_res, dtype=np.float64)
    for r in residues:
        if r.aa1 in _PKA_POS:
            res_charge[r.index] = 1.0 / (1.0 + 10.0 ** (ph - _PKA_POS[r.aa1]))
        elif r.aa1 in {"D", "E"}:
            res_charge[r.index] = -1.0 / (1.0 + 10.0 ** (_PKA_NEG[r.aa1] - ph))

    for local_i, orig_i in enumerate(heavy_idx):
        ch = str(arr.chain_id[orig_i]).strip() or "A"
        rnum = int(arr.res_id[orig_i])
        ic = str(arr.ins_code[orig_i]).strip()
        r_idx = res_lookup.get((ch, rnum, ic), -1)
        if r_idx < 0:
            continue
        heavy_res_idx[local_i] = r_idx
        aname = str(arr.atom_name[orig_i]).strip().upper()
        is_sc = aname not in BACKBONE_ATOMS
        heavy_is_sc[local_i] = is_sc
        rname = residues[r_idx].res_name
        atom_sasa = float(heavy_sasa[local_i])
        if is_sc:
            per_res_sc_sasa[r_idx] += atom_sasa
            ref_sasa = REF_SIDECHAIN_SASA.get(rname, 120.0)
            frac = min(1.0, atom_sasa / ref_sasa)
            heavy_hydro_term[local_i] = frac * BLACK_MOULD_GLY_ZERO.get(rname, 0.0)
            heavy_charge_term[local_i] = frac * res_charge[r_idx]

    # Exact Chennamsetty et al. (2009) atomic SAP at R=5 A and R=10 A via cKDTree
    tree = cKDTree(heavy_coords)
    atom_sap_5 = np.zeros(len(heavy_idx), dtype=np.float64)
    atom_sap_10 = np.zeros(len(heavy_idx), dtype=np.float64)
    atom_pos_10 = np.zeros(len(heavy_idx), dtype=np.float64)
    atom_neg_10 = np.zeros(len(heavy_idx), dtype=np.float64)

    nbrs_5 = tree.query_ball_tree(tree, r=5.0)
    nbrs_10 = tree.query_ball_tree(tree, r=10.0)

    for i, js in enumerate(nbrs_5):
        if js:
            atom_sap_5[i] = float(heavy_hydro_term[js].sum())
    for i, js in enumerate(nbrs_10):
        if js:
            atom_sap_10[i] = float(heavy_hydro_term[js].sum())
            q_vals = heavy_charge_term[js]
            atom_pos_10[i] = float(q_vals[q_vals > 0.0].sum())
            atom_neg_10[i] = float((-q_vals[q_vals < 0.0]).sum())

    # Aggregate atomic SAP to per-residue SAP (mean over heavy atoms in residue)
    per_res_sap_5 = np.zeros(n_res, dtype=np.float64)
    per_res_sap_10 = np.zeros(n_res, dtype=np.float64)
    for r_idx in range(n_res):
        rm = heavy_res_idx == r_idx
        if np.any(rm):
            per_res_sap_5[r_idx] = float(atom_sap_5[rm].mean())
            per_res_sap_10[r_idx] = float(atom_sap_10[rm].mean())

    sap_pos_sum_5 = float(np.maximum(per_res_sap_5, 0.0).sum())
    sap_pos_sum_10 = float(np.maximum(per_res_sap_10, 0.0).sum())
    sap_max_5 = float(per_res_sap_5.max()) if n_res > 0 else 0.0
    sap_max_10 = float(per_res_sap_10.max()) if n_res > 0 else 0.0

    # Top aggregation-prone residues sorted by SAP (5 A)
    order = np.argsort(-per_res_sap_5)
    top_hotspots = [
        (residues[int(i)].pdb_label, residues[int(i)].aa1, float(per_res_sap_5[int(i)]))
        for i in order[:10]
        if per_res_sap_5[int(i)] > 0.05
    ]

    # Net charge & pI across polymer chains
    chain_seqs: dict[str, list[tuple[int, str]]] = {}
    for r in residues:
        if r.is_polymer:
            chain_seqs.setdefault(r.chain_id, []).append((r.index, r.aa1))

    seq_strings = ["".join(aa for _, aa in items) for items in chain_seqs.values()]
    net_q = compute_net_charge(seq_strings, ph=ph, disulfide_cys_count=len(disulfide_res_indices))
    pi_val = compute_isoelectric_point(seq_strings, disulfide_cys_count=len(disulfide_res_indices))

    # 3D-exposure-aware chemical liability scan per polymer chain
    liabilities: list[ChemicalLiability] = []
    for items in chain_seqs.values():
        L = len(items)
        for pos, (r_idx, aa) in enumerate(items):
            sc_sasa = float(per_res_sc_sasa[r_idx])
            exposed = sc_sasa >= exposure_sasa_cutoff
            lbl = residues[r_idx].pdb_label

            # 1. N-linked glycosylation: N - X(!=P) - [S|T]
            if aa == "N" and pos + 2 < L:
                aa_next = items[pos + 1][1]
                aa_next2 = items[pos + 2][1]
                if aa_next != "P" and aa_next2 in {"S", "T"}:
                    liabilities.append(
                        ChemicalLiability(
                            liability_type="n_glycosylation",
                            severity="high" if exposed else "low",
                            pdb_label=lbl,
                            residue_index=r_idx,
                            motif=f"{aa}{aa_next}{aa_next2}",
                            sidechain_sasa_A2=sc_sasa,
                            is_exposed=exposed,
                        )
                    )

            # 2. Asn deamidation: NG (high), NS/NT/NH (medium)
            if aa == "N" and pos + 1 < L:
                aa_next = items[pos + 1][1]
                if aa_next == "G":
                    liabilities.append(
                        ChemicalLiability(
                            liability_type="deamidation",
                            severity="high" if exposed else "low",
                            pdb_label=lbl,
                            residue_index=r_idx,
                            motif="NG",
                            sidechain_sasa_A2=sc_sasa,
                            is_exposed=exposed,
                        )
                    )
                elif aa_next in {"S", "T", "H"}:
                    liabilities.append(
                        ChemicalLiability(
                            liability_type="deamidation",
                            severity="medium" if exposed else "low",
                            pdb_label=lbl,
                            residue_index=r_idx,
                            motif=f"N{aa_next}",
                            sidechain_sasa_A2=sc_sasa,
                            is_exposed=exposed,
                        )
                    )

            # 3. Asp isomerization: DG (high), DS/DT/DD (medium)
            if aa == "D" and pos + 1 < L:
                aa_next = items[pos + 1][1]
                if aa_next == "G":
                    liabilities.append(
                        ChemicalLiability(
                            liability_type="isomerization",
                            severity="high" if exposed else "low",
                            pdb_label=lbl,
                            residue_index=r_idx,
                            motif="DG",
                            sidechain_sasa_A2=sc_sasa,
                            is_exposed=exposed,
                        )
                    )
                elif aa_next in {"S", "T", "D"}:
                    liabilities.append(
                        ChemicalLiability(
                            liability_type="isomerization",
                            severity="medium" if exposed else "low",
                            pdb_label=lbl,
                            residue_index=r_idx,
                            motif=f"D{aa_next}",
                            sidechain_sasa_A2=sc_sasa,
                            is_exposed=exposed,
                        )
                    )

            # 4. Met / Trp oxidation (only meaningful when solvent-exposed)
            if aa in {"M", "W"} and exposed:
                liabilities.append(
                    ChemicalLiability(
                        liability_type="oxidation",
                        severity="medium" if sc_sasa >= 40.0 else "low",
                        pdb_label=lbl,
                        residue_index=r_idx,
                        motif=aa,
                        sidechain_sasa_A2=sc_sasa,
                        is_exposed=True,
                    )
                )

            # 5. Unpaired free Cysteine (non-disulfide)
            if aa == "C" and r_idx not in disulfide_res_indices:
                liabilities.append(
                    ChemicalLiability(
                        liability_type="unpaired_cysteine",
                        severity="high" if exposed else "medium",
                        pdb_label=lbl,
                        residue_index=r_idx,
                        motif="C",
                        sidechain_sasa_A2=sc_sasa,
                        is_exposed=exposed,
                    )
                )

    n_exp_high = sum(1 for lb in liabilities if lb.is_exposed and lb.severity == "high")

    return DevelopabilityReport(
        net_charge=net_q,
        ph=float(ph),
        isoelectric_point=pi_val,
        sap_positive_sum_5a=sap_pos_sum_5,
        sap_max_5a=sap_max_5,
        sap_positive_sum_10a=sap_pos_sum_10,
        sap_max_10a=sap_max_10,
        per_residue_sap_5a=per_res_sap_5,
        per_residue_sap_10a=per_res_sap_10,
        top_aggregation_hotspots=top_hotspots,
        max_positive_patch_10a=float(atom_pos_10.max()) if len(atom_pos_10) else 0.0,
        max_negative_patch_10a=float(atom_neg_10.max()) if len(atom_neg_10) else 0.0,
        liabilities=liabilities,
        n_exposed_high_risk_liabilities=n_exp_high,
    )


# ---------------------------------------------------------------------------
# Wet-Lab Synthesis & Expression Assay Routing Advisor (P3-7)
# ---------------------------------------------------------------------------

SynthesisRoute = Literal[
    "spps_chemical",
    "oligo_pool_display",
    "ecoli_soluble_expression",
    "mammalian_cho_hek",
    "cell_free_ivtt",
]


@dataclass(frozen=True)
class AssayRoutingReport:
    """Manufacturability & wet-lab synthesis/expression routing recommendation."""

    modality: str
    n_chains: int
    chain_lengths: tuple[int, ...]
    total_length: int
    n_cysteines: int
    n_nglyc_motifs: int
    isoelectric_point: float
    primary_route: SynthesisRoute
    alternative_routes: tuple[SynthesisRoute, ...]
    cost_class: Literal["low", "medium", "high"]
    turnaround_class: Literal["days", "1_2_weeks", "3_6_weeks"]
    required_qc_checks: tuple[str, ...]
    warnings: tuple[str, ...]
    rationale: str

    def to_dict(self) -> dict[str, object]:
        return {
            "modality": self.modality,
            "n_chains": self.n_chains,
            "chain_lengths": list(self.chain_lengths),
            "total_length": self.total_length,
            "n_cysteines": self.n_cysteines,
            "n_nglyc_motifs": self.n_nglyc_motifs,
            "isoelectric_point": round(self.isoelectric_point, 2),
            "primary_route": self.primary_route,
            "alternative_routes": list(self.alternative_routes),
            "cost_class": self.cost_class,
            "turnaround_class": self.turnaround_class,
            "required_qc_checks": list(self.required_qc_checks),
            "warnings": list(self.warnings),
            "rationale": self.rationale,
        }


def route_to_assay(
    sequence_or_pose: str | Sequence[str] | Pose,
    *,
    is_cyclic: bool = False,
    is_antibody: bool | None = None,
    has_noncanonical_aa: bool = False,
) -> AssayRoutingReport:
    """Recommend wet-lab synthesis/expression route, cost class, and required QC checks.

    Prevents costly downstream surprises (such as routing a 75-aa miniprotein to SPPS peptide
    synthesis instead of oligo-pool yeast/phage display or E. coli expression, or sending an
    N-glycosylated paired Fv to E. coli).
    """
    if isinstance(sequence_or_pose, Pose):
        seqs = [
            sequence_or_pose.sequence(chain=ch)
            for ch in sequence_or_pose.chains
            if any(r.chain_id == ch and r.is_polymer for r in sequence_or_pose.residues)
        ]
    elif isinstance(sequence_or_pose, str):
        seqs = [s.strip().upper() for s in sequence_or_pose.split("/") if s.strip()]
    else:
        seqs = [str(s).strip().upper() for s in sequence_or_pose if str(s).strip()]

    if not seqs:
        raise ValueError("route_to_assay requires a non-empty sequence or Pose.")

    lengths = tuple(len(s) for s in seqs)
    total_len = sum(lengths)
    max_len = max(lengths)
    n_chains = len(seqs)
    n_cys = sum(s.count("C") for s in seqs)
    n_nglyc = 0
    for s in seqs:
        for i in range(len(s) - 2):
            if s[i] == "N" and s[i + 1] != "P" and s[i + 2] in {"S", "T"}:
                n_nglyc += 1

    pi = compute_isoelectric_point(seqs)
    # Heuristic Ig V-domain check if not explicitly specified
    if is_antibody is None:
        has_ig_motif = any(
            95 <= len(s) <= 155 and ("WG" in s[85:] or "FG" in s[85:]) and s.count("C") >= 2
            for s in seqs
        )
        ab_flag = has_ig_motif
    else:
        ab_flag = bool(is_antibody)

    warnings: list[str] = []
    if n_cys % 2 == 1:
        warnings.append(
            f"Odd cysteine count ({n_cys}): risk of unpaired free thiol dimerization/aggregation."
        )
    if n_nglyc > 0:
        warnings.append(
            f"Contains {n_nglyc} N-glycosylation sequon(s) (N-X-S/T); mammalian expression will "
            "glycosylate exposed sites, potentially blocking binding if inside the paratope."
        )
    if 6.8 <= pi <= 7.8:
        warnings.append(
            f"Isoelectric point (pI={pi:.2f}) is close to physiological pH 7.4; monitor solubility/precipitation."
        )

    # Routing decision tree grounded in real biofoundry & CRO manufacturing boundaries
    if (n_chains == 1 and max_len <= 45) or is_cyclic or has_noncanonical_aa:
        modality = "cyclic_peptide" if is_cyclic else "linear_peptide"
        primary: SynthesisRoute = "spps_chemical"
        alts: tuple[SynthesisRoute, ...] = ("cell_free_ivtt",) if not has_noncanonical_aa else ()
        cost_cls: Literal["low", "medium", "high"] = "low" if max_len <= 30 else "medium"
        turnaround: Literal["days", "1_2_weeks", "3_6_weeks"] = "1_2_weeks"
        qc = (
            "LC-MS purity & exact mass",
            "RP-HPLC solubility in assay buffer (DMSO tolerance)",
            "Disulfide/cyclization regioisomer check" if (is_cyclic or n_cys >= 2) else "Met/Trp oxidation check",
        )
        if max_len > 45:
            warnings.append(
                f"Length {max_len} aa exceeds reliable SPPS yield ceiling (~45 aa); consider native chemical ligation or recombinant expression."
            )
        rationale = (
            f"Length {max_len} aa ({modality}) fits solid-phase peptide synthesis (SPPS) directly."
        )
    elif ab_flag and n_chains == 1 and 95 <= max_len <= 165:
        modality = "vhh_nanobody"
        primary = "ecoli_soluble_expression" if n_nglyc == 0 else "mammalian_cho_hek"
        alts = ("mammalian_cho_hek", "oligo_pool_display") if primary == "ecoli_soluble_expression" else ("ecoli_soluble_expression",)
        cost_cls = "low" if primary == "ecoli_soluble_expression" else "medium"
        turnaround = "1_2_weeks" if primary == "ecoli_soluble_expression" else "3_6_weeks"
        qc = (
            "Periplasmic / SHuffle disulfide-bond verification",
            "SEC monomer fraction (>=95%)",
            "nanoDSF Tm thermal stability",
            "Raybould TAP / PSR polyreactivity screen",
        )
        rationale = (
            f"Single-domain VHH ({max_len} aa) expresses cleanly in E. coli periplasm/SHuffle "
            "(or mammalian CHO/HEK if human Fc-fused)."
        )
    elif ab_flag and n_chains >= 2:
        modality = "paired_antibody_fv_igg"
        primary = "mammalian_cho_hek"
        alts = ("oligo_pool_display",)
        cost_cls = "high"
        turnaround = "3_6_weeks"
        qc = (
            "Protein A/L titer & SDS-PAGE heavy/light pairing",
            "SEC-MALS aggregation / monomer %",
            "nanoDSF Tm & Tonset",
            "PSR / AC-SINS polyreactivity & viscosity (SFvCSP)",
            "SPR/BLI multi-cycle kinetics (ka, kd, KD)",
        )
        rationale = (
            f"Multi-chain antibody ({n_chains} chains, {total_len} aa total) requires mammalian "
            "CHO/HEK secretion for native disulfide pairing and Fc/Fv folding."
        )
    elif n_chains == 1 and 46 <= max_len <= 115:
        modality = "miniprotein_binder"
        primary = "oligo_pool_display" if n_cys <= 4 else "ecoli_soluble_expression"
        alts = ("ecoli_soluble_expression", "cell_free_ivtt")
        cost_cls = "low"
        turnaround = "1_2_weeks"
        qc = (
            "Oligo-pool twist/IDT synthesis (<=300 nt DNA fits 46-95 aa cleanly)",
            "Yeast surface display / FACS expression + binding sort OR E. coli soluble titer",
            "SEC monomer fraction & CD / nanoDSF Tm",
            "3D SAP aggregation & protease stability",
        )
        rationale = (
            f"Length {max_len} aa is beyond economical SPPS peptide synthesis (>45 aa) but ideal for "
            "pooled oligo DNA synthesis + yeast/phage display screening or direct E. coli expression."
        )
    else:
        modality = "globular_protein_or_complex"
        primary = "mammalian_cho_hek" if (n_nglyc > 0 or n_cys >= 6 or n_chains > 1) else "ecoli_soluble_expression"
        alts = ("cell_free_ivtt", "mammalian_cho_hek") if primary == "ecoli_soluble_expression" else ("ecoli_soluble_expression",)
        cost_cls = "high" if primary == "mammalian_cho_hek" else "medium"
        turnaround = "3_6_weeks" if primary == "mammalian_cho_hek" else "1_2_weeks"
        qc = (
            "Soluble expression titer & SDS-PAGE",
            "SEC-MALS oligomerization state",
            "nanoDSF Tm & functional activity/binding assay",
        )
        rationale = (
            f"Complex/globular construct ({n_chains} chain(s), {total_len} aa, {n_cys} Cys, "
            f"{n_nglyc} N-glyc motifs) routed to `{primary}`."
        )

    return AssayRoutingReport(
        modality=modality,
        n_chains=n_chains,
        chain_lengths=lengths,
        total_length=total_len,
        n_cysteines=n_cys,
        n_nglyc_motifs=n_nglyc,
        isoelectric_point=float(pi),
        primary_route=primary,
        alternative_routes=alts,
        cost_class=cost_cls,
        turnaround_class=turnaround,
        required_qc_checks=qc,
        warnings=tuple(warnings),
        rationale=rationale,
    )


# ---------------------------------------------------------------------------
# 1D + 3D Aggregation Propensity & Intrinsic Solubility (AGGRESCAN + CamSol + 3D SAP)
# ---------------------------------------------------------------------------

# Conchillo-Solé et al. (2007, BMC Bioinformatics) AGGRESCAN a3v/a4v aggregation propensity scale
_AGGRESCAN_A3V: dict[str, float] = {
    "I": 1.822, "F": 1.754, "V": 1.594, "L": 1.380, "Y": 1.159,
    "W": 1.037, "M": 0.910, "C": 0.604, "A": -0.036, "T": -0.159,
    "S": -0.294, "G": -0.535, "Q": -1.231, "N": -1.302, "H": -1.033,
    "E": -1.412, "K": -0.931, "R": -1.240, "D": -1.836, "P": -0.334,
}
_AGGRESCAN_HOTSPOT_THRESHOLD: float = -0.02

# Sormanni et al. (2015, J. Mol. Biol.) CamSol-style intrinsic solubility & gatekeeper contribution
_CAMSOL_INTRINSIC: dict[str, float] = {
    "D": 2.10, "E": 1.95, "K": 1.85, "R": 1.55, "P": 1.15,
    "N": 0.85, "Q": 0.75, "S": 0.60, "G": 0.55, "H": 0.45,
    "T": 0.25, "A": -0.05, "C": -0.65, "M": -0.95, "Y": -1.15,
    "W": -1.45, "L": -1.55, "V": -1.65, "F": -1.85, "I": -1.95,
}
_GATEKEEPER_AAS: frozenset[str] = frozenset({"K", "R", "D", "E", "P"})


@dataclass(frozen=True)
class AggregationHotspot:
    """Contiguous sequence Aggregation-Prone Region (APR) with optional 3D surface exposure."""

    chain_id: str
    start_pos: int  # 1-based within chain
    end_pos: int  # 1-based inclusive
    motif: str
    mean_a4v: float
    peak_a4v: float
    has_gatekeeper_flanks: bool
    is_surface_exposed_3d: bool | None = None
    suggested_rescue_mutations: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        return {
            "chain_id": self.chain_id,
            "start_pos": self.start_pos,
            "end_pos": self.end_pos,
            "motif": self.motif,
            "mean_a4v": round(self.mean_a4v, 3),
            "peak_a4v": round(self.peak_a4v, 3),
            "has_gatekeeper_flanks": self.has_gatekeeper_flanks,
            "is_surface_exposed_3d": self.is_surface_exposed_3d,
            "suggested_rescue_mutations": list(self.suggested_rescue_mutations),
        }


@dataclass(frozen=True)
class AggregationReport:
    """Combined 1D biophysical (AGGRESCAN a4v + CamSol solubility) & optional 3D SAP aggregation report."""

    n_residues: int
    na4vss: float  # AGGRESCAN normalized aggregation propensity (100 * sum(a4v) / N; > 0 = aggregation-prone)
    camsol_intrinsic_score: float  # CamSol-style intrinsic solubility (> +0.5 soluble, < -0.5 insoluble)
    net_charge_per_residue: float
    hydrophobic_fraction: float
    n_aprs: int
    n_exposed_aprs: int
    aprs: tuple[AggregationHotspot, ...]
    sap_positive_sum_5a: float | None = None
    sap_max_5a: float | None = None
    risk_verdict: Literal["low_risk", "moderate_risk", "high_aggregation_risk"] = "low_risk"
    warnings: tuple[str, ...] = ()
    provenance: object | None = None

    def to_dict(self) -> dict[str, object]:
        from demotic.core.provenance import ProvenanceStamp

        return {
            "n_residues": self.n_residues,
            "na4vss": round(self.na4vss, 2),
            "camsol_intrinsic_score": round(self.camsol_intrinsic_score, 3),
            "net_charge_per_residue": round(self.net_charge_per_residue, 4),
            "hydrophobic_fraction": round(self.hydrophobic_fraction, 4),
            "n_aprs": self.n_aprs,
            "n_exposed_aprs": self.n_exposed_aprs,
            "sap_positive_sum_5a": (
                None if self.sap_positive_sum_5a is None else round(self.sap_positive_sum_5a, 3)
            ),
            "sap_max_5a": None if self.sap_max_5a is None else round(self.sap_max_5a, 4),
            "risk_verdict": self.risk_verdict,
            "warnings": list(self.warnings),
            "aprs": [a.to_dict() for a in self.aprs],
            "provenance": (
                self.provenance.to_dict() if isinstance(self.provenance, ProvenanceStamp) else None
            ),
        }


def compute_aggregation_propensity(
    target: Pose | str,
    *,
    window: int = 5,
    ph: float = 7.4,
    min_apr_length: int = 5,
) -> AggregationReport:
    """Compute sequence-level AGGRESCAN a4v + CamSol intrinsic solubility + optional 3D SAP exposure.

    Works directly on raw amino-acid sequences (pre-folding triage) AND fuses with 3D Chennamsetty
    SAP + FreeSASA exposure when passed a ``Pose`` so buried hydrophobic cores are distinguished
    from dangerous surface-exposed aggregation-prone regions (APRs).
    """
    from demotic.core.provenance import capture_provenance, hash_payload, hash_pose

    w = max(3, int(window))
    if w % 2 == 0:
        w += 1
    half = w // 2

    chain_seqs: list[tuple[str, str]] = []
    pose_obj: Pose | None = None
    sap_pos_sum: float | None = None
    sap_max: float | None = None
    exposed_by_chain_pos: dict[tuple[str, int], bool] = {}
    labels_by_chain_pos: dict[tuple[str, int], str] = {}

    if isinstance(target, Pose):
        pose_obj = target
        for ch in target.chains:
            chain_seqs.append((ch, target.sequence(ch)))
        dev = compute_developability(target, ph=ph)
        sap_pos_sum = dev.sap_positive_sum_5a
        sap_max = dev.sap_max_5a
        sasa_vals = compute_sasa(target).per_residue
        pos_counter: dict[str, int] = {}
        for r in target.residues:
            if not r.is_polymer:
                continue
            pos_counter[r.chain_id] = pos_counter.get(r.chain_id, 0) + 1
            p1 = pos_counter[r.chain_id]
            exposed_by_chain_pos[(r.chain_id, p1)] = float(sasa_vals[r.index]) >= 30.0
            labels_by_chain_pos[(r.chain_id, p1)] = r.pdb_label
    else:
        raw = str(target).strip()
        if not raw:
            raise ValueError("compute_aggregation_propensity requires a non-empty sequence or Pose.")
        for idx, seg in enumerate(raw.split("/")):
            s = "".join(c for c in seg.strip().upper() if c.isalpha())
            if s:
                chain_seqs.append((chr(ord("A") + (idx % 26)), s))

    if not chain_seqs:
        raise ValueError("No valid amino-acid sequence found.")

    all_a4v: list[float] = []
    all_camsol: list[float] = []
    aprs: list[AggregationHotspot] = []
    total_len = 0
    total_hydro = 0
    hydro_set = {"I", "L", "V", "F", "W", "Y", "M", "C"}

    for ch_id, seq in chain_seqs:
        n = len(seq)
        total_len += n
        total_hydro += sum(1 for c in seq if c in hydro_set)
        raw_a3v = np.array([_AGGRESCAN_A3V.get(c, 0.0) for c in seq], dtype=np.float64)
        raw_cs = np.array([_CAMSOL_INTRINSIC.get(c, 0.0) for c in seq], dtype=np.float64)

        a4v = np.zeros(n, dtype=np.float64)
        cs_win = np.zeros(n, dtype=np.float64)
        for i in range(n):
            lo = max(0, i - half)
            hi = min(n, i + half + 1)
            a4v[i] = float(np.mean(raw_a3v[lo:hi]))
            # CamSol-style local solubility + gatekeeper flanking bonus (Sormanni et al. 2015)
            gk_bonus = 0.0
            for offset in (-2, -1, 1, 2):
                j = i + offset
                if 0 <= j < n and seq[j] in _GATEKEEPER_AAS:
                    gk_bonus += 0.18 if abs(offset) == 1 else 0.09
            cs_win[i] = float(np.mean(raw_cs[lo:hi])) + gk_bonus

        all_a4v.extend(a4v.tolist())
        all_camsol.extend(cs_win.tolist())

        # Detect contiguous Aggregation-Prone Regions (APRs): a4v > threshold for >= min_apr_length
        i = 0
        while i < n:
            if a4v[i] > _AGGRESCAN_HOTSPOT_THRESHOLD:
                j = i
                while j < n and a4v[j] > _AGGRESCAN_HOTSPOT_THRESHOLD:
                    j += 1
                if (j - i) >= min_apr_length:
                    motif = seq[i:j]
                    flank_l = seq[max(0, i - 2) : i]
                    flank_r = seq[j : min(n, j + 2)]
                    has_gk = any(c in _GATEKEEPER_AAS for c in flank_l + flank_r)
                    if pose_obj is not None:
                        exp_frac = sum(
                            1 for p1 in range(i + 1, j + 1) if exposed_by_chain_pos.get((ch_id, p1), False)
                        ) / max(j - i, 1)
                        is_exp: bool | None = exp_frac >= 0.40
                    else:
                        is_exp = None
                    # Suggest gatekeeper charge/proline rescue at peak aggregation position
                    peak_rel = int(np.argmax(a4v[i:j]))
                    peak_p1 = i + peak_rel + 1
                    lbl = labels_by_chain_pos.get((ch_id, peak_p1), f"{ch_id}:{peak_p1}")
                    rescues = (f"{lbl}->{gk}" for gk in ("K", "E", "D"))
                    aprs.append(
                        AggregationHotspot(
                            chain_id=ch_id,
                            start_pos=i + 1,
                            end_pos=j,
                            motif=motif,
                            mean_a4v=float(np.mean(a4v[i:j])),
                            peak_a4v=float(np.max(a4v[i:j])),
                            has_gatekeeper_flanks=has_gk,
                            is_surface_exposed_3d=is_exp,
                            suggested_rescue_mutations=tuple(rescues),
                        )
                    )
                i = j
            else:
                i += 1

    na4vss = float(100.0 * np.mean(all_a4v))
    camsol_score = float(np.mean(all_camsol))
    net_q = compute_net_charge([s for _, s in chain_seqs], ph=ph)
    ncpr = float(net_q / max(total_len, 1))
    hydro_frac = float(total_hydro / max(total_len, 1))
    n_exposed_aprs = sum(1 for a in aprs if a.is_surface_exposed_3d is True)

    warnings: list[str] = []
    if abs(ncpr) < 0.02 and total_len <= 100:
        warnings.append(
            f"Near-neutral net charge per residue (NCPR={ncpr:+.3f} at pH {ph}); disulfide-free "
            "miniproteins near pI are prone to self-association."
        )
    if n_exposed_aprs > 0:
        warnings.append(
            f"{n_exposed_aprs} surface-exposed APR(s) detected in 3D; introduce gatekeeper K/E/D flanks or disrupt peak hydrophobic residue."
        )
    elif pose_obj is None and len(aprs) >= 2:
        warnings.append(
            f"{len(aprs)} sequence APR(s) detected; verify 3D surface exposure after folding (buried core APRs may be benign)."
        )
    if sap_max is not None and sap_max > 0.35:
        warnings.append(f"High 3D SAP peak ({sap_max:.3f} > 0.35) indicates exposed hydrophobic patch.")

    if (
        (n_exposed_aprs >= 2)
        or (na4vss > 5.0 and camsol_score < -0.5)
        or (sap_pos_sum is not None and sap_pos_sum > 80.0)
    ):
        verdict: Literal["low_risk", "moderate_risk", "high_aggregation_risk"] = "high_aggregation_risk"
    elif (
        n_exposed_aprs >= 1
        or len(aprs) >= 2
        or camsol_score < 0.0
        or (sap_max is not None and sap_max > 0.35)
    ):
        verdict = "moderate_risk"
    else:
        verdict = "low_risk"

    prov = capture_provenance(
        input_sha256=hash_pose(pose_obj) if pose_obj is not None else hash_payload(chain_seqs),
        parameters={"window": w, "ph": ph, "has_3d_pose": pose_obj is not None},
    )
    return AggregationReport(
        n_residues=total_len,
        na4vss=na4vss,
        camsol_intrinsic_score=camsol_score,
        net_charge_per_residue=ncpr,
        hydrophobic_fraction=hydro_frac,
        n_aprs=len(aprs),
        n_exposed_aprs=n_exposed_aprs,
        aprs=tuple(aprs),
        sap_positive_sum_5a=sap_pos_sum,
        sap_max_5a=sap_max,
        risk_verdict=verdict,
        warnings=tuple(warnings),
        provenance=prov,
    )
