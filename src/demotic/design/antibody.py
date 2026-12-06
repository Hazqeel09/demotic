"""First-class Antibody / Nanobody (VHH) Annotation, Germinal Paratope-Epitope Physics & TAP Profiling.

Unifies and surpasses PyRosetta's ``AntibodyInfo`` and OpenGerminal's multi-tool biophysical stack
in a single GPU/C++-backed, zero-external-glue Demotic module:

1. **Structure- & Anchor-Grounded IMGT Variable-Domain Annotation** (Lefranc et al. 2003,
   *Dev. Comp. Immunol.*):
   - Identifies the 4 invariant vertebrate Ig V-domain structural anchors (``Cys23``, ``Trp41``,
     ``Cys104``, ``Trp/Phe118`` J-motif ``[WF]G.G``) and verifies the conserved intra-domain
     ``Cys23-Cys104`` disulfide bridge in 3D coordinates.
   - Automatically classifies ``VH``, ``VHH`` (camelid FR2 hydrophilic hallmark motif:
     F37/Y37, E44/Q44, R45, G47/F47/L47), ``VL_kappa``, ``VL_lambda``, or ``non_antibody``.
   - Exposes composable ``CDRSelector`` inheriting ``ResidueSelector`` (full ``& | ~ -`` algebra).
2. **Germinal / OpenGerminal Paratope & Structural Physics Audits**:
   - **Paratope-Mediated Binding Fraction**: exact fraction of binder–antigen contacts mediated
     by CDR loops vs non-specific framework sticking, plus per-CDR (CDR1/CDR2/CDR3) contact counts.
   - **CDR Helical-Collapse Guard**: measures alpha-helix fraction inside CDR loops (especially
     CDR-H3) via P-SEA secondary structure — catches unnatural helical collapse common in
     hallucinated/gradient-designed antibodies (Germinal, Stanford/Arc 2025).
   - **General Epitope-Targeting Audit** (``analyze_epitope_targeting``): exact heavy-atom
     contact recall, precision, F1, contacted vs missed target hotspot residues, and off-epitope
     drift detection (works for antibodies, nanobodies, miniproteins, AND peptides!).
3. **TAP Clinical-Stage Therapeutic Antibody Profiling** (Raybould et al. 2019, *PNAS*):
   - Computes total CDR length, CDR-vicinity surface hydrophobic patches (PSH), positive charge
     patches (PPC), negative charge patches (PNC), Fv charge symmetry (SFvCSP for paired VH+VL),
     Clinical-Stage Therapeutic Green/Amber/Red flags, and 3D-exposed CDR chemical liabilities
     (N-glycosylation, deamidation, isomerization, oxidation, unpaired cysteines inside the paratope).
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np
from scipy.spatial import cKDTree

from demotic.analysis.interactions import find_disulfides, find_salt_bridges
from demotic.analysis.metrics import compute_per_residue_secondary_structure
from demotic.analysis.surface import compute_sasa
from demotic.core.adapters import PredictedComplex
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import parse_epitope_spec, residue_charge_at_ph
from demotic.design.developability import (
    ChemicalLiability,
    compute_developability,
)
from demotic.selectors.selectors import ResidueSelector
from demotic.types import AA3_TO_AA1

DomainType = Literal["VH", "VHH", "VL_kappa", "VL_lambda", "non_antibody"]
CDRRegionName = Literal["FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4"]
TAPFlag = Literal["green", "amber", "red"]

# Normalize protonated / disulfide / variant residue names to canonical 1-letter codes
_EXTENDED_AA3_TO_AA1: dict[str, str] = {
    **AA3_TO_AA1,
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "HSD": "H",
    "HSE": "H",
    "HSP": "H",
    "CYX": "C",
    "CYM": "C",
    "ASH": "D",
    "GLH": "E",
    "LYN": "K",
    "MSE": "M",
}

# Kyte & Doolittle (1982) hydrophobicity scale shifted to [0, 1] for TAP-style PSH patch scoring
_KYTE_DOOLITTLE: dict[str, float] = {
    "ILE": 4.5, "VAL": 4.2, "LEU": 3.8, "PHE": 2.8, "CYS": 2.5,
    "MET": 1.9, "ALA": 1.8, "GLY": -0.4, "THR": -0.7, "SER": -0.8,
    "TRP": -0.9, "TYR": -1.3, "PRO": -1.6, "HIS": -3.2, "GLU": -3.5,
    "GLN": -3.5, "ASP": -3.5, "ASN": -3.5, "LYS": -3.9, "ARG": -4.5,
}

# Tien et al. (2013, PLoS ONE) empirical max total (backbone + sidechain) SASA in Gly-X-Gly tripeptides (A^2)
# Matches FreeSASA per-residue total SASA cleanly without inflating Glycine or small-sidechain RSAs.
_REF_TOTAL_SASA_TIEN: dict[str, float] = {
    "ALA": 129.0, "ARG": 274.0, "ASN": 195.0, "ASP": 193.0, "CYS": 167.0,
    "GLN": 225.0, "GLU": 223.0, "GLY": 104.0, "HIS": 224.0, "ILE": 197.0,
    "LEU": 201.0, "LYS": 236.0, "MET": 224.0, "PHE": 240.0, "PRO": 159.0,
    "SER": 155.0, "THR": 172.0, "TRP": 285.0, "TYR": 263.0, "VAL": 174.0,
}

# J-motif at start of FR4 (IMGT 118-121): canonical [WF]G.G plus camelid/engineered [WFRY]G.[GAS]
_J_MOTIF_RE = re.compile(r"[WFRY]G[A-Z][GAS]")


def _pose_aa1_for_residue(res_name: str) -> str:
    base = re.split(r"[:_]", res_name.strip().upper(), maxsplit=1)[0]
    return _EXTENDED_AA3_TO_AA1.get(base, "X")


def _heavy_atom_coords_and_res_idx(pose: Pose) -> tuple[np.ndarray, np.ndarray]:
    arr = pose.to_atom_array()
    lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    heavy = arr[~np.isin(arr.element, ["H", "D"])]
    coords: list[np.ndarray] = []
    res_idx: list[int] = []
    for ch, rnum, ic, xyz in zip(
        heavy.chain_id, heavy.res_id, heavy.ins_code, heavy.coord, strict=True
    ):
        idx = lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if idx is not None:
            coords.append(xyz)
            res_idx.append(idx)
    if not coords:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.int64)
    return np.asarray(coords, dtype=np.float64), np.asarray(res_idx, dtype=np.int64)


def _ca_coords_by_res_idx(pose: Pose) -> dict[int, np.ndarray]:
    arr = pose.to_atom_array()
    lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    ca = arr[arr.atom_name == "CA"]
    out: dict[int, np.ndarray] = {}
    for ch, rnum, ic, xyz in zip(ca.chain_id, ca.res_id, ca.ins_code, ca.coord, strict=True):
        idx = lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if idx is not None:
            out[idx] = np.asarray(xyz, dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# 1. IMGT Variable-Domain Annotation & CDRSelector
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AntibodyChainAnnotation:
    """IMGT-grounded structural annotation of an immunoglobulin variable domain (VH/VHH/VL)."""

    chain_id: str
    domain_type: DomainType
    is_antibody: bool
    sequence: str
    # 0-based Pose residue indices for each IMGT region
    region_indices: dict[CDRRegionName, tuple[int, ...]]
    region_sequences: dict[CDRRegionName, str]
    region_pdb_labels: dict[CDRRegionName, tuple[str, ...]]
    # Anchor Pose indices (None when non_antibody)
    cys23_index: int | None = None
    trp41_index: int | None = None
    cys104_index: int | None = None
    j118_index: int | None = None
    disulfide_verified_3d: bool = False
    vhh_hallmark_score: int = 0  # count of camelid FR2 hydrophilic hallmark residues (0..4)
    cdr_lengths: dict[str, int] = field(default_factory=dict)

    @property
    def all_cdr_indices(self) -> tuple[int, ...]:
        return (
            self.region_indices.get("CDR1", ())
            + self.region_indices.get("CDR2", ())
            + self.region_indices.get("CDR3", ())
        )

    @property
    def all_framework_indices(self) -> tuple[int, ...]:
        return (
            self.region_indices.get("FR1", ())
            + self.region_indices.get("FR2", ())
            + self.region_indices.get("FR3", ())
            + self.region_indices.get("FR4", ())
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "chain_id": self.chain_id,
            "domain_type": self.domain_type,
            "is_antibody": self.is_antibody,
            "disulfide_verified_3d": self.disulfide_verified_3d,
            "vhh_hallmark_score": self.vhh_hallmark_score,
            "cdr_lengths": dict(self.cdr_lengths),
            "region_sequences": dict(self.region_sequences),
            "region_pdb_labels": {k: list(v) for k, v in self.region_pdb_labels.items()},
        }


def annotate_antibody_chain(pose: Pose, chain_id: str) -> AntibodyChainAnnotation:
    """Annotate IMGT FR1–4 and CDR1–3 regions for a single chain using conserved anchors & 3D geometry.

    Implements the IMGT unique numbering structural anchor system (Lefranc et al. 2003):
    - ``Cys23`` (1st-CYS, end of FR1) paired in 3D with ``Cys104`` (2nd-CYS, end of FR3)
    - ``Trp41`` (CONSERVED-TRP in FR2, 10–19 residues downstream of ``Cys23``)
    - ``Trp118`` / ``Phe118`` (start of FR4 ``[WF]G.G`` J-motif, 4–38 residues downstream of ``Cys104``)

    Exact IMGT loop boundaries relative to anchors:
    - ``FR1``: ``0 .. cys23 + 3`` (IMGT 1–26; Cys23 is IMGT 23, +3 covers 24–26)
    - ``CDR1``: ``cys23 + 4 .. trp41 - 3`` (IMGT 27–38; Trp41 is IMGT 41, FR2 starts at 39 = trp41-2)
    - ``FR2``: ``trp41 - 2 .. trp41 + 14`` (IMGT 39–55; 17 conserved residues in FR2)
    - ``CDR2``: ``trp41 + 15 .. cys104 - 39`` (IMGT 56–65; FR3 spans 39 conserved residues 66–104;
      clamped safely to ``[trp41 + 15, cys104 - 30]`` for frameworks with 1–2 residue FR3 indels)
    - ``FR3``: ``cdr2_end .. cys104`` (IMGT 66–104 inclusive)
    - ``CDR3``: ``cys104 + 1 .. j118 - 1`` (IMGT 105–117+, handles arbitrary VHH/VH CDR-H3 lengths)
    - ``FR4``: ``j118 .. end_of_v_domain`` (IMGT 118–128)
    """
    chain_residues = [r for r in pose.residues if r.chain_id == chain_id and r.is_polymer]
    if not chain_residues:
        raise ValueError(f"Chain {chain_id!r} not found or has no polymer residues in Pose.")

    seq = "".join(_pose_aa1_for_residue(r.res_name) for r in chain_residues)
    n = len(seq)
    empty_idx: dict[CDRRegionName, tuple[int, ...]] = {
        k: () for k in ("FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4")
    }
    empty_seq: dict[CDRRegionName, str] = dict.fromkeys(empty_idx, "")
    empty_lbl: dict[CDRRegionName, tuple[str, ...]] = dict.fromkeys(empty_idx, ())

    if n < 85:
        return AntibodyChainAnnotation(
            chain_id=chain_id,
            domain_type="non_antibody",
            is_antibody=False,
            sequence=seq,
            region_indices=empty_idx,
            region_sequences=empty_seq,
            region_pdb_labels=empty_lbl,
        )

    # Disulfide pairs (0-based Pose indices) & CA coordinates for 3D anchor verification
    disulfide_pairs: set[tuple[int, int]] = set()
    for bond in find_disulfides(pose):
        disulfide_pairs.add((bond.res_i, bond.res_j))
        disulfide_pairs.add((bond.res_j, bond.res_i))
    ca_coords = _ca_coords_by_res_idx(pose)

    # Search for best valid (cys23, trp41, cys104, j118) anchor quartet within first 185 aa (accommodates N-tags)
    v_limit = min(n, 185)
    cys_positions = [i for i in range(v_limit) if seq[i] == "C"]
    trp_positions = [i for i in range(v_limit) if seq[i] == "W"]
    j_positions = [m.start() for m in _J_MOTIF_RE.finditer(seq[:v_limit])]

    best_score = -1e9
    best_quad: tuple[int, int, int, int, bool] | None = None

    for c1 in cys_positions:
        # Support N-terminally truncated crystals (c1 >= 5) AND N-terminal affinity tags (c1 <= 55)
        if not (5 <= c1 <= 55):
            continue
        for w1 in trp_positions:
            dcw = w1 - c1
            if not (10 <= dcw <= 20):
                continue
            for c2 in cys_positions:
                dwc = c2 - w1
                if not (45 <= dwc <= 68):
                    continue
                pose_c1 = chain_residues[c1].index
                pose_c2 = chain_residues[c2].index
                is_ss = (pose_c1, pose_c2) in disulfide_pairs
                ca_dist = float("inf")
                if pose_c1 in ca_coords and pose_c2 in ca_coords:
                    ca_dist = float(np.linalg.norm(ca_coords[pose_c1] - ca_coords[pose_c2]))
                # Real Ig V-domain Cys23-Cys104 CA-CA distance is ~6.0-7.4 A
                if not is_ss and ca_dist > 9.0:
                    continue
                for j1 in j_positions:
                    dcj = j1 - c2
                    if not (5 <= dcj <= 38):
                        continue
                    j_motif = seq[j1 : j1 + 4]
                    score = 0.0
                    if is_ss:
                        score += 50.0
                    elif ca_dist <= 7.8:
                        score += 30.0
                    # Prefer canonical spacing: c1~21-23, w1-c1~13-16, c2-w1~52-60
                    score -= 0.4 * abs(c1 - 22)
                    score -= 0.4 * abs(dcw - 15)
                    score -= 0.25 * abs(dwc - 56)
                    # Explicitly score FR4 J-motif so canonical terminal WGQG/FGQG beats an internal
                    # CDR3 motif (e.g. WGPG inside a long CDR3)!
                    if len(j_motif) == 4 and j_motif[0] in {"W", "F"} and j_motif[3] == "G":
                        score += 14.0
                        if j_motif[2] in {"Q", "K", "R", "A", "T", "S"}:
                            score += 4.0
                    # FR4 canonical beta-strand downstream residues (e.g. T.VTVSS / TKLTVL / TKVEIK)
                    fr4_tail = seq[j1 + 4 : min(n, j1 + 12)]
                    if "T" in fr4_tail[:3]:
                        score += 6.0
                    if any(tok in fr4_tail for tok in ("TVS", "VTV", "LEI", "VEI", "LTV", "KLE", "KVE")):
                        score += 10.0
                    # Slight preference for downstream terminal J-motif over early internal hit when tied
                    score += 0.15 * min(dcj, 24)
                    # Bonus for canonical YY/YF before Cys104 (IMGT 102-103)
                    if c2 >= 2 and seq[c2 - 2] in {"Y", "F"} and seq[c2 - 1] in {"Y", "F", "H"}:
                        score += 12.0
                    # Bonus for canonical Q/R after Trp41 (IMGT 42-43)
                    if w1 + 3 < n and "Q" in seq[w1 + 1 : w1 + 4]:
                        score += 6.0
                    if score > best_score:
                        best_score = score
                        best_quad = (c1, w1, c2, j1, is_ss or ca_dist <= 7.8)

    if best_quad is None:
        return AntibodyChainAnnotation(
            chain_id=chain_id,
            domain_type="non_antibody",
            is_antibody=False,
            sequence=seq,
            region_indices=empty_idx,
            region_sequences=empty_seq,
            region_pdb_labels=empty_lbl,
        )

    c1, w1, c2, j1, ss_verified = best_quad

    # Compute exact IMGT region slices (0-based within chain_residues)
    # FR1: 0 .. c1 + 3 (IMGT 1-26)
    fr1_end = min(c1 + 4, w1 - 2)
    # FR2 starts at IMGT 39 = w1 - 2; spans 17 residues (IMGT 39-55 -> w1 - 2 .. w1 + 14)
    fr2_start = max(fr1_end + 1, w1 - 2)
    fr2_end = min(w1 + 15, c2 - 32)
    # CDR2 starts at IMGT 56 = fr2_end; FR3 spans 39 conserved residues (IMGT 66-104)
    # For VL chains, IMGT FR3 (66-104) is typically 36-38 residues; for VH/VHH it is 38-39.
    j_char = seq[j1]
    expected_fr3_len = 38 if j_char == "W" else 36
    cdr2_end = c2 - expected_fr3_len + 1
    # Guard CDR2 length to physiological IMGT bounds (3..12 aa)
    cdr2_end = max(fr2_end + 3, min(cdr2_end, fr2_end + 12))
    cdr2_end = min(cdr2_end, c2 - 25)
    # FR4 extends up to 11 residues from j118 (IMGT 118-128)
    fr4_end = min(n, j1 + 11)

    slices: dict[CDRRegionName, tuple[int, int]] = {
        "FR1": (0, fr1_end),
        "CDR1": (fr1_end, fr2_start),
        "FR2": (fr2_start, fr2_end),
        "CDR2": (fr2_end, cdr2_end),
        "FR3": (cdr2_end, c2 + 1),
        "CDR3": (c2 + 1, j1),
        "FR4": (j1, fr4_end),
    }

    reg_indices: dict[CDRRegionName, tuple[int, ...]] = {}
    reg_seqs: dict[CDRRegionName, str] = {}
    reg_lbls: dict[CDRRegionName, tuple[str, ...]] = {}
    for rname, (lo, hi) in slices.items():
        lo_c, hi_c = max(0, lo), max(lo, min(n, hi))
        sub = chain_residues[lo_c:hi_c]
        reg_indices[rname] = tuple(r.index for r in sub)
        reg_seqs[rname] = seq[lo_c:hi_c]
        reg_lbls[rname] = tuple(r.pdb_label for r in sub)

    # Classify VH vs VHH vs VL_kappa vs VL_lambda
    # Camelid VHH FR2 hallmark tetrad relative to Trp41 (IMGT 41):
    #   IMGT 42 (w1+1): F or Y (vs V/I in VH)
    #   IMGT 49 (w1+8): E or Q (vs G in VH)
    #   IMGT 50 (w1+9): R or C (vs L in VH)
    #   IMGT 52 (w1+11): F, G, L, or W (specifically F/G/S/A instead of conserved W/L in VH)
    vhh_score = 0
    if j_char == "W":
        if w1 + 1 < n and seq[w1 + 1] in {"F", "Y"}:
            vhh_score += 1
        if w1 + 8 < n and seq[w1 + 8] in {"E", "Q"}:
            vhh_score += 1
        if w1 + 9 < n and seq[w1 + 9] in {"R", "C"}:
            vhh_score += 1
        if w1 + 11 < n and seq[w1 + 11] in {"F", "G", "A", "S", "L"}:
            vhh_score += 1
        domain_type: DomainType = "VHH" if vhh_score >= 2 else "VH"
    else:
        # Light chain (Phe118 J-motif): distinguish kappa vs lambda via FR4 & FR1 motifs
        fr4_seq = reg_seqs["FR4"]
        if any(tok in fr4_seq for tok in ("KLE", "KVE", "RLE", "TKL", "TKV")):
            domain_type = "VL_kappa"
        elif any(tok in fr4_seq for tok in ("TVL", "KLT", "QLT", "VLG")):
            domain_type = "VL_lambda"
        else:
            # Fallback: VL_kappa almost always has I/V at FR1+1 and Q at FR2+1
            domain_type = "VL_kappa" if (len(seq) > 4 and seq[1] in {"I", "V"}) else "VL_lambda"

    cdr_lengths = {
        "CDR1": len(reg_indices["CDR1"]),
        "CDR2": len(reg_indices["CDR2"]),
        "CDR3": len(reg_indices["CDR3"]),
    }

    return AntibodyChainAnnotation(
        chain_id=chain_id,
        domain_type=domain_type,
        is_antibody=True,
        sequence=seq,
        region_indices=reg_indices,
        region_sequences=reg_seqs,
        region_pdb_labels=reg_lbls,
        cys23_index=chain_residues[c1].index,
        trp41_index=chain_residues[w1].index,
        cys104_index=chain_residues[c2].index,
        j118_index=chain_residues[j1].index,
        disulfide_verified_3d=ss_verified,
        vhh_hallmark_score=vhh_score,
        cdr_lengths=cdr_lengths,
    )


def annotate_antibody(
    pose: Pose,
    chains: Sequence[str] | None = None,
) -> dict[str, AntibodyChainAnnotation]:
    """Annotate all (or selected) polymer chains in ``pose`` for IMGT VH/VHH/VL domains."""
    target_chains = list(chains) if chains is not None else list(pose.chains)
    return {ch: annotate_antibody_chain(pose, ch) for ch in target_chains}


class CDRSelector(ResidueSelector):
    """Composable ``ResidueSelector`` selecting antibody/nanobody IMGT CDR (or FR) regions.

    Supports full boolean selector algebra (``&``, ``|``, ``~``, ``-``), e.g.::

        paratope_h3 = CDRSelector(chains="B", regions=("CDR3",)) & InterfaceSelector("AB_C")
        editable_cdrs = CDRSelector(regions=("CDR1", "CDR2", "CDR3"))
    """

    def __init__(
        self,
        chains: str | Sequence[str] | None = None,
        *,
        regions: Sequence[CDRRegionName] = ("CDR1", "CDR2", "CDR3"),
    ) -> None:
        if chains is None:
            self.chains: tuple[str, ...] | None = None
        elif isinstance(chains, str):
            self.chains = (chains,)
        else:
            self.chains = tuple(str(c) for c in chains)
        valid = {"FR1", "CDR1", "FR2", "CDR2", "FR3", "CDR3", "FR4"}
        bad = [r for r in regions if r not in valid]
        if bad:
            raise ValueError(f"Invalid IMGT region(s) {bad}; expected subset of {sorted(valid)}.")
        self.regions = tuple(regions)

    def apply(self, pose: Pose) -> np.ndarray:
        out = np.zeros(pose.n_residues, dtype=bool)
        ann = annotate_antibody(pose, chains=self.chains)
        for info in ann.values():
            if not info.is_antibody:
                continue
            for rname in self.regions:
                for idx in info.region_indices.get(rname, ()):
                    out[idx] = True
        return out


# ---------------------------------------------------------------------------
# 2. General Epitope-Targeting Audit (works for antibodies AND all binders)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpitopeTargetingReport:
    """Quantitative verification that a designed binder actually contacts the requested target epitope."""

    binder_chains: tuple[str, ...]
    target_chains: tuple[str, ...]
    contact_cutoff_A: float
    requested_epitope: tuple[str, ...]
    contacted_target_residues: tuple[str, ...]
    contacted_epitope_residues: tuple[str, ...]
    missed_epitope_residues: tuple[str, ...]
    off_epitope_contacted_residues: tuple[str, ...]
    epitope_recall: float  # |contacted & requested| / |requested|
    epitope_precision: float  # |contacted & requested| / |contacted|
    epitope_f1: float
    min_distance_to_epitope_A: float
    on_epitope: bool
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "binder_chains": list(self.binder_chains),
            "target_chains": list(self.target_chains),
            "contact_cutoff_A": self.contact_cutoff_A,
            "requested_epitope": list(self.requested_epitope),
            "contacted_target_residues": list(self.contacted_target_residues),
            "contacted_epitope_residues": list(self.contacted_epitope_residues),
            "missed_epitope_residues": list(self.missed_epitope_residues),
            "off_epitope_contacted_residues": list(self.off_epitope_contacted_residues),
            "epitope_recall": round(self.epitope_recall, 4),
            "epitope_precision": round(self.epitope_precision, 4),
            "epitope_f1": round(self.epitope_f1, 4),
            "min_distance_to_epitope_A": (
                None
                if not np.isfinite(self.min_distance_to_epitope_A)
                else round(self.min_distance_to_epitope_A, 3)
            ),
            "on_epitope": self.on_epitope,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def analyze_epitope_targeting(
    pose: Pose | PredictedComplex,
    binder_chains: str | Sequence[str],
    target_chains: str | Sequence[str],
    target_epitope: Sequence[str],
    *,
    contact_cutoff: float = 4.5,
    min_recall_for_on_epitope: float = 0.25,
) -> EpitopeTargetingReport:
    """Measure exact heavy-atom epitope contact recall, precision, F1, and off-epitope drift.

    Works identically for antibodies, nanobodies, miniproteins, cyclic peptides, or general complexes.
    """
    actual_pose = pose.pose if isinstance(pose, PredictedComplex) else pose
    b_chains = (binder_chains,) if isinstance(binder_chains, str) else tuple(binder_chains)
    t_chains = (target_chains,) if isinstance(target_chains, str) else tuple(target_chains)
    if not target_epitope:
        raise ValueError("target_epitope must contain at least one residue PDB label (e.g. 'C:45').")

    res_by_idx = {r.index: r for r in actual_pose.residues}
    b_set = set(b_chains)
    t_set = set(t_chains)

    # Expand range & insertion-code specifiers via shared Layer-1 parser ('C:45-50', 'H:100A-100E', 'H:-5-10')
    ep_res_mask = parse_epitope_spec(actual_pose, target_epitope)
    requested_indices = {int(i) for i in np.flatnonzero(ep_res_mask)}
    requested_labels = [res_by_idx[i].pdb_label for i in sorted(requested_indices)]

    coords, atom_res = _heavy_atom_coords_and_res_idx(actual_pose)
    b_mask = np.array([res_by_idx[int(i)].chain_id in b_set for i in atom_res], dtype=bool)
    t_mask = np.array([res_by_idx[int(i)].chain_id in t_set for i in atom_res], dtype=bool)
    ep_mask = np.array([int(i) in requested_indices for i in atom_res], dtype=bool)

    if not np.any(b_mask) or not np.any(t_mask):
        raise ValueError(
            f"No heavy atoms found for binder_chains={b_chains} or target_chains={t_chains}."
        )

    tree_b = cKDTree(coords[b_mask])
    tree_t = cKDTree(coords[t_mask])
    t_atom_res = atom_res[t_mask]
    hits = tree_b.query_ball_tree(tree_t, r=float(contact_cutoff))
    contacted_t_idx: set[int] = set()
    for nbrs in hits:
        for j in nbrs:
            contacted_t_idx.add(int(t_atom_res[j]))

    min_ep_dist = float("inf")
    if np.any(ep_mask):
        dists, _ = tree_b.query(coords[ep_mask], k=1)
        min_ep_dist = float(np.min(dists))

    contacted_t_labels = tuple(
        res_by_idx[i].pdb_label for i in sorted(contacted_t_idx)
    )
    contacted_ep = tuple(
        lbl for lbl in requested_labels if any(res_by_idx[i].pdb_label == lbl for i in contacted_t_idx)
    )
    missed_ep = tuple(lbl for lbl in requested_labels if lbl not in set(contacted_ep))
    off_ep = tuple(lbl for lbl in contacted_t_labels if lbl not in set(requested_labels))

    recall = len(contacted_ep) / max(len(requested_labels), 1)
    precision = len(contacted_ep) / max(len(contacted_t_labels), 1) if contacted_t_labels else 0.0
    f1 = (2.0 * recall * precision / (recall + precision)) if (recall + precision) > 0.0 else 0.0
    on_ep = (recall >= float(min_recall_for_on_epitope)) and (len(contacted_ep) >= 1)

    prov = capture_provenance(
        input_sha256=hash_pose(actual_pose),
        parameters={
            "binder_chains": list(b_chains),
            "target_chains": list(t_chains),
            "contact_cutoff": contact_cutoff,
            "n_requested_epitope": len(requested_labels),
        },
    )
    return EpitopeTargetingReport(
        binder_chains=b_chains,
        target_chains=t_chains,
        contact_cutoff_A=float(contact_cutoff),
        requested_epitope=tuple(requested_labels),
        contacted_target_residues=contacted_t_labels,
        contacted_epitope_residues=contacted_ep,
        missed_epitope_residues=missed_ep,
        off_epitope_contacted_residues=off_ep,
        epitope_recall=float(recall),
        epitope_precision=float(precision),
        epitope_f1=float(f1),
        min_distance_to_epitope_A=min_ep_dist,
        on_epitope=on_ep,
        provenance=prov,
    )


# ---------------------------------------------------------------------------
# 3. Full Antibody / VHH Paratope Physics & TAP Developability Report
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TAPProfile:
    """Raybould et al. (2019, PNAS) 5-metric Clinical-Stage Therapeutic Antibody Profile."""

    total_cdr_length: int
    total_cdr_length_flag: TAPFlag
    psh_cdr: float  # Patches of Surface Hydrophobicity in CDR vicinity
    psh_flag: TAPFlag
    ppc_cdr: float  # Patches of Positive Charge in CDR vicinity
    ppc_flag: TAPFlag
    pnc_cdr: float  # Patches of Negative Charge in CDR vicinity
    pnc_flag: TAPFlag
    sfvcsp: float | None  # Structural Fv Charge Symmetry Parameter (VH_charge * VL_charge); None for VHH
    sfvcsp_flag: TAPFlag | None
    n_red_flags: int
    n_amber_flags: int

    def to_dict(self) -> dict[str, object]:
        return {
            "total_cdr_length": self.total_cdr_length,
            "total_cdr_length_flag": self.total_cdr_length_flag,
            "psh_cdr": round(self.psh_cdr, 3),
            "psh_flag": self.psh_flag,
            "ppc_cdr": round(self.ppc_cdr, 3),
            "ppc_flag": self.ppc_flag,
            "pnc_cdr": round(self.pnc_cdr, 3),
            "pnc_flag": self.pnc_flag,
            "sfvcsp": None if self.sfvcsp is None else round(self.sfvcsp, 3),
            "sfvcsp_flag": self.sfvcsp_flag,
            "n_red_flags": self.n_red_flags,
            "n_amber_flags": self.n_amber_flags,
        }


@dataclass(frozen=True)
class AntibodyReport:
    """Comprehensive antibody / nanobody (VHH) structural, paratope, epitope, and TAP developability audit."""

    pose_name: str
    antibody_chains: tuple[str, ...]
    antigen_chains: tuple[str, ...]
    annotations: dict[str, AntibodyChainAnnotation]
    modality: Literal["Fv", "VHH", "VH_only", "VL_only", "multi_domain"]
    # Paratope-mediated binding physics (Germinal / OpenGerminal criteria)
    n_total_binder_contacts: int
    n_cdr_contacts: int
    n_framework_contacts: int
    cdr_contact_fraction: float  # fraction of heavy-atom contacts via CDRs (target >= 0.70)
    per_cdr_contacts: dict[str, int]  # e.g. {'B:CDR1': 4, 'B:CDR2': 8, 'B:CDR3': 18}
    paratope_residues: tuple[str, ...]
    # CDR secondary-structure collapse audit (Germinal alpha-helix guard)
    cdr_helix_fraction: float
    cdr3_helix_fraction: float
    cdr_helical_collapse_flag: bool
    # TAP clinical-stage developability + CDR-localized chemical liabilities
    tap: TAPProfile
    cdr_exposed_liabilities: tuple[ChemicalLiability, ...]
    # Optional epitope targeting verification
    epitope_report: EpitopeTargetingReport | None = None
    # Summary verdict
    warnings: tuple[str, ...] = ()
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "modality": self.modality,
            "antibody_chains": list(self.antibody_chains),
            "antigen_chains": list(self.antigen_chains),
            "annotations": {ch: a.to_dict() for ch, a in self.annotations.items()},
            "paratope": {
                "n_total_binder_contacts": self.n_total_binder_contacts,
                "n_cdr_contacts": self.n_cdr_contacts,
                "n_framework_contacts": self.n_framework_contacts,
                "cdr_contact_fraction": round(self.cdr_contact_fraction, 4),
                "per_cdr_contacts": dict(self.per_cdr_contacts),
                "paratope_residues": list(self.paratope_residues),
            },
            "cdr_secondary_structure": {
                "cdr_helix_fraction": round(self.cdr_helix_fraction, 4),
                "cdr3_helix_fraction": round(self.cdr3_helix_fraction, 4),
                "cdr_helical_collapse_flag": self.cdr_helical_collapse_flag,
            },
            "tap": self.tap.to_dict(),
            "cdr_exposed_liabilities": [liab.to_dict() for liab in self.cdr_exposed_liabilities],
            "epitope_report": self.epitope_report.to_dict() if self.epitope_report else None,
            "warnings": list(self.warnings),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }

    def to_markdown(self) -> str:
        lines = [
            f"# Demotic Antibody / VHH Audit: `{self.pose_name}` ({self.modality})",
            "",
            "## 1. IMGT Variable-Domain Annotation",
            "",
            "| Chain | Domain | 3D Disulfide | CDR1 | CDR2 | CDR3 |",
            "| :--- | :--- | :---: | :--- | :--- | :--- |",
        ]
        for ch, ann in self.annotations.items():
            lines.append(
                f"| `{ch}` | `{ann.domain_type}` | {'yes' if ann.disulfide_verified_3d else 'no'} | "
                f"`{ann.region_sequences.get('CDR1', '')}` ({ann.cdr_lengths.get('CDR1', 0)}) | "
                f"`{ann.region_sequences.get('CDR2', '')}` ({ann.cdr_lengths.get('CDR2', 0)}) | "
                f"`{ann.region_sequences.get('CDR3', '')}` ({ann.cdr_lengths.get('CDR3', 0)}) |"
            )

        lines.extend(
            [
                "",
                "## 2. Paratope & CDR Structural Physics",
                "",
                f"- **CDR-Mediated Contact Fraction:** `{100.0 * self.cdr_contact_fraction:.1f}%` "
                f"({self.n_cdr_contacts}/{self.n_total_binder_contacts} contacts; "
                f"framework={self.n_framework_contacts})",
                f"- **Per-CDR Contacts:** `{self.per_cdr_contacts}`",
                f"- **CDR Alpha-Helix Fraction:** `{100.0 * self.cdr_helix_fraction:.1f}%` "
                f"(CDR3: `{100.0 * self.cdr3_helix_fraction:.1f}%`, "
                f"collapse_flag=`{self.cdr_helical_collapse_flag}`)",
                "",
                "## 3. TAP Clinical-Stage Developability (Raybould et al. 2019)",
                "",
                f"- **Total CDR Length:** `{self.tap.total_cdr_length}` (`{self.tap.total_cdr_length_flag}`)",
                f"- **CDR Hydrophobic Patch (PSH):** `{self.tap.psh_cdr:.2f}` (`{self.tap.psh_flag}`)",
                f"- **CDR Positive Patch (PPC):** `{self.tap.ppc_cdr:.2f}` (`{self.tap.ppc_flag}`)",
                f"- **CDR Negative Patch (PNC):** `{self.tap.pnc_cdr:.2f}` (`{self.tap.pnc_flag}`)",
                f"- **Fv Charge Symmetry (SFvCSP):** `{self.tap.sfvcsp}` (`{self.tap.sfvcsp_flag}`)",
                f"- **3D-Exposed CDR Chemical Liabilities:** `{len(self.cdr_exposed_liabilities)}`",
            ]
        )
        if self.epitope_report is not None:
            ep = self.epitope_report
            lines.extend(
                [
                    "",
                    "## 4. Epitope-Targeting Audit",
                    "",
                    f"- **On-Epitope:** `{ep.on_epitope}` (Recall=`{ep.epitope_recall:.2f}`, "
                    f"Precision=`{ep.epitope_precision:.2f}`, F1=`{ep.epitope_f1:.2f}`)",
                    f"- **Contacted Hotspots:** `{', '.join(ep.contacted_epitope_residues) or 'none'}`",
                    f"- **Missed Hotspots:** `{', '.join(ep.missed_epitope_residues) or 'none'}`",
                ]
            )
        if self.warnings:
            lines.extend(["", "## Warnings", ""])
            for w in self.warnings:
                lines.append(f"- {w}")
        if self.provenance is not None:
            lines.extend(["", f"*Provenance: `{self.provenance.short_line()}`*"])
        return "\n".join(lines)


def _tap_flag_two_sided(
    val: float, red_lo: float, amber_lo: float, amber_hi: float, red_hi: float
) -> TAPFlag:
    if val < red_lo or val > red_hi:
        return "red"
    if val < amber_lo or val > amber_hi:
        return "amber"
    return "green"


def _tap_flag_upper(val: float, amber_hi: float, red_hi: float) -> TAPFlag:
    if val > red_hi:
        return "red"
    if val >= amber_hi:
        return "amber"
    return "green"


def _compute_tap_profile(
    pose: Pose,
    ab_annotations: dict[str, AntibodyChainAnnotation],
    *,
    ph: float = 7.4,
) -> TAPProfile:
    """Compute TAP (Raybould et al. 2019, PNAS) 5-metric profile on CDR vicinity surface."""
    ab_chains = list(ab_annotations.keys())
    ab_pose = pose.extract_chains(ab_chains, no_opt_h=True) if len(ab_chains) < len(pose.chains) else pose

    # Map original pose residue index -> ab_pose residue index
    ab_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in ab_pose.residues}
    orig_by_idx = {r.index: r for r in pose.residues}

    cdr_ab_indices: set[int] = set()
    total_cdr_len = 0
    vh_chains: list[str] = []
    vl_chains: list[str] = []
    for ch, ann in ab_annotations.items():
        if ann.domain_type in ("VH", "VHH"):
            vh_chains.append(ch)
        elif ann.domain_type in ("VL_kappa", "VL_lambda"):
            vl_chains.append(ch)
        for orig_i in ann.all_cdr_indices:
            total_cdr_len += 1
            r = orig_by_idx[orig_i]
            mapped = ab_lookup.get((r.chain_id, r.res_id, r.ins_code))
            if mapped is not None:
                cdr_ab_indices.add(mapped)

    # Compute per-residue SASA, salt-bridges, and heavy-atom coordinates on unbound antibody chains
    sasa_res = compute_sasa(ab_pose)
    per_res_sasa = sasa_res.per_residue
    coords, atom_res = _heavy_atom_coords_and_res_idx(ab_pose)

    # Group heavy-atom coordinates per residue for exact closest heavy-atom distances (Raybould 2019)
    heavy_by_res: dict[int, np.ndarray] = {}
    for r in ab_pose.residues:
        pts = coords[atom_res == r.index]
        if len(pts) > 0:
            heavy_by_res[r.index] = pts

    # Salt-bridge residues are assigned Glycine hydrophobicity and 0 charge (Raybould et al. 2019)
    sb_res: set[int] = set()
    for sb in find_salt_bridges(ab_pose):
        sb_res.add(sb.res_pos)
        sb_res.add(sb.res_neg)

    # Surface-exposed residues (RSA >= 0.075 relative to Tien et al. 2013 Gly-X-Gly TOTAL SASA per Raybould 2019)
    exposed_indices: set[int] = set()
    res_base3: dict[int, str] = {}
    for r in ab_pose.residues:
        base3 = re.split(r"[:_]", r.res_name.strip().upper(), maxsplit=1)[0]
        res_base3[r.index] = base3
        ref = _REF_TOTAL_SASA_TIEN.get(base3, 180.0)
        rsa = float(per_res_sasa[r.index]) / max(ref, 1.0)
        if rsa >= 0.075 and r.index in heavy_by_res:
            exposed_indices.add(r.index)

    # CDR vicinity = CDR residues + anchor/surface residues within 4.5 A heavy-atom distance of CDRs
    cdr_heavy_pts = [heavy_by_res[i] for i in sorted(cdr_ab_indices) if i in heavy_by_res]
    vicinity_set: set[int] = set(cdr_ab_indices)
    if cdr_heavy_pts:
        tree_cdr = cKDTree(np.vstack(cdr_heavy_pts))
        for idx in exposed_indices:
            if idx in vicinity_set:
                continue
            dists, _ = tree_cdr.query(heavy_by_res[idx], k=1)
            if float(np.min(dists)) <= 4.5:
                vicinity_set.add(idx)

    # Exact Raybould et al. (2019, PNAS) PSH / PPC / PNC equations:
    #   H(R) in [1.0, 2.0] linearly normalized from Kyte-Doolittle [-4.5, +4.5]
    #   Q(R): exact canonical Henderson-Hasselbalch charge at pH (salt-bridge residues -> H=H(GLY), Q=0.0)
    #   Sum over distinct surface-exposed pairs (R1 in CDR vicinity, R2 exposed) with r_12 <= 7.5 A:
    #     PSH = sum H(R1)*H(R2) / r_12^2
    #     PPC = sum |Q(R1)*Q(R2)| / r_12^2  (Q1>0, Q2>0)
    #     PNC = sum |Q(R1)*Q(R2)| / r_12^2  (Q1<0, Q2<0)
    h_gly = 1.0 + (_KYTE_DOOLITTLE["GLY"] + 4.5) / 9.0

    def _tap_h(idx: int) -> float:
        if idx in sb_res:
            return h_gly
        kd = _KYTE_DOOLITTLE.get(res_base3.get(idx, "GLY"), -0.4)
        return 1.0 + (kd + 4.5) / 9.0

    def _tap_q(idx: int) -> float:
        if idx in sb_res:
            return 0.0
        b3 = res_base3.get(idx, "")
        if b3 in ("HID", "HIE", "HIP"):
            b3 = "HIS"
        if b3 in ("ARG", "LYS", "HIS", "ASP", "GLU"):
            return residue_charge_at_ph(b3, ph)
        return 0.0

    psh = 0.0
    ppc = 0.0
    pnc = 0.0
    exp_list = sorted(exposed_indices)
    trees_by_res = {idx: cKDTree(heavy_by_res[idx]) for idx in exp_list}

    for i_pos, r1 in enumerate(exp_list):
        in_vic1 = r1 in vicinity_set
        h1 = _tap_h(r1)
        q1 = _tap_q(r1)
        pts1 = heavy_by_res[r1]
        for r2 in exp_list[i_pos + 1 :]:
            if not (in_vic1 or r2 in vicinity_set):
                continue
            # Exact closest heavy-atom distance r_12
            dists, _ = trees_by_res[r2].query(pts1, k=1)
            r12 = float(np.min(dists))
            if r12 > 7.5 or r12 < 1e-6:
                continue
            inv_r2 = 1.0 / (max(r12, 1.0) ** 2)
            psh += (h1 * _tap_h(r2)) * inv_r2
            q2 = _tap_q(r2)
            if q1 > 0.0 and q2 > 0.0:
                ppc += (q1 * q2) * inv_r2
            elif q1 < 0.0 and q2 < 0.0:
                pnc += (abs(q1) * abs(q2)) * inv_r2

    # Normalize per biological antibody unit when a crystal asymmetric unit contains multiple
    # identical/independent VHH or Fv copies (e.g. 1MEL ASU with 2 VHH chains A & B) so healthy
    # multi-copy crystal structures never raise spurious RED flags against single-unit bounds!
    is_fv = bool(vh_chains and vl_chains)
    n_bio_units = min(len(vh_chains), len(vl_chains)) if is_fv else max(1, len(vh_chains) + len(vl_chains))
    norm_cdr_len = int(round(total_cdr_len / max(n_bio_units, 1)))
    psh_norm = psh / max(n_bio_units, 1)
    ppc_norm = ppc / max(n_bio_units, 1)
    pnc_norm = pnc / max(n_bio_units, 1)

    # Map Fv-only (FR1..FR4) indices in ab_pose so Fab CH1/CL constant domains & buried residues
    # are excluded from SFvCSP per Raybould et al. (2019 PNAS)!
    fv_indices_by_chain: dict[str, set[int]] = {}
    for ch, ann in ab_annotations.items():
        fv_set: set[int] = set()
        for ridxs in ann.region_indices.values():
            for orig_i in ridxs:
                r = orig_by_idx[orig_i]
                mapped = ab_lookup.get((r.chain_id, r.res_id, r.ins_code))
                if mapped is not None:
                    fv_set.add(mapped)
        fv_indices_by_chain[ch] = fv_set

    if is_fv:
        # Raybould et al. (2019) CST Fv total CDR length bounds (IMGT 6-CDR sum)
        len_flag = _tap_flag_two_sided(float(norm_cdr_len), 36.0, 42.0, 56.0, 62.0)
        q_vh = sum(
            _tap_q(idx)
            for ch in vh_chains
            for idx in fv_indices_by_chain.get(ch, set())
            if idx in exposed_indices
        ) / max(len(vh_chains), 1)
        q_vl = sum(
            _tap_q(idx)
            for ch in vl_chains
            for idx in fv_indices_by_chain.get(ch, set())
            if idx in exposed_indices
        ) / max(len(vl_chains), 1)
        sfvcsp_val = float(q_vh * q_vl)
        sfvcsp: float | None = sfvcsp_val
        if sfvcsp_val < -20.4:
            sfvcsp_flag: TAPFlag | None = "red"
        elif sfvcsp_val < -6.3:
            sfvcsp_flag = "amber"
        else:
            sfvcsp_flag = "green"
    else:
        # Single-domain VHH (3 CDRs; clinical VHH CDR1+2+3 typically 22-42 aa)
        len_flag = _tap_flag_two_sided(float(norm_cdr_len), 18.0, 22.0, 42.0, 48.0)
        sfvcsp = None
        sfvcsp_flag = None

    # Exact Raybould et al. (2019, PNAS) CST thresholds (scaled by 0.5x for single-domain 3-CDR VHH)
    psh_scale = 1.0 if is_fv else 0.50
    psh_flag = _tap_flag_two_sided(
        psh_norm, 83.84 * psh_scale, 100.71 * psh_scale, 156.20 * psh_scale, 173.85 * psh_scale
    )
    ppc_flag = _tap_flag_upper(ppc_norm, amber_hi=1.25, red_hi=3.16)
    pnc_flag = _tap_flag_upper(pnc_norm, amber_hi=1.84, red_hi=3.50)

    flags = [len_flag, psh_flag, ppc_flag, pnc_flag]
    if sfvcsp_flag is not None:
        flags.append(sfvcsp_flag)

    return TAPProfile(
        total_cdr_length=norm_cdr_len,
        total_cdr_length_flag=len_flag,
        psh_cdr=float(psh_norm),
        psh_flag=psh_flag,
        ppc_cdr=float(ppc_norm),
        ppc_flag=ppc_flag,
        pnc_cdr=float(pnc_norm),
        pnc_flag=pnc_flag,
        sfvcsp=sfvcsp,
        sfvcsp_flag=sfvcsp_flag,
        n_red_flags=sum(1 for f in flags if f == "red"),
        n_amber_flags=sum(1 for f in flags if f == "amber"),
    )


def analyze_antibody_interface(
    pose: Pose | PredictedComplex,
    antibody_chains: str | Sequence[str] | None = None,
    antigen_chains: str | Sequence[str] | None = None,
    *,
    target_epitope: Sequence[str] | None = None,
    contact_cutoff: float = 4.5,
    ph: float = 7.4,
) -> AntibodyReport:
    """Run full IMGT annotation, Germinal paratope/helix physics, TAP profiling, and epitope audit.

    If ``antibody_chains`` is omitted, automatically detects every VH, VHH, and VL chain in
    ``pose`` via IMGT anchor + 3D disulfide verification, and treats remaining chains as antigen.
    """
    actual_pose = pose.pose if isinstance(pose, PredictedComplex) else pose

    if antibody_chains is None:
        all_ann = annotate_antibody(actual_pose)
        ab_ann = {ch: a for ch, a in all_ann.items() if a.is_antibody}
        if not ab_ann:
            raise ValueError(
                f"No immunoglobulin VH/VHH/VL domains detected in pose {actual_pose.name!r} "
                f"(chains={actual_pose.chains}). Pass antibody_chains explicitly if using a custom scaffold."
            )
        ab_chains = tuple(ab_ann.keys())
    else:
        ab_chains = (antibody_chains,) if isinstance(antibody_chains, str) else tuple(antibody_chains)
        ab_ann = annotate_antibody(actual_pose, chains=ab_chains)
        non_ab = [ch for ch, a in ab_ann.items() if not a.is_antibody]
        if non_ab:
            raise ValueError(
                f"Specified antibody chain(s) {non_ab} did not match IMGT V-domain anchors "
                f"(Cys23-Trp41-Cys104-[WF]G.G)."
            )

    if antigen_chains is None:
        ag_chains = tuple(ch for ch in actual_pose.chains if ch not in set(ab_chains))
    else:
        ag_chains = (antigen_chains,) if isinstance(antigen_chains, str) else tuple(antigen_chains)

    # Determine antibody modality
    dtypes = {a.domain_type for a in ab_ann.values()}
    has_vh = "VH" in dtypes
    has_vhh = "VHH" in dtypes
    has_vl = bool(dtypes & {"VL_kappa", "VL_lambda"})
    if len(ab_ann) == 1 and has_vhh:
        modality: Literal["Fv", "VHH", "VH_only", "VL_only", "multi_domain"] = "VHH"
    elif has_vh and has_vl and len(ab_ann) == 2:
        modality = "Fv"
    elif len(ab_ann) == 1 and has_vh:
        modality = "VH_only"
    elif len(ab_ann) == 1 and has_vl:
        modality = "VL_only"
    else:
        modality = "multi_domain"

    # Build lookup from Pose residue index -> (chain, region_name)
    res_to_region: dict[int, tuple[str, CDRRegionName]] = {}
    all_cdr_set: set[int] = set()
    all_cdr3_set: set[int] = set()
    for ch, ann in ab_ann.items():
        for rname, idxs in ann.region_indices.items():
            for idx in idxs:
                res_to_region[idx] = (ch, rname)
            if rname in ("CDR1", "CDR2", "CDR3"):
                all_cdr_set.update(idxs)
            if rname == "CDR3":
                all_cdr3_set.update(idxs)

    # 1. Paratope-mediated contact physics
    per_cdr_contacts: dict[str, int] = {}
    for ch in ab_chains:
        for rname in ("CDR1", "CDR2", "CDR3"):
            per_cdr_contacts[f"{ch}:{rname}"] = 0

    n_total_contacts = 0
    n_cdr_contacts = 0
    n_fw_contacts = 0
    paratope_idx: set[int] = set()
    res_by_idx = {r.index: r for r in actual_pose.residues}

    if ag_chains:
        coords, atom_res = _heavy_atom_coords_and_res_idx(actual_pose)
        ab_set = set(ab_chains)
        ag_set = set(ag_chains)
        ab_atom_mask = np.array([res_by_idx[int(i)].chain_id in ab_set for i in atom_res], dtype=bool)
        ag_atom_mask = np.array([res_by_idx[int(i)].chain_id in ag_set for i in atom_res], dtype=bool)
        if np.any(ab_atom_mask) and np.any(ag_atom_mask):
            tree_ab = cKDTree(coords[ab_atom_mask])
            tree_ag = cKDTree(coords[ag_atom_mask])
            ab_res_arr = atom_res[ab_atom_mask]
            hits = tree_ab.query_ball_tree(tree_ag, r=float(contact_cutoff))
            contacted_ab_res: set[int] = set()
            for ab_local_i, nbrs in enumerate(hits):
                if nbrs:
                    contacted_ab_res.add(int(ab_res_arr[ab_local_i]))
            paratope_idx = contacted_ab_res
            n_total_contacts = len(contacted_ab_res)
            for idx in contacted_ab_res:
                reg_info = res_to_region.get(idx)
                if reg_info is not None and reg_info[1] in ("CDR1", "CDR2", "CDR3"):
                    n_cdr_contacts += 1
                    per_cdr_contacts[f"{reg_info[0]}:{reg_info[1]}"] += 1
                else:
                    n_fw_contacts += 1

    cdr_contact_fraction = (
        n_cdr_contacts / n_total_contacts if n_total_contacts > 0 else 0.0
    )
    paratope_residues = tuple(res_by_idx[i].pdb_label for i in sorted(paratope_idx))

    # 2. Germinal CDR secondary-structure collapse check (per-residue P-SEA alpha-helix fraction in CDRs)
    ss_codes = compute_per_residue_secondary_structure(actual_pose)
    cdr_helix_count = sum(1 for i in all_cdr_set if i < len(ss_codes) and ss_codes[i] == "H")
    cdr3_helix_count = sum(1 for i in all_cdr3_set if i < len(ss_codes) and ss_codes[i] == "H")
    cdr_helix_frac = cdr_helix_count / max(len(all_cdr_set), 1)
    cdr3_helix_frac = cdr3_helix_count / max(len(all_cdr3_set), 1)
    # Germinal flags CDRs collapsing into rigid alpha-helices (>30% CDR3 helical or >25% all-CDR helical)
    cdr_helical_collapse = (cdr3_helix_frac > 0.30) or (cdr_helix_frac > 0.25)

    # 3. TAP clinical-stage developability profile + CDR-localized exposed chemical liabilities
    tap = _compute_tap_profile(actual_pose, ab_ann, ph=ph)
    ab_only_pose = (
        actual_pose.extract_chains(list(ab_chains), no_opt_h=True)
        if len(ab_chains) < len(actual_pose.chains)
        else actual_pose
    )
    dev_rep = compute_developability(ab_only_pose, ph=ph)
    all_cdr_labels = {res_by_idx[i].pdb_label for i in all_cdr_set}
    cdr_liabilities = tuple(
        liab
        for liab in dev_rep.liabilities
        if liab.is_exposed and liab.pdb_label in all_cdr_labels
    )

    # 4. Optional epitope-targeting audit
    ep_report: EpitopeTargetingReport | None = None
    if target_epitope is not None and ag_chains:
        ep_report = analyze_epitope_targeting(
            actual_pose,
            binder_chains=ab_chains,
            target_chains=ag_chains,
            target_epitope=target_epitope,
            contact_cutoff=contact_cutoff,
        )

    # Actionable biophysical warnings
    warnings: list[str] = []
    if ag_chains and n_total_contacts == 0:
        warnings.append("Zero heavy-atom contacts detected between antibody and antigen chains.")
    elif ag_chains and cdr_contact_fraction < 0.70:
        warnings.append(
            f"Low CDR-mediated binding fraction ({100.0 * cdr_contact_fraction:.1f}% < 70%): "
            f"{n_fw_contacts} framework contacts indicate potential non-specific framework sticking."
        )
    if cdr_helical_collapse:
        warnings.append(
            f"CDR helical collapse detected (CDR3 helix={100.0 * cdr3_helix_frac:.1f}%, "
            f"all-CDR helix={100.0 * cdr_helix_frac:.1f}%): add loop-conformation penalty in co-design."
        )
    if tap.n_red_flags > 0:
        warnings.append(
            f"TAP clinical-stage developability raised {tap.n_red_flags} RED flag(s) "
            f"(PSH={tap.psh_cdr:.1f} [{tap.psh_flag}], PPC={tap.ppc_cdr:.2f} [{tap.ppc_flag}], "
            f"PNC={tap.pnc_cdr:.2f} [{tap.pnc_flag}])."
        )
    if cdr_liabilities:
        high_cdr = [x for x in cdr_liabilities if x.severity == "high"]
        if high_cdr:
            lbls = ", ".join(f"{x.pdb_label}({x.liability_type})" for x in high_cdr[:5])
            warnings.append(f"3D-exposed high-risk chemical liabilities inside CDR paratope: {lbls}.")
    if ep_report is not None and not ep_report.on_epitope:
        warnings.append(
            f"Off-epitope drift detected: epitope recall={ep_report.epitope_recall:.2f} "
            f"(contacted {len(ep_report.contacted_epitope_residues)}/{len(ep_report.requested_epitope)} hotspots)."
        )

    prov = capture_provenance(
        input_sha256=hash_pose(actual_pose),
        parameters={
            "antibody_chains": list(ab_chains),
            "antigen_chains": list(ag_chains),
            "contact_cutoff": contact_cutoff,
            "ph": ph,
        },
    )
    return AntibodyReport(
        pose_name=actual_pose.name,
        antibody_chains=ab_chains,
        antigen_chains=ag_chains,
        annotations=ab_ann,
        modality=modality,
        n_total_binder_contacts=n_total_contacts,
        n_cdr_contacts=n_cdr_contacts,
        n_framework_contacts=n_fw_contacts,
        cdr_contact_fraction=float(cdr_contact_fraction),
        per_cdr_contacts=per_cdr_contacts,
        paratope_residues=paratope_residues,
        cdr_helix_fraction=float(cdr_helix_frac),
        cdr3_helix_fraction=float(cdr3_helix_frac),
        cdr_helical_collapse_flag=cdr_helical_collapse,
        tap=tap,
        cdr_exposed_liabilities=cdr_liabilities,
        epitope_report=ep_report,
        warnings=tuple(warnings),
        provenance=prov,
    )
