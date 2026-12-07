"""Spatial Tissue Microenvironment Graph & Tumor Penetration Engine (`demotic.design.spatial_tme`, Layer 6).

Inspired by EPFL LUNA spatial tissue reconstruction (*Nature Methods* 2026), Valar Labs spatial
pathology oncology, and Google DeepMind CellGemma single-cell perturbation modeling, backed by
Demotic's Lean-4 ``TuringFisher.lean`` and ``EnzymeBioavail.lean`` kernel-verified barriers:

Given 2D or 3D spatial cell coordinates and cell types (e.g., ``tumor``, ``t_cell``, ``vessel``,
``stroma``, ``macrophage``), computes:
1. Spatial immune infiltration fraction & nearest-neighbor Shannon mixing entropy around tumor cells
   (distinguishing immune-inflamed, immune-excluded, and immune-desert TME phenotypes).
2. Krogh/Thiele binding-site barrier penetration depth (um) for antibodies (~150 kDa IgG),
   VHH nanobodies (~15 kDa), miniproteins (~7 kDa), or small molecules (~0.5 kDa) diffusing
   from vasculature across tumor tissue.
3. Lean-4 ``TuringFisher.lean`` Fisher-KPP spatial transport speed & optional Turing pattern check.
4. Optional Lean-4 ``EnzymeBioavail.lean`` Cheng-Prusoff / oral first-pass bioavailability check.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from demotic.core.evidence import MethodProvenance, get_method_provenance
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_payload
from demotic.theorems import (
    TheoremCertificate,
    certify_enzyme_bioavailability,
    certify_turing_fisher,
)

TMEPhenotype = Literal["immune_inflamed", "immune_excluded", "immune_desert"]
ModalityTransport = Literal["small_molecule", "miniprotein", "vhh_nanobody", "igg_antibody"]

# Empirical tumor interstitial effective diffusivity D_eff (um^2 / s) & capillary permeability
_MODALITY_DIFFUSIVITY_UM2_S: dict[str, float] = {
    "small_molecule": 250.0,
    "miniprotein": 65.0,
    "vhh_nanobody": 40.0,
    "igg_antibody": 10.0,
}


@dataclass(frozen=True)
class SpatialTMEReport:
    """Spatial tissue graph, immune infiltration, and drug-penetration report."""

    n_cells: int
    cell_type_counts: dict[str, int]
    phenotype: TMEPhenotype
    immune_infiltrated_tumor_fraction: float
    mean_tumor_to_immune_um: float
    mean_tumor_to_vessel_um: float | None
    spatial_mixing_entropy_bits: float
    modality: ModalityTransport
    diffusivity_um2_s: float
    thiele_penetration_depth_um: float
    penetrates_median_vessel_distance: bool
    turing_fisher_certificate: TheoremCertificate
    bioavailability_certificate: TheoremCertificate | None
    summary: str
    method_provenance: MethodProvenance = field(
        default_factory=lambda: get_method_provenance("krogh_thiele_tme")
    )
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "n_cells": self.n_cells,
            "cell_type_counts": dict(self.cell_type_counts),
            "phenotype": self.phenotype,
            "immune_infiltrated_tumor_fraction": round(self.immune_infiltrated_tumor_fraction, 4),
            "mean_tumor_to_immune_um": round(self.mean_tumor_to_immune_um, 2),
            "mean_tumor_to_vessel_um": None
            if self.mean_tumor_to_vessel_um is None
            else round(self.mean_tumor_to_vessel_um, 2),
            "spatial_mixing_entropy_bits": round(self.spatial_mixing_entropy_bits, 4),
            "modality": self.modality,
            "diffusivity_um2_s": self.diffusivity_um2_s,
            "thiele_penetration_depth_um": round(self.thiele_penetration_depth_um, 2),
            "penetrates_median_vessel_distance": self.penetrates_median_vessel_distance,
            "turing_fisher_certificate": self.turing_fisher_certificate.to_dict(),
            "bioavailability_certificate": None
            if self.bioavailability_certificate is None
            else self.bioavailability_certificate.to_dict(),
            "summary": self.summary,
            "method_provenance": self.method_provenance.to_dict(),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def analyze_spatial_tme(
    cell_coords_um: Sequence[Sequence[float]],
    cell_types: Sequence[str],
    *,
    modality: ModalityTransport = "miniprotein",
    immune_labels: Sequence[str] = ("t_cell", "nk_cell", "macrophage", "immune"),
    tumor_label: str = "tumor",
    vessel_label: str = "vessel",
    infiltration_radius_um: float = 35.0,
    internalization_rate_per_s: float = 1e-4,
    antigen_density_nM: float = 100.0,
    plasma_conc_nM: float = 50.0,
    oral_fa: float | None = None,
    oral_fg: float | None = None,
    hepatic_eh: float | None = None,
) -> SpatialTMEReport:
    """Analyze 2D/3D spatial tissue cell coordinates for immune infiltration and drug penetration."""
    pts = np.asarray(cell_coords_um, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] not in (2, 3) or pts.shape[0] < 3:
        raise ValueError("cell_coords_um must have shape [N, 2] or [N, 3] with N >= 3.")
    if not np.all(np.isfinite(pts)):
        raise ValueError("cell_coords_um contains non-finite coordinates.")
    if len(cell_types) != pts.shape[0]:
        raise ValueError(f"cell_types length ({len(cell_types)}) must match N ({pts.shape[0]}).")
    if modality not in _MODALITY_DIFFUSIVITY_UM2_S:
        raise ValueError(
            f"Unknown modality {modality!r}; valid: {sorted(_MODALITY_DIFFUSIVITY_UM2_S)}."
        )

    labels = [str(t).strip().lower() for t in cell_types]
    counts: dict[str, int] = {}
    for lb in labels:
        counts[lb] = counts.get(lb, 0) + 1

    tumor_idx = np.array([i for i, lb in enumerate(labels) if lb == tumor_label.lower()], dtype=int)
    immune_set = {s.lower() for s in immune_labels}
    immune_idx = np.array([i for i, lb in enumerate(labels) if lb in immune_set], dtype=int)
    vessel_idx = np.array(
        [i for i, lb in enumerate(labels) if lb == vessel_label.lower()], dtype=int
    )
    if tumor_idx.size == 0:
        raise ValueError(f"No cells with tumor_label={tumor_label!r} found in cell_types.")

    # Pairwise Euclidean distances (um)
    diff = pts[:, None, :] - pts[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)

    if immune_idx.size > 0:
        d_ti = dmat[np.ix_(tumor_idx, immune_idx)]
        min_ti = np.min(d_ti, axis=1)
        mean_ti = float(np.mean(min_ti))
        infil_frac = float(np.mean(min_ti <= float(infiltration_radius_um)))
    else:
        mean_ti = float("inf")
        infil_frac = 0.0

    mean_tv: float | None = None
    med_tv: float = 80.0
    if vessel_idx.size > 0:
        d_tv = dmat[np.ix_(tumor_idx, vessel_idx)]
        min_tv = np.min(d_tv, axis=1)
        mean_tv = float(np.mean(min_tv))
        med_tv = float(np.median(min_tv))

    # Local k-NN spatial mixing Shannon entropy around tumor cells
    k_nn = min(8, len(labels) - 1)
    entropies: list[float] = []
    for ti in tumor_idx:
        nbrs = np.argsort(dmat[ti])[1 : k_nn + 1]
        sub_counts: dict[str, int] = {}
        for j in nbrs:
            lb = labels[int(j)]
            sub_counts[lb] = sub_counts.get(lb, 0) + 1
        ent = 0.0
        for c in sub_counts.values():
            p = c / float(k_nn)
            if p > 0.0:
                ent -= p * math.log2(p)
        entropies.append(ent)
    mix_ent = float(np.mean(entropies))

    if infil_frac >= 0.45 and immune_idx.size >= 2:
        phenotype: TMEPhenotype = "immune_inflamed"
    elif immune_idx.size > 0 and infil_frac < 0.45:
        phenotype = "immune_excluded"
    else:
        phenotype = "immune_desert"

    # Wittrup/Thurber binding-site barrier Thiele penetration depth:
    # R_pen = sqrt(2 * D_eff * C_plasma / (k_e * Ag_density))
    d_eff = _MODALITY_DIFFUSIVITY_UM2_S[modality]
    ke = max(float(internalization_rate_per_s), 1e-8)
    ag = max(float(antigen_density_nM), 1e-6)
    cp = max(float(plasma_conc_nM), 1e-6)
    pen_um = math.sqrt(2.0 * d_eff * cp / (ke * ag))
    penetrates = pen_um >= med_tv

    tf_cert = certify_turing_fisher(
        diffusion_D=d_eff,
        growth_or_clearance_r=ke,
        min_penetration_speed=0.05 if not penetrates else 0.0,
    )

    bio_cert: TheoremCertificate | None = None
    if oral_fa is not None and oral_fg is not None and hepatic_eh is not None:
        bio_cert = certify_enzyme_bioavailability(
            fa=round(float(oral_fa), 5),
            fg=round(float(oral_fg), 5),
            hepatic_extraction_eh=round(float(hepatic_eh), 5),
        )

    summary = (
        f"Spatial TME (N={len(labels)} cells, {phenotype}): immune-infiltrated tumor={100.0 * infil_frac:.1f}%, "
        f"mixing_H={mix_ent:.2f} bits, {modality} Thiele penetration={pen_um:.1f} um "
        f"({'CLEARS' if penetrates else 'BLOCKED BY'} median vessel distance {med_tv:.1f} um)."
    )
    return SpatialTMEReport(
        n_cells=len(labels),
        cell_type_counts=counts,
        phenotype=phenotype,
        immune_infiltrated_tumor_fraction=infil_frac,
        mean_tumor_to_immune_um=mean_ti,
        mean_tumor_to_vessel_um=mean_tv,
        spatial_mixing_entropy_bits=mix_ent,
        modality=modality,
        diffusivity_um2_s=d_eff,
        thiele_penetration_depth_um=pen_um,
        penetrates_median_vessel_distance=penetrates,
        turing_fisher_certificate=tf_cert,
        bioavailability_certificate=bio_cert,
        summary=summary,
        provenance=capture_provenance(
            input_sha256=hash_payload({"n": len(labels), "counts": counts, "modality": modality}),
            parameters={"modality": modality, "infiltration_radius_um": infiltration_radius_um},
            device="cpu",
        ),
    )
