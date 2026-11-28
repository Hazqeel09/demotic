"""Reproducible GPU/CPU benchmark script for Demotic on real experimental PDB complexes."""

from __future__ import annotations

import json
import time
from pathlib import Path

import torch

import demotic as dm

FIXTURES = Path(__file__).resolve().parent.parent / "tests" / "fixtures"


def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    results: dict[str, object] = {
        "device": dev,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "demotic_version": dm.__version__,
    }

    # 1. Single & Batched GPU Scoring + FastRelax on 1UBQ (76 aa)
    ubq = dm.Pose.from_file(FIXTURES / "1UBQ.pdb", device=dev)
    sfxn = dm.get_fa_scorefxn(device=dev)

    t0 = time.perf_counter()
    e_raw = sfxn.score(ubq)
    t_score_single_ms = (time.perf_counter() - t0) * 1000.0

    batch16 = dm.PoseBatch.repeat(ubq, 16)
    t0 = time.perf_counter()
    _ = sfxn.score_batch(batch16)
    t_score_b16_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    ubq_rel = dm.FastRelaxMover(sfxn, num_repeats=2, constrain_ca=True).apply(ubq)
    t_relax_s = time.perf_counter() - t0
    e_rel = sfxn.score(ubq_rel)
    q_rel = dm.validate_structure(ubq_rel)

    results["1UBQ"] = {
        "score_raw_reu": round(e_raw, 2),
        "score_relaxed_reu": round(e_rel, 2),
        "single_score_ms": round(t_score_single_ms, 2),
        "batch16_score_ms": round(t_score_b16_ms, 2),
        "fastrelax_2rep_s": round(t_relax_s, 2),
        "relaxed_clashscore": round(q_rel.clashscore, 2),
        "relaxed_rama_favored_pct": round(q_rel.rama_favored_pct, 1),
    }

    # 2. Full InterfaceAnalyzer on 2PTC (Trypsin-BPTI, 281 aa)
    ptc = dm.Pose.from_file(FIXTURES / "2PTC.pdb", device=dev)
    t0 = time.perf_counter()
    sc_res = dm.compute_shape_complementarity(ptc, "E", "I")
    t_sc_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    rep = dm.InterfaceAnalyzer("E_I", pack_separated=True, n_pack_replicates=3).analyze(ptc)
    t_iface_s = time.perf_counter() - t0

    results["2PTC_interface"] = {
        "sc_value": round(sc_res.sc, 4),
        "sc_ms": round(t_sc_ms, 1),
        "dG_separated_reu": round(rep.dG_separated, 2),
        "dG_cross_reu": round(rep.dG_cross, 2),
        "dSASA_int_A2": round(rep.dSASA_int, 1),
        "interface_packstat": round(rep.interface_packstat, 3),
        "interface_hbonds": rep.interface_hbonds,
        "delta_unsat_hbonds": rep.delta_unsat_hbonds,
        "full_analyzer_s": round(t_iface_s, 2),
    }

    # 3. Batched GPU Alanine Scan on 1BRS (Barnase-Barstar, A_D)
    brs = dm.Pose.from_file(FIXTURES / "1BRS.pdb", chains=["A", "D"], device=dev)
    t0 = time.perf_counter()
    scan_res = dm.AlanineScanner(interface="A_D", n_replicates=3, seed=42).scan(brs)
    t_scan_s = time.perf_counter() - t0

    results["1BRS_alanine_scan"] = {
        "n_sites_scanned": len(scan_res),
        "elapsed_s": round(t_scan_s, 2),
        "top_5_hotspots": [
            {
                "residue": r.pdb_label,
                "mut": f"{r.wt_aa}->A",
                "ddG_mean": round(r.ddg_mean, 2),
                "ci95": round(r.ddg_ci95, 2),
            }
            for r in scan_res[:5]
        ],
    }

    # 4. Protein-Ligand RosettaGenFF + PLIP + RDKit + Strain on 1STP (Streptavidin-Biotin)
    t0 = time.perf_counter()
    stp = dm.Pose.from_file(FIXTURES / "1STP.cif", device=dev, prepare_ligands=True)
    lig_rep = dm.LigandInterfaceAnalyzer(compute_strain=True, compute_sc=True).analyze(stp)
    t_lig_s = time.perf_counter() - t0
    results["1STP_ligand"] = {
        "ligand": lig_rep.ligand_resname,
        "dG_cross_reu": round(lig_rep.dG_cross, 2),
        "ligand_efficiency": round(lig_rep.ligand_efficiency, 3),
        "ligand_strain_reu": round(lig_rep.ligand_strain_reu, 2),
        "buried_fraction": round(lig_rep.ligand_buried_fraction, 3),
        "sc_value": round(lig_rep.sc_value, 4),
        "plip_hbonds": len(lig_rep.interactions.hbonds),
        "plip_hydrophobic": len(lig_rep.interactions.hydrophobic_contacts),
        "qed": round(lig_rep.properties.qed, 3) if lig_rep.properties else None,
        "elapsed_s": round(t_lig_s, 2),
    }

    # 5. Biologics Developability (3D SAP + pI) on 1UBQ
    t0 = time.perf_counter()
    dev_rep = dm.compute_developability(ubq)
    t_dev_ms = (time.perf_counter() - t0) * 1000.0
    results["1UBQ_developability"] = {
        "pI": round(dev_rep.isoelectric_point, 2),
        "sap_pos_sum_5a": round(dev_rep.sap_positive_sum_5a, 2),
        "sap_max_5a": round(dev_rep.sap_max_5a, 3),
        "elapsed_ms": round(t_dev_ms, 1),
    }

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
