"""Production Typer + Rich command-line interface for Demotic."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Annotated, Literal

import typer
from rich.console import Console
from rich.table import Table

import demotic as dm

app = typer.Typer(
    name="demotic",
    help="Demotic: Source-available (Modified MIT), GPU-native, differentiable macromolecular modeling & design.",
    no_args_is_help=True,
)
console = Console()


def _parse_chains(chains: str | None) -> list[str] | None:
    if not chains:
        return None
    return [c.strip() for c in chains.split(",") if c.strip()]


def _dump_json(payload: object) -> str:
    """Emit strict RFC-8259 JSON (replaces NaN/Inf with null)."""
    return json.dumps(dm.sanitize_json_value(payload), indent=2, allow_nan=False)


@app.command()
def info() -> None:
    """Show installed engines, GPU/CUDA availability, and OpenMM platforms."""
    import openmm
    import tmol
    import torch

    table = Table(title=f"Demotic v{dm.__version__} Runtime Environment")
    table.add_column("Component", style="cyan")
    table.add_column("Status", style="green")
    table.add_row("PyTorch", f"{torch.__version__} (CUDA available: {torch.cuda.is_available()})")
    if torch.cuda.is_available():
        table.add_row("GPU", torch.cuda.get_device_name(0))
    table.add_row("tmol (beta2016)", f"{tmol.__version__} (CUDA kernels: {tmol.has_cuda()})")
    platforms = [
        openmm.Platform.getPlatform(i).getName() for i in range(openmm.Platform.getNumPlatforms())
    ]
    table.add_row("OpenMM", f"{openmm.__version__} (platforms: {', '.join(platforms)})")
    console.print(table)


@app.command()
def score(
    structure: Annotated[Path, typer.Argument(help="Input PDB or mmCIF structure.")],
    chains: Annotated[str | None, typer.Option("--chains", help="Comma-separated chains.")] = None,
    device: Annotated[str, typer.Option("--device", help="auto, cuda, or cpu.")] = "auto",
    openmm_check: Annotated[
        bool, typer.Option("--openmm", help="Also score with OpenMM AMBER/GBn2.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json", help="Emit JSON output.")] = False,
) -> None:
    """Evaluate all-atom Rosetta beta2016 (and optional OpenMM AMBER/GBn2) energy breakdown."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device=device)
    sfxn = dm.get_fa_scorefxn(device=pose.device)
    bd = sfxn.score_breakdown(pose)
    payload: dict[str, object] = {
        "structure": str(structure),
        "chains": pose.chains,
        "n_residues": pose.n_residues,
        "device": str(pose.device),
        "beta2016": bd.to_dict(),
    }
    if openmm_check:
        omm = dm.OpenMMScoreFunction(solvent="gbn2")
        payload["openmm_gbn2"] = omm.score_breakdown(pose).to_dict()

    if json_out:
        typer.echo(_dump_json(payload))
        return

    table = Table(title=f"Energy Breakdown: {structure.name} ({pose.device})")
    table.add_column("Term", style="cyan")
    table.add_column("Energy (REU)", justify="right", style="bold")
    table.add_row("TOTAL", f"{bd.total:.3f}")
    for k, v in sorted(bd.terms.items()):
        if abs(v) > 1e-4:
            table.add_row(k, f"{v:.3f}")
    console.print(table)
    if openmm_check:
        omm_d = payload["openmm_gbn2"]
        if not isinstance(omm_d, dict):
            raise RuntimeError(
                f"Expected dict for openmm_gbn2 payload, got {type(omm_d).__name__}."
            )
        console.print(
            f"[bold green]OpenMM AMBER ff14SB + GBn2:[/bold green] "
            f"{omm_d['total_kcal_mol']:.2f} kcal/mol "
            f"(GB solvation: {omm_d['gb_solvation_kcal_mol']:.2f} kcal/mol)"
        )


@app.command()
def relax(
    structure: Annotated[Path, typer.Argument(help="Input PDB or mmCIF structure.")],
    output: Annotated[Path, typer.Option("-o", "--output", help="Output PDB/mmCIF path.")],
    engine: Annotated[str, typer.Option("--engine", help="fastrelax or openmm.")] = "fastrelax",
    repeats: Annotated[int, typer.Option("--repeats", help="FastRelax repeats.")] = 2,
    constrain_ca: Annotated[bool, typer.Option("--constrain-ca", help="Tether CA atoms.")] = True,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """Relax a structure using GPU FastRelax (Rosetta beta2016) or OpenMM (AMBER ff14SB + GBn2)."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device=device)
    sfxn = dm.get_fa_scorefxn(device=pose.device)
    e_before = sfxn.score(pose)

    if engine.lower() == "fastrelax":
        relaxed = dm.FastRelaxMover(sfxn, num_repeats=repeats, constrain_ca=constrain_ca).apply(
            pose
        )
    elif engine.lower() == "openmm":
        relaxed = dm.OpenMMRelaxMover(
            solvent="gbn2",
            restraint_atoms="ca" if constrain_ca else "none",
        ).apply(pose)
    else:
        raise typer.BadParameter(f"Unknown engine {engine!r}; expected 'fastrelax' or 'openmm'.")

    e_after = sfxn.score(relaxed)
    ca_rmsd = dm.compute_rmsd(relaxed, pose, atom_names=("CA",))
    relaxed.save(output)
    console.print(
        f"[green]Relaxed ({engine})[/green] -> {output} | "
        f"beta2016: {e_before:.2f} -> {e_after:.2f} REU | CA RMSD: {ca_rmsd:.3f} A"
    )


@app.command()
def interface(
    structure: Annotated[Path, typer.Argument(help="Input complex PDB or mmCIF.")],
    partners: Annotated[
        str, typer.Option("-i", "--interface", help="Interface spec, e.g. 'A_B' or 'HL_A'.")
    ],
    pack_separated: Annotated[bool, typer.Option("--pack-separated/--no-pack-separated")] = True,
    replicates: Annotated[int, typer.Option("--replicates")] = 3,
    openmm_mmgbsa: Annotated[bool, typer.Option("--openmm-mmgbsa")] = False,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run full zero-placeholder InterfaceAnalyzer (dG, dSASA, Connolly Sc, packstat, H-bonds, dBUNS)."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device=device)
    analyzer = dm.InterfaceAnalyzer(
        partners,
        pack_separated=pack_separated,
        n_pack_replicates=replicates,
        compute_openmm_mmgbsa=openmm_mmgbsa,
    )
    rep = analyzer.analyze(pose)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return

    table = Table(title=f"Interface Analysis: {structure.name} ({partners})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("dG_separated (REU)", f"{rep.dG_separated:.2f} ± {rep.dG_separated_std:.2f}")
    table.add_row("dG_cross (REU)", f"{rep.dG_cross:.2f}")
    table.add_row(
        "dSASA_int (A^2)",
        f"{rep.dSASA_int:.1f} (polar: {rep.dSASA_polar:.1f}, apolar: {rep.dSASA_hydrophobic:.1f})",
    )
    table.add_row("dG / dSASA * 100", f"{rep.dG_per_dSASA:.2f}")
    table.add_row(
        "Shape Complementarity (Sc)",
        f"{rep.sc_value:.4f} (median d={rep.sc_median_distance:.3f} A)",
    )
    table.add_row(
        "Interface PackStat", f"{rep.interface_packstat:.3f} (global: {rep.packstat:.3f})"
    )
    table.add_row(
        "Interface H-bonds",
        f"{rep.interface_hbonds} (energy: {rep.interface_hbond_energy:.2f} REU)",
    )
    table.add_row("Delta Unsat H-bonds (dBUNS)", str(rep.delta_unsat_hbonds))
    table.add_row("Interface Salt Bridges", str(rep.interface_salt_bridges))
    table.add_row(
        "Interface Residues",
        f"{rep.interface_nres_a} + {rep.interface_nres_b} ({rep.interface_hydrophobicity_pct:.1f}% hydrophobic)",
    )
    if rep.openmm_dG_mmgbsa_kcal_mol is not None:
        table.add_row("OpenMM MM-GBSA dG (kcal/mol)", f"{rep.openmm_dG_mmgbsa_kcal_mol:.2f}")
    console.print(table)


@app.command("alanine-scan")
def alanine_scan(
    structure: Annotated[Path, typer.Argument(help="Input complex PDB or mmCIF.")],
    partners: Annotated[str, typer.Option("-i", "--interface", help="Interface spec, e.g. 'A_B'.")],
    replicates: Annotated[int, typer.Option("--replicates")] = 3,
    top_k: Annotated[int, typer.Option("--top")] = 15,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run batched GPU computational alanine scanning across interface residues."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device=device)
    results = dm.AlanineScanner(interface=partners, n_replicates=replicates).scan(pose)
    if json_out:
        typer.echo(_dump_json([r.to_dict() for r in results]))
        return

    table = Table(title=f"Alanine Scan Hotspots: {structure.name} ({partners})")
    table.add_column("Residue", style="cyan")
    table.add_column("Mutation")
    table.add_column("ddG_bind (REU)", justify="right", style="bold")
    table.add_column("95% CI", justify="right")
    table.add_column("Hotspot?")
    for r in results[:top_k]:
        table.add_row(
            r.pdb_label,
            f"{r.wt_aa}->{r.mut_aa}",
            f"{r.ddg_mean:+.2f}",
            f"±{r.ddg_ci95:.2f}",
            "[red]YES[/red]" if r.is_hotspot else "no",
        )
    console.print(table)


@app.command()
def validate(
    structure: Annotated[Path, typer.Argument(help="Input PDB or mmCIF structure.")],
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Validate structure quality: MolProbity clashscore, Ramachandran, and secondary structure."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device=device)
    rep = dm.validate_structure(pose)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return

    table = Table(title=f"Structural Quality Report: {structure.name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("Residues / Atoms", f"{rep.n_residues} / {rep.n_atoms}")
    table.add_row(
        "MolProbity Clashscore",
        f"{rep.clashscore:.2f} ({rep.n_clashes} clashes, max overlap {rep.max_clash_overlap:.2f} A)",
    )
    table.add_row("Ramachandran Favored", f"{rep.rama_favored_pct:.1f}%")
    table.add_row("Ramachandran Allowed", f"{rep.rama_allowed_pct:.1f}%")
    table.add_row("Ramachandran Outliers", f"{rep.rama_outlier_pct:.1f}%")
    table.add_row("Cis non-Pro peptides", str(rep.n_cis_nonpro))
    table.add_row(
        "Secondary Structure",
        f"H={rep.helix_pct:.1f}% E={rep.sheet_pct:.1f}% C={rep.coil_pct:.1f}%",
    )
    console.print(table)


@app.command()
def dockq(
    model_path: Annotated[Path, typer.Argument(help="Model complex PDB/mmCIF.")],
    native_path: Annotated[Path, typer.Argument(help="Native reference complex PDB/mmCIF.")],
    partners: Annotated[str, typer.Option("-i", "--interface", help="Interface spec, e.g. 'E_I'.")],
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compute exact DockQ v2 (fnat, iRMSD, LRMSD, CAPRI class) against a native complex."""
    ch = _parse_chains(chains)
    model = dm.Pose.from_file(model_path, chains=ch, device="cpu")
    native = dm.Pose.from_file(native_path, chains=ch, device="cpu")
    rep = dm.compute_dockq(model, native, partners)
    payload = {
        "dockq": rep.dockq,
        "capri_class": rep.capri_class,
        "fnat": rep.fnat,
        "irmsd": rep.irmsd,
        "lrmsd": rep.lrmsd,
        "n_native_contacts": rep.n_native_contacts,
        "n_recovered_contacts": rep.n_recovered_contacts,
    }
    if json_out:
        typer.echo(_dump_json(payload))
        return
    console.print(
        f"[bold green]DockQ = {rep.dockq:.4f} ({rep.capri_class})[/bold green] | "
        f"fnat={rep.fnat:.3f} ({rep.n_recovered_contacts}/{rep.n_native_contacts}) | "
        f"iRMSD={rep.irmsd:.3f} A | LRMSD={rep.lrmsd:.3f} A"
    )


@app.command()
def ligand(
    structure: Annotated[Path, typer.Argument(help="Input protein-ligand mmCIF/PDB structure.")],
    resname: Annotated[
        str | None, typer.Option("--ligand", help="Ligand 3-letter code (auto if omitted).")
    ] = None,
    strain: Annotated[bool, typer.Option("--strain/--no-strain")] = True,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Analyze protein-ligand energetics (RosettaGenFF), strain, Connolly Sc, PLIP interactions, and RDKit descriptors."""
    pose = dm.Pose.from_file(structure, device=device, prepare_ligands=True)
    rep = dm.LigandInterfaceAnalyzer(ligand_resname=resname, compute_strain=strain).analyze(pose)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return

    table = Table(
        title=f"Ligand Analysis: {structure.name} ({rep.ligand_label}:{rep.ligand_resname})"
    )
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("dG_cross / dG_separated (REU)", f"{rep.dG_cross:.2f} / {rep.dG_separated:.2f}")
    table.add_row("Ligand Efficiency (LE)", f"{rep.ligand_efficiency:.3f} REU/heavy")
    table.add_row("Ligand Strain (REU)", f"{rep.ligand_strain_reu:.2f}")
    table.add_row(
        "Buried SASA",
        f"{rep.ligand_buried_sasa:.1f} A^2 ({100.0 * rep.ligand_buried_fraction:.1f}%)",
    )
    table.add_row("Shape Complementarity (Sc)", f"{rep.sc_value:.4f}")
    table.add_row(
        "PLIP Interactions",
        f"HB={len(rep.interactions.hbonds)} Hydro={len(rep.interactions.hydrophobic_contacts)} "
        f"Pi={len(rep.interactions.pi_stacking)} CatPi={len(rep.interactions.cation_pi)} "
        f"XBond={len(rep.interactions.halogen_bonds)}",
    )
    if rep.properties is not None:
        p = rep.properties
        table.add_row(
            "RDKit Properties",
            f"MW={p.molecular_weight:.1f} cLogP={p.clogp:.2f} TPSA={p.tpsa:.1f} QED={p.qed:.3f} Ro5={p.passes_ro5}",
        )
    console.print(table)


@app.command()
def developability(
    structure: Annotated[Path, typer.Argument(help="Input PDB/mmCIF structure.")],
    ph: Annotated[float, typer.Option("--ph")] = 7.4,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Profile biologics developability: 3D SAP (Chennamsetty 2009), charge patches, pI, and exposed liabilities."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device="cpu")
    rep = dm.compute_developability(pose, ph=ph)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return

    table = Table(title=f"Developability Profile: {structure.name} (pH {ph})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("Net Charge / pI", f"{rep.net_charge:+.2f} / pI={rep.isoelectric_point:.2f}")
    table.add_row("SAP 5A (pos sum / max)", f"{rep.sap_positive_sum_5a:.2f} / {rep.sap_max_5a:.3f}")
    table.add_row(
        "SAP 10A (pos sum / max)", f"{rep.sap_positive_sum_10a:.2f} / {rep.sap_max_10a:.3f}"
    )
    table.add_row(
        "Charge Patches 10A (+ / -)",
        f"{rep.max_positive_patch_10a:.2f} / {rep.max_negative_patch_10a:.2f}",
    )
    table.add_row(
        "Chemical Liabilities (exposed high)",
        f"{len(rep.liabilities)} ({rep.n_exposed_high_risk_liabilities})",
    )
    console.print(table)


@app.command()
def confidence(
    structure: Annotated[Path, typer.Argument(help="Predicted complex PDB/mmCIF.")],
    pae_file: Annotated[Path, typer.Argument(help="Boltz-2 .npz or AF3/AF2 .json PAE file.")],
    partners: Annotated[str, typer.Option("-i", "--interface", help="Interface spec, e.g. 'A_B'.")],
    plddt_file: Annotated[Path | None, typer.Option("--plddt")] = None,
    pae_cutoff: Annotated[float, typer.Option("--pae-cutoff")] = 10.0,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compute exact Dunbrack ipSAE v4, pDockQ, pDockQ2, and LIS from PAE/pLDDT outputs."""
    pose = dm.Pose.from_file(structure, device="cpu")
    pae, plddt = dm.load_confidence_arrays(pae_file, plddt_path=plddt_file)
    rep = dm.compute_interface_confidence(pose, pae, plddt, partners, pae_cutoff=pae_cutoff)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    pd1_s = f"{rep.pdockq:.3f}" if rep.pdockq is not None else "N/A(no pLDDT)"
    pd2_s = f"{rep.pdockq2:.3f}" if rep.pdockq2 is not None else "N/A(no pLDDT)"
    console.print(
        f"[bold green]ipSAE_min={rep.ipsae_min:.4f} | ipSAE_max={rep.ipsae_max:.4f}[/bold green] | "
        f"pDockQ={pd1_s} | pDockQ2={pd2_s} | iLIS={rep.ilis:.3f} | "
        f"mean iPAE={rep.mean_interface_pae:.2f} A"
    )


@app.command()
def dynamics(
    structure: Annotated[Path, typer.Argument(help="Input PDB/mmCIF structure.")],
    steps: Annotated[int, typer.Option("--steps")] = 2000,
    report_interval: Annotated[int, typer.Option("--interval")] = 200,
    temperature: Annotated[float, typer.Option("--temp")] = 300.0,
    partners: Annotated[str | None, typer.Option("-i", "--interface")] = None,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    output: Annotated[Path | None, typer.Option("-o", "--output")] = None,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run GPU OpenMM Langevin MD stability & optional ensemble MM-GBSA analysis."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device="cpu")
    rep = dm.DynamicsRunner(
        temperature_k=temperature,
        n_steps=steps,
        report_interval=report_interval,
        interface=partners,
    ).run(pose)
    if output is not None:
        rep.final_pose.save(output)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(
        f"[bold green]MD ({rep.platform}, {rep.total_time_ps:.2f} ps @ {rep.temperature_k:.0f} K)[/bold green] | "
        f"CA RMSD mean={rep.ca_rmsd_mean_A:.2f} A (final={rep.ca_rmsd_final_A:.2f} A) | "
        f"Rg={rep.rg_mean_A:.2f} A"
    )


@app.command()
def dock(
    structure: Annotated[Path, typer.Argument(help="Input complex PDB/mmCIF.")],
    partners: Annotated[str, typer.Option("-i", "--interface", help="Interface spec, e.g. 'A_B'.")],
    n_decoys: Annotated[int, typer.Option("--decoys")] = 4,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    output: Annotated[Path | None, typer.Option("-o", "--output", help="Save best decoy.")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run GPU local rigid-body Monte Carlo docking refinement and rank decoys."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device=device)
    res = dm.DockingRefiner(partners, n_decoys=n_decoys).run(pose)
    if output is not None:
        res.best.pose.save(output)
    if json_out:
        typer.echo(_dump_json(res.to_dict()))
        return
    best = res.best
    console.print(
        f"[bold green]Best Decoy #{best.decoy_id}/{len(res.decoys)}[/bold green] | "
        f"dG_sep={best.dG_separated:.2f} REU | Sc={best.sc_value:.4f} | "
        f"iRMSD={best.irmsd_to_ref:.2f} A | DockQ={best.dockq_to_ref:.3f}"
    )


@app.command()
def diagnose(
    structure: Annotated[Path, typer.Argument(help="Input PDB/mmCIF structure.")],
    partners: Annotated[
        str | None, typer.Option("-i", "--interface", help="Optional interface spec, e.g. 'E_I'.")
    ] = None,
    designable: Annotated[
        str | None, typer.Option("--designable", help="Comma-separated editable chain IDs.")
    ] = None,
    prepare_ligands: Annotated[bool, typer.Option("--ligand")] = False,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    markdown_out: Annotated[
        Path | None, typer.Option("--markdown", help="Write Markdown diagnostic report.")
    ] = None,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Glass-Box DesignDoctor: explain what works, root-cause every defect, and prioritize fixes."""
    pose = dm.Pose.from_file(
        structure,
        chains=_parse_chains(chains),
        device=device,
        prepare_ligands=prepare_ligands,
    )
    doctor = dm.DesignDoctor(
        interface=partners,
        designable_chains=_parse_chains(designable),
        pack_separated=False,
    )
    rep = doctor.diagnose(pose)
    if markdown_out is not None:
        dm.atomic_write_text(markdown_out, rep.to_markdown())
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    typer.echo(rep.to_markdown())


@app.command()
def diff(
    before_path: Annotated[Path, typer.Argument(help="Reference / before PDB/mmCIF.")],
    after_path: Annotated[Path, typer.Argument(help="Modified / after PDB/mmCIF.")],
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Explain exactly why energy, H-bonds, clashes, and residue contributions changed between two structures."""
    ch = _parse_chains(chains)
    p0 = dm.Pose.from_file(before_path, chains=ch, device=device)
    p1 = dm.Pose.from_file(after_path, chains=ch, device=device)
    rep = dm.explain_diff(p0, p1)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    typer.echo(rep.to_markdown())


@app.command()
def repair(
    structure: Annotated[Path, typer.Argument(help="Input PDB/mmCIF structure.")],
    output: Annotated[Path, typer.Option("-o", "--output", help="Output repaired structure.")],
    partners: Annotated[str | None, typer.Option("-i", "--interface")] = None,
    designable: Annotated[str | None, typer.Option("--designable")] = None,
    max_sites: Annotated[int, typer.Option("--max-sites")] = 4,
    max_mutations: Annotated[int, typer.Option("--max-mutations")] = 2,
    relax: Annotated[bool, typer.Option("--relax")] = False,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Physics-guided GPU DesignRepairer: diagnose bottlenecks, test targeted mutations, apply verified fixes."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device=device)
    rep = dm.DesignRepairer(
        interface=partners,
        designable_chains=_parse_chains(designable),
        max_sites=max_sites,
        max_mutations_to_apply=max_mutations,
        relax_after=relax,
    ).repair(pose)
    rep.repaired_pose.save(output)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(
        f"[bold green]Repaired -> {output}[/bold green] | "
        f"tested={len(rep.tested_candidates)} applied={len(rep.applied_repairs)} | "
        f"dE={rep.delta_total_score:+.2f} REU | "
        f"gates fail: {rep.before_diagnosis.n_fail} -> {rep.after_diagnosis.n_fail}"
    )


@app.command()
def campaign(
    structures: Annotated[
        list[Path], typer.Argument(help="Two or more candidate PDB/mmCIF files.")
    ],
    partners: Annotated[str | None, typer.Option("-i", "--interface")] = None,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    markdown_out: Annotated[Path | None, typer.Option("--markdown")] = None,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Open-Box CampaignAnalyzer: NSGA-II Pareto front + failure-mode bottleneck & recurring defect attribution."""
    ch = _parse_chains(chains)
    poses = [dm.Pose.from_file(p, chains=ch, device=device) for p in structures]
    rep = dm.CampaignAnalyzer(interface=partners).analyze_poses(poses)
    if markdown_out is not None:
        dm.atomic_write_text(markdown_out, rep.to_markdown())
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    typer.echo(rep.to_markdown())


@app.command()
def mcp(
    device: Annotated[
        str, typer.Option("--device", help="Default compute device: auto, cuda, or cpu.")
    ] = "auto",
    sandbox_root: Annotated[
        Path | None,
        typer.Option(
            "--sandbox-root",
            help="Filesystem containment root for MCP file read/write tools (defaults to DEMOTIC_SANDBOX_ROOT or cwd).",
        ),
    ] = None,
    allow_unsandboxed: Annotated[
        bool,
        typer.Option(
            "--allow-unsandboxed",
            help="Explicitly disable MCP filesystem sandbox containment (NOT recommended for untrusted agents).",
        ),
    ] = False,
) -> None:
    """Start Demotic's zero-dependency JSON-RPC 2.0 Model Context Protocol (MCP) server over stdio."""
    resolved_root: Path | None
    if allow_unsandboxed:
        resolved_root = None
    elif sandbox_root is not None:
        resolved_root = sandbox_root.resolve()
    else:
        env_root = os.environ.get("DEMOTIC_SANDBOX_ROOT", "").strip()
        resolved_root = Path(env_root).resolve() if env_root else Path.cwd().resolve()
    ws = dm.AgentWorkspace(default_device=device, sandbox_root=resolved_root)
    server = dm.DemoticMCPServer(dm.AgentToolbox(ws))
    server.serve_stdio()


@app.command("tools-schema")
def tools_schema(
    provider: Annotated[
        str,
        typer.Option(
            "--provider", "-p", help="Target schema format: mcp, openai, anthropic, or gemini."
        ),
    ] = "mcp",
) -> None:
    """Export Demotic's strict Pydantic agent tool schemas for MCP, OpenAI, Anthropic, or Gemini."""
    tb = dm.AgentToolbox()
    key = provider.lower().strip()
    if key == "mcp":
        payload = tb.mcp_tools()
    elif key == "openai":
        payload = tb.openai_tools()
    elif key == "anthropic":
        payload = tb.anthropic_tools()
    elif key == "gemini":
        payload = tb.gemini_tools()
    else:
        raise typer.BadParameter(
            f"Unknown provider {provider!r}; expected one of: mcp, openai, anthropic, gemini."
        )
    typer.echo(_dump_json(payload))


@app.command()
def provenance(
    structure: Annotated[
        Path | None, typer.Argument(help="Optional file to include SHA-256 fingerprint.")
    ] = None,
    strict_clean: Annotated[
        bool, typer.Option("--strict-clean", help="Fail if working tree has uncommitted edits.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Emit Demotic cryptographic provenance stamp (commit, dirty flag, dirty files, versions)."""
    inp_hash = dm.hash_file(structure) if structure is not None else None
    stamp = dm.capture_provenance(
        input_sha256=inp_hash,
        refresh_git=True,
        strict_clean_git=strict_clean,
        device="n/a",
    )
    if json_out:
        typer.echo(_dump_json(stamp.to_dict()))
        return
    console.print(f"[bold cyan]Provenance:[/bold cyan] {stamp.short_line()}")
    if stamp.git_dirty_files:
        console.print(f"[yellow]Dirty tracked files:[/yellow] {', '.join(stamp.git_dirty_files)}")


@app.command()
def ensemble(
    structure: Annotated[Path, typer.Argument(help="Input complex PDB/mmCIF.")],
    partners: Annotated[str, typer.Option("-i", "--interface", help="Interface spec, e.g. 'E_I'.")],
    draws: Annotated[
        int, typer.Option("-n", "--draws", help="Number of independent packing draws.")
    ] = 5,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run multi-draw ensemble interface scoring reporting median, IQR, and floor convergence rate."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device=device)
    rep = dm.interface_score_ensemble(pose, partners, n=draws)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    typer.echo(rep.to_markdown())


@app.command()
def decoys(
    structure: Annotated[Path, typer.Argument(help="Reference positive PDB/mmCIF structure.")],
    output_dir: Annotated[
        Path, typer.Option("-o", "--output-dir", help="Directory to write decoy PDB files.")
    ],
    partners: Annotated[str | None, typer.Option("-i", "--interface")] = None,
    kinds: Annotated[
        str,
        typer.Option(
            "--kinds",
            help="Comma-separated kinds: sequence_scramble,surface_shuffle,chain_reverse,greasy_interface,charge_swap,rigid_body.",
        ),
    ] = "sequence_scramble,surface_shuffle,greasy_interface,charge_swap",
    n_per_kind: Annotated[int, typer.Option("--n-per-kind")] = 1,
    repack: Annotated[bool, typer.Option("--repack/--no-repack")] = True,
    chains: Annotated[str | None, typer.Option("--chains")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Generate systematic adversarial property-matched negative decoys for judge certification."""
    pose = dm.Pose.from_file(structure, chains=_parse_chains(chains), device=device)
    kind_list = [k.strip() for k in kinds.split(",") if k.strip()]
    generated = dm.make_decoys(
        pose,
        interface=partners,
        kinds=kind_list,
        n_per_kind=n_per_kind,
        repack=repack,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[dict[str, object]] = []
    for dec in generated:
        out_file = output_dir / f"{dec.pose.name}.pdb"
        dec.pose.save(out_file)
        d_meta = dec.to_dict()
        d_meta["path"] = str(out_file)
        saved.append(d_meta)
    if json_out:
        typer.echo(_dump_json(saved))
        return
    console.print(
        f"[bold green]Generated {len(saved)} adversarial decoy(s)[/bold green] in {output_dir}"
    )


@app.command()
def triage(
    structure: Annotated[Path, typer.Argument(help="Input PDB/mmCIF structure file.")],
    partners: Annotated[
        str | None,
        typer.Option(
            "-i",
            "--interface",
            help="Interface split (auto-inferred on 2-chain/antibody complexes).",
        ),
    ] = None,
    prepare_ligands: Annotated[
        bool,
        typer.Option(
            "--prepare-ligands", help="Parameterize small-molecule ligands with RosettaGenFF."
        ),
    ] = False,
    ph: Annotated[float, typer.Option("--ph")] = 7.4,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """One-command Glass-Box autopilot: auto-detect modality, diagnose defects, list DO-NOT-MUTATE sites, and plan fixes."""
    tb = dm.AgentToolbox(dm.AgentWorkspace(default_device=device))
    resp = tb.call(
        "guided_triage",
        {
            "path": str(structure),
            "interface": partners,
            "prepare_ligands": prepare_ligands,
            "ph": ph,
        },
    )
    if not resp.ok:
        raise typer.BadParameter(f"{resp.error_type}: {resp.error_message}")
    if json_out:
        typer.echo(_dump_json(resp.to_dict()))
        return
    console.print(f"[bold cyan]{resp.summary}[/bold cyan]")
    for g in resp.guardrails:
        console.print(f"[yellow]Guardrail:[/yellow] {g}")
    for step in resp.data.get("recommended_action_plan", []):
        console.print(f"  {step['step']}. [green]{step['tool']}[/green] — {step['why']}")


@app.command()
def antibody(
    structure: Annotated[Path, typer.Argument(help="Input antibody / VHH complex PDB or mmCIF.")],
    epitope: Annotated[
        str | None,
        typer.Option("--epitope", help="Comma-separated epitope specs, e.g. 'C:45,C:48-52'."),
    ] = None,
    ph: Annotated[float, typer.Option("--ph")] = 7.4,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run IMGT VH/VHH/VL annotation, Germinal paratope/CDR-helix audit, and Raybould TAP developability."""
    pose = dm.Pose.from_file(structure, device=device)
    ep_list = [e.strip() for e in epitope.split(",") if e.strip()] if epitope else None
    rep = dm.analyze_antibody_interface(pose, target_epitope=ep_list, ph=ph)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    typer.echo(rep.to_markdown())


@app.command()
def solvation(
    structure: Annotated[Path, typer.Argument(help="Input complex PDB or mmCIF.")],
    partners: Annotated[
        str, typer.Option("-i", "--interface", help="Interface split, e.g. 'E_I' or 'HL_A'.")
    ],
    grid_spacing: Annotated[float, typer.Option("--grid-spacing")] = 0.85,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run Wesson-Eisenberg ASP desolvation decomposition and 3D enclosed cavity-water analysis."""
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.analyze_interface_solvation(pose, partners, grid_spacing=grid_spacing)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    typer.echo(rep.to_markdown())


@app.command("ph-switch")
def ph_switch(
    structure: Annotated[Path, typer.Argument(help="Input complex PDB or mmCIF.")],
    partners: Annotated[
        str, typer.Option("-i", "--interface", help="Interface split, e.g. 'A_D'.")
    ],
    ph_high: Annotated[float, typer.Option("--ph-high")] = 7.4,
    ph_low: Annotated[float, typer.Option("--ph-low")] = 5.5,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compute Wyman-linkage + Born-desolvation pH-switch binding shift (e.g. blood 7.4 vs endosome 5.5)."""
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.analyze_ph_switch(pose, partners, ph_high=ph_high, ph_low=ph_low)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(
        f"[bold cyan]pH Switch ({partners}, {ph_high} -> {ph_low}):[/bold cyan] "
        f"ddG = {rep.ddg_ph_switch.value:+.3f} kcal/mol | interface His={rep.n_interface_histidines} | "
        f"acid_releasing={rep.is_acid_releasing_switch}"
    )


@app.command()
def mlip(
    structure: Annotated[Path, typer.Argument(help="Input PDB or mmCIF structure.")],
    partners: Annotated[
        str | None,
        typer.Option("-i", "--interface", help="Optional interface split for binding dG."),
    ] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Score atomic potential energy (kcal/mol) and forces via Demotic's pluggable MLIP interface."""
    pose = dm.Pose.from_file(structure, device=device)
    scorer = dm.MLIPScoreFunction(device=pose.device)
    if partners:
        brep = scorer.score_binding(pose, partners)
        if json_out:
            typer.echo(_dump_json(brep.to_dict()))
            return
        console.print(
            f"[bold cyan]MLIP ({brep.backend_name}, {partners}):[/bold cyan] "
            f"dG_bind = {brep.dG_bind.value:+.2f} kcal/mol"
        )
        return
    rep = scorer.score_pose(pose)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(
        f"[bold cyan]MLIP ({rep.backend_name}):[/bold cyan] "
        f"E = {rep.energy.value:+.2f} kcal/mol | fmax = {rep.fmax_kcal_mol_A:.2f} kcal/(mol*A)"
    )


@app.command("route-assay")
def route_assay(
    structure: Annotated[Path, typer.Argument(help="Input PDB or mmCIF structure.")],
    is_cyclic: Annotated[bool, typer.Option("--cyclic")] = False,
    noncanonical: Annotated[bool, typer.Option("--noncanonical")] = False,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Recommend wet-lab synthesis/expression route (SPPS, display, E. coli, CHO/HEK) & QC checks."""
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.route_to_assay(pose, is_cyclic=is_cyclic, has_noncanonical_aa=noncanonical)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(
        f"[bold cyan]Assay Routing ({rep.modality}, {rep.total_length} aa):[/bold cyan] "
        f"primary={rep.primary_route} | cost={rep.cost_class} | turnaround={rep.turnaround_class}"
    )


@app.command("audit-spec")
def audit_spec(
    structure: Annotated[
        Path, typer.Argument(help="Target antigen/receptor PDB or mmCIF structure.")
    ],
    required: Annotated[
        str,
        typer.Option(
            "--required", help="Comma-separated required epitope labels (e.g. 'E:40-45,E:57')."
        ),
    ] = "",
    forbidden: Annotated[
        str, typer.Option("--forbidden", help="Comma-separated soft forbidden patch labels.")
    ] = "",
    hard_forbidden: Annotated[
        str,
        typer.Option(
            "--hard-forbidden",
            help="Comma-separated hard-forbidden labels (glycans/catalytic sites; strict precedence over required).",
        ),
    ] = "",
    min_sep: Annotated[
        float, typer.Option("--min-sep", help="Minimum 3D heavy-atom separation (A).")
    ] = 10.0,
    strict: Annotated[bool, typer.Option("--strict")] = False,
    device: Annotated[str, typer.Option("--device")] = "auto",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Pre-flight 3D physical & logical design spec satisfiability audit (prevents wasted GPU runs)."""
    pose = dm.Pose.from_file(structure, device=device)
    req_list = [s.strip() for s in required.split(",") if s.strip()]
    forb_list = [s.strip() for s in forbidden.split(",") if s.strip()]
    hard_list = [s.strip() for s in hard_forbidden.split(",") if s.strip()]
    rep = dm.audit_design_spec(
        pose,
        required_epitope=req_list,
        forbidden_patches=forb_list,
        hard_forbidden=hard_list,
        min_sep_A=min_sep,
        strict=strict,
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(
        f"[bold cyan]Pre-Flight Spec Audit ({rep.target_name}):[/bold cyan] "
        f"satisfiable={rep.satisfiable} | verdict={rep.verdict} | "
        f"required={len(rep.required_resolved)} -> reconciled={len(rep.reconciled_required)} | "
        f"conflicts={len(rep.conflicts)}"
    )


@app.command("validate-ref")
def validate_ref(
    structure: Annotated[
        Path, typer.Argument(help="Reference complex PDB/mmCIF structure (e.g. 2PTC.pdb).")
    ],
    partners: Annotated[
        str, typer.Option("-i", "--interface", help="Interface split, e.g. 'E_I'.")
    ] = "E_I",
    repeats: Annotated[int, typer.Option("--repeats", help="Timing repeats.")] = 3,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run Demotic's independent reference-agreement validation suite (stats, ipSAE/pDockQ2, DockQ v2, S_c/SASA)."""
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.run_reference_validation_suite(pose, interface=partners, timing_repeats=repeats)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(rep.to_markdown())


@app.command("export-repro")
def export_repro(
    structure: Annotated[Path, typer.Argument(help="Input PDB/mmCIF structure to bundle.")],
    out_dir: Annotated[
        Path,
        typer.Option("-o", "--out", help="Output directory for Workflow Run RO-Crate package."),
    ],
    partners: Annotated[
        str | None, typer.Option("-i", "--interface", help="Optional interface split, e.g. 'E_I'.")
    ] = "E_I",
    name: Annotated[
        str, typer.Option("--name", help="Reproduction package name.")
    ] = "demotic_repro",
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Export an independently runnable Workflow Run RO-Crate reproduction package."""
    rep = dm.export_reproduction_package(
        out_dir,
        structure_path=structure,
        interface=partners,
        device=device,
        package_name=name,
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(
        f"[bold green]Exported Workflow Run RO-Crate package:[/bold green] {rep.package_dir} "
        f"(replay: `python {rep.replay_script_path}`)"
    )


@app.command("verify-repro")
def verify_repro(
    package_dir: Annotated[Path, typer.Argument(help="Exported reproduction package directory.")],
    device: Annotated[str | None, typer.Option("--device")] = None,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Independently replay and verify a Workflow Run RO-Crate reproduction package."""
    rep = dm.verify_reproduction_package(package_dir, device_override=device)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(rep.to_markdown())
    if not rep.reproduced:
        raise typer.Exit(code=1)


@app.command("repair-spec")
def repair_spec(
    structure: Annotated[
        Path, typer.Argument(help="Target antigen/receptor PDB or mmCIF structure.")
    ],
    required: Annotated[
        str, typer.Option("--required", help="Comma-separated required epitope labels.")
    ] = "",
    forbidden: Annotated[
        str, typer.Option("--forbidden", help="Comma-separated soft forbidden patch labels.")
    ] = "",
    hard_forbidden: Annotated[
        str,
        typer.Option(
            "--hard-forbidden",
            help="Comma-separated hard-forbidden labels (strict precedence over required).",
        ),
    ] = "",
    min_sep: Annotated[
        float, typer.Option("--min-sep", help="Minimum 3D heavy-atom separation (A).")
    ] = 10.0,
    max_span: Annotated[
        float, typer.Option("--max-span", help="Maximum paratope diameter (A).")
    ] = 32.0,
    out_yaml: Annotated[
        Path | None, typer.Option("-o", "--out-yaml", help="Optional path to write repaired YAML.")
    ] = None,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Automatically repair physical, burial, steric, and span conflicts in a design spec."""
    pose = dm.Pose.from_file(structure, device=device)
    req_list = [s.strip() for s in required.split(",") if s.strip()]
    forb_list = [s.strip() for s in forbidden.split(",") if s.strip()]
    hard_list = [s.strip() for s in hard_forbidden.split(",") if s.strip()]
    rep = dm.repair_design_spec(
        pose,
        required_epitope=req_list,
        forbidden_patches=forb_list,
        hard_forbidden=hard_list,
        min_sep_A=min_sep,
        max_paratope_span_A=max_span,
    )
    if out_yaml is not None:
        dm.atomic_write_text(out_yaml, rep.spec.to_yaml())
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(rep.to_markdown())


@app.command("next-action")
def next_action_cmd(
    artifact: Annotated[Path, typer.Argument(help="Path to a CanonicalCampaignArtifact JSON.")],
    budget_usd: Annotated[
        float, typer.Option("--budget", help="Remaining compute budget (USD).")
    ] = 1000.0,
    spec_ok: Annotated[
        bool, typer.Option("--spec-ok/--spec-bad", help="Pre-flight spec satisfiability.")
    ] = True,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compute the optimal strategic next campaign action from a canonical campaign artifact."""
    art = dm.CanonicalCampaignArtifact.load(artifact)
    attr = dm.attribute_failures(art, min_confirm_draws=art.min_confirm_draws)
    dom_rate = attr.causes[0].fraction_affected if attr.causes else 0.0
    state = art.to_decision_state(
        spec_satisfiable=spec_ok,
        remaining_budget_usd=budget_usd,
        dominant_failure_cause=attr.dominant_pillar,
        dominant_failure_rate=dom_rate,
    )
    rep = dm.recommend_campaign_action(state)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(rep.to_markdown())


@app.command("export-dossier")
def export_dossier_cmd(
    artifact: Annotated[Path, typer.Argument(help="Path to a CanonicalCampaignArtifact JSON.")],
    out_dir: Annotated[
        Path, typer.Option("-o", "--out", help="Output directory for HTML/MD/JSON dossier.")
    ],
    top_k: Annotated[int, typer.Option("--top-k", help="Max shortlist candidates.")] = 10,
    budget_usd: Annotated[
        float, typer.Option("--budget", help="Remaining compute budget (USD).")
    ] = 1000.0,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Export a unified HTML + Markdown + JSON campaign & shortlist review dossier."""
    art = dm.CanonicalCampaignArtifact.load(artifact)
    rep = dm.export_campaign_dossier(
        art, out_dir=out_dir, top_k=top_k, remaining_budget_usd=budget_usd
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(
        f"[bold green]Exported Campaign Review Dossier:[/bold green] {rep.html_path} "
        f"(decision={rep.decision.action.upper()}, {rep.n_passing}/{rep.n_designs} passing)"
    )


@app.command("glycan-shield")
def glycan_shield_cmd(
    structure: Annotated[Path, typer.Argument(help="Target or complex PDB/mmCIF structure.")],
    target_chains: Annotated[
        str,
        typer.Option("--target-chains", help="Comma-separated target chain IDs (default: all)."),
    ] = "",
    binder_chains: Annotated[
        str,
        typer.Option(
            "--binder-chains", help="Optional comma-separated binder chain IDs for clash check."
        ),
    ] = "",
    explicit_sites: Annotated[
        str, typer.Option("--sites", help="Optional explicit glycosylated residue labels.")
    ] = "",
    core_radius: Annotated[
        float, typer.Option("--core-radius", help="Core sphere radius around Asn ND2 (A).")
    ] = 10.0,
    cone_length: Annotated[
        float, typer.Option("--cone-length", help="Forward cone length along CG->ND2 (A).")
    ] = 16.0,
    half_angle: Annotated[
        float, typer.Option("--half-angle", help="Forward cone half-angle (deg).")
    ] = 55.0,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compute directional GlycoSHIELD N-glycan occlusion cones and optional binder clash report."""
    pose = dm.Pose.from_file(structure, device=device)
    t_list = [s.strip() for s in target_chains.split(",") if s.strip()] or None
    b_list = [s.strip() for s in binder_chains.split(",") if s.strip()] or None
    s_list = [s.strip() for s in explicit_sites.split(",") if s.strip()]
    # Derive unbound target chains BEFORE computing glycan_shield so binder chains never occlude target SASA
    # or leak into masked_target_residues!
    eff_t = t_list or ([c for c in pose.chains if c not in set(b_list)] if b_list else None)
    shield = dm.compute_glycan_cone_mask(
        pose,
        target_chains=eff_t,
        explicit_sites=s_list,
        core_radius_A=core_radius,
        cone_length_A=cone_length,
        cone_half_angle_deg=half_angle,
    )
    payload: dict[str, object] = {"glycan_shield": shield.to_dict()}
    clash = None
    if b_list:
        clash = dm.check_binder_glycan_clash(
            pose,
            target_chains=eff_t or [],
            binder_chains=b_list,
            explicit_sites=s_list,
            core_radius_A=core_radius,
            cone_length_A=cone_length,
            cone_half_angle_deg=half_angle,
        )
        payload["binder_glycan_clash"] = clash.to_dict()
    if json_out:
        typer.echo(_dump_json(payload))
        return
    console.print(shield.to_markdown())
    if clash is not None:
        console.print(
            f"[bold yellow]Binder Glycan Clash ({clash.verdict.upper()}):[/bold yellow] {clash.summary}"
        )


@app.command("proof-audit")
def proof_audit_cmd(
    structure: Annotated[
        Path | None, typer.Option("--structure", help="Optional target PDB/mmCIF structure.")
    ] = None,
    required: Annotated[
        str, typer.Option("--required", help="Comma-separated required epitope labels.")
    ] = "",
    forbidden: Annotated[
        str, typer.Option("--forbidden", help="Comma-separated soft forbidden labels.")
    ] = "",
    hard_forbidden: Annotated[
        str, typer.Option("--hard-forbidden", help="Comma-separated hard-forbidden labels.")
    ] = "",
    n_designs: Annotated[
        int | None, typer.Option("--n-designs", help="Cohort size N for FWER draw audit.")
    ] = None,
    sigma_w: Annotated[
        float | None, typer.Option("--sigma-w", help="Within-design measurement noise std.")
    ] = None,
    margin: Annotated[
        float | None, typer.Option("--margin", help="Distance |mean - threshold|.")
    ] = None,
    observed_draws: Annotated[
        int | None, typer.Option("--observed-draws", help="Observed confirmation draws per design.")
    ] = None,
    p_hit: Annotated[
        float | None, typer.Option("--p-hit", help="Marginal per-design hit probability.")
    ] = None,
    rho: Annotated[
        float | None, typer.Option("--rho", help="Pairwise portfolio failure correlation.")
    ] = None,
    portfolio_k: Annotated[
        int | None, typer.Option("--portfolio-k", help="Synthesis budget k.")
    ] = None,
    target_hit_prob: Annotated[
        float | None, typer.Option("--target-hit-prob", help="Target P(>=1 hit).")
    ] = None,
    kd_ratio: Annotated[
        float | None, typer.Option("--kd-ratio", help="Single-site K_D(off)/K_D(on) ratio.")
    ] = None,
    valency: Annotated[int, typer.Option("--valency", help="Current binder valency n.")] = 1,
    proxy_std: Annotated[
        float | None, typer.Option("--proxy-std", help="Proxy error std for Goodhart risk.")
    ] = None,
    select_frac: Annotated[
        float | None, typer.Option("--select-frac", help="Top-alpha selection fraction.")
    ] = None,
    target_plddt: Annotated[
        float | None,
        typer.Option(
            "--target-plddt",
            help="Optional target mean pLDDT (0-1 or 0-100) for fold-collapse guard.",
        ),
    ] = None,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run Demotic's 68-Family Proof-Carrying Causal Design Audit (Lean-4 certificates + GlycoSHIELD + DO-NOT-DO vetoes)."""
    pose = dm.Pose.from_file(structure, device=device) if structure is not None else None
    rep = dm.proof_carrying_audit(
        target_pose=pose,
        required_epitope=[s.strip() for s in required.split(",") if s.strip()],
        forbidden_patches=[s.strip() for s in forbidden.split(",") if s.strip()],
        hard_forbidden=[s.strip() for s in hard_forbidden.split(",") if s.strip()],
        n_designs=n_designs,
        sigma_w=sigma_w,
        threshold_margin=margin,
        observed_draws=observed_draws,
        p_hit=p_hit,
        portfolio_correlation_rho=rho,
        portfolio_k=portfolio_k,
        target_hit_prob=target_hit_prob,
        single_site_kd_ratio=kd_ratio,
        current_valency=valency,
        proxy_error_std=proxy_std,
        selection_fraction=select_frac,
        target_mean_plddt=target_plddt,
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(rep.to_markdown())


@app.command("reachability")
def reachability_cmd(
    structure: Annotated[Path, typer.Argument(help="Target PDB/mmCIF structure.")],
    required: Annotated[
        str, typer.Option("--required", help="Comma-separated required epitope labels/ranges.")
    ],
    explicit_sites: Annotated[
        str, typer.Option("--sites", help="Optional explicit N-glycan labels.")
    ] = "",
    contact_shell: Annotated[
        float, typer.Option("--shell", help="Fibonacci-sphere approach shell radius (A).")
    ] = 6.0,
    n_dirs: Annotated[
        int, typer.Option("--dirs", help="Number of Fibonacci directions per residue.")
    ] = 64,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run 6 A Fibonacci-sphere directional glycan-free epitope reachability audit."""
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.check_epitope_reachability(
        pose,
        required_epitope=[s.strip() for s in required.split(",") if s.strip()],
        explicit_glycan_sites=[s.strip() for s in explicit_sites.split(",") if s.strip()],
        contact_shell_A=contact_shell,
        n_directions=n_dirs,
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold cyan]Reachability ({rep.verdict.upper()}):[/bold cyan] {rep.summary}")


@app.command("reconcile-chains")
def reconcile_chains_cmd(
    reference: Annotated[Path, typer.Argument(help="Full-length reference target PDB/mmCIF.")],
    query: Annotated[Path, typer.Argument(help="Cropped/renumbered complex PDB/mmCIF.")],
    ref_chain: Annotated[
        str | None, typer.Option("--ref-chain", help="Reference chain ID.")
    ] = None,
    query_chain: Annotated[
        str | None, typer.Option("--query-chain", help="Query chain ID.")
    ] = None,
    labels: Annotated[
        str, typer.Option("--labels", help="Comma-separated reference residue labels to remap.")
    ] = "",
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Sequence-align a reference target chain against a cropped/renumbered complex chain."""
    ref_pose = dm.Pose.from_file(reference, device=device)
    qry_pose = dm.Pose.from_file(query, device=device)
    rep = dm.reconcile_chain_residue_numbering(
        ref_pose,
        qry_pose,
        ref_chain=ref_chain,
        query_chain=query_chain,
        labels_to_map=[s.strip() for s in labels.split(",") if s.strip()],
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold green]Chain Reconciliation:[/bold green] {rep.summary}")


@app.command("discover-epitopes")
def discover_epitopes_cmd(
    structure: Annotated[
        Path, typer.Argument(help="Target antigen/receptor PDB or mmCIF structure.")
    ],
    target_chains: Annotated[
        str, typer.Option("--target-chains", help="Optional comma-separated target chain IDs.")
    ] = "",
    hard_forbidden: Annotated[
        str,
        typer.Option(
            "--hard-forbidden", help="Comma-separated hard-forbidden residue labels/ranges."
        ),
    ] = "",
    explicit_sites: Annotated[
        str, typer.Option("--glycan-sites", help="Optional explicit N-glycan labels.")
    ] = "",
    patch_size: Annotated[
        int, typer.Option("--patch-size", help="Residues per discovered patch.")
    ] = 8,
    max_span: Annotated[
        float, typer.Option("--max-span", help="Max paratope CA-CA diameter (A).")
    ] = 26.0,
    top_k: Annotated[int, typer.Option("--top-k", help="Number of top epitopes to discover.")] = 3,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Auto-discover exposed, glycan-free, 6 A reachable, hotspot-enriched target epitopes."""
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.discover_designable_epitopes(
        pose,
        target_chains=[s.strip() for s in target_chains.split(",") if s.strip()] or None,
        hard_forbidden=[s.strip() for s in hard_forbidden.split(",") if s.strip()],
        explicit_glycan_sites=[s.strip() for s in explicit_sites.split(",") if s.strip()],
        patch_size=patch_size,
        max_paratope_span_A=max_span,
        top_k=top_k,
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold cyan]Discovered Epitopes:[/bold cyan] {rep.summary}")
    for ep in rep.epitopes:
        console.print(
            f"  #{ep.rank} score={ep.patch_score:.3f} span={ep.span_A:.1f} A "
            f"reach={ep.reachable_fraction:.2f} | {', '.join(ep.residues)}"
        )


@app.command("plan-campaign")
def plan_campaign_cmd(
    structure: Annotated[
        Path, typer.Argument(help="Target antigen/receptor PDB or mmCIF structure.")
    ],
    required: Annotated[
        str,
        typer.Option(
            "--required",
            help="Optional comma-separated required epitope labels (auto-discovered if omitted).",
        ),
    ] = "",
    forbidden: Annotated[
        str, typer.Option("--forbidden", help="Optional soft forbidden labels.")
    ] = "",
    hard_forbidden: Annotated[
        str, typer.Option("--hard-forbidden", help="Optional hard-forbidden labels.")
    ] = "",
    n_designs: Annotated[int, typer.Option("--n-designs", help="Number of designs N.")] = 48,
    sigma_w: Annotated[float, typer.Option("--sigma-w", help="Within-design noise std.")] = 0.063,
    threshold: Annotated[
        float, typer.Option("--threshold", help="Selection pass threshold.")
    ] = 0.70,
    margin: Annotated[float, typer.Option("--margin", help="True-positive margin.")] = 0.03,
    modality: Annotated[
        str, typer.Option("--modality", help="miniprotein or vhh_nanobody.")
    ] = "miniprotein",
    single_draw_icc: Annotated[
        float | None, typer.Option("--icc", help="Optional single-draw ICC(1,1).")
    ] = None,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compile a complete designability-certified, compute-priced binder campaign plan BEFORE GPU."""
    if modality not in {"miniprotein", "vhh_nanobody"}:
        raise typer.BadParameter(
            f"Unknown modality {modality!r}; expected 'miniprotein' or 'vhh_nanobody'."
        )
    pose = dm.Pose.from_file(structure, device=device)
    plan = dm.compile_campaign_plan(
        pose,
        required_epitope=[s.strip() for s in required.split(",") if s.strip()],
        forbidden_patches=[s.strip() for s in forbidden.split(",") if s.strip()],
        hard_forbidden=[s.strip() for s in hard_forbidden.split(",") if s.strip()],
        n_designs=n_designs,
        sigma_w=sigma_w,
        threshold=threshold,
        margin=margin,
        single_draw_icc=single_draw_icc,
        modality=modality,
    )
    if json_out:
        typer.echo(_dump_json(plan.to_dict()))
        return
    console.print(plan.to_markdown())


@app.command("site-clearance")
def site_clearance_cmd(
    structure: Annotated[Path, typer.Argument(help="Complex PDB or mmCIF structure.")],
    target_chains: Annotated[
        str, typer.Option("--target-chains", help="Comma-separated target chain IDs.")
    ],
    binder_chains: Annotated[
        str, typer.Option("--binder-chains", help="Comma-separated binder chain IDs.")
    ],
    site: Annotated[
        str, typer.Option("--site", help="Optional comma-separated target site residue specs.")
    ] = "",
    forbidden: Annotated[
        str, typer.Option("--forbidden", help="Optional comma-separated forbidden residue specs.")
    ] = "",
    geometry_source: Annotated[
        str, typer.Option("--geometry-source", help="raw, relaxed, or crystal.")
    ] = "raw",
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Audit element-aware Bondi VDW steric clearance & forbidden-patch contacts on a complex."""
    if geometry_source not in {"raw", "relaxed", "crystal"}:
        raise typer.BadParameter(
            f"Unknown geometry_source {geometry_source!r}; expected raw, relaxed, or crystal."
        )
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.check_site_steric_clearance(
        pose,
        target_chains=[s.strip() for s in target_chains.split(",") if s.strip()],
        binder_chains=[s.strip() for s in binder_chains.split(",") if s.strip()],
        site_residues=[s.strip() for s in site.split(",") if s.strip()],
        forbidden_residues=[s.strip() for s in forbidden.split(",") if s.strip()],
        geometry_source=geometry_source,
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(rep.to_markdown())


@app.command("icc-variance")
def icc_variance_cmd(
    cohort_json: Annotated[
        Path,
        typer.Argument(
            help="JSON mapping design_id -> {seed_id: [draws...]} or design_id -> [draws...]."
        ),
    ],
    primary_floor: Annotated[
        float | None,
        typer.Option("--floor", help="Optional primary pass floor for convergence rate."),
    ] = None,
    target_reliability: Annotated[
        float, typer.Option("--target-reliability", help="Target Spearman-Brown reliability.")
    ] = 0.90,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Decompose between-seed vs within-seed ICC(1) and cohort single_draw_icc with Searle F-CI & Lean-4 certificate."""
    data = json.loads(cohort_json.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise typer.BadParameter("cohort_json must contain a top-level JSON object.")
    rep = dm.analyze_ensemble_variance(
        data,
        primary_floor=primary_floor,
        target_reliability=target_reliability,
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(rep.to_markdown())


@app.command("confirm-subset")
def confirm_subset_cmd(
    candidates_json: Annotated[Path, typer.Argument(help="JSON list of Stage-1 candidate dicts.")],
    threshold: Annotated[float, typer.Option("--threshold", help="Target pass threshold.")] = 0.70,
    sigma_w: Annotated[
        float | None,
        typer.Option("--sigma-w", help="Within-design noise std (auto-estimated if omitted)."),
    ] = None,
    total_draws: Annotated[
        int, typer.Option("--total-draws", help="Target cumulative draws per selected candidate.")
    ] = 8,
    mode: Annotated[
        str, typer.Option("--mode", help="provisional_and_borderline, top_k, or explicit_subset.")
    ] = "provisional_and_borderline",
    include_ids: Annotated[
        str, typer.Option("--include", help="Comma-separated candidate IDs to include explicitly.")
    ] = "",
    exclude_ids: Annotated[
        str, typer.Option("--exclude", help="Comma-separated candidate IDs to exclude.")
    ] = "",
    max_candidates: Annotated[int | None, typer.Option("--max-candidates")] = None,
    max_per_target: Annotated[int | None, typer.Option("--max-per-target")] = None,
    manifest_out: Annotated[
        Path | None,
        typer.Option("-o", "--manifest-out", help="Optional path to write Stage-2 JSON manifest."),
    ] = None,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Select a chosen/provisional Stage-2 confirmation subset, allocate disjoint seeds, and emit a portable manifest."""
    if mode not in {"provisional_and_borderline", "top_k", "explicit_subset"}:
        raise typer.BadParameter(
            f"Unknown mode {mode!r}; expected provisional_and_borderline, top_k, or explicit_subset."
        )
    raw_list = json.loads(candidates_json.read_text(encoding="utf-8"))
    if not isinstance(raw_list, list):
        raise typer.BadParameter("candidates_json must contain a JSON list of candidate objects.")
    specs = [
        dm.SubsetCandidateSpec(
            candidate_id=str(item["candidate_id"]),
            chains={str(k): str(v) for k, v in item["chains"].items()},
            interface=str(item["interface"]),
            stage1_draws=tuple(float(x) for x in item.get("stage1_draws", [])),
            stage1_seeds=tuple(int(s) for s in item.get("stage1_seeds", [])),
            target_id=item.get("target_id"),
        )
        for item in raw_list
    ]
    plan = dm.select_confirmation_subset(
        specs,
        target_threshold=threshold,
        sigma_w=sigma_w,
        stage2_total_draws=total_draws,
        selection_mode=mode,
        include_ids=[s.strip() for s in include_ids.split(",") if s.strip()],
        exclude_ids=[s.strip() for s in exclude_ids.split(",") if s.strip()],
        max_candidates=max_candidates,
        max_per_target=max_per_target,
    )
    if manifest_out is not None:
        plan.write_manifest(manifest_out)
    if json_out:
        typer.echo(_dump_json(plan.to_dict()))
        return
    console.print(plan.to_markdown())


@app.command("capabilities")
def capabilities_cmd(
    include_schemas: Annotated[
        bool,
        typer.Option("--include-schemas", help="Include full JSON schemas for all 98 MCP tools."),
    ] = False,
) -> None:
    """Emit Demotic's SHA-256-fingerprinted machine-readable capability manifest (for DeepSeek & ARAH)."""
    tb = dm.AgentToolbox(dm.AgentWorkspace(default_device="cpu"))
    typer.echo(_dump_json(tb.capability_manifest(include_tool_schemas=include_schemas)))


@app.command("project-kinematics")
def project_kinematics_cmd(
    structure: Annotated[Path, typer.Argument(help="Input PDB or mmCIF structure.")],
    output: Annotated[
        Path | None, typer.Option("-o", "--output", help="Optional output PDB/mmCIF path.")
    ] = None,
    n_iters: Annotated[int, typer.Option("--iters", help="POCS/SHAKE-RATTLE iterations.")] = 12,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run zero-parameter differentiable SE(3) POCS backbone projection + Lean-4 BackboneKin/StericPack certificates."""
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.project_pose_backbone(pose, n_iters=n_iters)
    if output is not None:
        rep.projected_pose.save(output)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold green]SE(3) Kinematics Projection:[/bold green] {rep.summary}")


@app.command("run-oracle")
def run_oracle_cmd(
    oracle_id: Annotated[
        str,
        typer.Argument(
            help="Oracle ID (any of the 14 keys in ORACLE_REGISTRY, e.g. backbone_kinematics, bindcraft_filters, orthogonal_selector, preregistered_comparison, virtual_cell_codesign)."
        ),
    ],
    structure: Annotated[
        Path | None, typer.Option("--structure", help="Optional PDB/mmCIF structure.")
    ] = None,
    config_json: Annotated[
        str, typer.Option("--config", help="Optional JSON object with oracle parameters.")
    ] = "{}",
    sealed_holdout: Annotated[bool, typer.Option("--sealed-holdout")] = False,
    seed: Annotated[int, typer.Option("--seed")] = 42,
    device: Annotated[str, typer.Option("--device")] = "cpu",
) -> None:
    """Execute a registered Demotic domain oracle and emit a SHA-256-sealed ARAH-compatible JSON evidence bundle."""
    if oracle_id not in dm.ORACLE_REGISTRY:
        raise typer.BadParameter(
            f"Unknown oracle_id {oracle_id!r}; expected one of {sorted(dm.ORACLE_REGISTRY)}."
        )
    cfg = json.loads(config_json)
    if not isinstance(cfg, dict):
        raise typer.BadParameter("--config must be a JSON object.")
    pose = dm.Pose.from_file(structure, device=device) if structure is not None else None
    bundle = dm.run_domain_oracle(
        oracle_id,
        pose=pose,
        config=cfg,
        sealed_holdout=sealed_holdout,
        seed=seed,
    )
    typer.echo(_dump_json(bundle.to_dict()))


@app.command("counterfactuals")
def counterfactuals_cmd(
    structure: Annotated[Path, typer.Argument(help="Complex PDB or mmCIF structure.")],
    partners: Annotated[
        str, typer.Option("-i", "--interface", help="Interface split spec, e.g. 'E_I'.")
    ],
    top_k: Annotated[int, typer.Option("--top-k")] = 8,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run causal interface counterfactual residue attribution with matched surface controls."""
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.probe_interface_counterfactuals(pose, partners, top_k=top_k)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold cyan]Causal Interface Counterfactuals:[/bold cyan] {rep.summary}")


@app.command("refine-portfolio")
def refine_portfolio_cmd(
    structure: Annotated[Path, typer.Argument(help="Input PDB/mmCIF/.cif.gz structure.")],
    output: Annotated[
        Path | None, typer.Option("-o", "--output", help="Optional output structure path.")
    ] = None,
    include_openmm: Annotated[
        bool, typer.Option("--openmm", help="Include AMBER ff14SB/GBn2 heavy-atom restrained arm.")
    ] = False,
    allow_breaks: Annotated[
        bool,
        typer.Option(
            "--allow-breaks", help="Allow loading severely distorted backbones prior to repair."
        ),
    ] = False,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run zero-training deterministic physics portfolio refinement & G4 feasibility selection."""
    pose = dm.Pose.from_file(structure, device=device, allow_chain_breaks=allow_breaks)
    rep = dm.refine_structure_portfolio(pose, include_openmm=include_openmm)
    if output is not None:
        rep.selected_pose.save(output)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold green]Physics Portfolio Refiner:[/bold green] {rep.summary}")


@app.command("hla-screen")
def hla_screen_cmd(
    sequence_or_path: Annotated[
        str, typer.Argument(help="1-letter sequence OR path to PDB/mmCIF structure.")
    ],
    chain: Annotated[
        str | None,
        typer.Option("--chain", help="Optional chain ID when screening a structure file."),
    ] = None,
    protected: Annotated[
        str,
        typer.Option("--protected", help="Comma-separated 1-based protected hotspot positions."),
    ] = "",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Screen a designed binder across 11 global MHC-I/II HLA supertypes with de-immunization proposals."""
    p = Path(sequence_or_path)
    src: str | dm.Pose = dm.Pose.from_file(p, device="cpu") if p.is_file() else sequence_or_path
    prot = [int(x.strip()) for x in protected.split(",") if x.strip()]
    rep = dm.screen_hla_immunogenicity(src, chain=chain, protected_positions_1based=prot)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold cyan]HLA Immunogenicity Screen:[/bold cyan] {rep.summary}")


@app.command("pk-window")
def pk_window_cmd(
    dose_mg: Annotated[float, typer.Option("--dose", help="Maintenance dose D (mg).")],
    volume_L: Annotated[float, typer.Option("--volume", help="Distribution volume V (L).")],
    half_life_h: Annotated[
        float, typer.Option("--half-life", help="Elimination half-life t_1/2 (h).")
    ],
    tau_h: Annotated[float, typer.Option("--tau", help="Dosing interval tau (h).")],
    c_eff: Annotated[
        float, typer.Option("--c-eff", help="Minimum effective trough concentration (mg/L).")
    ],
    c_tox: Annotated[
        float, typer.Option("--c-tox", help="Maximum tolerated peak concentration (mg/L).")
    ],
    loading: Annotated[
        bool, typer.Option("--loading-dose", help="Apply exact day-1 loading dose.")
    ] = False,
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Simulate multi-dose 1-compartment clinical PK window & Lean-4 PKCompartment.lean tau_max wall."""
    rep = dm.analyze_clinical_pk_window(
        dose_mg=dose_mg,
        volume_L=volume_L,
        half_life_h=half_life_h,
        dosing_interval_h=tau_h,
        c_eff_mg_L=c_eff,
        c_tox_mg_L=c_tox,
        use_loading_dose=loading,
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold magenta]Clinical PK Window:[/bold magenta] {rep.summary}")


@app.command("bindcraft-eval")
def bindcraft_eval_cmd(
    structure: Annotated[Path, typer.Argument(help="Complex PDB/mmCIF structure.")],
    partners: Annotated[
        str, typer.Option("-i", "--interface", help="Interface split spec, e.g. 'E_I'.")
    ],
    preset: Annotated[
        str,
        typer.Option(
            "--preset",
            help="Preset: miniprotein_default, peptide_strict, peptide_relaxed, challenging_glycoprotein, antibody_vhh.",
        ),
    ] = "miniprotein_default",
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Evaluate a complex against zero-PyRosetta Glass-Box BindCraft-compatible filter presets."""
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.evaluate_bindcraft_filters(pose=pose, interface=partners, preset=preset)
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold green]BindCraft Filter Eval:[/bold green] {rep.summary}")


@app.command("mint-figure")
def mint_figure_cmd(
    data_json: Annotated[Path, typer.Argument(help="Input JSON artifact file to plot.")],
    output_dir: Annotated[
        Path,
        typer.Option("-o", "--output-dir", help="Output directory for SVG, PNG, and .mint.json."),
    ],
    figure_id: Annotated[str, typer.Option("--id", help="Figure stem ID.")],
    kind: Annotated[
        str,
        typer.Option(
            "--kind",
            help="Chart type: pareto_front, calibration_reliability, boltzmann_landscape, pk_dosing_window, benchmark_shootout, hla_immunogenicity_profile.",
        ),
    ],
    title: Annotated[str, typer.Option("--title", help="Figure title.")],
    style: Annotated[str, typer.Option("--style")] = "nature_single",
) -> None:
    """Mint a cryptographically verifiable journal-grade SVG + PNG publication figure."""
    payload = json.loads(data_json.read_text(encoding="utf-8"))
    rep = dm.mint_publication_figure(
        payload,
        output_dir,
        figure_id=figure_id,
        kind=kind,
        title=title,
        journal_style=style,
        source_artifact_path=data_json,
    )
    typer.echo(_dump_json(rep.to_dict()))


@app.command("verify-figure")
def verify_figure_cmd(
    sidecar: Annotated[Path, typer.Argument(help="Path to <figure_id>.mint.json sidecar file.")],
) -> None:
    """Verify SHA-256 hashes and numeric caption claims of a minted publication figure."""
    rep = dm.verify_minted_figure(sidecar)
    typer.echo(_dump_json(rep.to_dict()))
    if not rep.verified:
        raise typer.Exit(code=1)


@app.command("rerank")
def rerank_cmd(
    structures: Annotated[
        list[Path],
        typer.Argument(help="Two or more candidate PDB/mmCIF/.cif.gz structures to rerank."),
    ],
    interface: Annotated[
        str | None,
        typer.Option("-i", "--interface", help="Optional complex interface split, e.g. 'E_I'."),
    ] = None,
    openmm: Annotated[
        bool, typer.Option("--openmm", help="Include OpenMM AMBER/GBn2 per-residue energy.")
    ] = False,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Rerank multi-model structural candidates using Demotic's orthogonal all-atom physics stream."""
    cands = {p.stem: p for p in structures}
    rep = dm.rerank_multimodel_candidates(
        cands, interface=interface, use_openmm=openmm, device=device
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold green]Orthogonal Physics Reranker:[/bold green] {rep.summary}")


@app.command("preregister-eval")
def preregister_eval_cmd(
    spec_json: Annotated[
        Path,
        typer.Argument(
            help="JSON file with panel_name, case_ids, conditions, baseline_scores, and candidate_scores."
        ),
    ],
) -> None:
    """Run condition-parity, exposure-safe, CRN + Le Cam/Fano pre-registered benchmark evaluation."""
    raw = json.loads(spec_json.read_text(encoding="utf-8"))
    spec = dm.BenchmarkProtocolSpec(
        panel_name=str(raw.get("panel_name", "sealed_panel")),
        case_ids=tuple(raw["case_ids"]),
        required_condition=dm.BenchmarkRunCondition(**raw["required_condition"]),
        alpha=float(raw.get("alpha", 0.05)),
        min_meaningful_delta=float(raw.get("min_meaningful_delta", 0.005)),
        prior_exposures=int(raw.get("prior_exposures", 0)),
    )
    rep = dm.evaluate_preregistered_comparison(
        spec,
        baseline_scores=raw["baseline_scores"],
        candidate_scores=raw["candidate_scores"],
        baseline_condition=dm.BenchmarkRunCondition(**raw["baseline_condition"]),
        candidate_condition=dm.BenchmarkRunCondition(**raw["candidate_condition"]),
    )
    typer.echo(_dump_json(rep.to_dict()))


@app.command("electrostatics")
def electrostatics_cmd(
    structure: Annotated[Path, typer.Argument(help="Input PDB/mmCIF/.cif.gz structure.")],
    interface: Annotated[
        str | None,
        typer.Option("-i", "--interface", help="Optional complex interface split, e.g. 'E_I'."),
    ] = None,
    ph: Annotated[float, typer.Option("--ph")] = 7.4,
    ionic_strength: Annotated[
        float, typer.Option("--ionic-strength", help="Ionic strength I (M).")
    ] = 0.15,
    device: Annotated[str, typer.Option("--device")] = "cpu",
    json_out: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Compute Debye-Huckel screened electrostatics and Thole-damped polarization energy."""
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.analyze_electrostatics(
        pose, interface=interface, ph=ph, ionic_strength_M=ionic_strength
    )
    if json_out:
        typer.echo(_dump_json(rep.to_dict()))
        return
    console.print(f"[bold cyan]Screened Electrostatics:[/bold cyan] {rep.summary}")


@app.command("spatial-tme")
def spatial_tme_cmd(
    tme_json: Annotated[
        Path,
        typer.Argument(help="JSON file with cell_coords_um, cell_types, and optional modality."),
    ],
) -> None:
    """Analyze 2D/3D spatial TME cell graph, immune infiltration, and Krogh/Thiele drug penetration."""
    raw = json.loads(tme_json.read_text(encoding="utf-8"))
    rep = dm.analyze_spatial_tme(
        raw["cell_coords_um"],
        raw["cell_types"],
        modality=raw.get("modality", "miniprotein"),
        infiltration_radius_um=float(raw.get("infiltration_radius_um", 35.0)),
    )
    typer.echo(_dump_json(rep.to_dict()))


@app.command("audit-claims")
def audit_claims_cmd(
    report_path: Annotated[
        Path, typer.Argument(help="Markdown/text report containing key=value numeric claims.")
    ],
    artifacts: Annotated[
        list[Path],
        typer.Option(
            "-a", "--artifact", help="Sealed JSON artifact file(s) to verify claims against."
        ),
    ],
    rel_tol: Annotated[float, typer.Option("--rel-tol")] = 1e-2,
) -> None:
    """Audit numeric claims in a report or manuscript against sealed Demotic JSON artifacts."""
    rep = dm.audit_manuscript_claims(
        report_text=report_path.read_text(encoding="utf-8"),
        artifacts=artifacts,
        rel_tol=rel_tol,
    )
    typer.echo(_dump_json(rep.to_dict()))
    if not rep.all_verified:
        raise typer.Exit(code=1)


@app.command("autopilot-brief")
def autopilot_brief_cmd(
    structure: Annotated[Path, typer.Argument(help="Input PDB/mmCIF/.cif.gz structure.")],
    interface: Annotated[
        str | None,
        typer.Option("-i", "--interface", help="Optional complex interface split, e.g. 'E_I'."),
    ] = None,
    preset: Annotated[str, typer.Option("--preset")] = "miniprotein_default",
    device: Annotated[str, typer.Option("--device")] = "cpu",
) -> None:
    """Emit a compact OpenBox Autopilot Brief with blockers, DO-NOT-DO vetoes, and next JSON tool call."""
    ws = dm.AgentWorkspace(default_device=device)
    tb = dm.AgentToolbox(ws)
    r_load = tb.call("load_pose", {"path": str(structure), "pose_id": "target"})
    if not r_load.ok:
        raise typer.BadParameter(str(r_load.error_message))
    resp = tb.call(
        "openbox_autopilot_brief", {"pose_id": "target", "interface": interface, "preset": preset}
    )
    typer.echo(_dump_json(resp.to_dict()))


@app.command("virtual-cell")
def virtual_cell_cmd(
    spec_json: Annotated[
        Path,
        typer.Argument(
            help="JSON spec for CellGemma closed-loop co-design or Pearson-Delta benchmark."
        ),
    ],
    structure: Annotated[
        Path | None,
        typer.Option(
            "-s",
            "--structure",
            help="Optional PDB/mmCIF structure for 3D HLA & acidic-TME coupling.",
        ),
    ] = None,
    interface: Annotated[
        str | None,
        typer.Option(
            "-i", "--interface", help="Optional interface split when --structure is given."
        ),
    ] = None,
    device: Annotated[str, typer.Option("--device")] = "cpu",
) -> None:
    """Run CellGemma virtual-cell-to-structure co-design or Pearson-Delta benchmark audit."""
    raw = json.loads(spec_json.read_text(encoding="utf-8"))
    if "observed_deltas" in raw and "predicted_deltas" in raw:
        brep = dm.evaluate_perturbation_benchmark(
            observed_deltas=raw["observed_deltas"],
            predicted_deltas=raw["predicted_deltas"],
            population_mean_delta=raw.get("population_mean_delta"),
            donor_or_cellline_cluster_sizes=raw.get("donor_or_cellline_cluster_sizes"),
            top_k=int(raw.get("top_k", 20)),
        )
        typer.echo(_dump_json(brep.to_dict()))
        return

    tumor_cs = dm.encode_cell_sentence(
        raw["tumor_expression_tpm"],
        cell_type=str(raw.get("tumor_cell_type", "solid_tumor")),
        tissue="tumor",
    )
    healthy_map = {
        str(org): dm.encode_cell_sentence(expr, cell_type=f"healthy_{org}", tissue=str(org))
        for org, expr in raw["healthy_vital_expression_tpm"].items()
    }
    priming_cfg = raw.get("priming_perturbation")
    priming_spec = (
        dm.PerturbationSpec(
            name=str(priming_cfg["name"]),
            perturbation_class=priming_cfg.get("perturbation_class", "small_molecule"),
            smiles=priming_cfg.get("smiles"),
            target_genes=tuple(priming_cfg.get("target_genes", ())),
            edit_mode=priming_cfg.get("edit_mode", "inhibition"),
            dose_uM=priming_cfg.get("dose_uM"),
            duration_h=float(priming_cfg.get("duration_h", 24.0)),
        )
        if priming_cfg is not None
        else None
    )
    pose = dm.Pose.from_file(structure, device=device) if structure is not None else None
    crep = dm.codesign_virtual_cell_to_structure(
        target_gene=str(raw["target_gene"]),
        tumor_cell=tumor_cs,
        healthy_vital_cells=healthy_map,
        priming_perturbation=priming_spec,
        pose=pose,
        interface=interface,
        preferred_modality=raw.get("preferred_modality", "igg_antibody"),
        median_vessel_distance_um=float(raw.get("median_vessel_distance_um", 110.0)),
        min_engageable_tpm=float(raw.get("min_engageable_tpm", 15.0)),
    )
    typer.echo(_dump_json(crep.to_dict()))


@app.command("catcif")
def catcif_cmd(
    action: Annotated[
        str, typer.Argument(help="Action: 'create', 'list', or 'verify' a CatCIF archive.")
    ],
    archive: Annotated[Path, typer.Argument(help="Path to .catcif archive.")],
    inputs: Annotated[
        list[Path] | None,
        typer.Option("-i", "--input", help="Input PDB/mmCIF structure(s) for 'create'."),
    ] = None,
    public_key: Annotated[
        str | None,
        typer.Option("--public-key", help="Optional hex Ed25519 public key for 'verify'."),
    ] = None,
    private_key: Annotated[
        str | None,
        typer.Option("--private-key", help="Optional hex Ed25519 private key for 'create'."),
    ] = None,
    require_attested: Annotated[
        bool,
        typer.Option(
            "--require-attested",
            help="Fail closed on 'verify' unless status is attested_asymmetric.",
        ),
    ] = False,
    expected_merkle_root: Annotated[
        str | None,
        typer.Option(
            "--expected-merkle-root",
            help="Optional expected RFC 6962 Merkle root hex for 'verify'.",
        ),
    ] = None,
) -> None:
    """MS-26: Create, list, or cryptographically verify Chaperone-compatible CatCIF archives."""
    act = action.strip().lower()
    if act == "create":
        if not inputs:
            raise typer.BadParameter("Provide at least one -i/--input structure for 'create'.")
        entries: dict[str, Path] = {p.stem: p for p in inputs}
        arch = dm.write_catcif_archive(archive, entries, ed25519_private_key=private_key)
        typer.echo(
            _dump_json(
                {
                    "archive_path": str(arch.archive_path),
                    "index_path": str(arch.index_path),
                    "n_entries": arch.n_entries,
                    "entries": arch.list_entries(),
                    "merkle_root_sha256": arch.merkle_root_sha256,
                }
            )
        )
    elif act == "list":
        arch = dm.CatCIFArchive.open(archive)
        typer.echo(
            _dump_json(
                {
                    "archive_path": str(arch.archive_path),
                    "n_entries": arch.n_entries,
                    "entries": arch.list_entries(),
                    "merkle_root_sha256": arch.merkle_root_sha256,
                }
            )
        )
    elif act == "verify":
        ver = dm.verify_catcif_archive(
            archive,
            ed25519_public_key=public_key,
            expected_merkle_root=expected_merkle_root,
            require_status="attested_asymmetric" if require_attested else None,
        )
        typer.echo(_dump_json(ver.to_dict()))
        if not ver.verified:
            raise typer.Exit(code=1)
    else:
        raise typer.BadParameter(f"Unknown catcif action {action!r}; expected create|list|verify.")


@app.command("kin-optimize")
def kin_optimize_cmd(
    structure: Annotated[str, typer.Argument(help="PDB/mmCIF or archive.catcif:entry_id.")],
    output: Annotated[
        Path | None, typer.Option("-o", "--output", help="Optional output PDB path.")
    ] = None,
    bb: Annotated[bool, typer.Option("--bb/--no-bb")] = False,
    chi: Annotated[bool, typer.Option("--chi/--no-chi")] = True,
    jump: Annotated[bool, typer.Option("--jump/--no-jump")] = False,
    max_iter: Annotated[int, typer.Option("--max-iter")] = 50,
    kin_dtype: Annotated[str, typer.Option("--kin-dtype")] = "float32",
    ca_restraint_sd: Annotated[float | None, typer.Option("--ca-restraint-sd")] = None,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """MS-21: tmol FoldForest/MoveMap torsion & jump minimization with Lean-4 certification."""
    if kin_dtype not in ("float32", "float64"):
        raise typer.BadParameter("kin_dtype must be 'float32' or 'float64'.")
    pose = dm.Pose.from_file(structure, device=device)
    dtype_lit: Literal["float32", "float64"] = "float64" if kin_dtype == "float64" else "float32"
    opt_pose, rep = dm.kin_optimize_pose(
        pose,
        bb=bb,
        chi=chi,
        jump=jump,
        max_iter=max_iter,
        kin_dtype=dtype_lit,
        ca_restraint_sd_A=ca_restraint_sd,
    )
    if output is not None:
        opt_pose.dump_pdb(output)
    typer.echo(_dump_json(rep.to_dict()))


@app.command("fragment-ligand")
def fragment_ligand_cmd(
    structure: Annotated[str, typer.Argument(help="Ligand-bound mmCIF/PDB or CatCIF URI.")],
    ligand_resname: Annotated[str | None, typer.Option("--ligand")] = None,
    max_fragments: Annotated[int, typer.Option("--max-fragments")] = 3,
    compute_gradients: Annotated[bool, typer.Option("--gradients/--no-gradients")] = True,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """MS-22: Sub-ligand R-group fragmentation & differentiable RosettaGenFF attribution."""
    rep = dm.decompose_ligand_fragments(
        structure,
        ligand_resname=ligand_resname,
        device=device,
        max_fragments=max_fragments,
        compute_gradients=compute_gradients,
    )
    typer.echo(_dump_json(rep.to_dict()))


@app.command("metal-na")
def metal_na_cmd(
    structure: Annotated[str, typer.Argument(help="Metal/nucleic-acid PDB/mmCIF or CatCIF URI.")],
    compute_gradients: Annotated[bool, typer.Option("--gradients/--no-gradients")] = True,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """MS-23: Native tmol metal coordination, nucleic-acid torsion & general-torsion analysis."""
    pose = dm.Pose.from_file(structure, remove_heterogens=False, device=device)
    rep = dm.analyze_metal_and_na_physics(pose, compute_gradients=compute_gradients)
    typer.echo(_dump_json(rep.to_dict()))


@app.command("batch-score")
def batch_score_cmd(
    structures: Annotated[
        list[str], typer.Argument(help="One or more PDB/mmCIF/CatCIF structure paths.")
    ],
    interface: Annotated[
        str | None, typer.Option("-i", "--interface", help="Optional interface split for dG_sep.")
    ] = None,
    verify_top_k_cpu: Annotated[int, typer.Option("--verify-top-k-cpu")] = 0,
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """MS-27: Heterogeneous GPU batched beta2016 total energy or rigid dG_separated."""
    poses = [dm.Pose.from_file(s, device=device) for s in structures]
    if interface is not None:
        rep = dm.batch_interface_ddg(poses, interface, verify_top_k_on_cpu=verify_top_k_cpu)
    else:
        rep = dm.batch_score_poses(poses, verify_top_k_on_cpu=verify_top_k_cpu)
    typer.echo(_dump_json(rep.to_dict()))


@app.command("artifact")
def artifact_cmd(
    path: Annotated[Path, typer.Argument(help="Artifact file to read safely within bounds.")],
    view: Annotated[str, typer.Option("--view")] = "raw",
    section: Annotated[str | None, typer.Option("--section")] = None,
    cursor: Annotated[int, typer.Option("--cursor")] = 0,
    max_lines: Annotated[int, typer.Option("--max-lines")] = 200,
    max_bytes: Annotated[int, typer.Option("--max-bytes")] = 20480,
    tail: Annotated[bool, typer.Option("--tail")] = False,
) -> None:
    """MS-29: Bounded agent-safe artifact reader (raw, sections, section, summary)."""
    v_lit: Literal["raw", "sections", "section", "summary"]
    if view == "raw":
        v_lit = "raw"
    elif view == "sections":
        v_lit = "sections"
    elif view == "section":
        v_lit = "section"
    elif view == "summary":
        v_lit = "summary"
    else:
        raise typer.BadParameter(f"Unknown view {view!r}; expected raw|sections|section|summary.")
    rep = dm.read_bounded_artifact(
        path,
        view=v_lit,
        section=section,
        cursor=cursor,
        max_lines=max_lines,
        max_bytes=max_bytes,
        tail=tail,
    )
    typer.echo(_dump_json(rep.to_dict()))


@app.command("campaign-inspect")
def campaign_inspect_cmd(
    campaign_dir: Annotated[Path, typer.Argument(help="Demotic/Chaperone campaign directory.")],
    view: Annotated[str, typer.Option("--view")] = "summary",
    rank_by: Annotated[str | None, typer.Option("--rank-by")] = None,
    max_items: Annotated[int, typer.Option("--max-items")] = 10,
) -> None:
    """MS-29: Read-only bounded decision view over a Demotic or Chaperone campaign directory."""
    cv_lit: Literal["summary", "failures", "funnel", "candidates"]
    if view == "summary":
        cv_lit = "summary"
    elif view == "failures":
        cv_lit = "failures"
    elif view == "funnel":
        cv_lit = "funnel"
    elif view == "candidates":
        cv_lit = "candidates"
    else:
        raise typer.BadParameter(
            f"Unknown campaign view {view!r}; expected summary|failures|funnel|candidates."
        )
    rep = dm.inspect_campaign(campaign_dir, view=cv_lit, rank_by=rank_by, max_items=max_items)
    typer.echo(_dump_json(rep.to_dict()))


@app.command("campaign-gate")
def campaign_gate_cmd(
    arm_name: Annotated[str, typer.Argument(help="Hypothesis arm name.")],
    n_passed: Annotated[int, typer.Option("--passed", help="Passing designs count.")],
    n_total: Annotated[int, typer.Option("--total", help="Total evaluated designs count.")],
    baseline_rate: Annotated[float, typer.Option("--baseline-rate")] = 0.05,
    target_rate: Annotated[float, typer.Option("--target-rate")] = 0.20,
    n_exposures: Annotated[int, typer.Option("--exposures")] = 1,
    alpha: Annotated[float, typer.Option("--alpha")] = 0.05,
) -> None:
    """MS-29/30: Wilson CI + zero-pass breaker + Lean-4 attainability campaign decision gate."""
    rep = dm.evaluate_campaign_gate(
        arm_name,
        n_passed=n_passed,
        n_total=n_total,
        baseline_rate=baseline_rate,
        target_rate=target_rate,
        alpha=alpha,
        n_exposures=n_exposures,
    )
    typer.echo(_dump_json(rep.to_dict()))


@app.command("minimal-repair")
def minimal_repair_cmd(
    structure: Annotated[str, typer.Argument(help="PDB/mmCIF or archive.catcif:entry_id.")],
    output: Annotated[
        Path | None, typer.Option("-o", "--output", help="Optional output PDB path.")
    ] = None,
    seal_catcif: Annotated[
        Path | None,
        typer.Option("--seal-catcif", help="Optional sealed Blame CatCIF archive path."),
    ] = None,
    scope: Annotated[str, typer.Option("--scope")] = "ca_backbone",
    budget_a2: Annotated[float | None, typer.Option("--budget-a2")] = None,
    max_outer_iters: Annotated[int, typer.Option("--max-outer-iters")] = 8,
    device: Annotated[str, typer.Option("--device")] = "cpu",
) -> None:
    """MS-31/32/35: Primal-dual minimal-intervention repair with Lean-4 displacement floor."""
    if scope not in ("ca_backbone", "heavy_atoms"):
        raise typer.BadParameter("scope must be 'ca_backbone' or 'heavy_atoms'.")
    scope_lit: Literal["ca_backbone", "heavy_atoms"] = (
        "heavy_atoms" if scope == "heavy_atoms" else "ca_backbone"
    )
    pose = dm.Pose.from_file(structure, device=device)
    repaired, cert = dm.project_minimal_intervention(
        pose,
        constraints=dm.MinimalConstraintSpec(scope=scope_lit),
        budget_A2=budget_a2,
        max_outer_iters=max_outer_iters,
    )
    if output is not None and not cert.irreparable_within_budget:
        repaired.dump_pdb(output)
    if seal_catcif is not None and not cert.irreparable_within_budget:
        dm.seal_minimal_intervention_catcif(pose, repaired, cert, seal_catcif)
    typer.echo(_dump_json(cert.to_dict()))
    if cert.irreparable_within_budget:
        raise typer.Exit(code=2)


@app.command("structural-reach")
def structural_reach_cmd(
    structure: Annotated[str, typer.Argument(help="PDB/mmCIF or archive.catcif:entry_id.")],
    interface: Annotated[
        str | None, typer.Option("-i", "--interface", help="Optional interface split e.g. E_I.")
    ] = None,
    max_dg: Annotated[float, typer.Option("--max-dg")] = -10.0,
    min_sc: Annotated[float | None, typer.Option("--min-sc")] = 0.55,
    min_dsasa: Annotated[float | None, typer.Option("--min-dsasa")] = 600.0,
    max_ablations: Annotated[int, typer.Option("--max-ablations")] = 8,
    noise_policy: Annotated[str, typer.Option("--noise-policy")] = "observed_device",
    device: Annotated[str, typer.Option("--device")] = "auto",
) -> None:
    """MS-33: Input-scoped residue ablation reach & GPU/CPU noise-floor ambiguity classifier."""
    pol_lit: Literal["observed_device", "cuda_bound", "cpu_cross_thread", "exact"]
    if noise_policy == "observed_device":
        pol_lit = "observed_device"
    elif noise_policy == "cuda_bound":
        pol_lit = "cuda_bound"
    elif noise_policy == "cpu_cross_thread":
        pol_lit = "cpu_cross_thread"
    elif noise_policy == "exact":
        pol_lit = "exact"
    else:
        raise typer.BadParameter(
            "noise_policy must be observed_device|cuda_bound|cpu_cross_thread|exact."
        )
    pose = dm.Pose.from_file(structure, device=device)
    rep = dm.analyze_structural_reach(
        pose,
        interface=interface,
        max_dG_separated=max_dg,
        min_sc=min_sc,
        min_dSASA=min_dsasa,
        max_ablations=max_ablations,
        noise_floor_policy=pol_lit,
    )
    typer.echo(_dump_json(rep.to_dict()))


@app.command("path-disagreement")
def path_disagreement_cmd(
    structure_a: Annotated[str, typer.Argument(help="Reference PDB/mmCIF or CatCIF URI.")],
    structure_b: Annotated[str, typer.Argument(help="Query PDB/mmCIF or CatCIF URI.")],
    n_waypoints: Annotated[int, typer.Option("--waypoints")] = 7,
    scope: Annotated[str, typer.Option("--scope")] = "ca_backbone",
    midpoint_out: Annotated[
        Path | None, typer.Option("--midpoint-out", help="Write consensus midpoint PDB if safe.")
    ] = None,
    device: Annotated[str, typer.Option("--device")] = "cpu",
) -> None:
    """MS-34: Geodesic path-feasibility & chirality conflict classifier between two structures."""
    if scope not in ("ca_backbone", "heavy_atoms"):
        raise typer.BadParameter("scope must be 'ca_backbone' or 'heavy_atoms'.")
    scope_lit: Literal["ca_backbone", "heavy_atoms"] = (
        "heavy_atoms" if scope == "heavy_atoms" else "ca_backbone"
    )
    pose_a = dm.Pose.from_file(structure_a, device=device)
    pose_b = dm.Pose.from_file(structure_b, device=device)
    rep = dm.assess_kinematic_path_disagreement(
        pose_a,
        pose_b,
        n_waypoints=n_waypoints,
        constraints=dm.MinimalConstraintSpec(scope=scope_lit),
    )
    if midpoint_out is not None and rep.consensus_safe and rep.consensus_midpoint_pose is not None:
        rep.consensus_midpoint_pose.dump_pdb(midpoint_out)
    typer.echo(_dump_json(rep.to_dict()))
