"""Production Typer + Rich command-line interface for Demotic."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import torch
import typer
from rich.console import Console
from rich.table import Table

import demotic as dm

app = typer.Typer(
    name="demotic",
    help="Demotic: Open-source, GPU-native, differentiable macromolecular modeling & design.",
    no_args_is_help=True,
)
console = Console()


def _parse_chains(chains: str | None) -> list[str] | None:
    if not chains:
        return None
    return [c.strip() for c in chains.split(",") if c.strip()]


@app.command()
def info() -> None:
    """Show installed engines, GPU/CUDA availability, and OpenMM platforms."""
    import openmm
    import tmol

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
    openmm_check: Annotated[bool, typer.Option("--openmm", help="Also score with OpenMM AMBER/GBn2.")] = False,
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
        typer.echo(json.dumps(payload, indent=2))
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
        assert isinstance(omm_d, dict)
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
        relaxed = dm.FastRelaxMover(sfxn, num_repeats=repeats, constrain_ca=constrain_ca).apply(pose)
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
    partners: Annotated[str, typer.Option("-i", "--interface", help="Interface spec, e.g. 'A_B' or 'HL_A'.")],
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
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        return

    table = Table(title=f"Interface Analysis: {structure.name} ({partners})")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("dG_separated (REU)", f"{rep.dG_separated:.2f} ± {rep.dG_separated_std:.2f}")
    table.add_row("dG_cross (REU)", f"{rep.dG_cross:.2f}")
    table.add_row("dSASA_int (A^2)", f"{rep.dSASA_int:.1f} (polar: {rep.dSASA_polar:.1f}, apolar: {rep.dSASA_hydrophobic:.1f})")
    table.add_row("dG / dSASA * 100", f"{rep.dG_per_dSASA:.2f}")
    table.add_row("Shape Complementarity (Sc)", f"{rep.sc_value:.4f} (median d={rep.sc_median_distance:.3f} A)")
    table.add_row("Interface PackStat", f"{rep.interface_packstat:.3f} (global: {rep.packstat:.3f})")
    table.add_row("Interface H-bonds", f"{rep.interface_hbonds} (energy: {rep.interface_hbond_energy:.2f} REU)")
    table.add_row("Delta Unsat H-bonds (dBUNS)", str(rep.delta_unsat_hbonds))
    table.add_row("Interface Salt Bridges", str(rep.interface_salt_bridges))
    table.add_row("Interface Residues", f"{rep.interface_nres_a} + {rep.interface_nres_b} ({rep.interface_hydrophobicity_pct:.1f}% hydrophobic)")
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
        typer.echo(json.dumps([r.to_dict() for r in results], indent=2))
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
        typer.echo(json.dumps(rep.to_dict(), indent=2))
        return

    table = Table(title=f"Structural Quality Report: {structure.name}")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right", style="bold")
    table.add_row("Residues / Atoms", f"{rep.n_residues} / {rep.n_atoms}")
    table.add_row("MolProbity Clashscore", f"{rep.clashscore:.2f} ({rep.n_clashes} clashes, max overlap {rep.max_clash_overlap:.2f} A)")
    table.add_row("Ramachandran Favored", f"{rep.rama_favored_pct:.1f}%")
    table.add_row("Ramachandran Allowed", f"{rep.rama_allowed_pct:.1f}%")
    table.add_row("Ramachandran Outliers", f"{rep.rama_outlier_pct:.1f}%")
    table.add_row("Cis non-Pro peptides", str(rep.n_cis_nonpro))
    table.add_row("Secondary Structure", f"H={rep.helix_pct:.1f}% E={rep.sheet_pct:.1f}% C={rep.coil_pct:.1f}%")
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
        typer.echo(json.dumps(payload, indent=2))
        return
    console.print(
        f"[bold green]DockQ = {rep.dockq:.4f} ({rep.capri_class})[/bold green] | "
        f"fnat={rep.fnat:.3f} ({rep.n_recovered_contacts}/{rep.n_native_contacts}) | "
        f"iRMSD={rep.irmsd:.3f} A | LRMSD={rep.lrmsd:.3f} A"
    )
