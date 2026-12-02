<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/demotic-social-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/demotic-social.png">
    <img src="assets/brand/demotic-social.png" alt="demotic: Model molecules. Verify the physics. PyTorch physics and Lean-4 checks for proteins, ligands, RNA, and ensembles." width="100%">
  </picture>
</p>

# Demotic

**Molecular modeling, design, and formal physics checks on PyTorch, OpenMM, and Lean 4.**

[![Version 0.14.0](https://img.shields.io/badge/version-0.14.0-brightgreen.svg)](pyproject.toml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](pyproject.toml)
[![License: Modified MIT](https://img.shields.io/badge/License-Modified%20MIT-blue.svg)](LICENSE)

Model proteins, small-molecule ligands, RNA, DNA, and conformational ensembles in one Python package. You score coordinates with GPU Rosetta `beta2016`, OpenMM AMBER, or 83-element ML potentials. Compute real Connolly shape complementarity, PackStat, and buried unsatisfied H-bonds in C++17 instead of relying on hardcoded placeholders. Check geometry, draw budgets, selectivity walls, and dosing windows against 40 exact rational barriers mirrored from Lean 4 before spending GPU time.

The name comes from the Demotic script on the Rosetta Stone. Use Demotic from Python, from 53 CLI commands, or from an AI coding agent over its 85-tool MCP server.

---

## Install

Install Python 3.12+ and a C++17 compiler (`g++` or `clang++`) for the OpenMP surface engine.

```bash
git clone https://github.com/Hazqeel09/demotic.git
cd demotic

# GPU setup (CUDA 13 + ligand parameterization)
uv sync --extra cu13 --extra ligand --group dev

# CUDA 12
uv sync --extra cu12 --extra ligand --group dev

# CPU-only core
uv sync --group dev

# Check PyTorch/CUDA, tmol, and OpenMM platforms
uv run demotic info
```

---

## Quickstart

Run these three examples against the experimental structures in `tests/fixtures/`.

### 1. Score an interface and evaluate BindCraft filters

Load PDB, mmCIF, or gzipped `.pdb.gz` and `.cif.gz` files onto GPU or CPU. Compute PyTorch coordinate gradients, C++17 Connolly shape complementarity, and BindCraft filter verdicts that point to the exact repair tool when a gate fails.

```python
import demotic as dm

pose = dm.Pose.from_file("tests/fixtures/2PTC.pdb", device="auto")

# Dual-physics energies and PyTorch coordinate gradients
sfxn = dm.get_fa_scorefxn(device=pose.device)
energy, grad = sfxn.score_and_grad(pose)
mm = dm.OpenMMScoreFunction(solvent="gbn2").score_breakdown(pose)

# C++17 Connolly Sc, PackStat, H-bonds, and dBUNS
iface = dm.InterfaceAnalyzer("E_I", pack_separated=False, compute_sc=True).analyze(pose)
print(f"Sc={iface.sc_value:.3f}, dG={iface.dG_separated:.2f} REU, H-bonds={iface.interface_hbonds}")
# -> Sc=0.766, dG=-40.23 REU, H-bonds=11

# BindCraft filters without PyRosetta
bc = dm.evaluate_bindcraft_filters(
    pose=pose,
    interface="E_I",
    preset="peptide_relaxed",
    metrics={"plddt": 92.0, "i_ptm": 0.85, "i_pae": 3.2},
)
print(bc.summary)
# -> BindCraft `peptide_relaxed`: FAILED (4 passed, 1 failed, sole_blocker=delta_unsat_hbonds -> steer_pose).
```

### 2. Compile a pre-flight plan and refine distorted backbones

Check epitope accessibility and draw schedules before starting a generation sweep. Then refine backbones with deterministic SE(3) POCS projection and rotamer packing under hard chirality and bond-length gates.

```python
import demotic as dm

ubq = dm.Pose.from_file("tests/fixtures/1UBQ.pdb", device="cpu")

# Discover exposed, glycan-free, 6 A reachable epitopes and price the draw schedule
plan = dm.compile_campaign_plan(ubq, n_designs=48, sigma_w=0.063, margin=0.03)
print(plan.summary)
# -> APPROVED campaign plan for `1UBQ`: designability=eligible (8/8 reachable, score=0.95), schedule=halving-anymax-2/6/16 (312 evals)

# Deterministic physics portfolio refinement with Lean-4 BackboneKin + KabschRigid checks
refined = dm.refine_structure_portfolio(ubq, arms=("raw", "pocs", "pack", "pocs_pack"))
print(refined.selected_arm, refined.kinematics_certificate.verdict, refined.rigidity_certificate.verdict)
# -> pocs_pack certified certified

# Causal interface residue attribution with matched surface controls
ptc = dm.Pose.from_file("tests/fixtures/2PTC.pdb", device="cpu")
cf = dm.probe_interface_counterfactuals(ptc, interface="E_I", top_k=5)
print(cf.summary)
# -> Causal interface counterfactual probe (E_I): 38 interface residues, 53 cross-chain edges; top levers=[I:15(LYS,+20.1), I:17(ARG,+13.1), E:39(TYR,+8.6), E:57(HIS,+8.2)]; destabilizing defects=0; matched controls separated=True (signal ratio=11298.5x).
```

### 3. Reweight ensembles, screen clinical safety, and mint verified figures

Reweight conformational ensembles with Kish ESS collapse checks, screen HLA T-cell epitopes and multi-dose clinical PK windows, and write SVG+PNG figures sealed with SHA-256 sidecars.

```python
from pathlib import Path
import demotic as dm

# Boltzmann importance reweighting (F, <E>, S, Cv, and Kish ESS collapse guard)
ens = dm.reweight_boltzmann_ensemble(
    [-10.0, -9.8, -9.6, -9.5, -9.2, -9.0],
    observables={"rg_A": [11.0, 11.2, 11.5, 11.8, 12.1, 12.4]},
    temperature_K=300.0,
)
print(ens.summary)
# -> Boltzmann reweighting (N=6, T=300.0 K): F=-9.608 kcal/mol, <E>=-9.691 +/- 0.298, Cv=0.0005, Kish ESS=4.68/6 (78.0%).

# 11-supertype MHC-I/II screen with hotspot-preserving de-immunization proposals
hla = dm.screen_hla_immunogenicity("GGGAGILGFVFTLGGGADDDDEEEE", protected_positions_1based=[6, 7])
print(hla.summary)
# -> HLA immunogenicity (demotic_supertype_pssm_v1, L=25, 11 supertypes): risk=moderate, 5 strong hit(s) (MHC-I=1, MHC-II=4), pop-weighted burden=3.49/100aa, 5 de-immunization proposal(s).

# Multi-dose clinical PK window checked against Lean-4 PKCompartment.lean
pk = dm.analyze_clinical_pk_window(
    dose_mg=100.0,
    volume_L=10.0,
    half_life_h=12.0,
    dosing_interval_h=12.0,
    c_eff_mg_L=8.0,
    c_tox_mg_L=25.0,
    use_loading_dose=True,
)
print(pk.summary)
# -> CERTIFIED (PKCompartment.lean): C_ss=[10, 20] inside [8, 25] mg/L (tau=12.0 <= tau_max=19.7 h, loading_dose=200.00 mg).

# Journal-grade SVG + PNG bound via SHA-256 sidecar to source data and caption claims
fig = dm.mint_publication_figure(
    pk.to_dict(),
    Path("figures"),
    figure_id="pk_window",
    kind="pk_dosing_window",
    title="Multi-Dose Clinical PK Window",
    caption_claims={"c_ss_peak_mg_L": round(pk.c_ss_peak_mg_L, 5)},
)
assert dm.verify_minted_figure(fig.sidecar_path).verified
```

---

## Capabilities

| Domain | Key APIs | What you get |
| :--- | :--- | :--- |
| **Physics & MLIPs** | `get_fa_scorefxn`, `OpenMMScoreFunction`, `MLIPScoreFunction`, `HyFFBackend` | GPU Rosetta `beta2016`, OpenMM AMBER/GBn2, 83-element MLIPs, conservative-force audit, and multi-fidelity control variates. |
| **Interfaces & BindCraft** | `InterfaceAnalyzer`, `AlanineScanner`, `evaluate_bindcraft_filters`, `analyze_interface_solvation` | C++17 Connolly $S_c$, PackStat, H-bonds, $\Delta\text{BUNS}$, cavity waters, and BindCraft JSON interop. |
| **SE(3) Refinement** | `BackboneKinematicsProjector`, `project_pose_backbone`, `refine_structure_portfolio`, `PhysicsSteeringGuide` | Gap-safe sub-millisecond SE(3) POCS projection, deterministic physics portfolios, and batched differentiable steering. |
| **Ligands, RNA & Ions** | `LigandInterfaceAnalyzer`, `evaluate_ligand_posebusters`, `evaluate_nucleic_acid_structure`, `evaluate_ion_coordination` | RosettaGenFF + PLIP strain, PoseBusters 2024 symmetry RMSD, RNA/DNA C1' TM-score, and ion shells. |
| **Predictor Confidence** | `compute_interface_confidence`, `Pose.from_boltz`, `Pose.from_chai`, `cross_family_verify` | Dunbrack `ipSAE v4`, `pDockQ2`, `LIS`, Chai-1 PAE/pLDDT export, and cross-family consensus checks. |
| **Pre-Flight Planning** | `compile_campaign_plan`, `discover_designable_epitopes`, `audit_design_spec`, `optimize_draw_schedule` | Exposed, glycan-free epitope discovery, blanket-glycan spec rescue, and SNR-regime draw schedules. |
| **40 Lean-4 Barriers** | `proof_carrying_audit`, `THEOREM_REGISTRY`, `certify_*` | Exact rational (`Fraction`) checks mirroring 40 Lean 4.34.1 theorems for stats, geometry, and biophysics. |
| **Ensembles & MD** | `reweight_boltzmann_ensemble`, `DynamicsRunner`, `analyze_ph_switch`, `analyze_escape_resilience` | Boltzmann free energies with Kish ESS checks, GBn2 or explicit TIP3P MD, and Wyman pH switches. |
| **Biologics & Clinical** | `analyze_antibody_interface`, `compute_developability`, `screen_hla_immunogenicity`, `analyze_clinical_pk_window` | IMGT numbering, Raybould TAP, 3D SAP, 11-supertype HLA screening, tissue selectivity, and PK windows. |
| **Validation & Figures** | `CalibrationBench`, `analyze_ensemble_variance`, `DBTLLedger`, `ProspectiveStudyManager`, `mint_publication_figure` | Adversarial decoy benchmarks, Shrout-Fleiss ICC(1), active learning, RO-Crate replay, and SHA-256 figures. |
| **Agents & ARAH** | `AgentToolbox`, `DemoticMCPServer`, `run_domain_oracle`, `export_module_to_arah_recipes` | 85 typed MCP tools, handle workspace, `arah-recipe-v1` export, and 10 ARAH-compatible domain oracles. |

### Comparison

| Area | Legacy PyRosetta | Ad-hoc glue scripts | Demotic v0.14 |
| :--- | :--- | :--- | :--- |
| **License** | Academic / paid commercial | Mixed licenses | Modified MIT (free up to $100K/mo revenue) |
| **Execution** | Single-structure CPU C++ | Subprocess wrappers | Batched PyTorch GPU + C++17/OpenMP + OpenMM |
| **Interface metrics** | CPU C++ | Hardcoded `0.70` $S_c$ | Real C++17 Connolly $S_c$, PackStat, $\Delta\text{BUNS}$, MM-GBSA |
| **Gradients** | None | Custom patches | PyTorch autograd through coordinates and restraints |
| **Formal checks** | Scalar energy logs | Uncalibrated cutoffs | 40 Lean-4 rational barriers, 10 SHA-256 oracles, `mintfig` |
| **AI agents** | None | Shell scraping | 85 typed MCP tools, handle workspace, ARAH interop |

---

## AI Agents, MCP, and ARAH Interop

Register structures as short handles inside an atomic `AgentWorkspace` backed by a SHA-256 parent-child ledger so you keep megabytes of coordinates out of LLM context windows. Connect Claude Desktop, Claude Code, Cursor, Codex, or Antigravity over JSON-RPC 2.0 stdio:

```json
{
  "mcpServers": {
    "demotic": {
      "command": "demotic",
      "args": ["mcp"]
    }
  }
}
```

Export tool schemas for OpenAI, Anthropic, or Gemini with `demotic tools-schema --provider openai`. Print the SHA-256 capability manifest with `demotic capabilities`. Run any of the 10 domain oracles with `demotic run-oracle` to produce evidence bundles with bit-identical digests for ARAH `bind_artifact_claim`.

---

## CLI Reference

Demotic ships 53 CLI subcommands (`demotic --help`). Key commands by stage:

```bash
# Pre-flight planning & checks
demotic info                                          # Inspect PyTorch/CUDA, tmol, OpenMM platforms
demotic triage 2PTC.pdb                               # Detect modality, defects, and DO-NOT-MUTATE anchors
demotic plan-campaign 1UBQ.pdb                        # Compile designability-checked campaign plan
demotic discover-epitopes 1UBQ.pdb                    # Find exposed, glycan-free, 6 A reachable patches
demotic proof-audit --structure 2PTC.pdb              # Run 40-theorem Lean-4 causal design audit
demotic site-clearance 2PTC.pdb --target-chains E --binder-chains I

# Scoring, refinement & interfaces
demotic score 1UBQ.pdb --openmm --json                # Rosetta beta2016 + AMBER/GBn2 energy breakdown
demotic relax 1UBQ.pdb -o relaxed.pdb                 # GPU FastRelax or OpenMM minimization
demotic refine-portfolio model.cif.gz -o fixed.cif    # SE(3) POCS + Pack portfolio + G4 gate
demotic project-kinematics distorted.cif -o fixed.cif # Sub-ms gap-safe SE(3) backbone projection
demotic interface 2PTC.pdb -i E_I --openmm-mmgbsa     # Full InterfaceAnalyzer (Sc, PackStat, dBUNS)
demotic bindcraft-eval 2PTC.pdb -i E_I --json         # BindCraft filters + sole-blocker routing
demotic alanine-scan 1BRS.pdb --chains A,D -i A_D     # Batched GPU hotspot scan + WT controls
demotic counterfactuals 2PTC.pdb -i E_I --json        # Causal interface residue attribution

# Multimodal, MD & translational safety
demotic ligand 1STP.cif --strain                      # RosettaGenFF + PLIP + RDKit + Connolly Sc
demotic antibody antibody.pdb --ph 7.4                # IMGT numbering, Germinal CDR audit, TAP
demotic developability 1UBQ.pdb --ph 7.4              # 3D SAP, charge patches, pI, liabilities
demotic hla-screen GGGAGILGFVFTLGGGADDDDEEEE --json   # 11-supertype MHC-I/II screen + de-immunization
demotic pk-window --dose 100 --volume 10 --half-life 12 --tau 12 --c-eff 8 --c-tox 25 --json
demotic confidence model.cif pae.npz -i A_B           # Dunbrack ipSAE v4, pDockQ2, and LIS
demotic dynamics 1BRS.pdb --chains A,D -i A_D         # OpenMM Langevin MD (GBn2 or explicit TIP3P)

# Reproducibility, oracles, figures & MCP
demotic icc-variance cohort.json                      # Unbalanced ICC(1) seed-vs-sample decomposition
demotic run-oracle backbone_kinematics --structure 1UBQ.pdb
demotic mint-figure data.json -o figs/ --id fig1 --kind pk_dosing_window --title "PK Window"
demotic verify-figure figs/fig1.mint.json             # Check SVG/PNG SHA-256 hashes and caption claims
demotic export-repro 2PTC.pdb -o repro_pkg/           # Export standalone RO-Crate reproduction bundle
demotic mcp                                           # Start 85-tool JSON-RPC 2.0 MCP server
```

---

## Verified Benchmarks

Run `uv run python benchmarks/benchmark_demotic.py` to reproduce these numbers on your hardware. The table records measurements from an NVIDIA RTX 3090 (CUDA 13) on RCSB crystal structures in `tests/fixtures/`.

| Benchmark | Structure / Workload | Measured Result |
| :--- | :--- | :--- |
| **GPU `FastRelax`** | `1UBQ` Ubiquitin (76 aa, 2 repeats, CA-restrained) | `+195.1 -> -280.3 REU`, clashscore `4.87`, Ramachandran favored `98.6%` |
| **Connolly $S_c$** | `2PTC` Trypsin-BPTI (281 aa, C++17+OpenMP) | $S_c = 0.7657$ (Lawrence & Colman 1993 reference), 14,527 trimmed dots |
| **`InterfaceAnalyzer`** | `2PTC` (3-rep symmetric packing + SASA + $S_c$ + PackStat + $\Delta\text{BUNS}$) | $\Delta G_{\text{sep}} = -24.92$ REU, $\Delta\text{SASA} = 1451.5\text{ Å}^2$, 11 H-bonds, 7 $\Delta\text{BUNS}$ |
| **GPU Alanine Scan** | `1BRS` Barnase-Barstar (60 interface sites x 3 replicates) | Top 5: **H102A (+8.50), D39A (+8.04), Y29A (+5.29), D35A (+4.41), R59A (+4.19)** (5/5 match Schreiber & Fersht) |
| **Protein-Ligand** | `1STP` Streptavidin-Biotin (`BTN`, RosettaGenFF + PLIP + RDKit + strain) | $\Delta G_{\text{cross}} = -31.99$ REU, `LE = 2.00`, `91.8%` buried, $S_c = 0.7892$, 7 H-bonds, `QED = 0.502` |
| **Developability** | `1UBQ` (3D SAP Chennamsetty 2009 + pI + liabilities) | `pI = 7.04`, `SAP 5A pos sum = 1.61` (`max = 0.305`) in **116 ms** |

---

## Architecture

AST tests enforce an acyclic layered graph so lower layers cannot import upper layers.

- **Layers 0–1 (Core, Proofs, Native Geometry)**: `types`, `core` (`Pose`, `.gz` I/O, provenance, `warmup_demotic`), `theorems` (40 Lean-4 rational certifiers), `native` (C++17+OpenMP Connolly $S_c$, SASA, clashscore).
- **Layer 2 (Scoring)**: `scoring` (Rosetta `beta2016` autograd, restraints, OpenMM AMBER/GBn2, pluggable `MLIPScoreFunction` and 83-element `HyFFBackend`).
- **Layers 3–4 (Selection & Moves)**: `selectors` (boolean `& | ~ -` algebra), `movers` (`PackRotamers`, `MutateResidue`, `FastRelax`, `OpenMMRelax`, `DifferentiableOptimize`, `MonteCarlo`, `SequenceMover` `>>`).
- **Layer 5 (Analysis & Steering)**: `analysis` (interfaces, solvation, confidence, clearance, metrics, stability), `steer` (`PhysicsSteeringGuide`, gap-safe SE(3) `BackboneKinematicsProjector`).
- **Layer 6 (Workflows & Interop)**: `ligand`, `dynamics`, `design`, `predict`, `landscape`, `dbtl`, `diagnostics`, `validation`, `pipeline`, `planning`, and `interop`.
- **Layer 7 (Interfaces)**: `agent` (`AgentWorkspace`, 85-tool `AgentToolbox`, `DemoticMCPServer`), `cli`, and `demotic.__init__`.

---

## Documentation

- **Agent guide & full module map**: [AGENTS.md](AGENTS.md)
- **MCP skill recipe for coding agents**: [skills/demotic/SKILL.md](skills/demotic/SKILL.md)
- **Release history**: [CHANGELOG.md](CHANGELOG.md)
- **Benchmark script**: [benchmarks/benchmark_demotic.py](benchmarks/benchmark_demotic.py)
- **Citation metadata**: [CITATION.cff](CITATION.cff)

## Contributing

Run linting and tests before opening a pull request.

```bash
uv run ruff check src tests benchmarks
uv run pytest -v
```

Validate new physical calculations against experimental structures in `tests/fixtures/`, keep placeholder metrics out of the codebase, and preserve the acyclic layer order.

## Citation

If you use Demotic in research, cite [CITATION.cff](CITATION.cff) or use the BibTeX entry below.

```bibtex
@software{demotic2026,
  author = {Demotic Contributors},
  title = {Demotic: Molecular Modeling, Design, and Formal Physics Checks on PyTorch, OpenMM, and Lean 4},
  url = {https://github.com/Hazqeel09/demotic},
  version = {0.14.0},
  year = {2026}
}
```

## License

Demotic uses the **Modified MIT License** ([LICENSE](LICENSE)). Researchers, universities, non-profits, individuals, and organizations at or below $100,000 USD monthly revenue use it free under MIT terms. Commercial organizations above $100,000 USD/month need a 5% profit-sharing commercial license.

Core dependencies use permissive licenses (`tmol` BSD-3-Clause, `OpenMM` MIT/BSD, `PDBFixer` MIT, `Biotite` BSD-3-Clause, `FreeSASA` MIT, `Gemmi` MPL-2.0, `RDKit` BSD-3-Clause). The optional `[ligand]` extra installs `openbabel-wheel`.
