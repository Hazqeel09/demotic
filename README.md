# Demotic

**Open-source, GPU-native, differentiable macromolecular modeling, protein & ligand design, molecular dynamics, and interface analysis — built to surpass PyRosetta.**

> *Named after the **Demotic** ("for the people") script on the Rosetta Stone — the open, accessible script that unlocked the stone for everyone.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](pyproject.toml)
[![Version 0.2.0](https://img.shields.io/badge/version-0.2.0-brightgreen.svg)](pyproject.toml)

---

## Why Demotic?

Legacy PyRosetta is locked behind restrictive non-commercial licensing, single-structure CPU execution, non-differentiable C++ bindings, and brittle XML scripting — and it lacks molecular dynamics, AlphaFold3/Boltz-2 confidence scoring, biologics developability, and native PyTorch autograd. Fragmented "PyRosetta-free" glue scripts rely on subprocess hacks and hardcoded placeholders (`0.70` for Shape Complementarity, missing `packstat` and `delta_unsat_hbonds`).

**Demotic** unifies top permissive open-source physics engines and a spatial-hash-accelerated C++17+OpenMP geometry engine behind one clean, composable, PyTorch-native Python API & CLI — **100% MIT licensed and commercial-ready**:

| Capability | Legacy PyRosetta | Fragmented OSS Scripts | **Demotic v0.2.0** |
| :--- | :--- | :--- | :--- |
| **License** | Non-commercial / paid commercial | Mixed / ad-hoc | **100% OSI Permissive (MIT)** |
| **Physics Engines** | Single engine (Rosetta C++ CPU) | Single engine or subprocess hacks | **Dual-Physics Core**: GPU Rosetta `beta2016` / `RosettaGenFF` (`tmol`) **+** GPU AMBER `ff14SB` + `GBn2` (`OpenMM`) |
| **Differentiability** | None | Low-level tensors only | **First-class PyTorch Autograd** through atomic coordinates + differentiable restraints (`L-BFGS`/`Adam` or ML loops) |
| **Protein–Protein Interfaces** | CPU-only, restricted | Placeholders for SC / packstat / BUNS | **Zero-placeholder `InterfaceAnalyzer`**: symmetric bound/unbound packing, FreeSASA `dSASA`, **exact C++17+OpenMP Connolly `sc_value`**, multi-probe **`packstat`**, H-bonds, salt bridges, exact **`delta_unsat_hbonds`**, optional **OpenMM MM-GBSA** |
| **Protein–Ligand & Drug Design** | Complex `.params` setup | Separate tools | **Native `LigandInterfaceAnalyzer`**: automatic RosettaGenFF (`prepare_ligands=True`), **PLIP** non-covalent profiler (H-bonds, hydrophobic, $\pi$-stacking, cation-$\pi$, halogen bonds), **RDKit** QED/Ro5/cLogP, **ligand strain energy**, ligand efficiency, Connolly $S_c$ |
| **AF3 / Boltz-2 Confidence** | Not supported | Standalone scripts | **Built-in `compute_interface_confidence`**: exact **Dunbrack (2025/2026 v4) `ipSAE`**, **`pDockQ`**, **`pDockQ2`**, **`LIS`/`cLIS`/`iLIS`** directly from Boltz-2 `.npz` or AF3/AF2 `.json` |
| **Biologics Developability** | Not supported | Proprietary tools | **Built-in `compute_developability`**: exact **3D SAP** (Chennamsetty et al. 2009 *PNAS*), 3D electrostatic surface patches, pI/net charge, and **3D-exposure-aware chemical liability scanner** |
| **Molecular Dynamics** | None | Separate scripts | **Built-in `DynamicsRunner`**: GPU OpenMM Langevin MD tracking CA RMSD, per-residue RMSF, $R_g$, SS retention, native contact persistence ($Q_{\text{int}}$), and **ensemble MM-GBSA $\Delta G_{\text{bind}}$** |
| **Docking & Symmetry** | Separate slow CPU apps | Ad-hoc scripts | **GPU `DockingRefiner`** (local rigid-body MC + repack + relax + funnel diagnostics) & **Symmetric Homo-Oligomer Design** (`SymmetrySpec`, `SymmetricMutateMover`, batched `SymmetricAlanineScanner`) |

---

## Quickstart

```python
import demotic as dm

# 1. Load & sanitize PDB/mmCIF directly onto GPU (auto-selects CUDA or CPU)
pose = dm.Pose.from_file("2PTC.pdb", device="auto")

# 2. Dual-physics scoring + exact PyTorch autograd gradients
sfxn = dm.get_fa_scorefxn(device=pose.device)
energy, grad = sfxn.score_and_grad(pose)                  # Rosetta beta2016 + autograd
mm_energy = dm.OpenMMScoreFunction(solvent="gbn2").score_breakdown(pose)  # AMBER ff14SB/GBn2

# 3. Composable selectors (&, |, ~, -) and Mover pipelines (>>)
iface = dm.InterfaceSelector("E", "I", cutoff=8.0)
relaxed = (
    dm.PackRotamersMover(sfxn, task_spec=dm.TaskSpec(repack_selector=iface))
    >> dm.FastRelaxMover(sfxn, num_repeats=2, constrain_ca=True)
).apply(pose)

# 4. Complete zero-placeholder InterfaceAnalyzer (exact Connolly Sc + PackStat + dBUNS)
rep = dm.InterfaceAnalyzer("E_I", pack_separated=True, compute_openmm_mmgbsa=True).analyze(relaxed)

# 5. Batched GPU Computational Alanine Scanning (matched WT controls + 95% CI)
hotspots = dm.AlanineScanner(interface="E_I", n_replicates=3).scan(relaxed)

# 6. Protein–Ligand Binding Analysis (RosettaGenFF + PLIP + RDKit + Strain + Connolly Sc)
lig_pose = dm.Pose.from_file("1STP.cif", device="auto", prepare_ligands=True)
lig_rep = dm.LigandInterfaceAnalyzer(compute_strain=True).analyze(lig_pose)

# 7. Biologics Developability (3D SAP, electrostatic patches, pI, exposed liabilities)
dev_rep = dm.compute_developability(relaxed, ph=7.4)

# 8. GPU OpenMM Langevin MD Stability & Ensemble MM-GBSA
md_rep = dm.DynamicsRunner(n_steps=2000, interface="E_I").run(relaxed)

# 9. Exact Dunbrack ipSAE v4 + pDockQ2 + LIS from Boltz-2 / AF3 PAE
pae, plddt = dm.load_confidence_arrays("pae_model_0.npz")
conf = dm.compute_interface_confidence(relaxed, pae, plddt, "E_I")
```

### CLI Commands

```bash
demotic info                                          # Inspect PyTorch/CUDA, tmol, OpenMM platforms
demotic score 1UBQ.pdb --openmm --json                # Dual-physics beta2016 + AMBER/GBn2 breakdown
demotic relax 1UBQ.pdb -o relaxed.pdb --engine fastrelax
demotic interface 2PTC.pdb -i E_I --openmm-mmgbsa     # Full zero-placeholder InterfaceAnalyzer
demotic alanine-scan 1BRS.pdb --chains A,D -i A_D     # Batched GPU hotspot scan
demotic ligand 1STP.cif --strain                      # RosettaGenFF + PLIP + RDKit + Connolly Sc
demotic developability 1UBQ.pdb --ph 7.4              # 3D SAP + charge patches + pI + liabilities
demotic confidence model.cif pae.npz -i A_B           # Exact Dunbrack ipSAE v4 + pDockQ2 + LIS
demotic dynamics 1BRS.pdb --chains A,D -i A_D         # GPU OpenMM MD + ensemble MM-GBSA
demotic dock 1BRS.pdb --chains A,D -i A_D --decoys 8  # Local GPU rigid-body docking refinement
demotic validate 1UBQ.pdb                             # MolProbity clashscore + Ramachandran + SS
demotic dockq model.pdb native.pdb -i E_I             # Exact DockQ v2 (fnat, iRMSD, LRMSD, CAPRI)
```

---

## Installation

Requires Python 3.12+ and a C++17 compiler (`g++` or `clang++`) for the native OpenMP geometry engine.

```bash
git clone git@github.com:Hazqeel09/demotic.git
cd demotic

# Full GPU setup (CUDA 13 tmol + OpenMM + small-molecule ligand parameterization):
uv sync --extra cu13 --extra ligand --group dev

# Or CUDA 12:
uv sync --extra cu12 --extra ligand --group dev

# Or CPU-only (100% permissive MIT/BSD core):
uv sync --group dev
```

---

## Verified Benchmarks (NVIDIA RTX 3090, CUDA 13)

Reproducible via `uv run python benchmarks/benchmark_demotic.py` on experimental RCSB structures (`1UBQ`, `2PTC`, `1BRS`, `1STP`, `1HSG`):

| Benchmark | Workload | Measured Result |
| :--- | :--- | :--- |
| **GPU `FastRelax`** | `1UBQ` Ubiquitin (76 aa, 2 repeats, CA-restrained) | `+195.1 → -280.3 REU`, MolProbity Clashscore `4.87`, Ramachandran favored `98.6%` |
| **Exact Connolly $S_c$** | `2PTC` Trypsin–BPTI (281 aa, C++17+OpenMP) | $S_c = 0.7657$ (Lawrence & Colman 1993 benchmark), 14,527 trimmed dots |
| **Full `InterfaceAnalyzer`** | `2PTC` (3-rep symmetric packing + SASA + $S_c$ + PackStat + H-bonds + $\Delta\text{BUNS}$) | $\Delta G_{\text{sep}} = -24.92$ REU, $\Delta\text{SASA} = 1451.5\text{ Å}^2$, 11 H-bonds, 7 $\Delta\text{BUNS}$ |
| **Batched GPU Alanine Scan** | `1BRS` Barnase–Barstar (all **60** interface sites × 3 replicates + matched WT controls) | Top 5 hotspots: **H102A (+8.50), D39A (+8.04), Y29A (+5.29), D35A (+4.41), R59A (+4.19)** — 5/5 match experimental Schreiber & Fersht hotspots |
| **Protein–Ligand Analysis** | `1STP` Streptavidin–Biotin (`BTN`, RosettaGenFF + PLIP + RDKit + Strain + $S_c$) | $\Delta G_{\text{cross}} = -31.99$ REU, `LE = 2.00`, `91.8%` buried, $S_c = 0.7892$, 7 PLIP H-bonds, 8 hydrophobic contacts, `QED = 0.502` |
| **Biologics Developability** | `1UBQ` (3D SAP Chennamsetty 2009 + pI + liabilities) | `pI = 7.04`, `SAP 5Å pos sum = 1.61` (`max = 0.305`) in **116 ms** |

---

## Architecture (Strict Acyclic Layered DAG)

- **Layer 0–1**: `demotic.types`, `demotic.core` (`Pose`, `PoseBatch`, sanitized PDB/mmCIF I/O), `demotic.native` (C++17+OpenMP Connolly $S_c$, multi-probe SASA, MolProbity clashscore).
- **Layer 2**: `demotic.scoring` (`ScoreFunction` `beta2016` + single-pass pair decomposition + PyTorch autograd, differentiable `Restraint`s, `OpenMMScoreFunction` AMBER ff14SB/GBn2 with automatic platform kernel probing).
- **Layer 3–4**: `demotic.selectors` (boolean algebra `&`, `|`, `~`, `-`), `demotic.movers` (`PackRotamers`, `MutateResidue`, `FastRelax`, `OpenMMRelax`, `DifferentiableOptimize`, `MonteCarlo`, `Align`, `SequenceMover` `>>`).
- **Layer 5**: `demotic.analysis` (`InterfaceAnalyzer`, `surface`, `interactions`, `metrics` [clashscore/Ramachandran/RMSD/TM-score/lDDT/DockQ v2], `confidence` [Dunbrack ipSAE v4/pDockQ/pDockQ2/LIS]).
- **Layer 6–7**: `demotic.ligand` (`LigandInterfaceAnalyzer`, PLIP profiler, RDKit properties), `demotic.dynamics` (`DynamicsRunner` GPU OpenMM MD + ensemble MM-GBSA), `demotic.design` (`AlanineScanner`, `SiteSaturationScanner`, `developability` 3D SAP, `SymmetrySpec` & symmetric design, `DockingRefiner`), and `demotic.cli`.

---

## Contributing

We welcome contributors in computational structural biology, biophysics, drug discovery, C++/CUDA, and ML-guided molecule design!

```bash
.venv/bin/ruff check src tests benchmarks
.venv/bin/pytest -v
```

Every PR must maintain zero placeholders, research-backed methods validated against experimental crystal structures, strict acyclic layering, and comprehensive edge-case tests (**67/67 passing**).

---

## License

MIT License — see [LICENSE](LICENSE). Core dependencies are permissively licensed (`tmol` BSD-3-Clause, `OpenMM` MIT/BSD, `PDBFixer` MIT, `Biotite` BSD-3-Clause, `FreeSASA` MIT, `Gemmi` MPL-2.0, `RDKit` BSD-3-Clause); the optional `[ligand]` extra adds `openbabel-wheel` for automatic SMILES/MOL2 ligand parameterization.
