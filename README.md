# Demotic

**Open-source, GPU-native, differentiable macromolecular modeling, design, relaxation, and interface analysis — built to surpass PyRosetta.**

> *Named after the **Demotic** ("for the people") script on the Rosetta Stone — the open, accessible script that unlocked the stone for everyone.*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](pyproject.toml)

---

## Why Demotic?

Legacy PyRosetta is locked behind restrictive non-commercial licensing, single-structure CPU execution, non-differentiable C++ bindings, and brittle XML scripting. Modern "PyRosetta-free" scripts are fragmented wrappers that rely on external binaries or hardcoded placeholders (`0.70` for Shape Complementarity, missing `packstat` and `delta_unsat_hbonds`).

**Demotic** unifies the strongest permissive open-source physics engines and native C++17+OpenMP geometry kernels behind one clean, composable, PyTorch-native Python API — **100% MIT licensed and commercial-ready**:

| Capability | Legacy PyRosetta | Fragmented OSS Scripts | **Demotic** |
| :--- | :--- | :--- | :--- |
| **License** | Non-commercial / paid commercial | Mixed / ad-hoc | **100% OSI Permissive (MIT)** |
| **Physics Engines** | Single engine (Rosetta C++ CPU) | Single engine or subprocess hacks | **Dual-Physics Core**: GPU-native Rosetta `beta2016` (`tmol`) **+** AMBER `ff14SB` + `GBn2` (`OpenMM`) |
| **Differentiability** | None | Low-level tensors only | **First-class PyTorch Autograd** through coordinates + differentiable restraints (`LBFGS`/`Adam` or ML loops) |
| **GPU Batching** | Single pose, CPU-only | Manual padding boilerplate | **Native `PoseBatch`**: batched GPU scoring, packing, `FastRelax`, and mutational scanning |
| **Interface Analysis** | CPU-only, restricted | Placeholders for SC / packstat / BUNS | **Zero-placeholder exact suite**: `dG_separated` (symmetric packing + replicates), `dG_cross`, `dSASA`, **30 ms C++17+OpenMP Connolly `sc_value`**, multi-probe **`packstat`**, exact **`delta_unsat_hbonds`**, salt bridges, per-residue `dG`, optional **OpenMM MM-GBSA** |
| **Mutational Scanning** | Slow sequential CPU loops | Manual scripts | **Batched GPU `AlanineScanner` & `SiteSaturationScanner`** with matched independent WT controls & 95% CI |
| **Composable API** | Verbose C++ / XML RosettaScripts | Ad-hoc functions | **Clean Pythonic DSL**: `ResidueSelector` algebra (`&`, `|`, `~`, `-`), `Mover` pipelines (`>>`), immutable-friendly `.clone()` |

---

## Quickstart

```python
import demotic as dm

# 1. Load & sanitize PDB/mmCIF directly onto GPU (auto-selects CUDA or CPU)
pose = dm.Pose.from_file("2PTC.pdb", device="auto")

# 2. Score with Rosetta beta2016 (GPU-native, differentiable)
sfxn = dm.get_fa_scorefxn(device=pose.device)
breakdown = sfxn.score_breakdown(pose)
energy, grad = sfxn.score_and_grad(pose)  # exact PyTorch autograd dE/dx!

# 3. Cross-validate with AMBER ff14SB + GBn2 implicit solvent (OpenMM)
omm = dm.OpenMMScoreFunction(solvent="gbn2")
mm_energy = omm.score_breakdown(pose)

# 4. Composable selectors (&, |, ~, -) and Mover pipelines (>>)
iface = dm.InterfaceSelector("E", "I", cutoff=8.0)
active_site = dm.NeighborhoodSelector(dm.ResidueIndexSelector(["I:15"]), radius=6.0)
protocol = (
    dm.PackRotamersMover(sfxn, task_spec=dm.TaskSpec(repack_selector=iface))
    >> dm.FastRelaxMover(sfxn, num_repeats=2, constrain_ca=True)
)
relaxed = protocol.apply(pose)

# 5. Complete zero-placeholder InterfaceAnalyzer (exact Connolly SC in ~30 ms!)
report = dm.InterfaceAnalyzer("E_I", pack_separated=True, compute_openmm_mmgbsa=True).analyze(relaxed)
print(
    f"dG_sep={report.dG_separated:.2f} REU | dSASA={report.dSASA_int:.1f} A^2 | "
    f"Sc={report.sc_value:.3f} | packstat={report.interface_packstat:.3f} | "
    f"H-bonds={report.interface_hbonds} | dBUNS={report.delta_unsat_hbonds}"
)

# 6. Batched GPU Computational Alanine Scanning (with matched WT controls + 95% CI)
hotspots = dm.AlanineScanner(interface="E_I", n_replicates=3).scan(relaxed)
for h in hotspots[:5]:
    print(f"{h.pdb_label} ({h.wt_aa}->A): ddG = {h.ddg_mean:+.2f} ± {h.ddg_ci95:.2f} REU")
```

---

## Installation

Requires Python 3.12+ and a C++17 compiler (`g++` or `clang++`) for the native OpenMP geometry engine.

```bash
git clone git@github.com:Hazqeel09/demotic.git
cd demotic

# With CUDA 13 GPU acceleration (tmol + OpenMM CUDA 13):
uv sync --extra cu13 --group dev

# Or CUDA 12:
uv sync --extra cu12 --group dev

# Or CPU-only:
uv sync --group dev
```

---

## Architecture & Current Status (Active WIP)

- [x] **Core Layer (`demotic.core`)**: `Pose`, `PoseBatch`, sanitized PDB/mmCIF I/O (altloc deduplication, water/heterogen filtering, insertion-code preservation, sequence-to-pose).
- [x] **Native C++17+OpenMP Engine (`demotic.native`)**: Spatial-hash accelerated Connolly (1983) / Lawrence & Colman (1993) analytical molecular surface Shape Complementarity ($S_c \approx 0.766$ on `2PTC` Trypsin–BPTI in **34 ms**; $S_c \approx 0.721$ on `1BRS` Barnase–Barstar in **31 ms**), Sheffler & Baker (2009) multi-probe SASA, and MolProbity all-atom clashscore.
- [x] **Dual-Physics Scoring & Autograd (`demotic.scoring`)**: Rosetta `beta2016` (all 25 terms, per-residue & symmetric pair matrices, finite-difference-verified PyTorch autograd), differentiable restraints (`HarmonicCoordinate`, `HarmonicDistance`, `FlatBottomDistance`, `Dihedral`), and `OpenMMScoreFunction` (AMBER ff14SB + GBn2).
- [x] **Selectors & Movers (`demotic.selectors`, `demotic.movers`)**: Composable `ResidueSelector` algebra, `PackRotamersMover`, `MutateResidueMover`, `MutateSequenceMover`, `CartesianMinMover`, `KinematicMinMover`, `FastRelaxMover` (single & batched GPU), `OpenMMRelaxMover` (minimization + Langevin MD), `DifferentiableOptimizeMover`, `MonteCarloMover`, `AlignMover` (Kabsch SVD), `SequenceMover` (`>>`).
- [x] **Interface Analysis & Mutational Scanning (`demotic.analysis`, `demotic.design`)**: Complete `InterfaceAnalyzer` (symmetric bound/unbound packing, FreeSASA `dSASA`, Connolly `Sc`, multi-probe `packstat`, H-bonds, salt bridges, exact `delta_unsat_hbonds`, OpenMM MM-GBSA) and batched GPU `AlanineScanner` & `SiteSaturationScanner`.
- [x] **Structural Quality & Benchmarking Suite (`demotic.analysis.metrics`)**: MolProbity all-atom clashscore (C++17+OpenMP with exact 1-2/1-3/1-4 covalent exclusions & H-bond allowance), Richardson/Lovell Ramachandran analysis, Kabsch RMSD, TM-score (Zhang & Skolnick 2004), lDDT (Mariani et al. 2013), DockQ v2 (Basu & Wallner 2016 / Mirabello & Wallner 2024), P-SEA secondary structure.
- [x] **Production CLI (`demotic`)**: `demotic info`, `score`, `relax`, `interface`, `alanine-scan`, `validate`, `dockq` (all supporting `--json` structured output).
- [ ] **Generative & Equivariant Packing Plugins** *(roadmap)*: Plug-in adapters for FlowPacker / ProteinMPNN / LigandMPNN, small-molecule ligand-interface workflows, and Boltzmann ensemble MD sampling.

---

## Verified Benchmarks (NVIDIA RTX 3090, CUDA 13)

Reproducible via `uv run python benchmarks/benchmark_demotic.py` on experimental RCSB structures (`1UBQ`, `2PTC`, `1BRS`):

| Benchmark | Workload | Measured Result | Wall Time |
| :--- | :--- | :--- | ---: |
| **Batched GPU Scoring** | `1UBQ` (76 aa), batch of 16 poses | 2.0 ms / pose (`beta2016`) | **32.5 ms** |
| **GPU FastRelax** | `1UBQ` (2 repeats, CA-restrained) | `+195.1 → -278.8 REU`, Clashscore `4.87`, Rama favored `98.6%` | **3.62 s** |
| **Exact Connolly $S_c$** | `2PTC` Trypsin–BPTI (281 aa, C++17+OpenMP) | $S_c = 0.7657$ (Lawrence & Colman 1993 benchmark) | **52.4 ms** |
| **Full `InterfaceAnalyzer`** | `2PTC` (3-rep symmetric packing + SASA + $S_c$ + PackStat + H-bonds + $\Delta\text{BUNS}$) | $\Delta G_{\text{sep}} = -24.92$ REU, $\Delta\text{SASA} = 1451.5\text{ Å}^2$, 11 H-bonds, 7 $\Delta\text{BUNS}$ | **1.48 s** |
| **Batched GPU Alanine Scan** | `1BRS` Barnase–Barstar (all **60** interface sites × 3 replicates + matched WT controls) | Top 5 hotspots: **H102A (+8.50), D39A (+8.04), Y29A (+5.29), D35A (+4.41), R59A (+4.19)** — 5/5 match experimental Schreiber & Fersht hotspots | **3.39 s** |

---

## Contributing

We welcome contributors in computational structural biology, biophysics, CUDA/C++ optimization, and ML-guided protein design!

```bash
.venv/bin/ruff check src tests
.venv/bin/pytest -v
```

Every PR must maintain zero placeholders, research-backed algorithms validated against real experimental crystal structures, and full unit + edge-case tests.

---

## License

MIT License — see [LICENSE](LICENSE). Built on permissive open-source foundations (`tmol` BSD-3-Clause, `OpenMM` MIT/BSD, `PDBFixer` MIT, `Biotite` BSD-3-Clause, `FreeSASA` MIT, `Gemmi` MPL-2.0).
