<p align="center">
  <img src="assets/brand/demotic-social.png" alt="demotic: Design proteins. Prove every step. GPU-native, differentiable, glass-box macromolecular modeling &amp; interface design." width="100%">
</p>

# Demotic

**Open-source, GPU-native, differentiable macromolecular modeling, protein & ligand design, molecular dynamics, and interface analysis — built to surpass PyRosetta.**

> *Named after the **Demotic** ("for the people") script on the Rosetta Stone — the open, accessible script that unlocked the stone for everyone.*

[![License: Modified MIT](https://img.shields.io/badge/License-Modified%20MIT-blue.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](pyproject.toml)
[![Version 0.14.0](https://img.shields.io/badge/version-0.14.0-brightgreen.svg)](pyproject.toml)

---

## Why Demotic?

Legacy PyRosetta is locked behind restrictive non-commercial licensing, single-structure CPU execution, non-differentiable C++ bindings, and opaque black-box scores — and it lacks molecular dynamics, AlphaFold3/Boltz-2 confidence scoring, biologics developability, judge certification, reproducibility auditing, conformal pre-filter cascades, resumable pipelines, and native AI-agent integration. Fragmented "PyRosetta-free" glue scripts rely on subprocess hacks and hardcoded placeholders (`0.70` for Shape Complementarity, missing `packstat` and `delta_unsat_hbonds`).

**Demotic** unifies top open-source physics engines, a spatial-hash-accelerated C++17+OpenMP batched geometry engine, a **Glass-Box diagnostic & closed-loop repair engine**, a **statistical judge certification & reproducibility suite**, and an **agentic-ready MCP server + multi-LLM toolbox** behind one clean, composable, PyTorch-native Python API & CLI — **free under Modified MIT terms for researchers, academics, individuals, and organizations under $100K/mo revenue**:

| Capability | Legacy PyRosetta | Fragmented OSS Scripts (e.g. OpenGerminal) | **Demotic v0.14.0** |
| :--- | :--- | :--- | :--- |
| **License** | Non-commercial / paid commercial | Mixed / ad-hoc | **Modified MIT** (Free for researchers, academics, individuals & orgs ≤ $100K/mo; commercial 5% profit-share license > $100K/mo) |
| **Proof-Carrying Design, ARAH Interop & SE(3) Kinematics (`theorems`, `interop`, `steer.kinematics`, `portfolio_refine`)** | None | Trial-and-error GPU sweeps & ad-hoc scripts | **All 40 Lean 4.34.1 / Mathlib kernel-verified theorem families** (exact `Fraction` boundary arithmetic incl. `FlowMatch`, `PKCompartment`, `KabschRigid`, `DistGeom`, `FunnelDocking`, `ProperScore`, `EnsembleBlend`, `LeakageBound`, `MultiFidelity`, `DiffusionSNR`, `HessianQuant`, `BackboneKin`, `GenSelect`), **bit-identical `arah-recipe-v1` circuit/theorem recipe export & hash-pinned checkpoint import**, **10 versioned SHA-256 Domain Oracles** bridged to ARAH `bind_artifact_claim`, **gap-safe zero-parameter SE(3) POCS `BackboneKinematicsProjector` + `PhysicsPortfolioRefiner`**, **matched-control `probe_interface_counterfactuals`**, and **Designability-First `compile_campaign_plan` & `discover_designable_epitopes`** |
| **Epistemic Precision & VoI Decision Planning (`planning`, `evidence`, `system`)** | None | Heuristic cutoffs & uncalibrated scores | **Closed-form Knowledge Gradient VoI planner** (`plan_next_action` + stopping rule), **Goodhart-safe `SelectionPolicy` / `accept_improvement`**, **condition-fragility audit** (`check_ranking_fragility`), **measurable requirement compiler** (`compile_requirements`), typed **`EvidenceClaim`**, and **`MolecularSystem`** (distinguishing raw generated ensembles from validated distributions) |
| **Order-Invariant Portfolio, Verified Repair & Assay Routing** | None | Order-dependent heuristics & unverified combos | **Exact order-invariant Gaussian-copula `select_hit_portfolio`**, **joint-verified `DesignRepairer` with epistasis & auto-rollback**, **noise-aware `SuccessiveHalvingFunnel` & `plan_funnel`**, **target `ceiling_probe` & multi-depth `mutant_panel`**, small-sample **`min_detectable_auc` & difficulty-stratified `CalibrationBench`**, and **`route_to_assay`** (SPPS vs oligo-pool vs E. coli vs mammalian CHO/HEK) |
| **Differentiable Physics Steering (`demotic.steer`)** | None (post-hoc only) | Non-differentiable filters | **GPU-native batched `[B, N, 3]` PyTorch autograd steering**: smooth clash, interface/epitope, **differentiable dBUNS**, and **differentiable dSAP** with **Feynman-Kac / SMC log-weights** & clipped coordinate gradients for BoltzGen / RFdiffusion / Chai / BindCraft |
| **Pluggable Quantum-Grade MLIPs & Multi-Fidelity CV (`scoring.mlip`)** | Classical force field only | External scripts | **`MLIPScoreFunction` & `MLIPBackend` Protocol**: zero-lock-in bridge to **83-element OMol25 HyFF / MACE-OFF / UMA / ORB / AIMNet2 / ASE** (`kcal/mol` `EnergyValue` + exact atomic forces), **conservative-force finite-difference curl audit**, and **Peherstorfer-Willcox multi-fidelity control variates** (`MultiFidelity.lean` + `SurrogateParadox.lean`) |
| **Solvent-Aware Interface Physics (`solvation`)** | Implicit vacuum/EEF1 | Ignores water penalties | **`analyze_interface_solvation`**: exact **Wesson-Eisenberg ASP** polar desolvation penalty vs apolar burial gain (`kcal/mol`) + **3D-grid interfacial bridging vs frustrated cavity waters** |
| **Boltzmann Ensembles, Multi-State, pH-Switch & Escape Landscapes (`demotic.landscape`)** | Manual multi-state scripts | Single static snapshot | **`reweight_boltzmann_ensemble`** (Gibbs/PBG/Boltz/MD importance reweighting, $F(T)$, $\langle E \rangle$, $S(T)$, $C_v(T)$, Kish ESS collapse guard + Lean-4 `FeynmanKacSMC`), **`evaluate_landscape`**, **`analyze_ph_switch`** (pH 7.4→5.5 recycling-antibody Debye-Hückel His switches), and **`analyze_escape_resilience`** (viral/cancer mutant panel CVaR) |
| **Antibody / VHH & Epitope Engineering** | Slow CPU `AntibodyInfo` | 5 cobbled tools (`OpenMM`+`FreeSASA`+`FASPR`+`Biopython`+`sc-rs`) | **Native `analyze_antibody_interface` & `CDRSelector` / `EpitopeSelector`**: structure- & 3D-disulfide-verified IMGT `VH`/`VHH`/`VL_kappa`/`VL_lambda`, **Germinal paratope & CDR helical-collapse audit**, **exact Raybould (2019 PNAS) TAP** (`PSH`/`PPC`/`PNC`/`SFvCSP`), and general **epitope-targeting recall/precision/F1** |
| **Closed-Loop Wet-Lab DBTL & Active Learning** | None | Static in-silico filtering | **Native `demotic.dbtl`**: atomic JSONL **`DBTLLedger`** (censoring-aware `KD > 10 uM`), **prospective judge calibration audit & autonomous design rule rewriter**, **censoring-aware Matérn-5/2 + sequence Gaussian Process** (exact analytical LOO-CV), and **Kriging-Believer batch active learning** (`EI`/`UCB`/`PI`/`TS`) |
| **Model-Agnostic Generative Co-Design** | None | Hardcoded to one model | **`CoDesignCampaign` & `CandidateGenerator` Protocol**: plug in BoltzGen, OpenGerminal, BindCraft, Chai-2, RFdiffusion3, or Demotic's GPU `PhysicsMutagenesisGenerator` via one closed loop (Round 0 correlated Portfolio → Round ≥ 1 Kriging-Believer Active Learning) |
| **Physics Engines & Units Safety** | Single engine (Rosetta C++ CPU) | Conflated kJ/mol & REU | **Dual-Physics Core** (`tmol` GPU Rosetta `beta2016`/`RosettaGenFF` + `OpenMM` AMBER `ff14SB`/`GBn2` + native PDBFixer `prepare_structure` + `analyze_bound_vs_unbound` pre-organization) with **units-typed `EnergyValue`** |
| **Differentiability** | None | Low-level tensors only | **First-class PyTorch Autograd** through atomic coordinates + differentiable restraints (`L-BFGS`/`Adam` or ML loops) |
| **Benchmarks, Metric Taxonomy & Target Calibration** | None | Universal 0.70 cutoffs & BUNS misuse | **`CalibrationBench`** (SHA-256 fingerprinted positive + multi-class adversarial benchmarks), **`@metric(tier, role)`** role-aware certification, **`target_z_score` / `hierarchical_shrinkage` / `lower_confidence_bound`**, **`ScoreCalibrator`** (Platt / Isotonic PAVA + Bayes prior-shift $P(\text{binder}\mid s)$) |
| **Cross-Predictor Consensus & Length-Aware Confidence** | Not supported | Silent `d0` bias & raw averaging | **`Pose.from_boltz` / `Pose.from_alphafold`**, **length-aware `ConfidenceReport.regime`** (exposes `d0` floor & partner-length asymmetry), **calibrated `aggregate_predictor_consensus`** (log-odds pooling + Jensen-Shannon disagreement flag), CI **golden regression table** |
| **Reproducibility, ICC & Ensemble Scoring** | Single-draw trust | Unreported GPU drift | **`check_reproducibility`** (determinism, $\text{MDD}_{95}$, **Shrout–Fleiss ICC(1,1)** + **Spearman-Brown draws advisor**), **`interface_score_ensemble`**, **`compute_specificity_margin`** ($\Delta_{\text{spec}}$ vs off-targets) |
| **High-Throughput Batched Geometry & Adaptive Funnels** | Single-pose CPU | Slow Python loops (~8 s/pose) | **GIL-free C++17+OpenMP `shape_complementarity_batch` & `packstat_batch` + parallel `buns_batch`**, **Conformal `PrefilterLadder`**, and **Successive-Halving `SuccessiveHalvingFunnel`** (zero wasted draws) |
| **Certified Ranking, Hit Portfolios & Failure Buckets** | Linear weighted sums | Near-clone shortlists | **`aggregate_certified_ranks`** (auto-excludes uncertified axes, LOAO stability, bootstrap rank CIs), **correlated submodular `select_hit_portfolio`** (maximizes $P(\ge 1\text{ hit})$), **Deb Constrained-Domination NSGA-II**, and **`diagnose_failure_bucket`** |
| **Glass-Box Diagnostics & Repair** | Black-box scalar scores | None | **`DesignDoctor`**, **`explain_diff`**, **`DesignRepairer`**, **`CampaignAnalyzer`** (literature-cited gates, protected anchors, causal defects, closed-loop GPU repair, counterfactual & regional attribution) |
| **Resumable Sweeps, Immutable Stages & Provenance** | Manual scripts | Lost work / overwritten batches | **Atomic JSONL `BatchRunner`** (checkpoint resume, persistent crash-restarting process timeout) + **Immutable `StagePipeline`** (commit-sealed tags) + **Cryptographic `ProvenanceStamp`** in every report |
| **Agentic & MCP Native** | Not supported | Fragile shell wrappers | **Durable `AgentWorkspace`** (`save_snapshot`/`load_snapshot` + SHA-256 DAG), **85-tool `AgentToolbox`** (`refine_structure_portfolio`, `evaluate_ligand_posebusters`, `evaluate_nucleic_acid`, `reweight_boltzmann_ensemble`, `screen_hla_immunogenicity`, `analyze_clinical_pk_window`, `evaluate_bindcraft_filters`, `mint_publication_figure`, `verify_minted_figure`, `certify_frontier_barrier`, `get_capability_manifest`, `project_backbone_kinematics`, `run_domain_oracle`, `probe_interface_counterfactuals`, `plan_design_campaign`, 40-theorem `proof_carrying_audit`, `guided_triage`, strict Pydantic schemas + `guardrails`), zero-dependency JSON-RPC 2.0 **`demotic mcp`** server, `AGENTS.md` & `SKILL.md` |
| **Protein–Protein Interfaces & BindCraft Presets** | CPU-only, restricted | Placeholders for SC / packstat / BUNS | **Zero-placeholder `InterfaceAnalyzer`**: symmetric bound/unbound packing, FreeSASA `dSASA`, **exact C++17+OpenMP Connolly `sc_value`**, multi-probe **`packstat`**, H-bonds, salt bridges, exact **`delta_unsat_hbonds`**, optional **OpenMM MM-GBSA**, plus **zero-PyRosetta BindCraft-compatible filter presets & JSON import/export** (`evaluate_bindcraft_filters`) |
| **All-Atom Multimodal: Ligands, RNA/DNA & Ions (`ligand`, `validation.multimodal`)** | Complex `.params` setup | Separate tools | **Native `LigandInterfaceAnalyzer`** (RosettaGenFF + PLIP + RDKit + strain + $S_c$) + **PoseBusters 2024 symmetry-corrected RMSD & 9 chemical checks** (`evaluate_ligand_posebusters`), **RNA/DNA C1' lDDT & US-align TM-score**, **ion coordination recovery**, and **clean-vs-contaminated homology split auditing** |
| **AF3 / Boltz-2 Confidence** | Not supported | Standalone scripts | **Built-in `compute_interface_confidence`**: exact **Dunbrack (2025/2026 v4) `ipSAE`**, **`pDockQ`**, **`pDockQ2`**, **`LIS`/`cLIS`/`iLIS`** directly from Boltz-2 `.npz`, Chai-1 `.npz`, or AF3/AF2 `.json` |
| **Biologics Developability, Translational Immunogenicity & Clinical PK (`design.developability`, `design.translational`)** | Not supported | Proprietary tools | **Built-in `compute_developability`, `compute_aggregation_propensity`, `screen_self_similarity`**, **11-supertype MHC-I/II HLA immunogenicity + hotspot-preserving de-immunization (+ `EPICBackend`)**, **tumor-vs-healthy tissue selectivity (+ `CellGemmaBackend`)**, and **Lean-4 `PKCompartment.lean` multi-dose clinical PK window simulator** (`analyze_clinical_pk_window`) |
| **Proof-Carrying Publication Figures (`diagnostics.mintfig`)** | None | Fragile hand-edited plots | **Zero-matplotlib `mint_publication_figure` & `verify_minted_figure`**: deterministic journal-grade vector SVG + PNG (Okabe-Ito palette) cryptographically bound via SHA-256 `*.mint.json` sidecar to source data & verified caption claims |
| **Molecular Dynamics** | None | Separate scripts | **Built-in `DynamicsRunner` & `md_stability`**: GPU OpenMM Langevin MD (**implicit GBn2 or explicit TIP3P water + 150 mM NaCl + PME/NPT**) tracking CA RMSD, RMSF, $R_g$, SS retention, native contact persistence ($Q_{\text{int}}$), **interface H-bond retention**, and **ensemble MM-GBSA $\Delta G_{\text{bind}}$** |
| **Inverse Folding & Cross-Family Prediction** | Separate slow CPU apps | Echo-chamber single-model scripts | **Pluggable `inverse_fold`** (`ProteinMPNNBackend` + built-in zero-dependency GPU Boltzmann `PhysicsInverseFolder`) and **multi-family `demotic.predict`** (`Protenix`, `Boltz`, `ESMFold`, `Chai` adapters, **`check_monomer_collapse`**, **`cross_family_verify`** echo-chamber breaker) |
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

# 10. Glass-Box Diagnostics, Causal Diff, Automated Repair & Diverse Pareto Shortlist
diag = dm.DesignDoctor(interface="E_I", designable_chains=["I"], check_solvation=True).diagnose(pose)
repair = dm.DesignRepairer(interface="E_I", designable_chains=["I"]).repair(pose)
diff = dm.explain_diff(pose, repair.repaired_pose)
relaxed.name, repair.repaired_pose.name = "2PTC_relaxed", "2PTC_repaired"
variants = [pose, relaxed, repair.repaired_pose]
campaign = dm.CampaignAnalyzer(interface="E_I").analyze_poses(variants)
shortlist = dm.select_diverse_shortlist(campaign, poses=variants, k=5)

# 11. Trustworthy Judges, Adversarial Decoys, Reproducibility/ICC & Ensemble Scoring
decoys = dm.validation.make_decoys(pose, interface="E_I", kinds=("sequence_scramble", "greasy_interface", "rigid_body"))
cert = dm.validation.certify(my_scorer, controls, decoys, target_fpr=0.05)  # ROC-AUC, BEDROC(20), CI, power gate
det = dm.check_reproducibility(my_scorer, test_poses, n_repeats=3)          # determinism, MDD_95, ICC(1,1)
ens = dm.interface_score_ensemble(relaxed, "E_I", n=5)                      # median, IQR, Wilson-CI convergence

# 12. High-Throughput Batched Geometry, Conformal Prefilter Ladder & Resumable BatchRunner
scs = dm.shape_complementarity_batch(pose_list, "E_I")                      # GIL-free OpenMP C++17 batch
buns = dm.buns_batch(pose_list, interface="E_I")                            # Parallel FreeSASA + H-bond dBUNS
runner = dm.BatchRunner(score_fn, checkpoint_path="sweep.jsonl", timeout_s=60.0, isolation="process")
sweep = runner.run(candidate_dict)                                          # Resumable + ProvenanceStamp
```

### Agentic & MCP Integration

Demotic is built from the ground up for autonomous AI scientists and coding agents (Claude Desktop, Claude Code, Cursor, Antigravity, OpenAI/Anthropic/Gemini SDKs):

- **MCP Server (`demotic mcp`)**: Zero-dependency JSON-RPC 2.0 stdio server exposing 85 strictly typed tools (including `refine_structure_portfolio`, `evaluate_ligand_posebusters`, `evaluate_nucleic_acid`, `reweight_boltzmann_ensemble`, `screen_hla_immunogenicity`, `analyze_clinical_pk_window`, `evaluate_bindcraft_filters`, `mint_publication_figure`, `verify_minted_figure`, `certify_frontier_barrier`, `get_capability_manifest`, `project_backbone_kinematics`, `run_domain_oracle`, `probe_interface_counterfactuals`, `plan_design_campaign`, `discover_epitopes`, `guided_triage`, `audit_design_spec`, `screen_and_confirm`, `analyze_epitope_usage`, `run_reference_validation`, `build_candidate_evidence_report`, `preview_experimental_import`, `verify_reproduction_package`, explicit TIP3P MD, aggregation/self-similarity screens, inverse folding, and predictor discovery) and two workspace resources (`demotic://workspace/poses`, `demotic://workspace/ledger`).
- **Stateful Handle Workspace + SHA-256 Provenance DAG**: Keeps multi-megabyte PDB coordinates out of LLM context windows while tracking every parent→child transformation.
- **Multi-Provider Schemas**: Export strict Pydantic schemas via `AgentToolbox().openai_tools()`, `.anthropic_tools()`, `.gemini_tools()`, `.mcp_tools()`, or `demotic tools-schema --provider openai`.
- **Agent Docs**: Includes [AGENTS.md](AGENTS.md) and [skills/demotic/SKILL.md](skills/demotic/SKILL.md).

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
demotic diagnose 2PTC.pdb -i E_I --designable I       # Glass-Box DesignDoctor (strengths, anchors, defects)
demotic diff before.pdb after.pdb                     # Causal energy/residue/clash/H-bond diff
demotic repair 2PTC.pdb -i E_I --designable I -o fixed.pdb  # Closed-loop GPU bottleneck repair
demotic campaign d1.pdb d2.pdb d3.pdb -i E_I          # NSGA-II Pareto front + sole-blocker bottlenecks
demotic mcp                                           # Start JSON-RPC 2.0 MCP server over stdio
demotic tools-schema --provider openai                # Export OpenAI / Anthropic / Gemini / MCP schemas
demotic provenance 2PTC.pdb --strict-clean --json     # Cryptographic commit + dirty-file + input-hash stamp
demotic ensemble 2PTC.pdb -i E_I -n 5                 # Multi-draw median, IQR & floor convergence rate
demotic decoys 2PTC.pdb -i E_I -o decoys/             # Generate adversarial negative decoys
demotic refine-portfolio model.cif.gz -o fixed.cif    # Zero-training SE(3) POCS + Pack portfolio + G4 gate
demotic bindcraft-eval 2PTC.pdb -i E_I --json         # Zero-PyRosetta BindCraft filters + sole-blocker routing
demotic hla-screen GGGAGILGFVFTLGGGADDDDEEEE --json   # 11-supertype MHC-I/II screen + de-immunization
demotic pk-window --dose 100 --volume 10 --half-life 12 --tau 12 --c-eff 8 --c-tox 25 --json
demotic mint-figure data.json -o figs/ --id fig1 --kind pk_dosing_window --title "PK Window"
demotic verify-figure figs/fig1.mint.json             # Cryptographic SVG/PNG/claim-drift verification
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

- **Layer 0–1**: `demotic.types` (`EnergyValue`, `UnitMismatchError`), `demotic.core` (`Pose` [incl. transparent `.pdb.gz`/`.cif.gz` I/O, `allow_chain_breaks`, `warmup_demotic`], `PoseBatch`, `io`, `adapters`, `prep`, `provenance`, `utils`, `evidence`, `system`), `demotic.theorems` (40 Lean 4.34.1 / Mathlib kernel-verified theorem families), `demotic.native` (C++17+OpenMP Connolly $S_c$, multi-probe SASA, MolProbity clashscore).
- **Layer 2**: `demotic.scoring` (`ScoreFunction` `beta2016` + PyTorch autograd, differentiable `Restraint`s, `OpenMMScoreFunction` AMBER ff14SB/GBn2, pluggable `MLIPScoreFunction` / 83-element OMol25 `HyFFBackend` + conservative-force audit + multi-fidelity control variates).
- **Layer 3–4**: `demotic.selectors` (boolean algebra `&`, `|`, `~`, `-`, `EpitopeSelector`, `CDRSelector`), `demotic.movers` (`PackRotamers`, `MutateResidue`, `FastRelax`, `OpenMMRelax`, `DifferentiableOptimize`, `MonteCarlo`, `Align`, `SequenceMover` `>>`).
- **Layer 5**: `demotic.analysis` (`InterfaceAnalyzer`, `surface`, `interactions`, `solvation` [Wesson-Eisenberg ASP + enclosed 3D cavity waters], `metrics` [clashscore/Ramachandran/P-SEA/RMSD/TM-score/lDDT/DockQ v2], `confidence` [length-aware Dunbrack ipSAE v4/pDockQ/pDockQ2/LIS], `specificity`, `stability`), `demotic.steer` (`PhysicsSteeringGuide` batched `[B,N,3]` differentiable clash/interface/dBUNS/dSAP & Feynman-Kac log-weights + gap-safe zero-parameter SE(3) POCS/SHAKE-RATTLE `BackboneKinematicsProjector`, `project_pose_backbone`, `project_atom_array_backbone`).
- **Layer 6**: `demotic.ligand`, `demotic.dynamics` (implicit GBn2 + explicit TIP3P/NaCl/PME/NPT `md_stability`), `demotic.design` (`antibody` IMGT + Germinal + Raybould TAP, `scanning`, `developability` + `compute_aggregation_propensity` + `route_to_assay`, `safety` `screen_self_similarity`, `translational` [11-supertype HLA immunogenicity + `EPICBackend`, cellular/TME selectivity + `CellGemmaBackend`, Lean-4 `PKCompartment` multi-dose PK window], `inverse_fold`, `symmetry`, `docking`), `demotic.predict` (`Protenix`/`Boltz`/`ESMFold`/`Chai` adapters, `fold_monomer`, `check_monomer_collapse`, `predict_complex`, `cross_family_verify`), `demotic.landscape` (`reweight_boltzmann_ensemble` with Kish ESS collapse guard, `evaluate_landscape`, Wyman-linkage `analyze_ph_switch`, `analyze_escape_resilience`), `demotic.dbtl` (`DBTLLedger`, Mercer-PSD `ActiveLearningAdvisor`, `FailureHypothesis`, `BoundedPhysicsCorrection`), `demotic.diagnostics` (unified `DesignDoctor`, `probe_interface_counterfactuals`, `mint_publication_figure`/`verify_minted_figure` proof-carrying figures, `explain_diff`, joint-verified `DesignRepairer`, `CampaignAnalyzer`, Gaussian-copula `select_hit_portfolio`), `demotic.validation` (tie-safe `certify`, `CalibrationBench`, `multimodal` [PoseBusters 2024 symmetry RMSD + 9 chemical checks, RNA/DNA C1' lDDT/TM, ion coordination, clean-vs-contaminated splits], `ceiling_probe`, `target_audit`, `mutant_panel`, `predictor_sensitivity`, `ScoreCalibrator`, `PrefilterLadder`), `demotic.pipeline` (`PhysicsPortfolioRefiner`, `CoDesignCampaign`, exact non-central-$t$/Beta `SuccessiveHalvingFunnel` + `plan_funnel`, `BatchRunner`, integrity-verified `StagePipeline`), `demotic.planning` (`evaluate_bindcraft_filters` + BindCraft JSON interop, VoI `plan_next_action`, `check_ranking_fragility`, Goodhart `SelectionPolicy` / `accept_improvement`, `compile_requirements`), `demotic.interop` (bit-identical ARAH `arah-recipe-v1` circuit/theorem export & hash-pinned checkpoint import, 10 versioned SHA-256 Domain Oracles, `CachedFeatureDonor` + leakage audit, `ProteinArchSpec`, tamper-evident Proven-Claim Bundles).
- **Layer 7**: `demotic.agent` (atomic ligand-preserving `AgentWorkspace`, 85-tool strictly typed `AgentToolbox` with `refine_structure_portfolio`, `evaluate_ligand_posebusters`, `evaluate_nucleic_acid`, `reweight_boltzmann_ensemble`, `screen_hla_immunogenicity`, `analyze_clinical_pk_window`, `evaluate_bindcraft_filters`, `mint_publication_figure`, `verify_minted_figure`, `certify_frontier_barrier`, `get_capability_manifest`, `project_backbone_kinematics`, `run_domain_oracle`, `probe_interface_counterfactuals`, `plan_design_campaign`, 40-theorem `proof_carrying_audit`, `guided_triage` & `guardrails`, `DemoticMCPServer`), `demotic.cli`, and `demotic.__init__`.

---

## Contributing

We welcome contributors in computational structural biology, biophysics, drug discovery, C++/CUDA, and ML-guided molecule design!

```bash
.venv/bin/ruff check src tests benchmarks
.venv/bin/pytest -v
```

Every PR must maintain zero placeholders, research-backed methods validated against experimental crystal structures, strict acyclic layering, and comprehensive edge-case tests.

---

## License

**Modified MIT License** — see [LICENSE](LICENSE). Free under standard MIT terms for researchers, academic institutions, non-profits, individuals, and organizations generating $100,000 USD or less in monthly revenue; commercial organizations generating more than $100,000 USD/month require a commercial license (5% profit sharing). Core third-party dependencies are permissively licensed (`tmol` BSD-3-Clause, `OpenMM` MIT/BSD, `PDBFixer` MIT, `Biotite` BSD-3-Clause, `FreeSASA` MIT, `Gemmi` MPL-2.0, `RDKit` BSD-3-Clause); the optional `[ligand]` extra adds `openbabel-wheel` for automatic SMILES/MOL2 ligand parameterization.
