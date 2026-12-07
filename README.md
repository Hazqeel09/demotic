<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/demotic-social-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/demotic-social.png">
    <img src="assets/brand/demotic-social.png" alt="demotic: Model molecules. Verify the physics. PyTorch physics and Lean-4 checks for proteins, ligands, RNA, and ensembles." width="100%">
  </picture>
</p>

# Demotic

**Molecular modeling, design, and formal physics checks on PyTorch, OpenMM, and Lean 4.**

[![Version 0.17.3](https://img.shields.io/badge/version-0.17.3-brightgreen.svg)](pyproject.toml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12+-blue.svg)](pyproject.toml)
[![License: Modified MIT (attribution)](https://img.shields.io/badge/License-Modified%20MIT%20(attribution)-blue.svg)](LICENSE)

Model proteins, small-molecule ligands, RNA, DNA, and conformational ensembles in one Python package. Score coordinates with GPU Rosetta `beta2016`, OpenMM AMBER, or 83-element ML potentials. Rosetta `beta2016` totals are bit-exact (`0.000e+00`) on CPU across all 25 terms at every system size; on CUDA, scatter-accumulated terms (`cart_*`, `hbond`, `lk_ball*`, `lk_bridge*`, `dunbrack_*`, `omega`, `rama`, `disulfide`) drift run-to-run within the published size-scaled noise floor at >=6-sigma pairwise coverage (`CUDA_SCORE_NOISE_FLOOR_REU_PER_1K_ATOMS = 1.0e-3` REU per 1,000 atoms, calibrated over 1,000 draws on disulfide-rich 2PTC [observed range `2.44e-3` REU] and 200 draws on 1UBQ/1MEL/1BRS [`2.44e-4` to `3.42e-3` REU], with `cuda_interface_noise_floor_reu` / `InterfaceAnalyzer.noise_floor_reu` bounding rigid `dG_separated` and multi-pose ranking `ICC(1,1) = 0.999999999999`), while all 7 veto-bearing geometry metrics, `OpenMMScoreFunction`, `MLIPScoreFunction`, and CPU-canonicalized sealed oracle digests remain bit-exact (`0.000e+00`) on CUDA (use `score_ensemble` or `interface_score_ensemble` for decisions near the noise floor). Compute real Connolly shape complementarity with certified coordinate-perturbation intervals (`certify_sc_interval`), SE(3)-canonical FreeSASA burial and solvation, multi-probe void packing (`compute_void_packing_score`), disulfide-aware Debye-Huckel electrostatics with two-body Ponder/AMOEBA Thole polarization and Manning condensation, scoped differentiable interface steering with zero spectator-chain gradient leakage, bit-exact float64 batch determinism, and float32-vs-float64 precision certification (`certify_steering_gradient_precision`), and chemically typed H-bonds and buried unsatisfied polars in C++17. Check geometry, experimental attainability, surrogate-paradox guards, calibrated GRAPA anytime e-processes, dimensionally standardized epistemic objective compilation, live 14-metric metamorphic invariance suites, information ceilings, bivalent avidity windows, draw budgets, benchmark parity, virtual-cell priming, selectivity walls, and dosing windows against 68 vendored Lean 4 (`v4.34.1`) theorem families across 77 `.lean` files (693 theorems, 256 lemmas, 949 declarations, SHA-256 manifest-pinned from `Hazqeel09/solved@fd7aec0`) plus 20 standalone invariants live-checked by the Lean 4.34.1 kernel with `#print axioms` auditing (`DemoticInvariants.lean`). Thirty-two core methods carry a self-audited `MethodProvenance` fidelity tier (`faithful`, `approximate`, `inspired_by`, or `rank_ordinal`), production reports propagate an `Evidence[T]` epistemic lattice and field-complete `DemoticReport` serialization (57 subclasses, 0 silent field drops, did-you-mean attribute hints), artifacts enforce fail-closed MS-13 certificate attestation with asymmetric RFC 8032 Ed25519 DSSE and domain-separated HMAC-SHA256 authentication across an explicit 5-state verification model (`attested_asymmetric`, `authenticated_symmetric`, `integrity_only`, `unknown_integrity_mode`, `failed`), universal `py3-none-any` wheels compile the C++17 engine on first use, and PEP 562 lazy imports start `import demotic` in under 5 ms without eagerly loading PyTorch or OpenMM.

The name comes from the Demotic script on the Rosetta Stone. Use Demotic from Python, from 60 CLI commands, or from an AI coding agent over its 98-tool MCP server.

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

Run these four examples against the experimental structures in `tests/fixtures/`.

### 1. Score an interface and evaluate BindCraft filters

Load PDB, mmCIF, or gzipped `.pdb.gz` and `.cif.gz` files onto GPU or CPU. Compute PyTorch coordinate gradients, C++17 Connolly shape complementarity, and BindCraft filter verdicts that point to the exact repair tool when a gate fails.

```python
import demotic as dm

pose = dm.Pose.from_file("tests/fixtures/2PTC.pdb", device="auto")

# Dual-physics energies and PyTorch coordinate gradients
sfxn = dm.get_fa_scorefxn(device=pose.device)
energy, grad = sfxn.score_and_grad(pose)
mm = dm.OpenMMScoreFunction(solvent="gbn2").score_breakdown(pose)

# C++17 Connolly Sc, void packing, H-bonds, and dBUNS
iface = dm.InterfaceAnalyzer("E_I", pack_separated=False, compute_sc=True).analyze(pose)
print(f"Sc={iface.sc_value:.3f}, dG={iface.dG_separated:.2f} REU, H-bonds={iface.interface_hbonds}")
# -> Sc=0.768, dG=-40.23 REU, H-bonds=11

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

# Discover exposed, glycan-free, 6 A reachable epitopes and price the FWER-certified draw schedule
plan = dm.compile_campaign_plan(ubq, n_designs=48, sigma_w=0.063, margin=0.03)
print(plan.summary)
# -> APPROVED campaign plan for `1UBQ`: designability=eligible (8/8 reachable, score=0.95), schedule=halving-anymax-15/30/61 (1,452 evals)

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

### 4. Couple CellGemma virtual-cell priming with tumor transport and 3D physics

Predict tumor versus vital-organ differential shifts (`google/cellgemma-e4b` or the built-in regulatory-graph backend), catch perivascular Binding-Site Barrier trapping after antigen sensitization, flag compensatory bypass receptors for pre-emptive bispecifics, and rerank rival structures with orthogonal all-atom physics.

```python
import demotic as dm

# Closed-loop CellGemma virtual-cell-to-structure co-design (GPNMB antigen-low thyroid tumor)
tumor = dm.encode_cell_sentence(
    {"GPNMB": 2.5, "BRAF": 45.0, "MAP2K1": 40.0, "MAPK1": 50.0, "MITF": 22.0, "TFEB": 18.0},
    cell_type="thyroid_tumor",
    tissue="thyroid",
)
healthy = {
    "heart": dm.encode_cell_sentence({"GPNMB": 0.4, "MITF": 0.0, "TFEB": 0.0}, cell_type="cardiomyocyte", tissue="heart"),
    "liver": dm.encode_cell_sentence({"GPNMB": 0.6, "MITF": 0.0, "TFEB": 0.0}, cell_type="hepatocyte", tissue="liver"),
}
trametinib = dm.PerturbationSpec(name="trametinib", perturbation_class="small_molecule", dose_uM=1.0)
co = dm.codesign_virtual_cell_to_structure(
    target_gene="GPNMB",
    tumor_cell=tumor,
    healthy_vital_cells=healthy,
    priming_perturbation=trametinib,
    preferred_modality="igg_antibody",
    median_vessel_distance_um=145.0,
)
print(co.summary)
# -> Virtual-Cell->Structure Co-Design [GPNMB | preemptive_bispecific_interception]: tumor 2.5->10.2 TPM (3.96x), tumor/healthy=14.23x (worst=liver), modality=igg_antibody->vhh_nanobody (BSB_collapse=True), bispecific_escape=['ERBB3'], MHC-I amp=1.00x.

# Solvent-screened Debye-Huckel electrostatics + two-body Thole polarization on 2PTC (excluding disulfide Cys)
ptc = dm.Pose.from_file("tests/fixtures/2PTC.pdb", device="cpu")
elec = dm.analyze_electrostatics(ptc, interface="E_I", ph=7.4, ionic_strength_M=0.15)
print(elec.summary)
# -> Electrostatics `2PTC` (pH=7.4, I=0.15 M, lambda_D=7.85 A): net_q=+12.11e, E_coulomb=-2.28 kcal/mol (interface=-3.19), E_pol(Thole)=-1.315 kcal/mol, repulsive_hotspots=19.

# Certified Connolly Sc interval under coordinate uncertainty (MS-6)
sc_iv = dm.certify_sc_interval(ptc, "E", "I")
print(sc_iv.summary)
# -> Certified Connolly Sc interval [0.76361, 0.77235] (point=0.76802, +/-0.00437 at coord_precision=1.0e-03 A; Lipschitz=0.00414, empirical_span=0.00047, dots=14548).

# Self-certify Demotic's 32-method provenance registry, 68 Lean 4.34.1 families (693 theorems / 949 declarations), and 20 live kernel invariants
print(dm.audit_demotic_self_provenance().summary)
# -> Demotic Self-Provenance Audit PASSED: 32 methods (15 faithful, 11 approximate, 5 inspired_by, 1 rank_ordinal), 0 violation(s).
assert dm.verify_all_vendored_lean_proofs()["all_verified"]
assert dm.verify_local_lean_invariants()["axioms_ok"]
```

---

## Capabilities

| Domain | Key APIs | What you get |
| :--- | :--- | :--- |
| **Physics & MLIPs** | `get_fa_scorefxn`, `OpenMMScoreFunction`, `MLIPScoreFunction`, `HyFFBackend` | GPU Rosetta `beta2016`, OpenMM AMBER/GBn2, 83-element MLIPs, conservative-force audit, and multi-fidelity control variates. |
| **Interfaces & Electrostatics** | `InterfaceAnalyzer`, `certify_sc_interval`, `AlanineScanner`, `evaluate_bindcraft_filters`, `analyze_electrostatics` | C++17 Connolly $S_c$ + certified coordinate-perturbation intervals, `compute_void_packing_score`, H-bonds, $\Delta\text{BUNS}$, cavity waters, BindCraft JSON interop, and disulfide-aware Debye-Huckel + two-body Thole + Manning electrostatics. |
| **Orthogonal Reranking & SE(3)** | `OrthogonalPhysicsSelector`, `refine_structure_portfolio`, `BackboneKinematicsProjector` | All-atom physics reranking across rival neural models, gap-safe SE(3) POCS projection, and hard G4 chirality/clash gates. |
| **CellGemma & Spatial TME** | `codesign_virtual_cell_to_structure`, `PerGeneBMARKHSDecoder`, `evaluate_perturbation_benchmark_matrix`, `analyze_spatial_tme` | Two-stage CellGemma (`google/cellgemma-e4b`) shifts, rank-ordinal epistemic guard, fitted Stage-2 MLP/BMA-RKHS decoders, mandatory VCC baselines (mean, zero, additive combo, ridge) + paired CI lift, BSB modality switching, and bispecific escape synthesis. |
| **Ligands, RNA & Ions** | `LigandInterfaceAnalyzer`, `evaluate_ligand_posebusters`, `evaluate_nucleic_acid_structure`, `evaluate_ion_coordination` | RosettaGenFF + PLIP strain, PoseBusters 2024 symmetry RMSD, RNA/DNA C1' TM-score, and ion shells. |
| **Predictor Confidence** | `compute_interface_confidence`, `Pose.from_boltz`, `Pose.from_chai`, `cross_family_verify` | Dunbrack `ipSAE v4`, `pDockQ2`, `LIS`, Chai-1 PAE/pLDDT export, and cross-family consensus checks. |
| **Pre-Flight & Parity Guards** | `compile_campaign_plan`, `discover_designable_epitopes`, `evaluate_preregistered_comparison`, `optimize_draw_schedule` | Exposed, glycan-free epitope discovery, domain-agnostic condition-parity blocking before scoring, outlier-safe e-processes, and SNR-regime draw schedules. |
| **68 Vendored Lean-4 Families + Live Kernel** | `proof_carrying_audit`, `certify_attainability`, `certify_surrogate_paradox_gate`, `compile_design_objective`, `certify_information_ceiling`, `certify_bivalent_avidity_hook`, `verify_all_vendored_lean_proofs`, `verify_local_lean_invariants` | Exact rational (`Fraction`) checks pinned by `LEAN_MANIFEST_SHA256` to 68 Lean 4 (`v4.34.1`) families across 77 `.lean` files (693 theorems / 949 declarations from `solved@fd7aec0`), 20 live `#print axioms`-audited kernel invariants, production `Evidence[T]` lattice, and 32-method `MethodProvenance`. |
| **Ensembles & MD** | `reweight_boltzmann_ensemble`, `analyze_conformational_ensemble`, `DynamicsRunner`, `analyze_ph_switch` | Boltzmann free energies with Kish ESS checks, Markov spectral mixing + discrete Cheeger bounds, Gibbs motif checks, GBn2 or explicit TIP3P MD, and Wyman pH switches. |
| **Biologics & Clinical** | `analyze_antibody_interface`, `compute_developability`, `screen_hla_immunogenicity`, `analyze_clinical_pk_window` | IMGT numbering, Raybould TAP, 3D SAP, 11-supertype HLA screening, tissue selectivity, and PK windows. |
| **Validation, Attestation & Merkle Ledger** | `CalibrationBench`, `MerkleExposureLedger`, `certify_negative_result`, `AnytimeSequentialMonitor`, `run_metamorphic_suite`, `sign_defect_attestation`, `mint_publication_figure`, `audit_manuscript_claims` | Adversarial decoy benchmarks, RFC 6962 Ed25519-signed persisted-STH-lineage holdout ledger with witness cosigning and MS-15 foreclosure, MS-16 certified negative results, calibrated MS-20 GRAPA anytime e-processes, vacuity-guarded and canary-falsified MS-14 metamorphic suites with bounded recorded tolerances (`rtol <= 0.25`, `atol <= 1.0`, 22 live non-vacuous checks on plain `1BRS A_D` across 9 of 14 metrics x 3 relations; 37/37 across all 14/14 metrics with PAE/pLDDT + off-target fixture) + explicit `veto_inclusive` boundaries, fail-closed MS-13/MS-18 DSSE attestations, 5-state verification, TrueType SVG+PNG figures, and unit-aware + exact integer claim-drift checks. |
| **Agents & ARAH** | `AgentToolbox`, `DemoticMCPServer`, `run_domain_oracle`, `export_module_to_arah_recipes` | 98 precondition-aware MCP `2025-06-18` (with strict per-revision payload shaping for `2025-03-26` and `2024-11-05`) / OpenAI / Anthropic / Gemini tools (embedded `Preconditions:` + `2025-06-18` `_meta["io.demotic/preconditions"]`, 94 distinct per-tool `outputSchema`s with `oneOf` success/error branches and 0 undeclared envelope/data keys, `structuredContent`, and default cursor pagination `<= 48 KB` compact page-1; legacy `2025-03-26` / `2024-11-05` sessions receive strictly schema-valid unpaginated listings `<= 100 KB` compact, 1x wire budgeting, `TextContent` artifact pointers, and `ReadResourceResult._meta`; pre-dispatch refusals + unified `interface=` and pose-handle vocabulary), compact summary responses with bounded 16 MiB inbound / 64 KiB full JSON-RPC wire outbound caps, device-independent noise-bounded content-addressed `resource_link` offloading with exact UTF-8 byte `size == totalBytes`, bounded `256 MiB` LRU artifact lifecycle, fail-loud `-32602` oversized unranged / UTF-8-safe ranged `resources/read` across all 4 URIs, `<800`-token `openbox_autopilot_brief`, handle workspace, `arah-recipe-v1` export, and 14 ARAH-compatible oracles. |

### Comparison

| Area | Legacy PyRosetta | Ad-hoc glue scripts | Demotic v0.17.3 |
| :--- | :--- | :--- | :--- |
| **License** | Academic / paid commercial | Mixed licenses | Source-available Modified MIT (free for everyone; public attribution required above $100K/mo revenue; no fees or revenue share; see `NOTICE`) |
| **Execution** | Single-structure CPU C++ | Subprocess wrappers | Batched PyTorch GPU + C++17/OpenMP + OpenMM (`<5 ms` lazy import) |
| **Interface metrics** | CPU C++ | Unverified heuristic wrappers | C++17 Connolly $S_c$ + certified intervals, void packing, $\Delta\text{BUNS}$, electrostatics, MM-GBSA, `Evidence[T]` lattice, 32-method `MethodProvenance` |
| **Gradients** | None | Custom patches | Scoped PyTorch autograd (0% spectator leakage), epistemic autodiff, and f32-vs-f64 precision gate |
| **Virtual cell & TME** | None | Disconnected scripts | CellGemma (`google/cellgemma-e4b`) + Stage-2 decoders + mandatory VCC baselines + BSB transport |
| **Formal checks & attestation** | Scalar energy logs | Uncalibrated cutoffs | 68 Lean 4 (`v4.34.1`) families (77 files, 693 theorems / 949 declarations) + 20 live `#print axioms` invariants, persisted STH-chained Merkle exposure ledger, 14 SHA-256 oracles, fail-closed MS-13 5-state Ed25519 DSSE + HMAC verification |
| **AI agents** | None | Shell scraping | 98 precondition-aware strict-Pydantic MCP tools (98/98 live-tested), sandboxed-by-default `demotic mcp`, hash-chained `AgentWorkspace`, `openbox_autopilot_brief`, ARAH interop |

---

## AI Agents, MCP, and ARAH Interop

Register structures as short handles inside an atomic `AgentWorkspace` backed by a SHA-256 parent-child ledger so you keep megabytes of coordinates out of LLM context windows. Weak or small models can start with `openbox_autopilot_brief` to read ranked blockers, protected disulfides and ligands, `do_not_do` vetoes, and one ready-to-run JSON tool call. Connect Claude Desktop, Claude Code, Cursor, Codex, or Antigravity over JSON-RPC 2.0 stdio:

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

Export tool schemas for OpenAI, Anthropic, or Gemini with `demotic tools-schema --provider openai`. Print the SHA-256 capability manifest with `demotic capabilities`. Run any of the 14 domain oracles with `demotic run-oracle` to produce evidence bundles with bit-identical digests for ARAH `bind_artifact_claim`.

---

## CLI Reference

Demotic ships 60 CLI subcommands (`demotic --help`). Key commands by stage:

```bash
# Pre-flight planning & checks
demotic info                                          # Inspect PyTorch/CUDA, tmol, OpenMM platforms
demotic autopilot-brief 2PTC.pdb -i E_I               # Compact OpenBox brief + vetoes + next tool call
demotic triage 2PTC.pdb                               # Detect modality, defects, and DO-NOT-MUTATE anchors
demotic plan-campaign 1UBQ.pdb                        # Compile designability-checked campaign plan
demotic discover-epitopes 1UBQ.pdb                    # Find exposed, glycan-free, 6 A reachable patches
demotic proof-audit --structure 2PTC.pdb              # Run 68-family Lean-4 causal design audit
demotic site-clearance 2PTC.pdb --target-chains E --binder-chains I

# Scoring, refinement, reranking & interfaces
demotic score 1UBQ.pdb --openmm --json                # Rosetta beta2016 + AMBER/GBn2 energy breakdown
demotic relax 1UBQ.pdb -o relaxed.pdb                 # GPU FastRelax or OpenMM minimization
demotic rerank af3.cif opendde.cif protenix.cif       # Orthogonal physics reranker across rival models
demotic refine-portfolio model.cif.gz -o fixed.cif    # SE(3) POCS + Pack portfolio + G4 gate
demotic project-kinematics distorted.cif -o fixed.cif # Sub-ms gap-safe SE(3) backbone projection
demotic interface 2PTC.pdb -i E_I --openmm-mmgbsa     # Full InterfaceAnalyzer (Sc, PackStat, dBUNS)
demotic electrostatics 2PTC.pdb -i E_I --json         # Debye-Huckel + Thole polarization + Manning audit
demotic bindcraft-eval 2PTC.pdb -i E_I --json         # BindCraft filters + sole-blocker routing
demotic alanine-scan 1BRS.pdb --chains A,D -i A_D     # Batched GPU hotspot scan + WT controls
demotic counterfactuals 2PTC.pdb -i E_I --json        # Causal interface residue attribution

# Virtual cell, multimodal, MD & translational safety
demotic virtual-cell cell_spec.json -s 2PTC.pdb -i E_I # CellGemma co-design or Pearson-Delta benchmark
demotic spatial-tme tme.json                          # 2D/3D immune infiltration + Krogh/Thiele penetration
demotic ligand 1STP.cif --strain                      # RosettaGenFF + PLIP + RDKit + Connolly Sc
demotic antibody antibody.pdb --ph 7.4                # IMGT numbering, Germinal CDR audit, TAP
demotic developability 1UBQ.pdb --ph 7.4              # 3D SAP, charge patches, pI, liabilities
demotic hla-screen GGGAGILGFVFTLGGGADDDDEEEE --json   # 11-supertype MHC-I/II screen + de-immunization
demotic pk-window --dose 100 --volume 10 --half-life 12 --tau 12 --c-eff 8 --c-tox 25 --json
demotic confidence model.cif pae.npz -i A_B           # Dunbrack ipSAE v4, pDockQ2, and LIS
demotic dynamics 1BRS.pdb --chains A,D -i A_D         # OpenMM Langevin MD (GBn2 or explicit TIP3P)

# Reproducibility, parity, oracles, figures & MCP
demotic preregister-eval spec.json                    # Block condition mismatches + Lean-4 minimax audit
demotic icc-variance cohort.json                      # Unbalanced ICC(1) seed-vs-sample decomposition
demotic run-oracle backbone_kinematics --structure 1UBQ.pdb --config '{}'
demotic mint-figure data.json -o figs/ --id fig1 --kind pk_dosing_window --title "PK Window"
demotic verify-figure figs/fig1.mint.json             # Check SVG/PNG SHA-256 hashes and caption claims
demotic audit-claims draft.md -a results.json         # Catch drifted or hallucinated manuscript numbers
demotic export-repro 2PTC.pdb -o repro_pkg/           # Export standalone RO-Crate reproduction bundle
demotic mcp                                           # Start 98-tool JSON-RPC 2.0 MCP server
```

---

## Verified Benchmarks

Run `uv run python benchmarks/benchmark_demotic.py` to reproduce these numbers on your hardware. The table records measurements from an NVIDIA RTX 3090 (CUDA 13) on RCSB crystal structures in `tests/fixtures/`.

| Benchmark | Structure / Workload | Measured Result |
| :--- | :--- | :--- |
| **GPU `FastRelax`** | `1UBQ` Ubiquitin (76 aa, 2 repeats, CA-restrained) | `+195.1 -> -280.3 REU`, clashscore `4.87`, Ramachandran favored `98.6%` |
| **Connolly $S_c$** | `2PTC` Trypsin-BPTI (281 aa, C++17+OpenMP, SE(3)-canonical) | $S_c = 0.7680$ (Lawrence & Colman 1993 reference), certified interval `[0.7636, 0.7724]` at `1e-3 A`, 14,548 interface dots |
| **`InterfaceAnalyzer`** | `2PTC` (3-rep symmetric packing + SASA + $S_c$ + PackStat + $\Delta\text{BUNS}$) | $\Delta G_{\text{sep}} = -24.92$ REU, $\Delta\text{SASA} = 1451.5\text{ Å}^2$, 11 H-bonds, 7 $\Delta\text{BUNS}$ |
| **GPU Alanine Scan** | `1BRS` Barnase-Barstar (60 interface sites x 3 replicates) | Top 5: **H102A (+8.50), D39A (+8.04), Y29A (+5.29), D35A (+4.41), R59A (+4.19)** (5/5 match Schreiber & Fersht) |
| **Protein-Ligand** | `1STP` Streptavidin-Biotin (`BTN`, RosettaGenFF + PLIP + RDKit + strain) | $\Delta G_{\text{cross}} = -31.99$ REU, `LE = 2.00`, `91.8%` buried, $S_c = 0.7906$, 7 H-bonds, `QED = 0.502` |
| **Developability** | `1UBQ` (3D SAP Chennamsetty 2009 + pI + liabilities) | `pI = 7.04`, `SAP 5A pos sum = 1.61` (`max = 0.305`) in **116 ms** |
| **Vectorization (Live)** | `benchmarks/benchmark_v017_speedups.py` (`1BRS`/`2PTC`, 1 thread, naive vs vectorized) | `compute_rmsd` **53.9x** (`0.0`), `PerGeneBMARKHSDecoder.fit` **32.8x** Laplace / **31.6x** RBF (`<=1.2e-14`), `compute_dockq` **10.2x** (`0.0`), `compute_lddt` **8.6x** (`0.0`), covalent 1-4 CSR **8.4x** (`0.0`) |

---

## Architecture

AST tests (covering `import`, `from ... import`, relative imports, `importlib.import_module`, and `networkx.simple_cycles`) enforce an acyclic layered graph so lower layers cannot import upper layers.

- **Layers 0–1 (Core, Proofs, Native Geometry)**: `types` (`EnergyValue`, `DemoticError`, `EpistemicTypeError`, `PACKAGE_LAYERS`), `_version`, `core` (lazy; `Pose`, bounded `.gz` I/O, disulfide thiol-H sanitization, `MethodProvenance`, `Evidence[T]` epistemic lattice, `DemoticReport`, RFC 8032 Ed25519 DSSE + domain-separated HMAC `crypto`, `warmup_demotic`), `theorems` (68 vendored Lean 4 `v4.34.1` proof files + pinned `LEAN_MANIFEST_SHA256` + 20 live `#print axioms`-audited kernel invariants in `DemoticInvariants.lean`), `native` (security-hardened C++17+OpenMP Connolly $S_c$, SASA, clashscore).
- **Layer 2 (Scoring)**: `scoring` (Rosetta `beta2016` autograd, restraints, OpenMM AMBER/GBn2, pluggable `MLIPScoreFunction`, 83-element `HyFFBackend`, and float64 conservative-force audit).
- **Layers 3–4 (Selection & Moves)**: `selectors` (boolean `& | ~ -` algebra), `movers` (`PackRotamersMover`, `MutateResidueMover`, `FastRelaxMover`, `OpenMMRelaxMover`, `DifferentiableOptimizeMover`, `MonteCarloMover`, `SequenceMover` `>>`).
- **Layer 5 (Analysis & Steering)**: `analysis` (interfaces, solvation, electrostatics, confidence, clearance, metrics, stability), `steer` (`PhysicsSteeringGuide`, gap-safe SE(3) `BackboneKinematicsProjector`).
- **Layer 6 (Workflows & Interop, sub-layers 60–64)**: `ligand`, `dynamics`, `design` (incl. `cellgemma`, `spatial_tme`, `translational`), `landscape`, `validation` (incl. `funnel`, `exposure_ledger`, `preregistered_audit`, BCa `certify`), `dbtl`, `planning`, `predict`, `diagnostics`, `pipeline` (incl. `orthogonal_selector`, `repro`), and `interop` (14 SHA-256 oracles).
- **Layer 7 (Interfaces)**: `agent` (sandboxed atomic hash-chained `AgentWorkspace`, 98-tool strict-Pydantic `AgentToolbox`, sandboxed-by-default `DemoticMCPServer`), `cli` (60 commands), `__main__`, and `demotic.__init__`.

---

## Documentation

- **Architecture, self-provenance & Lean 4 manifest**: [docs/PROVENANCE_AND_ARCHITECTURE.md](docs/PROVENANCE_AND_ARCHITECTURE.md)
- **Agent guide & full module map**: [AGENTS.md](AGENTS.md)
- **MCP skill recipe for coding agents**: [skills/demotic/SKILL.md](skills/demotic/SKILL.md)
- **Contributing guide & local CI gate**: [CONTRIBUTING.md](CONTRIBUTING.md)
- **Security policy**: [SECURITY.md](SECURITY.md)
- **Release history**: [CHANGELOG.md](CHANGELOG.md)
- **Benchmark script**: [benchmarks/benchmark_demotic.py](benchmarks/benchmark_demotic.py)
- **Citation metadata**: [CITATION.cff](CITATION.cff)

## Contributing

Run the 8-stage local verification gate (ruff lint + format check, strict Astral `ty` 0 errors/0 warnings with zero ignored type-error rules, Meta `pyrefly` 0 errors, lazy startup + exact 32-method self-provenance + 68/68 Lean 4.34.1 families / 693 theorems SHA-256 + fail-closed 20 live `#print axioms` kernel invariants, strict zero-slack AST DAG/adoption/zero-field-drop/zero-ignored-param/observed-device/MS-13/theorem-count/`CITATION.cff`-parity guards, v0.17.2 + v0.17.3 deep verification, audit hardening, and cross-audit property/falsification guards, external oracle & vacuity-guarded MS-14 metamorphic suites across all 14/14 metrics, property invariants, and gentle pytest) before opening a pull request.

```bash
uv run python scripts/verify_ci_local.py
```

Validate new physical calculations against experimental structures in `tests/fixtures/`, register an honest `MethodProvenance`, keep placeholder metrics out of the codebase, and preserve the acyclic layer order.

## Citation

If you use Demotic in research, cite [CITATION.cff](CITATION.cff) or use the BibTeX entry below.

```bibtex
@software{demotic2026,
  author = {Demotic Contributors},
  title = {Demotic: Molecular Modeling, Design, and Formal Physics Checks on PyTorch, OpenMM, and Lean 4},
  url = {https://github.com/Hazqeel09/demotic},
  version = {0.17.3},
  year = {2026}
}
```

## License

Demotic is source-available under the **Modified MIT License** ([LICENSE](LICENSE)). It is free for everyone under MIT terms, with a single modification: during any calendar month in which an organization (including its parent, subsidiaries, and affiliates under common control, measured by gross revenue in the immediately preceding calendar month) has gross revenue exceeding $100,000 USD, it must display a visible textual mention of "Demotic" in at least one of its UI, public documentation/API reference/model card, or scientific citation (no particular size, placement, or logo is required). No fee, royalty, revenue share, profit share, or separate commercial license is required under any circumstances.

Core dependencies use permissive licenses (`tmol` BSD-3-Clause, `OpenMM` MIT/BSD, `PDBFixer` MIT, `Biotite` BSD-3-Clause, `FreeSASA` MIT, `RDKit` BSD-3-Clause, `NetworkX` BSD-3-Clause). Optional extras install CUDA backends (`[cu12]`, `[cu13]`), ligand parameterization (`[ligand]` via `tmol[ligand]`), CellGemma weights (`[cellgemma]` via `transformers`, `accelerate`, `huggingface-hub`), MLIP calculators (`[mlip]` via `ase`), ESMFold (`[esmfold]`), and scikit-learn cross-checks (`[metrics]`). See [NOTICE](NOTICE) for third-party model and dataset license attributions (including HyFF and Google Gemma Terms of Use for optional external weights).
