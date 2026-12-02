---
name: demotic
description: Run GPU-native, Glass-Box & Proof-Carrying macromolecular modeling, protein/ligand/RNA/ion evaluation, zero-training SE(3) physics refinement, 83-element MLIPs, Boltzmann ensemble reweighting, BindCraft filtering, HLA/PK translational checks, ARAH interop, and verified publication figure minting with Demotic (40 Lean-4 proofs, 10 Domain Oracles, 85 MCP tools).
---

# Demotic Scientific Agent Skill

Use **Demotic** (`demotic==0.14.0`) whenever a task involves macromolecular structure scoring, relaxation, zero-training SE(3) physics refinement, protein–protein / protein–ligand / RNA / DNA / ion evaluation, BindCraft-compatible binder filtering, Boltzmann ensemble reweighting, 11-supertype HLA immunogenicity & clinical PK window checks, ARAH proven-claim oracle execution, proof-carrying publication figure minting, pre-flight designability compilation, explicit-solvent OpenMM MD, inverse folding, cross-family structure verification, or closed-loop DBTL optimization.

## Standard Glass-Box Workflow (85 Typed Tools · 40 Lean-4 Proofs · 10 Oracles)

Always compile designability and audit specs *before* spending GPU hours or mutating/relaxing so you catch impossible constraints early, preserve binding anchors, disulfide bonds, and ligands, and prove every step:

1. **Designability-First Pre-Flight Compilation & Triage (`plan_design_campaign` + `proof_carrying_audit` + `guided_triage`)**:
   - Run `plan_design_campaign` or `discover_epitopes` + `audit_design_spec` BEFORE spending GPU hours to gate target designability, auto-rescue blanket-glycan spec collapses, discover exposed/GlycoSHIELD-free/6 Å reachable patches, pick attractor-safe binder lengths (avoiding 73–76 aa ubiquitin), and select the optimal SNR-regime draw schedule.
   - Use `proof_carrying_audit` and `certify_frontier_barrier` to check all 40 Lean-4 / Mathlib theorem barriers with exact rational arithmetic and explicit `do_not_do` vetoes.
2. **Deep Audit, BindCraft Filtering & Translational Safety**:
   - `diagnose_pose`, `evaluate_bindcraft_filters` (zero-PyRosetta BindCraft presets + sole-blocker routing), `probe_interface_counterfactuals` (matched-control hotspots/clashes), `analyze_antibody`, `analyze_stability`, `analyze_solvation`, `check_specificity`, `analyze_ph_switch`, `evaluate_ligand_posebusters` (PoseBusters 2024 symmetry RMSD + 9 chemical checks), `evaluate_nucleic_acid`.
   - Biologics & clinical translation: `developability`, `aggregation_propensity`, `self_similarity_screen`, `screen_hla_immunogenicity` (11 global HLA supertypes + hotspot-preserving de-immunization), `analyze_clinical_pk_window` (Lean-4 `PKCompartment.lean` multi-dose PK window), and `route_assay`.
3. **Zero-Training Physics Refinement, Design, Inverse Fold & Repair**:
   - Deterministic physics portfolio refinement: `refine_structure_portfolio(pose_id=..., arms=["raw", "pocs", "pack", "pocs_pack"])` or `project_backbone_kinematics` (gap-safe SE(3) POCS fixing distorted ML backbones without 2.4 Å rejection).
   - Fixed-backbone sequence design: `inverse_fold(pose_id=..., design_chains=["B"])`.
   - Automated GPU bottleneck fixing: `repair_pose`, `mutate_pose` (refuses ligands & disulfides by default), `relax_pose`, `steer_pose`, `dock_pose`.
4. **Verify Ensembles, Stability, Oracles & Break Predictor Echo Chambers**:
   - Conformational thermodynamics: `reweight_boltzmann_ensemble` (exact $F$, $\langle E \rangle$, $S$, $C_v$ + Kish ESS collapse guard).
   - Explicit-solvent MD check: `run_md_stability(pose_id=..., interface="A_B", solvent_model="explicit_tip3p")`.
   - Cross-family verification & SHA-256 oracles: `discover_predictors()`, `run_domain_oracle` (10 deterministic ARAH-compatible oracles), and `get_capability_manifest`.
5. **Explain, Certify, Mint Figures & Close the Wet-Lab DBTL Loop**:
   - Call `explain_diff(pose_before, pose_after)` + `accept_improvement` to guard against Goodharting, `optimize_draw_schedule` + `screen_and_confirm` against Winner's Curse, and `mint_publication_figure` + `verify_minted_figure` for cryptographically tamper-evident SVG+PNG figures.
   - Persist sessions with `save_workspace` / `load_workspace`, and close the wet-lab loop via `dbtl_advise`.

## MCP Server Configuration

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
