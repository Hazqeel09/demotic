---
name: demotic
description: Run GPU-native, Glass-Box protein & ligand modeling, independent reference validation, pre-flight spec auditing, Winner's Curse guarded screening, epitope usage analysis, candidate evidence reporting, prospective study workflows, Workflow Run RO-Crate reproduction packages, explicit-solvent OpenMM MD, inverse folding, and Pareto DBTL optimization with Demotic (50 MCP tools).
---

# Demotic Scientific Agent Skill

Use **Demotic** (`demotic==0.10.0`) whenever a task involves macromolecular structure scoring, relaxation, protein–protein or protein–ligand interface evaluation, independent reference validation, pre-flight design spec auditing, Winner's Curse confirmation screening, epitope usage/separability analysis, consistent candidate evidence reporting, condition-preserving wet-lab imports, prospective validation studies, Workflow Run RO-Crate reproduction packages, developability/aggregation/cross-reactivity auditing, explicit-solvent MD stability, fixed-backbone inverse folding, cross-family structure verification, or closed-loop molecule optimization.

## Standard Glass-Box Workflow (50 Typed Tools)

Always audit specs and diagnose *before* spending GPU hours or mutating/relaxing so you catch impossible constraints early, preserve binding anchors, disulfide bonds, and ligands, and fix true root causes:

1. **Pre-Flight Spec Audit & Guided Triage (`audit_design_spec` + `guided_triage`)**:
   - Before generating candidates against required/forbidden patches, run `audit_design_spec(pose_id=..., required_epitope=..., forbidden_patches=...)` to catch 3D steric collisions (`< 10 A`), buried required residues (FreeSASA RSA), paratope span overflow, and N-glycan sequon shielding BEFORE spending GPU hours.
   - Or start directly with `guided_triage(path=..., target_epitope=..., forbidden_patches=...)`: loads structure, runs pre-flight spec audit, detects modality, runs unified `DesignDoctor`, lists **DO-NOT-MUTATE** anchors / disulfides / ligands, routes to wet-lab assay, and outputs an exact next-step plan with `guardrails`.
2. **Deep Audit & Safety Checks**:
   - `diagnose_pose`, `analyze_antibody` (IMGT CDR/FR, Germinal CDR helix-collapse guard, Raybould TAP 5-metric developability, epitope targeting), `analyze_stability`, `analyze_solvation` (bridging vs. frustrated interfacial waters), `check_specificity`, `analyze_ph_switch` (Wyman-linkage pH selectivity).
   - Biologics & clinical safety: `developability`, `aggregation_propensity` (AGGRESCAN `a4v` + CamSol intrinsic solubility + gatekeeper rescue mutations + 3D Chennamsetty SAP), `self_similarity_screen` (proteome cross-reactivity / immunogenicity k-mer + BLOSUM62 Smith-Waterman screen), and `route_assay`.
3. **Design, Inverse Fold, Repair & Refine**:
   - Fixed-backbone sequence design: `inverse_fold(pose_id=..., design_chains=["B"])` (pluggable ProteinMPNN or built-in GPU Boltzmann physics designer; refuses to redesign protected chains/sites unless specified).
   - Automated GPU bottleneck fixing: `repair_pose(pose_id=..., interface="A_B", designable_chains=["B"])` (joint-verified with epistasis tracking, rollback, and disulfide/ligand protection).
   - Targeted single-site edit: `mutate_pose(pose_id=..., target="B:42", new_aa="L")` (refuses ligands and disulfide cysteines by default).
   - Relaxation & steering: `relax_pose(pose_id=..., engine="fastrelax" | "openmm")`, `steer_pose`, `dock_pose`.
4. **Verify Stability & Break Predictor Echo Chambers**:
   - Explicit-solvent MD check: `run_md_stability(pose_id=..., interface="A_B", solvent_model="explicit_tip3p")` (TIP3P water box + 150 mM NaCl + PME/NPT + interface H-bond retention & backbone RMSD).
   - Cross-family structure verification: `discover_predictors()` to inspect installed backends (`protenix`, `boltz`, `esmfold`, `chai`) and use `demotic.predict` (`fold_monomer`, `check_monomer_collapse`, `predict_complex`, `cross_family_verify`) to catch unbound collapse and single-model echo chambers.
5. **Explain, Certify, Shortlist, Plan & Close the Wet-Lab DBTL Loop**:
   - Always call `explain_diff(pose_before, pose_after)` + `accept_improvement` to guard against Goodharting and verify causal energy/clash/H-bond gains.
   - Generate adversarial decoys with `make_decoys` and audit judges with `certify_descriptor` + `check_reproducibility`.
   - Plan noise-aware compute funnels with `plan_funnel` and report ensembles via `score_interface_ensemble` (median, IQR, Wilson-CI convergence rate).
   - Rank candidates via `campaign_rank`, shortlist via `shortlist_diverse` or order-invariant Gaussian-copula `select_hit_portfolio`, check `check_ranking_fragility`, and choose highest-ROI actions via `plan_next_action`.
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
