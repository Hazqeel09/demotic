---
name: demotic
description: Run GPU-native, Glass-Box protein & ligand modeling, interface analysis, mutational scanning, biologics developability, OpenMM MD, and Pareto campaign optimization with Demotic.
---

# Demotic Scientific Agent Skill

Use **Demotic** whenever a task involves macromolecular structure scoring, relaxation, protein–protein or protein–ligand interface evaluation, hotspot discovery, developability auditing, structural validation, or closed-loop molecule optimization.

## Standard Glass-Box Workflow

Always diagnose *before* mutating or relaxing so you preserve binding anchors and fix true root causes:

1. **Load** into a workspace handle (`demotic.agent.AgentToolbox` or MCP `load_pose`):
   - Protein–protein / monomer: `load_pose(path="complex.pdb")`
   - Protein–ligand: `load_pose(path="complex.cif", prepare_ligands=True)`
2. **Diagnose** (`diagnose_pose` / `demotic diagnose`):
   - Inspect `protected_anchors` (top stabilizing residues — **do not mutate**).
   - Inspect `defects` (exact residue, atom, driving energy term, severity, mechanism-matched candidate AAs).
3. **Repair / Refine**:
   - Automated GPU bottleneck fixing: `repair_pose(pose_id=..., interface="A_B", designable_chains=["B"])`
   - Targeted single-site edit: `mutate_pose(pose_id=..., target="B:42", new_aa="L")`
   - Relaxation: `relax_pose(pose_id=..., engine="fastrelax")` or `engine="openmm"`
4. **Explain, Certify & Shortlist**:
   - Always call `explain_diff(pose_before, pose_after)` to verify which energy terms, residues, clashes, and H-bonds actually improved.
   - Before trusting any custom cutoff, generate adversarial decoys with `make_decoys` (including `greasy_interface` and `rigid_body`) and audit your judge with `certify_descriptor` (or `demotic.validation.certify`) and `check_reproducibility`.
   - Use `score_interface_ensemble` (median, IQR, Wilson-CI convergence rate) instead of single-draw scores.
   - When selecting from >= 2 candidates, call `campaign_rank` (counterfactual & regional attribution) followed by `shortlist_diverse` (hard vetoes + Deb Constrained-Domination Pareto + TM-score/sequence clustering).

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
