# Demotic Provenance & Architecture Reference

## 1. Strict Acyclic Layered DAG (`demotic.types.PACKAGE_LAYERS`)

Every package in `src/demotic/` is assigned an explicit layer rank in `demotic.types.PACKAGE_LAYERS`. Upward imports and inter-package cycles are forbidden and checked mechanically by `tests/test_symphony_e2e.py` and `scripts/verify_ci_local.py`.

| Layer | Packages | Role |
|---|---|---|
| 0 | `types` | Units (`EnergyValue`), `DemoticError` hierarchy, `PACKAGE_LAYERS` |
| 1 | `core`, `native`, `theorems` | `Pose`, `PoseBatch`, I/O, `MethodProvenance`, C++17+OpenMP geometry, 56 vendored Lean 4 (`v4.8.0`) theorem families |
| 2 | `scoring` | Rosetta `beta2016` (`tmol`), OpenMM AMBER, pluggable MLIPs, differentiable restraints |
| 3 | `selectors` | Composable residue/epitope boolean selector algebra |
| 4 | `movers` | `PackRotamers`, `MutateResidue`, `FastRelax`, `OpenMMRelax`, `DifferentiableOptimize`, `MonteCarlo` |
| 5 | `analysis`, `steer` | Connolly $S_c$, void packing, BUNS/dBUNS, Debye-Huckel + 2-body Thole + Manning electrostatics, confidence, SE(3) POCS kinematics |
| 60 | `ligand`, `dynamics`, `design`, `predict`, `landscape`, `dbtl` | Small molecules, implicit/explicit MD, antibody/HLA/TME/CellGemma co-design, structure predictors, Boltzmann ensembles, DBTL ledger |
| 61 | `validation` | Calibration bench, pre-registered e-process guard, PoseBusters/RNA/Ion multimodal eval, pure funnel math |
| 62 | `diagnostics` | `DesignDoctor`, causal counterfactuals, `mintfig` + `seal_publication_figure`, manuscript claim audit, certified ranking, portfolio selection |
| 63 | `planning` | BindCraft presets, design spec audit/repair, VoI next-action planner, designability-first campaign compiler |
| 64 | `pipeline`, `interop` | `OrthogonalPhysicsSelector`, `PhysicsPortfolioRefiner`, `CampaignRunner`, RO-Crate packages, ARAH recipe & 14 SHA-256 oracles |
| 70 | `agent`, `cli` | `AgentWorkspace`, 98-tool `AgentToolbox`, `DemoticMCPServer` (JSON-RPC 2.0 stdio), 60 CLI commands |

## 2. Self-Certifying Glass-Box Method Provenance (`demotic.core.evidence`)

Demotic applies its own epistemic rules to itself via `METHOD_PROVENANCE_REGISTRY` and `audit_demotic_self_provenance()`:

- **`faithful`**: Exact implementation of the published formula/algorithm backed by explicit `reference_anchors` (e.g., Connolly $S_c$ on `2PTC`, Rosetta `beta2016` on `1BRS`, Zhu `pDockQ2` / Bryant `pDockQ` / Dunbrack `ipSAE`, Howard-Ramdas predictable one-sided paired e-process).
- **`approximate`**: Physically derived closed-form model with explicit `known_approximations` (e.g., solvent-screened Debye-Huckel + two-body Thole first-order polarization + Manning condensation; steady-state Krogh/Thiele penetration; fitted Stage-2 `ExpressionDecoder`s).
- **`inspired_by`**: Heuristic proxy inspired by a published concept without claiming numerical equivalence to the original package (e.g., `compute_void_packing_score`, geometric interfacial cavity water heuristic, 11-supertype HLA anchor-pocket PSSM, 3-hop mechanistic PPI graph).
- **`rank_ordinal`**: Bounded `[-1, +1]` ordinal rank proxy with `validation_scope="unvalidated"` when Stage-1 discrete CellGemma residual tokens have no Stage-2 `ExpressionDecoder` attached.

## 3. Vendored Lean 4 (`v4.8.0`) Proof-Carrying Certificates (`demotic.theorems`)

All 56 Lean 4 proof source files (`351` theorem declarations, `0` `sorry`/`admit`, toolchain `leanprover/lean4:v4.8.0`, pinned to MIT-licensed commit `47d3a1e7ff1f03e7700b4a90c788c9b23171c387`) are vendored inside `src/demotic/theorems/lean_proofs/` and indexed with SHA-256 hashes in `src/demotic/theorems/lean_manifest.json`.

Verify integrity at any time with:

```python
import demotic as dm
print(dm.verify_all_vendored_lean_proofs())
print(dm.audit_demotic_self_provenance().summary)
```
