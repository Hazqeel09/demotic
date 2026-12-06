# Demotic Provenance & Architecture Reference

## 1. Strict Acyclic Layered DAG (`demotic.types.PACKAGE_LAYERS`)

Every package in `src/demotic/` is assigned an explicit layer rank in `demotic.types.PACKAGE_LAYERS`. Upward imports and inter-package cycles are forbidden and checked mechanically across `import`, `from ... import`, relative imports, and `importlib.import_module` by `tests/test_symphony_e2e.py` and `scripts/verify_ci_local.py`.

| Layer | Packages | Role |
|---|---|---|
| 0 | `types` | Units (`EnergyValue`), `DemoticError` hierarchy, `PACKAGE_LAYERS` |
| 1 | `core`, `native`, `theorems` | `Pose`, `PoseBatch`, I/O, `MethodProvenance`, HMAC/SHA-256 `crypto`, C++17+OpenMP geometry, 56 vendored Lean 4 (`v4.34.1`) theorem families + live kernel-checked `DemoticInvariants.lean` |
| 2 | `scoring` | Rosetta `beta2016` (`tmol`), OpenMM AMBER, pluggable MLIPs (`HyFFBackend`, `ASEMLIPBackend`, float64 `AnalyticalNonbondedBackend`), differentiable restraints |
| 3 | `selectors` | Composable residue/epitope boolean selector algebra |
| 4 | `movers` | `PackRotamersMover`, `MutateResidueMover`, `FastRelaxMover`, `OpenMMRelaxMover`, `DifferentiableOptimizeMover`, `MonteCarloMover` |
| 5 | `analysis`, `steer` | Connolly $S_c$, void packing, BUNS/dBUNS, Debye-Huckel + 2-body Ponder/AMOEBA Thole + Manning electrostatics, confidence, SE(3) POCS kinematics |
| 60 | `ligand`, `dynamics`, `design`, `landscape`, `validation` | Small molecules, implicit/explicit MD, antibody/HLA/TME/CellGemma co-design, Boltzmann ensembles, calibration bench, mixture-capital e-process guard, PoseBusters/RNA/Ion multimodal eval, pure funnel math |
| 61 | `dbtl`, `planning`, `predict` | DBTL ledger & active learning, BindCraft presets, design spec audit/repair, VoI next-action planner, designability-first campaign compiler, structure predictors |
| 62 | `diagnostics` | `DesignDoctor`, causal counterfactuals, `mintfig` + `seal_publication_figure`, manuscript claim audit, certified ranking, portfolio selection |
| 63 | `pipeline` | `OrthogonalPhysicsSelector`, `PhysicsPortfolioRefiner`, `CoDesignCampaign`, `CampaignRunner` + `ResourceBudget`, RO-Crate reproduction packages |
| 64 | `interop` | ARAH `dc5a2b5`-pinned `arah-recipe-v1`, 14 SHA-256 Domain Oracles, `CachedFeatureDonor`, proven claim bundles |
| 70 | `agent`, `cli` | `AgentWorkspace` (sandboxed, atomic, SHA-256 verified), 98-tool strict-Pydantic `AgentToolbox`, `DemoticMCPServer` (JSON-RPC 2.0 stdio), 60 CLI commands |

## 2. Self-Certifying Glass-Box Method Provenance (`demotic.core.evidence`)

Demotic applies its own epistemic rules to itself via `METHOD_PROVENANCE_REGISTRY` (24 registered methods) and `audit_demotic_self_provenance()`:

- **`faithful`**: Exact implementation of the published formula/algorithm backed by explicit `reference_anchors` (e.g., Connolly $S_c$ on `2PTC`, Rosetta `beta2016` on `1BRS`, DockQ v2, lDDT, Zhu `pDockQ2` / Bryant `pDockQ` / Dunbrack `ipSAE`, Waudby-Smith & Ramdas bounded-betting mixture-capital e-process, Boltzmann importance-sampling reweighting, PoseBusters chemical/symmetry-RMSD evaluation).
- **`approximate`**: Physically derived closed-form model with explicit `known_approximations` (e.g., solvent-screened Debye-Huckel + two-body Thole first-order polarization + Manning condensation; steady-state Krogh/Thiele penetration; fitted Stage-2 `ExpressionDecoder`s; 5-class rectangular Lovell-inspired Ramachandran; MolProbity-style clashscore; index-matched TM-weighted Kabsch TM-score; H-bonds/BUNS; monomer stability; OpenMM MD; SE(3) POCS kinematics).
- **`inspired_by`**: Heuristic proxy inspired by a published concept without claiming numerical equivalence to the original package (e.g., `compute_void_packing_score`, geometric interfacial cavity water heuristic, 11-supertype HLA anchor-pocket PSSM, 3-hop mechanistic PPI graph, float64 analytical non-bonded MLIP fallback).
- **`rank_ordinal`**: Bounded `[-1, +1]` ordinal rank proxy with `validation_scope="unvalidated"` when Stage-1 discrete CellGemma residual tokens have no Stage-2 `ExpressionDecoder` attached.

## 3. Lean 4 (`v4.34.1`) Proof-Carrying Certificates & Live Kernel Verification (`demotic.theorems`)

Demotic separates two explicit provenance tiers for formal verification:

1. **Vendored Mathlib-based theorem library (`src/demotic/theorems/lean_proofs/`)**: All 56 upstream theorem family files (`351` `theorem` + `139` `lemma` = `490` declarations, `0` `sorry`/`admit`/`axiom`/`native_decide`/`unsafe`, upstream toolchain `leanprover/lean4:v4.34.1`, plus vendored `Formal/Stats/Divergence.lean`, `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`). Integrity is verified against `src/demotic/theorems/lean_manifest.json` whose SHA-256 digest is pinned inside `demotic.theorems.base.LEAN_MANIFEST_SHA256`.
2. **Live local Lean 4.34.1 kernel-checked invariants (`src/demotic/theorems/lean_proofs/DemoticInvariants.lean`)**: 15 standalone zero-dependency theorems covering Demotic's exact e-process supermartingale validity, Boltzmann uniformity at $T=T_0$, Kish ESS bounds, FWER draw scaling, tie-midrank conservation, and clone-invariant copula bounds. Verified directly by running the Lean 4 kernel via `dm.verify_local_lean_invariants()`.

## 4. Integrity & Authentication Model (`demotic.core.crypto`)

Artifacts (`mintfig`, `repro`, `interop/bundle`) explicitly distinguish:
- **`integrity_only_unkeyed_sha256`** (default when no `DEMOTIC_SIGNING_KEY` is provided): detects accidental corruption and drift, not adversarial re-hashing by an attacker with write access.
- **`authenticated_hmac_sha256`** (when `signing_key` or `DEMOTIC_SIGNING_KEY` is supplied): verifies constant-time keyed HMAC-SHA256 tags and rejects forged re-hashed artifacts.

Verify integrity at any time with:

```python
import demotic as dm
print(dm.verify_all_vendored_lean_proofs())
print(dm.verify_local_lean_invariants())
print(dm.audit_demotic_self_provenance().summary)
```
