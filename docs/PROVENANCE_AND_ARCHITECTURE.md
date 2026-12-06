# Demotic Provenance & Architecture Reference

## 1. Strict Acyclic Layered DAG (`demotic.types.PACKAGE_LAYERS`)

Every package in `src/demotic/` is assigned an explicit layer rank in `demotic.types.PACKAGE_LAYERS`. Upward imports and inter-package cycles are forbidden and checked mechanically across `import`, `from ... import`, relative imports, and `importlib.import_module` by `tests/test_symphony_e2e.py` and `scripts/verify_ci_local.py`.

| Layer | Packages | Role |
|---|---|---|
| 0 | `types`, `_version` | Units (`EnergyValue`), `DemoticError` + `EpistemicTypeError` hierarchy, `MethodFidelity`, `ValidationScope`, `PACKAGE_LAYERS`, single-source `__version__` |
| 1 | `core`, `native`, `theorems` | `Pose`, `PoseBatch`, bounded I/O, `MethodProvenance` + `Evidence[T]` epistemic lattice + `DemoticReport`, RFC 8032 Ed25519 DSSE + domain-separated HMAC `crypto`, C++17+OpenMP geometry, 68 vendored Lean 4 (`v4.34.1`) theorem families + 20 live kernel-checked invariants (`DemoticInvariants.lean`) |
| 2 | `scoring` | Rosetta `beta2016` (`tmol`), OpenMM AMBER, pluggable MLIPs (`HyFFBackend`, `ASEMLIPBackend`, float64 `AnalyticalNonbondedBackend`), differentiable restraints |
| 3 | `selectors` | Composable residue/epitope boolean selector algebra |
| 4 | `movers` | `PackRotamersMover`, `MutateResidueMover`, `FastRelaxMover`, `OpenMMRelaxMover`, `DifferentiableOptimizeMover`, `MonteCarloMover` |
| 5 | `analysis`, `steer` | Connolly $S_c$ + certified coordinate-perturbation intervals (`certify_sc_interval`), `compute_void_packing_score`, BUNS/dBUNS, disulfide-aware Debye-Huckel + 2-body Ponder/AMOEBA Thole + Manning electrostatics, confidence, SE(3) POCS kinematics |
| 60 | `ligand`, `dynamics`, `design`, `landscape`, `validation` | Small molecules, implicit/explicit MD (unrestrained production + short-probe honesty), antibody/HLA/TME/CellGemma co-design (with mandatory baselines), Boltzmann ensembles, calibration bench, mixture-capital e-process guard, RFC 6962 `MerkleExposureLedger`, PoseBusters/RNA/Ion multimodal eval, pure funnel math |
| 61 | `dbtl`, `planning`, `predict` | DBTL ledger & active learning, BindCraft presets, design spec audit/repair, VoI next-action planner, designability-first campaign compiler, structure predictors |
| 62 | `diagnostics` | `DesignDoctor`, causal counterfactuals, `mintfig` + `seal_publication_figure`, manuscript claim audit, certified ranking, portfolio selection |
| 63 | `pipeline` | `OrthogonalPhysicsSelector`, `PhysicsPortfolioRefiner`, `CoDesignCampaign`, `CampaignRunner` + `ResourceBudget`, RO-Crate reproduction packages |
| 64 | `interop` | ARAH `dc5a2b5`-pinned `arah-recipe-v1`, 14 SHA-256 Domain Oracles, `CachedFeatureDonor`, proven claim bundles |
| 70 | `agent`, `cli`, `__main__` | `AgentWorkspace` (sandboxed, atomic, hash-chained ledger), 98-tool strict-Pydantic `AgentToolbox`, `DemoticMCPServer` (sandboxed by default, JSON-RPC 2.0 stdio), 60 CLI commands (`python -m demotic`) |

## 2. Self-Certifying Glass-Box Method Provenance (`demotic.core.evidence`)

Demotic applies its own epistemic rules to itself via `METHOD_PROVENANCE_REGISTRY` (24 registered methods) and `audit_demotic_self_provenance()`:

- **`faithful`**: Exact implementation of the published formula/algorithm backed by explicit `reference_anchors` (e.g., Connolly $S_c$ on `2PTC`, Rosetta `beta2016` on `1BRS`, DockQ v2, lDDT, Zhu `pDockQ2` / Bryant `pDockQ` / Dunbrack `ipSAE`, Waudby-Smith & Ramdas bounded-betting mixture-capital e-process, Boltzmann importance-sampling reweighting, PoseBusters chemical/symmetry-RMSD evaluation).
- **`approximate`**: Physically derived closed-form model with explicit `known_approximations` (e.g., solvent-screened Debye-Huckel + two-body Thole first-order polarization + Manning condensation; steady-state Krogh/Thiele penetration; fitted Stage-2 `ExpressionDecoder`s; 5-class rectangular Lovell-inspired Ramachandran; MolProbity-style clashscore; index-matched TM-weighted Kabsch TM-score; H-bonds/BUNS; monomer stability; OpenMM MD; SE(3) POCS kinematics).
- **`inspired_by`**: Heuristic proxy inspired by a published concept without claiming numerical equivalence to the original package (e.g., `compute_void_packing_score`, geometric interfacial cavity water heuristic, 11-supertype HLA anchor-pocket PSSM, 3-hop mechanistic PPI graph, float64 analytical non-bonded MLIP fallback).
- **`rank_ordinal`**: Bounded `[-1, +1]` ordinal rank proxy with `validation_scope="unvalidated"` when Stage-1 discrete CellGemma residual tokens have no Stage-2 `ExpressionDecoder` attached.

## 3. Lean 4 (`v4.34.1`) Proof-Carrying Certificates & Live Kernel Verification (`demotic.theorems`)

Demotic separates two explicit provenance tiers for formal verification and binds every emitted `TheoremCertificate` via `certificate_content_sha256` + anti-proof-laundering (`tag_certificate_input_epistemics`):

1. **Vendored Mathlib-based theorem library (`src/demotic/theorems/lean_proofs/`)**: All 68 upstream theorem families across 77 `.lean` files (`693` `theorem` + `256` `lemma` = `949` declarations from `Hazqeel09/solved@fd7aec0`, `0` `sorry`/`admit`/`axiom`/`native_decide`/`unsafe`/`decide +native`/`opaque`/`import Lean`/`@[extern]`, upstream toolchain `leanprover/lean4:v4.34.1`, including companion modules `EpistasisPoelwijk.lean`, `JarzynskiEquality.lean`, `MarkovCheeger.lean`, `WaldSequential.lean`, `ComputeScaling.lean`, plus support files `Formal/Stats/Divergence.lean`, `Formal/Geometry/SpectralCheeger.lean`, `Formal/Geometry/SpectralGraph.lean`, `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`). Integrity is verified against `src/demotic/theorems/lean_manifest.json` whose SHA-256 digest is pinned inside `demotic.theorems.base.LEAN_MANIFEST_SHA256`.
2. **Live local Lean 4.34.1 kernel-checked invariants (`src/demotic/theorems/lean_proofs/DemoticInvariants.lean`)**: 20 standalone zero-dependency theorems covering Demotic's exact e-process supermartingale validity, Boltzmann uniformity at $T=T_0$, Kish ESS bounds, FWER draw scaling, tie-midrank conservation, clone-invariant copula bounds, surrogate paradox bounds, information ceilings, bivalent avidity hook optimum, and Merkle/e-BH/Potts gauge invariants. Verified directly by running the Lean 4.34.1 kernel plus `#print axioms` (`['Quot.sound', 'propext']`) via `dm.verify_local_lean_invariants()`.

## 4. Tri-State Integrity & Cryptographic Attestation Model (`demotic.core.crypto`)

Artifacts (`mintfig`, `repro`, `interop/bundle`, `MerkleExposureLedger`) emit an explicit tri-state `VerificationStatus` (`attested | integrity_only | failed`):
- **`integrity_only`** (`integrity_only_unkeyed_sha256`): detects accidental corruption and drift, not adversarial re-hashing by an attacker with write access.
- **`attested`** (`attested_ed25519` or `authenticated_hmac_sha256`): either asymmetric RFC 8032 Ed25519 inside a DSSE PAE + in-toto v1 envelope (public-key verifiable without sharing secrets) or constant-time mandatory domain-separated HMAC-SHA256 (per-artifact domain separation prevents cross-artifact tag replay; empty `DEMOTIC_SIGNING_KEY=""` fails closed).
- **`failed`**: any hash mismatch, invalid signature, missing mandatory field (`ro_crate_sha256`, `ledger_head_sha256`), or injected extra file anywhere in the artifact directory.

Verify integrity at any time with:

```python
import demotic as dm
print(dm.verify_all_vendored_lean_proofs())
print(dm.verify_local_lean_invariants())
print(dm.audit_demotic_self_provenance().summary)
```
