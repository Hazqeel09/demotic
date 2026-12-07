# Demotic Provenance & Architecture Reference

## 1. Strict Acyclic Layered DAG (`demotic.types.PACKAGE_LAYERS`)

Every package in `src/demotic/` is assigned an explicit layer rank in `demotic.types.PACKAGE_LAYERS`. Upward imports and inter-package cycles are forbidden and checked mechanically across `import`, `from ... import`, relative imports, and `importlib.import_module` by `tests/test_symphony_e2e.py` and `scripts/verify_ci_local.py`.

| Layer | Packages | Role |
|---|---|---|
| 0 | `types`, `_version` | Units (`EnergyValue`), `DemoticError` + `EpistemicTypeError` hierarchy, `MethodFidelity`, `ValidationScope`, `PACKAGE_LAYERS`, single-source `__version__` |
| 1 | `core`, `native`, `theorems` | `Pose` (device-independent CPU-build + fast tensor transfer, exact structural bijection), `PoseBatch`, bounded I/O, `hash_pose` (exact identity seal) + `poses_equivalent` (tolerance equivalence), SE(3)-canonical PCA `canonicalize_se3_coords`, `MethodProvenance` (32 methods) + `Evidence[T]` epistemic lattice + `DemoticReport` (57 subclasses w/ `__getattr__` did-you-mean hints), 5-state fail-closed RFC 8032 Ed25519 DSSE + domain-separated HMAC `crypto`, C++17+OpenMP geometry (universal `py3-none-any` wheel + JIT cache), 68 vendored Lean 4 (`v4.34.1`) theorem families + 20 live kernel-checked invariants (`DemoticInvariants.lean`) |
| 2 | `scoring` | Rosetta `beta2016` (`tmol`), OpenMM AMBER, pluggable MLIPs (`HyFFBackend`, `ASEMLIPBackend`, float64 `AnalyticalNonbondedBackend`), differentiable restraints |
| 3 | `selectors` | Composable residue/epitope boolean selector algebra |
| 4 | `movers` | `PackRotamersMover`, `MutateResidueMover`, `FastRelaxMover`, `OpenMMRelaxMover`, `DifferentiableOptimizeMover`, `MonteCarloMover` |
| 5 | `analysis`, `steer` | Connolly $S_c$ + certified coordinate-perturbation intervals (`certify_sc_interval`), `compute_void_packing_score`, BUNS/dBUNS, disulfide-aware Debye-Huckel + 2-body Ponder/AMOEBA Thole + Manning electrostatics, confidence, SE(3) POCS kinematics |
| 60 | `ligand`, `dynamics`, `design`, `landscape`, `validation` | Small molecules, implicit/explicit MD (unrestrained production + short-probe honesty), antibody/HLA/TME/CellGemma co-design (with mandatory baselines), Boltzmann ensembles, calibration bench, mixture-capital e-process guard, RFC 6962 `MerkleExposureLedger`, PoseBusters/RNA/Ion multimodal eval, pure funnel math |
| 61 | `dbtl`, `planning`, `predict` | DBTL ledger & active learning, BindCraft presets, design spec audit/repair, VoI next-action planner, designability-first campaign compiler, structure predictors |
| 62 | `diagnostics` | `DesignDoctor`, causal counterfactuals, `mintfig` + `seal_publication_figure`, manuscript claim audit, certified ranking, portfolio selection |
| 63 | `pipeline` | `OrthogonalPhysicsSelector`, `PhysicsPortfolioRefiner`, `CoDesignCampaign`, `CampaignRunner` + `ResourceBudget`, RO-Crate reproduction packages |
| 64 | `interop` | ARAH `dc5a2b5`-pinned `arah-recipe-v1`, 14 SHA-256 Domain Oracles, `CachedFeatureDonor`, proven claim bundles |
| 70 | `agent`, `cli`, `__main__` | `AgentWorkspace` (sandboxed, atomic, hash-chained ledger, bounded `256 MiB` LRU elided-artifact lifecycle), 98-tool strict-Pydantic `AgentToolbox` (94 distinct per-tool `outputSchema`s w/ `oneOf` success/error recovery branches & 0 undeclared envelope keys; `2025-06-18` page-1 `<= 48 KB` / legacy unpaginated `<= 215 KB` compact), `DemoticMCPServer` (MCP `2025-06-18` / `2025-03-26` / `2024-11-05` with `outputSchema`, `structuredContent`, content-addressed elision dedup, `resource_link` w/ exact byte `size == totalBytes`, `2025-06-18` default cursor pagination, post-stamp wire-level 64 KiB outbound cap, fail-loud `-32602` oversized unranged + ranged UTF-8-safe `resources/read` across all 4 URIs, sandboxed by default, JSON-RPC 2.0 stdio), 60 CLI commands (`python -m demotic`) |

## 2. Self-Certifying Glass-Box Method Provenance (`demotic.core.evidence`)

Demotic applies its own epistemic rules to itself via `METHOD_PROVENANCE_REGISTRY` (32 registered methods: `15 faithful`, `11 approximate`, `5 inspired_by`, `1 rank_ordinal`, 0 violations) and `audit_demotic_self_provenance()`:

- **`faithful`**: Exact implementation of the published formula/algorithm backed by explicit `reference_anchors` (e.g., Connolly $S_c$ on `2PTC`, Rosetta `beta2016` on `1BRS`, DockQ v2, lDDT, Zhu `pDockQ2` / Bryant `pDockQ` / Dunbrack `ipSAE`, Waudby-Smith & Ramdas bounded-betting mixture-capital e-process, Boltzmann importance-sampling reweighting, PoseBusters chemical/symmetry-RMSD evaluation).
- **`approximate`**: Physically derived closed-form model with explicit `known_approximations` (e.g., solvent-screened Debye-Huckel + two-body Thole first-order polarization + Manning condensation; steady-state Krogh/Thiele penetration; fitted Stage-2 `ExpressionDecoder`s; 5-class rectangular Lovell-inspired Ramachandran; MolProbity-style clashscore; index-matched TM-weighted Kabsch TM-score; H-bonds/BUNS; monomer stability; OpenMM MD; SE(3) POCS kinematics).
- **`inspired_by`**: Heuristic proxy inspired by a published concept without claiming numerical equivalence to the original package (e.g., `compute_void_packing_score`, geometric interfacial cavity water heuristic, 11-supertype HLA anchor-pocket PSSM, 3-hop mechanistic PPI graph, float64 analytical non-bonded MLIP fallback).
- **`rank_ordinal`**: Bounded `[-1, +1]` ordinal rank proxy with `validation_scope="unvalidated"` when Stage-1 discrete CellGemma residual tokens have no Stage-2 `ExpressionDecoder` attached.

## 3. Lean 4 (`v4.34.1`) Proof-Carrying Certificates & Live Kernel Verification (`demotic.theorems`)

Demotic separates two explicit provenance tiers for formal verification and binds every emitted `TheoremCertificate` via `certificate_content_sha256` + anti-proof-laundering (`tag_certificate_input_epistemics`):

1. **Vendored Mathlib-based theorem library (`src/demotic/theorems/lean_proofs/`)**: All 68 upstream theorem families across 77 `.lean` files (`693` `theorem` + `256` `lemma` = `949` declarations from `Hazqeel09/solved@fd7aec0`, `0` `sorry`/`admit`/`axiom`/`native_decide`/`unsafe`/`decide +native`/`opaque`/`import Lean`/`@[extern]`, upstream toolchain `leanprover/lean4:v4.34.1`, including companion modules `EpistasisPoelwijk.lean`, `JarzynskiEquality.lean`, `MarkovCheeger.lean`, `WaldSequential.lean`, `ComputeScaling.lean`, plus support files `Formal/Stats/Divergence.lean`, `Formal/Geometry/SpectralCheeger.lean`, `Formal/Geometry/SpectralGraph.lean`, `lean-toolchain`, `lakefile.toml`, `lake-manifest.json`). Integrity is verified against `src/demotic/theorems/lean_manifest.json` whose SHA-256 digest is pinned inside `demotic.theorems.base.LEAN_MANIFEST_SHA256`.
2. **Live local Lean 4.34.1 kernel-checked invariants (`src/demotic/theorems/lean_proofs/DemoticInvariants.lean`)**: 20 standalone zero-dependency theorems covering Demotic's exact e-process supermartingale validity, Boltzmann uniformity at $T=T_0$, Kish ESS bounds, FWER draw scaling, tie-midrank conservation, clone-invariant copula bounds, surrogate paradox bounds, information ceilings, bivalent avidity hook optimum, and Merkle/e-BH/Potts gauge invariants. Verified directly by running the Lean 4.34.1 kernel plus `#print axioms` (`['Quot.sound', 'propext']`) via `dm.verify_local_lean_invariants()`.

## 4. 5-State Fail-Closed Integrity & Cryptographic Attestation Model (`demotic.core.crypto`)

Artifacts (`mintfig`, `repro`, `interop/bundle`, `MerkleExposureLedger`) emit an explicit 5-state `VerificationStatus` (`attested_asymmetric | authenticated_symmetric | integrity_only | unknown_integrity_mode | failed`):
- **`attested_asymmetric`** (`attested_ed25519`): asymmetric RFC 8032 Ed25519 inside a DSSE PAE + in-toto v1 envelope (public-key verifiable without sharing secrets).
- **`authenticated_symmetric`** (`authenticated_hmac_sha256`): constant-time mandatory domain-separated HMAC-SHA256 (per-artifact domain separation prevents cross-artifact tag replay; empty `DEMOTIC_SIGNING_KEY=""` fails closed).
- **`integrity_only`** (`integrity_only_unkeyed_sha256`): detects accidental corruption and drift, not adversarial re-hashing by an attacker with write access.
- **`unknown_integrity_mode`**: fails closed on any unrecognised/future mode string rather than silently downgrading to `integrity_only`.
- **`failed`**: any hash mismatch, invalid signature, missing verification key on a sealed artifact, missing mandatory field (`ro_crate_sha256`, `ledger_head_sha256`), or injected extra file anywhere in the artifact directory. MS-13 trust boundaries (`export_proven_claim_bundle`, `sign_defect_attestation`, `mint_publication_figure`, `seal_publication_figure`) enforce `require_attested_certificates=True` by default.

## 5. Identity Seals vs. Structural Equivalence & Metamorphic Invariances

- **`hash_pose(pose, *, decimals=3)` vs. `poses_equivalent(a, b, *, atol=1e-3)`**: `hash_pose` is an **exact content identity seal** (quantizing `coords_numpy()` in `float64` -> `int64` with `|decimals={decimals}` folded into the SHA-256 digest); because any quantizer flips at rounding boundaries, use `poses_equivalent(a, b, atol=...)` to test whether two structures match within a coordinate tolerance.
- **Device-Independent Loading, Observed-Device Provenance & Oracles**: `Pose.from_atom_array` and `Pose.from_sequence` construct `tmol.PoseStack` deterministically under `_BUILD_LOCK` on single-threaded CPU before drift-guarded tensor transfer to CUDA, canonicalizing intra-residue atom permutations at construction time; `capture_provenance()` never guesses `cuda.is_available()` (returning `"unknown"` unless given an observed `device`/`pose`/`poses`, verified across all 123 call sites by a pure-CPU allowlist AST guard so callable orchestrators like `BatchRunner`/`CampaignRunner`/`StagePipeline` record `"unknown"` while `CoDesignCampaign` and `HuggingFaceCellGemmaBackend` record real pose/model devices); and `run_domain_oracle` canonicalizes `Pose` inputs to CPU so `pose_sha256`, `input_digest`, and `artifact_digest` are bit-identical across CPU and CUDA while recording observed `device="cpu"`.
- **MS-14 Vacuity-Guarded Metamorphic Verification (`METRIC_REGISTRY`)**: Every `MetricSpec` enforces universal `("se3_rigid",)` invariance, scope-checked `spectator_chain_shift`, and explicit `veto_inclusive: bool = True` boundary semantics at registration time. `run_metamorphic_suite` validates finite bounded tolerances (`0 <= rtol <= 0.25`, `0 <= atol <= 1.0`) and records them on `MetamorphicSuiteReport` + `summary`, rejects bare-string `metrics`/`vetoes`/`diagnostics`/`invariant_under` and unknown metric names cleanly (`TypeError`/`ValueError` with did-you-mean), verifies every perturbation is non-identity (routing vacuous perturbations to `unexpected_skips` rather than passes), runs **22 live non-vacuous checks** on plain `1BRS A_D` across 9 of 14 shipped metrics × 3 `InvarianceKind` relations (`se3_rigid`, `chain_permutation`, `spectator_chain_shift`), and runs **37/37 live non-vacuous checks** across **all 14/14 shipped metrics** when synthetic PAE/pLDDT confidence arrays and an off-target decoy are attached (plus canary falsification proving every relation catches non-invariant metrics).

Verify integrity at any time with:

```python
import demotic as dm
print(dm.verify_all_vendored_lean_proofs())
print(dm.verify_local_lean_invariants())
print(dm.audit_demotic_self_provenance().summary)
```
