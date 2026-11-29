# Changelog

All notable changes to **Demotic** are documented in this file.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and Semantic Versioning.

## [0.10.0] - 2026-11-29

### Added
- **Independent Reference Validation Suite (`demotic.validation.reference`)**: Pinned reference-agreement benchmarks comparing Demotic's statistical metrics (including all-tied zero-scorer adversarial checks), Dunbrack `ipSAE v4` / Zhu `pDockQ2`, `DockQ v2`, and C++17+OpenMP geometry (`S_c`, FreeSASA) against independent reference implementations with explicit tolerances, unsupported-case accounting, and repeated timing benchmarks; plus selective-prediction risk–coverage evaluation (`evaluate_selective_prediction`).
- **Lineage- & Group-Aware Outcome Benchmarks (`demotic.validation.bench`)**: Extended `BenchItem` with `parent_id`, `target_family`, `study_id`, `lab_id`, `endpoint`, `condition_summary`, `label_evidence`, and `partition`; added effective parent/family count reporting and leak-free `CalibrationBench.group_split(...)` separating development, calibration, and final evaluation partitions.
- **Consistent Candidate Evidence Reports (`demotic.diagnostics.evidence_report`)**: Single report generator joining candidate identity, sequence/structure SHA-256 fingerprints, generation spec version, revision history, required-check status matrix (`passed`/`failed`/`missing`/`not_applicable`), repeated-prediction distributions, control-panel counts, and wet-lab observations — with hard consistency guards refusing silent mixing of incompatible sequences, specs, score definitions, or partial passes, plus cohort reconciliation (`0/40` vs `3/24`) and Markdown/HTML/JSON exports.
- **Enforced Prospective Validation Workflow (`demotic.dbtl.prospective`)**: Registered `ProspectiveStudyProtocol` & `ProspectiveStudyManager` with cryptographic sealing (`register_and_seal`), strict pre-existing outcome rejection, lab receipt acknowledgement, tamper-evident hash verification on reopen, append-only amendments/deviations, blinded ID ingestion, and CONSORT-style denominator accounting (overall process yield vs assay-evaluable performance).
- **Condition- & Replicate-Preserving Experimental Imports (`demotic.dbtl.ledger`, `demotic.dbtl.imports`)**: Extended `AssayMeasurement` with typed `AssayCondition`, `lab_id`, `batch_id`, `measurement_date`, `replicate_id`, `replicate_kind`, `construct_id`, `study_id`, `blinded_id`, and raw-file SHA-256; added `DBTLLedger.condition_grouped_assays(...)` preventing accidental cross-condition pooling; added `preview_experimental_csv` / `import_experimental_csv` with unit/censoring/status parsing and unknown-condition preservation.
- **Workflow Run RO-Crate Reproduction Packages (`demotic.pipeline.repro`)**: `export_reproduction_package` & `verify_reproduction_package` generating JSON-LD 1.1 `ro-crate-metadata.json`, pinned versions, SHA-256 input/output manifests, numerical tolerances, and an independently executable CPU/GPU `replay.py` script (`demotic export-repro`, `demotic verify-repro`).
- **Enforced Three-Tier Prediction Claim Scopes (`demotic.core.evidence`, `demotic.validation.consensus`, `demotic.dbtl.correction`)**: `ClaimTier` (`supported_prediction`, `descriptive_score`, `no_supported_prediction`) & `PredictionScope`; fallback predictions in `BoundedPhysicsCorrection` can no longer silently claim calibrated support; `aggregate_predictor_consensus` tracks independent model families and shared-data caveats.
- **Co-Pilot Process Intelligence**: Pre-flight 3D/steric/SASA/bound `audit_design_spec`, Winner's Curse exact order-statistic `expected_max_inflation` & `screen_and_confirm`, Fisher/BH-FDR 3D patch `analyze_epitope_usage`, and resource-governed resumable `CampaignRunner` & `ResourceBudget`.
- **Explicit-Solvent MD, Aggregation, Proteome Safety, Inverse Folding & Multi-Family Predict**: `explicit_tip3p` + 150 mM NaCl + PME/NPT MD with H-bond retention (`md_stability`), AGGRESCAN/CamSol/3D SAP (`compute_aggregation_propensity`), k-mer + BLOSUM62 (`screen_self_similarity`), pluggable `inverse_fold` (`PhysicsInverseFolder` + `ProteinMPNNBackend`), and frictionless `demotic.predict` (`Protenix`, `Boltz`, `ESMFold`, `Chai`, `fold_monomer`, `check_monomer_collapse`, `cross_family_verify`).
- **Foolproof Agentic Interface (50 MCP Tools)**: Expanded `AgentToolbox` with `guided_triage` autopilot, strict Pydantic `Literal` schemas, built-in `guardrails`, disulfide/ligand mutation protection, ligand-preserving `.cif` workspace snapshots, and `CITATION.cff`.

### Fixed
- Resolved GitHub Actions CPU CI failure by installing `--extra ligand` (`tmol[ligand]`) for protein–ligand tests and running the full hardening and validation suites in CI.
- Hardened physics, statistics, and core layers: zero-leakage per-fold Ridge LOO-CV in `BoundedPhysicsCorrection`, Mercer-PSD multi-scale sequence kernel and non-inverted `no_detected_binding` in `ActiveLearningAdvisor`, exact non-central-$t$ / Beta FNR in `plan_funnel`, tie-invariant grouped PR-AUC/EF and exact small-$n$ `min_detectable_auc`, 2-hop Weisfeiler-Lehman order-invariant Gaussian-copula `select_hit_portfolio`, 3-chain/6-chain spectator isolation in `MLIPScoreFunction` and `analyze_interface_solvation`, exact `kJ/mol` $k_B T$ & Wyman pH-switch additivity, and live Germinal CDR helical-collapse detection.

## [0.9.0] - 2026-11-28
- Added VoI `plan_next_action`, `check_ranking_fragility`, Goodhart-safe `SelectionPolicy` / `accept_improvement`, `compile_requirements`, `EvidenceClaim`, `MolecularSystem`, order-invariant Gaussian-copula `select_hit_portfolio`, joint-verified `DesignRepairer`, noise-aware `SuccessiveHalvingFunnel`, `ceiling_probe`, `target_audit`, `mutant_panel`, and `route_to_assay`.

## [0.8.0] - 2026-11-27
- Added differentiable GPU `PhysicsSteeringGuide`, pluggable `MLIPScoreFunction`, Wesson-Eisenberg + 3D water `analyze_interface_solvation`, and Boltzmann multi-state / pH-switch / escape-resilience `demotic.landscape`.

## [0.7.0] - 2026-11-26
- Added IMGT antibody/VHH annotation, Raybould TAP developability, `DBTLLedger`, `ActiveLearningAdvisor`, and `CoDesignCampaign`.
