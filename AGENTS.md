# Demotic Agent Operating Guide (`AGENTS.md`)

This repository implements **Demotic** — an open-source, GPU-native, differentiable, Glass-Box macromolecular modeling, design, and interface analysis platform.

## Architecture (Strict Acyclic Layered DAG)
Never introduce circular imports across layers:
- **Layer 0–1**: `demotic.types` (`EnergyValue`, `UnitMismatchError`), `demotic.core` (`Pose`, `PoseBatch`, `io`, `adapters`, `prep`, `provenance`, `evidence` [`EvidenceClaim`, `audit_evidence_claims`], `system` [`MolecularSystem`, `MolecularState`, `AssayCondition`]), `demotic.native` (C++17+OpenMP single & batched Connolly $S_c$, multi-probe SASA, MolProbity clashscore).
- **Layer 2**: `demotic.scoring` (`ScoreFunction` beta2016 + PyTorch autograd, differentiable `Restraint`s, `OpenMMScoreFunction`, pluggable `MLIPScoreFunction` / `MLIPBackend`).
- **Layer 3–4**: `demotic.selectors` (boolean algebra `& | ~ -`, `EpitopeSelector`), `demotic.movers` (`PackRotamers`, `MutateResidue`, `FastRelax`, `OpenMMRelax`, `DifferentiableOptimize`, `MonteCarlo`, `Align`, `SequenceMover` `>>`).
- **Layer 5**: `demotic.analysis` (`surface` [single & batched $S_c$/PackStat], `interactions` [single & batched BUNS/dBUNS], `solvation` [Wesson-Eisenberg ASP + 3D bridging/frustrated waters], `interface` [`InterfaceAnalyzer`, `interface_score_ensemble`], `metrics`, `confidence` [length-aware Dunbrack ipSAE v4, Zhu 2023 pDockQ2, Bryant pDockQ, Kim LIS], `specificity` [`compute_specificity_margin`], `stability` [`analyze_monomer_stability`, `analyze_bound_vs_unbound`]), `demotic.steer` (`PhysicsSteeringGuide`, batched `[B,N,3]` differentiable clash/interface/dBUNS/dSAP & Feynman-Kac log-weights).
- **Layer 6**: `demotic.ligand`, `demotic.dynamics`, `demotic.design` (`antibody`, `scanning`, `developability` + `route_to_assay`, `symmetry`, `docking`), `demotic.landscape` (`evaluate_landscape`, `analyze_ph_switch`, `analyze_escape_resilience`), `demotic.dbtl` (`DBTLLedger` with rich `OutcomeStatus` & frozen zero-leakage snapshots, `ActiveLearningAdvisor`, `FailureHypothesis`, `BoundedPhysicsCorrection`), `demotic.diagnostics` (`DesignDoctor`, `explain_diff`, joint-verified `DesignRepairer` with epistasis/rollback, `CampaignAnalyzer`, order-invariant Gaussian-copula `select_hit_portfolio`), `demotic.validation` (`certify`, `CalibrationBench` with `min_detectable_auc` & difficulty strata, `ceiling_probe`, `target_audit`, `mutant_panel`, `predictor_sensitivity`, `ScoreCalibrator`, `PrefilterLadder`), `demotic.pipeline` (`CoDesignCampaign`, noise-aware `SuccessiveHalvingFunnel` + `plan_funnel`, `BatchRunner`, integrity-verified `StagePipeline`), `demotic.planning` (VoI `plan_next_action`, `check_ranking_fragility`, Goodhart `SelectionPolicy` / `accept_improvement`, `compile_requirements`).
- **Layer 7**: `demotic.agent` (durable `AgentWorkspace` with `save_snapshot`/`load_snapshot`, `AgentToolbox` [32 tools], `DemoticMCPServer`), `demotic.cli`, `demotic.__init__`.

## Recommended Agentic Design Loop (Glass-Box)
1. **Load** structures via `load_pose` (use `prepare_ligands=True` for protein–ligand mmCIF complexes). Keep structures in workspace handles (`pose_id`) rather than pasting PDB text into context.
2. **Diagnose** first with `diagnose_pose` (`DesignDoctor`) to inspect literature-cited gates, **protected anchor residues** (do not mutate!), and exact root-cause defects (`steric_clash`, `frustrated_interface_residue`, `buried_unsat_polar`, `packing_cavity`, `aggregation_hotspot`, `chemical_liability`).
3. **Intervene** via `repair_pose` (closed-loop GPU bottleneck repair), `mutate_pose`, `relax_pose`, or `dock_pose`.
4. **Verify** causality with `explain_diff(before, after)` and compare multiple branches via `campaign_rank` (NSGA-II Pareto frontier + failure-mode bottlenecks).
5. **Certify & Scale**: validate scoring metrics with `certify_descriptor` + `make_decoys` (incl. `greasy_interface` traps), report distributions via `score_interface_ensemble`, shortlist via `shortlist_diverse` (hard vetoes + TM/SeqID clustering), and use `BatchRunner` for resumable sweeps.
6. **Connect via MCP**: run `demotic mcp` to expose all 20 tools and provenance ledger resources (`demotic://workspace/poses`, `demotic://workspace/ledger`) over JSON-RPC 2.0 stdio.

## Engineering Rules
- Zero placeholders or mock scores — every metric must be physically computed and validated on experimental crystal structures (`tests/fixtures/`).
- Check `ruff check src tests benchmarks` and `pytest -v` before committing.
- Never silently swallow missing chains, invalid residues, or failed platforms; fail loud with actionable diagnostics.
