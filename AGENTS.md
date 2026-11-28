# Demotic Agent Operating Guide (`AGENTS.md`)

This repository implements **Demotic** — an open-source, GPU-native, differentiable, Glass-Box macromolecular modeling, design, and interface analysis platform.

## Architecture (Strict Acyclic Layered DAG)
Never introduce circular imports across layers:
- **Layer 0–1**: `demotic.types` (`EnergyValue`, `UnitMismatchError`), `demotic.core` (`Pose`, `PoseBatch`, `io`, `adapters` [`Pose.from_boltz`, `Pose.from_alphafold`, `PredictedComplex`], `prep` [`prepare_structure` via PDBFixer], `provenance` [`ProvenanceStamp`, `capture_provenance`]), `demotic.native` (C++17+OpenMP single & batched Connolly $S_c$, multi-probe SASA, MolProbity clashscore).
- **Layer 2**: `demotic.scoring` (`ScoreFunction` beta2016 + PyTorch autograd, differentiable `Restraint`s, `OpenMMScoreFunction`, pluggable `MLIPScoreFunction` / `MLIPBackend`).
- **Layer 3–4**: `demotic.selectors` (boolean algebra `& | ~ -`, `EpitopeSelector`), `demotic.movers` (`PackRotamers`, `MutateResidue`, `FastRelax`, `OpenMMRelax`, `DifferentiableOptimize`, `MonteCarlo`, `Align`, `SequenceMover` `>>`).
- **Layer 5**: `demotic.analysis` (`surface` [single & batched $S_c$/PackStat], `interactions` [single & batched BUNS/dBUNS], `solvation` [Wesson-Eisenberg ASP + 3D bridging/frustrated waters], `interface` [`InterfaceAnalyzer`, `interface_score_ensemble`], `metrics`, `confidence` [length-aware Dunbrack ipSAE v4, Zhu 2023 pDockQ2, Bryant pDockQ, Kim LIS], `specificity` [`compute_specificity_margin`], `stability` [`analyze_monomer_stability`, `analyze_bound_vs_unbound`]), `demotic.steer` (`PhysicsSteeringGuide`, batched `[B,N,3]` differentiable clash/interface/dBUNS/dSAP & Feynman-Kac log-weights).
- **Layer 6**: `demotic.ligand` (RosettaGenFF, PLIP, RDKit), `demotic.dynamics` (GPU OpenMM MD + ensemble MM-GBSA), `demotic.design` (`antibody` [IMGT VH/VHH/VL, `CDRSelector`, Germinal paratope/helix & epitope audit, Raybould TAP], `scanning`, `developability`, `symmetry`, `docking`), `demotic.landscape` (`evaluate_landscape`, `analyze_ph_switch`, `analyze_escape_resilience`), `demotic.dbtl` (`DBTLLedger`, prospective wet-lab judge audit & rule rewriter, censoring-aware `GaussianProcessSurrogate`, Kriging-Believer `ActiveLearningAdvisor`), `demotic.diagnostics` (`DesignDoctor`, `explain_diff`, `DesignRepairer`, `CampaignAnalyzer`, `select_diverse_shortlist`, `aggregate_certified_ranks`, `diagnose_failure_bucket`, `select_hit_portfolio`), `demotic.validation` (`certify`, `certify_metric`, `@metric`, `CalibrationBench`, `ScoreCalibrator`, `target_z_score`, `hierarchical_shrinkage`, `lower_confidence_bound`, `aggregate_predictor_consensus`, `make_decoys`, `check_reproducibility`, `score_ensemble`, `PrefilterLadder`), `demotic.pipeline` (`CoDesignCampaign`, `CandidateGenerator`, `DirectoryProposalAdapter`, `PhysicsMutagenesisGenerator`, `BatchRunner`, `StagePipeline`, `SuccessiveHalvingFunnel`).
- **Layer 7**: `demotic.agent` (`AgentWorkspace`, `AgentToolbox` [28 tools], `DemoticMCPServer`), `demotic.cli`, `demotic.__init__`.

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
