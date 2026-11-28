# Demotic Agent Operating Guide (`AGENTS.md`)

This repository implements **Demotic** — an open-source, GPU-native, differentiable, Glass-Box macromolecular modeling, design, and interface analysis platform.

## Architecture (Strict Acyclic Layered DAG)
Never introduce circular imports across layers:
- **Layer 0–1**: `demotic.types`, `demotic.core` (`Pose`, `PoseBatch`, `io`), `demotic.native` (C++17+OpenMP Connolly $S_c$, multi-probe SASA, MolProbity clashscore).
- **Layer 2**: `demotic.scoring` (`ScoreFunction` beta2016 + PyTorch autograd, differentiable `Restraint`s, `OpenMMScoreFunction`).
- **Layer 3–4**: `demotic.selectors` (boolean algebra `& | ~ -`), `demotic.movers` (`PackRotamers`, `MutateResidue`, `FastRelax`, `OpenMMRelax`, `DifferentiableOptimize`, `MonteCarlo`, `Align`, `SequenceMover` `>>`).
- **Layer 5**: `demotic.analysis` (`surface`, `interactions`, `interface`, `metrics`, `confidence` [Dunbrack ipSAE v4, pDockQ2, LIS]).
- **Layer 6**: `demotic.ligand` (RosettaGenFF, PLIP, RDKit), `demotic.dynamics` (GPU OpenMM MD + ensemble MM-GBSA), `demotic.design` (`scanning`, `developability`, `symmetry`, `docking`), `demotic.diagnostics` (`DesignDoctor`, `explain_diff`, `DesignRepairer`, `CampaignAnalyzer`).
- **Layer 7**: `demotic.agent` (`AgentWorkspace`, `AgentToolbox`, `DemoticMCPServer`), `demotic.cli`, `demotic.__init__`.

## Recommended Agentic Design Loop (Glass-Box)
1. **Load** structures via `load_pose` (use `prepare_ligands=True` for protein–ligand mmCIF complexes). Keep structures in workspace handles (`pose_id`) rather than pasting PDB text into context.
2. **Diagnose** first with `diagnose_pose` (`DesignDoctor`) to inspect literature-cited gates, **protected anchor residues** (do not mutate!), and exact root-cause defects (`steric_clash`, `frustrated_interface_residue`, `buried_unsat_polar`, `packing_cavity`, `aggregation_hotspot`, `chemical_liability`).
3. **Intervene** via `repair_pose` (closed-loop GPU bottleneck repair), `mutate_pose`, `relax_pose`, or `dock_pose`.
4. **Verify** causality with `explain_diff(before, after)` and compare multiple branches via `campaign_rank` (NSGA-II Pareto frontier + failure-mode bottlenecks).
5. **Connect via MCP**: run `demotic mcp` to expose all 16 tools and provenance ledger resources (`demotic://workspace/poses`, `demotic://workspace/ledger`) over JSON-RPC 2.0 stdio.

## Engineering Rules
- Zero placeholders or mock scores — every metric must be physically computed and validated on experimental crystal structures (`tests/fixtures/`).
- Check `ruff check src tests benchmarks` and `pytest -v` before committing.
- Never silently swallow missing chains, invalid residues, or failed platforms; fail loud with actionable diagnostics.
