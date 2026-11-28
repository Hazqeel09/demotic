"""Closed-loop physics-guided GPU DesignRepairer.

Uses ``DesignDoctor`` causal attribution to target ONLY bottleneck residues
(frustrated interface residues, sidechain BUNS, steric clashes, exposed SAP
aggregation hotspots, or exposed chemical liabilities — while automatically
protecting top binding anchors), tests all mechanism-matched candidate amino
acids in a single batched GPU scan with matched WT controls, and applies only
verified improving repairs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from demotic.core.pose import Pose
from demotic.design.scanning import MutationScanResult, _run_batched_mutations
from demotic.diagnostics.diagnosis import DesignDoctor, DiagnosticReport
from demotic.movers.packing import MutateResidueMover, _resolve_residue_index, _to_aa3
from demotic.movers.relax import FastRelaxMover
from demotic.scoring.score_function import ScoreFunction


@dataclass(frozen=True, slots=True)
class AppliedRepair:
    """Single verified mutation applied during closed-loop repair."""

    pdb_label: str
    wt_aa: str
    mut_aa: str
    ddg_mean: float
    ddg_ci95: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return {
            "pdb_label": self.pdb_label,
            "mutation": f"{self.wt_aa}->{self.mut_aa}",
            "ddg_mean": round(self.ddg_mean, 3),
            "ddg_ci95": round(self.ddg_ci95, 3),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class RepairReport:
    """Full open-box provenance of a closed-loop ``DesignRepairer`` run."""

    before_diagnosis: DiagnosticReport
    after_diagnosis: DiagnosticReport
    repaired_pose: Pose
    applied_repairs: list[AppliedRepair]
    tested_candidates: list[MutationScanResult]
    relaxed: bool

    @property
    def delta_total_score(self) -> float:
        return self.after_diagnosis.score_breakdown.total - self.before_diagnosis.score_breakdown.total

    @property
    def delta_dG_separated(self) -> float | None:
        if (
            self.before_diagnosis.interface_report is None
            or self.after_diagnosis.interface_report is None
        ):
            return None
        return (
            self.after_diagnosis.interface_report.dG_separated
            - self.before_diagnosis.interface_report.dG_separated
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "n_candidates_tested": len(self.tested_candidates),
            "applied_repairs": [r.to_dict() for r in self.applied_repairs],
            "relaxed": self.relaxed,
            "delta_total_score": round(self.delta_total_score, 3),
            "delta_dG_separated": (
                round(self.delta_dG_separated, 3) if self.delta_dG_separated is not None else None
            ),
            "gates_before": {
                "pass": self.before_diagnosis.n_pass,
                "warn": self.before_diagnosis.n_warn,
                "fail": self.before_diagnosis.n_fail,
            },
            "gates_after": {
                "pass": self.after_diagnosis.n_pass,
                "warn": self.after_diagnosis.n_warn,
                "fail": self.after_diagnosis.n_fail,
            },
        }


class DesignRepairer:
    """Physics-guided automated design repair loop backed by ``DesignDoctor`` + batched GPU scanning."""

    def __init__(
        self,
        *,
        interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
        designable_chains: Sequence[str] | None = None,
        max_sites: int = 4,
        max_mutations_to_apply: int = 2,
        min_ddg_improvement: float = -0.25,
        shell_radius: float = 6.0,
        n_replicates: int = 2,
        relax_after: bool = False,
        scorefxn: ScoreFunction | None = None,
        seed: int = 42,
    ) -> None:
        self.interface = interface
        self.designable_chains = list(designable_chains) if designable_chains is not None else None
        self.max_sites = max(1, int(max_sites))
        self.max_mutations_to_apply = max(0, int(max_mutations_to_apply))
        self.min_ddg_improvement = float(min_ddg_improvement)
        self.shell_radius = float(shell_radius)
        self.n_replicates = max(1, int(n_replicates))
        self.relax_after = relax_after
        self.scorefxn = scorefxn
        self.seed = int(seed)

    def repair(self, pose: Pose) -> RepairReport:
        """Diagnose defects, test targeted candidate mutations on GPU, and apply verified fixes."""
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        doctor = DesignDoctor(
            interface=self.interface,
            designable_chains=self.designable_chains,
            scorefxn=sfxn,
            pack_separated=True,
            n_pack_replicates=self.n_replicates,
            seed=self.seed,
        )
        before = doctor.diagnose(pose)

        # Collect mutation targets from prioritized recommendations (strictly avoiding protected anchors)
        protected = set(before.protected_anchors)
        designable_set = set(self.designable_chains) if self.designable_chains is not None else None

        requests: list[tuple[int, str]] = []
        reason_by_site: dict[int, str] = {}
        seen_pairs: set[tuple[int, str]] = set()
        selected_sites: list[int] = []

        for rec in before.recommendations:
            if rec.action_type != "mutate" or not rec.candidate_aas:
                continue
            for lbl in rec.target_residues:
                if lbl in protected:
                    continue
                if designable_set is not None and lbl.split(":", 1)[0] not in designable_set:
                    continue
                try:
                    r_idx = _resolve_residue_index(pose, lbl)
                except KeyError:
                    continue
                if r_idx not in selected_sites:
                    if len(selected_sites) >= self.max_sites:
                        continue
                    selected_sites.append(r_idx)
                    reason_by_site[r_idx] = rec.reason
                wt_aa = pose.residues[r_idx].aa1
                for aa in rec.candidate_aas:
                    if aa == wt_aa:
                        continue
                    aa3 = _to_aa3(aa)
                    if (r_idx, aa3) not in seen_pairs:
                        seen_pairs.add((r_idx, aa3))
                        requests.append((r_idx, aa3))

        # Evaluate ALL candidate single-point fixes in ONE batched GPU scan with WT controls!
        scan_mode = "binding" if self.interface is not None else "stability"
        tested: list[MutationScanResult] = []
        if requests:
            tested = _run_batched_mutations(
                pose,
                requests,
                mode=scan_mode,
                interface=self.interface,
                scorefxn=sfxn,
                shell_radius=self.shell_radius,
                n_replicates=self.n_replicates,
                seed=self.seed,
            )
            tested.sort(key=lambda r: r.ddg_mean)

        # Pick best verified improving mutation per distinct site (up to max_mutations_to_apply)
        best_per_site: dict[int, MutationScanResult] = {}
        for cand in tested:
            if cand.ddg_mean <= self.min_ddg_improvement and cand.residue_index not in best_per_site:
                best_per_site[cand.residue_index] = cand

        chosen = sorted(best_per_site.values(), key=lambda r: r.ddg_mean)[
            : self.max_mutations_to_apply
        ]

        current = pose.clone()
        applied: list[AppliedRepair] = []
        for idx, cand in enumerate(chosen):
            current = MutateResidueMover(
                cand.residue_index,
                cand.mut_aa,
                repack_radius=self.shell_radius,
                scorefxn=sfxn,
                seed=self.seed + 53 * idx,
            ).apply(current)
            applied.append(
                AppliedRepair(
                    pdb_label=cand.pdb_label,
                    wt_aa=cand.wt_aa,
                    mut_aa=cand.mut_aa,
                    ddg_mean=cand.ddg_mean,
                    ddg_ci95=cand.ddg_ci95,
                    reason=reason_by_site.get(cand.residue_index, "Targeted defect repair"),
                )
            )

        did_relax = False
        if self.relax_after or (not applied and before.clash_report.clashscore > 10.0):
            current = FastRelaxMover(sfxn, num_repeats=1, constrain_ca=True).apply(current)
            did_relax = True

        after = doctor.diagnose(current)
        return RepairReport(
            before_diagnosis=before,
            after_diagnosis=after,
            repaired_pose=current,
            applied_repairs=applied,
            tested_candidates=tested,
            relaxed=did_relax,
        )
