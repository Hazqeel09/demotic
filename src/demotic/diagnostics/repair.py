"""Closed-loop physics-guided GPU DesignRepairer.

Uses ``DesignDoctor`` causal attribution to target ONLY bottleneck residues
(frustrated interface residues, sidechain BUNS, steric clashes, exposed SAP
aggregation hotspots, or exposed chemical liabilities — while automatically
protecting top binding anchors), tests all mechanism-matched candidate amino
acids in a single batched GPU scan with matched WT controls, and applies only
verified improving repairs.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.design.scanning import MutationScanResult, _run_batched_mutations
from demotic.diagnostics.diagnosis import DesignDoctor, DiagnosticReport, GeometrySource
from demotic.movers.packing import MutateResidueMover, _resolve_residue_index, _to_aa3
from demotic.movers.relax import FastRelaxMover
from demotic.scoring.score_function import ScoreFunction
from demotic.theorems import (
    TheoremCertificate,
    certify_epistasis,
    tag_certificate_input_epistemics,
)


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
    """Full open-box provenance of a closed-loop ``DesignRepairer`` run with joint verification & rollback."""

    before_diagnosis: DiagnosticReport
    after_diagnosis: DiagnosticReport
    repaired_pose: Pose
    applied_repairs: list[AppliedRepair]
    tested_candidates: list[MutationScanResult]
    relaxed: bool
    joint_verified: bool = True
    rolled_back: bool = False
    rollback_reason: str | None = None
    epistasis_delta: float | None = None
    provenance: ProvenanceStamp | None = None
    goodhart_rollback: bool = False
    verify_score_before: float | None = None
    verify_score_after: float | None = None
    geometry_source: GeometrySource = "raw"
    epistasis_certificate: TheoremCertificate | None = None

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
            "joint_verified": self.joint_verified,
            "rolled_back": self.rolled_back,
            "goodhart_rollback": self.goodhart_rollback,
            "rollback_reason": self.rollback_reason,
            "verify_score_before": (
                None if self.verify_score_before is None else round(self.verify_score_before, 4)
            ),
            "verify_score_after": (
                None if self.verify_score_after is None else round(self.verify_score_after, 4)
            ),
            "geometry_source": self.geometry_source,
            "epistasis_delta": (
                None if self.epistasis_delta is None else round(self.epistasis_delta, 4)
            ),
            "epistasis_certificate": (
                self.epistasis_certificate.to_dict() if self.epistasis_certificate is not None else None
            ),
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
            "provenance": self.provenance.to_dict() if self.provenance else None,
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
        ligand_resname: str | None = None,
        ph: float = 7.4,
        seed: int = 42,
        verify_fn: Callable[[Pose], float] | None = None,
        verify_higher_is_better: bool = True,
        max_verify_drop: float = 0.05,
        geometry_source: GeometrySource = "raw",
        relax_before_repair: bool = False,
    ) -> None:
        if isinstance(max_verify_drop, bool) or not math.isfinite(float(max_verify_drop)) or float(max_verify_drop) < 0.0:
            raise ValueError(f"max_verify_drop must be finite and >= 0 (not bool), got {max_verify_drop!r}.")
        if geometry_source not in ("raw", "relaxed"):
            raise ValueError(f"geometry_source must be 'raw' or 'relaxed', got {geometry_source!r}.")
        self.interface = interface
        self.designable_chains = list(designable_chains) if designable_chains is not None else None
        self.max_sites = max(1, int(max_sites))
        self.max_mutations_to_apply = max(0, int(max_mutations_to_apply))
        self.min_ddg_improvement = float(min_ddg_improvement)
        self.shell_radius = float(shell_radius)
        self.n_replicates = max(1, int(n_replicates))
        self.relax_after = relax_after
        self.scorefxn = scorefxn
        self.ligand_resname = ligand_resname
        self.ph = float(ph)
        self.seed = int(seed)
        self.verify_fn = verify_fn
        self.verify_higher_is_better = bool(verify_higher_is_better)
        self.max_verify_drop = float(max_verify_drop)
        self.geometry_source: GeometrySource = geometry_source
        self.relax_before_repair = bool(relax_before_repair)

    def repair(
        self,
        pose: Pose,
        *,
        verify_fn: Callable[[Pose], float] | None = None,
        verify_higher_is_better: bool | None = None,
        max_verify_drop: float | None = None,
    ) -> RepairReport:
        """Diagnose defects, test targeted candidate mutations on GPU, and apply verified fixes.

        When ``verify_fn`` (e.g., an orthogonal co-fold ``ipSAE`` or independent oracle) is
        supplied, any energy-improving repair that degrades ``verify_fn`` beyond
        ``max_verify_drop`` is automatically rejected and rolled back (anti-Goodhart guard).
        """
        eff_verify = verify_fn if verify_fn is not None else self.verify_fn
        eff_higher = (
            self.verify_higher_is_better
            if verify_higher_is_better is None
            else bool(verify_higher_is_better)
        )
        eff_max_drop = self.max_verify_drop if max_verify_drop is None else float(max_verify_drop)
        if isinstance(max_verify_drop, bool) or not math.isfinite(eff_max_drop) or eff_max_drop < 0.0:
            raise ValueError(f"max_verify_drop must be finite and >= 0 (not bool), got {max_verify_drop!r}.")

        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        eff_geo: GeometrySource = self.geometry_source
        work_pose = pose
        if self.relax_before_repair:
            work_pose = FastRelaxMover(sfxn, num_repeats=1, constrain_ca=True).apply(pose.clone())
            eff_geo = "relaxed"

        doctor = DesignDoctor(
            interface=self.interface,
            designable_chains=self.designable_chains,
            ligand_resname=self.ligand_resname,
            scorefxn=sfxn,
            pack_separated=True,
            n_pack_replicates=self.n_replicates,
            ph=self.ph,
            seed=self.seed,
            geometry_source=eff_geo,
        )
        before = doctor.diagnose(work_pose)
        v_before: float | None = None
        if eff_verify is not None:
            v_before = float(eff_verify(work_pose))
            if not math.isfinite(v_before):
                raise ValueError(f"verify_fn(pose) returned non-finite score {v_before!r}.")

        # Collect mutation targets from prioritized recommendations (strictly protecting anchors,
        # small-molecule ligands, and structural disulfide cysteines!)
        from demotic.analysis.interactions import find_disulfides

        protected = set(before.protected_anchors)
        disulfide_idx: set[int] = set()
        for ds in find_disulfides(work_pose):
            disulfide_idx.add(ds.res_i)
            disulfide_idx.add(ds.res_j)
        lig_mask = work_pose.ligand_mask
        designable_set = set(self.designable_chains) if self.designable_chains is not None else None

        requests: list[tuple[int, str]] = []
        reason_by_site: dict[int, str] = {}
        seen_pairs: set[tuple[int, str]] = set()
        selected_sites: list[int] = []

        if self.max_mutations_to_apply > 0:
            for rec in before.recommendations:
                if rec.action_type != "mutate" or not rec.candidate_aas:
                    continue
                for lbl in rec.target_residues:
                    if lbl in protected:
                        continue
                    if designable_set is not None and lbl.split(":", 1)[0] not in designable_set:
                        continue
                    try:
                        r_idx = _resolve_residue_index(work_pose, lbl)
                    except KeyError:
                        continue
                    if lig_mask[r_idx] or r_idx in disulfide_idx or not work_pose.residues[r_idx].is_polymer:
                        continue
                    if r_idx not in selected_sites:
                        if len(selected_sites) >= self.max_sites:
                            continue
                        selected_sites.append(r_idx)
                        reason_by_site[r_idx] = rec.reason
                    wt_aa = work_pose.residues[r_idx].aa1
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
                work_pose,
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

        def _apply_subset(
            subset: Sequence[MutationScanResult],
        ) -> tuple[Pose, list[AppliedRepair], bool, DiagnosticReport, Pose]:
            cur = work_pose.clone()
            app: list[AppliedRepair] = []
            for idx, cand in enumerate(subset):
                cur = MutateResidueMover(
                    cand.residue_index,
                    cand.mut_aa,
                    repack_radius=self.shell_radius,
                    scorefxn=sfxn,
                    seed=self.seed + 53 * idx,
                ).apply(cur)
                app.append(
                    AppliedRepair(
                        pdb_label=cand.pdb_label,
                        wt_aa=cand.wt_aa,
                        mut_aa=cand.mut_aa,
                        ddg_mean=cand.ddg_mean,
                        ddg_ci95=cand.ddg_ci95,
                        reason=reason_by_site.get(cand.residue_index, "Targeted defect repair"),
                    )
                )
            pre_relax_pose = cur.clone()
            did_rel = False
            if self.relax_after or (not app and before.clash_report.clashscore > 10.0):
                cur = FastRelaxMover(sfxn, num_repeats=1, constrain_ca=True).apply(cur)
                did_rel = True
            aft_geo: GeometrySource = "relaxed" if did_rel else eff_geo
            aft = before if (not app and not did_rel) else doctor.diagnose(cur, geometry_source=aft_geo)
            return cur, app, did_rel, aft, pre_relax_pose

        def _check_acceptable(
            cand_pose: Pose, aft: DiagnosticReport
        ) -> tuple[bool, str | None, bool, float | None]:
            if aft.n_fail > before.n_fail:
                return (
                    False,
                    f"Combined repair increased failed gates ({before.n_fail} -> {aft.n_fail}).",
                    False,
                    None,
                )
            d_tot = aft.score_breakdown.total - before.score_breakdown.total
            if before.interface_report is not None and aft.interface_report is not None:
                d_dg = aft.interface_report.dG_separated - before.interface_report.dG_separated
                if d_dg > 0.50:
                    return (
                        False,
                        f"Combined repair degraded interface dG_separated by {d_dg:+.2f} REU (> +0.50 REU).",
                        False,
                        None,
                    )
                if d_tot > 15.0:
                    return (
                        False,
                        f"Combined repair severely destabilized monomer/complex total energy by {d_tot:+.2f} REU (> +15.0 REU).",
                        False,
                        None,
                    )
            else:
                liab_improved = (
                    aft.developability_report.n_exposed_high_risk_liabilities
                    < before.developability_report.n_exposed_high_risk_liabilities
                )
                max_dtot = 5.0 if liab_improved else 0.50
                if d_tot > max_dtot:
                    return (
                        False,
                        f"Combined repair degraded total energy by {d_tot:+.2f} REU (> +{max_dtot:.2f} REU).",
                        False,
                        None,
                    )
            v_after_cand: float | None = None
            if eff_verify is not None and v_before is not None:
                v_after_cand = float(eff_verify(cand_pose))
                if not math.isfinite(v_after_cand):
                    return (
                        False,
                        f"Anti-Goodhart verifier returned non-finite score {v_after_cand!r}.",
                        True,
                        v_after_cand,
                    )
                drop = (v_before - v_after_cand) if eff_higher else (v_after_cand - v_before)
                if drop > eff_max_drop:
                    return (
                        False,
                        (
                            f"Anti-Goodhart rollback: orthogonal verify_fn regressed "
                            f"({v_before:.4f} -> {v_after_cand:.4f}, degradation={drop:.4f} > "
                            f"max_verify_drop={eff_max_drop:.4f}) despite energy improvement."
                        ),
                        True,
                        v_after_cand,
                    )
            return True, None, False, v_after_cand

        current, applied, did_relax, after, pre_relax_pose = _apply_subset(chosen)
        if applied or did_relax:
            ok, fail_reason, goodhart_hit, v_after = _check_acceptable(current, after)
        else:
            ok, fail_reason, goodhart_hit, v_after = True, None, False, v_before

        rolled_back = False
        goodhart_rollback = False
        rollback_reason: str | None = None
        joint_verified = bool(ok)
        if not ok:
            goodhart_rollback = bool(goodhart_hit)
            recovered = False
            any_single_goodhart = False
            if len(chosen) > 1:
                for single in chosen:
                    cand_pose, cand_app, cand_rel, cand_after, cand_pre = _apply_subset([single])
                    s_ok, _s_reason, s_gh, s_v = _check_acceptable(cand_pose, cand_after)
                    if s_gh:
                        any_single_goodhart = True
                    if s_ok:
                        current, applied, did_relax, after, pre_relax_pose = (
                            cand_pose,
                            cand_app,
                            cand_rel,
                            cand_after,
                            cand_pre,
                        )
                        v_after = s_v
                        rolled_back = True
                        joint_verified = True
                        rollback_reason = (
                            f"Joint combination rejected ({fail_reason}); backtracked to verified "
                            f"single repair {single.pdb_label} {single.wt_aa}->{single.mut_aa}."
                        )
                        recovered = True
                        break
            if not recovered:
                current = work_pose.clone()
                pre_relax_pose = current
                applied = []
                did_relax = bool(self.relax_before_repair)
                after = before
                v_after = v_before
                rolled_back = True
                goodhart_rollback = bool(goodhart_hit or any_single_goodhart)
                joint_verified = False
                base_desc = "pre-relaxed baseline pose" if self.relax_before_repair else "original pose"
                rollback_reason = f"Rolled back mutations to {base_desc}: {fail_reason}"

        # Compute apples-to-apples epistasis_delta strictly AFTER rollback and on the SAME pre-relax
        # scoring protocol used for single-point scans (so unbound repacking/FastRelax never pollute it!).
        epistasis_delta: float | None = None
        epistasis_cert: TheoremCertificate | None = None
        if len(applied) >= 2:
            additive_sum = sum(r.ddg_mean for r in applied)
            if self.interface is not None:
                from demotic.core.utils import parse_interface_spec

                pa, pb = parse_interface_spec(work_pose, self.interface)
                set_a, set_b = set(pa), set(pb)
                res_a = [r.index for r in work_pose.residues if r.chain_id in set_a]
                res_b = [r.index for r in work_pose.residues if r.chain_id in set_b]
                # Same rigid cross-interface binding energy metric as _run_batched_mutations(mode='binding')
                score_ic = getattr(sfxn, "score_interface_cross", None)
                e_before = (
                    float(score_ic(work_pose, res_a, res_b))
                    if callable(score_ic)
                    else float(
                        before.interface_report.dG_cross
                        if before.interface_report is not None
                        else before.score_breakdown.total
                    )
                )
                pre_diag = doctor.diagnose(pre_relax_pose) if did_relax else after
                e_after = float(
                    pre_diag.interface_report.dG_cross if pre_diag.interface_report is not None else pre_diag.score_breakdown.total
                )
                joint_delta = e_after - e_before
            else:
                joint_delta = float(sfxn.score(pre_relax_pose) - sfxn.score(work_pose))
            epistasis_delta = float(joint_delta - additive_sum)
            if len(applied) == 2 and math.isfinite(epistasis_delta):
                # 2-locus Walsh-Hadamard epistasis certificate on fitness = -ddG (higher is better)
                f00 = 0.0
                f10 = round(-float(applied[0].ddg_mean), 4)
                f01 = round(-float(applied[1].ddg_mean), 4)
                f11 = round(-float(joint_delta), 4)
                epistasis_cert = tag_certificate_input_epistemics(
                    certify_epistasis([f00, f10, f01, f11]),
                    input_fidelity="approximate",
                    reason="Computed from Rosetta beta2016 single/double REU deltas (uncalibrated computational energies, not wet-lab ddG).",
                )

        final_geo: GeometrySource = "relaxed" if did_relax else eff_geo
        prov = capture_provenance(
            input_sha256=hash_pose(pose),
            parameters={
                "interface": str(self.interface) if self.interface else None,
                "max_sites": self.max_sites,
                "max_mutations_to_apply": self.max_mutations_to_apply,
                "rolled_back": rolled_back,
                "goodhart_rollback": goodhart_rollback,
                "joint_verified": joint_verified,
                "geometry_source": final_geo,
            },
        )
        return RepairReport(
            before_diagnosis=before,
            after_diagnosis=after,
            repaired_pose=current,
            applied_repairs=applied,
            tested_candidates=tested,
            relaxed=did_relax,
            joint_verified=joint_verified,
            rolled_back=rolled_back,
            rollback_reason=rollback_reason,
            epistasis_delta=epistasis_delta,
            provenance=prov,
            goodhart_rollback=goodhart_rollback,
            verify_score_before=v_before,
            verify_score_after=v_after,
            geometry_source=final_geo,
            epistasis_certificate=epistasis_cert,
        )
