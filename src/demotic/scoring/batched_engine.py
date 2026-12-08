"""Heterogeneous GPU PoseStack batching, native ConstraintSet compilation & CUDA-graph engine (MS-27).

Replaces sequential single-structure scoring loops (e.g., Chaperone's per-file
``run_tmol.py``) with genuine heterogeneous ``tmol.PoseStackBuilder.from_poses``
batching across mixed-length structures, native GPU ``ConstraintSet`` compilation,
``CapturedScoringGraph`` forward+backward replay, published CUDA noise-floor
indistinguishability checks, and optional bit-exact CPU canonical verification of
top-ranked finalists.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from tmol.pose._pose_stack import PoseStack
from tmol.pose._pose_stack_builder import PoseStackBuilder
from tmol.score._score_types import ScoreType
from tmol.score.common._cuda_graph import CapturedScoringGraph
from tmol.score.constraint._utility import (
    constrain_all_ca,
    constrain_closest_interchain_ca_pair,
)

from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose, pinned_single_thread_cpu
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.core.utils import parse_interface_spec
from demotic.scoring.determinism import (
    cpu_batch_noise_floor_reu,
    cuda_interface_noise_floor_reu,
    cuda_score_noise_floor_reu,
)
from demotic.scoring.score_function import ScoreFunction


@dataclass(frozen=True)
class NativeConstraintSpec:
    """Declarative specification compiled into a native GPU ``tmol.ConstraintSet``."""

    kind: Literal["ca_harmonic", "interchain_ca_anchor"] = "ca_harmonic"
    sd_A: float = 0.5
    weight: float = 1.0
    chain_a: str | None = None
    chain_b: str | None = None


@dataclass(frozen=True)
class BatchedScoreEntry:
    """Per-pose score, noise floor, ranking, and optional bit-exact CPU verification."""

    name: str
    index: int
    n_atoms: int
    n_residues: int
    energy_reu: float
    noise_floor_reu: float
    rank: int
    cpu_verified_energy_reu: float | None = None
    cpu_vs_batch_delta_reu: float | None = None


@dataclass(frozen=True)
class BatchedPhysicsReport(DemoticReport):
    """Report for heterogeneous batched ``tmol 1.0`` scoring or rigid interface ``dG_separated``."""

    mode: Literal["total_energy", "rigid_interface_ddg"]
    device: str
    n_poses: int
    heterogeneous_lengths: bool
    constraints_applied: bool
    n_cpu_verified_top_k: int
    entries: tuple[BatchedScoreEntry, ...]
    noise_ambiguous_adjacent_pairs: tuple[tuple[str, str], ...]
    provenance: ProvenanceStamp | None = None
    summary: str = ""


@dataclass(frozen=True)
class CapturedGraphVerification:
    """Verification report for a CUDA-graph-captured differentiable scoring module."""

    pose_name: str
    device: str
    energy_eager_reu: float
    energy_graph_reu: float
    energy_abs_diff_reu: float
    grad_cosine_similarity: float
    within_cuda_noise_floor: bool
    cuda_noise_floor_reu: float


def _compile_native_constraints(
    ps: PoseStack,
    specs: Sequence[NativeConstraintSpec],
) -> tuple[PoseStack, float]:
    """Compile declarative ``NativeConstraintSpec`` entries into one batched ``ConstraintSet``."""
    cur_ps = ps
    max_weight = 0.0
    for sp in specs:
        if isinstance(sp.sd_A, bool) or not math.isfinite(float(sp.sd_A)) or float(sp.sd_A) <= 0.0:
            raise ValueError(f"Constraint sd_A must be finite and > 0, got {sp.sd_A!r}.")
        if (
            isinstance(sp.weight, bool)
            or not math.isfinite(float(sp.weight))
            or float(sp.weight) <= 0.0
        ):
            raise ValueError(f"Constraint weight must be finite and > 0, got {sp.weight!r}.")
        if sp.kind == "ca_harmonic":
            cur_ps = constrain_all_ca(cur_ps)
            sd_scale = (0.5 / float(sp.sd_A)) ** 2
            max_weight = max(max_weight, float(sp.weight) * sd_scale)
        elif sp.kind == "interchain_ca_anchor":
            if not sp.chain_a or not sp.chain_b:
                raise ValueError(
                    "interchain_ca_anchor constraint requires non-empty chain_a and chain_b."
                )
            cur_ps = constrain_closest_interchain_ca_pair(
                cur_ps, sp.chain_a, sp.chain_b, std_dev=float(sp.sd_A)
            )
            max_weight = max(max_weight, float(sp.weight))
        else:
            raise ValueError(f"Unsupported NativeConstraintSpec.kind={sp.kind!r}.")

    return cur_ps, max_weight


def _adjacent_noise_ambiguities(
    ranked_entries: list[BatchedScoreEntry],
) -> tuple[tuple[str, str], ...]:
    pairs: list[tuple[str, str]] = []
    for i in range(len(ranked_entries) - 1):
        a = ranked_entries[i]
        b = ranked_entries[i + 1]
        bound = a.noise_floor_reu + b.noise_floor_reu
        if bound > 0.0 and abs(b.energy_reu - a.energy_reu) <= bound:
            pairs.append((a.name, b.name))
    return tuple(pairs)


class BatchedPhysicsEngine:
    """Heterogeneous GPU/CPU ``tmol 1.0`` batched scoring, constraints, and CUDA-graph engine."""

    def __init__(self, scorefxn: ScoreFunction | None = None) -> None:
        self.scorefxn = scorefxn

    def _validate_poses(self, poses: Sequence[Pose]) -> tuple[list[Pose], torch.device]:
        pose_list = list(poses)
        if not pose_list:
            raise ValueError("BatchedPhysicsEngine requires at least one Pose.")
        dev = pose_list[0].device
        for p in pose_list[1:]:
            if p.device != dev:
                raise ValueError(
                    f"All poses in a batched call must share one device; got {dev} and {p.device}."
                )
        return pose_list, dev

    def batch_score(
        self,
        poses: Sequence[Pose],
        *,
        constraints: Sequence[NativeConstraintSpec] | None = None,
        verify_top_k_on_cpu: int = 0,
    ) -> BatchedPhysicsReport:
        """Score heterogeneous ``poses`` in one batched ``PoseStack`` pass with noise-floor auditing."""
        if isinstance(verify_top_k_on_cpu, bool) or verify_top_k_on_cpu < 0:
            raise ValueError(
                f"verify_top_k_on_cpu must be a non-negative integer, got {verify_top_k_on_cpu!r}."
            )
        pose_list, dev = self._validate_poses(poses)
        base_sfxn = self.scorefxn or ScoreFunction.beta2016(
            device=dev, param_db=pose_list[0].param_db
        )

        ps_batch = PoseStackBuilder.from_poses([p.pose_stack for p in pose_list], device=dev)
        active_sfxn = base_sfxn
        cst_applied = False
        if constraints:
            ps_batch, cst_w = _compile_native_constraints(ps_batch, constraints)
            if cst_w > 0.0:
                active_sfxn = base_sfxn.clone()
                active_sfxn.set_weight(ScoreType.constraint, cst_w)
                cst_applied = True

        tmol_sfxn = active_sfxn._sfxn_for(pose_list[0])
        wpsm = tmol_sfxn.render_whole_pose_scoring_module(ps_batch)
        with torch.no_grad():
            energies = wpsm(ps_batch.coords).detach().cpu().numpy().astype(np.float64).tolist()

        n_threads = int(torch.get_num_threads())
        n_poses = len(pose_list)
        raw_rows = [
            (
                i,
                pose_list[i].name or f"pose_{i}",
                pose_list[i].n_atoms,
                pose_list[i].n_residues,
                float(energies[i]),
                (
                    cpu_batch_noise_floor_reu(
                        pose_list[i].n_atoms, n_poses=n_poses, n_threads=n_threads
                    )
                    if dev.type == "cpu"
                    else cuda_score_noise_floor_reu(pose_list[i].n_atoms, device=str(dev))
                ),
            )
            for i in range(n_poses)
        ]
        order = sorted(range(len(raw_rows)), key=lambda idx: (raw_rows[idx][4], idx))

        # Optional canonical CPU verification of top-K finalists (lowest energy first).
        # Pin single-threaded CPU for CUDA or multi-pose batches so cpu_verified_energy_reu
        # is canonical across host thread counts while remaining within noise_floor_reu.
        cpu_verified: dict[int, tuple[float, float]] = {}
        n_verify = min(int(verify_top_k_on_cpu), len(order))
        if n_verify > 0:
            pin_ctx = (
                pinned_single_thread_cpu()
                if (dev.type != "cpu" or n_poses > 1)
                else contextlib.nullcontext()
            )
            with pin_ctx:
                cpu_sfxn = ScoreFunction.beta2016(device="cpu")
                for pos in order[:n_verify]:
                    p_cpu = pose_list[pos].to("cpu") if dev.type != "cpu" else pose_list[pos]
                    if constraints:
                        ps_cpu_c, cst_w = _compile_native_constraints(p_cpu.pose_stack, constraints)
                        c_sf = cpu_sfxn.clone()
                        c_sf.set_weight(ScoreType.constraint, cst_w)
                        wm_c = c_sf._sfxn_for(p_cpu).render_whole_pose_scoring_module(ps_cpu_c)
                        with torch.no_grad():
                            e_cpu = float(wm_c(ps_cpu_c.coords)[0].item())
                    else:
                        e_cpu = float(cpu_sfxn.score(p_cpu))
                    cpu_verified[pos] = (e_cpu, abs(e_cpu - raw_rows[pos][4]))

        entries: list[BatchedScoreEntry] = []
        for rank_1, pos in enumerate(order, start=1):
            idx, pname, nat, nres, e_val, fl = raw_rows[pos]
            cv = cpu_verified.get(pos)
            entries.append(
                BatchedScoreEntry(
                    name=pname,
                    index=idx,
                    n_atoms=nat,
                    n_residues=nres,
                    energy_reu=e_val,
                    noise_floor_reu=fl,
                    rank=rank_1,
                    cpu_verified_energy_reu=cv[0] if cv is not None else None,
                    cpu_vs_batch_delta_reu=cv[1] if cv is not None else None,
                )
            )

        ambiguous = _adjacent_noise_ambiguities(entries)
        hetero = len({p.n_residues for p in pose_list}) > 1
        prov = capture_provenance(
            poses=pose_list,
            parameters={
                "mode": "total_energy",
                "n_poses": len(pose_list),
                "constraints_applied": cst_applied,
                "verify_top_k_on_cpu": n_verify,
            },
        )
        best = entries[0]
        summary = (
            f"BatchedPhysicsEngine ({dev}, N={len(pose_list)}, heterogeneous={hetero}, "
            f"constraints={cst_applied}): best=`{best.name}` ({best.energy_reu:.2f} REU), "
            f"cpu_verified={n_verify}, noise_ambiguous_pairs={len(ambiguous)}."
        )
        return BatchedPhysicsReport(
            mode="total_energy",
            device=str(dev),
            n_poses=len(pose_list),
            heterogeneous_lengths=hetero,
            constraints_applied=cst_applied,
            n_cpu_verified_top_k=n_verify,
            entries=tuple(entries),
            noise_ambiguous_adjacent_pairs=ambiguous,
            provenance=prov,
            summary=summary,
        )

    def batch_interface_ddg(
        self,
        poses: Sequence[Pose],
        interface: str | tuple[Sequence[str], Sequence[str]],
        *,
        verify_top_k_on_cpu: int = 0,
    ) -> BatchedPhysicsReport:
        """Compute batched rigid ``dG_separated = E(AB) - E(A) - E(B)`` in 3 batched kernel launches."""
        if isinstance(verify_top_k_on_cpu, bool) or verify_top_k_on_cpu < 0:
            raise ValueError(
                f"verify_top_k_on_cpu must be a non-negative integer, got {verify_top_k_on_cpu!r}."
            )
        pose_list, dev = self._validate_poses(poses)
        base_sfxn = self.scorefxn or ScoreFunction.beta2016(
            device=dev, param_db=pose_list[0].param_db
        )

        works: list[Pose] = []
        mon_a: list[Pose] = []
        mon_b: list[Pose] = []
        for p in pose_list:
            pa, pb = parse_interface_spec(p, interface)
            active = list(pa) + list(pb)
            w = p.extract_chains(active, no_opt_h=True) if set(p.chains) != set(active) else p
            works.append(w)
            mon_a.append(w.extract_chains(pa, no_opt_h=True))
            mon_b.append(w.extract_chains(pb, no_opt_h=True))

        def _score_stack(stack_poses: list[Pose]) -> list[float]:
            ps = PoseStackBuilder.from_poses([sp.pose_stack for sp in stack_poses], device=dev)
            wm = base_sfxn._sfxn_for(stack_poses[0]).render_whole_pose_scoring_module(ps)
            with torch.no_grad():
                return [float(x) for x in wm(ps.coords).detach().cpu().numpy().tolist()]

        e_ab = _score_stack(works)
        e_a = _score_stack(mon_a)
        e_b = _score_stack(mon_b)

        n_threads = int(torch.get_num_threads())
        n_poses = len(pose_list)
        raw_rows = [
            (
                i,
                pose_list[i].name or f"pose_{i}",
                works[i].n_atoms,
                works[i].n_residues,
                e_ab[i] - (e_a[i] + e_b[i]),
                (
                    cpu_batch_noise_floor_reu(
                        works[i].n_atoms, n_poses=n_poses, n_threads=n_threads
                    )
                    + cpu_batch_noise_floor_reu(
                        mon_a[i].n_atoms, n_poses=n_poses, n_threads=n_threads
                    )
                    + cpu_batch_noise_floor_reu(
                        mon_b[i].n_atoms, n_poses=n_poses, n_threads=n_threads
                    )
                    if dev.type == "cpu"
                    else cuda_interface_noise_floor_reu(
                        works[i].n_atoms, mon_a[i].n_atoms, mon_b[i].n_atoms, device=str(dev)
                    )
                ),
            )
            for i in range(n_poses)
        ]
        order = sorted(range(len(raw_rows)), key=lambda idx: (raw_rows[idx][4], idx))

        cpu_verified: dict[int, tuple[float, float]] = {}
        n_verify = min(int(verify_top_k_on_cpu), len(order))
        if n_verify > 0:
            pin_ctx = (
                pinned_single_thread_cpu()
                if (dev.type != "cpu" or n_poses > 1)
                else contextlib.nullcontext()
            )
            with pin_ctx:
                cpu_sf = ScoreFunction.beta2016(device="cpu")
                for pos in order[:n_verify]:
                    w_c = works[pos].to("cpu") if dev.type != "cpu" else works[pos]
                    a_c = mon_a[pos].to("cpu") if dev.type != "cpu" else mon_a[pos]
                    b_c = mon_b[pos].to("cpu") if dev.type != "cpu" else mon_b[pos]
                    dg_cpu = float(cpu_sf.score(w_c) - (cpu_sf.score(a_c) + cpu_sf.score(b_c)))
                    cpu_verified[pos] = (dg_cpu, abs(dg_cpu - raw_rows[pos][4]))

        entries: list[BatchedScoreEntry] = []
        for rank_1, pos in enumerate(order, start=1):
            idx, pname, nat, nres, dg_val, fl = raw_rows[pos]
            cv = cpu_verified.get(pos)
            entries.append(
                BatchedScoreEntry(
                    name=pname,
                    index=idx,
                    n_atoms=nat,
                    n_residues=nres,
                    energy_reu=dg_val,
                    noise_floor_reu=fl,
                    rank=rank_1,
                    cpu_verified_energy_reu=cv[0] if cv is not None else None,
                    cpu_vs_batch_delta_reu=cv[1] if cv is not None else None,
                )
            )

        ambiguous = _adjacent_noise_ambiguities(entries)
        hetero = len({w.n_residues for w in works}) > 1
        prov = capture_provenance(
            poses=pose_list,
            parameters={
                "mode": "rigid_interface_ddg",
                "interface": str(interface),
                "n_poses": len(pose_list),
                "verify_top_k_on_cpu": n_verify,
            },
        )
        best = entries[0]
        summary = (
            f"BatchedInterfaceDDG ({dev}, N={len(pose_list)}, iface={interface}): "
            f"best=`{best.name}` (dG={best.energy_reu:.2f} REU), "
            f"cpu_verified={n_verify}, noise_ambiguous_pairs={len(ambiguous)}."
        )
        return BatchedPhysicsReport(
            mode="rigid_interface_ddg",
            device=str(dev),
            n_poses=len(pose_list),
            heterogeneous_lengths=hetero,
            constraints_applied=False,
            n_cpu_verified_top_k=n_verify,
            entries=tuple(entries),
            noise_ambiguous_adjacent_pairs=ambiguous,
            provenance=prov,
            summary=summary,
        )

    def capture_cuda_graph_scorer(
        self,
        pose: Pose,
    ) -> tuple[CapturedScoringGraph, CapturedGraphVerification]:
        """Capture and verify a CUDA-graph forward+backward ``DifferentiableEnergyModule``."""
        if pose.device.type != "cuda":
            raise RuntimeError(
                f"capture_cuda_graph_scorer requires a CUDA Pose, got device={pose.device}."
            )
        sfxn = self.scorefxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        mod = sfxn.differentiable_module(pose)

        c_eager = pose.coords_batched.detach().clone().requires_grad_(True)
        e_eager_t = mod(c_eager).sum()
        g_eager = torch.autograd.grad(e_eager_t, c_eager)[0].detach().clone()
        e_eager = float(e_eager_t.detach().item())

        c_example = pose.coords_batched.detach().clone().requires_grad_(True)
        captured = CapturedScoringGraph(mod, c_example)

        c_graph = pose.coords_batched.detach().clone().requires_grad_(True)
        e_graph_t = captured(c_graph).sum()
        g_graph = torch.autograd.grad(e_graph_t, c_graph)[0].detach().clone()
        e_graph = float(e_graph_t.detach().item())

        cos = float(
            torch.nn.functional.cosine_similarity(
                g_eager.reshape(-1), g_graph.reshape(-1), dim=0
            ).item()
        )
        diff = abs(e_eager - e_graph)
        floor = sfxn.noise_floor_reu(pose)
        ver = CapturedGraphVerification(
            pose_name=pose.name,
            device=str(pose.device),
            energy_eager_reu=e_eager,
            energy_graph_reu=e_graph,
            energy_abs_diff_reu=diff,
            grad_cosine_similarity=cos,
            within_cuda_noise_floor=diff <= floor,
            cuda_noise_floor_reu=floor,
        )
        return captured, ver


def batch_score_poses(
    poses: Sequence[Pose],
    *,
    scorefxn: ScoreFunction | None = None,
    constraints: Sequence[NativeConstraintSpec] | None = None,
    verify_top_k_on_cpu: int = 0,
) -> BatchedPhysicsReport:
    """Convenience entry point for ``BatchedPhysicsEngine.batch_score``."""
    return BatchedPhysicsEngine(scorefxn=scorefxn).batch_score(
        poses, constraints=constraints, verify_top_k_on_cpu=verify_top_k_on_cpu
    )


def batch_interface_ddg(
    poses: Sequence[Pose],
    interface: str | tuple[Sequence[str], Sequence[str]],
    *,
    scorefxn: ScoreFunction | None = None,
    verify_top_k_on_cpu: int = 0,
) -> BatchedPhysicsReport:
    """Convenience entry point for ``BatchedPhysicsEngine.batch_interface_ddg``."""
    return BatchedPhysicsEngine(scorefxn=scorefxn).batch_interface_ddg(
        poses, interface=interface, verify_top_k_on_cpu=verify_top_k_on_cpu
    )


__all__ = [
    "BatchedPhysicsEngine",
    "BatchedPhysicsReport",
    "BatchedScoreEntry",
    "CapturedGraphVerification",
    "NativeConstraintSpec",
    "batch_interface_ddg",
    "batch_score_poses",
]
