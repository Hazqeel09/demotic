"""Differentiable internal-coordinate kinematic trees & CUDA-graph optimization (MS-21).

Unlocks ``tmol 1.0``'s full internal-coordinate kinematics engine (``FoldForest``,
``MoveMap``, ``run_kin_min`` with optional ``CapturedScoringGraph`` CUDA replay and
``float64`` kinematic precision) coupled with Demotic's Lean-4 ``BackboneKin.lean``
bond-length conservation certificate, explicit lever-arm displacement auditing, and
published CUDA ``beta2016`` noise-floor reporting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import attrs
import numpy as np
import tmol
import torch
from tmol.kinematics._fold_forest import EdgeType, FoldForest
from tmol.kinematics._move_map import MoveMap
from tmol.score._score_types import ScoreType
from tmol.score.constraint._utility import constrain_all_ca

from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.movers.base import Mover
from demotic.scoring.score_function import ScoreFunction
from demotic.selectors.selectors import ResidueSelector
from demotic.theorems import TheoremCertificate, certify_backbone_kinematics


@dataclass(frozen=True)
class FoldForestEdgeInfo:
    """One directed kinematic edge inside a ``tmol.FoldForest``."""

    edge_type: str
    start_residue_idx: int
    end_residue_idx: int
    jump_index: int


@dataclass(frozen=True)
class FoldForestTopologyReport(DemoticReport):
    """Structural summary of a pose's internal-coordinate ``FoldForest``."""

    pose_name: str
    n_residues: int
    n_chains: int
    n_edges: int
    n_polymer_edges: int
    n_root_jumps: int
    n_interchain_jumps: int
    n_chemical_edges: int
    is_cyclic_candidate: bool
    edges: tuple[FoldForestEdgeInfo, ...]
    provenance: ProvenanceStamp | None = None
    summary: str = ""


@dataclass(frozen=True)
class KinematicOptimizationReport(DemoticReport):
    """Result report for internal-coordinate kinematic optimization with Lean-4 bond-length certification."""

    pose_name: str
    device: str
    energy_before_reu: float
    energy_after_reu: float
    energy_delta_reu: float
    cuda_noise_floor_reu: float
    ca_rmsd_A: float
    max_backbone_bond_drift_A: float
    unselected_max_displacement_A: float
    move_bb: bool
    move_chi: bool
    move_jumps: bool
    n_mobile_residues: int
    n_frozen_residues: int
    used_cuda_graph: bool
    kin_dtype: str
    ca_restraint_sd_A: float | None
    kinematics_certificate: TheoremCertificate | None = None
    provenance: ProvenanceStamp | None = None
    summary: str = ""


def _edge_type_name(code: int) -> str:
    if code == int(EdgeType.polymer):
        return "polymer"
    if code == int(EdgeType.jump):
        return "jump"
    if code == int(EdgeType.root_jump):
        return "root_jump"
    if code == int(EdgeType.chemical):
        return "chemical"
    return f"edge_{code}"


def inspect_fold_forest(pose: Pose) -> FoldForestTopologyReport:
    """Inspect the ``tmol.FoldForest`` kinematic tree constructed for ``pose``."""
    ff = FoldForest.reasonable_fold_forest(pose.pose_stack)
    raw_edges = ff.edges[0]
    edges: list[FoldForestEdgeInfo] = []
    n_poly = 0
    n_root = 0
    n_jump = 0
    n_chem = 0
    for row in raw_edges:
        etype_i = int(row[0])
        if etype_i < 0:
            continue
        start_i = int(row[1])
        end_i = int(row[2])
        jump_i = int(row[3])
        ename = _edge_type_name(etype_i)
        if ename == "polymer":
            n_poly += 1
        elif ename == "root_jump":
            n_root += 1
        elif ename == "jump":
            n_jump += 1
        elif ename == "chemical":
            n_chem += 1
        edges.append(
            FoldForestEdgeInfo(
                edge_type=ename,
                start_residue_idx=start_i,
                end_residue_idx=end_i,
                jump_index=jump_i,
            )
        )

    # Detect cyclic C->N closures by checking N-to-C terminus distance < 2.2 A on any chain
    is_cyclic = False
    arr = pose._atom_array_readonly()
    for cid in pose.chains:
        cmask = (arr.chain_id == cid) & (~arr.hetero)
        n_mask = cmask & (arr.atom_name == "N")
        c_mask = cmask & (arr.atom_name == "C")
        if int(np.count_nonzero(n_mask)) >= 3 and int(np.count_nonzero(c_mask)) >= 3:
            n_first = arr.coord[n_mask][0]
            c_last = arr.coord[c_mask][-1]
            if float(np.linalg.norm(n_first - c_last)) < 2.2:
                is_cyclic = True
                break

    prov = capture_provenance(pose=pose, parameters={"operation": "inspect_fold_forest"})
    summary = (
        f"FoldForest `{pose.name}`: {len(edges)} edge(s) "
        f"(polymer={n_poly}, root_jumps={n_root}, jumps={n_jump}, chemical={n_chem}, "
        f"cyclic={is_cyclic})."
    )
    return FoldForestTopologyReport(
        pose_name=pose.name,
        n_residues=pose.n_residues,
        n_chains=len(pose.chains),
        n_edges=len(edges),
        n_polymer_edges=n_poly,
        n_root_jumps=n_root,
        n_interchain_jumps=n_jump,
        n_chemical_edges=n_chem,
        is_cyclic_candidate=is_cyclic,
        edges=tuple(edges),
        provenance=prov,
        summary=summary,
    )


def _backbone_bond_lengths_A(pose: Pose) -> np.ndarray:
    """Return all intra-chain peptide backbone N-CA, CA-C, and C-N bond lengths (in A)."""
    arr = pose._atom_array_readonly()
    lengths: list[float] = []
    for cid in pose.chains:
        cmask = (arr.chain_id == cid) & (~arr.hetero)
        sub = arr[cmask]
        if len(sub) == 0:
            continue
        # Group by residue identity in order
        res_keys: list[tuple[int, str]] = []
        res_atoms: dict[tuple[int, str], dict[str, np.ndarray]] = {}
        for i in range(len(sub)):
            aname = str(sub.atom_name[i])
            if aname not in ("N", "CA", "C"):
                continue
            rk = (int(sub.res_id[i]), str(sub.ins_code[i]))
            if rk not in res_atoms:
                res_keys.append(rk)
                res_atoms[rk] = {}
            res_atoms[rk][aname] = np.asarray(sub.coord[i], dtype=np.float64)
        for idx, rk in enumerate(res_keys):
            atoms = res_atoms[rk]
            if "N" in atoms and "CA" in atoms:
                lengths.append(float(np.linalg.norm(atoms["CA"] - atoms["N"])))
            if "CA" in atoms and "C" in atoms:
                lengths.append(float(np.linalg.norm(atoms["C"] - atoms["CA"])))
            if idx + 1 < len(res_keys):
                nxt = res_atoms[res_keys[idx + 1]]
                if "C" in atoms and "N" in nxt:
                    d_cn = float(np.linalg.norm(nxt["N"] - atoms["C"]))
                    if d_cn < 2.2:
                        lengths.append(d_cn)
    return np.asarray(lengths, dtype=np.float64)


class KinematicOptimizeMover(Mover):
    """GPU-native internal-coordinate optimizer via ``tmol.run_kin_min`` + Lean-4 certification.

    Supports backbone torsions (``bb``), side-chain chis (``chi``), rigid-body inter-chain
    jumps (``jump``), optional ``mobile_selector`` masking, optional ``constrain_all_ca``
    harmonic CA tethering, optional ``CapturedScoringGraph`` CUDA replay (``cuda_graph=True``),
    and optional ``float64`` kinematic precision (``kin_dtype="float64"``).
    """

    def __init__(
        self,
        scorefxn: ScoreFunction | None = None,
        *,
        bb: bool = False,
        chi: bool = True,
        jump: bool = False,
        mobile_selector: ResidueSelector | None = None,
        max_iter: int = 100,
        cuda_graph: bool = False,
        kin_dtype: Literal["float32", "float64"] = "float32",
        ca_restraint_sd_A: float | None = None,
        ca_restraint_weight: float = 1.0,
    ) -> None:
        if not (bb or chi or jump):
            raise ValueError("KinematicOptimizeMover requires at least one of bb, chi, or jump.")
        if isinstance(max_iter, bool) or max_iter < 1:
            raise ValueError(f"max_iter must be a positive integer, got {max_iter!r}.")
        if kin_dtype not in ("float32", "float64"):
            raise ValueError(f"kin_dtype must be 'float32' or 'float64', got {kin_dtype!r}.")
        if ca_restraint_sd_A is not None and (
            isinstance(ca_restraint_sd_A, bool)
            or not math.isfinite(float(ca_restraint_sd_A))
            or float(ca_restraint_sd_A) <= 0.0
        ):
            raise ValueError(
                f"ca_restraint_sd_A must be a finite positive float or None, got {ca_restraint_sd_A!r}."
            )
        if (
            isinstance(ca_restraint_weight, bool)
            or not math.isfinite(float(ca_restraint_weight))
            or float(ca_restraint_weight) <= 0.0
        ):
            raise ValueError(
                f"ca_restraint_weight must be a finite positive float, got {ca_restraint_weight!r}."
            )

        self.scorefxn = scorefxn
        self.bb = bool(bb)
        self.chi = bool(chi)
        self.jump = bool(jump)
        self.mobile_selector = mobile_selector
        self.max_iter = int(max_iter)
        self.cuda_graph = bool(cuda_graph)
        self.kin_dtype: Literal["float32", "float64"] = kin_dtype
        self.ca_restraint_sd_A = float(ca_restraint_sd_A) if ca_restraint_sd_A is not None else None
        self.ca_restraint_weight = float(ca_restraint_weight)
        self.last_report: KinematicOptimizationReport | None = None

    def apply(self, pose: Pose) -> Pose:
        base_sfxn = self.scorefxn or ScoreFunction.beta2016(
            device=pose.device, param_db=pose.param_db
        )
        e_before = float(base_sfxn.score(pose))
        bonds_before = _backbone_bond_lengths_A(pose)
        coords_before = pose.coords_numpy().copy()

        ps = pose.pose_stack
        opt_sfxn = base_sfxn
        if self.ca_restraint_sd_A is not None:
            ps = constrain_all_ca(ps)
            # constrain_all_ca sets sd=0.5 A; harmonic energy scales as 1/sd^2
            sd_scale = (0.5 / self.ca_restraint_sd_A) ** 2
            opt_sfxn = base_sfxn.clone()
            opt_sfxn.set_weight(ScoreType.constraint, self.ca_restraint_weight * sd_scale)

        ff = FoldForest.reasonable_fold_forest(ps)
        mm = MoveMap.from_pose_stack(ps)
        if self.mobile_selector is None:
            sel_mask = np.ones(pose.n_residues, dtype=bool)
            if self.bb:
                mm.move_all_mc = True
            if self.chi:
                mm.move_all_sc = True
        else:
            sel_mask = np.asarray(self.mobile_selector.apply(pose), dtype=bool)
            block_mask = torch.zeros((1, ps.max_n_blocks), dtype=torch.bool, device=pose.device)
            block_mask[0, : len(sel_mask)] = torch.as_tensor(sel_mask, device=pose.device)
            if self.bb:
                mm.set_move_all_mc_tors_for_blocks(block_mask, True)
            if self.chi:
                mm.set_move_all_sc_tors_for_blocks(block_mask, True)
        if self.jump:
            mm.move_all_jumps = True

        use_cg = self.cuda_graph and pose.device.type == "cuda" and self.kin_dtype == "float32"
        kd = torch.float64 if self.kin_dtype == "float64" else torch.float32
        if self.kin_dtype == "float64":
            # Upstream tmol LBFGS_Armijo C++ line-search kernel is float32-only; use PyTorch LBFGS for float64.
            out_ps = tmol.run_kin_min(
                ps,
                opt_sfxn._sfxn_for(pose),
                ff,
                mm,
                optimizer_cls=torch.optim.LBFGS,
                optimizer_kwargs={"max_iter": self.max_iter, "line_search_fn": "strong_wolfe"},
                cuda_graph=False,
                kin_dtype=kd,
            )
        else:
            out_ps = tmol.run_kin_min(
                ps,
                opt_sfxn._sfxn_for(pose),
                ff,
                mm,
                optimizer_kwargs={"max_iter": self.max_iter},
                cuda_graph=use_cg,
                kin_dtype=kd,
            )
        # Drop temporary constraint set on returned pose so downstream unscored queries stay clean
        out_pose = pose.with_pose_stack(attrs.evolve(out_ps, constraint_set=None))
        e_after = float(base_sfxn.score(out_pose))

        bonds_after = _backbone_bond_lengths_A(out_pose)
        if bonds_before.size > 0 and bonds_before.size == bonds_after.size:
            max_bond_drift = float(np.max(np.abs(bonds_after - bonds_before)))
        else:
            max_bond_drift = 0.0

        coords_after = out_pose.coords_numpy()
        arr_before = pose._atom_array_readonly()
        ca_mask = (arr_before.atom_name == "CA") & (~arr_before.hetero)
        if int(np.count_nonzero(ca_mask)) > 0:
            diff_ca = coords_after[ca_mask] - coords_before[ca_mask]
            ca_rmsd = float(np.sqrt(np.mean(np.sum(diff_ca * diff_ca, axis=-1))))
        else:
            ca_rmsd = 0.0

        # Compute exact unselected atom max displacement when mobile_selector is active
        n_mobile = int(np.count_nonzero(sel_mask))
        n_frozen = pose.n_residues - n_mobile
        if self.mobile_selector is not None and n_frozen > 0:
            res_list = pose.residues
            frozen_keys = {
                (res_list[i].chain_id, res_list[i].res_id, res_list[i].ins_code)
                for i in range(len(res_list))
                if not sel_mask[i]
            }
            frozen_atom_mask = np.array(
                [
                    (
                        str(arr_before.chain_id[a]),
                        int(arr_before.res_id[a]),
                        str(arr_before.ins_code[a]),
                    )
                    in frozen_keys
                    for a in range(len(arr_before))
                ],
                dtype=bool,
            )
            if bool(frozen_atom_mask.any()):
                unselected_disp = float(
                    np.max(
                        np.linalg.norm(
                            coords_after[frozen_atom_mask] - coords_before[frozen_atom_mask],
                            axis=-1,
                        )
                    )
                )
            else:
                unselected_disp = 0.0
        else:
            unselected_disp = 0.0

        # Certify backbone bond lengths against Lean-4 BackboneKin.lean
        cert: TheoremCertificate | None = None
        if bonds_after.size >= 3:
            sample_bonds = [round(float(x), 5) for x in bonds_after[: min(64, bonds_after.size)]]
            cert = certify_backbone_kinematics(sample_bonds)

        floor = base_sfxn.noise_floor_reu(pose)
        prov = capture_provenance(
            pose=pose,
            parameters={
                "bb": self.bb,
                "chi": self.chi,
                "jump": self.jump,
                "max_iter": self.max_iter,
                "cuda_graph": use_cg,
                "kin_dtype": self.kin_dtype,
                "ca_restraint_sd_A": self.ca_restraint_sd_A,
            },
        )
        self.last_report = KinematicOptimizationReport(
            pose_name=pose.name,
            device=str(pose.device),
            energy_before_reu=e_before,
            energy_after_reu=e_after,
            energy_delta_reu=e_after - e_before,
            cuda_noise_floor_reu=floor,
            ca_rmsd_A=ca_rmsd,
            max_backbone_bond_drift_A=max_bond_drift,
            unselected_max_displacement_A=unselected_disp,
            move_bb=self.bb,
            move_chi=self.chi,
            move_jumps=self.jump,
            n_mobile_residues=n_mobile,
            n_frozen_residues=n_frozen,
            used_cuda_graph=use_cg,
            kin_dtype=self.kin_dtype,
            ca_restraint_sd_A=self.ca_restraint_sd_A,
            kinematics_certificate=cert,
            provenance=prov,
            summary=(
                f"KinematicOptimize `{pose.name}` ({pose.device}, cuda_graph={use_cg}, "
                f"{self.kin_dtype}): {e_before:.2f} -> {e_after:.2f} REU "
                f"(dE={e_after - e_before:+.2f}, CA_RMSD={ca_rmsd:.4f} A, "
                f"max_bond_drift={max_bond_drift:.2e} A, "
                f"unselected_disp={unselected_disp:.4f} A)."
            ),
        )
        return out_pose


def kin_optimize_pose(
    pose: Pose,
    *,
    scorefxn: ScoreFunction | None = None,
    bb: bool = False,
    chi: bool = True,
    jump: bool = False,
    mobile_selector: ResidueSelector | None = None,
    max_iter: int = 100,
    cuda_graph: bool = False,
    kin_dtype: Literal["float32", "float64"] = "float32",
    ca_restraint_sd_A: float | None = None,
    ca_restraint_weight: float = 1.0,
) -> tuple[Pose, KinematicOptimizationReport]:
    """Run ``KinematicOptimizeMover`` and return ``(optimized_pose, KinematicOptimizationReport)``."""
    mover = KinematicOptimizeMover(
        scorefxn=scorefxn,
        bb=bb,
        chi=chi,
        jump=jump,
        mobile_selector=mobile_selector,
        max_iter=max_iter,
        cuda_graph=cuda_graph,
        kin_dtype=kin_dtype,
        ca_restraint_sd_A=ca_restraint_sd_A,
        ca_restraint_weight=ca_restraint_weight,
    )
    out = mover.apply(pose)
    if mover.last_report is None:
        raise RuntimeError("KinematicOptimizeMover.apply() did not populate last_report.")
    return out, mover.last_report


__all__ = [
    "FoldForestEdgeInfo",
    "FoldForestTopologyReport",
    "KinematicOptimizationReport",
    "KinematicOptimizeMover",
    "inspect_fold_forest",
    "kin_optimize_pose",
]
