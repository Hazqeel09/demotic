"""MS-33: Structural Reach Analysis for a Non-Deterministic Numerical Substrate (`demotic.diagnostics.reach`, Layer 62).

Transplants ablation-based reach tracing to macromolecular physics with an explicit fifth class
(``noise_ambiguous``) required when the underlying scorer carries hardware or thread-reduction
nondeterminism (CUDA scatter atomic adds or multi-threaded CPU OpenMP reductions):

- ``never_scored``: residue lies outside every evaluated interaction shell (zero term reads it).
- ``load_bearing``: ablating this residue flips at least one declared gate verdict AND the
  measured shift strictly exceeds the published noise floor — DO NOT MUTATE blindly.
- ``scored_without_effect``: scored with a measurable shift above the noise floor, but every
  declared gate verdict is unchanged — **does NOT make the residue safe to mutate** (measured
  strictly on these inputs and gates, never a universal claim).
- ``noise_ambiguous``: the ablation delta or gate margin lies within the published CUDA/CPU
  noise floor — the effect is **unmeasurable**, not absent.
- ``not_ablated``: ablation budget exhausted before reaching this residue; nothing is known.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import ClassVar, Literal

import numpy as np
from scipy.spatial import KDTree

from demotic.analysis.interactions import find_disulfides
from demotic.analysis.interface import InterfaceAnalyzer
from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.core.utils import parse_interface_spec
from demotic.movers.packing import MutateResidueMover
from demotic.scoring.determinism import (
    cpu_cross_thread_noise_floor_reu,
    cuda_interface_noise_floor_reu,
    cuda_score_noise_floor_reu,
)
from demotic.scoring.score_function import ScoreFunction
from demotic.types import CANONICAL_AA3

ReachClass = Literal[
    "never_scored",
    "load_bearing",
    "scored_without_effect",
    "noise_ambiguous",
    "not_ablated",
]
NoiseFloorPolicy = Literal["observed_device", "cuda_bound", "cpu_cross_thread", "exact"]


@dataclass(frozen=True)
class ResidueReachEntry:
    """Graded ablation-based structural reach classification for a single residue."""

    residue_index: int
    residue_label: str
    res_name: str
    chain_id: str
    reach_class: ReachClass
    is_protected_disulfide: bool
    min_partner_distance_A: float | None
    ablated_to: str | None
    delta_energy_reu: float | None
    delta_sc: float | None
    delta_dsasa_A2: float | None
    floor_multiples: float | None
    margin_fraction_consumed: float | None
    flipped_gates: tuple[str, ...]
    note: str

    def to_dict(self) -> dict[str, object]:
        return {
            "residue_index": self.residue_index,
            "residue_label": self.residue_label,
            "res_name": self.res_name,
            "chain_id": self.chain_id,
            "reach_class": self.reach_class,
            "is_protected_disulfide": self.is_protected_disulfide,
            "min_partner_distance_A": (
                None
                if self.min_partner_distance_A is None
                else round(self.min_partner_distance_A, 3)
            ),
            "ablated_to": self.ablated_to,
            "delta_energy_reu": (
                None if self.delta_energy_reu is None else round(self.delta_energy_reu, 5)
            ),
            "delta_sc": None if self.delta_sc is None else round(self.delta_sc, 4),
            "delta_dsasa_A2": (
                None if self.delta_dsasa_A2 is None else round(self.delta_dsasa_A2, 2)
            ),
            "floor_multiples": (
                None
                if self.floor_multiples is None or not math.isfinite(self.floor_multiples)
                else round(self.floor_multiples, 3)
            ),
            "margin_fraction_consumed": (
                None
                if self.margin_fraction_consumed is None
                else round(self.margin_fraction_consumed, 4)
            ),
            "flipped_gates": list(self.flipped_gates),
            "note": self.note,
        }


@dataclass(frozen=True)
class StructuralReachReport(DemoticReport):
    """Input-scoped graded ablation reach taxonomy over a Pose with explicit noise-floor ambiguity."""

    _ATTR_HINTS: ClassVar[dict[str, str]] = {"residues": "entries"}

    pose_name: str
    pose_sha256: str
    inputs_digest: str
    interface: str | None
    device: str
    noise_floor_policy: NoiseFloorPolicy
    noise_floor_reu: float
    load_bearing_ddg_reu: float
    margin_fraction_threshold: float
    baseline_energy_reu: float
    baseline_sc: float | None
    baseline_dsasa_A2: float | None
    baseline_gate_verdicts: dict[str, bool]
    n_residues_total: int
    n_never_scored: int
    n_load_bearing: int
    n_scored_without_effect: int
    n_noise_ambiguous: int
    n_not_ablated: int
    do_not_mutate_residues: tuple[str, ...]
    noise_ambiguous_residues: tuple[str, ...]
    entries: tuple[ResidueReachEntry, ...]
    honesty_caveat: str
    provenance: ProvenanceStamp
    summary: str

    def counts_by_class(self) -> dict[ReachClass, int]:
        """Return exact counts for all 5 reach classes (guaranteed to sum to ``n_residues_total``)."""
        return {
            "never_scored": self.n_never_scored,
            "load_bearing": self.n_load_bearing,
            "scored_without_effect": self.n_scored_without_effect,
            "noise_ambiguous": self.n_noise_ambiguous,
            "not_ablated": self.n_not_ablated,
        }

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "pose_sha256": self.pose_sha256,
            "inputs_digest": self.inputs_digest,
            "interface": self.interface,
            "device": self.device,
            "noise_floor_policy": self.noise_floor_policy,
            "noise_floor_reu": round(self.noise_floor_reu, 6),
            "load_bearing_ddg_reu": round(self.load_bearing_ddg_reu, 4),
            "margin_fraction_threshold": round(self.margin_fraction_threshold, 4),
            "baseline_energy_reu": round(self.baseline_energy_reu, 4),
            "baseline_sc": None if self.baseline_sc is None else round(self.baseline_sc, 4),
            "baseline_dsasa_A2": (
                None if self.baseline_dsasa_A2 is None else round(self.baseline_dsasa_A2, 2)
            ),
            "baseline_gate_verdicts": dict(self.baseline_gate_verdicts),
            "n_residues_total": self.n_residues_total,
            "n_never_scored": self.n_never_scored,
            "n_load_bearing": self.n_load_bearing,
            "n_scored_without_effect": self.n_scored_without_effect,
            "n_noise_ambiguous": self.n_noise_ambiguous,
            "n_not_ablated": self.n_not_ablated,
            "do_not_mutate_residues": list(self.do_not_mutate_residues),
            "noise_ambiguous_residues": list(self.noise_ambiguous_residues),
            "entries": [e.to_dict() for e in self.entries[:128]],
            "honesty_caveat": self.honesty_caveat,
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


def _resolve_noise_floor(
    pose: Pose,
    *,
    interface: str | tuple[Sequence[str], Sequence[str]] | None,
    policy: NoiseFloorPolicy,
) -> float:
    if policy == "exact":
        return 0.0
    dev = str(pose.device).strip().lower()
    if interface is not None:
        pa, pb = parse_interface_spec(pose, interface)
        cids = pose._atom_array_readonly().chain_id
        n_a = int(np.count_nonzero(np.isin(cids, list(pa))))
        n_b = int(np.count_nonzero(np.isin(cids, list(pb))))
        n_ab = n_a + n_b
        if policy == "cuda_bound" or (policy == "observed_device" and dev.startswith("cuda")):
            return cuda_interface_noise_floor_reu(n_ab, n_a, n_b, device="cuda")
        # Both "cpu_cross_thread" and "observed_device" on CPU use the published cross-thread floor
        # so `noise_ambiguous` stays reachable and portable across CPU thread counts (use "exact" for 0.0).
        return (
            cpu_cross_thread_noise_floor_reu(n_ab, device="cpu")
            + cpu_cross_thread_noise_floor_reu(n_a, device="cpu")
            + cpu_cross_thread_noise_floor_reu(n_b, device="cpu")
        )
    if policy == "cuda_bound" or (policy == "observed_device" and dev.startswith("cuda")):
        return cuda_score_noise_floor_reu(pose.n_atoms, device="cuda")
    return cpu_cross_thread_noise_floor_reu(pose.n_atoms, device="cpu")


def analyze_structural_reach(
    pose: Pose,
    *,
    interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
    max_dG_separated: float = -10.0,
    min_sc: float | None = 0.55,
    min_dSASA: float | None = 600.0,
    max_total_score_reu: float | None = None,
    interaction_shell_A: float = 10.0,
    max_ablations: int = 16,
    residue_labels: Sequence[str] | None = None,
    noise_floor_policy: NoiseFloorPolicy = "observed_device",
    load_bearing_ddg_reu: float = 1.5,
    margin_fraction_threshold: float = 0.50,
    protect_disulfides: bool = True,
) -> StructuralReachReport:
    """Classify every residue's graded structural reach for declared gates via real ablations.

    Ablates prioritized candidate residues (up to ``max_ablations``; when ``residue_labels`` is
    omitted on an interface, stratifies between core contact hotspots and outer-shell boundary
    probes) to Alanine (or Glycine for existing Alanines) without stochastic repacking. Classifies
    each residue by gate flips, graded destabilization (``delta_energy_reu >= load_bearing_ddg_reu``,
    default ``1.5`` REU following Bogan & Thorn / Kortemme & Baker hotspot thresholds), safety-margin
    consumption (``margin_fraction_consumed >= margin_fraction_threshold``), and substrate noise-floor
    ambiguity (``|delta_energy_reu| <= 2 * noise_floor_reu``). Every output carries an exact
    ``inputs_digest`` and warns that ``scored_without_effect`` never proves universal mutation safety.
    """
    if max_ablations < 0:
        raise ValueError(f"max_ablations must be >= 0, got {max_ablations}.")
    if interaction_shell_A <= 0.0 or not math.isfinite(interaction_shell_A):
        raise ValueError(
            f"interaction_shell_A must be finite and > 0, got {interaction_shell_A!r}."
        )
    if noise_floor_policy not in ("observed_device", "cuda_bound", "cpu_cross_thread", "exact"):
        raise ValueError(f"Unknown noise_floor_policy={noise_floor_policy!r}.")
    if not math.isfinite(load_bearing_ddg_reu) or load_bearing_ddg_reu <= 0.0:
        raise ValueError(
            f"load_bearing_ddg_reu must be finite and > 0, got {load_bearing_ddg_reu!r}."
        )
    if not math.isfinite(margin_fraction_threshold) or not (0.0 < margin_fraction_threshold <= 1.0):
        raise ValueError(
            f"margin_fraction_threshold must lie in (0, 1], got {margin_fraction_threshold!r}."
        )

    residues = pose.residues
    arr = pose._atom_array_readonly()
    coords = pose.coords_numpy().astype(np.float64)
    elems_up = np.char.upper(np.char.strip(arr.element.astype(str)))
    is_heavy = (elems_up != "H") & (elems_up != "D")

    disulfides = find_disulfides(pose)
    ss_indices: set[int] = set()
    for ds in disulfides:
        ss_indices.add(ds.res_i)
        ss_indices.add(ds.res_j)

    # Precompute heavy-atom distance to partner chains (if interface mode)
    iface_str: str | None = None
    min_partner_dist: dict[int, float | None] = {r.index: None for r in residues}
    active_chains: set[str] | None = None
    if interface is not None:
        pa, pb = parse_interface_spec(pose, interface)
        iface_str = f"{''.join(pa)}_{''.join(pb)}"
        set_a, set_b = set(pa), set(pb)
        active_chains = set_a | set_b
        mask_a = is_heavy & np.isin(arr.chain_id, list(set_a))
        mask_b = is_heavy & np.isin(arr.chain_id, list(set_b))
        tree_a = KDTree(coords[mask_a]) if bool(np.any(mask_a)) else None
        tree_b = KDTree(coords[mask_b]) if bool(np.any(mask_b)) else None

        res_heavy_idx: dict[tuple[str, int, str], list[int]] = {}
        for ai in np.flatnonzero(is_heavy):
            rk = (str(arr.chain_id[ai]), int(arr.res_id[ai]), str(arr.ins_code[ai]))
            res_heavy_idx.setdefault(rk, []).append(int(ai))

        for r in residues:
            rk = (r.chain_id, r.res_id, r.ins_code)
            ais = res_heavy_idx.get(rk, [])
            if not ais:
                continue
            rc = coords[ais]
            if r.chain_id in set_a and tree_b is not None:
                dists, _ = tree_b.query(rc, k=1)
                min_partner_dist[r.index] = float(np.min(dists))
            elif r.chain_id in set_b and tree_a is not None:
                dists, _ = tree_a.query(rc, k=1)
                min_partner_dist[r.index] = float(np.min(dists))

    noise_floor = _resolve_noise_floor(pose, interface=interface, policy=noise_floor_policy)
    sfxn = ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)

    # Evaluate baseline gates
    ia: InterfaceAnalyzer | None = None
    base_sc: float | None = None
    base_dsasa: float | None = None
    if interface is not None:
        ia = InterfaceAnalyzer(
            interface,
            scorefxn=sfxn,
            pack_separated=False,
            pack_input=False,
            compute_sc=min_sc is not None,
            compute_packstat_metric=False,
        )
        base_rep = ia.analyze(pose)
        base_energy = float(base_rep.dG_separated)
        base_sc = float(base_rep.sc_value) if min_sc is not None else None
        base_dsasa = float(base_rep.dSASA_int)
        base_gates: dict[str, bool] = {"dG_separated": base_energy <= float(max_dG_separated)}
        if min_sc is not None and base_sc is not None:
            base_gates["sc_value"] = base_sc >= float(min_sc)
        if min_dSASA is not None:
            base_gates["dSASA_int"] = base_dsasa >= float(min_dSASA)
    else:
        base_energy = float(sfxn.score(pose))
        eff_total_cap = (
            float(max_total_score_reu) if max_total_score_reu is not None else base_energy + 5.0
        )
        base_gates = {"total_score_reu": base_energy <= eff_total_cap}

    # Partition residues into never_scored vs ablation candidates
    requested_set = {lbl.strip() for lbl in residue_labels} if residue_labels is not None else None
    never_scored_entries: list[ResidueReachEntry] = []
    candidates: list[tuple[float, int]] = []
    for r in residues:
        if r.res_name not in CANONICAL_AA3:
            never_scored_entries.append(
                ResidueReachEntry(
                    residue_index=r.index,
                    residue_label=r.pdb_label,
                    res_name=r.res_name,
                    chain_id=r.chain_id,
                    reach_class="never_scored",
                    is_protected_disulfide=False,
                    min_partner_distance_A=min_partner_dist[r.index],
                    ablated_to=None,
                    delta_energy_reu=None,
                    delta_sc=None,
                    delta_dsasa_A2=None,
                    floor_multiples=None,
                    margin_fraction_consumed=None,
                    flipped_gates=(),
                    note="Non-canonical or ligand residue excluded from standard sidechain ablation.",
                )
            )
            continue
        if interface is not None:
            mpd = min_partner_dist[r.index]
            if (
                (active_chains is not None and r.chain_id not in active_chains)
                or mpd is None
                or mpd > float(interaction_shell_A)
            ):
                never_scored_entries.append(
                    ResidueReachEntry(
                        residue_index=r.index,
                        residue_label=r.pdb_label,
                        res_name=r.res_name,
                        chain_id=r.chain_id,
                        reach_class="never_scored",
                        is_protected_disulfide=r.index in ss_indices,
                        min_partner_distance_A=mpd,
                        ablated_to=None,
                        delta_energy_reu=None,
                        delta_sc=None,
                        delta_dsasa_A2=None,
                        floor_multiples=None,
                        margin_fraction_consumed=None,
                        flipped_gates=(),
                        note=f"Outside {interaction_shell_A:.1f} A cross-interface interaction shell.",
                    )
                )
                continue
        if requested_set is not None and r.pdb_label not in requested_set:
            continue
        mpd_val = min_partner_dist[r.index]
        prio = mpd_val if mpd_val is not None else float(r.index)
        candidates.append((prio, r.index))

    candidates.sort(key=lambda t: (t[0], t[1]))
    # Stratify default interface budget across core contacts + outer-shell noise-floor boundary probes
    if (
        requested_set is None
        and interface is not None
        and len(candidates) > max_ablations
        and max_ablations >= 8
    ):
        n_outer = max(2, min(4, max_ablations // 4))
        n_core = max_ablations - n_outer
        picked = candidates[:n_core] + candidates[-n_outer:]
        picked_set = {ridx for _, ridx in picked}
        to_ablate = [ridx for _, ridx in picked]
        overflow = [ridx for _, ridx in candidates if ridx not in picked_set]
    else:
        to_ablate = [ridx for _, ridx in candidates[:max_ablations]]
        overflow = [ridx for _, ridx in candidates[max_ablations:]]

    entries_by_idx: dict[int, ResidueReachEntry] = {
        e.residue_index: e for e in never_scored_entries
    }

    # Any residue skipped by explicit `residue_labels` filter or budget -> not_ablated
    for ridx in overflow:
        r = residues[ridx]
        entries_by_idx[ridx] = ResidueReachEntry(
            residue_index=r.index,
            residue_label=r.pdb_label,
            res_name=r.res_name,
            chain_id=r.chain_id,
            reach_class="not_ablated",
            is_protected_disulfide=r.index in ss_indices,
            min_partner_distance_A=min_partner_dist[r.index],
            ablated_to=None,
            delta_energy_reu=None,
            delta_sc=None,
            delta_dsasa_A2=None,
            floor_multiples=None,
            margin_fraction_consumed=None,
            flipped_gates=(),
            note=f"Ablation budget (max_ablations={max_ablations}) exhausted; status unknown.",
        )

    if requested_set is not None:
        for r in residues:
            if r.index not in entries_by_idx and r.index not in to_ablate:
                entries_by_idx[r.index] = ResidueReachEntry(
                    residue_index=r.index,
                    residue_label=r.pdb_label,
                    res_name=r.res_name,
                    chain_id=r.chain_id,
                    reach_class="not_ablated",
                    is_protected_disulfide=r.index in ss_indices,
                    min_partner_distance_A=min_partner_dist[r.index],
                    ablated_to=None,
                    delta_energy_reu=None,
                    delta_sc=None,
                    delta_dsasa_A2=None,
                    floor_multiples=None,
                    margin_fraction_consumed=None,
                    flipped_gates=(),
                    note="Excluded by caller residue_labels filter; not ablated.",
                )

    # Execute physical ablations
    pair_noise_tol = 2.0 * noise_floor
    for ridx in to_ablate:
        r = residues[ridx]
        is_ss = r.index in ss_indices
        if is_ss and protect_disulfides:
            entries_by_idx[ridx] = ResidueReachEntry(
                residue_index=r.index,
                residue_label=r.pdb_label,
                res_name=r.res_name,
                chain_id=r.chain_id,
                reach_class="load_bearing",
                is_protected_disulfide=True,
                min_partner_distance_A=min_partner_dist[r.index],
                ablated_to=None,
                delta_energy_reu=None,
                delta_sc=None,
                delta_dsasa_A2=None,
                floor_multiples=None,
                margin_fraction_consumed=1.0,
                flipped_gates=("covalent_disulfide_anchor",),
                note="Protected covalent disulfide cysteine (DO-NOT-MUTATE structural anchor).",
            )
            continue

        target_aa = "GLY" if r.res_name == "ALA" else "ALA"
        if r.res_name == "GLY":
            entries_by_idx[ridx] = ResidueReachEntry(
                residue_index=r.index,
                residue_label=r.pdb_label,
                res_name=r.res_name,
                chain_id=r.chain_id,
                reach_class="not_ablated",
                is_protected_disulfide=False,
                min_partner_distance_A=min_partner_dist[r.index],
                ablated_to=None,
                delta_energy_reu=None,
                delta_sc=None,
                delta_dsasa_A2=None,
                floor_multiples=None,
                margin_fraction_consumed=None,
                flipped_gates=(),
                note="Glycine has no sidechain beyond H to ablate.",
            )
            continue

        mut_pose = MutateResidueMover(
            r.index,
            target_aa,
            repack_radius=0.0,
        ).apply(pose)

        flipped: list[str] = []
        d_sc: float | None = None
        d_dsasa: float | None = None
        energy_margin_ambiguous = False
        margin_fracs: list[float] = []

        if ia is not None:
            m_rep = ia.analyze(mut_pose)
            mut_energy = float(m_rep.dG_separated)
            d_e = mut_energy - base_energy
            mut_gates: dict[str, bool] = {"dG_separated": mut_energy <= float(max_dG_separated)}
            if noise_floor > 0.0 and (
                abs(mut_energy - float(max_dG_separated)) <= noise_floor
                or abs(base_energy - float(max_dG_separated)) <= noise_floor
            ):
                energy_margin_ambiguous = True
            e_slack = float(max_dG_separated) - base_energy
            if d_e > 0.0:
                margin_fracs.append(d_e / e_slack if e_slack > 1e-9 else 1.0)
            else:
                margin_fracs.append(0.0)
            if min_sc is not None and base_sc is not None:
                d_sc = float(m_rep.sc_value) - base_sc
                mut_gates["sc_value"] = float(m_rep.sc_value) >= float(min_sc)
                sc_slack = base_sc - float(min_sc)
                if d_sc < 0.0:
                    margin_fracs.append((-d_sc) / sc_slack if sc_slack > 1e-9 else 1.0)
            if min_dSASA is not None and base_dsasa is not None:
                d_dsasa = float(m_rep.dSASA_int) - base_dsasa
                mut_gates["dSASA_int"] = float(m_rep.dSASA_int) >= float(min_dSASA)
                ds_slack = base_dsasa - float(min_dSASA)
                if d_dsasa < 0.0:
                    margin_fracs.append((-d_dsasa) / ds_slack if ds_slack > 1e-9 else 1.0)
        else:
            mut_energy = float(sfxn.score(mut_pose))
            d_e = mut_energy - base_energy
            eff_cap = (
                float(max_total_score_reu) if max_total_score_reu is not None else base_energy + 5.0
            )
            mut_gates = {"total_score_reu": mut_energy <= eff_cap}
            if noise_floor > 0.0 and (
                abs(mut_energy - eff_cap) <= noise_floor
                or abs(base_energy - eff_cap) <= noise_floor
            ):
                energy_margin_ambiguous = True
            e_slack = eff_cap - base_energy
            if d_e > 0.0:
                margin_fracs.append(d_e / e_slack if e_slack > 1e-9 else 1.0)
            else:
                margin_fracs.append(0.0)

        for gname, base_ok in base_gates.items():
            if mut_gates.get(gname) != base_ok:
                flipped.append(gname)

        floor_mult: float | None = abs(d_e) / noise_floor if noise_floor > 0.0 else None
        margin_frac = max(margin_fracs) if margin_fracs else 0.0

        # Graded + noise-aware reach classification!
        non_energy_flip = any(g != "dG_separated" and g != "total_score_reu" for g in flipped)
        exceeds_noise = abs(d_e) > pair_noise_tol
        if non_energy_flip or (flipped and exceeds_noise and not energy_margin_ambiguous):
            rclass: ReachClass = "load_bearing"
            note = (
                f"Ablating {r.res_name}->{target_aa} flipped gate(s) {flipped} "
                f"(dE={d_e:+.3f} REU, margin={100.0 * margin_frac:.1f}%)."
            )
        elif noise_floor > 0.0 and (abs(d_e) <= pair_noise_tol or energy_margin_ambiguous):
            rclass = "noise_ambiguous"
            note = (
                f"Ablation |dE|={abs(d_e):.4e} REU ({floor_mult or 0.0:.2f}x floor) or gate margin "
                f"lies within published noise floor (2*floor={pair_noise_tol:.4e} REU); effect "
                "unmeasurable, not absent."
            )
        elif exceeds_noise and (
            d_e >= float(load_bearing_ddg_reu) or margin_frac >= float(margin_fraction_threshold)
        ):
            rclass = "load_bearing"
            note = (
                f"Graded hotspot: ablating {r.res_name}->{target_aa} destabilized by "
                f"dE={d_e:+.3f} REU (margin={100.0 * margin_frac:.1f}% consumed); DO NOT MUTATE blindly."
            )
        else:
            rclass = "scored_without_effect"
            note = (
                f"Ablation shifted energy by {d_e:+.3f} REU without crossing hotspot/gate thresholds "
                "(margin={:.1f}%); DOES NOT imply mutation safety on other assays/targets."
            ).format(100.0 * margin_frac)

        entries_by_idx[ridx] = ResidueReachEntry(
            residue_index=r.index,
            residue_label=r.pdb_label,
            res_name=r.res_name,
            chain_id=r.chain_id,
            reach_class=rclass,
            is_protected_disulfide=is_ss,
            min_partner_distance_A=min_partner_dist[r.index],
            ablated_to=target_aa,
            delta_energy_reu=d_e,
            delta_sc=d_sc,
            delta_dsasa_A2=d_dsasa,
            floor_multiples=floor_mult,
            margin_fraction_consumed=margin_frac,
            flipped_gates=tuple(flipped),
            note=note,
        )

    ordered = tuple(entries_by_idx[r.index] for r in residues)
    n_never = sum(1 for e in ordered if e.reach_class == "never_scored")
    n_load = sum(1 for e in ordered if e.reach_class == "load_bearing")
    n_noeff = sum(1 for e in ordered if e.reach_class == "scored_without_effect")
    n_ambig = sum(1 for e in ordered if e.reach_class == "noise_ambiguous")
    n_unab = sum(1 for e in ordered if e.reach_class == "not_ablated")

    dnm = tuple(
        e.residue_label
        for e in ordered
        if e.reach_class == "load_bearing" or e.is_protected_disulfide
    )
    ambig_labels = tuple(e.residue_label for e in ordered if e.reach_class == "noise_ambiguous")

    p_sha = hash_pose(pose)
    inp_payload = {
        "pose_sha256": p_sha,
        "interface": iface_str,
        "max_dG_separated": max_dG_separated,
        "min_sc": min_sc,
        "min_dSASA": min_dSASA,
        "max_total_score_reu": max_total_score_reu,
        "interaction_shell_A": interaction_shell_A,
        "max_ablations": max_ablations,
        "noise_floor_policy": noise_floor_policy,
        "noise_floor_reu": round(noise_floor, 8),
        "load_bearing_ddg_reu": round(float(load_bearing_ddg_reu), 4),
        "margin_fraction_threshold": round(float(margin_fraction_threshold), 4),
    }
    inputs_digest = hashlib.sha256(
        json.dumps(inp_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    caveat = (
        f"Input-scoped reach (inputs_digest={inputs_digest[:16]}): measured strictly on this pose "
        "and declared gate/hotspot thresholds. `scored_without_effect` does NOT mean safe to mutate, "
        "and `noise_ambiguous` means the ablation shift lies within the published numerical noise floor."
    )
    prov = capture_provenance(
        pose=pose,
        parameters={
            "method": "analyze_structural_reach",
            "interface": iface_str,
            "inputs_digest": inputs_digest[:16],
            "noise_floor_policy": noise_floor_policy,
            "noise_floor_reu": round(noise_floor, 6),
            "load_bearing_ddg_reu": round(float(load_bearing_ddg_reu), 4),
        },
    )
    summary = (
        f"StructuralReach `{pose.name}` ({iface_str or 'monomer'}, floor={noise_floor:.4e} REU): "
        f"load_bearing={n_load}, noise_ambiguous={n_ambig}, scored_without_effect={n_noeff}, "
        f"never_scored={n_never}, not_ablated={n_unab}."
    )
    return StructuralReachReport(
        pose_name=pose.name,
        pose_sha256=p_sha,
        inputs_digest=inputs_digest,
        interface=iface_str,
        device=str(pose.device),
        noise_floor_policy=noise_floor_policy,
        noise_floor_reu=noise_floor,
        load_bearing_ddg_reu=float(load_bearing_ddg_reu),
        margin_fraction_threshold=float(margin_fraction_threshold),
        baseline_energy_reu=base_energy,
        baseline_sc=base_sc,
        baseline_dsasa_A2=base_dsasa,
        baseline_gate_verdicts=base_gates,
        n_residues_total=len(ordered),
        n_never_scored=n_never,
        n_load_bearing=n_load,
        n_scored_without_effect=n_noeff,
        n_noise_ambiguous=n_ambig,
        n_not_ablated=n_unab,
        do_not_mutate_residues=dnm,
        noise_ambiguous_residues=ambig_labels,
        entries=ordered,
        honesty_caveat=caveat,
        provenance=prov,
        summary=summary,
    )


__all__ = [
    "NoiseFloorPolicy",
    "ReachClass",
    "ResidueReachEntry",
    "StructuralReachReport",
    "analyze_structural_reach",
]
