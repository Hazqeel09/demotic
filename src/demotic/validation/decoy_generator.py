"""Systematic adversarial & property-matched negative decoy generation for judge certification.

Statistically certifying a scoring function or filter requires challenging negative controls
that expose specific failure modes of weak judges:
- ``sequence_scramble``: preserves exact AA composition & chain length on the native backbone.
- ``surface_shuffle``: shuffles only exposed/interface residues while keeping the core intact.
- ``chain_reverse``: reverses partner sequence N->C to C->N (composition & local length preserved).
- ``greasy_interface``: replaces interface polar/charged residues with bulky hydrophobics
  (I/L/V/F/W/M) + repacks — specifically traps soft / hydrophobicity-biased potentials.
- ``charge_swap``: inverts interface formal charges (K/R <-> D/E) + repacks — tests
  electrostatic and hydrogen-bond network specificity.
- ``rigid_body``: applies a non-native rigid-body docking perturbation (CAPRI Incorrect,
  DockQ < 0.23) + local interface repacking — tests true native binding pose discrimination.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from demotic.analysis.interactions import find_disulfides
from demotic.analysis.interface import _parse_interface_spec
from demotic.analysis.metrics import compute_dockq, compute_rmsd
from demotic.core.pose import Pose
from demotic.core.provenance import hash_pose
from demotic.movers.geometry import RigidBodyPerturbMover
from demotic.movers.packing import (
    MutateResidueMover,
    MutateSequenceMover,
    PackRotamersMover,
    TaskSpec,
)
from demotic.scoring.score_function import ScoreFunction
from demotic.selectors.selectors import (
    ChainSelector,
    InterfaceSelector,
    NeighborhoodSelector,
    ResidueIndexSelector,
    SurfaceSelector,
)
from demotic.types import AA3_TO_AA1, CANONICAL_AA1

DecoyKind = Literal[
    "sequence_scramble",
    "surface_shuffle",
    "chain_reverse",
    "greasy_interface",
    "charge_swap",
    "rigid_body",
]

DEFAULT_DECOY_KINDS: tuple[DecoyKind, ...] = (
    "sequence_scramble",
    "surface_shuffle",
    "chain_reverse",
    "greasy_interface",
    "charge_swap",
)

_GREASY_AAS = ("I", "L", "V", "F", "W", "M")
_POLAR_OR_CHARGED = {"D", "E", "K", "R", "N", "Q", "S", "T", "H"}
_POS_TO_NEG = {"K": "E", "R": "D", "H": "D"}
_NEG_TO_POS = {"D": "R", "E": "K"}


@dataclass(frozen=True)
class GeneratedDecoy:
    """Single physics-realized negative decoy with full structural provenance metadata."""

    pose: Pose
    kind: DecoyKind
    parent_name: str
    parent_sha256: str
    target_chains: tuple[str, ...]
    mutations: tuple[str, ...]
    n_mutations: int
    dockq_to_native: float | None = None
    ca_rmsd_to_native: float | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.pose.name,
            "kind": self.kind,
            "parent_name": self.parent_name,
            "parent_sha256": self.parent_sha256,
            "target_chains": list(self.target_chains),
            "n_mutations": self.n_mutations,
            "mutations": list(self.mutations[:20]),
            "dockq_to_native": (
                None if self.dockq_to_native is None else round(self.dockq_to_native, 4)
            ),
            "ca_rmsd_to_native": (
                None if self.ca_rmsd_to_native is None else round(self.ca_rmsd_to_native, 4)
            ),
            "metadata": dict(self.metadata),
        }


def _canonical_protein_indices(
    pose: Pose, mask: np.ndarray, *, skip_indices: set[int] | None = None
) -> list[int]:
    """Return sorted mutable canonical amino-acid indices in ``mask`` (excluding ligands & covalent crosslinks)."""
    lig_mask = pose.ligand_mask
    skip = skip_indices or set()
    out: list[int] = []
    for idx in np.flatnonzero(mask):
        i = int(idx)
        if lig_mask[i] or i in skip:
            continue
        aa1 = AA3_TO_AA1.get(pose.residues[i].res_name, "")
        if aa1 in CANONICAL_AA1:
            out.append(i)
    return out


def _apply_mutations_and_repack(
    pose: Pose,
    mut_map: dict[int, str],
    *,
    sfxn: ScoreFunction,
    repack: bool,
    repack_radius: float,
    seed: int,
    name: str,
) -> tuple[Pose, tuple[str, ...]]:
    filtered: dict[int, str] = {}
    mut_labels: list[str] = []
    for idx, new_aa in sorted(mut_map.items()):
        old_aa = AA3_TO_AA1.get(pose.residues[idx].res_name, "X")
        if new_aa != old_aa and new_aa in CANONICAL_AA1:
            filtered[idx] = new_aa
            mut_labels.append(f"{pose.residues[idx].pdb_label}:{old_aa}->{new_aa}")

    if not filtered:
        cloned = pose.clone()
        cloned.name = name
        return cloned, ()

    if not np.any(pose.ligand_mask):
        # Single GPU call via MutateSequenceMover for canonical protein poses
        seq_chars = [AA3_TO_AA1[r.res_name] for r in pose.residues]
        for idx, new_aa in filtered.items():
            seq_chars[idx] = new_aa
        out = MutateSequenceMover(
            "".join(seq_chars),
            scorefxn=sfxn,
            seed=seed,
        ).apply(pose)
    else:
        # Ligand-bearing pose: mutate canonical sites individually without disturbing ligand
        out = pose.clone()
        for k_i, (idx, new_aa) in enumerate(filtered.items()):
            out = MutateResidueMover(
                idx,
                new_aa,
                scorefxn=sfxn,
                repack_radius=0.0,
                seed=seed + k_i,
            ).apply(out)

    if repack and repack_radius > 0.0:
        shell_sel = NeighborhoodSelector(
            ResidueIndexSelector(sorted(filtered.keys())),
            radius=repack_radius,
            include_focus=True,
        )
        out = PackRotamersMover(
            sfxn,
            task_spec=TaskSpec(repack_only=True, repack_selector=shell_sel),
            seed=seed + 1,
        ).apply(out)

    out.name = name
    return out, tuple(mut_labels)


def make_decoys(
    pose: Pose,
    *,
    interface: str | tuple[Sequence[str], Sequence[str]] | None = None,
    target_chains: Sequence[str] | None = None,
    kinds: Sequence[DecoyKind] = DEFAULT_DECOY_KINDS,
    n_per_kind: int = 1,
    seed: int = 42,
    repack: bool = True,
    repack_radius: float = 6.0,
    interface_cutoff: float = 8.0,
    rigid_body_rotation_deg: float = 45.0,
    rigid_body_translation_A: float = 4.0,
    score_function: ScoreFunction | None = None,
) -> list[GeneratedDecoy]:
    """Generate systematic, property-matched adversarial negative decoys from a reference ``Pose``.

    Parameters
    ----------
    pose:
        Native / positive reference structure.
    interface:
        Optional interface split (e.g. ``'E_I'`` or ``(['E'], ['I'])``). Required for
        ``'rigid_body'`` decoys and used to focus ``'greasy_interface'``, ``'charge_swap'``,
        and ``'surface_shuffle'`` directly onto the binding interface.
    target_chains:
        Which chains to mutate/perturb. Defaults to partner B of ``interface`` (the smaller
        or binder partner) if ``interface`` is provided, otherwise all protein chains.
    kinds:
        Decoy classes to generate. Supported: ``'sequence_scramble'``, ``'surface_shuffle'``,
        ``'chain_reverse'``, ``'greasy_interface'``, ``'charge_swap'``, ``'rigid_body'``.
    n_per_kind:
        Number of stochastic decoy replicates per kind.
    repack:
        Whether to repack mutated side chains and their neighborhood (recommended so decoys
        do not fail trivially due to unrelaxed side-chain steric clashes).
    """
    if n_per_kind < 1:
        raise ValueError(f"n_per_kind must be >= 1, got {n_per_kind}.")
    if not kinds:
        raise ValueError("kinds must be a non-empty sequence of decoy kinds.")

    valid_kinds = {
        "sequence_scramble",
        "surface_shuffle",
        "chain_reverse",
        "greasy_interface",
        "charge_swap",
        "rigid_body",
    }
    for k in kinds:
        if k not in valid_kinds:
            raise ValueError(f"Unknown decoy kind {k!r}. Valid kinds: {sorted(valid_kinds)}.")

    chains_a: list[str] | None = None
    chains_b: list[str] | None = None
    iface_mask: np.ndarray | None = None
    if interface is not None:
        chains_a, chains_b = _parse_interface_spec(pose, interface)
        iface_mask = InterfaceSelector(
            ChainSelector(chains_a), ChainSelector(chains_b), cutoff=interface_cutoff
        ).apply(pose)

    if target_chains is not None:
        t_chains = tuple(str(c) for c in target_chains)
    elif chains_b is not None:
        t_chains = tuple(chains_b)
    else:
        t_chains = tuple(pose.chains)

    # Preserve covalent disulfide-bonded cysteines (cannot be mutated without breaking topology)
    disulf_indices: set[int] = set()
    for dsb in find_disulfides(pose):
        disulf_indices.add(dsb.res_i)
        disulf_indices.add(dsb.res_j)

    target_chain_mask = ChainSelector(list(t_chains)).apply(pose)
    target_all_idx = _canonical_protein_indices(pose, target_chain_mask, skip_indices=disulf_indices)
    if not target_all_idx:
        raise ValueError(f"No canonical mutable protein residues found in target chains {t_chains}.")

    # Surface or interface region on target chains
    if iface_mask is not None:
        focus_mask = iface_mask & target_chain_mask
        focus_idx = _canonical_protein_indices(pose, focus_mask, skip_indices=disulf_indices)
        if not focus_idx:
            focus_idx = _canonical_protein_indices(
                pose,
                SurfaceSelector(sasa_cutoff=15.0).apply(pose) & target_chain_mask,
                skip_indices=disulf_indices,
            )
    else:
        focus_idx = _canonical_protein_indices(
            pose,
            SurfaceSelector(sasa_cutoff=15.0).apply(pose) & target_chain_mask,
            skip_indices=disulf_indices,
        )
    if not focus_idx:
        focus_idx = list(target_all_idx)

    sfxn = score_function or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
    parent_sha = hash_pose(pose)
    rng = np.random.default_rng(seed)

    decoys: list[GeneratedDecoy] = []
    step_seed = int(seed)

    for kind in kinds:
        for rep_i in range(n_per_kind):
            step_seed += 17
            decoy_name = f"{pose.name}_{kind}_{rep_i + 1}"

            if kind == "sequence_scramble":
                # Keep PRO/GLY positions fixed to avoid unphysical backbone strain while
                # scrambling all remaining residues (exact composition preserved).
                movable = [
                    idx
                    for idx in target_all_idx
                    if AA3_TO_AA1[pose.residues[idx].res_name] not in {"P", "G"}
                ]
                if len(movable) < 2:
                    movable = list(target_all_idx)
                orig_aas = [AA3_TO_AA1[pose.residues[idx].res_name] for idx in movable]
                perm = list(orig_aas)
                for _ in range(8):
                    rng.shuffle(perm)
                    if perm != orig_aas:
                        break
                mut_map = dict(zip(movable, perm, strict=True))
                dec_pose, muts = _apply_mutations_and_repack(
                    pose, mut_map, sfxn=sfxn, repack=repack, repack_radius=repack_radius,
                    seed=step_seed, name=decoy_name,
                )

            elif kind == "surface_shuffle":
                movable = [
                    idx
                    for idx in focus_idx
                    if AA3_TO_AA1[pose.residues[idx].res_name] not in {"P", "G"}
                ]
                if len(movable) < 2:
                    movable = list(focus_idx)
                orig_aas = [AA3_TO_AA1[pose.residues[idx].res_name] for idx in movable]
                perm = list(orig_aas)
                for _ in range(8):
                    rng.shuffle(perm)
                    if perm != orig_aas:
                        break
                mut_map = dict(zip(movable, perm, strict=True))
                dec_pose, muts = _apply_mutations_and_repack(
                    pose, mut_map, sfxn=sfxn, repack=repack, repack_radius=repack_radius,
                    seed=step_seed, name=decoy_name,
                )

            elif kind == "chain_reverse":
                # Reverse residue sequence within each target chain (skipping PRO/GLY if multi-rep
                # adds a slight cyclic shift so n_per_kind > 1 yields distinct decoys).
                mut_map = {}
                for ch in t_chains:
                    ch_mask = ChainSelector([ch]).apply(pose)
                    ch_idx = [
                        idx
                        for idx in _canonical_protein_indices(pose, ch_mask, skip_indices=disulf_indices)
                        if AA3_TO_AA1[pose.residues[idx].res_name] not in {"P", "G"}
                    ]
                    if len(ch_idx) < 2:
                        continue
                    rev_aas = [AA3_TO_AA1[pose.residues[idx].res_name] for idx in reversed(ch_idx)]
                    if rep_i > 0:
                        shift = (rep_i * 3) % len(rev_aas)
                        rev_aas = rev_aas[shift:] + rev_aas[:shift]
                    for idx, aa in zip(ch_idx, rev_aas, strict=True):
                        mut_map[idx] = aa
                dec_pose, muts = _apply_mutations_and_repack(
                    pose, mut_map, sfxn=sfxn, repack=repack, repack_radius=repack_radius,
                    seed=step_seed, name=decoy_name,
                )

            elif kind == "greasy_interface":
                # Replace interface/surface polar & charged residues with bulky hydrophobics.
                polar_sites = [
                    idx
                    for idx in focus_idx
                    if AA3_TO_AA1[pose.residues[idx].res_name] in _POLAR_OR_CHARGED
                ]
                if not polar_sites:
                    polar_sites = [
                        idx
                        for idx in focus_idx
                        if AA3_TO_AA1[pose.residues[idx].res_name] not in {"P", "G"}
                    ]
                # Mutate up to 60% (at least 3) polar interface sites to hydrophobic grease
                n_mut = min(len(polar_sites), max(3, int(np.ceil(0.6 * len(polar_sites)))))
                chosen = rng.choice(polar_sites, size=n_mut, replace=False).tolist()
                mut_map = {
                    int(idx): str(rng.choice(_GREASY_AAS))
                    for idx in chosen
                }
                dec_pose, muts = _apply_mutations_and_repack(
                    pose, mut_map, sfxn=sfxn, repack=repack, repack_radius=repack_radius,
                    seed=step_seed, name=decoy_name,
                )

            elif kind == "charge_swap":
                # Invert interface/surface formal charges (K/R/H <-> D/E).
                mut_map = {}
                for idx in focus_idx:
                    aa = AA3_TO_AA1[pose.residues[idx].res_name]
                    if aa in _POS_TO_NEG:
                        mut_map[idx] = _POS_TO_NEG[aa]
                    elif aa in _NEG_TO_POS:
                        mut_map[idx] = _NEG_TO_POS[aa]
                # If no charged residues in focus region, introduce clashing like-charges on polar sites
                if not mut_map:
                    polar_sites = [
                        idx
                        for idx in focus_idx
                        if AA3_TO_AA1[pose.residues[idx].res_name] in _POLAR_OR_CHARGED
                    ][:4]
                    for idx in polar_sites:
                        mut_map[idx] = "E" if rep_i % 2 == 0 else "R"
                dec_pose, muts = _apply_mutations_and_repack(
                    pose, mut_map, sfxn=sfxn, repack=repack, repack_radius=repack_radius,
                    seed=step_seed, name=decoy_name,
                )

            elif kind == "rigid_body":
                if interface is None or chains_a is None or chains_b is None:
                    raise ValueError(
                        "Decoy kind 'rigid_body' requires `interface` (e.g. 'E_I') on a multi-chain complex."
                    )
                # Large rigid-body rotation + tangential/normal perturbation to produce non-native pose
                # while keeping chains near contact (then repack interface to eliminate trivial clashes).
                rot_mover = RigidBodyPerturbMover(
                    ChainSelector(list(t_chains)),
                    translation_std=rigid_body_translation_A,
                    rotation_deg=rigid_body_rotation_deg,
                    seed=step_seed,
                )
                dec_pose = rot_mover.apply(pose)
                if repack:
                    new_iface = InterfaceSelector(
                        ChainSelector(chains_a), ChainSelector(chains_b), cutoff=interface_cutoff
                    ).apply(dec_pose)
                    if np.any(new_iface):
                        idx_sel = ResidueIndexSelector(np.flatnonzero(new_iface).tolist())
                        dec_pose = PackRotamersMover(
                            sfxn,
                            task_spec=TaskSpec(repack_selector=idx_sel),
                            seed=step_seed + 1,
                        ).apply(dec_pose)
                dec_pose.name = decoy_name
                muts = ()
            else:
                raise ValueError(f"Unhandled decoy kind {kind!r}.")

            dq_val: float | None = None
            if interface is not None:
                try:
                    dq_val = float(compute_dockq(dec_pose, pose, interface).dockq)
                except Exception:
                    dq_val = None
            try:
                ca_rmsd: float | None = float(compute_rmsd(dec_pose, pose, atom_names=("CA",)))
            except Exception:
                ca_rmsd = None

            decoys.append(
                GeneratedDecoy(
                    pose=dec_pose,
                    kind=kind,
                    parent_name=pose.name,
                    parent_sha256=parent_sha,
                    target_chains=t_chains,
                    mutations=muts,
                    n_mutations=len(muts),
                    dockq_to_native=dq_val,
                    ca_rmsd_to_native=ca_rmsd,
                    metadata={"seed": step_seed, "repacked": repack},
                )
            )

    return decoys
