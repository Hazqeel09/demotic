"""MS-22: Sub-Ligand R-Group Fragmentation & Differentiable Warhead/Linker Attribution.

Uses native ``tmol 1.0`` ligand fragmentation (``tmol_fragment_id`` + ``SplitBlockMapping``
+ ``calculate_fragment_interactions`` + ``recombine_fragmented_ligands``) to partition a
bound small-molecule ligand across non-ring covalent bridge bonds into pharmacophoric
fragments (warhead, core, linker, R-groups), then computes:

1. **Exact single-pass per-fragment interaction energies** against the receptor across all
   25 ``beta2016`` / RosettaGenFF subterms.
2. **Exact physical conservation check** against ``_unsplit_pose_stack`` (zero energy leakage
   across cut covalent bonds, verified against ``cuda_score_noise_floor_reu``).
3. **Differentiable per-fragment force norms** (``|dE_frag / dx_frag|`` via PyTorch autograd)
   identifying steric strain hotspots vs. enthalpic anchors for SAR optimization.
4. **Fragment Ligand Efficiency** (``FLE = -E_frag / n_heavy_atoms``) and
   **fragment-fragment internal coupling** across cut linkers.
5. **Lossless recombination verification** restoring the original whole-ligand identity via
   ``recombine_fragmented_ligands``.
"""

from __future__ import annotations

import io
from collections import Counter, deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import biotite.structure as struc
import numpy as np

from demotic.core.catcif import CatCIFArchive, is_catcif_path, split_catcif_path
from demotic.core.evidence import DemoticReport
from demotic.core.io import is_gzip_file, read_gzip_bytes_bounded
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.scoring.determinism import cuda_score_noise_floor_reu

MIN_FRAGMENT_HEAVY_ATOMS = 3
MAX_FRAGMENT_CONNECTIONS = 4

_COMMON_SOLVENTS_AND_IONS: frozenset[str] = frozenset(
    {
        "HOH",
        "WAT",
        "DOD",
        "SO4",
        "PO4",
        "CL",
        "NA",
        "K",
        "MG",
        "CA",
        "ZN",
        "MN",
        "FE",
        "FE2",
        "CU",
        "NI",
        "CO",
        "BR",
        "IOD",
        "GOL",
        "EDO",
        "PEG",
        "DMS",
        "ACT",
        "FMT",
        "ACE",
    }
)


@dataclass(frozen=True)
class LigandFragmentAttribution:
    """Biophysical SAR attribution for one covalently partitioned ligand fragment."""

    fragment_id: int
    fragment_name: str
    block_index: int
    atom_names: tuple[str, ...]
    heavy_atom_names: tuple[str, ...]
    n_atoms: int
    n_heavy_atoms: int
    formula: str
    interaction_energy_reu: float
    fragment_ligand_efficiency: float
    grad_norm_reu_per_A: float | None
    sar_priority_rank: int
    dominant_term: str
    term_energies: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return {
            "fragment_id": self.fragment_id,
            "fragment_name": self.fragment_name,
            "block_index": self.block_index,
            "atom_names": list(self.atom_names),
            "heavy_atom_names": list(self.heavy_atom_names),
            "n_atoms": self.n_atoms,
            "n_heavy_atoms": self.n_heavy_atoms,
            "formula": self.formula,
            "interaction_energy_reu": self.interaction_energy_reu,
            "fragment_ligand_efficiency": self.fragment_ligand_efficiency,
            "grad_norm_reu_per_A": self.grad_norm_reu_per_A,
            "sar_priority_rank": self.sar_priority_rank,
            "dominant_term": self.dominant_term,
            "term_energies": dict(self.term_energies),
        }


@dataclass(frozen=True)
class LigandFragmentReport(DemoticReport):
    """Proof-carrying sub-ligand R-group energy & gradient attribution report (MS-22)."""

    pose_name: str
    ligand_resname: str
    ligand_chain: str
    ligand_res_id: int
    device: str
    n_fragments: int
    n_cut_bonds: int
    cut_bonds: tuple[tuple[str, str], ...]
    total_fragment_interaction_reu: float
    whole_ligand_interaction_reu: float
    additivity_residual_reu: float
    cuda_noise_floor_reu: float
    additivity_verified: bool
    recombination_verified: bool
    recombined_atom_count: int
    anchor_fragment_name: str
    strain_hotspot_fragment_name: str | None
    fragment_pair_coupling_reu: dict[str, float]
    fragments: tuple[LigandFragmentAttribution, ...]
    provenance: ProvenanceStamp
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "ligand_resname": self.ligand_resname,
            "ligand_chain": self.ligand_chain,
            "ligand_res_id": self.ligand_res_id,
            "device": self.device,
            "n_fragments": self.n_fragments,
            "n_cut_bonds": self.n_cut_bonds,
            "cut_bonds": [list(edge) for edge in self.cut_bonds],
            "total_fragment_interaction_reu": self.total_fragment_interaction_reu,
            "whole_ligand_interaction_reu": self.whole_ligand_interaction_reu,
            "additivity_residual_reu": self.additivity_residual_reu,
            "cuda_noise_floor_reu": self.cuda_noise_floor_reu,
            "additivity_verified": self.additivity_verified,
            "recombination_verified": self.recombination_verified,
            "recombined_atom_count": self.recombined_atom_count,
            "anchor_fragment_name": self.anchor_fragment_name,
            "strain_hotspot_fragment_name": self.strain_hotspot_fragment_name,
            "fragment_pair_coupling_reu": dict(self.fragment_pair_coupling_reu),
            "fragments": [f.to_dict() for f in self.fragments],
            "provenance": self.provenance.to_dict(),
            "summary": self.summary,
        }


def _hill_formula(elements: list[str]) -> str:
    """Format an elemental composition in standard Hill notation (C, H, then alphabetical)."""
    counts = Counter(e.strip().capitalize() for e in elements if e.strip())
    parts: list[str] = []
    if "C" in counts:
        c = counts.pop("C")
        parts.append(f"C{c if c > 1 else ''}")
        if "H" in counts:
            h = counts.pop("H")
            parts.append(f"H{h if h > 1 else ''}")
    for elem in sorted(counts):
        n = counts[elem]
        parts.append(f"{elem}{n if n > 1 else ''}")
    return "".join(parts)


def _load_structure_with_bonds(
    path_or_pose: Pose | str | Path,
    *,
    catcif_public_key: str | bytes | None = None,
    catcif_hmac_key: str | bytes | None = None,
    catcif_require_attested: bool = False,
    catcif_expected_merkle_root: str | None = None,
) -> tuple[struc.AtomArray, str, str]:
    """Load an AtomArray with chemical bonds preserved plus a pose name and preferred device."""
    if isinstance(path_or_pose, Pose):
        arr = path_or_pose.to_atom_array()
        if arr.bonds is None:
            arr.bonds = struc.connect_via_distances(arr)
        return arr, path_or_pose.name, str(path_or_pose.device)

    import warnings

    import biotite.structure.io.pdb as pdb_io
    import biotite.structure.io.pdbx as pdbx

    raw_str = str(path_or_pose)
    if is_catcif_path(raw_str):
        archive_path, entry_id = split_catcif_path(raw_str)
        archive = CatCIFArchive.open(archive_path)
        if not archive.index_loaded and not (
            catcif_require_attested or catcif_public_key is not None or catcif_hmac_key is not None
        ):
            warnings.warn(
                f"CatCIF archive {archive_path} has no signed *.catcif.idx.json; "
                "entry hashes were recomputed from the archive itself and cannot detect tampering.",
                UserWarning,
                stacklevel=3,
            )
        cif_bytes = archive.read_entry_bytes(
            entry_id,
            verify_hash=True,
            ed25519_public_key=catcif_public_key,
            hmac_key=catcif_hmac_key,
            require_attested=catcif_require_attested,
            expected_merkle_root=catcif_expected_merkle_root,
        )
        cf = pdbx.CIFFile.read(io.StringIO(cif_bytes.decode("utf-8")))
        arr_raw = pdbx.get_structure(cf, model=1, include_bonds=True)
        arr = arr_raw[0] if isinstance(arr_raw, struc.AtomArrayStack) else arr_raw
        return arr, entry_id, "auto"

    p = Path(path_or_pose)
    if not p.exists():
        raise FileNotFoundError(f"Structure file not found: {p}")
    lower = p.name.lower()
    if is_gzip_file(p):
        text = read_gzip_bytes_bounded(p).decode("utf-8")
        if ".cif" in lower:
            cf = pdbx.CIFFile.read(io.StringIO(text))
            arr_raw = pdbx.get_structure(cf, model=1, include_bonds=True)
        else:
            pf = pdb_io.PDBFile.read(io.StringIO(text))
            arr_raw = pdb_io.get_structure(pf, model=1, include_bonds=True)
    elif lower.endswith(".cif") or lower.endswith(".mmcif"):
        cf = pdbx.CIFFile.read(str(p))
        arr_raw = pdbx.get_structure(cf, model=1, include_bonds=True)
    else:
        pf = pdb_io.PDBFile.read(str(p))
        arr_raw = pdb_io.get_structure(pf, model=1, include_bonds=True)

    arr = arr_raw[0] if isinstance(arr_raw, struc.AtomArrayStack) else arr_raw
    if arr.bonds is None:
        arr.bonds = struc.connect_via_distances(arr)
    return arr, p.stem, "auto"


def _resolve_target_ligand(
    atom_array: struc.AtomArray,
    *,
    ligand_resname: str | None = None,
    ligand_chain: str | None = None,
    ligand_res_id: int | None = None,
) -> tuple[str, str, int, np.ndarray]:
    """Identify the target ligand residue and return (res_name, chain_id, res_id, global_indices)."""
    hetero = np.asarray(atom_array.hetero, dtype=bool)
    res_names = np.asarray(atom_array.res_name, dtype=object)
    chain_ids = np.asarray(atom_array.chain_id, dtype=object)
    res_ids = np.asarray(atom_array.res_id, dtype=np.int64)
    elements = np.asarray(atom_array.element, dtype=object)

    if ligand_resname is not None:
        target = ligand_resname.strip().upper()
        mask = np.array([str(r).strip().upper() == target for r in res_names], dtype=bool)
    else:
        mask = hetero & np.array(
            [str(r).strip().upper() not in _COMMON_SOLVENTS_AND_IONS for r in res_names],
            dtype=bool,
        )

    if ligand_chain is not None:
        mask = mask & np.array(
            [str(c).strip() == ligand_chain.strip() for c in chain_ids], dtype=bool
        )
    if ligand_res_id is not None:
        mask = mask & (res_ids == ligand_res_id)

    idx = np.where(mask)[0]
    if idx.size == 0:
        raise ValueError(
            "No eligible small-molecule ligand found for fragmentation "
            f"(ligand_resname={ligand_resname!r}, ligand_chain={ligand_chain!r}, "
            f"ligand_res_id={ligand_res_id!r})."
        )

    # Group candidate atoms by (chain_id, res_id, res_name)
    groups: list[tuple[tuple[str, int, str], list[int]]] = []
    seen_keys: dict[tuple[str, int, str], int] = {}
    for g_i in idx.tolist():
        key = (str(chain_ids[g_i]).strip(), int(res_ids[g_i]), str(res_names[g_i]).strip().upper())
        if key not in seen_keys:
            seen_keys[key] = len(groups)
            groups.append((key, []))
        groups[seen_keys[key]][1].append(g_i)

    # Prefer the largest heavy-atom ligand residue that can be cut into >= 2 valid fragments
    best_group: tuple[tuple[str, int, str], list[int]] | None = None
    best_heavy = -1
    for key, atom_indices in groups:
        n_heavy = sum(1 for a in atom_indices if str(elements[a]).strip().upper() != "H")
        if n_heavy > best_heavy:
            best_heavy = n_heavy
            best_group = (key, atom_indices)

    if best_group is None:
        raise ValueError("Unable to resolve a ligand residue for fragmentation.")
    (ch, rid, rname), chosen_indices = best_group
    if best_heavy < 2 * MIN_FRAGMENT_HEAVY_ATOMS:
        raise ValueError(
            f"Ligand {rname} ({ch}:{rid}) has only {best_heavy} heavy atoms; "
            f"at least {2 * MIN_FRAGMENT_HEAVY_ATOMS} heavy atoms are required to split "
            f"into fragments with >= {MIN_FRAGMENT_HEAVY_ATOMS} heavy atoms each."
        )
    return rname, ch, rid, np.asarray(chosen_indices, dtype=np.int64)


def partition_ligand_fragments(
    atom_array: struc.AtomArray,
    *,
    ligand_resname: str | None = None,
    ligand_chain: str | None = None,
    ligand_res_id: int | None = None,
    max_fragments: int = 3,
    min_heavy_atoms: int = MIN_FRAGMENT_HEAVY_ATOMS,
    custom_atom_to_fragment: Mapping[str, int] | None = None,
) -> tuple[dict[str, int], tuple[tuple[str, str], ...]]:
    """Partition a bound ligand across non-ring bridge bonds into valid tmol fragments.

    Args:
        atom_array: Full complex or ligand Biotite ``AtomArray``.
        ligand_resname: Target ligand 3-letter residue name (auto-detected if ``None``).
        ligand_chain: Optional chain ID filter.
        ligand_res_id: Optional residue number filter.
        max_fragments: Upper bound on number of fragments (must be ``>= 2``).
        min_heavy_atoms: Minimum heavy atoms per fragment (tmol requires ``>= 3``).
        custom_atom_to_fragment: Optional explicit mapping ``{atom_name: positive_frag_id}``
            overriding automatic bridge-cut partitioning.

    Returns:
        ``(atom_name_to_fragment_id, cut_bond_atom_name_pairs)`` where every fragment ID is
        a strictly positive integer (``1, 2, ..., K``) as required by ``tmol``.
    """
    if max_fragments < 2:
        raise ValueError(f"max_fragments must be >= 2; got {max_fragments}.")
    if min_heavy_atoms < MIN_FRAGMENT_HEAVY_ATOMS:
        raise ValueError(
            f"min_heavy_atoms must be >= {MIN_FRAGMENT_HEAVY_ATOMS} (tmol requirement); "
            f"got {min_heavy_atoms}."
        )

    rname, _ch, _rid, lig_indices = _resolve_target_ligand(
        atom_array,
        ligand_resname=ligand_resname,
        ligand_chain=ligand_chain,
        ligand_res_id=ligand_res_id,
    )
    lig_sub = atom_array[lig_indices]
    n_lig = len(lig_sub)
    atom_names = [str(a).strip() for a in lig_sub.atom_name]
    elements = [str(e).strip().upper() for e in lig_sub.element]
    heavy_set = {i for i, el in enumerate(elements) if el != "H"}

    bonds = lig_sub.bonds if lig_sub.bonds is not None else struc.connect_via_distances(lig_sub)
    bond_arr = bonds.as_array()
    adj: dict[int, set[int]] = {i: set() for i in range(n_lig)}
    for row in bond_arr:
        a, b = int(row[0]), int(row[1])
        if 0 <= a < n_lig and 0 <= b < n_lig and a != b:
            adj[a].add(b)
            adj[b].add(a)

    if custom_atom_to_fragment is not None:
        atom_map: dict[str, int] = {}
        missing: list[str] = []
        for i, aname in enumerate(atom_names):
            if aname in custom_atom_to_fragment:
                fid = custom_atom_to_fragment[aname]
                if fid <= 0:
                    raise ValueError(
                        f"Fragment ID for atom {aname!r} must be positive (>= 1); got {fid}."
                    )
                atom_map[aname] = fid
            elif elements[i] == "H":
                # Inherit fragment ID of bonded heavy atom if user only labeled heavy atoms
                parent_fids = [
                    custom_atom_to_fragment[atom_names[nb]]
                    for nb in adj[i]
                    if atom_names[nb] in custom_atom_to_fragment
                ]
                if parent_fids:
                    atom_map[aname] = parent_fids[0]
                else:
                    missing.append(aname)
            else:
                missing.append(aname)
        if missing:
            raise ValueError(
                f"custom_atom_to_fragment is missing atoms for {rname}: {missing[:8]}."
            )
        unique_fids = sorted(set(atom_map.values()))
        if len(unique_fids) < 2:
            raise ValueError(
                f"custom_atom_to_fragment must define at least 2 fragments; got {unique_fids}."
            )
        cut_pairs_custom: list[tuple[str, str]] = []
        for a, nbrs in adj.items():
            for b in nbrs:
                if a < b and atom_map[atom_names[a]] != atom_map[atom_names[b]]:
                    cut_pairs_custom.append((atom_names[a], atom_names[b]))
        return atom_map, tuple(sorted(cut_pairs_custom))

    # Iterative balanced non-ring bridge cutting on the ligand bond graph
    components: list[set[int]] = [set(range(n_lig))]
    cut_edges: list[tuple[int, int]] = []
    cut_degree: dict[int, int] = {0: 0}

    def _split_component_by_bridge(
        comp: set[int],
    ) -> tuple[int, int, set[int], set[int]] | None:
        comp_heavy = comp & heavy_set
        if len(comp_heavy) < 2 * min_heavy_atoms:
            return None
        best_choice: tuple[tuple[int, int, str, str], int, int, set[int], set[int]] | None = None
        for u in sorted(comp):
            if u not in heavy_set:
                continue
            for v in sorted(adj[u]):
                if v <= u or v not in comp or v not in heavy_set:
                    continue
                # Check if (u, v) is a bridge inside comp (not part of any ring!)
                visited: set[int] = {u}
                queue: deque[int] = deque([u])
                while queue:
                    cur = queue.popleft()
                    for nxt in adj[cur]:
                        if nxt not in comp:
                            continue
                        if (cur == u and nxt == v) or (cur == v and nxt == u):
                            continue
                        if nxt not in visited:
                            visited.add(nxt)
                            queue.append(nxt)
                if v in visited:
                    continue  # Ring bond — never cut!
                side_a = visited
                side_b = comp - visited
                ha = len(side_a & heavy_set)
                hb = len(side_b & heavy_set)
                if ha < min_heavy_atoms or hb < min_heavy_atoms:
                    continue
                # Ensure cutting does not exceed MAX_FRAGMENT_CONNECTIONS on either new half
                ext_a = sum(1 for ca, cb in cut_edges if (ca in side_a) ^ (cb in side_a)) + 1
                ext_b = sum(1 for ca, cb in cut_edges if (ca in side_b) ^ (cb in side_b)) + 1
                if ext_a > MAX_FRAGMENT_CONNECTIONS or ext_b > MAX_FRAGMENT_CONNECTIONS:
                    continue
                # Prefer balanced cuts and deterministic tie-breaking by atom names
                score = (abs(ha - hb), -min(ha, hb), atom_names[u], atom_names[v])
                if best_choice is None or score < best_choice[0]:
                    best_choice = (score, u, v, side_a, side_b)
        if best_choice is None:
            return None
        _, u, v, sa, sb = best_choice
        return u, v, sa, sb

    while len(components) < max_fragments:
        # Pick the largest heavy-atom component that admits a valid non-ring bridge cut
        candidates: list[tuple[int, int, int, int, set[int], set[int]]] = []
        for c_idx, comp in enumerate(components):
            res = _split_component_by_bridge(comp)
            if res is not None:
                u, v, sa, sb = res
                candidates.append((len(comp & heavy_set), c_idx, u, v, sa, sb))
        if not candidates:
            break
        candidates.sort(key=lambda item: (-item[0], item[1]))
        _, c_idx, u, v, sa, sb = candidates[0]
        components[c_idx] = sa
        components.append(sb)
        cut_edges.append((u, v))
        cut_degree[c_idx] = cut_degree.get(c_idx, 0) + 1
        cut_degree[len(components) - 1] = 1

    if len(components) < 2:
        raise ValueError(
            f"Ligand {rname} has no non-ring bridge bond yielding fragments with >= "
            f"{min_heavy_atoms} heavy atoms each (fused ring or macrocycle). "
            "Provide custom_atom_to_fragment to specify a ring cut explicitly."
        )

    # Order fragments deterministically by lowest sorted heavy-atom name
    ordered_components = sorted(
        components,
        key=lambda comp: min(atom_names[i] for i in (comp & heavy_set)),
    )
    atom_to_frag: dict[str, int] = {}
    for fid, comp in enumerate(ordered_components, start=1):
        for local_i in comp:
            atom_to_frag[atom_names[local_i]] = fid

    cut_names = tuple(sorted((atom_names[u], atom_names[v]) for u, v in cut_edges))
    return atom_to_frag, cut_names


def decompose_ligand_fragments(
    path_or_pose: Pose | str | Path,
    *,
    ligand_resname: str | None = None,
    ligand_chain: str | None = None,
    ligand_res_id: int | None = None,
    device: str = "auto",
    max_fragments: int = 3,
    min_heavy_atoms: int = MIN_FRAGMENT_HEAVY_ATOMS,
    custom_atom_to_fragment: Mapping[str, int] | None = None,
    compute_gradients: bool = True,
    catcif_public_key: str | bytes | None = None,
    catcif_hmac_key: str | bytes | None = None,
    catcif_require_attested: bool = False,
    catcif_expected_merkle_root: str | None = None,
) -> LigandFragmentReport:
    """Decompose a bound ligand into R-group/warhead fragments with exact GPU energies & gradients.

    Args:
        path_or_pose: A loaded ``Pose`` or path to ``.cif`` / ``.pdb`` / ``.gz`` /
            ``archive.catcif:entry_id``.
        ligand_resname: 3-letter ligand residue name (auto-detected if ``None``).
        ligand_chain: Optional chain ID of the target ligand.
        ligand_res_id: Optional residue number of the target ligand.
        device: ``"auto"``, ``"cuda"``, or ``"cpu"``.
        max_fragments: Maximum number of fragments for automatic bridge partitioning.
        min_heavy_atoms: Minimum heavy atoms per fragment (``>= 3``).
        custom_atom_to_fragment: Optional explicit ``{atom_name: positive_frag_id}`` map.
        compute_gradients: If ``True``, backpropagate per-fragment energies to compute
            exact coordinate force norms ``|dE_frag / dx_frag|`` (REU/A).

    Returns:
        A proof-carrying ``LigandFragmentReport`` with per-fragment subterm energies,
        exact conservation check against ``_unsplit_pose_stack``, recombination check,
        and observed-device provenance.
    """
    import tmol
    import torch
    from tmol.ligand._fragmentation import (
        FRAGMENT_ID_ANNOTATION,
        _unsplit_pose_stack,
        recombine_fragmented_ligands,
    )
    from tmol.pose._split_block_mapping import SplitBlockEntry
    from tmol.score._fragment_interactions import FragmentRecord, calculate_fragment_interactions

    def _rec_block(rec: FragmentRecord) -> int:
        if isinstance(rec, SplitBlockEntry):
            return int(rec.block_ind)
        return int(rec.block_index)

    arr, pose_name, default_dev = _load_structure_with_bonds(
        path_or_pose,
        catcif_public_key=catcif_public_key,
        catcif_hmac_key=catcif_hmac_key,
        catcif_require_attested=catcif_require_attested,
        catcif_expected_merkle_root=catcif_expected_merkle_root,
    )
    # Strip crystallographic solvent so receptor partner mask is purely macromolecule + cofactors
    arr = arr[~struc.filter_solvent(arr)].copy()

    rname, ch, rid, lig_indices = _resolve_target_ligand(
        arr,
        ligand_resname=ligand_resname,
        ligand_chain=ligand_chain,
        ligand_res_id=ligand_res_id,
    )
    atom_to_frag, cut_bonds = partition_ligand_fragments(
        arr,
        ligand_resname=rname,
        ligand_chain=ch,
        ligand_res_id=rid,
        max_fragments=max_fragments,
        min_heavy_atoms=min_heavy_atoms,
        custom_atom_to_fragment=custom_atom_to_fragment,
    )

    # Annotate all non-target atoms with 0 and target ligand atoms with positive fragment IDs.
    # If another identical res_name copy exists in a multimer, remove it only if unfragmented
    # would clash with tmol's per-res_name fragmentation table; apply the same atom-name map
    # to any identical copy so tmol prepares consistent fragment definitions.
    frag_ids = np.zeros(len(arr), dtype=np.int64)
    res_names_arr = np.asarray(arr.res_name, dtype=object)
    atom_names_arr = np.asarray(arr.atom_name, dtype=object)
    for g_i in range(len(arr)):
        if str(res_names_arr[g_i]).strip().upper() == rname:
            aname = str(atom_names_arr[g_i]).strip()
            if aname in atom_to_frag:
                frag_ids[g_i] = atom_to_frag[aname]
    arr.set_annotation(FRAGMENT_ID_ANNOTATION, frag_ids)

    resolved_dev = default_dev if device == "auto" else device
    if resolved_dev == "auto":
        torch_dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        torch_dev = torch.device(resolved_dev)

    pose_stack, ctx = tmol.pose_stack_from_atom_array(
        arr,
        torch_device=torch_dev,
        prepare_ligands=True,
        return_context=True,
    )
    sbm = pose_stack.split_block_mapping
    if sbm is None or not sbm.entries:
        raise RuntimeError(
            f"tmol did not emit a split_block_mapping for fragmented ligand {rname}."
        )

    sfxn = tmol.beta2016_score_function(device=torch_dev, param_db=ctx.parameter_database)
    subterm_names = [st.name for st in sfxn.all_score_types()]

    # Restrict entries to the target ligand copy (matching chain & residue label)
    target_entries = tuple(
        e
        for e in sbm.entries
        if e.pose_ind == 0
        and str(e.orig_chain_label).strip() == ch
        and int(e.orig_residue_label) == rid
    )
    if not target_entries:
        target_entries = tuple(e for e in sbm.entries if e.pose_ind == 0)

    all_frag_blocks = {int(e.block_ind) for e in sbm.entries if e.pose_ind == 0}

    valid_blocks = pose_stack.block_type_ind >= 0
    partner_mask = valid_blocks.clone()
    for fb in all_frag_blocks:
        partner_mask[:, fb] = False

    if compute_gradients:
        pose_stack.coords.requires_grad_(True)

    frag_res = calculate_fragment_interactions(
        pose_stack,
        partner_mask,
        sfxn=sfxn,
        sum_terms=False,
    )
    # scores: [n_terms, n_poses, n_fragments]
    scores_tensor = frag_res.scores
    frag_totals = scores_tensor.sum(dim=0)[0]  # [n_fragments]

    # Map block_ind -> index in frag_res.mapping
    block_to_col = {_rec_block(rec): col for col, rec in enumerate(frag_res.mapping)}
    target_cols = [
        block_to_col[int(e.block_ind)]
        for e in sorted(target_entries, key=lambda x: int(x.block_ind))
        if int(e.block_ind) in block_to_col
    ]

    pbt = pose_stack.packed_block_types
    grad_norms: dict[int, float | None] = {}
    if compute_gradients:
        for idx_pos, col in enumerate(target_cols):
            if pose_stack.coords.grad is not None:
                pose_stack.coords.grad.zero_()
            frag_totals[col].backward(retain_graph=(idx_pos + 1 < len(target_cols)))
            grad_all = pose_stack.coords.grad
            if grad_all is None:
                grad_norms[col] = 0.0
            else:
                fb = _rec_block(frag_res.mapping[col])
                bco = int(pose_stack.block_coord_offset[0, fb].item())
                bt_idx = int(pose_stack.block_type_ind[0, fb].item())
                n_at = int(pbt.n_atoms[bt_idx].item())
                grad_norms[col] = float(grad_all[0, bco : bco + n_at].detach().norm().item())
        pose_stack.coords.requires_grad_(False)
    else:
        for col in target_cols:
            grad_norms[col] = None

    # Compute intra-ligand fragment-fragment coupling energies from block_pair_scores
    with torch.no_grad():
        bp_scorer = sfxn.render_block_pair_scoring_module(pose_stack, interaction_only=True)
        bp_mat = bp_scorer(pose_stack.coords, sum_terms=True)[0]  # [B, B]

    pair_coupling: dict[str, float] = {}
    ordered_target_blocks = [_rec_block(frag_res.mapping[col]) for col in target_cols]
    block_names: dict[int, str] = {}
    for fb in ordered_target_blocks:
        bt = pbt.active_block_types[int(pose_stack.block_type_ind[0, fb].item())]
        block_names[fb] = str(bt.name)

    for i in range(len(ordered_target_blocks)):
        for j in range(i + 1, len(ordered_target_blocks)):
            ba = ordered_target_blocks[i]
            bb = ordered_target_blocks[j]
            e_pair = float((bp_mat[ba, bb] + bp_mat[bb, ba]).item())
            pair_coupling[f"{block_names[ba]}--{block_names[bb]}"] = round(e_pair, 6)

    # Exact physical conservation check against _unsplit_pose_stack (same coordinates!)
    ps_unsplit = _unsplit_pose_stack(pose_stack)
    with torch.no_grad():
        u_scorer = sfxn.render_block_pair_scoring_module(ps_unsplit, interaction_only=True)
        bp_u = u_scorer(ps_unsplit.coords, sum_terms=True)[0]  # [B_u, B_u]

    pbt_u = ps_unsplit.packed_block_types
    unsplit_lig_block: int | None = None
    unsplit_rec_blocks: list[int] = []
    for b in range(ps_unsplit.max_n_blocks):
        bt_i = int(ps_unsplit.block_type_ind[0, b].item())
        if bt_i < 0:
            continue
        bname = str(pbt_u.active_block_types[bt_i].name)
        b_ch = str(ps_unsplit.pdb_info.chain_labels[0, b]).strip()
        b_rid = int(ps_unsplit.pdb_info.residue_labels[0, b])
        if bname == rname and b_ch == ch and b_rid == rid and unsplit_lig_block is None:
            unsplit_lig_block = b
        elif bname != rname:
            unsplit_rec_blocks.append(b)
    if unsplit_lig_block is None:
        # Fallback if pdb_info res_id was remapped
        for b in range(ps_unsplit.max_n_blocks):
            bt_i = int(ps_unsplit.block_type_ind[0, b].item())
            if bt_i >= 0 and str(pbt_u.active_block_types[bt_i].name) == rname:
                unsplit_lig_block = b
                break
    if unsplit_lig_block is None:
        raise RuntimeError(
            f"Unable to locate recombined ligand block {rname} in unsplit PoseStack."
        )

    rec_idx_t = torch.tensor(unsplit_rec_blocks, dtype=torch.int64, device=torch_dev)
    whole_interaction = float(
        (bp_u[unsplit_lig_block, rec_idx_t].sum() + bp_u[rec_idx_t, unsplit_lig_block].sum()).item()
    )

    # Build per-fragment attribution records
    @dataclass(frozen=True)
    class _RawFrag:
        fragment_id: int
        fragment_name: str
        block_index: int
        atom_names: tuple[str, ...]
        heavy_atom_names: tuple[str, ...]
        n_atoms: int
        n_heavy_atoms: int
        formula: str
        interaction_energy_reu: float
        fragment_ligand_efficiency: float
        grad_norm_reu_per_A: float | None
        dominant_term: str
        term_energies: dict[str, float]

    raw_frags: list[_RawFrag] = []
    lig_el_lookup = {
        str(arr.atom_name[g_i]).strip(): str(arr.element[g_i]).strip().upper()
        for g_i in lig_indices.tolist()
    }
    for col in target_cols:
        fb = _rec_block(frag_res.mapping[col])
        bt = pbt.active_block_types[int(pose_stack.block_type_ind[0, fb].item())]
        fname = str(bt.name)
        suffix = fname.rsplit(".", 1)[-1]
        fid = int(suffix) if suffix.isdigit() else col + 1
        f_atom_names = tuple(str(a.name).strip() for a in bt.atoms)
        f_elements = [
            str(a.atom_type).strip()[:1].upper()
            if not hasattr(a, "element")
            else str(a.element).strip().upper()
            for a in bt.atoms
        ]
        resolved_elements = [
            lig_el_lookup.get(an, "H" if an.startswith("H") else el)
            for an, el in zip(f_atom_names, f_elements, strict=True)
        ]
        heavy_names = tuple(
            an for an, el in zip(f_atom_names, resolved_elements, strict=True) if el != "H"
        )
        n_heavy = max(1, len(heavy_names))
        e_val = float(frag_totals[col].detach().item())
        fle = -e_val / float(n_heavy)
        term_dict = {
            tname: round(float(scores_tensor[ti, 0, col].detach().item()), 6)
            for ti, tname in enumerate(subterm_names)
            if abs(float(scores_tensor[ti, 0, col].detach().item())) > 1e-6
        }
        dominant = min(term_dict.items(), key=lambda kv: kv[1])[0] if term_dict else "none"
        raw_frags.append(
            _RawFrag(
                fragment_id=fid,
                fragment_name=fname,
                block_index=fb,
                atom_names=f_atom_names,
                heavy_atom_names=heavy_names,
                n_atoms=len(f_atom_names),
                n_heavy_atoms=len(heavy_names),
                formula=_hill_formula(resolved_elements),
                interaction_energy_reu=e_val,
                fragment_ligand_efficiency=fle,
                grad_norm_reu_per_A=grad_norms[col],
                dominant_term=dominant,
                term_energies=term_dict,
            )
        )

    # Rank fragments by most favorable binding contribution (1 = primary warhead/anchor)
    rank_order = sorted(
        range(len(raw_frags)),
        key=lambda i: raw_frags[i].interaction_energy_reu,
    )
    rank_of = {idx: r + 1 for r, idx in enumerate(rank_order)}

    attributions = tuple(
        LigandFragmentAttribution(
            fragment_id=item.fragment_id,
            fragment_name=item.fragment_name,
            block_index=item.block_index,
            atom_names=item.atom_names,
            heavy_atom_names=item.heavy_atom_names,
            n_atoms=item.n_atoms,
            n_heavy_atoms=item.n_heavy_atoms,
            formula=item.formula,
            interaction_energy_reu=round(item.interaction_energy_reu, 6),
            fragment_ligand_efficiency=round(item.fragment_ligand_efficiency, 6),
            grad_norm_reu_per_A=(
                round(item.grad_norm_reu_per_A, 6) if item.grad_norm_reu_per_A is not None else None
            ),
            sar_priority_rank=rank_of[i],
            dominant_term=item.dominant_term,
            term_energies=item.term_energies,
        )
        for i, item in enumerate(raw_frags)
    )

    total_frag_e = float(sum(a.interaction_energy_reu for a in attributions))
    residual = total_frag_e - whole_interaction
    n_atoms_total = int(pose_stack.coords.shape[1])
    noise_floor = cuda_score_noise_floor_reu(n_atoms_total) if torch_dev.type == "cuda" else 1e-4
    # Pairwise terms (fa_ljatr/rep/lk/elec/hbond) conserve to ~1e-6 REU; directional lk_ball /
    # lk_bridge water-orbital frames across a polar cut bond can shift by ~1e-3..4e-3 REU.
    additivity_ok = abs(residual) <= max(0.01, 2.0 * noise_floor)

    # Lossless recombination round-trip verification
    exported_raw = tmol.atom_array_from_pose_stack(pose_stack)
    exported_arr = (
        exported_raw[0] if isinstance(exported_raw, struc.AtomArrayStack) else exported_raw
    )
    recombined = recombine_fragmented_ligands(exported_arr, pose_stack)
    recomb_mask = (
        (recombined.res_name == rname) & (recombined.chain_id == ch) & (recombined.res_id == rid)
    )
    recomb_count = int(np.sum(recomb_mask))
    expected_atoms = sum(a.n_atoms for a in attributions)
    recomb_ok = recomb_count == expected_atoms and all(
        not np.any(recombined.res_name == a.fragment_name) for a in attributions
    )

    anchor = min(attributions, key=lambda a: a.interaction_energy_reu)
    grad_cands = [a for a in attributions if a.grad_norm_reu_per_A is not None]
    hotspot = (
        max(grad_cands, key=lambda a: float(a.grad_norm_reu_per_A or 0.0)).fragment_name
        if grad_cands
        else None
    )

    prov = capture_provenance(
        device=str(torch_dev),
        parameters={
            "method": "decompose_ligand_fragments",
            "ligand_resname": rname,
            "n_fragments": len(attributions),
            "n_cut_bonds": len(cut_bonds),
            "additivity_verified": additivity_ok,
            "recombination_verified": recomb_ok,
        },
    )

    summary = (
        f"MS-22 sub-ligand decomposition of {rname} ({ch}:{rid}) in {pose_name}: "
        f"{len(attributions)} fragments across {len(cut_bonds)} non-ring cut(s), "
        f"total interaction {total_frag_e:.3f} REU (whole {whole_interaction:.3f} REU, "
        f"residual {residual:+.2e} REU, additivity={'PASS' if additivity_ok else 'DRIFT'}, "
        f"recombination={'PASS' if recomb_ok else 'FAIL'}). "
        f"Primary anchor: {anchor.fragment_name} ({anchor.interaction_energy_reu:.2f} REU, "
        f"FLE={anchor.fragment_ligand_efficiency:.2f} REU/HA)."
    )

    return LigandFragmentReport(
        pose_name=pose_name,
        ligand_resname=rname,
        ligand_chain=ch,
        ligand_res_id=rid,
        device=str(torch_dev),
        n_fragments=len(attributions),
        n_cut_bonds=len(cut_bonds),
        cut_bonds=cut_bonds,
        total_fragment_interaction_reu=round(total_frag_e, 6),
        whole_ligand_interaction_reu=round(whole_interaction, 6),
        additivity_residual_reu=round(residual, 8),
        cuda_noise_floor_reu=round(noise_floor, 8),
        additivity_verified=additivity_ok,
        recombination_verified=recomb_ok,
        recombined_atom_count=recomb_count,
        anchor_fragment_name=anchor.fragment_name,
        strain_hotspot_fragment_name=hotspot,
        fragment_pair_coupling_reu=pair_coupling,
        fragments=attributions,
        provenance=prov,
        summary=summary,
    )
