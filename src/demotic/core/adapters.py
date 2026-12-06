"""Native adapters for Boltz-1 / Boltz-2 / BoltzGen and AlphaFold2 / AlphaFold3 / ColabFold outputs.

Eliminates ad-hoc parsing glue by loading predicted structures alongside their aligned
PAE ``(N, N)`` matrix, normalized pLDDT ``(N,)`` vector (always ``[0, 100]``), and
summary confidence metadata (``iptm``, ``ptm``, ``chain_pair_iptm``) into a single
length-validated ``PredictedComplex`` object.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from demotic.types import DeviceLike

if TYPE_CHECKING:
    from demotic.core.pose import Pose

PredictionSource = Literal["boltz", "alphafold", "chai", "esmfold", "generic"]


@dataclass(frozen=True)
class PredictedComplex:
    """Structure + residue-aligned PAE/pLDDT confidence bundle from Boltz or AlphaFold."""

    pose: Pose
    pae: np.ndarray | None
    plddt: np.ndarray | None
    source: PredictionSource
    iptm: float | None = None
    ptm: float | None = None
    confidence_score: float | None = None
    chain_pair_iptm: dict[str, float] = field(default_factory=dict)
    metadata: dict[str, object] = field(default_factory=dict)

    @property
    def mean_plddt(self) -> float | None:
        if self.plddt is None or len(self.plddt) == 0:
            return None
        return float(np.mean(self.plddt))

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.pose.name,
            "source": self.source,
            "chains": list(self.pose.chains),
            "n_residues": self.pose.n_residues,
            "has_pae": self.pae is not None,
            "pae_shape": list(self.pae.shape) if self.pae is not None else None,
            "has_plddt": self.plddt is not None,
            "mean_plddt": None if self.mean_plddt is None else round(self.mean_plddt, 3),
            "iptm": None if self.iptm is None else round(self.iptm, 4),
            "ptm": None if self.ptm is None else round(self.ptm, 4),
            "confidence_score": (
                None if self.confidence_score is None else round(self.confidence_score, 4)
            ),
            "chain_pair_iptm": dict(self.chain_pair_iptm),
            "metadata": dict(self.metadata),
        }


def _normalize_plddt(arr: np.ndarray) -> np.ndarray:
    """Normalize pLDDT to [0, 100] (auto-detects Boltz [0, 1] vs AlphaFold [0, 100] scale)."""
    a = np.asarray(arr, dtype=np.float64).reshape(-1)
    if len(a) > 0 and float(np.nanmax(a)) <= 1.0 + 1e-6:
        a = a * 100.0
    return a


def _extract_pae_from_npz(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        for key in ("pae", "predicted_aligned_error", "arr_0"):
            if key in z:
                mat = np.asarray(z[key], dtype=np.float64)
                if mat.ndim == 3 and mat.shape[0] == 1:
                    mat = mat[0]
                if mat.ndim == 2:
                    return mat
        raise ValueError(f"No 2D PAE array found in {path} (available keys: {list(z.keys())}).")


def _extract_plddt_from_npz(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as z:
        for key in ("plddt", "pLDDT", "atom_plddts", "arr_0"):
            if key in z:
                arr = np.asarray(z[key], dtype=np.float64)
                if arr.ndim == 2 and arr.shape[0] == 1:
                    arr = arr[0]
                return _normalize_plddt(arr)
        raise ValueError(f"No pLDDT array found in {path} (available keys: {list(z.keys())}).")


def _reduce_atom_plddt_to_residue(pose: Pose, raw_plddt: np.ndarray) -> np.ndarray:
    """If pLDDT is per-atom (e.g. AF3 ``atom_plddts``), average onto pose residues."""
    n_res = pose.n_residues
    if len(raw_plddt) == n_res:
        return raw_plddt
    arr = pose.to_atom_array()
    # Try matching heavy-atom count or all-atom count
    heavy_mask = ~np.isin(arr.element, ["H", "D"])
    n_heavy = int(np.sum(heavy_mask))
    if len(raw_plddt) == len(arr):
        sub_arr = arr
    elif len(raw_plddt) == n_heavy:
        sub_arr = arr[heavy_mask]
    else:
        raise ValueError(
            f"pLDDT length ({len(raw_plddt)}) does not match pose residue count ({n_res}), "
            f"heavy-atom count ({n_heavy}), or all-atom count ({len(arr)})."
        )

    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in pose.residues}
    sums = np.zeros(n_res, dtype=np.float64)
    counts = np.zeros(n_res, dtype=np.int64)
    for val, ch, rnum, ic in zip(
        raw_plddt, sub_arr.chain_id, sub_arr.res_id, sub_arr.ins_code, strict=True
    ):
        idx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if idx is not None:
            sums[idx] += float(val)
            counts[idx] += 1
    out = np.zeros(n_res, dtype=np.float64)
    valid = counts > 0
    out[valid] = sums[valid] / counts[valid]
    return out


def _validate_alignment(
    pose: Pose, pae: np.ndarray | None, plddt: np.ndarray | None
) -> tuple[np.ndarray | None, np.ndarray | None]:
    n_res = pose.n_residues
    if pae is not None:
        if pae.ndim != 2 or pae.shape[0] != pae.shape[1]:
            raise ValueError(f"Expected square 2D PAE matrix, got shape {pae.shape}.")
        if pae.shape[0] != n_res:
            raise ValueError(
                f"PAE dimension ({pae.shape[0]}) does not match Pose residue count ({n_res}). "
                "Check chain filtering, ligand preparation, or missing residues."
            )
    if plddt is not None:
        plddt = _reduce_atom_plddt_to_residue(pose, _normalize_plddt(plddt))
    return pae, plddt


def _find_first(directory: Path, patterns: Sequence[str]) -> Path | None:
    for pat in patterns:
        hits = sorted(directory.glob(pat))
        if hits:
            return hits[0]
    return None


def load_boltz_complex(
    structure_or_dir: str | Path,
    *,
    pae_path: str | Path | None = None,
    plddt_path: str | Path | None = None,
    confidence_json: str | Path | None = None,
    model_index: int = 0,
    chains: Sequence[str] | None = None,
    prepare_ligands: bool = False,
    device: DeviceLike = "auto",
    name: str | None = None,
) -> PredictedComplex:
    """Load a Boltz-1 / Boltz-2 / BoltzGen prediction directory or explicit file bundle.

    Accepts either:
    - A Boltz prediction directory (auto-discovers ``*model_{model_index}.cif/.pdb``,
      ``pae_*model_{model_index}.npz``, ``plddt_*model_{model_index}.npz``, and
      ``confidence_*model_{model_index}.json``), OR
    - An explicit ``.cif`` / ``.pdb`` structure file alongside optional ``pae_path``,
      ``plddt_path``, and ``confidence_json``.
    """
    from demotic.core.pose import Pose

    target = Path(structure_or_dir)
    if not target.exists():
        raise FileNotFoundError(f"Boltz path does not exist: {target}")

    if target.is_dir():
        struct_path = _find_first(
            target,
            (
                f"*model_{model_index}.cif",
                f"*model_{model_index}.pdb",
                "*.cif",
                "*.pdb",
            ),
        )
        if struct_path is None:
            raise FileNotFoundError(f"No .cif or .pdb structure found in Boltz directory: {target}")
        if pae_path is None:
            pae_path = _find_first(
                target, (f"pae_*model_{model_index}.npz", "pae*.npz", "*pae*.npz")
            )
        if plddt_path is None:
            plddt_path = _find_first(
                target, (f"plddt_*model_{model_index}.npz", "plddt*.npz", "*plddt*.npz")
            )
        if confidence_json is None:
            confidence_json = _find_first(
                target,
                (f"confidence_*model_{model_index}.json", "confidence*.json", "*confidence*.json"),
            )
    else:
        struct_path = target
        parent = target.parent
        stem = target.stem
        if pae_path is None:
            cand = parent / f"pae_{stem}.npz"
            if cand.is_file():
                pae_path = cand
        if plddt_path is None:
            cand = parent / f"plddt_{stem}.npz"
            if cand.is_file():
                plddt_path = cand
        if confidence_json is None:
            cand = parent / f"confidence_{stem}.json"
            if cand.is_file():
                confidence_json = cand

    full_pose = Pose.from_file(
        struct_path,
        chains=None,
        prepare_ligands=prepare_ligands,
        device=device,
        name=name or struct_path.stem,
    )
    pae = _extract_pae_from_npz(Path(pae_path)) if pae_path is not None else None
    plddt = _extract_plddt_from_npz(Path(plddt_path)) if plddt_path is not None else None

    if chains is not None:
        keep_chains = set(chains)
        keep_idx = [r.index for r in full_pose.residues if r.chain_id in keep_chains]
        pose = full_pose.extract_chains(list(chains), name=name or struct_path.stem)
        if pae is not None and pae.ndim == 2 and pae.shape[0] == full_pose.n_residues:
            pae = pae[np.ix_(keep_idx, keep_idx)]
        if plddt is not None and len(plddt) == full_pose.n_residues:
            plddt = plddt[keep_idx]
    else:
        pose = full_pose

    iptm: float | None = None
    ptm: float | None = None
    conf_score: float | None = None
    pair_iptm: dict[str, float] = {}
    meta: dict[str, object] = {"structure_path": str(struct_path)}

    if confidence_json is not None:
        cpath = Path(confidence_json)
        if not cpath.is_file():
            raise FileNotFoundError(f"Boltz confidence JSON file not found: {cpath}")
        cdata: dict[str, Any] = json.loads(cpath.read_text(encoding="utf-8"))
        if "iptm" in cdata and cdata["iptm"] is not None:
            iptm = float(cdata["iptm"])
        if "ptm" in cdata and cdata["ptm"] is not None:
            ptm = float(cdata["ptm"])
        if "confidence_score" in cdata and cdata["confidence_score"] is not None:
            conf_score = float(cdata["confidence_score"])
        raw_pairs = cdata.get("pair_chains_iptm") or cdata.get("chain_pair_iptm")
        if isinstance(raw_pairs, dict):
            for k1, v1 in raw_pairs.items():
                if isinstance(v1, dict):
                    for k2, v2 in v1.items():
                        if isinstance(v2, (int, float)):
                            pair_iptm[f"{k1}_{k2}"] = float(v2)
                elif isinstance(v1, (int, float)):
                    pair_iptm[str(k1)] = float(v1)
        meta["confidence_json"] = str(confidence_json)

    pae, plddt = _validate_alignment(pose, pae, plddt)
    return PredictedComplex(
        pose=pose,
        pae=pae,
        plddt=plddt,
        source="boltz",
        iptm=iptm,
        ptm=ptm,
        confidence_score=conf_score,
        chain_pair_iptm=pair_iptm,
        metadata=meta,
    )


def load_alphafold_complex(
    structure_or_dir: str | Path,
    *,
    full_data_json: str | Path | None = None,
    summary_json: str | Path | None = None,
    chains: Sequence[str] | None = None,
    prepare_ligands: bool = False,
    device: DeviceLike = "auto",
    name: str | None = None,
) -> PredictedComplex:
    """Load an AlphaFold3 / AlphaFold2-Multimer / ColabFold output directory or file pair.

    Handles both AF3 JSON keys (``pae``, ``atom_plddts``, ``iptm``, ``ptm``) and
    AF2/ColabFold JSON keys (``predicted_aligned_error``, ``plddt``).
    """
    from demotic.core.pose import Pose

    target = Path(structure_or_dir)
    if not target.exists():
        raise FileNotFoundError(f"AlphaFold path does not exist: {target}")

    if target.is_dir():
        struct_path = _find_first(
            target,
            ("*_model_0.cif", "*_model.cif", "*_rank_001*.pdb", "*.cif", "*.pdb"),
        )
        if struct_path is None:
            raise FileNotFoundError(
                f"No .cif or .pdb structure found in AlphaFold directory: {target}"
            )
        if full_data_json is None:
            full_data_json = _find_first(
                target,
                ("*full_data*.json", "*confidences*.json", "*scores*.json", "*pae*.json"),
            )
        if summary_json is None:
            summary_json = _find_first(target, ("*summary_confidences*.json", "*summary*.json"))
    else:
        struct_path = target

    full_pose = Pose.from_file(
        struct_path,
        chains=None,
        prepare_ligands=prepare_ligands,
        device=device,
        name=name or struct_path.stem,
    )

    pae: np.ndarray | None = None
    plddt: np.ndarray | None = None
    iptm: float | None = None
    ptm: float | None = None
    conf_score: float | None = None
    meta: dict[str, object] = {"structure_path": str(struct_path)}

    if full_data_json is not None:
        fpath = Path(full_data_json)
        if not fpath.is_file():
            raise FileNotFoundError(f"AlphaFold full_data JSON file not found: {fpath}")
        raw = json.loads(fpath.read_text(encoding="utf-8"))
        if isinstance(raw, list) and raw and isinstance(raw[0], dict):
            raw = raw[0]
        if isinstance(raw, dict):
            for k in ("pae", "predicted_aligned_error"):
                if k in raw and raw[k] is not None:
                    pae = np.asarray(raw[k], dtype=np.float64)
                    break
            for k in ("plddt", "pLDDT", "atom_plddts", "token_plddts"):
                if k in raw and raw[k] is not None:
                    plddt = np.asarray(raw[k], dtype=np.float64)
                    break
            if "iptm" in raw and raw["iptm"] is not None:
                iptm = float(raw["iptm"])
            if "ptm" in raw and raw["ptm"] is not None:
                ptm = float(raw["ptm"])
            if "ranking_score" in raw and raw["ranking_score"] is not None:
                conf_score = float(raw["ranking_score"])
        meta["full_data_json"] = str(full_data_json)

    if summary_json is not None:
        spath = Path(summary_json)
        if not spath.is_file():
            raise FileNotFoundError(f"AlphaFold summary JSON file not found: {spath}")
        sdata = json.loads(spath.read_text(encoding="utf-8"))
        if isinstance(sdata, dict):
            if iptm is None and sdata.get("iptm") is not None:
                iptm = float(sdata["iptm"])
            if ptm is None and sdata.get("ptm") is not None:
                ptm = float(sdata["ptm"])
            if conf_score is None and sdata.get("ranking_score") is not None:
                conf_score = float(sdata["ranking_score"])
        meta["summary_json"] = str(summary_json)

    if chains is not None:
        keep_chains = set(chains)
        keep_idx = [r.index for r in full_pose.residues if r.chain_id in keep_chains]
        pose = full_pose.extract_chains(list(chains), name=name or struct_path.stem)
        if pae is not None and pae.ndim == 2 and pae.shape[0] == full_pose.n_residues:
            pae = pae[np.ix_(keep_idx, keep_idx)]
        if plddt is not None:
            if len(plddt) == full_pose.n_residues:
                plddt = plddt[keep_idx]
            else:
                # Reduce per-atom pLDDT on full_pose first, then slice to kept residues
                full_plddt = _reduce_atom_plddt_to_residue(full_pose, _normalize_plddt(plddt))
                plddt = full_plddt[keep_idx]
    else:
        pose = full_pose

    pae, plddt = _validate_alignment(pose, pae, plddt)
    return PredictedComplex(
        pose=pose,
        pae=pae,
        plddt=plddt,
        source="alphafold",
        iptm=iptm,
        ptm=ptm,
        confidence_score=conf_score,
        metadata=meta,
    )


def _extract_array_from_npy_or_npz(
    path: Path,
    keys: Sequence[str],
    *,
    kind: str,
) -> np.ndarray:
    """Load an array from either ``.npy`` or ``.npz`` (selecting first matching key)."""
    if path.suffix.lower() == ".npy":
        return np.asarray(np.load(path, allow_pickle=False), dtype=np.float64)
    with np.load(path, allow_pickle=False) as z:
        for key in keys:
            if key in z:
                return np.asarray(z[key], dtype=np.float64)
        raise ValueError(f"No {kind} array found in {path} (available keys: {list(z.keys())}).")


def _extract_bfactor_plddt_from_structure(struct_path: Path, full_pose: Pose) -> np.ndarray | None:
    """Extract per-residue pLDDT from Chai-1 / AF mmCIF/PDB B-factors when no separate pLDDT file exists."""
    from demotic.core.io import load_atom_array

    arr = load_atom_array(
        struct_path,
        remove_hydrogens=True,
        remove_waters=True,
        remove_heterogens=False,
    )
    if "b_factor" not in arr.get_annotation_categories():
        return None
    bf = np.asarray(arr.b_factor, dtype=np.float64)
    if bf.size == 0 or not bool(np.any(np.isfinite(bf))):
        return None
    # Reject all-zero or out-of-range crystallographic B-factors (> 100.5)
    finite_bf = bf[np.isfinite(bf)]
    if (
        float(np.max(finite_bf)) <= 0.0
        or float(np.max(finite_bf)) > 100.5
        or float(np.min(finite_bf)) < 0.0
    ):
        return None

    res_lookup = {(r.chain_id, r.res_id, r.ins_code): r.index for r in full_pose.residues}
    sums = np.zeros(full_pose.n_residues, dtype=np.float64)
    counts = np.zeros(full_pose.n_residues, dtype=np.int64)
    for val, ch, rnum, ic in zip(bf, arr.chain_id, arr.res_id, arr.ins_code, strict=True):
        if not np.isfinite(val):
            continue
        idx = res_lookup.get((str(ch).strip() or "A", int(rnum), str(ic).strip()))
        if idx is not None:
            sums[idx] += float(val)
            counts[idx] += 1
    if not bool(np.all(counts > 0)):
        return None
    per_res = sums / counts
    return _normalize_plddt(per_res)


def load_chai_complex(
    structure_or_dir: str | Path,
    *,
    pae_path: str | Path | None = None,
    plddt_path: str | Path | None = None,
    scores_npz: str | Path | None = None,
    model_index: int = 0,
    chains: Sequence[str] | None = None,
    prepare_ligands: bool = False,
    extract_bfactor_plddt: bool = True,
    device: DeviceLike = "auto",
    name: str | None = None,
) -> PredictedComplex:
    """Load a Chai-1 output directory or file bundle into a residue-aligned ``PredictedComplex``.

    Handles BOTH standard ``chai-lab fold`` CLI directories (``pred.model_idx_{i}.cif`` +
    ``scores.model_idx_{i}.npz``) AND Python-API outputs with full PAE/pLDDT saved alongside
    (``pae.model_idx_{i}.npz`` / ``.npy`` and ``plddt.model_idx_{i}.npz`` / ``.npy``). When no
    explicit pLDDT array file is present and ``extract_bfactor_plddt=True``, automatically reads
    per-residue pLDDT from the Chai-1 mmCIF B-factor column.
    """
    from demotic.core.pose import Pose

    target = Path(structure_or_dir)
    if not target.exists():
        raise FileNotFoundError(f"Chai path does not exist: {target}")

    if target.is_dir():
        struct_path = _find_first(
            target,
            (
                f"pred.model_idx_{model_index}.cif",
                f"*model_idx_{model_index}.cif",
                f"*model_{model_index}.cif",
                "*.cif",
                "*.pdb",
            ),
        )
        if struct_path is None:
            raise FileNotFoundError(f"No .cif or .pdb structure found in Chai directory: {target}")
        if scores_npz is None:
            scores_npz = _find_first(
                target,
                (
                    f"scores.model_idx_{model_index}.npz",
                    f"scores*model_idx_{model_index}*.npz",
                    "scores*.npz",
                ),
            )
        if pae_path is None:
            pae_path = _find_first(
                target,
                (
                    f"pae.model_idx_{model_index}.npz",
                    f"pae*model_idx_{model_index}*.npz",
                    f"pae.model_idx_{model_index}.npy",
                    f"pae*model_idx_{model_index}*.npy",
                    "pae*.npz",
                    "pae*.npy",
                ),
            )
        if plddt_path is None:
            plddt_path = _find_first(
                target,
                (
                    f"plddt.model_idx_{model_index}.npz",
                    f"plddt*model_idx_{model_index}*.npz",
                    f"plddt.model_idx_{model_index}.npy",
                    f"plddt*model_idx_{model_index}*.npy",
                    "plddt*.npz",
                    "plddt*.npy",
                ),
            )
    else:
        struct_path = target
        parent = target.parent
        if scores_npz is None:
            scores_npz = _find_first(parent, (f"scores.model_idx_{model_index}.npz", "scores*.npz"))
        if pae_path is None:
            pae_path = _find_first(
                parent,
                (
                    f"pae.model_idx_{model_index}.npz",
                    f"pae.model_idx_{model_index}.npy",
                    f"pae_{target.stem}.npz",
                    f"pae_{target.stem}.npy",
                ),
            )
        if plddt_path is None:
            plddt_path = _find_first(
                parent,
                (
                    f"plddt.model_idx_{model_index}.npz",
                    f"plddt.model_idx_{model_index}.npy",
                    f"plddt_{target.stem}.npz",
                    f"plddt_{target.stem}.npy",
                ),
            )

    full_pose = Pose.from_file(
        struct_path,
        chains=None,
        prepare_ligands=prepare_ligands,
        device=device,
        name=name or struct_path.stem,
    )

    pae: np.ndarray | None = None
    plddt: np.ndarray | None = None
    iptm: float | None = None
    ptm: float | None = None
    conf_score: float | None = None
    pair_iptm: dict[str, float] = {}
    meta: dict[str, object] = {"structure_path": str(struct_path), "model_index": int(model_index)}

    if scores_npz is not None:
        spath = Path(scores_npz)
        if not spath.is_file():
            raise FileNotFoundError(f"Chai scores file not found: {spath}")
        with np.load(spath, allow_pickle=False) as sdata:
            if "pae" in sdata and pae is None:
                mat = np.asarray(sdata["pae"], dtype=np.float64)
                if mat.ndim == 3:
                    mat = mat[0]
                if mat.ndim == 2:
                    pae = mat
            if "plddt" in sdata and plddt is None:
                p_arr = np.asarray(sdata["plddt"], dtype=np.float64)
                if p_arr.ndim == 3:
                    p_arr = np.nanmean(p_arr[0], axis=-1)
                elif p_arr.ndim == 2:
                    p_arr = p_arr[0] if p_arr.shape[0] == 1 else np.nanmean(p_arr, axis=-1)
                plddt = _normalize_plddt(p_arr)
            if "ptm" in sdata:
                v = np.asarray(sdata["ptm"], dtype=np.float64).reshape(-1)
                if v.size > 0 and np.isfinite(v[0]):
                    ptm = float(v[0])
            if "iptm" in sdata:
                v = np.asarray(sdata["iptm"], dtype=np.float64).reshape(-1)
                if v.size > 0 and np.isfinite(v[0]):
                    iptm = float(v[0])
            if "aggregate_score" in sdata:
                v = np.asarray(sdata["aggregate_score"], dtype=np.float64).reshape(-1)
                if v.size > 0 and np.isfinite(v[0]):
                    conf_score = float(v[0])
            if "per_chain_pair_iptm" in sdata:
                pmat = np.asarray(sdata["per_chain_pair_iptm"], dtype=np.float64)
                if pmat.ndim == 3:
                    pmat = pmat[0]
                if pmat.ndim == 2 and pmat.shape[0] == len(full_pose.chains):
                    for i, ca in enumerate(full_pose.chains):
                        for j, cb in enumerate(full_pose.chains):
                            if i != j and np.isfinite(pmat[i, j]):
                                pair_iptm[f"{ca}_{cb}"] = float(pmat[i, j])
        meta["scores_npz"] = str(spath)

    if pae_path is not None:
        ppath = Path(pae_path)
        if not ppath.is_file():
            raise FileNotFoundError(f"Chai PAE file not found: {ppath}")
        mat = _extract_array_from_npy_or_npz(
            ppath, ("pae", "predicted_aligned_error", "arr_0"), kind="PAE"
        )
        if mat.ndim == 3:
            mat = mat[0]
        pae = mat
        meta["pae_path"] = str(ppath)

    if plddt_path is not None:
        lpath = Path(plddt_path)
        if not lpath.is_file():
            raise FileNotFoundError(f"Chai pLDDT file not found: {lpath}")
        p_arr = _extract_array_from_npy_or_npz(
            lpath, ("plddt", "pLDDT", "atom_plddts", "arr_0"), kind="pLDDT"
        )
        if p_arr.ndim == 3:
            p_arr = np.nanmean(p_arr[0], axis=-1)
        elif p_arr.ndim == 2:
            p_arr = p_arr[0] if p_arr.shape[0] == 1 else np.nanmean(p_arr, axis=-1)
        plddt = _normalize_plddt(p_arr)
        meta["plddt_path"] = str(lpath)
    elif plddt is None and extract_bfactor_plddt:
        bf_plddt = _extract_bfactor_plddt_from_structure(struct_path, full_pose)
        if bf_plddt is not None:
            plddt = bf_plddt
            meta["plddt_source"] = "cif_b_factor"

    if chains is not None:
        keep_chains = set(chains)
        keep_idx = [r.index for r in full_pose.residues if r.chain_id in keep_chains]
        pose = full_pose.extract_chains(list(chains), name=name or struct_path.stem)
        if pae is not None and pae.ndim == 2 and pae.shape[0] == full_pose.n_residues:
            pae = pae[np.ix_(keep_idx, keep_idx)]
        if plddt is not None:
            if len(plddt) == full_pose.n_residues:
                plddt = plddt[keep_idx]
            else:
                full_plddt = _reduce_atom_plddt_to_residue(full_pose, _normalize_plddt(plddt))
                plddt = full_plddt[keep_idx]
    else:
        pose = full_pose

    pae, plddt = _validate_alignment(pose, pae, plddt)
    return PredictedComplex(
        pose=pose,
        pae=pae,
        plddt=plddt,
        source="chai",
        iptm=iptm,
        ptm=ptm,
        confidence_score=conf_score,
        chain_pair_iptm=pair_iptm,
        metadata=meta,
    )
