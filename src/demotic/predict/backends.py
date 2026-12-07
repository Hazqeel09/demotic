"""Pluggable Multi-Family Structure Prediction Backends (`demotic.predict.backends`).

Provides Demotic's unified ``StructurePredictor`` protocol so single-chain monomer folding and
multi-chain complex co-folding work seamlessly across independent model families:
- ``ProtenixBackend`` (family ``"protenix"`` — AF3-class complex & monomer predictor)
- ``BoltzBackend`` (family ``"boltz"`` — Boltz-1 / Boltz-2 co-folding)
- ``ESMFoldBackend`` (family ``"esmfold"`` — fast pLM single-chain monomer folding via HuggingFace/ESM)
- ``ChaiBackend`` (family ``"chai"`` — Chai-1 multi-chain co-folding)
- ``DirectoryPredictorBackend`` (loads pre-computed Boltz/AF3/Protenix prediction directories)
- ``CallablePredictorBackend`` (wraps any custom Python/remote predictor into Demotic's ``PredictedComplex``)
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol, runtime_checkable

import numpy as np

from demotic.core.adapters import (
    PredictedComplex,
    load_alphafold_complex,
    load_boltz_complex,
    load_chai_complex,
)
from demotic.core.pose import Pose
from demotic.types import DeviceLike

ModelFamily = Literal["protenix", "boltz", "esmfold", "chai", "alphafold", "custom"]


@dataclass(frozen=True)
class PredictorAvailability:
    """Environment availability summary for one structure predictor backend."""

    name: str
    family: ModelFamily
    available: bool
    supports_monomer: bool
    supports_complex: bool
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "family": self.family,
            "available": self.available,
            "supports_monomer": self.supports_monomer,
            "supports_complex": self.supports_complex,
            "detail": self.detail,
        }


@runtime_checkable
class StructurePredictor(Protocol):
    """Unified Demotic protocol for single-chain and multi-chain structure predictors."""

    @property
    def name(self) -> str: ...

    @property
    def family(self) -> ModelFamily: ...

    def predict_monomer(
        self,
        sequence: str,
        *,
        name: str = "monomer",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex: ...

    def predict_complex(
        self,
        chains: Mapping[str, str],
        *,
        name: str = "complex",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex: ...


def discover_predictors() -> dict[str, PredictorAvailability]:
    """Probe installed structure prediction engines in the current environment."""
    has_protenix = (
        shutil.which("protenix") is not None or importlib.util.find_spec("protenix") is not None
    )
    has_boltz = shutil.which("boltz") is not None or importlib.util.find_spec("boltz") is not None
    has_esmfold = (
        importlib.util.find_spec("transformers") is not None
        or importlib.util.find_spec("esm") is not None
        or shutil.which("esm-fold") is not None
    )
    has_chai = (
        importlib.util.find_spec("chai_lab") is not None or shutil.which("chai-lab") is not None
    )
    return {
        "protenix": PredictorAvailability(
            name="protenix",
            family="protenix",
            available=has_protenix,
            supports_monomer=True,
            supports_complex=True,
            detail="CLI/package ready" if has_protenix else "Install `protenix` to enable.",
        ),
        "boltz": PredictorAvailability(
            name="boltz",
            family="boltz",
            available=has_boltz,
            supports_monomer=True,
            supports_complex=True,
            detail="CLI/package ready" if has_boltz else "Install `boltz` to enable.",
        ),
        "esmfold": PredictorAvailability(
            name="esmfold",
            family="esmfold",
            available=has_esmfold,
            supports_monomer=True,
            supports_complex=False,
            detail="transformers/esm ready"
            if has_esmfold
            else "Install `transformers` or `fair-esm` to enable.",
        ),
        "chai": PredictorAvailability(
            name="chai",
            family="chai",
            available=has_chai,
            supports_monomer=True,
            supports_complex=True,
            detail="chai_lab ready" if has_chai else "Install `chai_lab` to enable.",
        ),
    }


class CallablePredictorBackend:
    """Wrap any Python callable into a Demotic ``StructurePredictor`` (great for custom/remote models)."""

    def __init__(
        self,
        *,
        name: str = "custom_predictor",
        family: ModelFamily = "custom",
        monomer_fn: Callable[[str, str, int, DeviceLike], PredictedComplex] | None = None,
        complex_fn: Callable[[Mapping[str, str], str, int, DeviceLike], PredictedComplex]
        | None = None,
    ) -> None:
        self._name = str(name)
        self._family: ModelFamily = family
        self._monomer_fn = monomer_fn
        self._complex_fn = complex_fn

    @property
    def name(self) -> str:
        return self._name

    @property
    def family(self) -> ModelFamily:
        return self._family

    def predict_monomer(
        self,
        sequence: str,
        *,
        name: str = "monomer",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        if self._monomer_fn is not None:
            return self._monomer_fn(sequence, name, seed, device)
        if self._complex_fn is not None:
            return self._complex_fn({"A": sequence}, name, seed, device)
        raise NotImplementedError(
            f"Predictor {self._name!r} has no monomer_fn or complex_fn configured."
        )

    def predict_complex(
        self,
        chains: Mapping[str, str],
        *,
        name: str = "complex",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        if self._complex_fn is None:
            raise NotImplementedError(
                f"Predictor {self._name!r} does not support multi-chain complexes."
            )
        return self._complex_fn(chains, name, seed, device)


class DirectoryPredictorBackend:
    """Load cached Boltz / AlphaFold / Protenix / Chai-1 predictions from a directory as a ``StructurePredictor``."""

    def __init__(
        self,
        prediction_dir: str | Path,
        *,
        source_format: Literal["boltz", "alphafold", "chai"] = "boltz",
        family: ModelFamily = "boltz",
        model_index: int = 0,
        name: str | None = None,
    ) -> None:
        self.prediction_dir = Path(prediction_dir)
        self.source_format = source_format
        self.model_index = int(model_index)
        self._family: ModelFamily = family
        self._name = name or f"{family}_dir:{self.prediction_dir.name}"

    @property
    def name(self) -> str:
        return self._name

    @property
    def family(self) -> ModelFamily:
        return self._family

    def _load(self, *, name: str, device: DeviceLike) -> PredictedComplex:
        if self.source_format == "boltz":
            return load_boltz_complex(
                self.prediction_dir, model_index=self.model_index, device=device, name=name
            )
        if self.source_format == "chai":
            return load_chai_complex(
                self.prediction_dir, model_index=self.model_index, device=device, name=name
            )
        return load_alphafold_complex(self.prediction_dir, device=device, name=name)

    def predict_monomer(
        self,
        sequence: str,
        *,
        name: str = "monomer",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        out = self._load(name=name, device=device)
        pose = out.pose
        if len(pose.chains) != 1:
            raise ValueError(
                f"{self._name}: predict_monomer expects a single-chain cached structure in "
                f"{self.prediction_dir}, found {len(pose.chains)} chains {pose.chains}."
            )
        req_norm = _normalize_seq(sequence)
        got_norm = _normalize_seq(pose.sequence(pose.chains[0]))
        if req_norm != got_norm:
            pos = _first_seq_mismatch(req_norm, got_norm)
            raise ValueError(
                f"{self._name}: cached prediction in {self.prediction_dir} does not match "
                f"requested sequence (requested {len(req_norm)} aa, found {len(got_norm)} aa; "
                f"first mismatch at 1-based position {pos}). Pass a matching directory or use a live predictor."
            )
        if int(seed) != 42:
            warnings.warn(
                f"{self._name} replays a cached prediction directory; seed={seed} has no effect.",
                UserWarning,
                stacklevel=2,
            )
        return out

    def predict_complex(
        self,
        chains: Mapping[str, str],
        *,
        name: str = "complex",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        out = self._load(name=name, device=device)
        pose = out.pose
        req_chains = set(chains.keys())
        got_chains = set(pose.chains)
        if req_chains != got_chains:
            raise ValueError(
                f"{self._name}: cached prediction in {self.prediction_dir} has chains "
                f"{sorted(got_chains)}, which does not match requested chains {sorted(req_chains)}."
            )
        for cid, req_seq in chains.items():
            req_norm = _normalize_seq(req_seq)
            got_norm = _normalize_seq(pose.sequence(cid))
            if req_norm != got_norm:
                pos = _first_seq_mismatch(req_norm, got_norm)
                raise ValueError(
                    f"{self._name}: cached prediction in {self.prediction_dir} does not match "
                    f"requested sequence for chain {cid!r} (requested {len(req_norm)} aa, found "
                    f"{len(got_norm)} aa; first mismatch at 1-based position {pos}). Pass a matching "
                    "directory or use a live predictor."
                )
        if int(seed) != 42:
            warnings.warn(
                f"{self._name} replays a cached prediction directory; seed={seed} has no effect.",
                UserWarning,
                stacklevel=2,
            )
        return out


def _normalize_seq(seq: str) -> str:
    """Normalize a 1-letter amino-acid sequence to uppercase alphabetic characters."""
    return re.sub(r"[^A-Za-z]", "", str(seq)).upper()


def _first_seq_mismatch(a: str, b: str) -> int:
    """Return 1-based index of the first differing residue between ``a`` and ``b``."""
    for idx, (ca, cb) in enumerate(zip(a, b, strict=False), start=1):
        if ca != cb:
            return idx
    return min(len(a), len(b)) + 1


def _safe_stem(name: str) -> str:
    """Sanitize predictor job name to safe filename characters (prevents path traversal)."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name).strip()).strip("._-")
    return cleaned or "complex"


def _validate_timeout(timeout_s: float | None) -> float | None:
    if timeout_s is None:
        return None
    if (
        isinstance(timeout_s, bool)
        or not math.isfinite(float(timeout_s))
        or float(timeout_s) <= 0.0
    ):
        raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}.")
    return float(timeout_s)


def _run_cli_with_pg_cleanup(
    cmd: Sequence[str], *, timeout_s: float | None, label: str
) -> tuple[int, str, str]:
    """Run external predictor CLI in its own process group so timeouts/interrupts never leak GPU workers."""
    proc = subprocess.Popen(
        [str(x) for x in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(timeout=timeout_s)
        return int(proc.returncode), out, err
    except subprocess.TimeoutExpired as exc:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        try:
            proc.communicate(timeout=2.0)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
                os.killpg(proc.pid, signal.SIGKILL)
            with contextlib.suppress(Exception):
                proc.communicate(timeout=2.0)
        raise RuntimeError(f"{label} timed out after {timeout_s}s.") from exc
    except BaseException:
        with contextlib.suppress(ProcessLookupError, PermissionError, OSError):
            os.killpg(proc.pid, signal.SIGTERM)
        raise


class ProtenixBackend:
    """Native Demotic adapter for Protenix (AF3-class co-folding & monomer prediction)."""

    def __init__(
        self,
        *,
        cli_path: str = "protenix",
        extra_args: tuple[str, ...] = (),
        timeout_s: float | None = None,
        subcommand: str | None = None,
        use_msa: bool = False,
    ) -> None:
        self.cli_path = cli_path
        self.extra_args = extra_args
        self.timeout_s = _validate_timeout(timeout_s)
        self.subcommand = subcommand
        self.use_msa = bool(use_msa)

    def _resolve_subcommand(self) -> str:
        """Pick the inference subcommand this CLI build actually exposes.

        Protenix CLI renamed ``predict`` to ``pred`` between releases. Hardcoding either name breaks
        the other version, which is why the adapter probes ``--help`` once and caches the answer.
        """
        if self.subcommand:
            return self.subcommand
        import re as _re
        import subprocess as _subprocess

        try:
            probe = _subprocess.run(
                [self.cli_path, "--help"],
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
        except (OSError, _subprocess.SubprocessError):
            return "predict"
        help_text = f"{probe.stdout}\n{probe.stderr}"
        commands = set(_re.findall(r"^\s{2}([a-z][a-z0-9_]*)\s{2,}", help_text, _re.MULTILINE))
        if "pred" in commands:
            self.subcommand = "pred"
        elif "predict" in commands:
            self.subcommand = "predict"
        else:
            self.subcommand = "predict"
        return self.subcommand

    @property
    def name(self) -> str:
        return "protenix"

    @property
    def family(self) -> ModelFamily:
        return "protenix"

    def predict_monomer(
        self,
        sequence: str,
        *,
        name: str = "monomer",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        return self.predict_complex({"A": sequence}, name=name, seed=seed, device=device)

    def predict_complex(
        self,
        chains: Mapping[str, str],
        *,
        name: str = "complex",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        if shutil.which(self.cli_path) is None:
            raise RuntimeError(
                f"Protenix CLI `{self.cli_path}` not found in PATH. Install `protenix` or pass a "
                "custom `CallablePredictorBackend` / `DirectoryPredictorBackend`."
            )
        safe_name = _safe_stem(name)
        with tempfile.TemporaryDirectory(prefix="demotic_protenix_") as tmp:
            tdir = Path(tmp)
            inp_json = tdir / f"{safe_name}.json"
            out_dir = tdir / "out"
            payload = [
                {
                    "name": safe_name,
                    "sequences": [
                        {"proteinChain": {"sequence": seq.strip().upper(), "count": 1}}
                        for seq in chains.values()
                    ],
                }
            ]
            inp_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            subcommand = self._resolve_subcommand()
            cmd = [
                self.cli_path,
                subcommand,
                "--input",
                str(inp_json),
                "--out_dir",
                str(out_dir),
                "--seeds",
                str(int(seed)),
            ]
            if subcommand == "pred":
                # Protenix 2.x: the JSON carries only sequences, so MSA support must be explicit.
                cmd.extend(["--use_msa", str(bool(self.use_msa))])
            cmd.extend(self.extra_args)
            rc, _out, err = _run_cli_with_pg_cleanup(
                cmd, timeout_s=self.timeout_s, label="Protenix"
            )
            if rc != 0:
                raise RuntimeError(f"Protenix failed (exit {rc}): {err[:400]}")
            cifs = sorted(out_dir.rglob("*.cif"))
            if not cifs:
                raise RuntimeError(f"Protenix produced no .cif structure under {out_dir}.")
            return load_alphafold_complex(cifs[0].parent, device=device, name=name)


class BoltzBackend:
    """Native Demotic adapter for Boltz-1 / Boltz-2 co-folding."""

    def __init__(
        self,
        *,
        cli_path: str = "boltz",
        extra_args: tuple[str, ...] = (),
        timeout_s: float | None = None,
    ) -> None:
        self.cli_path = cli_path
        self.extra_args = extra_args
        self.timeout_s = _validate_timeout(timeout_s)

    @property
    def name(self) -> str:
        return "boltz"

    @property
    def family(self) -> ModelFamily:
        return "boltz"

    def predict_monomer(
        self,
        sequence: str,
        *,
        name: str = "monomer",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        return self.predict_complex({"A": sequence}, name=name, seed=seed, device=device)

    def predict_complex(
        self,
        chains: Mapping[str, str],
        *,
        name: str = "complex",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        if shutil.which(self.cli_path) is None:
            raise RuntimeError(
                f"Boltz CLI `{self.cli_path}` not found in PATH. Install `boltz` or load cached "
                "outputs via `DirectoryPredictorBackend` / `Pose.from_boltz`."
            )
        safe_name = _safe_stem(name)
        with tempfile.TemporaryDirectory(prefix="demotic_boltz_") as tmp:
            tdir = Path(tmp)
            fa = tdir / f"{safe_name}.fasta"
            out_dir = tdir / "out"
            fa_lines: list[str] = []
            for ch_id, seq in chains.items():
                fa_lines.append(f">{ch_id}|protein")
                fa_lines.append(seq.strip().upper())
            fa.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")
            cmd = [
                self.cli_path,
                "predict",
                str(fa),
                "--out_dir",
                str(out_dir),
                "--seed",
                str(int(seed)),
                *self.extra_args,
            ]
            rc, _out, err = _run_cli_with_pg_cleanup(cmd, timeout_s=self.timeout_s, label="Boltz")
            if rc != 0:
                raise RuntimeError(f"Boltz failed (exit {rc}): {err[:400]}")
            cifs = sorted(out_dir.rglob("*.cif"))
            if not cifs:
                raise RuntimeError(f"Boltz produced no .cif structure under {out_dir}.")
            return load_boltz_complex(cifs[0].parent, device=device, name=name)


class ESMFoldBackend:
    """Fast single-chain pLM monomer folder via HuggingFace ``EsmForProteinFolding``."""

    def __init__(
        self, *, model_id: str = "facebook/esmfold_v1", revision: str | None = None
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self._tokenizer = None
        self._model = None

    @property
    def name(self) -> str:
        return "esmfold"

    @property
    def family(self) -> ModelFamily:
        return "esmfold"

    def predict_monomer(
        self,
        sequence: str,
        *,
        name: str = "monomer",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        if importlib.util.find_spec("transformers") is None:
            raise RuntimeError(
                "ESMFoldBackend requires `transformers` (`pip install transformers accelerate`)."
            )
        import torch
        from transformers import AutoTokenizer, EsmForProteinFolding

        from demotic.types import resolve_device

        dev = resolve_device(device)
        if self._model is None:
            if self.revision is None:
                import warnings

                warnings.warn(
                    f"Loading HuggingFace model {self.model_id!r} without a pinned `revision` commit SHA.",
                    UserWarning,
                    stacklevel=2,
                )
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id, revision=self.revision)
            self._model = (
                EsmForProteinFolding.from_pretrained(self.model_id, revision=self.revision)
                .to(dev)
                .eval()
            )
        if self._tokenizer is None or self._model is None:
            raise RuntimeError(
                f"ESMFold backend failed to initialize tokenizer/model for {self.model_id!r}."
            )
        seq_clean = "".join(c for c in sequence.strip().upper() if c.isalpha())
        tok = self._tokenizer([seq_clean], return_tensors="pt", add_special_tokens=False)
        tok = {k: v.to(dev) for k, v in tok.items()}
        with torch.no_grad():
            outputs = self._model(**tok)
        pdb_str = self._model.output_to_pdb(outputs)[0]
        pose = Pose.from_pdb_string(pdb_str, device=dev, name=name)
        plddt_t = outputs.plddt[0, : len(seq_clean)].mean(dim=-1).detach().cpu().numpy() * 100.0
        pae_t = (
            outputs.predicted_aligned_error[0, : len(seq_clean), : len(seq_clean)]
            .detach()
            .cpu()
            .numpy()
            if hasattr(outputs, "predicted_aligned_error")
            and outputs.predicted_aligned_error is not None
            else None
        )
        return PredictedComplex(
            pose=pose,
            pae=np.asarray(pae_t, dtype=np.float64) if pae_t is not None else None,
            plddt=np.asarray(plddt_t, dtype=np.float64),
            source="esmfold",
            ptm=float(outputs.ptm.item())
            if hasattr(outputs, "ptm") and outputs.ptm is not None
            else None,
            metadata={"model_id": self.model_id, "seed": seed},
        )

    def predict_complex(
        self,
        chains: Mapping[str, str],
        *,
        name: str = "complex",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        raise NotImplementedError(
            "ESMFoldBackend is a single-chain monomer predictor. Use ProtenixBackend, BoltzBackend, "
            "or ChaiBackend for multi-chain complexes."
        )


class ChaiBackend:
    """Native Demotic adapter for Chai-1 multi-chain co-folding with full PAE & pLDDT capture.

    Because the standard ``chai-lab fold`` CLI omits full PAE and per-residue pLDDT matrices from
    ``scores.model_idx_*.npz`` (preventing exact Dunbrack ipSAE v4 / pDockQ2 / LIS scoring),
    ``ChaiBackend`` defaults to ``use_python_api=True`` which invokes ``chai_lab.chai1.run_inference``
    (in the current Python or an external Chai venv via ``python_executable``), forwards ``seed``,
    and saves companion ``pae.model_idx_{i}.npz`` and ``plddt.model_idx_{i}.npz`` files alongside
    Chai-1's standard ``pred.model_idx_{i}.cif`` and ``scores.model_idx_{i}.npz``.
    """

    def __init__(
        self,
        *,
        cli_path: str = "chai-lab",
        python_executable: str | Path | None = None,
        use_python_api: bool = True,
        num_trunk_recycles: int = 3,
        num_diffn_timesteps: int = 200,
        use_esm_embeddings: bool = True,
        use_msa_server: bool = False,
        model_index: int = 0,
        output_dir: str | Path | None = None,
        extra_args: tuple[str, ...] = (),
        timeout_s: float | None = None,
    ) -> None:
        self.cli_path = cli_path
        self.python_executable = str(python_executable) if python_executable is not None else None
        self.use_python_api = bool(use_python_api)
        self.num_trunk_recycles = int(num_trunk_recycles)
        self.num_diffn_timesteps = int(num_diffn_timesteps)
        self.use_esm_embeddings = bool(use_esm_embeddings)
        self.use_msa_server = bool(use_msa_server)
        self.model_index = int(model_index)
        self.output_dir = Path(output_dir) if output_dir is not None else None
        self.extra_args = extra_args
        self.timeout_s = _validate_timeout(timeout_s)

    @property
    def name(self) -> str:
        return "chai1"

    @property
    def family(self) -> ModelFamily:
        return "chai"

    def predict_monomer(
        self,
        sequence: str,
        *,
        name: str = "monomer",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        return self.predict_complex({"A": sequence}, name=name, seed=seed, device=device)

    @staticmethod
    def _to_numpy(arr: Any) -> np.ndarray | None:
        if arr is None:
            return None
        if hasattr(arr, "detach"):
            arr = arr.detach().cpu().numpy()
        return np.asarray(arr, dtype=np.float64)

    @classmethod
    def save_candidates_confidence(cls, candidates: Any, out_dir: str | Path) -> list[Path]:
        """Persist per-sample ``pae.model_idx_{i}.npz`` and ``plddt.model_idx_{i}.npz`` from Chai-1 ``StructureCandidates``.

        Directly reusable by any caller invoking ``chai_lab.chai1.run_inference`` in-process so
        outputs load seamlessly via ``Pose.from_chai(out_dir)`` / ``load_chai_complex(out_dir)``
        for exact Dunbrack ipSAE v4, pDockQ2, and LIS scoring.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        written: list[Path] = []

        pae_all = cls._to_numpy(getattr(candidates, "pae", None))
        if pae_all is not None:
            if pae_all.ndim == 2:
                pae_all = pae_all[None, :, :]
            if pae_all.ndim == 3:
                for idx in range(pae_all.shape[0]):
                    p = out / f"pae.model_idx_{idx}.npz"
                    np.savez_compressed(p, pae=pae_all[idx].astype(np.float32))
                    written.append(p)

        plddt_all = cls._to_numpy(getattr(candidates, "plddt", None))
        if plddt_all is not None:
            if plddt_all.ndim == 1:
                plddt_all = plddt_all[None, :]
            if plddt_all.ndim in (2, 3):
                for idx in range(plddt_all.shape[0]):
                    vec = plddt_all[idx]
                    if vec.ndim == 2:
                        vec = np.nanmean(vec, axis=-1)
                    p = out / f"plddt.model_idx_{idx}.npz"
                    np.savez_compressed(p, plddt=vec.astype(np.float32))
                    written.append(p)
        return written

    @staticmethod
    def build_python_fold_script(
        fasta_path: Path,
        out_dir: Path,
        *,
        seed: int = 42,
        num_trunk_recycles: int = 3,
        num_diffn_timesteps: int = 200,
        use_esm_embeddings: bool = True,
        use_msa_server: bool = False,
        device_str: str | None = None,
    ) -> str:
        """Build a standalone Python script that runs ``chai_lab.chai1.run_inference`` and saves PAE/pLDDT."""
        cfg = {
            "fasta_path": str(fasta_path),
            "out_dir": str(out_dir),
            "seed": int(seed),
            "num_trunk_recycles": int(num_trunk_recycles),
            "num_diffn_timesteps": int(num_diffn_timesteps),
            "use_esm_embeddings": bool(use_esm_embeddings),
            "use_msa_server": bool(use_msa_server),
            "device": device_str,
        }
        return (
            "import json\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "from chai_lab.chai1 import run_inference\n"
            f"cfg = json.loads({json.dumps(json.dumps(cfg))})\n"
            "out_dir = Path(cfg['out_dir'])\n"
            "out_dir.mkdir(parents=True, exist_ok=True)\n"
            "kwargs = dict(\n"
            "    fasta_file=Path(cfg['fasta_path']),\n"
            "    output_dir=out_dir,\n"
            "    num_trunk_recycles=cfg['num_trunk_recycles'],\n"
            "    num_diffn_timesteps=cfg['num_diffn_timesteps'],\n"
            "    seed=cfg['seed'],\n"
            "    use_esm_embeddings=cfg['use_esm_embeddings'],\n"
            "    use_msa_server=cfg['use_msa_server'],\n"
            ")\n"
            "if cfg['device'] is not None:\n"
            "    kwargs['device'] = cfg['device']\n"
            "cands = run_inference(**kwargs)\n"
            "def _np(x):\n"
            "    if x is None:\n"
            "        return None\n"
            "    return np.asarray(x.detach().cpu().numpy() if hasattr(x, 'detach') else x, dtype=np.float32)\n"
            "pae = _np(getattr(cands, 'pae', None))\n"
            "if pae is not None:\n"
            "    if pae.ndim == 2:\n"
            "        pae = pae[None, :, :]\n"
            "    for i in range(pae.shape[0]):\n"
            "        np.savez_compressed(out_dir / f'pae.model_idx_{i}.npz', pae=pae[i])\n"
            "plddt = _np(getattr(cands, 'plddt', None))\n"
            "if plddt is not None:\n"
            "    if plddt.ndim == 1:\n"
            "        plddt = plddt[None, :]\n"
            "    for i in range(plddt.shape[0]):\n"
            "        v = np.nanmean(plddt[i], axis=-1) if plddt[i].ndim == 2 else plddt[i]\n"
            "        np.savez_compressed(out_dir / f'plddt.model_idx_{i}.npz', plddt=v)\n"
        )

    @staticmethod
    def _load_chai_scores(
        out_dir: Path, *, model_idx: int | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None, float | None, float | None]:
        """Extract PAE, pLDDT, pTM, and ipTM from Chai-1 ``scores.model_idx_*.npz`` and companion ``pae/plddt`` files."""
        idx = 0 if model_idx is None else int(model_idx)
        pae: np.ndarray | None = None
        plddt: np.ndarray | None = None
        ptm: float | None = None
        iptm: float | None = None

        npzs = sorted(out_dir.rglob("scores*.npz"))
        if npzs:
            chosen = npzs[0]
            for p in npzs:
                if f"model_idx_{idx}" in p.name:
                    chosen = p
                    break
            with np.load(chosen, allow_pickle=False) as data:
                if "pae" in data:
                    pae = np.asarray(data["pae"], dtype=np.float64)
                    if pae.ndim == 3:
                        pae = pae[0]
                if "plddt" in data:
                    plddt = np.asarray(data["plddt"], dtype=np.float64)
                    if plddt.ndim == 3:
                        plddt = np.nanmean(plddt[0], axis=-1)
                    elif plddt.ndim == 2:
                        plddt = plddt[0] if plddt.shape[0] == 1 else np.nanmean(plddt, axis=-1)
                    finite_p = plddt[np.isfinite(plddt)]
                    if finite_p.size > 0 and float(np.max(finite_p)) <= 1.0:
                        plddt = plddt * 100.0
                ptm_arr = (
                    np.asarray(data["ptm"], dtype=np.float64).reshape(-1)
                    if "ptm" in data
                    else np.array([])
                )
                iptm_arr = (
                    np.asarray(data["iptm"], dtype=np.float64).reshape(-1)
                    if "iptm" in data
                    else np.array([])
                )
                ptm = (
                    float(ptm_arr[0])
                    if ptm_arr.size > 0 and math.isfinite(float(ptm_arr[0]))
                    else None
                )
                iptm = (
                    float(iptm_arr[0])
                    if iptm_arr.size > 0 and math.isfinite(float(iptm_arr[0]))
                    else None
                )

        if pae is None:
            pae_cands = sorted(out_dir.rglob(f"pae*model_idx_{idx}*.npz")) or sorted(
                out_dir.rglob("pae*.npz")
            )
            if pae_cands:
                with np.load(pae_cands[0], allow_pickle=False) as z:
                    key = "pae" if "pae" in z else next(iter(z.keys()), None)
                    if key is not None:
                        pae = np.asarray(z[key], dtype=np.float64)
                        if pae.ndim == 3:
                            pae = pae[0]

        if plddt is None:
            plddt_cands = sorted(out_dir.rglob(f"plddt*model_idx_{idx}*.npz")) or sorted(
                out_dir.rglob("plddt*.npz")
            )
            if plddt_cands:
                with np.load(plddt_cands[0], allow_pickle=False) as z:
                    key = "plddt" if "plddt" in z else next(iter(z.keys()), None)
                    if key is not None:
                        plddt = np.asarray(z[key], dtype=np.float64).reshape(-1)
                        finite_p = plddt[np.isfinite(plddt)]
                        if finite_p.size > 0 and float(np.max(finite_p)) <= 1.0:
                            plddt = plddt * 100.0
        return pae, plddt, ptm, iptm

    def predict_complex(
        self,
        chains: Mapping[str, str],
        *,
        name: str = "complex",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        safe_name = _safe_stem(name)
        py_exec = self.python_executable or sys.executable
        run_via_python = self.use_python_api and (
            self.python_executable is not None or importlib.util.find_spec("chai_lab") is not None
        )
        if not run_via_python and shutil.which(self.cli_path) is None:
            raise RuntimeError(
                f"Neither `chai_lab` Python API (python={py_exec}) nor Chai CLI `{self.cli_path}` is available. "
                "Install `chai_lab`, pass `python_executable=/path/to/chai_venv/bin/python`, or use "
                "`ProtenixBackend` / `BoltzBackend` / `CallablePredictorBackend`."
            )

        with contextlib.ExitStack() as stack:
            if self.output_dir is not None:
                out_dir = self.output_dir / f"{safe_name}_s{int(seed)}"
                out_dir.mkdir(parents=True, exist_ok=True)
                fa = out_dir / f"{safe_name}.fasta"
            else:
                tdir = Path(
                    stack.enter_context(tempfile.TemporaryDirectory(prefix="demotic_chai_"))
                )
                fa = tdir / f"{safe_name}.fasta"
                out_dir = tdir / "out"

            fa_lines: list[str] = []
            for ch_id, seq in chains.items():
                fa_lines.append(f">protein|name={ch_id}")
                fa_lines.append(seq.strip().upper())
            fa.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")

            if run_via_python:
                dev_str = None if str(device) == "auto" else str(device)
                script = self.build_python_fold_script(
                    fa,
                    out_dir,
                    seed=seed,
                    num_trunk_recycles=self.num_trunk_recycles,
                    num_diffn_timesteps=self.num_diffn_timesteps,
                    use_esm_embeddings=self.use_esm_embeddings,
                    use_msa_server=self.use_msa_server,
                    device_str=dev_str,
                )
                cmd = [py_exec, "-c", script]
                rc, _out, err = _run_cli_with_pg_cleanup(
                    cmd, timeout_s=self.timeout_s, label="Chai-1 (Python API)"
                )
                if rc != 0:
                    raise RuntimeError(f"Chai-1 Python API failed (exit {rc}): {err[:400]}")
                seed_forwarded = True
                mode = "python_api"
            else:
                cmd = [self.cli_path, "fold", str(fa), str(out_dir), *self.extra_args]
                rc, _out, err = _run_cli_with_pg_cleanup(
                    cmd, timeout_s=self.timeout_s, label="Chai-1"
                )
                if rc != 0:
                    raise RuntimeError(f"Chai-1 failed (exit {rc}): {err[:400]}")
                seed_forwarded = False
                mode = "cli"

            loaded = load_chai_complex(
                out_dir,
                model_index=self.model_index,
                device=device,
                name=name,
            )
            meta = dict(loaded.metadata)
            meta.update(
                {
                    "execution_mode": mode,
                    "seed_requested": int(seed),
                    "seed_forwarded": seed_forwarded,
                }
            )
            return PredictedComplex(
                pose=loaded.pose,
                pae=loaded.pae,
                plddt=loaded.plddt,
                ptm=loaded.ptm,
                iptm=loaded.iptm,
                confidence_score=loaded.confidence_score,
                chain_pair_iptm=dict(loaded.chain_pair_iptm),
                source="chai",
                metadata=meta,
            )
