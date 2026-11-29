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
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, runtime_checkable

import numpy as np

from demotic.core.adapters import (
    PredictedComplex,
    load_alphafold_complex,
    load_boltz_complex,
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
        shutil.which("protenix") is not None
        or importlib.util.find_spec("protenix") is not None
    )
    has_boltz = (
        shutil.which("boltz") is not None
        or importlib.util.find_spec("boltz") is not None
    )
    has_esmfold = (
        importlib.util.find_spec("transformers") is not None
        or importlib.util.find_spec("esm") is not None
        or shutil.which("esm-fold") is not None
    )
    has_chai = (
        importlib.util.find_spec("chai_lab") is not None
        or shutil.which("chai-lab") is not None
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
            detail="transformers/esm ready" if has_esmfold else "Install `transformers` or `fair-esm` to enable.",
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
        complex_fn: Callable[[Mapping[str, str], str, int, DeviceLike], PredictedComplex] | None = None,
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
        raise NotImplementedError(f"Predictor {self._name!r} has no monomer_fn or complex_fn configured.")

    def predict_complex(
        self,
        chains: Mapping[str, str],
        *,
        name: str = "complex",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        if self._complex_fn is None:
            raise NotImplementedError(f"Predictor {self._name!r} does not support multi-chain complexes.")
        return self._complex_fn(chains, name, seed, device)


class DirectoryPredictorBackend:
    """Load cached Boltz / AlphaFold / Protenix predictions from a directory as a ``StructurePredictor``."""

    def __init__(
        self,
        prediction_dir: str | Path,
        *,
        source_format: Literal["boltz", "alphafold"] = "boltz",
        family: ModelFamily = "boltz",
        name: str | None = None,
    ) -> None:
        self.prediction_dir = Path(prediction_dir)
        self.source_format = source_format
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
            return load_boltz_complex(self.prediction_dir, device=device, name=name)
        return load_alphafold_complex(self.prediction_dir, device=device, name=name)

    def predict_monomer(
        self,
        sequence: str,
        *,
        name: str = "monomer",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        return self._load(name=name, device=device)

    def predict_complex(
        self,
        chains: Mapping[str, str],
        *,
        name: str = "complex",
        seed: int = 42,
        device: DeviceLike = "auto",
    ) -> PredictedComplex:
        return self._load(name=name, device=device)


def _safe_stem(name: str) -> str:
    """Sanitize predictor job name to safe filename characters (prevents path traversal)."""
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name).strip()).strip("._-")
    return cleaned or "complex"


def _validate_timeout(timeout_s: float | None) -> float | None:
    if timeout_s is None:
        return None
    if isinstance(timeout_s, bool) or not math.isfinite(float(timeout_s)) or float(timeout_s) <= 0.0:
        raise ValueError(f"timeout_s must be finite and > 0, got {timeout_s!r}.")
    return float(timeout_s)


def _run_cli_with_pg_cleanup(cmd: Sequence[str], *, timeout_s: float | None, label: str) -> tuple[int, str, str]:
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
    ) -> None:
        self.cli_path = cli_path
        self.extra_args = extra_args
        self.timeout_s = _validate_timeout(timeout_s)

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
            cmd = [
                self.cli_path,
                "predict",
                "--input", str(inp_json),
                "--out_dir", str(out_dir),
                "--seeds", str(int(seed)),
                *self.extra_args,
            ]
            rc, _out, err = _run_cli_with_pg_cleanup(cmd, timeout_s=self.timeout_s, label="Protenix")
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
                "--out_dir", str(out_dir),
                "--seed", str(int(seed)),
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

    def __init__(self, *, model_id: str = "facebook/esmfold_v1") -> None:
        self.model_id = model_id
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
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_id)
            self._model = EsmForProteinFolding.from_pretrained(self.model_id).to(dev).eval()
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
            if hasattr(outputs, "predicted_aligned_error") and outputs.predicted_aligned_error is not None
            else None
        )
        return PredictedComplex(
            pose=pose,
            pae=np.asarray(pae_t, dtype=np.float64) if pae_t is not None else None,
            plddt=np.asarray(plddt_t, dtype=np.float64),
            source="esmfold",
            ptm=float(outputs.ptm.item()) if hasattr(outputs, "ptm") and outputs.ptm is not None else None,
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
    """Native Demotic adapter for Chai-1 multi-chain co-folding (with .npz PAE/pLDDT/ipTM parsing)."""

    def __init__(
        self,
        *,
        cli_path: str = "chai-lab",
        extra_args: tuple[str, ...] = (),
        timeout_s: float | None = None,
    ) -> None:
        self.cli_path = cli_path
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
    def _load_chai_scores(
        out_dir: Path, *, model_idx: int | None = None
    ) -> tuple[np.ndarray | None, np.ndarray | None, float | None, float | None]:
        """Extract PAE, pLDDT, pTM, and ipTM from Chai-1 ``scores.model_idx_*.npz`` if emitted."""
        npzs = sorted(out_dir.rglob("scores*.npz"))
        if not npzs:
            return None, None, None, None
        chosen = npzs[0]
        if model_idx is not None:
            for p in npzs:
                if f"model_idx_{model_idx}" in p.name:
                    chosen = p
                    break
        with np.load(chosen, allow_pickle=False) as data:
            pae = np.asarray(data["pae"], dtype=np.float64) if "pae" in data else None
            if pae is not None and pae.ndim == 3:
                pae = pae[0]
            plddt = np.asarray(data["plddt"], dtype=np.float64) if "plddt" in data else None
            if plddt is not None:
                if plddt.ndim == 3:
                    plddt = np.nanmean(plddt[0], axis=-1)
                elif plddt.ndim == 2:
                    # (B, L) vs (L, A): if axis 0 == 1, unwrap batch; else average per-atom axis
                    plddt = plddt[0] if plddt.shape[0] == 1 else np.nanmean(plddt, axis=-1)
                finite_p = plddt[np.isfinite(plddt)]
                if finite_p.size > 0 and float(np.max(finite_p)) <= 1.0:
                    plddt = plddt * 100.0
            ptm_arr = np.asarray(data["ptm"], dtype=np.float64).reshape(-1) if "ptm" in data else np.array([])
            iptm_arr = np.asarray(data["iptm"], dtype=np.float64).reshape(-1) if "iptm" in data else np.array([])
            ptm = float(ptm_arr[0]) if ptm_arr.size > 0 and math.isfinite(float(ptm_arr[0])) else None
            iptm = float(iptm_arr[0]) if iptm_arr.size > 0 and math.isfinite(float(iptm_arr[0])) else None
        return pae, plddt, ptm, iptm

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
                f"Chai CLI `{self.cli_path}` not found in PATH. Install `chai_lab` or use "
                "`ProtenixBackend` / `BoltzBackend` / `CallablePredictorBackend`."
            )
        safe_name = _safe_stem(name)
        with tempfile.TemporaryDirectory(prefix="demotic_chai_") as tmp:
            tdir = Path(tmp)
            fa = tdir / f"{safe_name}.fasta"
            out_dir = tdir / "out"
            fa_lines = []
            for ch_id, seq in chains.items():
                fa_lines.append(f">protein|name={ch_id}")
                fa_lines.append(seq.strip().upper())
            fa.write_text("\n".join(fa_lines) + "\n", encoding="utf-8")
            cmd = [self.cli_path, "fold", str(fa), str(out_dir), *self.extra_args]
            rc, _out, err = _run_cli_with_pg_cleanup(cmd, timeout_s=self.timeout_s, label="Chai-1")
            if rc != 0:
                raise RuntimeError(f"Chai-1 failed (exit {rc}): {err[:400]}")
            cifs = sorted(out_dir.rglob("*.cif"))
            if not cifs:
                raise RuntimeError(f"Chai-1 produced no .cif structure under {out_dir}.")
            m_idx_match = re.search(r"model_idx_(\d+)", cifs[0].name)
            m_idx = int(m_idx_match.group(1)) if m_idx_match else None
            pose = Pose.from_file(cifs[0], device=device, name=name)
            pae, plddt, ptm, iptm = self._load_chai_scores(out_dir, model_idx=m_idx)
            return PredictedComplex(
                pose=pose,
                pae=pae,
                plddt=plddt,
                ptm=ptm,
                iptm=iptm,
                source="chai",
                metadata={"seed_requested": seed, "seed_forwarded": False},
            )
