"""Pluggable Fixed-Backbone Inverse Folding & Sequence-vs-Backbone Root-Cause Attribution (`demotic.design.inverse_fold`).

Provides a zero-lock-in ``InverseFolder`` protocol so campaigns can switch cleanly between:
1. ``PhysicsInverseFolder`` (built-in, ZERO external dependencies): GPU-native Boltzmann rotamer/sequence
   sampler powered by Demotic's ``beta2016`` score function (protects disulfides & fixed positions).
2. ``ProteinMPNNBackend`` (MIT license): clean subprocess adapter for ProteinMPNN / SolubleMPNN /
   LigandMPNN (auto-discovers ``repo_path``, ``$PROTEINMPNN_DIR``, or installed CLI).
3. ``CallableInverseFolder``: wraps any custom inverse-folding model (ESM-IF1, Frame2Seq, etc.).

Also provides ``evaluate_sequence_vs_backbone(...)`` — directly answers whether a failing binder has a
**bad sequence on a good backbone** (resampled sequences fix it!) or a **bad backbone** (even freshly
inverse-folded sequences fail, so regenerate the backbone instead of wasting sequence-optimization cycles!).
"""

from __future__ import annotations

import contextlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar, Literal, Protocol, runtime_checkable

import numpy as np

from demotic.analysis.interactions import find_disulfides
from demotic.analysis.interface import InterfaceAnalyzer
from demotic.core.evidence import DemoticReport
from demotic.core.pose import Pose
from demotic.core.provenance import ProvenanceStamp, capture_provenance, hash_pose
from demotic.movers.packing import MutateResidueMover, MutateSequenceMover
from demotic.scoring.score_function import ScoreFunction
from demotic.types import AA1_TO_AA3, AA3_TO_AA1, CANONICAL_AA1

_DESIGN_AAS: tuple[str, ...] = tuple(a for a in CANONICAL_AA1 if a != "C")


@dataclass(frozen=True)
class InverseFoldSample(DemoticReport):
    """Single fixed-backbone designed sequence sample."""

    _NON_SERIALIZED_FIELDS: ClassVar[frozenset[str]] = frozenset({"pose"})

    sample_id: str
    temperature: float
    designed_chain_sequences: dict[str, str]
    full_sequence: str
    native_sequence_recovery: float
    log_likelihood: float | None = None
    score_reu: float | None = None
    pose: Pose | None = None


@dataclass(frozen=True)
class InverseFoldReport:
    """Temperature-stratified fixed-backbone inverse-folding ensemble report."""

    pose_name: str
    backend_name: str
    design_chains: tuple[str, ...]
    fixed_positions: tuple[str, ...]
    n_samples: int
    temperatures: tuple[float, ...]
    mean_native_recovery: float
    mean_shannon_entropy: float
    samples: tuple[InverseFoldSample, ...]
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "backend_name": self.backend_name,
            "design_chains": list(self.design_chains),
            "fixed_positions": list(self.fixed_positions),
            "n_samples": self.n_samples,
            "temperatures": list(self.temperatures),
            "mean_native_recovery": round(self.mean_native_recovery, 4),
            "mean_shannon_entropy": round(self.mean_shannon_entropy, 4),
            "samples": [s.to_dict() for s in self.samples],
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@runtime_checkable
class InverseFolder(Protocol):
    """Protocol for any pluggable fixed-backbone inverse-folding backend."""

    @property
    def name(self) -> str: ...

    def sample_sequences(
        self,
        pose: Pose,
        design_chains: Sequence[str],
        *,
        n: int,
        temperature: float,
        fixed_positions: Sequence[str] = (),
        seed: int = 42,
    ) -> list[tuple[dict[str, str], float | None]]: ...


class CallableInverseFolder:
    """Adapter wrapping any custom Python inverse-folding callable."""

    def __init__(
        self,
        fn: Callable[
            [Pose, Sequence[str], int, float, Sequence[str], int],
            list[tuple[dict[str, str], float | None]],
        ],
        *,
        name: str = "callable_inverse_folder",
    ) -> None:
        self._fn = fn
        self._name = str(name)

    @property
    def name(self) -> str:
        return self._name

    def sample_sequences(
        self,
        pose: Pose,
        design_chains: Sequence[str],
        *,
        n: int,
        temperature: float,
        fixed_positions: Sequence[str] = (),
        seed: int = 42,
    ) -> list[tuple[dict[str, str], float | None]]:
        return self._fn(pose, design_chains, n, temperature, fixed_positions, seed)


class PhysicsInverseFolder:
    """Built-in zero-external-dependency GPU Boltzmann fixed-backbone inverse folder.

    Samples sequences around a fixed backbone using temperature-scaled Boltzmann probabilities
    derived from Demotic's GPU ``beta2016`` all-atom force field, while automatically preserving
    disulfide cysteines, ligands, and user-specified fixed anchor positions.
    """

    def __init__(
        self,
        *,
        max_mutated_positions: int = 12,
        scorefxn: ScoreFunction | None = None,
    ) -> None:
        self.max_mutated_positions = max(1, int(max_mutated_positions))
        self._sfxn = scorefxn

    @property
    def name(self) -> str:
        return "demotic_physics_boltzmann"

    def sample_sequences(
        self,
        pose: Pose,
        design_chains: Sequence[str],
        *,
        n: int,
        temperature: float,
        fixed_positions: Sequence[str] = (),
        seed: int = 42,
    ) -> list[tuple[dict[str, str], float | None]]:
        from demotic.design.scanning import _run_batched_mutations

        temp = max(float(temperature), 0.02)
        design_set = set(design_chains)
        fixed_set = {str(x).strip() for x in fixed_positions}
        ds_idx = {b.res_i for b in find_disulfides(pose)} | {b.res_j for b in find_disulfides(pose)}
        lig_mask = pose.ligand_mask

        mutable = [
            r
            for r in pose.residues
            if r.chain_id in design_set
            and r.is_polymer
            and not lig_mask[r.index]
            and r.index not in ds_idx
            and r.pdb_label not in fixed_set
            and r.res_name in AA3_TO_AA1
        ]
        rng = np.random.default_rng(int(seed))
        if not mutable:
            native_map = {ch: pose.sequence(ch) for ch in design_chains}
            return [(dict(native_map), 0.0) for _ in range(n)]

        # Prioritize highest-energy (most redesignable) sites when chain is longer than max_mutated_positions
        sfxn = self._sfxn or ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db)
        if len(mutable) > self.max_mutated_positions:
            res_e = sfxn.residue_energies(pose)
            mutable.sort(key=lambda r: -float(res_e[r.index]))
            active_sites = mutable[: self.max_mutated_positions]
        else:
            active_sites = mutable

        # Evaluate focused biochemical candidate set per active site in ONE batched GPU call
        probe_aas = ("A", "L", "V", "I", "F", "Y", "S", "T", "N", "Q", "D", "E", "K", "R")
        requests: list[tuple[int, str]] = []
        for r in active_sites:
            wt = AA3_TO_AA1[r.res_name]
            for aa in probe_aas:
                if aa != wt:
                    requests.append((r.index, AA1_TO_AA3[aa]))

        ddg_by_site: dict[int, dict[str, float]] = {
            r.index: {AA3_TO_AA1[r.res_name]: 0.0} for r in active_sites
        }
        if requests:
            scan_res = _run_batched_mutations(
                pose,
                requests,
                mode="stability",
                interface=None,
                scorefxn=sfxn,
                shell_radius=4.5,
                n_replicates=1,
                seed=int(seed),
            )
            for item in scan_res:
                aa1 = AA3_TO_AA1.get(item.mut_aa, "")
                if aa1:
                    ddg_by_site[item.residue_index][aa1] = float(item.ddg_mean)

        # Effective Boltzmann temperature in REU (T=0.1 -> ~0.6 REU sharp; T=0.3 -> ~1.8 REU diverse)
        kt_reu = max(0.15, 6.0 * temp)
        site_probs: dict[int, tuple[list[str], np.ndarray]] = {}
        for r in active_sites:
            cand_dict = ddg_by_site[r.index]
            aas = list(cand_dict.keys())
            es = np.array([cand_dict[a] for a in aas], dtype=np.float64)
            shifted = -(es - float(np.min(es))) / kt_reu
            w = np.exp(np.clip(shifted, -50.0, 0.0))
            p = w / float(np.sum(w))
            site_probs[r.index] = (aas, p)

        by_chain_res: dict[str, list[tuple[int, str]]] = {ch: [] for ch in design_chains}
        for r in pose.residues:
            if r.chain_id in by_chain_res and r.is_polymer:
                by_chain_res[r.chain_id].append((r.index, r.aa1))

        out: list[tuple[dict[str, str], float | None]] = []
        for _ in range(int(n)):
            chain_map: dict[str, str] = {}
            log_lik = 0.0
            for ch in design_chains:
                chars: list[str] = []
                for r_idx, wt_aa in by_chain_res[ch]:
                    if r_idx in site_probs:
                        aas, probs = site_probs[r_idx]
                        pick_i = int(rng.choice(len(aas), p=probs))
                        chars.append(aas[pick_i])
                        log_lik += float(math.log(max(float(probs[pick_i]), 1e-12)))
                    else:
                        chars.append(wt_aa)
                chain_map[ch] = "".join(chars)
            out.append((chain_map, log_lik / max(len(active_sites), 1)))
        return out


class ProteinMPNNBackend:
    """MIT-licensed ProteinMPNN / LigandMPNN subprocess adapter (auto-discovers repo or CLI)."""

    def __init__(
        self,
        *,
        repo_path: str | Path | None = None,
        python_executable: str | None = None,
        model_name: str = "v_48_020",
    ) -> None:
        env_dir = os.environ.get("PROTEINMPNN_DIR")
        cand = Path(repo_path) if repo_path else (Path(env_dir) if env_dir else None)
        self.repo_path: Path | None = cand
        self.python_executable = python_executable or shutil.which("python") or "python3"
        self.model_name = str(model_name)

    @property
    def name(self) -> str:
        return f"proteinmpnn_{self.model_name}"

    def is_available(self) -> bool:
        if self.repo_path is not None and (self.repo_path / "protein_mpnn_run.py").is_file():
            return True
        return shutil.which("protein_mpnn_run") is not None

    def sample_sequences(
        self,
        pose: Pose,
        design_chains: Sequence[str],
        *,
        n: int,
        temperature: float,
        fixed_positions: Sequence[str] = (),
        seed: int = 42,
    ) -> list[tuple[dict[str, str], float | None]]:
        if not self.is_available():
            raise RuntimeError(
                "ProteinMPNNBackend is not configured. Clone ProteinMPNN (MIT license) and pass "
                "`repo_path='/path/to/ProteinMPNN'` or set `$PROTEINMPNN_DIR`, OR use Demotic's "
                "built-in `PhysicsInverseFolder()` (zero external dependencies)."
            )
        with tempfile.TemporaryDirectory(prefix="demotic_mpnn_") as tmp:
            tdir = Path(tmp)
            pdb_path = tdir / "input.pdb"
            out_dir = tdir / "out"
            pose.save(pdb_path)

            fixed_dict: dict[str, dict[str, list[int]]] = {"input": {}}
            for lbl in fixed_positions:
                if ":" in lbl:
                    ch, rest = lbl.split(":", 1)
                    num_str = "".join(c for c in rest if c.isdigit() or c == "-")
                    if num_str:
                        fixed_dict["input"].setdefault(ch.strip(), []).append(int(num_str))
            fixed_jsonl = tdir / "fixed.jsonl"
            fixed_jsonl.write_text(json.dumps(fixed_dict) + "\n", encoding="utf-8")

            if self.repo_path is not None and (self.repo_path / "protein_mpnn_run.py").is_file():
                cmd = [self.python_executable, str(self.repo_path / "protein_mpnn_run.py")]
            else:
                cmd = ["protein_mpnn_run"]
            cmd.extend(
                [
                    "--pdb_path",
                    str(pdb_path),
                    "--pdb_path_chains",
                    " ".join(design_chains),
                    "--fixed_positions_jsonl",
                    str(fixed_jsonl),
                    "--out_folder",
                    str(out_dir),
                    "--num_seq_per_target",
                    str(int(n)),
                    "--sampling_temp",
                    str(float(temperature)),
                    "--seed",
                    str(int(seed)),
                    "--model_name",
                    self.model_name,
                    "--batch_size",
                    "1",
                ]
            )
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=600.0)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"ProteinMPNN failed (exit {proc.returncode}): {proc.stderr[:400]}"
                )

            fa_files = sorted((out_dir / "seqs").glob("*.fa"))
            if not fa_files:
                raise RuntimeError(f"ProteinMPNN produced no FASTA output in {out_dir / 'seqs'}.")
            lines = [
                ln.strip()
                for ln in fa_files[0].read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            results: list[tuple[dict[str, str], float | None]] = []
            # Skip entry 0 (native reference header/sequence)
            for idx in range(2, len(lines), 2):
                hdr = lines[idx]
                seq_line = lines[idx + 1] if idx + 1 < len(lines) else ""
                score_val: float | None = None
                for tok in hdr.split(","):
                    if "score=" in tok:
                        with contextlib.suppress(ValueError):
                            score_val = -float(tok.split("score=")[1].strip())
                parts = seq_line.split("/")
                if len(parts) == len(design_chains):
                    cmap = dict(zip(design_chains, parts, strict=True))
                else:
                    cmap = {design_chains[0]: seq_line.replace("/", "")}
                results.append((cmap, score_val))
            return results[: int(n)]


def inverse_fold(
    pose: Pose,
    chains: str | Sequence[str],
    *,
    n: int = 6,
    temperatures: Sequence[float] = (0.1, 0.2),
    fixed_positions: Sequence[str] = (),
    backend: InverseFolder | None = None,
    build_poses: bool = False,
    seed: int = 42,
) -> InverseFoldReport:
    """Generate a temperature-stratified fixed-backbone sequence ensemble for ``chains`` in ``pose``."""
    design_chains = (chains,) if isinstance(chains, str) else tuple(chains)
    if not design_chains:
        raise ValueError("inverse_fold requires at least one design chain.")
    missing = set(design_chains) - set(pose.chains)
    if missing:
        raise ValueError(
            f"Design chain(s) {sorted(missing)} not found in Pose (available: {pose.chains})."
        )
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    temps = tuple(float(t) for t in temperatures)
    if not temps or any(t <= 0.0 for t in temps):
        raise ValueError(f"temperatures must be non-empty positive floats, got {temps}.")

    folder: InverseFolder = backend if backend is not None else PhysicsInverseFolder()
    native_by_chain = {ch: pose.sequence(ch) for ch in design_chains}
    sfxn = (
        ScoreFunction.beta2016(device=pose.device, param_db=pose.param_db) if build_poses else None
    )

    samples: list[InverseFoldSample] = []
    per_temp_n = max(1, int(math.ceil(int(n) / len(temps))))
    all_chain_seq_lists: dict[str, list[str]] = {ch: [] for ch in design_chains}

    sample_idx = 0
    for t_i, temp in enumerate(temps):
        if len(samples) >= n:
            break
        need = min(per_temp_n, n - len(samples))
        raw_out = folder.sample_sequences(
            pose,
            design_chains,
            n=need,
            temperature=temp,
            fixed_positions=fixed_positions,
            seed=int(seed) + 101 * t_i,
        )
        for cmap, log_lik in raw_out:
            sample_idx += 1
            matches = 0
            total_c = 0
            for ch in design_chains:
                nat = native_by_chain[ch]
                des = cmap.get(ch, nat)
                all_chain_seq_lists[ch].append(des)
                matches += sum(a == b for a, b in zip(nat, des, strict=False))
                total_c += max(len(nat), 1)
            recovery = float(matches / max(total_c, 1))

            full_chars: list[str] = []
            for ch in pose.chains:
                full_chars.append(cmap.get(ch, pose.sequence(ch)))
            full_seq = "/".join(full_chars)

            built_pose: Pose | None = None
            score_val: float | None = None
            if build_poses and sfxn is not None:
                flat_seq = "".join(full_chars)
                if not np.any(pose.ligand_mask) and len(flat_seq) == pose.n_residues:
                    built_pose = MutateSequenceMover(
                        flat_seq, scorefxn=sfxn, seed=int(seed) + sample_idx
                    ).apply(pose)
                    built_pose.name = f"{pose.name}_inv{sample_idx}"
                    score_val = float(sfxn.score(built_pose))
                else:
                    cur = pose.clone()
                    cur.name = f"{pose.name}_inv{sample_idx}"
                    by_ch_idx: dict[str, list[int]] = {}
                    for r in cur.residues:
                        if r.is_polymer:
                            by_ch_idx.setdefault(r.chain_id, []).append(r.index)
                    for ch in design_chains:
                        des = cmap.get(ch, "")
                        for r_idx, aa in zip(by_ch_idx.get(ch, []), des, strict=False):
                            if aa != cur.residues[r_idx].aa1 and aa in CANONICAL_AA1:
                                cur = MutateResidueMover(
                                    r_idx,
                                    aa,
                                    repack_radius=4.5,
                                    scorefxn=sfxn,
                                    seed=int(seed) + sample_idx,
                                ).apply(cur)
                    built_pose = cur
                    score_val = float(sfxn.score(built_pose))

            samples.append(
                InverseFoldSample(
                    sample_id=f"{pose.name}_t{temp:.2f}_s{sample_idx}",
                    temperature=temp,
                    designed_chain_sequences=dict(cmap),
                    full_sequence=full_seq,
                    native_sequence_recovery=recovery,
                    log_likelihood=log_lik,
                    score_reu=score_val,
                    pose=built_pose,
                )
            )

    # Mean per-position Shannon entropy across generated sequences (bits)
    entropies: list[float] = []
    for ch in design_chains:
        seqs = all_chain_seq_lists[ch]
        if not seqs:
            continue
        length = min(len(s) for s in seqs)
        for p_i in range(length):
            counts: dict[str, int] = {}
            for s in seqs:
                counts[s[p_i]] = counts.get(s[p_i], 0) + 1
            h = -sum((c / len(seqs)) * math.log2(c / len(seqs)) for c in counts.values())
            entropies.append(h)

    mean_rec = float(np.mean([s.native_sequence_recovery for s in samples])) if samples else 0.0
    mean_ent = float(np.mean(entropies)) if entropies else 0.0

    prov = capture_provenance(
        input_sha256=hash_pose(pose),
        parameters={
            "backend": folder.name,
            "design_chains": list(design_chains),
            "n_samples": len(samples),
            "temperatures": list(temps),
        },
        device=str(pose.device),
    )
    return InverseFoldReport(
        pose_name=pose.name,
        backend_name=folder.name,
        design_chains=design_chains,
        fixed_positions=tuple(str(x) for x in fixed_positions),
        n_samples=len(samples),
        temperatures=temps,
        mean_native_recovery=mean_rec,
        mean_shannon_entropy=mean_ent,
        samples=tuple(samples),
        provenance=prov,
    )


@dataclass(frozen=True)
class SequenceVsBackboneReport:
    """Causal diagnosis distinguishing a sequence defect from a backbone defect on a fixed interface."""

    pose_name: str
    interface: str
    backend_name: str
    native_dG_separated: float
    best_redesigned_dG_separated: float
    median_redesigned_dG_separated: float
    best_improvement_reu: float
    diagnosis: Literal["backbone_bottleneck", "sequence_improvable", "native_near_optimal"]
    explanation: str
    inverse_fold_report: InverseFoldReport
    best_sample_id: str | None = None
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "pose_name": self.pose_name,
            "interface": self.interface,
            "backend_name": self.backend_name,
            "native_dG_separated": round(self.native_dG_separated, 3),
            "best_redesigned_dG_separated": round(self.best_redesigned_dG_separated, 3),
            "median_redesigned_dG_separated": round(self.median_redesigned_dG_separated, 3),
            "best_improvement_reu": round(self.best_improvement_reu, 3),
            "diagnosis": self.diagnosis,
            "explanation": self.explanation,
            "best_sample_id": self.best_sample_id,
            "inverse_fold": self.inverse_fold_report.to_dict(),
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def evaluate_sequence_vs_backbone(
    pose: Pose,
    interface: str,
    design_chains: str | Sequence[str],
    *,
    n_samples: int = 4,
    temperatures: Sequence[float] = (0.1, 0.2),
    fixed_positions: Sequence[str] = (),
    backend: InverseFolder | None = None,
    dg_pass_threshold: float = -15.0,
    seed: int = 42,
) -> SequenceVsBackboneReport:
    """Test whether inverse-folding new sequences rescues a fixed backbone or confirms a backbone flaw."""
    inv = inverse_fold(
        pose,
        design_chains,
        n=n_samples,
        temperatures=temperatures,
        fixed_positions=fixed_positions,
        backend=backend,
        build_poses=True,
        seed=seed,
    )
    analyzer = InterfaceAnalyzer(interface, pack_separated=False)
    nat_dg = float(analyzer.analyze(pose).dG_separated)
    scored: list[tuple[float, str]] = []
    for s in inv.samples:
        if s.pose is not None:
            dg = float(analyzer.analyze(s.pose).dG_separated)
            scored.append((dg, s.sample_id))

    if not scored:
        best_dg = med_dg = nat_dg
        best_id = None
    else:
        scored.sort(key=lambda kv: kv[0])
        best_dg, best_id = scored[0]
        med_dg = float(np.median([v for v, _ in scored]))

    impr = nat_dg - best_dg  # positive means redesigned sequence improved (lowered) dG_separated
    if best_dg <= dg_pass_threshold and nat_dg > dg_pass_threshold:
        diag: Literal["backbone_bottleneck", "sequence_improvable", "native_near_optimal"] = (
            "sequence_improvable"
        )
        expl = (
            f"Sequence defect confirmed: native dG={nat_dg:.2f} REU failed threshold {dg_pass_threshold:.1f}, "
            f"but inverse-folded `{best_id}` reached {best_dg:.2f} REU (improvement {impr:+.2f} REU) on the SAME backbone."
        )
    elif impr >= 2.0:
        diag = "sequence_improvable"
        expl = (
            f"Sequence headroom available: `{best_id}` improved dG_separated by {impr:+.2f} REU "
            f"({nat_dg:.2f} -> {best_dg:.2f} REU) on the fixed backbone."
        )
    elif nat_dg > dg_pass_threshold and best_dg > dg_pass_threshold:
        diag = "backbone_bottleneck"
        expl = (
            f"Backbone bottleneck: neither native ({nat_dg:.2f} REU) nor {len(scored)} inverse-folded "
            f"sequences (best={best_dg:.2f} REU) cleared {dg_pass_threshold:.1f} REU. Regenerate the backbone."
        )
    else:
        diag = "native_near_optimal"
        expl = (
            f"Native sequence is already near-optimal on this backbone (native={nat_dg:.2f} vs "
            f"best redesign={best_dg:.2f} REU)."
        )

    prov = capture_provenance(
        input_sha256=hash_pose(pose),
        parameters={"interface": interface, "n_samples": n_samples, "diagnosis": diag},
        device=str(pose.device),
    )
    return SequenceVsBackboneReport(
        pose_name=pose.name,
        interface=interface,
        backend_name=inv.backend_name,
        native_dG_separated=nat_dg,
        best_redesigned_dG_separated=best_dg,
        median_redesigned_dG_separated=med_dg,
        best_improvement_reu=impr,
        diagnosis=diag,
        explanation=expl,
        inverse_fold_report=inv,
        best_sample_id=best_id,
        provenance=prov,
    )
