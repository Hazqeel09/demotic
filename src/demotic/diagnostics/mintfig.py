"""Proof-Carrying Publication Figure & Artifact Minter (`demotic.diagnostics.mintfig`, Layer 6).

Inspired by ``blaiszik/mintfig`` / ``mintmatter`` / ``mintchip`` and Antigravity for Science
``visualizations-artifacts`` — generates deterministic, zero-matplotlib, journal-ready vector SVG
and TrueType-rendered Pillow PNG figures directly from Demotic/ARAH data payloads AND
cryptographically seals EVERY plotted data point, axis bound, and caption claim into a verifiable
``*.mint.json`` sidecar (plus embedded SVG ``<metadata>``) so NO LLM or human can ever publish a
figure whose numbers drift from the underlying experimental or benchmark artifact.

Also provides ``seal_publication_figure`` so custom multi-panel matplotlib/external figures can
receive the exact same 4-hash ``demotic.mintfig.v1`` cryptographic sidecar verifiable by
``verify_minted_figure``.

Supported journal column presets (Okabe-Ito colorblind-safe palette):
  - ``nature_single`` (89 mm), ``nature_double`` (183 mm), ``science_single`` (85 mm),
    ``cell_double`` (174 mm), ``neurips_full`` (140 mm).
Supported figure kinds:
  - ``pareto_front``: 2D scatter + highlighted non-dominated Pareto frontier + labels + legend
  - ``calibration_reliability``: calibration curve vs perfect diagonal
  - ``boltzmann_landscape``: energy vs Boltzmann probability / state landscape
  - ``pk_dosing_window``: multi-dose PK concentration-time curve + C_eff / C_tox therapeutic window
  - ``benchmark_shootout``: vertical bars + optional 95% CI ``yerr`` error bars + value annotations
  - ``hla_immunogenicity_profile``: per-residue epitope density curve
  - ``custom``: externally rendered SVG/PNG sealed via ``seal_publication_figure``
"""

from __future__ import annotations

import contextlib
import hashlib
import html
import io
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont

from demotic.core.crypto import (
    KNOWN_INTEGRITY_MODES,
    IntegrityMode,
    VerificationStatus,
    canonical_json_bytes,
    compute_verification_status,
    ed25519_public_key_from_private,
    resolve_ed25519_private_key,
    resolve_ed25519_public_key,
    seal_bytes,
    sign_dsse_envelope,
    verify_sealed_bytes,
)
from demotic.core.evidence import DemoticReport
from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.core.utils import atomic_write_bytes, atomic_write_json, atomic_write_text
from demotic.theorems import (
    TheoremCertificate,
    attest_theorem_certificate,
    verify_theorem_certificate_provenance,
)

_SAFE_FIGURE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")


def _validate_figure_id(figure_id: str) -> str:
    """Reject path traversal, slashes, or invalid characters in figure_id."""
    if not isinstance(figure_id, str) or not figure_id.strip():
        raise ValueError("figure_id must be non-empty.")
    fid = figure_id.strip()
    if ".." in fid or "/" in fid or "\\" in fid or _SAFE_FIGURE_ID_RE.match(fid) is None:
        raise ValueError(
            f"Unsafe figure_id {figure_id!r}: must match ^[A-Za-z0-9][A-Za-z0-9_.-]{{0,127}}$ "
            "and must not contain '/', '\\', or '..'."
        )
    return fid


FigureKind = Literal[
    "pareto_front",
    "calibration_reliability",
    "boltzmann_landscape",
    "pk_dosing_window",
    "benchmark_shootout",
    "hla_immunogenicity_profile",
    "custom",
]
JournalStyle = Literal[
    "nature_single", "nature_double", "science_single", "cell_double", "neurips_full"
]

MINTFIG_SCHEMA_VERSION: str = "demotic.mintfig.v1"
MINTFIG_CRYPTO_DOMAIN: str = "demotic.mintfig.v1"
MAX_CLAIM_TOLERANCE: float = 0.1  # Hard upper cap preventing tol=1e9 claim-audit bypass


def _validate_claim_tolerance(tol: float) -> float:
    """Validate claim_tolerance strictly: finite float in [0.0, MAX_CLAIM_TOLERANCE]."""
    if isinstance(tol, bool) or not isinstance(tol, (int, float)):
        raise ValueError(
            f"claim_tolerance must be a finite number in [0, {MAX_CLAIM_TOLERANCE}], got {tol!r}."
        )
    fv = float(tol)
    if not math.isfinite(fv) or fv < 0.0 or fv > MAX_CLAIM_TOLERANCE:
        raise ValueError(
            f"claim_tolerance must be finite in [0.0, {MAX_CLAIM_TOLERANCE}], got {tol!r}."
        )
    return fv


def _validate_caption_claims(claims: Mapping[str, float] | None) -> dict[str, float]:
    """Validate caption_claims keys and ensure every claimed value is a finite real number."""
    out: dict[str, float] = {}
    for k, v in (claims or {}).items():
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"Caption claim {k!r} must be a finite number, got {v!r}.")
        fv = float(v)
        if not math.isfinite(fv):
            raise ValueError(f"Caption claim {k!r} must be finite (got {v!r}).")
        out[str(k)] = fv
    return out


# Okabe-Ito colorblind-safe scientific palette (hex & RGB)
OKABE_ITO_HEX: tuple[str, ...] = (
    "#0072B2",  # Prussian blue
    "#D55E00",  # Vermilion
    "#009E73",  # Bluish green
    "#E69F00",  # Orange
    "#CC79A7",  # Reddish purple
    "#56B4E9",  # Sky blue
)
OKABE_ITO_RGB: tuple[tuple[int, int, int], ...] = (
    (0, 114, 178),
    (213, 94, 0),
    (0, 158, 115),
    (230, 159, 0),
    (204, 121, 167),
    (86, 180, 233),
)

JOURNAL_DIMENSIONS_PX: dict[str, tuple[int, int]] = {
    "nature_single": (900, 620),
    "nature_double": (1400, 720),
    "science_single": (880, 600),
    "cell_double": (1360, 720),
    "neurips_full": (1100, 660),
}


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _normalize_for_json_hash(obj: Any) -> Any:
    """Recursively normalize embedded dataclasses/reports (e.g. TheoremCertificate) for canonical hashing."""
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "to_dict") and callable(obj.to_dict):
        return _normalize_for_json_hash(obj.to_dict())
    if isinstance(obj, Mapping):
        return {str(k): _normalize_for_json_hash(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_normalize_for_json_hash(v) for v in obj]
    return obj


def _sha256_json(obj: Any) -> str:
    txt = json.dumps(
        _normalize_for_json_hash(obj),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        allow_nan=False,
    )
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Load a crisp TrueType font for Pillow PNG rendering with clean portable fallbacks."""
    repo_root = Path(__file__).resolve().parents[3]
    candidates: list[tuple[Path, bool]] = [
        (repo_root / "assets" / "fonts" / "InterVariable.ttf", True),
    ]
    if bold:
        candidates.extend(
            [
                (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"), False),
                (Path("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"), False),
                (Path("/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf"), False),
                (Path("/usr/share/fonts/opentype/urw-base35/NimbusSans-Bold.otf"), False),
            ]
        )
    else:
        candidates.extend(
            [
                (Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"), False),
                (Path("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"), False),
                (Path("/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf"), False),
                (Path("/usr/share/fonts/opentype/urw-base35/NimbusSans-Regular.otf"), False),
            ]
        )
    for font_path, is_variable in candidates:
        if font_path.is_file():
            try:
                font = ImageFont.truetype(str(font_path), size=size)
                if is_variable and bold:
                    with contextlib.suppress(Exception):
                        font.set_variation_by_axes([700])
                return font
            except Exception:
                continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _text_size(
    draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont | ImageFont.ImageFont
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def _draw_dashed_line_png(
    draw: ImageDraw.ImageDraw,
    p0: tuple[float, float],
    p1: tuple[float, float],
    *,
    fill: tuple[int, int, int],
    width: int = 2,
    dash: float = 8.0,
    gap: float = 5.0,
) -> None:
    dx = p1[0] - p0[0]
    dy = p1[1] - p0[1]
    dist = math.hypot(dx, dy)
    if dist < 1e-6:
        return
    ux, uy = dx / dist, dy / dist
    pos = 0.0
    while pos < dist:
        end = min(dist, pos + dash)
        draw.line(
            [(p0[0] + ux * pos, p0[1] + uy * pos), (p0[0] + ux * end, p0[1] + uy * end)],
            fill=fill,
            width=width,
        )
        pos += dash + gap


@dataclass(frozen=True)
class MintedFigureReport:
    """Cryptographically sealed publication figure artifact (SVG + PNG + claim-audited sidecar)."""

    figure_id: str
    kind: FigureKind
    journal_style: JournalStyle
    svg_path: str
    png_path: str
    sidecar_path: str
    svg_sha256: str
    png_sha256: str
    source_data_sha256: str
    sidecar_sha256: str
    n_points_plotted: int
    n_claims_verified: int
    summary: str
    integrity_mode: IntegrityMode = "integrity_only_unkeyed_sha256"
    sidecar_hmac_sha256: str | None = None
    dsse_envelope: dict[str, object] | None = None
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": MINTFIG_SCHEMA_VERSION,
            "figure_id": self.figure_id,
            "kind": self.kind,
            "journal_style": self.journal_style,
            "svg_path": self.svg_path,
            "png_path": self.png_path,
            "sidecar_path": self.sidecar_path,
            "svg_sha256": self.svg_sha256,
            "png_sha256": self.png_sha256,
            "source_data_sha256": self.source_data_sha256,
            "sidecar_sha256": self.sidecar_sha256,
            "integrity_mode": self.integrity_mode,
            "sidecar_hmac_sha256": self.sidecar_hmac_sha256,
            "dsse_envelope": self.dsse_envelope,
            "n_points_plotted": self.n_points_plotted,
            "n_claims_verified": self.n_claims_verified,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class FigureVerificationReport:
    """Independent integrity, cryptographic attestation & claim-vs-data audit of a minted publication figure."""

    sidecar_path: str
    verified: bool
    svg_hash_ok: bool
    png_hash_ok: bool
    source_hash_ok: bool
    claims_ok: bool
    failed_checks: tuple[str, ...]
    summary: str
    integrity_mode: IntegrityMode = "integrity_only_unkeyed_sha256"
    verification_status: VerificationStatus = "integrity_only"
    cryptographically_attested: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "sidecar_path": self.sidecar_path,
            "verified": self.verified,
            "verification_status": self.verification_status,
            "cryptographically_attested": self.cryptographically_attested,
            "integrity_mode": self.integrity_mode,
            "svg_hash_ok": self.svg_hash_ok,
            "png_hash_ok": self.png_hash_ok,
            "source_hash_ok": self.source_hash_ok,
            "claims_ok": self.claims_ok,
            "failed_checks": list(self.failed_checks),
            "summary": self.summary,
        }


def _extract_series(
    kind: FigureKind,
    data: Mapping[str, Any],
) -> tuple[list[float], list[float], list[str], dict[str, float], list[float] | None, str, str]:
    """Normalize supported Demotic/ARAH payloads into ``(xs, ys, labels, bands, yerr, xlabel, ylabel)``."""
    bands: dict[str, float] = {}
    if kind == "pareto_front":
        xs = [float(v) for v in data["x"]]
        ys = [float(v) for v in data["y"]]
        labels = [str(v) for v in data.get("labels", [f"P{i + 1}" for i in range(len(xs))])]
        xlabel = str(data.get("xlabel", "Objective 1"))
        ylabel = str(data.get("ylabel", "Objective 2"))
    elif kind == "calibration_reliability":
        xs = [float(v) for v in data["bin_mean_probs"]]
        ys = [float(v) for v in data["bin_empirical_rates"]]
        labels = [f"B{i + 1}" for i in range(len(xs))]
        xlabel = str(data.get("xlabel", "Predicted Probability"))
        ylabel = str(data.get("ylabel", "Empirical Positive Rate"))
    elif kind == "boltzmann_landscape":
        states = data.get("states")
        if isinstance(states, Sequence) and states and isinstance(states[0], Mapping):
            xs = [float(s["energy_kcal_mol"]) for s in states]
            ys = [float(s["boltzmann_weight"]) for s in states]
            labels = [str(s.get("state_id", f"S{i}")) for i, s in enumerate(states)]
        else:
            xs = [float(v) for v in data["energies"]]
            ys = [float(v) for v in data["weights"]]
            labels = [f"S{i}" for i in range(len(xs))]
        xlabel = str(data.get("xlabel", "Energy (kcal/mol)"))
        ylabel = str(data.get("ylabel", "Boltzmann Weight"))
    elif kind == "pk_dosing_window":
        xs = [float(v) for v in data["trajectory_time_h"]]
        ys = [float(v) for v in data["trajectory_conc_mg_L"]]
        labels = []
        if "c_eff_mg_L" in data:
            bands["c_eff"] = float(data["c_eff_mg_L"])
        if "c_tox_mg_L" in data:
            bands["c_tox"] = float(data["c_tox_mg_L"])
        xlabel = str(data.get("xlabel", "Time (h)"))
        ylabel = str(data.get("ylabel", "Concentration (mg/L)"))
    elif kind == "benchmark_shootout":
        labels = [str(v) for v in data["models"]]
        ys = [float(v) for v in data["scores"]]
        xs = [float(i) for i in range(len(ys))]
        xlabel = str(data.get("xlabel", "Model / Arm"))
        ylabel = str(data.get("ylabel", "Score"))
    elif kind == "hla_immunogenicity_profile":
        ys = [float(v) for v in data["per_residue_epitope_density"]]
        xs = [float(i + 1) for i in range(len(ys))]
        labels = []
        xlabel = str(data.get("xlabel", "Residue Position"))
        ylabel = str(data.get("ylabel", "Strong HLA Epitope Hits"))
    else:
        raise ValueError(
            f"Figure kind {kind!r} cannot be auto-rendered; use seal_publication_figure() for custom figures."
        )

    if not xs or len(xs) != len(ys):
        raise ValueError(f"Figure `{kind}` requires non-empty matching x/y series.")
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in zip(xs, ys, strict=True)):
        raise ValueError(f"Figure `{kind}` data contains NaN or Inf.")

    raw_yerr = data.get("yerr", data.get("ci95"))
    yerr: list[float] | None = None
    if raw_yerr is not None:
        yerr = [float(v) for v in raw_yerr]
        if len(yerr) != len(ys):
            raise ValueError(
                f"Figure `{kind}` yerr length ({len(yerr)}) must match y length ({len(ys)})."
            )
        if not all(math.isfinite(e) and e >= 0.0 for e in yerr):
            raise ValueError(f"Figure `{kind}` yerr values must be finite and non-negative.")

    return xs, ys, labels, bands, yerr, xlabel, ylabel


def _compute_pareto_frontier_indices(
    xs: list[float],
    ys: list[float],
    directions: tuple[str, str] = ("max", "max"),
) -> list[int]:
    """Return non-dominated Pareto-frontier point indices sorted by x ascending."""
    sx_sign = 1.0 if str(directions[0]).lower().startswith("max") else -1.0
    sy_sign = 1.0 if str(directions[1]).lower().startswith("max") else -1.0
    n = len(xs)
    frontier: list[int] = []
    for i in range(n):
        xi, yi = sx_sign * xs[i], sy_sign * ys[i]
        dominated = False
        for j in range(n):
            if i == j:
                continue
            xj, yj = sx_sign * xs[j], sy_sign * ys[j]
            if xj >= xi and yj >= yi and (xj > xi or yj > yi):
                dominated = True
                break
        if not dominated:
            frontier.append(i)
    frontier.sort(key=lambda idx: (xs[idx], ys[idx]))
    return frontier


def _collect_artifact_facts(
    obj: Any,
    prefix: str = "",
) -> tuple[dict[str, float], dict[str, list[tuple[str, float]]], set[str]]:
    """Collect canonical dotted paths, bare-leaf source lists, and exact-integer paths without silent overwrite."""
    full_facts: dict[str, float] = {}
    leaf_entries: dict[str, list[tuple[str, float]]] = {}
    int_paths: set[str] = set()

    def _walk(node: Any, cur_prefix: str) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                ks = str(k)
                key = f"{cur_prefix}.{ks}" if cur_prefix else ks
                if (
                    isinstance(v, (int, float))
                    and not isinstance(v, bool)
                    and math.isfinite(float(v))
                ):
                    fv = float(v)
                    full_facts[key] = fv
                    leaf_entries.setdefault(ks, []).append((key, fv))
                    if isinstance(v, int):
                        int_paths.add(key)
                elif isinstance(v, (Mapping, list, tuple)):
                    _walk(v, key)
        elif isinstance(node, (list, tuple)):
            for i, v in enumerate(node):
                if isinstance(v, Mapping):
                    _walk(v, f"{cur_prefix}[{i}]")

    _walk(obj, prefix)
    return full_facts, leaf_entries, int_paths


def _audit_claims_against_data(
    claims: Mapping[str, float],
    data: Mapping[str, Any],
    xs: list[float],
    ys: list[float],
    tol: float = 1e-3,
    abs_tol: float | None = None,
) -> tuple[bool, list[str]]:
    """Verify every numeric caption claim against underlying artifact keys or plotted series summaries."""
    derived: dict[str, float] = {}
    if xs and ys:
        derived = {
            "n_points": float(len(xs)),
            "x_min": min(xs),
            "x_max": max(xs),
            "y_min": min(ys),
            "y_max": max(ys),
            "y_mean": sum(ys) / len(ys),
        }
    full_facts, leaf_entries, _int_paths = _collect_artifact_facts(data)
    eff_abs_tol = float(min(float(tol), 1e-6)) if abs_tol is None else float(abs_tol)

    failures: list[str] = []
    for k, claimed in claims.items():
        val_c = float(claimed)
        if k in full_facts:
            actual = full_facts[k]
        elif k in leaf_entries and len({round(v, 12) for _, v in leaf_entries[k]}) == 1:
            actual = leaf_entries[k][0][1]
        elif k in derived:
            actual = derived[k]
        elif k in leaf_entries:
            paths = [p for p, _ in leaf_entries[k]]
            failures.append(
                f"Claim key {k!r} is ambiguous across nested paths {paths}; use a dotted path."
            )
            continue
        else:
            failures.append(f"Claim key {k!r} not found in source data or plotted summaries.")
            continue
        eff_tol = eff_abs_tol + float(tol) * abs(actual)
        if abs(actual - val_c) > eff_tol:
            failures.append(
                f"Claim {k!r} drifted: claimed={val_c} vs actual={actual:.6g} (tol={eff_tol:.4g})."
            )
    return len(failures) == 0, failures


def _render_svg_and_png(
    *,
    kind: FigureKind,
    title: str,
    subtitle: str,
    xs: list[float],
    ys: list[float],
    labels: list[str],
    bands: dict[str, float],
    yerr: list[float] | None,
    xlabel: str,
    ylabel: str,
    width: int,
    height: int,
    metadata_json: str,
    pareto_directions: tuple[str, str] = ("max", "max"),
) -> tuple[str, Image.Image]:
    """Deterministically render crisp vector SVG + TrueType-matched Pillow PNG."""
    pad_l, pad_r, pad_t, pad_b = 112, 54, 94, 94
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    y_candidates = list(ys) + list(bands.values())
    if yerr is not None:
        y_candidates.extend([y - e for y, e in zip(ys, yerr, strict=True)])
        y_candidates.extend([y + e for y, e in zip(ys, yerr, strict=True)])

    xmin, xmax = min(xs), max(xs)
    ymin = min(y_candidates)
    ymax = max(y_candidates)
    if kind == "calibration_reliability":
        xmin, xmax, ymin, ymax = 0.0, 1.0, 0.0, 1.0
    if xmax - xmin < 1e-12:
        xmin -= 0.5
        xmax += 0.5
    if ymax - ymin < 1e-12:
        ymin -= 0.5
        ymax += 0.5
    else:
        margin_y = 0.10 * (ymax - ymin)
        ymin = (
            min(0.0, ymin)
            if kind in ("benchmark_shootout", "hla_immunogenicity_profile", "pk_dosing_window")
            else (ymin - margin_y)
        )
        ymax += margin_y

    def sx(x: float) -> float:
        return pad_l + ((x - xmin) / (xmax - xmin)) * pw

    def sy(y: float) -> float:
        return pad_t + ph - ((y - ymin) / (ymax - ymin)) * ph

    frontier_idx: list[int] = (
        _compute_pareto_frontier_indices(xs, ys, pareto_directions)
        if kind == "pareto_front"
        else []
    )
    frontier_set = set(frontier_idx)

    # --- SVG generation ---
    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"  <metadata>{html.escape(metadata_json)}</metadata>",
        '  <rect width="100%" height="100%" fill="#FAF9F6"/>',
        f'  <text x="{pad_l}" y="38" font-family="Inter,Helvetica,Arial,sans-serif" font-size="22" font-weight="700" fill="#14171D">{html.escape(title)}</text>',
        f'  <text x="{pad_l}" y="62" font-family="Inter,Helvetica,Arial,sans-serif" font-size="13" fill="#545A66">{html.escape(subtitle)}</text>',
    ]

    # Gridlines & Y-ticks (5 ticks)
    for t_idx in range(5):
        frac = t_idx / 4.0
        yv = ymin + frac * (ymax - ymin)
        yp = sy(yv)
        svg_parts.append(
            f'  <line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + pw}" y2="{yp:.1f}" stroke="#E3E6EA" stroke-width="1"/>'
        )
        svg_parts.append(
            f'  <text x="{pad_l - 12}" y="{yp + 4:.1f}" text-anchor="end" font-family="Inter,Helvetica,Arial,sans-serif" font-size="12" fill="#545A66">{yv:.3g}</text>'
        )

    # Therapeutic window band for PK
    if "c_eff" in bands and "c_tox" in bands:
        y_top = sy(bands["c_tox"])
        y_bot = sy(bands["c_eff"])
        svg_parts.append(
            f'  <rect x="{pad_l}" y="{y_top:.1f}" width="{pw}" height="{max(1.0, y_bot - y_top):.1f}" fill="#009E73" fill-opacity="0.12"/>'
        )
        svg_parts.append(
            f'  <line x1="{pad_l}" y1="{y_top:.1f}" x2="{pad_l + pw}" y2="{y_top:.1f}" stroke="#D55E00" stroke-dasharray="6,4" stroke-width="1.5"/>'
        )
        svg_parts.append(
            f'  <line x1="{pad_l}" y1="{y_bot:.1f}" x2="{pad_l + pw}" y2="{y_bot:.1f}" stroke="#009E73" stroke-dasharray="6,4" stroke-width="1.5"/>'
        )
        svg_parts.append(
            f'  <text x="{pad_l + pw - 6}" y="{y_top - 5:.1f}" text-anchor="end" font-family="Inter,Helvetica,Arial,sans-serif" font-size="11" font-weight="600" fill="#D55E00">C_tox ({bands["c_tox"]:.3g})</text>'
        )
        svg_parts.append(
            f'  <text x="{pad_l + pw - 6}" y="{y_bot - 5:.1f}" text-anchor="end" font-family="Inter,Helvetica,Arial,sans-serif" font-size="11" font-weight="600" fill="#009E73">C_eff ({bands["c_eff"]:.3g})</text>'
        )

    # Perfect diagonal for calibration
    if kind == "calibration_reliability":
        svg_parts.append(
            f'  <line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(1):.1f}" y2="{sy(1):.1f}" stroke="#9AA0A6" stroke-dasharray="6,4" stroke-width="1.5"/>'
        )

    # Axes frame
    svg_parts.append(
        f'  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#14171D" stroke-width="1.5"/>'
    )
    svg_parts.append(
        f'  <line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#14171D" stroke-width="1.5"/>'
    )

    # Plot geometry (SVG)
    if kind == "benchmark_shootout":
        bar_w = max(14.0, (pw / max(len(ys), 1)) * 0.55)
        for i, (_xv, yv) in enumerate(zip(xs, ys, strict=True)):
            cx = pad_l + (i + 0.5) * (pw / len(ys))
            y0 = sy(max(0.0, ymin))
            y1 = sy(yv)
            col = OKABE_ITO_HEX[i % len(OKABE_ITO_HEX)]
            svg_parts.append(
                f'  <rect x="{cx - bar_w / 2:.1f}" y="{min(y0, y1):.1f}" width="{bar_w:.1f}" height="{abs(y0 - y1):.1f}" fill="{col}" rx="3"/>'
            )
            top_annot_y = min(y0, y1) - 8.0
            if yerr is not None:
                ye_lo = sy(yv - yerr[i])
                ye_hi = sy(yv + yerr[i])
                cap = min(10.0, bar_w * 0.3)
                svg_parts.append(
                    f'  <line x1="{cx:.1f}" y1="{ye_hi:.1f}" x2="{cx:.1f}" y2="{ye_lo:.1f}" stroke="#14171D" stroke-width="1.6"/>'
                )
                svg_parts.append(
                    f'  <line x1="{cx - cap:.1f}" y1="{ye_hi:.1f}" x2="{cx + cap:.1f}" y2="{ye_hi:.1f}" stroke="#14171D" stroke-width="1.6"/>'
                )
                svg_parts.append(
                    f'  <line x1="{cx - cap:.1f}" y1="{ye_lo:.1f}" x2="{cx + cap:.1f}" y2="{ye_lo:.1f}" stroke="#14171D" stroke-width="1.6"/>'
                )
                top_annot_y = min(top_annot_y, ye_hi - 7.0)
            svg_parts.append(
                f'  <text x="{cx:.1f}" y="{top_annot_y:.1f}" text-anchor="middle" font-family="Inter,Helvetica,Arial,sans-serif" font-size="11" font-weight="600" fill="#14171D">{yv:.3g}</text>'
            )
            lbl = labels[i] if i < len(labels) else f"M{i + 1}"
            svg_parts.append(
                f'  <text x="{cx:.1f}" y="{pad_t + ph + 22}" text-anchor="middle" font-family="Inter,Helvetica,Arial,sans-serif" font-size="12" fill="#14171D">{html.escape(lbl)}</text>'
            )
    else:
        pts_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys, strict=True))
        if kind in ("pk_dosing_window", "hla_immunogenicity_profile", "calibration_reliability"):
            svg_parts.append(
                f'  <polyline fill="none" stroke="{OKABE_ITO_HEX[0]}" stroke-width="2.5" points="{pts_str}"/>'
            )
        if kind == "pareto_front" and len(frontier_idx) >= 2:
            f_pts = " ".join(f"{sx(xs[i]):.1f},{sy(ys[i]):.1f}" for i in frontier_idx)
            svg_parts.append(
                f'  <polyline fill="none" stroke="{OKABE_ITO_HEX[1]}" stroke-dasharray="6,3" stroke-width="2.0" points="{f_pts}"/>'
            )
        if yerr is not None:
            for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
                cxp = sx(x)
                ye_lo = sy(y - yerr[i])
                ye_hi = sy(y + yerr[i])
                svg_parts.append(
                    f'  <line x1="{cxp:.1f}" y1="{ye_hi:.1f}" x2="{cxp:.1f}" y2="{ye_lo:.1f}" stroke="#14171D" stroke-width="1.3"/>'
                )
        if kind in ("pareto_front", "calibration_reliability", "boltzmann_landscape"):
            for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
                if kind == "pareto_front":
                    is_front = i in frontier_set
                    col = OKABE_ITO_HEX[1] if is_front else OKABE_ITO_HEX[0]
                    rad = 6.5 if is_front else 5.0
                else:
                    col = OKABE_ITO_HEX[0]
                    rad = 5.5
                cxp, cyp = sx(x), sy(y)
                svg_parts.append(
                    f'  <circle cx="{cxp:.1f}" cy="{cyp:.1f}" r="{rad:.1f}" fill="{col}" stroke="#FAF9F6" stroke-width="1.3"/>'
                )
                if i < len(labels) and labels[i] and (kind == "pareto_front" or len(xs) <= 12):
                    svg_parts.append(
                        f'  <text x="{cxp + 8:.1f}" y="{cyp - 6:.1f}" font-family="Inter,Helvetica,Arial,sans-serif" font-size="11" fill="#14171D">{html.escape(labels[i])}</text>'
                    )
        for t_idx in range(5):
            frac = t_idx / 4.0
            xv = xmin + frac * (xmax - xmin)
            xp = sx(xv)
            svg_parts.append(
                f'  <text x="{xp:.1f}" y="{pad_t + ph + 22}" text-anchor="middle" font-family="Inter,Helvetica,Arial,sans-serif" font-size="12" fill="#545A66">{xv:.3g}</text>'
            )
        if kind == "pareto_front":
            lx = pad_l + pw - 154
            ly = pad_t + 12
            svg_parts.append(
                f'  <rect x="{lx}" y="{ly}" width="144" height="48" rx="4" fill="#FAF9F6" fill-opacity="0.92" stroke="#D2D6DC" stroke-width="1"/>'
            )
            svg_parts.append(
                f'  <circle cx="{lx + 14}" cy="{ly + 15}" r="5" fill="{OKABE_ITO_HEX[1]}"/>'
            )
            svg_parts.append(
                f'  <text x="{lx + 26}" y="{ly + 19}" font-family="Inter,Helvetica,Arial,sans-serif" font-size="11" fill="#14171D">Pareto Frontier</text>'
            )
            svg_parts.append(
                f'  <circle cx="{lx + 14}" cy="{ly + 34}" r="4.5" fill="{OKABE_ITO_HEX[0]}"/>'
            )
            svg_parts.append(
                f'  <text x="{lx + 26}" y="{ly + 38}" font-family="Inter,Helvetica,Arial,sans-serif" font-size="11" fill="#14171D">Dominated</text>'
            )

    # Axis labels (SVG)
    svg_parts.append(
        f'  <text x="{pad_l + pw / 2:.1f}" y="{height - 20}" text-anchor="middle" font-family="Inter,Helvetica,Arial,sans-serif" font-size="14" font-weight="600" fill="#14171D">{html.escape(xlabel)}</text>'
    )
    svg_parts.append(
        f'  <text x="26" y="{pad_t + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 26 {pad_t + ph / 2:.1f})" font-family="Inter,Helvetica,Arial,sans-serif" font-size="14" font-weight="600" fill="#14171D">{html.escape(ylabel)}</text>'
    )
    svg_parts.append("</svg>")
    svg_text = "\n".join(svg_parts) + "\n"

    # --- Pillow PNG rendering (TrueType font parity with SVG) ---
    img = Image.new("RGB", (width, height), (250, 249, 246))
    draw = ImageDraw.Draw(img)
    font_title = _load_font(22, bold=True)
    font_sub = _load_font(13, bold=False)
    font_axis = _load_font(14, bold=True)
    font_tick = _load_font(12, bold=False)
    font_annot = _load_font(11, bold=True)
    font_small = _load_font(11, bold=False)

    draw.text((pad_l, 16), title, fill=(20, 23, 29), font=font_title)
    draw.text((pad_l, 48), subtitle, fill=(84, 90, 102), font=font_sub)

    for t_idx in range(5):
        frac = t_idx / 4.0
        yv = ymin + frac * (ymax - ymin)
        yp = int(round(sy(yv)))
        draw.line([(pad_l, yp), (pad_l + pw, yp)], fill=(227, 230, 234), width=1)
        tick_str = f"{yv:.3g}"
        tw, th = _text_size(draw, tick_str, font_tick)
        draw.text((pad_l - 12 - tw, yp - th // 2), tick_str, fill=(84, 90, 102), font=font_tick)

    if "c_eff" in bands and "c_tox" in bands:
        y_top = int(round(sy(bands["c_tox"])))
        y_bot = int(round(sy(bands["c_eff"])))
        draw.rectangle(
            [pad_l, min(y_top, y_bot), pad_l + pw, max(y_top, y_bot)], fill=(228, 244, 238)
        )
        _draw_dashed_line_png(
            draw, (pad_l, y_top), (pad_l + pw, y_top), fill=OKABE_ITO_RGB[1], width=2
        )
        _draw_dashed_line_png(
            draw, (pad_l, y_bot), (pad_l + pw, y_bot), fill=OKABE_ITO_RGB[2], width=2
        )
        tox_txt = f"C_tox ({bands['c_tox']:.3g})"
        eff_txt = f"C_eff ({bands['c_eff']:.3g})"
        tw_t, th_t = _text_size(draw, tox_txt, font_annot)
        tw_e, th_e = _text_size(draw, eff_txt, font_annot)
        draw.text(
            (pad_l + pw - 6 - tw_t, y_top - th_t - 4),
            tox_txt,
            fill=OKABE_ITO_RGB[1],
            font=font_annot,
        )
        draw.text(
            (pad_l + pw - 6 - tw_e, y_bot - th_e - 4),
            eff_txt,
            fill=OKABE_ITO_RGB[2],
            font=font_annot,
        )

    if kind == "calibration_reliability":
        _draw_dashed_line_png(draw, (sx(0), sy(0)), (sx(1), sy(1)), fill=(154, 160, 166), width=2)

    draw.line([(pad_l, pad_t), (pad_l, pad_t + ph)], fill=(20, 23, 29), width=2)
    draw.line([(pad_l, pad_t + ph), (pad_l + pw, pad_t + ph)], fill=(20, 23, 29), width=2)

    if kind == "benchmark_shootout":
        bar_w = max(14, int((pw / max(len(ys), 1)) * 0.55))
        for i, yv in enumerate(ys):
            cx = int(round(pad_l + (i + 0.5) * (pw / len(ys))))
            y0 = int(round(sy(max(0.0, ymin))))
            y1 = int(round(sy(yv)))
            draw.rectangle(
                [cx - bar_w // 2, min(y0, y1), cx + bar_w // 2, max(y0, y1)],
                fill=OKABE_ITO_RGB[i % len(OKABE_ITO_RGB)],
            )
            top_annot_y = min(y0, y1) - 6
            if yerr is not None:
                ye_lo = int(round(sy(yv - yerr[i])))
                ye_hi = int(round(sy(yv + yerr[i])))
                cap = max(4, min(10, int(bar_w * 0.3)))
                draw.line([(cx, ye_hi), (cx, ye_lo)], fill=(20, 23, 29), width=2)
                draw.line([(cx - cap, ye_hi), (cx + cap, ye_hi)], fill=(20, 23, 29), width=2)
                draw.line([(cx - cap, ye_lo), (cx + cap, ye_lo)], fill=(20, 23, 29), width=2)
                top_annot_y = min(top_annot_y, ye_hi - 5)
            val_txt = f"{yv:.3g}"
            vw, vh = _text_size(draw, val_txt, font_annot)
            draw.text((cx - vw // 2, top_annot_y - vh), val_txt, fill=(20, 23, 29), font=font_annot)
            lbl = labels[i] if i < len(labels) else f"M{i + 1}"
            lw, _lh = _text_size(draw, lbl, font_tick)
            draw.text((cx - lw // 2, pad_t + ph + 10), lbl, fill=(20, 23, 29), font=font_tick)
    else:
        coords_px = [(int(round(sx(x))), int(round(sy(y)))) for x, y in zip(xs, ys, strict=True)]
        if len(coords_px) >= 2 and kind in (
            "pk_dosing_window",
            "hla_immunogenicity_profile",
            "calibration_reliability",
        ):
            draw.line(coords_px, fill=OKABE_ITO_RGB[0], width=3)
        if kind == "pareto_front" and len(frontier_idx) >= 2:
            for k_idx in range(len(frontier_idx) - 1):
                a = frontier_idx[k_idx]
                b = frontier_idx[k_idx + 1]
                _draw_dashed_line_png(
                    draw,
                    (sx(xs[a]), sy(ys[a])),
                    (sx(xs[b]), sy(ys[b])),
                    fill=OKABE_ITO_RGB[1],
                    width=2,
                )
        if yerr is not None:
            for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
                cxp = int(round(sx(x)))
                ye_lo = int(round(sy(y - yerr[i])))
                ye_hi = int(round(sy(y + yerr[i])))
                draw.line([(cxp, ye_hi), (cxp, ye_lo)], fill=(20, 23, 29), width=2)
        if kind in ("pareto_front", "calibration_reliability", "boltzmann_landscape"):
            for i, (cx, cy) in enumerate(coords_px):
                if kind == "pareto_front":
                    is_front = i in frontier_set
                    col_rgb = OKABE_ITO_RGB[1] if is_front else OKABE_ITO_RGB[0]
                    rad = 6 if is_front else 5
                else:
                    col_rgb = OKABE_ITO_RGB[0]
                    rad = 5
                draw.ellipse(
                    [cx - rad, cy - rad, cx + rad, cy + rad], fill=col_rgb, outline=(250, 249, 246)
                )
                if i < len(labels) and labels[i] and (kind == "pareto_front" or len(xs) <= 12):
                    draw.text((cx + 8, cy - 14), labels[i], fill=(20, 23, 29), font=font_small)
        for t_idx in range(5):
            frac = t_idx / 4.0
            xv = xmin + frac * (xmax - xmin)
            xp = int(round(sx(xv)))
            xt_txt = f"{xv:.3g}"
            xtw, _xth = _text_size(draw, xt_txt, font_tick)
            draw.text((xp - xtw // 2, pad_t + ph + 10), xt_txt, fill=(84, 90, 102), font=font_tick)
        if kind == "pareto_front":
            lx = pad_l + pw - 154
            ly = pad_t + 12
            draw.rectangle(
                [lx, ly, lx + 144, ly + 48], fill=(250, 249, 246), outline=(210, 214, 220)
            )
            draw.ellipse([lx + 9, ly + 10, lx + 19, ly + 20], fill=OKABE_ITO_RGB[1])
            draw.text((lx + 26, ly + 9), "Pareto Frontier", fill=(20, 23, 29), font=font_small)
            draw.ellipse([lx + 9, ly + 29, lx + 19, ly + 39], fill=OKABE_ITO_RGB[0])
            draw.text((lx + 26, ly + 28), "Dominated", fill=(20, 23, 29), font=font_small)

    # Centered X-axis label
    xlw, xlh = _text_size(draw, xlabel, font_axis)
    draw.text(
        (pad_l + (pw - xlw) // 2, height - xlh - 14), xlabel, fill=(20, 23, 29), font=font_axis
    )

    # Rotated 90-degree CCW Y-axis label composited onto left margin
    ylw, ylh = _text_size(draw, ylabel, font_axis)
    y_canvas = Image.new("RGBA", (ylw + 12, ylh + 12), (0, 0, 0, 0))
    y_draw = ImageDraw.Draw(y_canvas)
    y_draw.text((6, 6), ylabel, fill=(20, 23, 29, 255), font=font_axis)
    y_rot = y_canvas.rotate(90, expand=True)
    y_pos_x = max(4, 18 - y_rot.width // 2)
    y_pos_y = pad_t + (ph - y_rot.height) // 2
    img.paste(y_rot, (y_pos_x, y_pos_y), y_rot)

    return svg_text, img


def _verify_embedded_certificates(
    obj: Any,
    *,
    ed25519_private_key: str | bytes | None = None,
    ed25519_public_key: str | bytes | None = None,
    require_attested: bool = True,
    context_tag: str = "mint_publication_figure",
) -> Any:
    """MS-13 trust boundary: verify/auto-attest TheoremCertificate objects inside minted figure source data."""
    ed_priv = resolve_ed25519_private_key(ed25519_private_key)
    ed_pub = resolve_ed25519_public_key(ed25519_public_key)
    if ed_pub is None and ed_priv is not None:
        ed_pub = ed25519_public_key_from_private(ed_priv)

    def _walk(item: Any) -> Any:
        if isinstance(item, TheoremCertificate):
            if not verify_theorem_certificate_provenance(item, require_attested=False):
                raise ValueError(
                    f"Refusing to mint figure from tampered TheoremCertificate {item.theorem_id!r}."
                )
            cur = item
            if cur.dsse_envelope is None and ed_priv is not None:
                cur = attest_theorem_certificate(
                    cur,
                    ed25519_private_key=ed_priv,
                    metric_id=context_tag,
                )
            if require_attested and not verify_theorem_certificate_provenance(
                cur,
                ed25519_public_key=ed_pub,
                require_attested=True,
            ):
                raise ValueError(
                    f"Refusing to mint figure from unattested TheoremCertificate {cur.theorem_id!r} "
                    "(MS-13 trust boundary: require_attested_certificates=True). Pass `ed25519_private_key` "
                    "to auto-attest, pass `ed25519_public_key` for an already-attested certificate, "
                    "or pass `require_attested_certificates=False` explicitly for integrity-only archival."
                )
            return cur
        if isinstance(item, Mapping):
            return {k: _walk(v) for k, v in item.items()}
        if isinstance(item, list):
            return [_walk(v) for v in item]
        if isinstance(item, tuple):
            return tuple(_walk(v) for v in item)
        return item

    return _walk(obj)


def mint_publication_figure(
    data: Mapping[str, Any],
    output_dir: str | Path,
    *,
    figure_id: str,
    kind: FigureKind,
    title: str,
    subtitle: str = "Demotic Proof-Carrying Scientific Figure",
    journal_style: JournalStyle = "nature_single",
    caption_claims: Mapping[str, float] | None = None,
    claim_tolerance: float = 1e-3,
    source_artifact_path: str | Path | None = None,
    signing_key: str | bytes | None = None,
    ed25519_private_key: str | bytes | None = None,
    ed25519_public_key: str | bytes | None = None,
    require_attested_certificates: bool = True,
) -> MintedFigureReport:
    """Mint a journal-grade SVG + PNG figure bound to source data & verified claims (Ed25519 DSSE / HMAC-SHA256)."""
    figure_id = _validate_figure_id(figure_id)
    claim_tolerance = _validate_claim_tolerance(claim_tolerance)
    prepared_data: dict[str, Any] = _verify_embedded_certificates(
        dict(data),
        ed25519_private_key=ed25519_private_key,
        ed25519_public_key=ed25519_public_key,
        require_attested=require_attested_certificates,
        context_tag=f"mintfig:{figure_id}",
    )
    if journal_style not in JOURNAL_DIMENSIONS_PX:
        raise ValueError(
            f"Unknown journal_style {journal_style!r}; valid: {sorted(JOURNAL_DIMENSIONS_PX)}."
        )

    xs, ys, labels, bands, yerr, xlabel, ylabel = _extract_series(kind, prepared_data)
    claims_map = _validate_caption_claims(caption_claims)
    claims_ok, claim_fails = _audit_claims_against_data(
        claims_map, prepared_data, xs, ys, tol=claim_tolerance
    )
    if not claims_ok:
        raise ValueError(
            "Refusing to mint figure with drifted caption claims: " + "; ".join(claim_fails)
        )

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    source_data_json = _normalize_for_json_hash(prepared_data)
    source_sha = _sha256_json(source_data_json)
    w, h = JOURNAL_DIMENSIONS_PX[journal_style]
    meta_stub = json.dumps(
        {
            "schema": MINTFIG_SCHEMA_VERSION,
            "figure_id": figure_id,
            "kind": kind,
            "source_data_sha256": source_sha,
        },
        sort_keys=True,
    )
    raw_dirs = data.get("pareto_directions", ("max", "max"))
    pareto_dirs = (
        (str(raw_dirs[0]), str(raw_dirs[1]))
        if isinstance(raw_dirs, Sequence) and len(raw_dirs) == 2
        else ("max", "max")
    )
    svg_text, img = _render_svg_and_png(
        kind=kind,
        title=title,
        subtitle=subtitle,
        xs=xs,
        ys=ys,
        labels=labels,
        bands=bands,
        yerr=yerr,
        xlabel=xlabel,
        ylabel=ylabel,
        width=w,
        height=h,
        metadata_json=meta_stub,
        pareto_directions=pareto_dirs,
    )

    out_root = out.resolve()
    svg_path = (out / f"{figure_id}.svg").resolve()
    png_path = (out / f"{figure_id}.png").resolve()
    sidecar_path = (out / f"{figure_id}.mint.json").resolve()
    if not (
        svg_path.is_relative_to(out_root)
        and png_path.is_relative_to(out_root)
        and sidecar_path.is_relative_to(out_root)
    ):
        raise ValueError(f"Path traversal blocked for figure_id={figure_id!r}.")
    atomic_write_text(svg_path, svg_text)
    png_buf = io.BytesIO()
    img.save(png_buf, format="PNG")
    atomic_write_bytes(png_path, png_buf.getvalue())

    svg_sha = _sha256_bytes(svg_path.read_bytes())
    png_sha = _sha256_bytes(png_path.read_bytes())
    sidecar_core: dict[str, Any] = {
        "schema_version": MINTFIG_SCHEMA_VERSION,
        "figure_id": figure_id,
        "kind": kind,
        "journal_style": journal_style,
        "title": title,
        "subtitle": subtitle,
        "svg_filename": svg_path.name,
        "png_filename": png_path.name,
        "svg_sha256": svg_sha,
        "png_sha256": png_sha,
        "source_data_sha256": source_sha,
        "source_artifact_path": str(source_artifact_path)
        if source_artifact_path is not None
        else None,
        "source_data": source_data_json,
        "plotted_series": {"x": xs, "y": ys, "labels": labels, "bands": bands, "yerr": yerr},
        "caption_claims": claims_map,
        "claim_tolerance": float(claim_tolerance),
    }
    sidecar_bytes = canonical_json_bytes(sidecar_core)
    sidecar_sha, sidecar_hmac, integrity_mode = seal_bytes(
        sidecar_bytes,
        signing_key=signing_key,
        domain=MINTFIG_CRYPTO_DOMAIN,
    )
    ed_priv = resolve_ed25519_private_key(ed25519_private_key)
    dsse_env: dict[str, object] | None = None
    if ed_priv is not None:
        dsse_env = sign_dsse_envelope(
            sidecar_bytes,
            private_key=ed_priv,
            artifact_domain=MINTFIG_CRYPTO_DOMAIN,
        )
        integrity_mode = "attested_ed25519"

    sidecar_full = dict(sidecar_core)
    sidecar_full["sidecar_sha256"] = sidecar_sha
    sidecar_full["integrity_mode"] = integrity_mode
    if sidecar_hmac is not None:
        sidecar_full["sidecar_hmac_sha256"] = sidecar_hmac
    if dsse_env is not None:
        sidecar_full["dsse_envelope"] = dsse_env
    atomic_write_json(sidecar_path, sidecar_full)

    summary = (
        f"Minted figure `{figure_id}` ({kind}, {journal_style}, {integrity_mode}): "
        f"{len(xs)} points, {len(claims_map)} caption claim(s) verified, "
        f"source_sha256={source_sha[:12]}, svg_sha256={svg_sha[:12]}."
    )
    return MintedFigureReport(
        figure_id=figure_id,
        kind=kind,
        journal_style=journal_style,
        svg_path=str(svg_path),
        png_path=str(png_path),
        sidecar_path=str(sidecar_path),
        svg_sha256=svg_sha,
        png_sha256=png_sha,
        source_data_sha256=source_sha,
        sidecar_sha256=sidecar_sha,
        n_points_plotted=len(xs),
        n_claims_verified=len(claims_map),
        summary=summary,
        integrity_mode=integrity_mode,
        sidecar_hmac_sha256=sidecar_hmac,
        dsse_envelope=dsse_env,
        provenance=capture_provenance(
            input_sha256=source_sha[:16],
            parameters={"figure_id": figure_id, "kind": kind, "journal_style": journal_style},
        ),
    )


def seal_publication_figure(
    *,
    figure_id: str,
    data: Mapping[str, Any],
    output_sidecar_path: str | Path,
    svg_path: str | Path | None = None,
    png_path: str | Path | None = None,
    kind: FigureKind = "custom",
    title: str = "",
    subtitle: str = "Demotic Sealed Custom Publication Figure",
    journal_style: JournalStyle = "nature_single",
    caption_claims: Mapping[str, float] | None = None,
    claim_tolerance: float = 1e-3,
    source_artifact_path: str | Path | None = None,
    signing_key: str | bytes | None = None,
    ed25519_private_key: str | bytes | None = None,
    ed25519_public_key: str | bytes | None = None,
    require_attested_certificates: bool = True,
) -> MintedFigureReport:
    """Seal an externally rendered figure (e.g. matplotlib SVG/PNG) into a ``*.mint.json`` sidecar."""
    figure_id = _validate_figure_id(figure_id)
    claim_tolerance = _validate_claim_tolerance(claim_tolerance)
    prepared_data: dict[str, Any] = _verify_embedded_certificates(
        dict(data),
        ed25519_private_key=ed25519_private_key,
        ed25519_public_key=ed25519_public_key,
        require_attested=require_attested_certificates,
        context_tag=f"sealfig:{figure_id}",
    )
    if svg_path is None and png_path is None:
        raise ValueError("seal_publication_figure requires at least one of svg_path or png_path.")

    sidecar_p = Path(output_sidecar_path)
    sidecar_p.parent.mkdir(parents=True, exist_ok=True)

    svg_p = Path(svg_path) if svg_path is not None else None
    png_p = Path(png_path) if png_path is not None else None
    if svg_p is not None and not svg_p.is_file():
        raise FileNotFoundError(f"SVG file to seal not found: {svg_p}")
    if png_p is not None and not png_p.is_file():
        raise FileNotFoundError(f"PNG file to seal not found: {png_p}")

    claims_map = _validate_caption_claims(caption_claims)
    claims_ok, claim_fails = _audit_claims_against_data(
        claims_map, prepared_data, [], [], tol=claim_tolerance
    )
    if not claims_ok:
        raise ValueError(
            "Refusing to seal figure with drifted caption claims: " + "; ".join(claim_fails)
        )

    svg_sha = _sha256_bytes(svg_p.read_bytes()) if svg_p is not None else ""
    png_sha = _sha256_bytes(png_p.read_bytes()) if png_p is not None else ""
    source_data_json = _normalize_for_json_hash(prepared_data)
    source_sha = _sha256_json(source_data_json)

    def _rel_inside(p: Path | None) -> str | None:
        if p is None:
            return None
        try:
            return str(p.resolve().relative_to(sidecar_p.parent.resolve()))
        except ValueError as exc:
            raise ValueError(
                f"Sealed figure file {p} must reside inside sidecar directory {sidecar_p.parent} "
                "to prevent arbitrary path references."
            ) from exc

    sidecar_core: dict[str, Any] = {
        "schema_version": MINTFIG_SCHEMA_VERSION,
        "figure_id": figure_id,
        "kind": kind,
        "journal_style": journal_style,
        "title": title or figure_id,
        "subtitle": subtitle,
        "svg_filename": _rel_inside(svg_p),
        "png_filename": _rel_inside(png_p),
        "svg_sha256": svg_sha,
        "png_sha256": png_sha,
        "source_data_sha256": source_sha,
        "source_artifact_path": str(source_artifact_path)
        if source_artifact_path is not None
        else None,
        "source_data": source_data_json,
        "plotted_series": {"x": [], "y": [], "labels": [], "bands": {}},
        "caption_claims": claims_map,
        "claim_tolerance": float(claim_tolerance),
    }
    sidecar_bytes = canonical_json_bytes(sidecar_core)
    sidecar_sha, sidecar_hmac, integrity_mode = seal_bytes(
        sidecar_bytes,
        signing_key=signing_key,
        domain=MINTFIG_CRYPTO_DOMAIN,
    )
    ed_priv = resolve_ed25519_private_key(ed25519_private_key)
    dsse_env: dict[str, object] | None = None
    if ed_priv is not None:
        dsse_env = sign_dsse_envelope(
            sidecar_bytes,
            private_key=ed_priv,
            artifact_domain=MINTFIG_CRYPTO_DOMAIN,
        )
        integrity_mode = "attested_ed25519"

    sidecar_full = dict(sidecar_core)
    sidecar_full["sidecar_sha256"] = sidecar_sha
    sidecar_full["integrity_mode"] = integrity_mode
    if sidecar_hmac is not None:
        sidecar_full["sidecar_hmac_sha256"] = sidecar_hmac
    if dsse_env is not None:
        sidecar_full["dsse_envelope"] = dsse_env
    atomic_write_json(sidecar_p, sidecar_full)

    summary = (
        f"Sealed custom figure `{figure_id}` ({kind}, {integrity_mode}): {len(claims_map)} caption claim(s) verified, "
        f"source_sha256={source_sha[:12]}, sidecar_sha256={sidecar_sha[:12]}."
    )
    return MintedFigureReport(
        figure_id=figure_id,
        kind=kind,
        journal_style=journal_style,
        svg_path=str(svg_p) if svg_p is not None else "",
        png_path=str(png_p) if png_p is not None else "",
        sidecar_path=str(sidecar_p),
        svg_sha256=svg_sha,
        png_sha256=png_sha,
        source_data_sha256=source_sha,
        sidecar_sha256=sidecar_sha,
        n_points_plotted=0,
        n_claims_verified=len(claims_map),
        summary=summary,
        integrity_mode=integrity_mode,
        sidecar_hmac_sha256=sidecar_hmac,
        dsse_envelope=dsse_env,
        provenance=capture_provenance(
            input_sha256=source_sha[:16],
            parameters={"figure_id": figure_id, "kind": kind, "sealed_external": True},
        ),
    )


def verify_minted_figure(
    sidecar_path: str | Path,
    *,
    signing_key: str | bytes | None = None,
    ed25519_public_key: str | bytes | None = None,
    require_authenticated: bool = False,
) -> FigureVerificationReport:
    """Independently re-hash SVG/PNG/source data, verify Ed25519 DSSE / HMAC-SHA256, and re-audit claims."""
    sp = Path(sidecar_path)
    if not sp.is_file():
        raise FileNotFoundError(f"Minted figure sidecar not found: {sp}")
    raw = json.loads(sp.read_text(encoding="utf-8"))
    failures: list[str] = []

    expected_sidecar_sha = str(raw.get("sidecar_sha256", ""))
    expected_hmac = raw.get("sidecar_hmac_sha256")
    dsse_env = raw.get("dsse_envelope")
    declared_mode = raw.get("integrity_mode")
    core = {
        k: v
        for k, v in raw.items()
        if k not in ("sidecar_sha256", "sidecar_hmac_sha256", "integrity_mode", "dsse_envelope")
    }
    seal_ok, integrity_mode, seal_err = verify_sealed_bytes(
        canonical_json_bytes(core),
        expected_sha256=expected_sidecar_sha,
        expected_hmac=str(expected_hmac) if expected_hmac is not None else None,
        signing_key=signing_key,
        require_authenticated=require_authenticated,
        domain=MINTFIG_CRYPTO_DOMAIN,
        dsse_envelope=dsse_env if isinstance(dsse_env, Mapping) else None,
        ed25519_public_key=ed25519_public_key,
        declared_integrity_mode=str(declared_mode) if declared_mode is not None else None,
    )
    if not seal_ok:
        failures.append(f"Sidecar seal verification failed: {seal_err}")

    base_dir = sp.parent.resolve()

    def _resolve_art(fname: Any, label: str) -> Path | None:
        if not fname:
            return None
        s = str(fname)
        fp = Path(s)
        if fp.is_absolute():
            failures.append(f"Absolute path blocked in sidecar {label}: {s!r}")
            return None
        resolved = (base_dir / fp).resolve()
        if not resolved.is_relative_to(base_dir):
            failures.append(f"Path traversal blocked in sidecar {label}: {s!r}")
            return None
        return resolved

    svg_p = _resolve_art(raw.get("svg_filename"), "svg_filename")
    png_p = _resolve_art(raw.get("png_filename"), "png_filename")
    if svg_p is None and png_p is None and not failures:
        failures.append("Sidecar specifies neither svg_filename nor png_filename.")

    if raw.get("svg_filename"):
        svg_ok = (
            svg_p is not None
            and svg_p.is_file()
            and (_sha256_bytes(svg_p.read_bytes()) == str(raw.get("svg_sha256", "")))
        )
        if not svg_ok:
            failures.append(f"SVG missing, blocked, or SHA-256 mismatch: {raw.get('svg_filename')}")
    else:
        svg_ok = True

    if raw.get("png_filename"):
        png_ok = (
            png_p is not None
            and png_p.is_file()
            and (_sha256_bytes(png_p.read_bytes()) == str(raw.get("png_sha256", "")))
        )
        if not png_ok:
            failures.append(f"PNG missing, blocked, or SHA-256 mismatch: {raw.get('png_filename')}")
    else:
        png_ok = True

    source_data = raw.get("source_data", {})
    source_ok = isinstance(source_data, Mapping) and (
        _sha256_json(dict(source_data)) == str(raw.get("source_data_sha256", ""))
    )
    if not source_ok:
        failures.append("source_data_sha256 mismatch.")

    plotted = raw.get("plotted_series", {}) or {}
    xs = [float(v) for v in plotted.get("x", [])]
    ys = [float(v) for v in plotted.get("y", [])]
    claims_map: dict[str, float] = {}
    claims_ok = True
    try:
        claims_map = _validate_caption_claims(raw.get("caption_claims"))
        raw_tol = raw.get("claim_tolerance", 1e-3)
        tol = _validate_claim_tolerance(raw_tol)
    except ValueError as exc:
        claims_ok = False
        failures.append(f"Invalid sidecar claim metadata: {exc}")
        tol = 1e-3

    kind = str(raw.get("kind", ""))
    if claims_ok:
        if kind == "custom" or (xs and ys):
            claims_ok, claim_errs = _audit_claims_against_data(
                claims_map, source_data, xs, ys, tol=tol
            )
        else:
            claims_ok, claim_errs = False, ["Missing plotted series."]
        failures.extend(claim_errs)

    verified = len(failures) == 0
    mode_for_status = (
        str(declared_mode)
        if (declared_mode is not None and str(declared_mode) not in KNOWN_INTEGRITY_MODES)
        else integrity_mode
    )
    v_status = compute_verification_status(verified, mode_for_status)
    attested = v_status == "attested_asymmetric"
    if v_status == "attested_asymmetric":
        summary = f"Minted figure `{sp.name}` ATTESTED_ASYMMETRIC ({integrity_mode}; {len(claims_map)} claims intact)."
    elif v_status == "authenticated_symmetric":
        summary = (
            f"Minted figure `{sp.name}` AUTHENTICATED_SYMMETRIC ({integrity_mode}; {len(claims_map)} claims intact — "
            "shared-secret HMAC verified, NOT third-party non-repudiable Ed25519 attestation)."
        )
    elif v_status == "integrity_only":
        summary = (
            f"Minted figure `{sp.name}` INTEGRITY_ONLY ({integrity_mode}; {len(claims_map)} claims intact — "
            "unkeyed SHA-256 only, NOT cryptographically attested against write-access forgery)."
        )
    elif v_status == "unknown_integrity_mode":
        summary = f"Minted figure `{sp.name}` UNKNOWN_INTEGRITY_MODE ({declared_mode!r}): {'; '.join(failures)}"
    else:
        summary = f"Minted figure `{sp.name}` VERIFICATION FAILED ({integrity_mode}): {'; '.join(failures)}"
    return FigureVerificationReport(
        sidecar_path=str(sp),
        verified=verified,
        svg_hash_ok=svg_ok,
        png_hash_ok=png_ok,
        source_hash_ok=source_ok,
        claims_ok=claims_ok,
        failed_checks=tuple(failures),
        integrity_mode=integrity_mode,
        verification_status=v_status,
        cryptographically_attested=attested,
        summary=summary,
    )


# ---------------------------------------------------------------------------
# Manuscript / Report Automated Claim-Number Auditor (mintmatter-inspired)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimCheckItem(DemoticReport):
    """Verification outcome for a single numeric claim extracted from prose or explicit claim dict."""

    claim_key: str
    claimed_value: float
    matched_artifact_path: str | None
    actual_value: float | None
    status: Literal[
        "verified",
        "claim_number_drifted",
        "claim_integer_mismatch",
        "claim_number_unverified",
        "claim_number_ambiguous",
    ]
    detail: str


@dataclass(frozen=True)
class ManuscriptClaimAuditReport(DemoticReport):
    """Zero-hallucination reviewer-grade audit of numeric claims in prose against sealed JSON artifacts."""

    all_verified: bool
    n_claims_checked: int
    n_verified: int
    n_drifted: int
    n_unverified: int
    items: tuple[ClaimCheckItem, ...]
    summary: str
    n_ambiguous: int = 0
    n_integer_mismatches: int = 0
    provenance: ProvenanceStamp | None = None


# Same-line whitespace only ([ \t]*), supports equality (= / :) AND inequalities (<, <=, >, >=),
# thousands commas (6,083), scientific notation (8.77e-16), optional trailing %, single-char
# math keys (p < 1e-9, r > 0.8), and long dotted paths.
_INLINE_CLAIM_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z](?:[A-Za-z0-9_.-]{0,126}[A-Za-z0-9_])?)[ \t]*(<=|>=|<|>|=|:)[ \t]*"
    r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?)(%?)(?![A-Za-z_])"
)

_NON_CLAIM_TOKENS: frozenset[str] = frozenset(
    {
        "http",
        "https",
        "version",
        "ver",
        "fig",
        "figure",
        "table",
        "tab",
        "section",
        "sec",
        "doi",
        "sha256",
        "md5",
        "bf16",
        "fp64",
        "fp32",
        "fp16",
        "int8",
        "int4",
        "bfloat16",
        "float64",
        "float32",
        "float16",
        "commit",
        "git",
        "port",
        "line",
        "eq",
        "eqn",
        "ref",
        "step",
        "page",
    }
)
_NON_CLAIM_KEY_RE = re.compile(r"^(?:v\d+(?:\.\d+)*|l\d+)$", re.IGNORECASE)


_BOUNDED_SCORE_KEYS: frozenset[str] = frozenset(
    {
        "sc",
        "sc_value",
        "connolly_sc",
        "ipsae",
        "ipsae_min",
        "ipsae_max",
        "pdockq",
        "pdockq2",
        "lis",
        "ilis",
        "packstat",
        "interface_packstat",
        "dockq",
        "lddt",
        "tm_score",
        "tm",
        "ptm",
        "iptm",
        "auc",
        "auroc",
        "auprc",
        "f1",
        "pearson_r",
        "spearman_rho",
        "r2",
        "accuracy",
        "precision",
        "recall",
        "bedroc",
    }
)
_PERCENT_SCORE_KEYS: frozenset[str] = frozenset(
    {
        "rama_favored_pct",
        "rama_favored",
        "plddt",
        "mean_plddt",
        "interface_plddt",
        "ss_retention_pct",
        "hbond_retention_pct",
    }
)


def _resolve_metric_unit_for_claim(claim_key: str, matched_path: str) -> tuple[str | None, str]:
    """Resolve physical unit metadata from ``METRIC_REGISTRY`` or canonical score aliases (§4.8)."""
    from demotic.validation.metrics_registry import METRIC_REGISTRY

    leaf = matched_path.rsplit(".", 1)[-1]
    for candidate in (claim_key, leaf, claim_key.lower(), leaf.lower()):
        if candidate in METRIC_REGISTRY:
            spec = METRIC_REGISTRY.get(candidate)
            return spec.unit, spec.name
    k_low = leaf.lower()
    if k_low in _BOUNDED_SCORE_KEYS or claim_key.lower() in _BOUNDED_SCORE_KEYS:
        return "score", k_low
    if k_low in _PERCENT_SCORE_KEYS or claim_key.lower() in _PERCENT_SCORE_KEYS or k_low.endswith("_pct"):
        return "percent", k_low
    return None, k_low


def audit_manuscript_claims(
    *,
    report_text: str | None = None,
    report_path: str | Path | None = None,
    explicit_claims: Mapping[str, float] | None = None,
    artifacts: Mapping[str, Any] | Sequence[str | Path] = (),
    rel_tol: float = 1e-2,
    abs_tol: float | None = None,
    bounded_score_abs_tol: float = 2e-3,
    percent_abs_tol: float = 0.1,
    strict_integers: bool = True,
) -> ManuscriptClaimAuditReport:
    """Audit numeric claims in a scientific report or caption against sealed Demotic/mintfig JSON artifacts.

    - Exact-integer artifact counts (``int`` in JSON, e.g. ``n_genes=500``) require **exact equality**
      under ``=``/``:`` when ``strict_integers=True`` (default), flagging off-by-one/rounded counts as
      ``claim_integer_mismatch`` instead of passing under ``rel_tol=1%``.
    - Unit-aware float tolerances (§4.8): resolves metric unit from ``METRIC_REGISTRY`` and canonical
      score aliases. Bounded dimensionless ``[0, 1]`` scores (``sc_value``, ``pdockq2``, ``ipsae_max``,
      ``dockq``, ``lddt``, ``tm_score``, etc.) use tight absolute tolerance ``bounded_score_abs_tol``
      (default ``0.002``) instead of a loose 1% relative window; percentage metrics on ``[0, 100]``
      use ``percent_abs_tol`` (default ``0.1`` pp); extensive/unbounded quantities use strictly
      relative ``rel_tol * abs(actual)`` (or ``abs_tol + rel_tol * abs(actual)`` when ``abs_tol``
      is explicitly passed).
    - Accepts prose directly via ``report_text`` OR from disk via ``report_path``.
    """
    if report_text is not None and report_path is not None:
        raise ValueError("Pass either `report_text` or `report_path`, not both.")
    if report_path is not None:
        rp = Path(report_path)
        if not rp.is_file():
            raise FileNotFoundError(f"Manuscript/report file not found: {rp}")
        report_text = rp.read_text(encoding="utf-8")

    full_facts: dict[str, float] = {}
    leaf_entries: dict[str, list[tuple[str, float]]] = {}
    int_paths: set[str] = set()

    if isinstance(artifacts, Mapping):
        ff, le, ip = _collect_artifact_facts(artifacts)
        full_facts.update(ff)
        int_paths.update(ip)
        for lk, pairs in le.items():
            leaf_entries.setdefault(lk, []).extend(pairs)
    else:
        seen_stems: set[str] = set()
        for item in artifacts:
            p = Path(item)
            if not p.is_file():
                raise FileNotFoundError(f"Artifact JSON not found for claim audit: {p}")
            payload = json.loads(p.read_text(encoding="utf-8"))
            stem = p.stem if p.stem not in seen_stems else f"{p.parent.name}.{p.stem}"
            seen_stems.add(stem)
            ff, le, ip = _collect_artifact_facts(payload, stem)
            full_facts.update(ff)
            int_paths.update(ip)
            for lk, pairs in le.items():
                leaf_entries.setdefault(lk, []).extend(pairs)

    # Tuple: (claim_key, operator, raw_claimed_val, is_percent)
    claims_to_check: list[tuple[str, str, float, bool]] = []
    if explicit_claims:
        for k, v in explicit_claims.items():
            claims_to_check.append((str(k), "=", float(v), False))
    if report_text:
        for m in _INLINE_CLAIM_RE.finditer(report_text):
            k_raw, op_raw, val_s, pct_s = m.group(1), m.group(2), m.group(3), m.group(4)
            k_low = k_raw.lower()
            if k_low in _NON_CLAIM_TOKENS or _NON_CLAIM_KEY_RE.match(k_raw):
                continue
            # Single-character prose prefixes with ':' (e.g. "a: 1") are ignored; math ops (=, <, >, <=, >=) are kept
            if len(k_raw) == 1 and op_raw == ":":
                continue
            claims_to_check.append((k_raw, op_raw, float(val_s.replace(",", "")), bool(pct_s)))

    if not claims_to_check:
        raise ValueError(
            "Provide `explicit_claims` and/or `report_text` containing key=value claims."
        )

    # Build lower-case lookup maps preserving ambiguity
    full_lower: dict[str, list[tuple[str, float]]] = {}
    for fk, fv in full_facts.items():
        full_lower.setdefault(fk.lower(), []).append((fk, fv))

    leaf_lower: dict[str, list[tuple[str, float]]] = {}
    for lk, pairs in leaf_entries.items():
        leaf_lower.setdefault(lk.lower(), []).extend(pairs)

    def _tol_for(
        val: float,
        *,
        claim_key: str | None = None,
        matched_path: str | None = None,
    ) -> tuple[float, str]:
        if abs_tol is not None:
            return float(abs_tol) + float(rel_tol) * abs(val), "explicit_abs+rel"
        if claim_key is not None and matched_path is not None:
            unit, mlabel = _resolve_metric_unit_for_claim(claim_key, matched_path)
            if unit == "score" and abs(val) <= 1.0 + 1e-9:
                return float(bounded_score_abs_tol), f"bounded_score:{mlabel}"
            if unit == "percent":
                if abs(val) <= 1.0 + 1e-9:
                    return float(bounded_score_abs_tol), f"bounded_fraction:{mlabel}"
                return float(percent_abs_tol), f"percent_pp:{mlabel}"
        if abs(val) > 0.0:
            return float(rel_tol) * abs(val), f"relative:{rel_tol:g}"
        return 1e-9, "zero_floor"

    def _resolve_candidates(
        candidates: list[tuple[str, float]],
    ) -> tuple[str | None, float | None, list[tuple[str, float]]]:
        dedup: list[tuple[str, float]] = []
        seen_p: set[str] = set()
        for pth, val in candidates:
            if pth not in seen_p:
                seen_p.add(pth)
                dedup.append((pth, val))
        if not dedup:
            return None, None, []
        if len(dedup) == 1:
            return dedup[0][0], dedup[0][1], dedup
        vals = [v for _, v in dedup]
        spread = max(vals) - min(vals)
        agree_tol, _ = _tol_for(max(abs(v) for v in vals))
        if spread <= agree_tol:
            return dedup[0][0], dedup[0][1], dedup
        return None, None, dedup

    checked: list[ClaimCheckItem] = []
    for key, op_raw, cval_raw, is_pct in claims_to_check:
        mpath: str | None = None
        aval: float | None = None
        ambiguous_candidates: list[tuple[str, float]] = []

        if key in full_facts:
            mpath, aval = key, full_facts[key]
        elif key.lower() in full_lower:
            mpath, aval, ambiguous_candidates = _resolve_candidates(full_lower[key.lower()])
        elif key in leaf_entries:
            mpath, aval, ambiguous_candidates = _resolve_candidates(leaf_entries[key])
        elif key.lower() in leaf_lower:
            mpath, aval, ambiguous_candidates = _resolve_candidates(leaf_lower[key.lower()])

        if mpath is None or aval is None:
            if len(ambiguous_candidates) > 1:
                opts = ", ".join(f"`{p}`={v:.6g}" for p, v in ambiguous_candidates[:6])
                checked.append(
                    ClaimCheckItem(
                        claim_key=key,
                        claimed_value=cval_raw,
                        matched_artifact_path=None,
                        actual_value=None,
                        status="claim_number_ambiguous",
                        detail=(
                            f"AMBIGUOUS bare key {key!r} collides across artifacts ({opts}); "
                            "specify a dotted artifact path to disambiguate."
                        ),
                    )
                )
            else:
                checked.append(
                    ClaimCheckItem(
                        claim_key=key,
                        claimed_value=cval_raw,
                        matched_artifact_path=None,
                        actual_value=None,
                        status="claim_number_unverified",
                        detail=f"Key {key!r} (claimed {op_raw}{cval_raw}{'%' if is_pct else ''}) not backed by any sealed artifact.",
                    )
                )
            continue

        # Handle percentage claims cleanly: "62%" matches 0.62 (fractional artifact) or 62.0 (percent artifact)
        cval = (
            cval_raw / 100.0
            if (is_pct and abs(aval) <= 1.0 + 1e-9 and abs(cval_raw) > 1.0)
            else cval_raw
        )
        tol, tol_basis = _tol_for(aval, claim_key=key, matched_path=mpath)
        is_exact_int_claim = (
            strict_integers and (mpath in int_paths) and (not is_pct) and (op_raw in ("=", ":"))
        )

        if is_exact_int_claim:
            passed = abs(cval - aval) <= 1e-12
        elif op_raw in ("=", ":"):
            passed = abs(cval - aval) <= tol
        elif op_raw == "<":
            passed = aval < cval + 1e-15
        elif op_raw == "<=":
            passed = aval <= cval + tol
        elif op_raw == ">":
            passed = aval > cval - 1e-15
        elif op_raw == ">=":
            passed = aval >= cval - tol
        else:
            passed = False

        if passed:
            checked.append(
                ClaimCheckItem(
                    claim_key=key,
                    claimed_value=cval,
                    matched_artifact_path=mpath,
                    actual_value=aval,
                    status="verified",
                    detail=(
                        f"{key} {op_raw} {int(round(cval))} exactly matches sealed integer `{mpath}`={int(round(aval))}."
                        if is_exact_int_claim
                        else f"{key} {op_raw} {cval} matches sealed `{mpath}`={aval:.6g} (tol={tol:.4g}, basis={tol_basis})."
                    ),
                )
            )
        elif is_exact_int_claim:
            checked.append(
                ClaimCheckItem(
                    claim_key=key,
                    claimed_value=cval,
                    matched_artifact_path=mpath,
                    actual_value=aval,
                    status="claim_integer_mismatch",
                    detail=(
                        f"INTEGER MISMATCH: claimed {key} {op_raw} {cval:g} vs exact integer "
                        f"`{mpath}`={int(round(aval))} (exact match required for integer counts)."
                    ),
                )
            )
        else:
            checked.append(
                ClaimCheckItem(
                    claim_key=key,
                    claimed_value=cval,
                    matched_artifact_path=mpath,
                    actual_value=aval,
                    status="claim_number_drifted",
                    detail=(
                        f"DRIFT: claimed {key} {op_raw} {cval} vs sealed `{mpath}`={aval:.6g} "
                        f"(tol={tol:.4g}, basis={tol_basis})."
                    ),
                )
            )

    n_ver = sum(1 for x in checked if x.status == "verified")
    n_drift = sum(1 for x in checked if x.status == "claim_number_drifted")
    n_int_mm = sum(1 for x in checked if x.status == "claim_integer_mismatch")
    n_unver = sum(1 for x in checked if x.status == "claim_number_unverified")
    n_ambig = sum(1 for x in checked if x.status == "claim_number_ambiguous")
    ok = (n_drift == 0) and (n_int_mm == 0) and (n_unver == 0) and (n_ambig == 0)
    summary = (
        f"Manuscript claim audit {'PASSED' if ok else 'FAILED'}: "
        f"{n_ver}/{len(checked)} verified, {n_drift} drifted, {n_int_mm} integer_mismatch, "
        f"{n_unver} unverified, {n_ambig} ambiguous."
    )
    return ManuscriptClaimAuditReport(
        all_verified=ok,
        n_claims_checked=len(checked),
        n_verified=n_ver,
        n_drifted=n_drift,
        n_unverified=n_unver,
        n_ambiguous=n_ambig,
        n_integer_mismatches=n_int_mm,
        items=tuple(checked),
        summary=summary,
        provenance=capture_provenance(
            input_sha256=_sha256_json({"n": len(checked), "ok": ok})[:16],
            parameters={"n_claims_checked": len(checked), "rel_tol": rel_tol, "abs_tol": abs_tol},
        ),
    )


@dataclass(frozen=True)
class LeaveOneTargetOutReport:
    """MS-9 Single-target dominance & leave-one-target-out (LOTO) aggregate honesty audit."""

    passed: bool
    total_passes: int
    total_evaluated: int
    overall_pass_rate: float
    dominant_target: str
    dominant_target_pass_share: float
    min_loto_pass_rate: float
    loto_pass_rates: dict[str, float]
    max_single_target_share: float
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "passed": self.passed,
            "total_passes": self.total_passes,
            "total_evaluated": self.total_evaluated,
            "overall_pass_rate": round(self.overall_pass_rate, 6),
            "dominant_target": self.dominant_target,
            "dominant_target_pass_share": round(self.dominant_target_pass_share, 6),
            "min_loto_pass_rate": round(self.min_loto_pass_rate, 6),
            "loto_pass_rates": {k: round(v, 6) for k, v in self.loto_pass_rates.items()},
            "max_single_target_share": self.max_single_target_share,
            "summary": self.summary,
        }


def audit_leave_one_target_out(
    per_target_counts: Mapping[str, tuple[int, int]],
    *,
    max_single_target_share: float = 0.50,
) -> LeaveOneTargetOutReport:
    """Audit an aggregate multi-target pass rate for single-target concentration (MS-9).

    Detects benchmark headlines dominated by one easy target (e.g. >50% of all passing designs
    coming from a single receptor such as CXCR4) by computing leave-one-target-out pass rates.
    """
    if len(per_target_counts) < 2:
        raise ValueError("audit_leave_one_target_out requires at least 2 distinct targets.")
    if not (0.0 < float(max_single_target_share) <= 1.0):
        raise ValueError(
            f"max_single_target_share must lie in (0, 1], got {max_single_target_share!r}."
        )

    cleaned: dict[str, tuple[int, int]] = {}
    for target, pair in per_target_counts.items():
        n_pass, n_tot = int(pair[0]), int(pair[1])
        if n_pass < 0 or n_tot <= 0 or n_pass > n_tot:
            raise ValueError(
                f"Invalid (n_pass, n_total)=({n_pass}, {n_tot}) for target {target!r}."
            )
        cleaned[str(target)] = (n_pass, n_tot)

    tot_pass = sum(p for p, _ in cleaned.values())
    tot_eval = sum(t for _, t in cleaned.values())
    overall_rate = tot_pass / float(tot_eval)

    dom_target, (dom_pass, _) = max(cleaned.items(), key=lambda kv: (kv[1][0], kv[0]))
    dom_share = (dom_pass / float(tot_pass)) if tot_pass > 0 else 0.0

    loto_rates: dict[str, float] = {}
    for target, (p, t) in cleaned.items():
        rem_t = tot_eval - t
        loto_rates[target] = ((tot_pass - p) / float(rem_t)) if rem_t > 0 else 0.0

    min_loto = min(loto_rates.values())
    passed = (tot_pass == 0) or (dom_share <= float(max_single_target_share))
    summary = (
        f"Leave-one-target-out audit {'PASSED' if passed else 'FAILED (SINGLE-TARGET DOMINANCE)'}: "
        f"overall={overall_rate:.1%} ({tot_pass}/{tot_eval}), dominant target `{dom_target}` "
        f"accounts for {dom_share:.1%} of passes (cap={max_single_target_share:.0%}), "
        f"min LOTO pass rate={min_loto:.1%}."
    )
    return LeaveOneTargetOutReport(
        passed=passed,
        total_passes=tot_pass,
        total_evaluated=tot_eval,
        overall_pass_rate=overall_rate,
        dominant_target=dom_target,
        dominant_target_pass_share=dom_share,
        min_loto_pass_rate=min_loto,
        loto_pass_rates=loto_rates,
        max_single_target_share=float(max_single_target_share),
        summary=summary,
    )
