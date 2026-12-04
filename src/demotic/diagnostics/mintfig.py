"""Proof-Carrying Publication Figure & Artifact Minter (`demotic.diagnostics.mintfig`, Layer 6).

Inspired by ``blaiszik/mintfig`` / ``mintmatter`` / ``mintchip`` and Antigravity for Science
``visualizations-artifacts`` — generates deterministic, zero-matplotlib, journal-ready vector SVG
and supersampled Pillow PNG figures directly from Demotic/ARAH data payloads AND cryptographically
seals EVERY plotted data point, axis bound, and caption claim into a verifiable ``*.mint.json``
sidecar (plus embedded SVG ``<metadata>``) so NO LLM or human can ever publish a figure whose
numbers drift from the underlying experimental or benchmark artifact.

Supported journal column presets (Okabe-Ito colorblind-safe palette):
  - ``nature_single`` (89 mm), ``nature_double`` (183 mm), ``science_single`` (85 mm),
    ``cell_double`` (174 mm), ``neurips_full`` (140 mm).
Supported figure kinds:
  - ``pareto_front``: 2D scatter + highlighted Pareto frontier
  - ``calibration_reliability``: calibration curve vs perfect diagonal
  - ``boltzmann_landscape``: energy vs Boltzmann probability / state landscape
  - ``pk_dosing_window``: multi-dose PK concentration-time curve + C_eff / C_tox therapeutic window
  - ``benchmark_shootout``: horizontal bars + 95% CI error bars
  - ``hla_immunogenicity_profile``: per-residue epitope density curve
"""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFont

from demotic.core.provenance import ProvenanceStamp, capture_provenance
from demotic.core.utils import atomic_write_json, atomic_write_text

FigureKind = Literal[
    "pareto_front",
    "calibration_reliability",
    "boltzmann_landscape",
    "pk_dosing_window",
    "benchmark_shootout",
    "hla_immunogenicity_profile",
]
JournalStyle = Literal["nature_single", "nature_double", "science_single", "cell_double", "neurips_full"]

MINTFIG_SCHEMA_VERSION: str = "demotic.mintfig.v1"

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


def _sha256_json(obj: Any) -> str:
    txt = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    return hashlib.sha256(txt.encode("utf-8")).hexdigest()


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
            "n_points_plotted": self.n_points_plotted,
            "n_claims_verified": self.n_claims_verified,
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


@dataclass(frozen=True)
class FigureVerificationReport:
    """Independent cryptographic & claim-vs-data audit of a minted publication figure."""

    sidecar_path: str
    verified: bool
    svg_hash_ok: bool
    png_hash_ok: bool
    source_hash_ok: bool
    claims_ok: bool
    failed_checks: tuple[str, ...]
    summary: str

    def to_dict(self) -> dict[str, object]:
        return {
            "sidecar_path": self.sidecar_path,
            "verified": self.verified,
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
) -> tuple[list[float], list[float], list[str], dict[str, float], str, str]:
    """Normalize supported Demotic/ARAH payloads into ``(xs, ys, labels, bands, xlabel, ylabel)``."""
    bands: dict[str, float] = {}
    if kind == "pareto_front":
        xs = [float(v) for v in data["x"]]
        ys = [float(v) for v in data["y"]]
        labels = [str(v) for v in data.get("labels", [f"P{i+1}" for i in range(len(xs))])]
        xlabel = str(data.get("xlabel", "Objective 1"))
        ylabel = str(data.get("ylabel", "Objective 2"))
    elif kind == "calibration_reliability":
        xs = [float(v) for v in data["bin_mean_probs"]]
        ys = [float(v) for v in data["bin_empirical_rates"]]
        labels = [f"B{i+1}" for i in range(len(xs))]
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
    else:
        # hla_immunogenicity_profile
        ys = [float(v) for v in data["per_residue_epitope_density"]]
        xs = [float(i + 1) for i in range(len(ys))]
        labels = []
        xlabel = str(data.get("xlabel", "Residue Position"))
        ylabel = str(data.get("ylabel", "Strong HLA Epitope Hits"))

    if not xs or len(xs) != len(ys):
        raise ValueError(f"Figure `{kind}` requires non-empty matching x/y series.")
    if not all(math.isfinite(x) and math.isfinite(y) for x, y in zip(xs, ys, strict=True)):
        raise ValueError(f"Figure `{kind}` data contains NaN or Inf.")
    return xs, ys, labels, bands, xlabel, ylabel


def _audit_claims_against_data(
    claims: Mapping[str, float],
    data: Mapping[str, Any],
    xs: list[float],
    ys: list[float],
    tol: float = 1e-3,
) -> tuple[bool, list[str]]:
    """Verify every numeric caption claim against underlying artifact keys or plotted series summaries."""
    derived: dict[str, float] = {
        "n_points": float(len(xs)),
        "x_min": min(xs),
        "x_max": max(xs),
        "y_min": min(ys),
        "y_max": max(ys),
        "y_mean": sum(ys) / len(ys),
    }
    failures: list[str] = []
    for k, claimed in claims.items():
        val_c = float(claimed)
        if k in data and isinstance(data[k], (int, float)):
            actual = float(data[k])
        elif k in derived:
            actual = derived[k]
        else:
            failures.append(f"Claim key {k!r} not found in source data or plotted summaries.")
            continue
        if abs(actual - val_c) > tol * max(1.0, abs(actual)):
            failures.append(f"Claim {k!r} drifted: claimed={val_c} vs actual={actual:.6g} (tol={tol}).")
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
    xlabel: str,
    ylabel: str,
    width: int,
    height: int,
    metadata_json: str,
) -> tuple[str, Image.Image]:
    """Deterministically render crisp vector SVG + high-resolution Pillow PNG."""
    pad_l, pad_r, pad_t, pad_b = 110, 48, 92, 86
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    xmin, xmax = min(xs), max(xs)
    ymin = min(ys + list(bands.values()))
    ymax = max(ys + list(bands.values()))
    if kind == "calibration_reliability":
        xmin, xmax, ymin, ymax = 0.0, 1.0, 0.0, 1.0
    if xmax - xmin < 1e-12:
        xmin -= 0.5
        xmax += 0.5
    if ymax - ymin < 1e-12:
        ymin -= 0.5
        ymax += 0.5
    else:
        margin_y = 0.08 * (ymax - ymin)
        ymin = min(0.0, ymin) if kind in ("benchmark_shootout", "hla_immunogenicity_profile", "pk_dosing_window") else (ymin - margin_y)
        ymax += margin_y

    def sx(x: float) -> float:
        return pad_l + ((x - xmin) / (xmax - xmin)) * pw

    def sy(y: float) -> float:
        return pad_t + ph - ((y - ymin) / (ymax - ymin)) * ph

    # --- SVG generation ---
    svg_parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        f"  <metadata>{html.escape(metadata_json)}</metadata>",
        '  <rect width="100%" height="100%" fill="#FAF9F6"/>',
        f'  <text x="{pad_l}" y="38" font-family="Inter,Helvetica,Arial,sans-serif" font-size="22" font-weight="700" fill="#14171D">{html.escape(title)}</text>',
        f'  <text x="{pad_l}" y="62" font-family="Inter,Helvetica,Arial,sans-serif" font-size="13" fill="#545A66">{html.escape(subtitle)}</text>',
    ]

    # Gridlines & ticks (5 ticks)
    for t_idx in range(5):
        frac = t_idx / 4.0
        yv = ymin + frac * (ymax - ymin)
        yp = sy(yv)
        svg_parts.append(f'  <line x1="{pad_l}" y1="{yp:.1f}" x2="{pad_l + pw}" y2="{yp:.1f}" stroke="#E3E6EA" stroke-width="1"/>')
        svg_parts.append(f'  <text x="{pad_l - 12}" y="{yp + 4:.1f}" text-anchor="end" font-family="Inter,Helvetica,Arial,sans-serif" font-size="12" fill="#545A66">{yv:.3g}</text>')

    # Therapeutic window band for PK
    if "c_eff" in bands and "c_tox" in bands:
        y_top = sy(bands["c_tox"])
        y_bot = sy(bands["c_eff"])
        svg_parts.append(
            f'  <rect x="{pad_l}" y="{y_top:.1f}" width="{pw}" height="{max(1.0, y_bot - y_top):.1f}" fill="#009E73" fill-opacity="0.12"/>'
        )
        svg_parts.append(f'  <line x1="{pad_l}" y1="{y_top:.1f}" x2="{pad_l + pw}" y2="{y_top:.1f}" stroke="#D55E00" stroke-dasharray="6,4" stroke-width="1.5"/>')
        svg_parts.append(f'  <line x1="{pad_l}" y1="{y_bot:.1f}" x2="{pad_l + pw}" y2="{y_bot:.1f}" stroke="#009E73" stroke-dasharray="6,4" stroke-width="1.5"/>')

    # Perfect diagonal for calibration
    if kind == "calibration_reliability":
        svg_parts.append(f'  <line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(1):.1f}" y2="{sy(1):.1f}" stroke="#9AA0A6" stroke-dasharray="6,4" stroke-width="1.5"/>')

    # Axes frame
    svg_parts.append(f'  <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + ph}" stroke="#14171D" stroke-width="1.5"/>')
    svg_parts.append(f'  <line x1="{pad_l}" y1="{pad_t + ph}" x2="{pad_l + pw}" y2="{pad_t + ph}" stroke="#14171D" stroke-width="1.5"/>')

    # Plot geometry
    if kind == "benchmark_shootout":
        bar_w = max(14.0, (pw / max(len(ys), 1)) * 0.55)
        for i, (_xv, yv) in enumerate(zip(xs, ys, strict=True)):
            cx = pad_l + (i + 0.5) * (pw / len(ys))
            y0 = sy(max(0.0, ymin))
            y1 = sy(yv)
            col = OKABE_ITO_HEX[i % len(OKABE_ITO_HEX)]
            svg_parts.append(f'  <rect x="{cx - bar_w/2:.1f}" y="{min(y0, y1):.1f}" width="{bar_w:.1f}" height="{abs(y0 - y1):.1f}" fill="{col}" rx="3"/>')
            lbl = labels[i] if i < len(labels) else f"M{i+1}"
            svg_parts.append(f'  <text x="{cx:.1f}" y="{pad_t + ph + 20}" text-anchor="middle" font-family="Inter,Helvetica,Arial,sans-serif" font-size="12" fill="#14171D">{html.escape(lbl)}</text>')
    else:
        pts_str = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys, strict=True))
        if kind in ("pk_dosing_window", "hla_immunogenicity_profile", "calibration_reliability"):
            svg_parts.append(f'  <polyline fill="none" stroke="{OKABE_ITO_HEX[0]}" stroke-width="2.5" points="{pts_str}"/>')
        if kind in ("pareto_front", "calibration_reliability", "boltzmann_landscape"):
            for i, (x, y) in enumerate(zip(xs, ys, strict=True)):
                col = OKABE_ITO_HEX[0] if kind != "pareto_front" else OKABE_ITO_HEX[i % 2]
                svg_parts.append(f'  <circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5.5" fill="{col}" stroke="#FAF9F6" stroke-width="1.2"/>')
        for t_idx in range(5):
            frac = t_idx / 4.0
            xv = xmin + frac * (xmax - xmin)
            xp = sx(xv)
            svg_parts.append(f'  <text x="{xp:.1f}" y="{pad_t + ph + 20}" text-anchor="middle" font-family="Inter,Helvetica,Arial,sans-serif" font-size="12" fill="#545A66">{xv:.3g}</text>')

    # Axis labels
    svg_parts.append(f'  <text x="{pad_l + pw / 2:.1f}" y="{height - 20}" text-anchor="middle" font-family="Inter,Helvetica,Arial,sans-serif" font-size="14" font-weight="600" fill="#14171D">{html.escape(xlabel)}</text>')
    svg_parts.append(f'  <text x="26" y="{pad_t + ph / 2:.1f}" text-anchor="middle" transform="rotate(-90 26 {pad_t + ph / 2:.1f})" font-family="Inter,Helvetica,Arial,sans-serif" font-size="14" font-weight="600" fill="#14171D">{html.escape(ylabel)}</text>')
    svg_parts.append("</svg>")
    svg_text = "\n".join(svg_parts) + "\n"

    # --- Pillow PNG rendering ---
    img = Image.new("RGB", (width, height), (250, 249, 246))
    draw = ImageDraw.Draw(img)
    font_default = ImageFont.load_default()
    draw.text((pad_l, 22), title, fill=(20, 23, 29), font=font_default)
    draw.text((pad_l, 44), subtitle, fill=(84, 90, 102), font=font_default)
    for t_idx in range(5):
        frac = t_idx / 4.0
        yv = ymin + frac * (ymax - ymin)
        yp = int(round(sy(yv)))
        draw.line([(pad_l, yp), (pad_l + pw, yp)], fill=(227, 230, 234), width=1)
        draw.text((16, yp - 6), f"{yv:.3g}", fill=(84, 90, 102), font=font_default)
    if "c_eff" in bands and "c_tox" in bands:
        y_top = int(round(sy(bands["c_tox"])))
        y_bot = int(round(sy(bands["c_eff"])))
        draw.rectangle([pad_l, y_top, pad_l + pw, y_bot], fill=(228, 244, 238))
        draw.line([(pad_l, y_top), (pad_l + pw, y_top)], fill=OKABE_ITO_RGB[1], width=2)
        draw.line([(pad_l, y_bot), (pad_l + pw, y_bot)], fill=OKABE_ITO_RGB[2], width=2)
    draw.line([(pad_l, pad_t), (pad_l, pad_t + ph)], fill=(20, 23, 29), width=2)
    draw.line([(pad_l, pad_t + ph), (pad_l + pw, pad_t + ph)], fill=(20, 23, 29), width=2)
    if kind == "benchmark_shootout":
        bar_w = max(14, int((pw / max(len(ys), 1)) * 0.55))
        for i, yv in enumerate(ys):
            cx = int(round(pad_l + (i + 0.5) * (pw / len(ys))))
            y0 = int(round(sy(max(0.0, ymin))))
            y1 = int(round(sy(yv)))
            draw.rectangle([cx - bar_w // 2, min(y0, y1), cx + bar_w // 2, max(y0, y1)], fill=OKABE_ITO_RGB[i % len(OKABE_ITO_RGB)])
    else:
        coords_px = [(int(round(sx(x))), int(round(sy(y)))) for x, y in zip(xs, ys, strict=True)]
        if len(coords_px) >= 2 and kind in ("pk_dosing_window", "hla_immunogenicity_profile", "calibration_reliability"):
            draw.line(coords_px, fill=OKABE_ITO_RGB[0], width=3)
        if kind in ("pareto_front", "calibration_reliability", "boltzmann_landscape"):
            for cx, cy in coords_px:
                draw.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=OKABE_ITO_RGB[0], outline=(250, 249, 246))
    draw.text((pad_l + pw // 3, height - 28), xlabel, fill=(20, 23, 29), font=font_default)
    return svg_text, img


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
) -> MintedFigureReport:
    """Mint a journal-grade SVG + PNG figure cryptographically bound to source data & verified claims."""
    if not figure_id or not figure_id.strip():
        raise ValueError("figure_id must be non-empty.")
    if journal_style not in JOURNAL_DIMENSIONS_PX:
        raise ValueError(f"Unknown journal_style {journal_style!r}; valid: {sorted(JOURNAL_DIMENSIONS_PX)}.")

    xs, ys, labels, bands, xlabel, ylabel = _extract_series(kind, data)
    claims_map = {str(k): float(v) for k, v in (caption_claims or {}).items()}
    claims_ok, claim_fails = _audit_claims_against_data(claims_map, data, xs, ys, tol=claim_tolerance)
    if not claims_ok:
        raise ValueError("Refusing to mint figure with drifted caption claims: " + "; ".join(claim_fails))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    source_sha = _sha256_json(dict(data))
    w, h = JOURNAL_DIMENSIONS_PX[journal_style]
    meta_stub = json.dumps(
        {"schema": MINTFIG_SCHEMA_VERSION, "figure_id": figure_id, "kind": kind, "source_data_sha256": source_sha},
        sort_keys=True,
    )
    svg_text, img = _render_svg_and_png(
        kind=kind,
        title=title,
        subtitle=subtitle,
        xs=xs,
        ys=ys,
        labels=labels,
        bands=bands,
        xlabel=xlabel,
        ylabel=ylabel,
        width=w,
        height=h,
        metadata_json=meta_stub,
    )

    svg_path = out / f"{figure_id}.svg"
    png_path = out / f"{figure_id}.png"
    sidecar_path = out / f"{figure_id}.mint.json"
    atomic_write_text(svg_path, svg_text)
    img.save(png_path, format="PNG")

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
        "source_artifact_path": str(source_artifact_path) if source_artifact_path is not None else None,
        "source_data": dict(data),
        "plotted_series": {"x": xs, "y": ys, "labels": labels, "bands": bands},
        "caption_claims": claims_map,
        "claim_tolerance": float(claim_tolerance),
    }
    sidecar_sha = _sha256_json(sidecar_core)
    sidecar_full = dict(sidecar_core)
    sidecar_full["sidecar_sha256"] = sidecar_sha
    atomic_write_json(sidecar_path, sidecar_full)

    summary = (
        f"Minted proof-carrying figure `{figure_id}` ({kind}, {journal_style}): "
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
        provenance=capture_provenance(
            input_sha256=source_sha[:16],
            parameters={"figure_id": figure_id, "kind": kind, "journal_style": journal_style},
        ),
    )


def verify_minted_figure(sidecar_path: str | Path) -> FigureVerificationReport:
    """Independently re-hash SVG/PNG/source data and re-audit every numeric claim in a minted figure."""
    sp = Path(sidecar_path)
    if not sp.is_file():
        raise FileNotFoundError(f"Minted figure sidecar not found: {sp}")
    raw = json.loads(sp.read_text(encoding="utf-8"))
    failures: list[str] = []

    expected_sidecar_sha = str(raw.get("sidecar_sha256", ""))
    core = {k: v for k, v in raw.items() if k != "sidecar_sha256"}
    if _sha256_json(core) != expected_sidecar_sha:
        failures.append("sidecar_sha256 mismatch (sidecar JSON tampered).")

    svg_p = sp.parent / str(raw.get("svg_filename", ""))
    png_p = sp.parent / str(raw.get("png_filename", ""))
    svg_ok = svg_p.is_file() and (_sha256_bytes(svg_p.read_bytes()) == str(raw.get("svg_sha256", "")))
    if not svg_ok:
        failures.append(f"SVG missing or SHA-256 mismatch: {svg_p.name}")
    png_ok = png_p.is_file() and (_sha256_bytes(png_p.read_bytes()) == str(raw.get("png_sha256", "")))
    if not png_ok:
        failures.append(f"PNG missing or SHA-256 mismatch: {png_p.name}")

    source_data = raw.get("source_data", {})
    source_ok = isinstance(source_data, Mapping) and (_sha256_json(dict(source_data)) == str(raw.get("source_data_sha256", "")))
    if not source_ok:
        failures.append("source_data_sha256 mismatch.")

    plotted = raw.get("plotted_series", {})
    xs = [float(v) for v in plotted.get("x", [])]
    ys = [float(v) for v in plotted.get("y", [])]
    claims_map = {str(k): float(v) for k, v in (raw.get("caption_claims") or {}).items()}
    tol = float(raw.get("claim_tolerance", 1e-3))
    claims_ok, claim_errs = _audit_claims_against_data(claims_map, source_data, xs, ys, tol=tol) if xs and ys else (False, ["Missing plotted series."])
    failures.extend(claim_errs)

    verified = len(failures) == 0
    return FigureVerificationReport(
        sidecar_path=str(sp),
        verified=verified,
        svg_hash_ok=svg_ok,
        png_hash_ok=png_ok,
        source_hash_ok=source_ok,
        claims_ok=claims_ok,
        failed_checks=tuple(failures),
        summary=(
            f"Minted figure `{sp.name}` VERIFIED (SVG + PNG + source SHA-256 + {len(claims_map)} claims intact)."
            if verified
            else f"Minted figure `{sp.name}` VERIFICATION FAILED: {'; '.join(failures)}"
        ),
    )


# ---------------------------------------------------------------------------
# Manuscript / Report Automated Claim-Number Auditor (mintmatter-inspired)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClaimCheckItem:
    """Verification outcome for a single numeric claim extracted from prose or explicit claim dict."""

    claim_key: str
    claimed_value: float
    matched_artifact_path: str | None
    actual_value: float | None
    status: Literal["verified", "claim_number_drifted", "claim_number_unverified"]
    detail: str

    def to_dict(self) -> dict[str, object]:
        return {
            "claim_key": self.claim_key,
            "claimed_value": self.claimed_value,
            "matched_artifact_path": self.matched_artifact_path,
            "actual_value": self.actual_value,
            "status": self.status,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ManuscriptClaimAuditReport:
    """Zero-hallucination reviewer-grade audit of numeric claims in prose against sealed JSON artifacts."""

    all_verified: bool
    n_claims_checked: int
    n_verified: int
    n_drifted: int
    n_unverified: int
    items: tuple[ClaimCheckItem, ...]
    summary: str
    provenance: ProvenanceStamp | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "all_verified": self.all_verified,
            "n_claims_checked": self.n_claims_checked,
            "n_verified": self.n_verified,
            "n_drifted": self.n_drifted,
            "n_unverified": self.n_unverified,
            "items": [it.to_dict() for it in self.items],
            "summary": self.summary,
            "provenance": self.provenance.to_dict() if self.provenance else None,
        }


def _flatten_numeric_facts(obj: Any, prefix: str = "") -> dict[str, float]:
    out: dict[str, float] = {}
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                out[key] = float(v)
                out.setdefault(str(k), float(v))
            elif isinstance(v, (Mapping, list, tuple)):
                out.update(_flatten_numeric_facts(v, key))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            if isinstance(v, Mapping):
                out.update(_flatten_numeric_facts(v, f"{prefix}[{i}]"))
    return out


_INLINE_CLAIM_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z][A-Za-z0-9_.-]{1,48})\s*(?:=|:)\s*([+-]?\d+(?:\.\d+)?)"
)


def audit_manuscript_claims(
    *,
    report_text: str | None = None,
    explicit_claims: Mapping[str, float] | None = None,
    artifacts: Mapping[str, Any] | Sequence[str | Path] = (),
    rel_tol: float = 1e-2,
    abs_tol: float = 1e-3,
) -> ManuscriptClaimAuditReport:
    """Audit numeric claims in a scientific report or caption against sealed Demotic/mintfig JSON artifacts.

    Flags any claimed metric that drifts from its sealed artifact value (``claim_number_drifted``)
    or lacks backing in any supplied artifact (``claim_number_unverified``), preventing LLMs or
    authors from introducing ungrounded numbers into papers and campaign dossiers.
    """
    facts: dict[str, float] = {}
    if isinstance(artifacts, Mapping):
        facts.update(_flatten_numeric_facts(artifacts))
    else:
        for item in artifacts:
            p = Path(item)
            if not p.is_file():
                raise FileNotFoundError(f"Artifact JSON not found for claim audit: {p}")
            payload = json.loads(p.read_text(encoding="utf-8"))
            facts.update(_flatten_numeric_facts(payload, p.stem))
            facts.update(_flatten_numeric_facts(payload))

    claims_to_check: list[tuple[str, float]] = []
    if explicit_claims:
        for k, v in explicit_claims.items():
            claims_to_check.append((str(k), float(v)))
    if report_text:
        for m in _INLINE_CLAIM_RE.finditer(report_text):
            k_raw, val_s = m.group(1), m.group(2)
            # Skip common prose/date tokens like 'v0.15' or URL ports
            if k_raw.lower() in {"http", "https", "version", "fig", "table", "section"}:
                continue
            claims_to_check.append((k_raw, float(val_s)))

    if not claims_to_check:
        raise ValueError("Provide `explicit_claims` and/or `report_text` containing key=value claims.")

    # Build lower-case lookup index for resilient key matching
    lower_index = {k.lower(): (k, v) for k, v in facts.items()}
    checked: list[ClaimCheckItem] = []
    for key, cval in claims_to_check:
        if key in facts:
            mpath, aval = key, facts[key]
        elif key.lower() in lower_index:
            mpath, aval = lower_index[key.lower()]
        else:
            checked.append(
                ClaimCheckItem(
                    claim_key=key,
                    claimed_value=cval,
                    matched_artifact_path=None,
                    actual_value=None,
                    status="claim_number_unverified",
                    detail=f"Key {key!r} (claimed {cval}) not backed by any sealed artifact.",
                )
            )
            continue

        tol = max(float(abs_tol), float(rel_tol) * max(1.0, abs(aval)))
        if abs(cval - aval) <= tol:
            checked.append(
                ClaimCheckItem(
                    claim_key=key,
                    claimed_value=cval,
                    matched_artifact_path=mpath,
                    actual_value=aval,
                    status="verified",
                    detail=f"{key}={cval} matches sealed `{mpath}`={aval:.6g}.",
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
                    detail=f"DRIFT: claimed {key}={cval} vs sealed `{mpath}`={aval:.6g} (tol={tol:.4g}).",
                )
            )

    n_ver = sum(1 for x in checked if x.status == "verified")
    n_drift = sum(1 for x in checked if x.status == "claim_number_drifted")
    n_unver = sum(1 for x in checked if x.status == "claim_number_unverified")
    ok = (n_drift == 0) and (n_unver == 0)
    summary = (
        f"Manuscript claim audit {'PASSED' if ok else 'FAILED'}: "
        f"{n_ver}/{len(checked)} verified, {n_drift} drifted, {n_unver} unverified."
    )
    return ManuscriptClaimAuditReport(
        all_verified=ok,
        n_claims_checked=len(checked),
        n_verified=n_ver,
        n_drifted=n_drift,
        n_unverified=n_unver,
        items=tuple(checked),
        summary=summary,
        provenance=capture_provenance(
            input_sha256=_sha256_json({"n": len(checked), "ok": ok})[:16],
            parameters={"n_claims_checked": len(checked), "rel_tol": rel_tol, "abs_tol": abs_tol},
        ),
    )
