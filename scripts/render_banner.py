"""Render the Demotic README hero banners (light & dark) and GitHub social-preview image.

Combines editorial typography (pinned Inter 4 variable font, SIL OFL 1.1, in ``assets/fonts``)
with Demotic's ceramic protein-interface sculpture (``assets/brand/demotic-sculpture.png``)
and non-crossing scientific annotations inside a strict 80px Open Graph safe zone
(1120x560 inside 1280x640). Every colour pair is verified with the APCA-W3 (0.0.98G-4g)
perceptual lightness-contrast algorithm for both light (positive polarity) and dark
(negative polarity) editions.

Outputs:
- ``assets/brand/demotic-social.png``: 1280x640 light edition (GitHub Social Preview + light README).
- ``assets/brand/demotic-social-dark.png``: 1280x640 dark edition (GitHub dark-mode README).
- ``assets/brand/manifest.json``: copy, APCA Lc audit, sizes, and SHA-256 hashes.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT: Final = Path(__file__).resolve().parent.parent
FONT_PATH: Final = ROOT / "assets" / "fonts" / "InterVariable.ttf"
SCULPTURE_PATH: Final = ROOT / "assets" / "brand" / "demotic-sculpture.png"
OUT_DIR: Final = ROOT / "assets" / "brand"
OUT_LIGHT_PNG: Final = OUT_DIR / "demotic-social.png"
OUT_DARK_PNG: Final = OUT_DIR / "demotic-social-dark.png"
MANIFEST: Final = OUT_DIR / "manifest.json"

WIDTH: Final = 1280
HEIGHT: Final = 640
SUPERSAMPLE: Final = 3

# Editorial copy (recorded verbatim in manifest.json).
WORDMARK: Final = "demotic"
HEADLINE: Final = ("Model molecules.", "Verify the physics.")
SUPPORT: Final = (
    "PyTorch physics and Lean-4 checks for",
    "proteins, ligands, RNA, and ensembles.",
)
FOOTER_META: Final = "v0.18.0  \u00b7  PyTorch  \u00b7  OpenMM  \u00b7  C++17  \u00b7  MCP"
CALLOUT_TOP: Final = ("2PTC interface", "Sc 0.768  \u00b7  \u0394G \u221224.9 REU")
CALLOUT_BOT: Final = ("Lean-4 + Ed25519", "693 thms  \u00b7  20 live checks")

# Verified interior studio-paper window coordinates (x, y) in 1024x1024 demotic-sculpture.png:
# (1) open window inside the lower-left cobalt ribbon loop, (2) narrow gap at lower-right rim.
INTERIOR_PAPER_SEEDS: Final[tuple[tuple[int, int], ...]] = ((340, 660), (640, 726))


@dataclass(frozen=True)
class ThemePalette:
    name: str
    paper: tuple[int, int, int]
    ink: tuple[int, int, int]
    ink_soft: tuple[int, int, int]
    ink_muted: tuple[int, int, int]
    accent: tuple[int, int, int]
    hotspot: tuple[int, int, int]
    hairline: tuple[int, int, int]
    halo_rgb: tuple[int, int, int] | None
    halo_alpha: float
    # APCA polarity weight tuning: slightly lighter strokes on dark backgrounds reduce irradiation bloom.
    weight_wordmark: int
    weight_headline: int
    weight_support: int
    weight_meta: int
    weight_callout_title: int
    weight_callout_body: int


LIGHT_THEME: Final = ThemePalette(
    name="light",
    paper=(247, 246, 243),
    ink=(20, 23, 29),
    ink_soft=(64, 70, 82),
    ink_muted=(78, 84, 96),
    accent=(18, 86, 126),
    hotspot=(186, 68, 32),
    hairline=(192, 196, 202),
    halo_rgb=None,
    halo_alpha=0.0,
    weight_wordmark=650,
    weight_headline=660,
    weight_support=430,
    weight_meta=500,
    weight_callout_title=620,
    weight_callout_body=450,
)

DARK_THEME: Final = ThemePalette(
    name="dark",
    paper=(13, 17, 23),  # GitHub dark canvas (#0d1117)
    ink=(242, 245, 250),
    ink_soft=(200, 210, 222),
    ink_muted=(182, 194, 208),
    accent=(114, 204, 246),  # Luminous mineral cobalt-cyan calibrated to |Lc| >= 70
    hotspot=(238, 122, 86),  # Warm terracotta-coral calibrated for dark polarity
    hairline=(84, 96, 114),
    halo_rgb=(34, 52, 70),  # Subtle studio key-light behind ceramic sculpture on obsidian
    halo_alpha=0.42,
    weight_wordmark=600,
    weight_headline=590,
    weight_support=410,
    weight_meta=470,
    weight_callout_title=570,
    weight_callout_body=430,
)


def apca_lc(text_rgb: tuple[int, int, int], bg_rgb: tuple[int, int, int]) -> float:
    """Compute exact APCA-W3 (0.0.98G-4g) perceptual Lightness Contrast (Lc)."""

    def _y(rgb: tuple[int, int, int]) -> float:
        r, g, b = (c / 255.0 for c in rgb)
        y = 0.2126729 * (r**2.4) + 0.7151522 * (g**2.4) + 0.0721750 * (b**2.4)
        return y if y >= 0.022 else y + (0.022 - y) ** 1.414

    yt = _y(text_rgb)
    yb = _y(bg_rgb)
    if abs(yb - yt) < 0.0005:
        return 0.0
    if yb > yt:
        sapc = (yb**0.56 - yt**0.57) * 1.14
        return 0.0 if sapc < 0.1 else (sapc - 0.027) * 100.0
    sapc = (yb**0.65 - yt**0.62) * 1.14
    return 0.0 if sapc > -0.1 else (sapc + 0.027) * 100.0


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _s(v: float) -> int:
    return round(v * SUPERSAMPLE)


def _font(size: int, weight: int) -> ImageFont.FreeTypeFont:
    font = ImageFont.truetype(str(FONT_PATH), size * SUPERSAMPLE)
    values = []
    for axis in font.get_variation_axes():
        raw = axis.get("name", b"")
        name = (raw.decode() if isinstance(raw, bytes) else str(raw)).lower()
        if name.startswith("weight"):
            values.append(weight)
        elif name.startswith("optical"):
            values.append(min(max(size, axis["minimum"]), axis["maximum"]))
        else:
            values.append(axis["default"])
    font.set_variation_by_axes(values)
    return font


def _extract_sculpture_rgba(path: Path, *, dark_defringe: bool = False) -> Image.Image:
    """Remove exterior studio paper and enclosed loop windows while preserving alabaster folds."""
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape

    corners = np.concatenate(
        [
            rgb[:12, :12].reshape(-1, 3),
            rgb[:12, -12:].reshape(-1, 3),
            rgb[-12:, :12].reshape(-1, 3),
            rgb[-12:, -12:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_color = np.median(corners, axis=0)
    dist = np.linalg.norm(rgb - bg_color[None, None, :], axis=-1)

    bg_candidate = dist < (20.0 if dark_defringe else 14.0)
    backdrop = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()

    # 1. Seed outer border pixels
    for x in range(w):
        if bg_candidate[0, x]:
            backdrop[0, x] = True
            q.append((0, x))
        if bg_candidate[h - 1, x]:
            backdrop[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(1, h - 1):
        if bg_candidate[y, 0]:
            backdrop[y, 0] = True
            q.append((y, 0))
        if bg_candidate[y, w - 1]:
            backdrop[y, w - 1] = True
            q.append((y, w - 1))

    # 2. Seed enclosed studio-paper cutouts inside the ceramic ribbon loops (verified in 1024x1024 source)
    for sx, sy in INTERIOR_PAPER_SEEDS:
        if 0 <= sy < h and 0 <= sx < w and dist[sy, sx] < 16.0 and not backdrop[sy, sx]:
            backdrop[sy, sx] = True
            q.append((sy, sx))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not backdrop[ny, nx] and bg_candidate[ny, nx]:
                backdrop[ny, nx] = True
                q.append((ny, nx))

    alpha = np.where(backdrop, 0, 255).astype(np.uint8)
    alpha_img = Image.fromarray(alpha, mode="L")
    alpha_img = alpha_img.filter(ImageFilter.MinFilter(5 if dark_defringe else 3))
    alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(radius=1.0 if dark_defringe else 1.1))

    # On dark obsidian, gently attenuate semi-transparent rim pixels to prevent bright paper bleed
    out_rgb = rgb.copy()
    if dark_defringe:
        a_f = np.asarray(alpha_img, dtype=np.float32) / 255.0
        rim = (a_f > 0.0) & (a_f < 0.85)
        out_rgb[rim] = out_rgb[rim] * (0.45 + 0.55 * a_f[rim, None])

    rgba = Image.fromarray(np.clip(out_rgb, 0, 255).astype(np.uint8), mode="RGB").convert("RGBA")
    rgba.putalpha(alpha_img)
    bbox = rgba.getbbox()
    if bbox is not None:
        rgba = rgba.crop(bbox)
    return rgba


def _studio_halo(
    canvas: Image.Image,
    cx: float,
    cy: float,
    radius: float,
    rgb: tuple[int, int, int],
    max_alpha: float,
) -> None:
    """Composite a subtle radial studio key-light behind the sculpture on dark surfaces."""
    w, h = canvas.size
    yy, xx = np.ogrid[:h, :w]
    dx = (xx - _s(cx)) / float(_s(radius))
    dy = (yy - _s(cy)) / float(_s(radius))
    r2 = dx * dx + dy * dy
    a = np.clip(np.exp(-2.2 * r2) * max_alpha, 0.0, 1.0)
    layer = np.zeros((h, w, 4), dtype=np.uint8)
    layer[..., 0] = rgb[0]
    layer[..., 1] = rgb[1]
    layer[..., 2] = rgb[2]
    layer[..., 3] = (a * 255.0).astype(np.uint8)
    canvas.alpha_composite(Image.fromarray(layer, mode="RGBA"))


def _mark(draw: ImageDraw.ImageDraw, x: float, y: float, size: float, theme: ThemePalette) -> None:
    """Interlocking interface mark: two opposing arcs cradling a hotspot dot."""
    stroke = max(2, _s(size * 0.145))
    left_box = (_s(x), _s(y + size * 0.08), _s(x + size * 0.80), _s(y + size * 0.88))
    draw.arc(left_box, start=108, end=272, fill=theme.accent, width=stroke)
    right_box = (_s(x + size * 0.20), _s(y + size * 0.12), _s(x + size), _s(y + size * 0.92))
    draw.arc(right_box, start=288, end=92, fill=theme.ink, width=stroke)
    cx = x + size * 0.50
    cy = y + size * 0.50
    r = size * 0.14
    draw.ellipse((_s(cx - r), _s(cy - r), _s(cx + r), _s(cy + r)), fill=theme.hotspot)


def _draw_leader_callout(
    draw: ImageDraw.ImageDraw,
    anchor_xy: tuple[float, float],
    elbow_xy: tuple[float, float],
    text_x: float,
    lines: tuple[str, str],
    *,
    dot_color: tuple[int, int, int],
    theme: ThemePalette,
) -> None:
    """Draw a clean non-crossing leader line + direct two-line monograph annotation."""
    ax, ay = anchor_xy
    ex, ey = elbow_xy
    draw.line((_s(ax), _s(ay), _s(ex), _s(ey)), fill=theme.hairline, width=_s(1.6))
    draw.line((_s(ex), _s(ey), _s(text_x), _s(ey)), fill=theme.hairline, width=_s(1.6))
    r = 4.2
    draw.ellipse((_s(ax - r), _s(ay - r), _s(ax + r), _s(ay + r)), fill=dot_color)
    draw.ellipse(
        (_s(ax - r - 2.2), _s(ay - r - 2.2), _s(ax + r + 2.2), _s(ay + r + 2.2)),
        outline=theme.paper,
        width=_s(1.6),
    )

    f_title = _font(17, theme.weight_callout_title)
    f_body = _font(16, theme.weight_callout_body)
    tx = text_x + 12
    draw.text((_s(tx), _s(ey - 1)), lines[0], font=f_title, fill=theme.ink, anchor="ls")
    draw.text((_s(tx), _s(ey + 22)), lines[1], font=f_body, fill=theme.ink_soft, anchor="ls")


def _text(draw: ImageDraw.ImageDraw, theme: ThemePalette) -> None:
    left = 84.0
    _mark(draw, left, 82.0, 34.0, theme)
    draw.text(
        (_s(left + 46), _s(111)),
        WORDMARK,
        font=_font(32, theme.weight_wordmark),
        fill=theme.ink,
        anchor="ls",
    )

    # Horizontally aligned optical center against the right-column sculpture (cy = 310)
    head = _font(62, theme.weight_headline)
    draw.text((_s(left), _s(268)), HEADLINE[0], font=head, fill=theme.ink, anchor="ls")
    draw.text((_s(left), _s(346)), HEADLINE[1], font=head, fill=theme.accent, anchor="ls")

    support = _font(24, theme.weight_support)
    for i, line in enumerate(SUPPORT):
        draw.text(
            (_s(left), _s(418 + i * 35)), line, font=support, fill=theme.ink_soft, anchor="ls"
        )

    # Quiet runtime-engine line anchored inside bottom safe zone (y = 544 <= 560)
    draw.text(
        (_s(left), _s(544)),
        FOOTER_META,
        font=_font(16, theme.weight_meta),
        fill=theme.ink_muted,
        anchor="ls",
    )


def _render_variant(theme: ThemePalette, out_png: Path) -> dict[str, object]:
    canvas = Image.new("RGBA", (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE), (*theme.paper, 255))

    sculp_cx = 934.0
    sculp_cy = 310.0
    if theme.halo_rgb is not None and theme.halo_alpha > 0.0:
        _studio_halo(
            canvas, sculp_cx, sculp_cy, radius=245.0, rgb=theme.halo_rgb, max_alpha=theme.halo_alpha
        )

    sculpture = _extract_sculpture_rgba(SCULPTURE_PATH, dark_defringe=(theme.name == "dark"))
    target_h = _s(356)
    scale = target_h / sculpture.height
    target_w = round(sculpture.width * scale)
    sculp_resized = sculpture.resize((target_w, target_h), Image.Resampling.LANCZOS)
    paste_x = round(_s(sculp_cx) - target_w / 2)
    paste_y = round(_s(sculp_cy) - target_h / 2)
    canvas.alpha_composite(sculp_resized, dest=(paste_x, paste_y))

    draw = ImageDraw.Draw(canvas)
    _text(draw, theme)

    # Non-crossing monograph leader callouts firmly seated on ceramic surfaces inside 80px safe zone:
    _draw_leader_callout(
        draw,
        anchor_xy=(sculp_cx - 52, sculp_cy - 92),
        elbow_xy=(sculp_cx - 92, 96),
        text_x=sculp_cx - 70,
        lines=CALLOUT_TOP,
        dot_color=theme.accent,
        theme=theme,
    )
    _draw_leader_callout(
        draw,
        anchor_xy=(sculp_cx - 26, sculp_cy + 140),
        elbow_xy=(sculp_cx - 52, 526),
        text_x=sculp_cx - 30,
        lines=CALLOUT_BOT,
        dot_color=theme.hotspot,
        theme=theme,
    )

    final = canvas.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = out_png.with_suffix(".png.partial")
    final.save(tmp, format="PNG", optimize=True)
    tmp.replace(out_png)

    contrast_audit = {
        "headline_ink_lc": round(apca_lc(theme.ink, theme.paper), 1),
        "headline_accent_lc": round(apca_lc(theme.accent, theme.paper), 1),
        "support_lc": round(apca_lc(theme.ink_soft, theme.paper), 1),
        "footer_meta_lc": round(apca_lc(theme.ink_muted, theme.paper), 1),
    }
    # Strict APCA perceptual readability floor: |Lc| >= 68 across every text tier in both themes
    for key, lc_val in contrast_audit.items():
        if abs(lc_val) < 68.0:
            raise ValueError(
                f"Theme {theme.name!r} failed APCA readability floor on {key}: Lc={lc_val}"
            )

    return {
        "output": out_png.relative_to(ROOT).as_posix(),
        "theme": theme.name,
        "width": WIDTH,
        "height": HEIGHT,
        "bytes": out_png.stat().st_size,
        "sha256": _sha256(out_png),
        "apca_lc": contrast_audit,
    }


def render() -> dict[str, object]:
    """Render both light and dark 1280x640 banners and record manifest.json."""
    light_info = _render_variant(LIGHT_THEME, OUT_LIGHT_PNG)
    dark_info = _render_variant(DARK_THEME, OUT_DARK_PNG)

    manifest: dict[str, object] = {
        "variants": {
            "light": light_info,
            "dark": dark_info,
        },
        "copy": {
            "wordmark": WORDMARK,
            "headline": list(HEADLINE),
            "support": list(SUPPORT),
            "footer_meta": FOOTER_META,
            "callout_top": list(CALLOUT_TOP),
            "callout_bottom": list(CALLOUT_BOT),
        },
        "inputs": {
            "renderer": {
                "path": "scripts/render_banner.py",
                "sha256": _sha256(Path(__file__).resolve()),
            },
            "sculpture": {
                "path": SCULPTURE_PATH.relative_to(ROOT).as_posix(),
                "sha256": _sha256(SCULPTURE_PATH),
            },
            "font": {
                "path": FONT_PATH.relative_to(ROOT).as_posix(),
                "sha256": _sha256(FONT_PATH),
                "license": "SIL OFL 1.1",
            },
        },
        "pillow": PIL.__version__,
        "supersample": SUPERSAMPLE,
    }
    tmp_manifest = MANIFEST.with_suffix(".json.partial")
    tmp_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    tmp_manifest.replace(MANIFEST)
    return manifest


if __name__ == "__main__":
    print(json.dumps(render(), indent=2, sort_keys=True))
