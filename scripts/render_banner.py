"""Render the Demotic README hero banner and GitHub social-preview image.

Combines editorial typography (pinned Inter 4 variable font, SIL OFL 1.1, in ``assets/fonts``)
with Demotic's art-directed ceramic protein-interface sculpture (``assets/brand/demotic-sculpture.png``)
and subtle geometric contact-shell framing. Every vector shape and glyph is rendered at
``SUPERSAMPLE``x and downsampled with a Lanczos filter for crisp antialiased edges.

Outputs:
- ``assets/brand/demotic-social.png``: 1280x640, GitHub's recommended social-preview size.
- ``assets/brand/manifest.json``: copy, palette, sizes, and SHA-256 hashes of every input and output.
"""

from __future__ import annotations

import hashlib
import json
from collections import deque
from pathlib import Path
from typing import Final

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT: Final = Path(__file__).resolve().parent.parent
FONT_PATH: Final = ROOT / "assets" / "fonts" / "InterVariable.ttf"
SCULPTURE_PATH: Final = ROOT / "assets" / "brand" / "demotic-sculpture.png"
OUT_DIR: Final = ROOT / "assets" / "brand"
OUT_PNG: Final = OUT_DIR / "demotic-social.png"
MANIFEST: Final = OUT_DIR / "manifest.json"

WIDTH: Final = 1280
HEIGHT: Final = 640
SUPERSAMPLE: Final = 3

# Editorial copy — recorded verbatim in manifest.json.
WORDMARK: Final = "demotic"
HEADLINE: Final = ("Design proteins.", "Prove every step.")
SUPPORT: Final = (
    "GPU-native, differentiable, glass-box",
    "macromolecular modeling & interface design.",
)
CALLOUT: Final = (
    "Sc = 0.77  \u00b7  \u0394G = \u221224.9 REU",
    "29 Lean-4 proofs  \u00b7  75 MCP tools",
)

# Palette: warm museum paper, near-black ink, deep Prussian cobalt-teal, quiet terracotta hotspot.
# Every text colour exceeds WCAG AA contrast on PAPER.
PAPER: Final = (247, 246, 243)
INK: Final = (20, 23, 29)
INK_SOFT: Final = (84, 90, 102)
ACCENT: Final = (24, 94, 134)  # deep mineral Prussian cobalt-teal (~6.9:1 on PAPER)
HOTSPOT: Final = (190, 74, 38)  # burnished terracotta-vermilion matching the pocket bead
HAIRLINE: Final = (212, 214, 216)
ARC_FAINT: Final = (204, 212, 219)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _s(v: float) -> int:
    """Scale a layout coordinate to the supersampled canvas."""
    return round(v * SUPERSAMPLE)


def _font(size: int, weight: int) -> ImageFont.FreeTypeFont:
    """Load InterVariable.ttf at ``size`` px (pre-supersampling) with exact variable ``weight``."""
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


def _extract_sculpture_rgba(path: Path) -> Image.Image:
    """Flood-fill remove the uniform exterior background from the studio sculpture with smooth edge feathering.

    Only removes background pixels topologically connected to the outer border, preserving
    pale alabaster stoneware folds inside the sculpture silhouette untouched.
    """
    rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32)
    h, w, _ = rgb.shape

    # Sample exterior background color from the four 12px corner patches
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

    # Connected-component BFS from border pixels within background tolerance
    # (threshold=14 cleanly captures the subtle warm studio paper variation without biting into alabaster)
    bg_candidate = dist < 14.0
    exterior = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        if bg_candidate[0, x]:
            exterior[0, x] = True
            q.append((0, x))
        if bg_candidate[h - 1, x]:
            exterior[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(1, h - 1):
        if bg_candidate[y, 0]:
            exterior[y, 0] = True
            q.append((y, 0))
        if bg_candidate[y, w - 1]:
            exterior[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not exterior[ny, nx] and bg_candidate[ny, nx]:
                exterior[ny, nx] = True
                q.append((ny, nx))

    alpha = np.where(exterior, 0, 255).astype(np.uint8)
    alpha_img = Image.fromarray(alpha, mode="L")
    # Gentle 1px erosion + 1.2px Gaussian feather eliminates any pale fringe along the dark cobalt rim
    alpha_img = alpha_img.filter(ImageFilter.MinFilter(3))
    alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(radius=1.1))

    # Tightly crop around the non-transparent sculpture bounds
    rgba = Image.fromarray(rgb.astype(np.uint8), mode="RGB").convert("RGBA")
    rgba.putalpha(alpha_img)
    bbox = rgba.getbbox()
    if bbox is not None:
        rgba = rgba.crop(bbox)
    return rgba


def _mark(draw: ImageDraw.ImageDraw, x: float, y: float, size: float) -> None:
    """Minimal geometric interlocking-interface mark: two opposing arcs cradling a hotspot dot."""
    stroke = max(2, _s(size * 0.145))
    # Left/binder arc in deep cobalt-teal
    left_box = (_s(x), _s(y + size * 0.08), _s(x + size * 0.80), _s(y + size * 0.88))
    draw.arc(left_box, start=108, end=272, fill=ACCENT, width=stroke)
    # Right/target arc in deep ink, mirroring the complementary interface embrace
    right_box = (_s(x + size * 0.20), _s(y + size * 0.12), _s(x + size), _s(y + size * 0.92))
    draw.arc(right_box, start=288, end=92, fill=INK, width=stroke)
    # Single terracotta hotspot bead at the exact interface center
    cx = x + size * 0.50
    cy = y + size * 0.50
    r = size * 0.14
    draw.ellipse((_s(cx - r), _s(cy - r), _s(cx + r), _s(cy + r)), fill=HOTSPOT)


def _backdrop_geometry(draw: ImageDraw.ImageDraw, cx: float, cy: float, radius: float) -> None:
    """Whisper-thin concentric contact-shell circle behind the sculpture (editorial monograph touch)."""
    # Subtle outer 6 A contact-shell circle
    box = (_s(cx - radius), _s(cy - radius), _s(cx + radius), _s(cy + radius))
    draw.ellipse(box, outline=ARC_FAINT, width=_s(1.2))
    # Short accent tick arc on upper-right rim (quiet precision detail)
    draw.arc(box, start=305, end=338, fill=ACCENT, width=_s(2.0))


def _callout(draw: ImageDraw.ImageDraw, cx: float, bottom_y: float) -> None:
    """Quiet bottom-right scientific monograph caption anchored under the sculpture."""
    font_main = _font(18, 520)
    font_sub = _font(17, 420)
    # Small subtle terracotta anchor dot + short horizontal rule leading into the two-line note
    dot_x = cx - 150
    dot_y = bottom_y + 18
    r = 4.0
    draw.ellipse((_s(dot_x - r), _s(dot_y - r), _s(dot_x + r), _s(dot_y + r)), fill=HOTSPOT)
    draw.line((_s(dot_x + 10), _s(dot_y), _s(dot_x + 28), _s(dot_y)), fill=HAIRLINE, width=_s(1.5))

    tx = dot_x + 38
    draw.text((_s(tx), _s(dot_y + 6)), CALLOUT[0], font=font_main, fill=INK, anchor="ls")
    draw.text((_s(tx), _s(dot_y + 32)), CALLOUT[1], font=font_sub, fill=INK_SOFT, anchor="ls")


def _text(draw: ImageDraw.ImageDraw) -> None:
    left = 84
    _mark(draw, left, 61, 35)
    draw.text((_s(left + 47), _s(90)), WORDMARK, font=_font(33, 640), fill=INK, anchor="ls")

    head = _font(64, 650)
    draw.text((_s(left), _s(284)), HEADLINE[0], font=head, fill=INK, anchor="ls")
    draw.text((_s(left), _s(368)), HEADLINE[1], font=head, fill=ACCENT, anchor="ls")

    support = _font(26, 420)
    for i, line in enumerate(SUPPORT):
        draw.text((_s(left), _s(448 + i * 38)), line, font=support, fill=INK_SOFT, anchor="ls")


def render() -> dict[str, object]:
    """Render the 1280x640 banner to ``OUT_PNG`` and write ``MANIFEST``."""
    canvas = Image.new("RGBA", (WIDTH * SUPERSAMPLE, HEIGHT * SUPERSAMPLE), (*PAPER, 255))
    draw = ImageDraw.Draw(canvas)

    # Right-column sculpture placement & delicate contact-shell ring behind it
    sculp_cx = 965.0
    sculp_cy = 278.0
    _backdrop_geometry(draw, sculp_cx, sculp_cy, radius=216.0)

    # Composite the sculpture cleanly at supersampled resolution
    sculpture = _extract_sculpture_rgba(SCULPTURE_PATH)
    target_h = _s(434)
    scale = target_h / sculpture.height
    target_w = round(sculpture.width * scale)
    sculp_resized = sculpture.resize((target_w, target_h), Image.Resampling.LANCZOS)
    paste_x = round(_s(sculp_cx) - target_w / 2)
    paste_y = round(_s(sculp_cy) - target_h / 2)
    canvas.alpha_composite(sculp_resized, dest=(paste_x, paste_y))

    # Draw left-column typography and quiet scientific callout below the sculpture
    draw = ImageDraw.Draw(canvas)
    _text(draw)
    _callout(draw, cx=sculp_cx, bottom_y=532.0)

    final = canvas.convert("RGB").resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp = OUT_PNG.with_suffix(".png.partial")
    final.save(tmp, format="PNG", optimize=True)
    tmp.replace(OUT_PNG)

    manifest: dict[str, object] = {
        "output": OUT_PNG.relative_to(ROOT).as_posix(),
        "width": WIDTH,
        "height": HEIGHT,
        "bytes": OUT_PNG.stat().st_size,
        "sha256": _sha256(OUT_PNG),
        "copy": {
            "wordmark": WORDMARK,
            "headline": list(HEADLINE),
            "support": list(SUPPORT),
            "callout": list(CALLOUT),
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
