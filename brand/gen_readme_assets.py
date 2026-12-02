#!/usr/bin/env python3
"""Generate dark (Pit wall) and light (Daylight) SVG panels for README.md from brand/tokens.json.

Produces clean, self-contained vector graphics in brand/readme/ with zero external network
requests and space-separated SVG paths compatible with xtask/src/policy.rs checks.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import xml.etree.ElementTree as ET

BRAND_DIR = Path(__file__).resolve().parent
TOKENS_PATH = BRAND_DIR / "tokens.json"
LOGOS_DIR = BRAND_DIR / "logos"
OUT_DIR = BRAND_DIR / "readme"

FONT_DISPLAY = "'Barlow Condensed', 'Arial Narrow', 'Roboto Condensed', sans-serif"
FONT_SANS = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"
FONT_MONO = "'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Consolas, monospace"


def load_palette() -> dict[str, dict[str, str]]:
    data = json.loads(TOKENS_PATH.read_text(encoding="utf-8"))
    palettes: dict[str, dict[str, str]] = {"dark": {}, "light": {}}
    for tok in data["color"]["tokens"]:
        for theme in ("dark", "light"):
            palettes[theme][tok["name"]] = tok["value"][theme]
    return palettes


def extract_lockup_inner(theme: str) -> str:
    """Return the exact outlined mark + wordmark elements from logos/boxon-lockup-horizontal-{theme}.svg."""
    svg_path = LOGOS_DIR / f"boxon-lockup-horizontal-{theme}.svg"
    raw = svg_path.read_text(encoding="utf-8")
    # Strip outer <svg ...><title>...</title> and closing </svg>
    m = re.match(r"^<svg\b[^>]*>(?:<title>.*?</title>)?(.*)</svg>\s*$", raw, re.DOTALL)
    if not m:
        raise ValueError(f"Unexpected lockup SVG structure in {svg_path}")
    return m.group(1)


def _status_pill(
    x: float,
    y: float,
    w: float,
    text: str,
    accent: str,
    p: dict[str, str],
) -> str:
    h = 26
    return (
        f'<g>'
        f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h}" rx="4" '
        f'fill="{p["well"]}" stroke="{accent}" stroke-width="1"/>'
        f'<rect x="{x + 10:.1f}" y="{y + 9:.1f}" width="8" height="8" fill="{accent}"/>'
        f'<text x="{x + 24:.1f}" y="{y + 17:.1f}" fill="{p["ink"]}" '
        f'font-family="{FONT_MONO}" font-size="11" font-weight="700" '
        f'letter-spacing="0.03em">{text}</text>'
        f'</g>'
    )


def render_hero(theme: str, p: dict[str, str], lockup_inner: str) -> str:
    W, H = 880, 140
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Boxon Custom Software Runtime ({theme})">',
        f'<title>Boxon — Custom Software Runtime</title>',
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" fill="{p["panel"]}" stroke="{p["line"]}" stroke-width="1"/>',
        f'<rect x="24" y="0" width="56" height="2" fill="{p["signal"]}"/>',
        f'<g transform="translate(24 22) scale(1.12)">{lockup_inner}</g>',
        f'<text x="24" y="96" fill="{p["ink"]}" font-family="{FONT_DISPLAY}" font-size="15" font-weight="800" letter-spacing="0.06em">CUSTOM SOFTWARE RUNTIME · D3D12.X / RDNA2</text>',
        f'<text x="24" y="116" fill="{p["ink-muted"]}" font-family="{FONT_MONO}" font-size="11.5" font-weight="600">D3D12.X &amp; UMEM · RDNA2/DXIL → VULKAN 1.3 · LINUX PROTON + MESA RADV</text>',
        _status_pill(554, 24, 142, "0 GPUVM FAULTS", p["status-ok"], p),
        _status_pill(706, 24, 150, "VKB_STRICT CLEAN", p["status-ok"], p),
        _status_pill(554, 58, 302, "WARM PSO CACHE (&lt;0.5 S) · RT ON", p["signal"], p),
        f'<text x="856" y="116" text-anchor="end" fill="{p["ink-muted"]}" font-family="{FONT_MONO}" font-size="11" font-weight="600">CLEAN-ROOM RUNTIME · GPL-3.0-OR-LATER</text>',
        '</svg>',
    ]
    return "\n".join(parts) + "\n"


def render_divider(theme: str, p: dict[str, str]) -> str:
    W, H = 880, 6
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="presentation">\n'
        f'<rect x="0" y="2" width="48" height="2" fill="{p["signal"]}"/>\n'
        f'<rect x="48" y="3" width="{W - 48}" height="1" fill="{p["line"]}"/>\n'
        f'</svg>\n'
    )


def render_pitwall(theme: str, p: dict[str, str]) -> str:
    W, H = 880, 412
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-label="Boxon Split Telemetry Pit Wall ({theme})">',
        f'<title>Split Telemetry Pit Wall — Direct Vulkan vs D3D12</title>',
        # Outer Panel
        f'<rect x="0.5" y="0.5" width="{W - 1}" height="{H - 1}" fill="{p["panel"]}" stroke="{p["line"]}" stroke-width="1"/>',
        f'<rect x="20" y="0" width="56" height="2" fill="{p["signal"]}"/>',
        # Panel Header
        f'<text x="20" y="29" fill="{p["ink"]}" font-family="{FONT_DISPLAY}" font-size="18" font-weight="800" letter-spacing="0.04em">SPLIT TELEMETRY PIT WALL</text>',
        f'<text x="860" y="28" text-anchor="end" fill="{p["signal-text"]}" font-family="{FONT_MONO}" font-size="11.5" font-weight="600">DIRECT VULKAN VS D3D12 · RX 6800 · R9 5900X · 2026-12-02</text>',
        f'<line x1="20" y1="42" x2="860" y2="42" stroke="{p["line"]}" stroke-width="1"/>',
    ]

    # 4 Readout Tiles (recessed wells)
    tiles = [
        ("SKINNED BINDLESS (1080P)", "47.1 FPS", p["ink"], "52.4 TAIL · 2.0× D3D12", p["signal-text"]),
        ("COMPUTE + SW BVH (1080P)", "38.0 FPS", p["series-cpu"], "35.8 → 38.6 FPS · RT ON", p["ink-muted"]),
        ("SERIES X 1440P (2/3 UP)", "32.4 FPS", p["ink"], "33.6 PEAK · 10.7 GB VRAM", p["ink-muted"]),
        ("STRICT VALIDATION", "0 FAULTS", p["status-ok"], "0 DROPS · 0.0 S STALLS", p["ink-muted"]),
    ]
    tile_w = 202.5
    tile_gap = 10.0
    for idx, (lbl, val, val_col, sub, sub_col) in enumerate(tiles):
        tx = 20.0 + idx * (tile_w + tile_gap)
        ty = 54.0
        parts.extend([
            f'<rect x="{tx:.1f}" y="{ty:.1f}" width="{tile_w:.1f}" height="82" fill="{p["well"]}" stroke="{p["line"]}" stroke-width="1"/>',
            f'<text x="{tx + 12:.1f}" y="{ty + 21:.1f}" fill="{p["ink-muted"]}" font-family="{FONT_SANS}" font-size="11.5" font-weight="500">{lbl}</text>',
            f'<text x="{tx + 12:.1f}" y="{ty + 52:.1f}" fill="{val_col}" font-family="{FONT_DISPLAY}" font-size="28" font-weight="800" letter-spacing="0.01em">{val}</text>',
            f'<text x="{tx + 12:.1f}" y="{ty + 71:.1f}" fill="{sub_col}" font-family="{FONT_MONO}" font-size="11" font-weight="600">{sub}</text>',
        ])

    # Left Sub-panel: Frame Budget Bar (Compute + BVH Workload 26.3 ms on 0..40 ms scale)
    lx, ly, lw, lh = 20.0, 150.0, 413.0, 212.0
    parts.extend([
        f'<rect x="{lx:.1f}" y="{ly:.1f}" width="{lw:.1f}" height="{lh:.1f}" fill="{p["panel"]}" stroke="{p["line"]}" stroke-width="1"/>',
        f'<text x="{lx + 16:.1f}" y="{ly + 24:.1f}" fill="{p["ink"]}" font-family="{FONT_DISPLAY}" font-size="15" font-weight="800" letter-spacing="0.04em">WORKLOAD FRAME BUDGET (26.3 MS)</text>',
        f'<text x="{lx + lw - 16:.1f}" y="{ly + 23:.1f}" text-anchor="end" fill="{p["signal-text"]}" font-family="{FONT_MONO}" font-size="11" font-weight="600">0–40 MS</text>',
    ])

    bx, by, bw, bh = lx + 16.0, ly + 48.0, lw - 32.0, 28.0
    scale_ms = 40.0
    px_per_ms = bw / scale_ms
    cpu_ms, sync_ms, gpu_net_ms, target_ms = 17.5, 0.4, 8.4, 33.3
    w_cpu = cpu_ms * px_per_ms
    w_sync = max(3.0, sync_ms * px_per_ms)
    w_gpu = gpu_net_ms * px_per_ms
    x_tgt = bx + target_ms * px_per_ms

    parts.extend([
        # Scale axis labels above bar
        f'<text x="{bx:.1f}" y="{by - 6:.1f}" fill="{p["ink-muted"]}" font-family="{FONT_MONO}" font-size="10" font-weight="600">0</text>',
        f'<text x="{bx + 20 * px_per_ms:.1f}" y="{by - 6:.1f}" text-anchor="middle" fill="{p["ink-muted"]}" font-family="{FONT_MONO}" font-size="10" font-weight="600">20 ms</text>',
        f'<text x="{x_tgt:.1f}" y="{by - 6:.1f}" text-anchor="middle" fill="{p["signal-text"]}" font-family="{FONT_MONO}" font-size="10" font-weight="700">33.3 TARGET</text>',
        # Budget track well
        f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{p["well"]}" stroke="{p["line"]}" stroke-width="1"/>',
        f'<rect x="{bx + 1:.1f}" y="{by + 1:.1f}" width="{w_cpu:.1f}" height="{bh - 2:.1f}" fill="{p["series-cpu"]}"/>',
        f'<rect x="{bx + 1 + w_cpu:.1f}" y="{by + 1:.1f}" width="{w_sync:.1f}" height="{bh - 2:.1f}" fill="{p["series-sync"]}"/>',
        f'<rect x="{bx + 1 + w_cpu + w_sync:.1f}" y="{by + 1:.1f}" width="{w_gpu:.1f}" height="{bh - 2:.1f}" fill="{p["series-gpu"]}"/>',
        # Amber 30 FPS target line
        f'<rect x="{x_tgt - 1:.1f}" y="{by - 2:.1f}" width="2" height="{bh + 4:.1f}" fill="{p["signal"]}"/>',
    ])

    # Budget 2x2 legend
    legend_items = [
        (bx, ly + 106, p["series-cpu"], "CPU PREP", "17.5 ms"),
        (bx + 194, ly + 106, p["series-sync"], "SYNC / COPY", "0.4 ms"),
        (bx, ly + 152, p["series-gpu"], "GPU (RADV)", "24.0 ms (8.4 net)"),
        (bx + 194, ly + 152, p["signal"], "30 FPS TARGET", "33.3 ms (+7.0 head)"),
    ]
    for kx, ky, kcol, klbl, kval in legend_items:
        swatch = (
            f'<rect x="{kx:.1f}" y="{ky - 2:.1f}" width="3" height="12" fill="{kcol}"/>'
            if klbl == "30 FPS TARGET"
            else f'<rect x="{kx:.1f}" y="{ky:.1f}" width="9" height="9" fill="{kcol}"/>'
        )
        parts.extend([
            swatch,
            f'<text x="{kx + 15:.1f}" y="{ky + 8:.1f}" fill="{p["ink-muted"]}" font-family="{FONT_MONO}" font-size="11" font-weight="600">{klbl}</text>',
            f'<text x="{kx + 15:.1f}" y="{ky + 27:.1f}" fill="{p["ink"]}" font-family="{FONT_MONO}" font-size="14.5" font-weight="700">{kval}</text>',
        ])

    # Right Sub-panel: Scenario FPS Range Bands (0..65 FPS shared scale)
    rx, ry, rw, rh = 447.0, 150.0, 413.0, 212.0
    parts.extend([
        f'<rect x="{rx:.1f}" y="{ry:.1f}" width="{rw:.1f}" height="{rh:.1f}" fill="{p["panel"]}" stroke="{p["line"]}" stroke-width="1"/>',
        f'<text x="{rx + 16:.1f}" y="{ry + 24:.1f}" fill="{p["ink"]}" font-family="{FONT_DISPLAY}" font-size="16" font-weight="800" letter-spacing="0.04em">SCENARIO FPS RANGE</text>',
        f'<text x="{rx + rw - 16:.1f}" y="{ry + 23:.1f}" text-anchor="end" fill="{p["ink-muted"]}" font-family="{FONT_MONO}" font-size="11" font-weight="600">LOW → PEAK (0–65 FPS)</text>',
    ])

    track_x = rx + 104.0
    track_w = 198.0
    px_per_fps = track_w / 65.0
    target30_x = track_x + 30.0 * px_per_fps
    tick60_x = track_x + 60.0 * px_per_fps

    bands = [
        ("BINDLESS", "&gt;4K draws 1080p", 47.1, 60.0, "47.1 → 60.0"),
        ("SW BVH RT", "Compute 1080p", 35.8, 38.6, "35.8 → 38.6"),
        ("STREAMING", "Shader-switch", 31.8, 36.7, "31.8 → 36.7"),
        ("SERIES X", "1440p 2/3", 31.6, 33.6, "31.6 → 33.6"),
    ]
    for i, (bname, bkind, low_f, peak_f, rng_txt) in enumerate(bands):
        row_y = ry + 48.0 + i * 36.0
        x_low = track_x + low_f * px_per_fps
        x_peak = track_x + peak_f * px_per_fps
        parts.extend([
            f'<text x="{rx + 16:.1f}" y="{row_y + 9:.1f}" fill="{p["ink"]}" font-family="{FONT_MONO}" font-size="12" font-weight="700">{bname}</text>',
            f'<text x="{rx + 16:.1f}" y="{row_y + 22:.1f}" fill="{p["ink-muted"]}" font-family="{FONT_SANS}" font-size="10.5" font-weight="500">{bkind}</text>',
            f'<rect x="{track_x:.1f}" y="{row_y:.1f}" width="{track_w:.1f}" height="20" fill="{p["well"]}" stroke="{p["line"]}" stroke-width="1"/>',
            f'<rect x="{tick60_x:.1f}" y="{row_y + 1:.1f}" width="1" height="18" fill="{p["line"]}"/>',
            f'<rect x="{target30_x - 1:.1f}" y="{row_y:.1f}" width="2" height="20" fill="{p["signal"]}"/>',
            f'<rect x="{x_low:.1f}" y="{row_y + 7:.1f}" width="{max(4.0, x_peak - x_low):.1f}" height="6" rx="3" fill="{p["series-cpu"]}" opacity="0.55"/>',
            f'<circle cx="{x_low:.1f}" cy="{row_y + 10:.1f}" r="4.5" fill="{p["panel"]}" stroke="{p["ink"]}" stroke-width="2"/>',
            f'<circle cx="{x_peak:.1f}" cy="{row_y + 10:.1f}" r="5" fill="{p["series-cpu"]}"/>',
            f'<text x="{rx + rw - 14:.1f}" y="{row_y + 14:.1f}" text-anchor="end" fill="{p["ink"]}" font-family="{FONT_MONO}" font-size="12" font-weight="700">{rng_txt}</text>',
        ])

    scale_y = ry + 198.0
    parts.extend([
        f'<text x="{track_x:.1f}" y="{scale_y:.1f}" fill="{p["ink-muted"]}" font-family="{FONT_MONO}" font-size="10" font-weight="600">0</text>',
        f'<text x="{target30_x:.1f}" y="{scale_y:.1f}" text-anchor="middle" fill="{p["signal-text"]}" font-family="{FONT_MONO}" font-size="10" font-weight="700">30 TARGET</text>',
        f'<text x="{tick60_x:.1f}" y="{scale_y:.1f}" text-anchor="middle" fill="{p["ink-muted"]}" font-family="{FONT_MONO}" font-size="10" font-weight="600">60</text>',
        # Footer
        f'<line x1="20" y1="376" x2="860" y2="376" stroke="{p["line"]}" stroke-width="1"/>',
        f'<text x="20" y="396" fill="{p["ink-muted"]}" font-family="{FONT_SANS}" font-size="11.5" font-weight="500">Hollow dot = Settled Low / Med · Solid dot = Peak · Amber line = 30 FPS (33.3 ms) target</text>',
        f'<text x="860" y="396" text-anchor="end" fill="{p["ink-muted"]}" font-family="{FONT_MONO}" font-size="11" font-weight="600">ZERO-COPY UMEM · &lt;0.5 S WARM PSO CACHE · 0.0 S STALLS</text>',
        '</svg>',
    ])
    return "\n".join(parts) + "\n"


def main() -> int:
    palettes = load_palette()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for theme in ("dark", "light"):
        p = palettes[theme]
        lockup = extract_lockup_inner(theme)
        files = {
            f"hero-{theme}.svg": render_hero(theme, p, lockup),
            f"pitwall-{theme}.svg": render_pitwall(theme, p),
            f"divider-{theme}.svg": render_divider(theme, p),
        }
        for name, content in files.items():
            out_path = OUT_DIR / name
            out_path.write_text(content, encoding="utf-8")
            ET.fromstring(content)
            written.append(out_path)
    print(f"Generated {len(written)} README SVGs in {OUT_DIR}:")
    for path in written:
        print(f"  {path.name} ({path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
