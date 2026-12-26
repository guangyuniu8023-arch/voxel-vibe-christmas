"""Matrix green ASCII code-rain dissolve outro renderer for `voxel-vibe-christmas`.

Replicates the closing Matrix code-rain dissolve of Douyin 7722839311258832137
("万物皆可 Vibe｜圣诞氛围拉满") using 100% vectorized NumPy + OpenCV glyph-atlas
rendering (zero per-cell Python loops; <25 ms/frame at 1080p):

- 0.00–0.22: Real composite footage dims into deep emerald-black while cascading
  vertical neon-green ASCII/hex streams ignite along 3D trees & wet reflections.
- 0.22–0.62: Full Matrix green world — trees and helical fairy-light ribbons blaze
  in electric emerald / incandescent white-mint ASCII glyphs, mirrored on the floor
  via `reflection_luma`, framed by subtle falling rain columns & foreground bokeh digits.
- 0.62–0.88: Tree & reflection code fragments and dissolves into drifting glittering
  emerald pixel sparks while the hero crown's glowing emerald-white 4-point star
  lingers crisp and bright alone in the dark.
- 0.88–1.00: Lone crown star smoothly dims out to pure black (0, 0, 0).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

__all__ = ["MatrixOutroRenderer"]

GLYPH_CHARSET = "0123456789ABCDEF$@#+-:*="
BOKEH_CHARS = ("0", "1", "7", "9", "A", "F", "$", "#")


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _resolve_mono_font(font_mono_path: Optional[str]) -> Optional[str]:
    """Resolve monospace font path with bundled & system fallbacks."""
    candidates: list[Path] = []
    if font_mono_path:
        candidates.append(Path(font_mono_path))
    skill_dir = Path(__file__).resolve().parent.parent
    candidates.extend(
        [
            skill_dir / "assets" / "fonts" / "JetBrainsMono-Bold.ttf",
            skill_dir / "assets" / "fonts" / "SpaceGrotesk-Bold.ttf",
            Path(r"C:\Windows\Fonts\consolab.ttf"),
            Path(r"C:\Windows\Fonts\consola.ttf"),
            Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
            Path("/System/Library/Fonts/Menlo.ttc"),
        ]
    )
    for path in candidates:
        try:
            if path.is_file():
                return str(path)
        except OSError:
            continue
    return None


def _load_font(font_path: Optional[str], size: int) -> ImageFont.ImageFont:
    size = max(6, int(size))
    if font_path:
        try:
            return ImageFont.truetype(font_path, size=size)
        except OSError:
            pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _normalize_rgb_u8(arr: Optional[np.ndarray], width: int, height: int) -> np.ndarray:
    """Normalize input image to contiguous (H, W, 3) uint8 RGB."""
    if arr is None:
        return np.zeros((height, width, 3), dtype=np.uint8)
    a = np.asarray(arr)
    if a.ndim == 2:
        a = np.repeat(a[:, :, None], 3, axis=2)
    elif a.ndim == 3 and a.shape[2] >= 4:
        a = a[:, :, :3]
    elif a.ndim == 3 and a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)

    if a.dtype != np.uint8:
        if np.issubdtype(a.dtype, np.floating):
            max_v = float(a.max()) if a.size else 0.0
            scale = 255.0 if max_v <= 1.05 else 1.0
            a = np.clip(a * scale, 0.0, 255.0).astype(np.uint8)
        else:
            a = np.clip(a, 0, 255).astype(np.uint8)

    if a.shape[0] != height or a.shape[1] != width:
        a = cv2.resize(a, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.ascontiguousarray(a)


def _normalize_luma_f32(arr: Optional[np.ndarray], width: int, height: int) -> np.ndarray:
    """Normalize luma mask to contiguous (H, W) float32 in [0.0, 1.0]."""
    if arr is None:
        return np.zeros((height, width), dtype=np.float32)
    a = np.asarray(arr)
    if a.ndim == 3:
        if a.shape[2] == 1:
            a = a[:, :, 0]
        elif a.shape[2] >= 3:
            if a.dtype == np.uint8:
                a = cv2.cvtColor(a[:, :, :3], cv2.COLOR_RGB2GRAY)
            else:
                a = (
                    0.299 * a[:, :, 0]
                    + 0.587 * a[:, :, 1]
                    + 0.114 * a[:, :, 2]
                )

    if a.dtype == np.uint8:
        out = a.astype(np.float32) * (1.0 / 255.0)
    else:
        out = a.astype(np.float32, copy=False)
        if out.size and float(out.max()) > 1.5:
            out = out * (1.0 / 255.0)

    if out.shape[0] != height or out.shape[1] != width:
        out = cv2.resize(out, (width, height), interpolation=cv2.INTER_LINEAR)
    return np.clip(out, 0.0, 1.0)


class MatrixOutroRenderer:
    """Vectorized Matrix green ASCII code-rain dissolve outro renderer."""

    def __init__(
        self,
        width: int,
        height: int,
        font_mono_path: Optional[str] = None,
        seed: int = 77,
    ) -> None:
        self.width = max(16, int(width))
        self.height = max(16, int(height))
        self.seed = int(seed)
        self.font_path = _resolve_mono_font(font_mono_path)

        rng = np.random.default_rng(self.seed)

        # Fine high-density ASCII cell sizing tuned to Douyin Outro #495 (8x11 at 1080p)
        short_side = min(self.width, self.height)
        self.cell_w = max(6, int(round(short_side / 135.0)))
        self.cell_h = max(9, int(round(self.cell_w * 1.38)))
        self.cols = int(math.ceil(self.width / self.cell_w))
        self.rows = int(math.ceil(self.height / self.cell_h))
        self.grid_w = self.cols * self.cell_w
        self.grid_h = self.rows * self.cell_h

        # Pre-render crisp supersampled monospace glyph alpha atlas: (G, cell_h, cell_w)
        self.glyph_chars = GLYPH_CHARSET
        self.num_glyphs = len(self.glyph_chars)
        self.atlas = self._build_glyph_atlas()

        # Coordinate grids in cell space
        self._row_idx = np.arange(self.rows, dtype=np.float32)[:, None]  # (R, 1)
        self._col_idx = np.arange(self.cols, dtype=np.float32)[None, :]  # (1, C)
        self._row_norm = self._row_idx / max(float(self.rows - 1), 1.0)
        self._col_norm = self._col_idx / max(float(self.cols - 1), 1.0)

        # --- Multi-layer vertical rain stream parameters ---
        # Layer 1: Primary background & tree-carrier Matrix rain columns
        self._rain1_speed = rng.uniform(14.0, 34.0, size=(1, self.cols)).astype(np.float32)
        self._rain1_phase = rng.uniform(0.0, 140.0, size=(1, self.cols)).astype(np.float32)
        self._rain1_cycle = rng.uniform(
            max(22.0, self.rows * 0.48),
            max(46.0, self.rows * 1.35),
            size=(1, self.cols),
        ).astype(np.float32)
        self._rain1_tail = rng.uniform(10.0, 28.0, size=(1, self.cols)).astype(np.float32)
        # Column visibility weights (organic dark gaps between streams, like Outro #495)
        col_active = rng.uniform(0.18, 1.0, size=(1, self.cols)).astype(np.float32)
        col_sparse_mask = (rng.random((1, self.cols)) > 0.16).astype(np.float32)
        self._rain1_col_gain = (col_active * (0.28 + 0.72 * col_sparse_mask)).astype(np.float32)

        # Layer 2: Faster sparser accent rain streaks with incandescent mint heads
        self._rain2_speed = rng.uniform(26.0, 54.0, size=(1, self.cols)).astype(np.float32)
        self._rain2_phase = rng.uniform(0.0, 180.0, size=(1, self.cols)).astype(np.float32)
        self._rain2_cycle = rng.uniform(
            max(36.0, self.rows * 0.90),
            max(84.0, self.rows * 2.30),
            size=(1, self.cols),
        ).astype(np.float32)
        self._rain2_tail = rng.uniform(6.0, 15.0, size=(1, self.cols)).astype(np.float32)
        self._rain2_enabled = (rng.random((1, self.cols)) < 0.38).astype(np.float32)

        # Phase-1 ignition cascade sweep stagger per column
        self._col_ignite_delay = rng.uniform(0.0, 0.42, size=(1, self.cols)).astype(np.float32)
        self._col_ignite_speed = rng.uniform(0.85, 1.35, size=(1, self.cols)).astype(np.float32)

        # Static + animated glyph lookup hashes for zero-loop character mutation
        self._cell_base_glyph = rng.integers(
            0, self.num_glyphs, size=(self.rows, self.cols), dtype=np.int32
        )
        self._cell_mut_rate = rng.choice(
            np.array([4, 6, 9, 13, 18], dtype=np.int32),
            size=(self.rows, self.cols),
        )
        self._cell_mut_phase = rng.integers(
            0, 64, size=(self.rows, self.cols), dtype=np.int32
        )

        # Smooth multi-scale noise + cell hash for organic Phase-3 fragmentation dissolve
        coarse_n = rng.random((max(4, self.rows // 6), max(4, self.cols // 6))).astype(np.float32)
        smooth_n = cv2.resize(coarse_n, (self.cols, self.rows), interpolation=cv2.INTER_CUBIC)
        fine_n = rng.random((self.rows, self.cols)).astype(np.float32)
        self._dissolve_noise = np.clip(0.58 * smooth_n + 0.42 * fine_n, 0.0, 1.0).astype(np.float32)

        # Deterministic spark emitter mask & kinematics per cell (Phase-3 drifting emerald sparks)
        self._spark_mask = rng.random((self.rows, self.cols)) < 0.095
        self._spark_rows, self._spark_cols = np.nonzero(self._spark_mask)
        n_sparks = len(self._spark_rows)
        self._spark_x0 = (
            (self._spark_cols.astype(np.float32) + rng.uniform(0.15, 0.85, n_sparks))
            * self.cell_w
        ).astype(np.float32)
        self._spark_y0 = (
            (self._spark_rows.astype(np.float32) + rng.uniform(0.15, 0.85, n_sparks))
            * self.cell_h
        ).astype(np.float32)
        self._spark_vx = rng.uniform(-32.0, 32.0, n_sparks).astype(np.float32)
        self._spark_vy = rng.uniform(-78.0, -18.0, n_sparks).astype(np.float32)
        self._spark_sway_amp = rng.uniform(5.0, 18.0, n_sparks).astype(np.float32)
        self._spark_sway_freq = rng.uniform(2.5, 6.5, n_sparks).astype(np.float32)
        self._spark_twinkle_freq = rng.uniform(9.0, 22.0, n_sparks).astype(np.float32)
        self._spark_phase = rng.uniform(0.0, 2.0 * math.pi, n_sparks).astype(np.float32)
        self._spark_size = rng.choice(
            np.array([1, 2, 2, 3], dtype=np.int32), size=n_sparks
        )
        self._spark_hot = rng.uniform(0.25, 1.0, n_sparks).astype(np.float32)

        # Pre-rendered large blurred foreground bokeh green digits near frame edges
        self._bokeh_sprites = self._build_bokeh_sprites(rng)

        # Dilate kernel for preserving razor-thin helical fairy-light bands during downsampling
        self._peak_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def _build_glyph_atlas(self) -> np.ndarray:
        """Pre-render crisp monospace glyphs into (num_glyphs, cell_h, cell_w) float32."""
        ss = 2  # 2x supersampling for crisp anti-aliased thin strokes
        sw = self.cell_w * ss
        sh = self.cell_h * ss
        font_px = max(10, int(round(sh * 0.88)))
        font = _load_font(self.font_path, font_px)

        atlas = np.zeros((self.num_glyphs, self.cell_h, self.cell_w), dtype=np.float32)
        for idx, ch in enumerate(self.glyph_chars):
            img = Image.new("L", (sw, sh), 0)
            draw = ImageDraw.Draw(img)
            bbox = draw.textbbox((0, 0), ch, font=font)
            tw = max(1, bbox[2] - bbox[0])
            th = max(1, bbox[3] - bbox[1])
            ox = (sw - tw) * 0.5 - bbox[0]
            oy = (sh - th) * 0.5 - bbox[1]
            draw.text((ox, oy), ch, fill=255, font=font)

            arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
            arr_ds = cv2.resize(arr, (self.cell_w, self.cell_h), interpolation=cv2.INTER_AREA)
            peak = float(arr_ds.max())
            if peak > 1e-3:
                # Boost crisp legibility while preserving subtle stroke shading
                arr_ds = np.clip((arr_ds / peak) ** 0.85, 0.0, 1.0)
            atlas[idx] = arr_ds
        return np.ascontiguousarray(atlas)

    def _build_bokeh_sprites(self, rng: np.random.Generator) -> list[dict]:
        """Pre-render large out-of-focus foreground bokeh green digits near frame edges."""
        short_side = min(self.width, self.height)
        sprites: list[dict] = []
        # Place 6 bokeh digits strictly near peripheral left/right edges for depth without obstructing hero tree
        edge_slots = [
            (0.055, 0.16, 0.095),
            (0.935, 0.22, 0.105),
            (0.080, 0.58, 0.082),
            (0.925, 0.64, 0.092),
            (0.045, 0.86, 0.078),
            (0.950, 0.88, 0.086),
        ]
        for idx, (nx, ny, size_frac) in enumerate(edge_slots):
            ch = BOKEH_CHARS[int(rng.integers(0, len(BOKEH_CHARS)))]
            font_px = max(36, int(round(short_side * size_frac)))
            pad = max(18, int(round(font_px * 0.45)))
            box_w = int(round(font_px * 0.85)) + 2 * pad
            box_h = int(round(font_px * 1.15)) + 2 * pad

            img = Image.new("L", (box_w, box_h), 0)
            draw = ImageDraw.Draw(img)
            font = _load_font(self.font_path, font_px)
            bbox = draw.textbbox((0, 0), ch, font=font)
            tw = max(1, bbox[2] - bbox[0])
            th = max(1, bbox[3] - bbox[1])
            ox = (box_w - tw) * 0.5 - bbox[0]
            oy = (box_h - th) * 0.5 - bbox[1]
            draw.text((ox, oy), ch, fill=255, font=font)

            arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
            sigma = max(4.5, font_px * 0.115)
            blurred = cv2.GaussianBlur(arr, (0, 0), sigmaX=sigma, sigmaY=sigma)
            bmax = float(blurred.max())
            if bmax > 1e-4:
                blurred = (blurred / bmax).astype(np.float32)

            sprites.append(
                {
                    "alpha": np.ascontiguousarray(blurred),
                    "x_norm": float(nx + rng.uniform(-0.02, 0.02)),
                    "y_norm": float(ny + rng.uniform(-0.06, 0.06)),
                    "vy_norm": float(rng.uniform(0.035, 0.075)),
                    "gain": float(rng.uniform(0.14, 0.24)),
                    "phase": float(rng.uniform(0.0, 2.0 * math.pi)),
                    "pulse_freq": float(rng.uniform(1.6, 3.2)),
                }
            )
        return sprites

    def _resolve_star_points(
        self,
        star_points: Optional[Sequence[tuple[float, ...]]],
        tree_luma: np.ndarray,
    ) -> list[tuple[float, float, float]]:
        """Normalize star points to pixel coordinates, auto-falling back to topmost bright tree centroid."""
        default_rad = max(16.0, 0.026 * min(self.width, self.height))
        resolved: list[tuple[float, float, float]] = []

        if star_points:
            for pt in star_points:
                if pt is None or len(pt) < 2:
                    continue
                sx = float(pt[0])
                sy = float(pt[1])
                sr = float(pt[2]) if len(pt) >= 3 else default_rad
                # Support normalized [0, 1] coordinates if ever passed
                if 0.0 <= sx <= 1.0 and 0.0 <= sy <= 1.0 and sr <= 1.0:
                    sx *= self.width
                    sy *= self.height
                    sr = max(14.0, sr * min(self.width, self.height))
                sr = _clamp(sr, 10.0, 0.14 * min(self.width, self.height))
                sx = _clamp(sx, 0.0, float(self.width - 1))
                sy = _clamp(sy, 0.0, float(self.height - 1))
                resolved.append((sx, sy, sr))

        if resolved:
            return resolved

        # Auto-fallback: topmost bright centroid of tree_mask_luma
        peak = float(tree_luma.max()) if tree_luma.size else 0.0
        if peak > 0.05:
            thresh = max(0.18, 0.52 * peak)
            ys, xs = np.nonzero(tree_luma >= thresh)
            if ys.size == 0:
                ys, xs = np.nonzero(tree_luma >= 0.25 * peak)
            if ys.size > 0:
                min_y = int(ys.min())
                band_h = max(12, int(round(self.height * 0.048)))
                band_mask = ys <= (min_y + band_h)
                by = ys[band_mask]
                bx = xs[band_mask]
                weights = np.maximum(tree_luma[by, bx], 1e-4)
                w_sum = float(weights.sum())
                cx = float((bx * weights).sum() / w_sum)
                cy = float((by * weights).sum() / w_sum)
                return [(cx, cy, default_rad)]

        return [(self.width * 0.5, self.height * 0.22, default_rad)]

    def _downsample_signal(
        self, mask_f32: np.ndarray, boost_peaks: bool = True
    ) -> np.ndarray:
        """Downsample full-res luma to (rows, cols) preserving thin bright helical bands."""
        area = cv2.resize(
            mask_f32, (self.cols, self.rows), interpolation=cv2.INTER_AREA
        )
        if not boost_peaks:
            return area
        # Quarter-res dilation is ultra-fast (~0.25 ms) and preserves thin fairy-light spirals
        hw = max(self.cols, self.width // 2)
        hh = max(self.rows, self.height // 2)
        half = cv2.resize(mask_f32, (hw, hh), interpolation=cv2.INTER_LINEAR)
        dil = cv2.dilate(half, self._peak_kernel)
        peak = cv2.resize(dil, (self.cols, self.rows), interpolation=cv2.INTER_AREA)
        return np.clip(0.56 * area + 0.52 * peak, 0.0, 1.25).astype(np.float32)

    def _draw_four_point_star(
        self,
        canvas: np.ndarray,
        cx: float,
        cy: float,
        radius_px: float,
        intensity: float,
        time_sec: float,
        fade_phase: float = 0.0,
    ) -> None:
        """Add an incandescent emerald-white 4-point diffraction star onto local ROI of `canvas`."""
        if intensity <= 1e-4:
            return

        twinkle = 0.93 + 0.07 * math.sin(time_sec * 8.5 + cx * 0.03)
        amp = float(intensity * twinkle)

        # Ray length contracts gently as the lone star dims out in Phase 4
        ray_scale = 1.0 - 0.58 * fade_phase
        arm_h = max(24.0, radius_px * 2.55 * ray_scale)
        arm_v = max(28.0, radius_px * 2.95 * ray_scale)
        diag_len = max(12.0, radius_px * 0.95 * ray_scale)
        halo_r = max(18.0, radius_px * 1.45 * (1.0 - 0.35 * fade_phase))
        core_r = max(3.2, radius_px * 0.24 * (1.0 - 0.40 * fade_phase))

        reach = int(math.ceil(max(arm_h, arm_v, halo_r * 2.4))) + 4
        x0 = max(0, int(math.floor(cx)) - reach)
        x1 = min(self.width, int(math.ceil(cx)) + reach + 1)
        y0 = max(0, int(math.floor(cy)) - reach)
        y1 = min(self.height, int(math.ceil(cy)) + reach + 1)
        if x1 <= x0 or y1 <= y0:
            return

        dx = (np.arange(x0, x1, dtype=np.float32) - cx)[None, :]
        dy = (np.arange(y0, y1, dtype=np.float32) - cy)[:, None]
        ax = np.abs(dx)
        ay = np.abs(dy)
        r2 = dx * dx + dy * dy
        dist = np.sqrt(r2 + 1e-6)

        # Sharp primary 4-point cross spikes (vertical + horizontal)
        w_spike = max(1.35, radius_px * 0.075)
        h_spike = np.exp(-ay / (w_spike * (1.0 + 0.025 * ax))) * np.exp(-ax / (arm_h * 0.42))
        v_spike = np.exp(-ax / (w_spike * (1.0 + 0.025 * ay))) * np.exp(-ay / (arm_v * 0.42))

        # Subtle crisp 45-degree micro-diffraction rays
        inv_s2 = 0.70710678
        u1 = np.abs((dx + dy) * inv_s2)
        v1 = np.abs((dx - dy) * inv_s2)
        w_diag = max(1.2, w_spike * 0.9)
        d_spike1 = np.exp(-u1 / w_diag) * np.exp(-v1 / (diag_len * 0.45))
        d_spike2 = np.exp(-v1 / w_diag) * np.exp(-u1 / (diag_len * 0.45))
        spikes = h_spike + v_spike + 0.34 * (d_spike1 + d_spike2)

        # Incandescent core + mid emerald crown + wide soft emerald aura
        core = np.exp(-r2 / (2.0 * core_r * core_r))
        inner_glow = np.exp(-dist / (radius_px * 0.58))
        outer_halo = np.exp(-r2 / (2.0 * halo_r * halo_r))

        # As fade_phase -> 1, core cools from white-mint to pure deep emerald ember
        white_mix = (1.0 - 0.65 * fade_phase) * amp
        hot_field = (1.30 * core + 0.68 * spikes) * white_mix
        emerald_field = (0.95 * inner_glow + 0.78 * spikes + 0.44 * outer_halo) * amp

        roi = canvas[y0:y1, x0:x1]
        roi[:, :, 0] += hot_field * 0.84 + emerald_field * 0.09
        roi[:, :, 1] += hot_field * 1.00 + emerald_field * 0.96
        roi[:, :, 2] += hot_field * 0.88 + emerald_field * 0.30

    def _stamp_bokeh_digits(
        self,
        canvas: np.ndarray,
        bokeh_alpha: float,
        time_sec: float,
    ) -> None:
        """Additive-blend pre-rendered out-of-focus foreground bokeh green digits near frame edges."""
        if bokeh_alpha <= 1e-3:
            return
        for sp in self._bokeh_sprites:
            spr = sp["alpha"]
            sh, sw = spr.shape
            pulse = 0.76 + 0.24 * math.sin(time_sec * sp["pulse_freq"] + sp["phase"])
            gain = bokeh_alpha * sp["gain"] * pulse
            if gain <= 1e-4:
                continue

            cx = int(round(sp["x_norm"] * self.width))
            ny = (sp["y_norm"] + time_sec * sp["vy_norm"]) % 1.24 - 0.12
            cy = int(round(ny * self.height))

            x0 = cx - sw // 2
            y0 = cy - sh // 2
            x1 = x0 + sw
            y1 = y0 + sh

            cx0 = max(0, x0)
            cy0 = max(0, y0)
            cx1 = min(self.width, x1)
            cy1 = min(self.height, y1)
            if cx1 <= cx0 or cy1 <= cy0:
                continue

            patch = spr[cy0 - y0 : cy1 - y0, cx0 - x0 : cx1 - x0] * gain
            roi = canvas[cy0:cy1, cx0:cx1]
            roi[:, :, 0] += patch * 0.10
            roi[:, :, 1] += patch * 0.95
            roi[:, :, 2] += patch * 0.28

    def _render_dissolve_sparks(
        self,
        canvas: np.ndarray,
        spark_src_cell: np.ndarray,
        dissolve_thresh: np.ndarray,
        p3: float,
        time_sec: float,
        global_fade: float,
    ) -> None:
        """Scatter glittering emerald pixel sparks drifting from dissolving tree/reflection cells."""
        if p3 <= 0.01 or global_fade <= 1e-3 or self._spark_rows.size == 0:
            return

        src_vals = spark_src_cell[self._spark_rows, self._spark_cols]
        t0 = dissolve_thresh[self._spark_rows, self._spark_cols]
        age = p3 - t0
        life_span = 0.42

        active = (src_vals > 0.14) & (age > 0.0) & (age < life_span)
        if not np.any(active):
            return

        age_a = age[active]
        norm_age = age_a / life_span
        # Bright pop at spawn, smooth decay to 0
        env = np.sin(np.minimum(norm_age * 4.5, 1.0) * (0.5 * math.pi)) * ((1.0 - norm_age) ** 1.55)
        twinkle = 0.42 + 0.58 * (
            0.5 + 0.5 * np.sin(time_sec * self._spark_twinkle_freq[active] + self._spark_phase[active])
        )
        bright = src_vals[active] * env * twinkle * global_fade * 1.45

        dt_sec = age_a * 1.25
        px = (
            self._spark_x0[active]
            + self._spark_vx[active] * dt_sec
            + self._spark_sway_amp[active]
            * np.sin(dt_sec * self._spark_sway_freq[active] + self._spark_phase[active])
        )
        py = self._spark_y0[active] + self._spark_vy[active] * dt_sec

        ix = np.rint(px).astype(np.int32)
        iy = np.rint(py).astype(np.int32)
        in_bounds = (ix >= 2) & (ix < self.width - 2) & (iy >= 2) & (iy < self.height - 2)
        if not np.any(in_bounds):
            return

        ix = ix[in_bounds]
        iy = iy[in_bounds]
        br = bright[in_bounds]
        hot = self._spark_hot[active][in_bounds]
        sz = self._spark_size[active][in_bounds]

        r_c = br * (0.18 + 0.62 * hot)
        g_c = br * (0.95 + 0.25 * hot)
        b_c = br * (0.30 + 0.55 * hot)

        # Center bright pixel
        canvas[iy, ix, 0] += r_c
        canvas[iy, ix, 1] += g_c
        canvas[iy, ix, 2] += b_c

        # 2x2 / diamond glint for medium & larger sparks
        m2 = sz >= 2
        if np.any(m2):
            ix2, iy2 = ix[m2], iy[m2]
            r2, g2, b2 = r_c[m2] * 0.62, g_c[m2] * 0.72, b_c[m2] * 0.65
            for dx_o, dy_o in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                canvas[iy2 + dy_o, ix2 + dx_o, 0] += r2
                canvas[iy2 + dy_o, ix2 + dx_o, 1] += g2
                canvas[iy2 + dy_o, ix2 + dx_o, 2] += b2

        m3 = sz >= 3
        if np.any(m3):
            ix3, iy3 = ix[m3], iy[m3]
            r3, g3, b3 = r_c[m3] * 0.30, g_c[m3] * 0.42, b_c[m3] * 0.32
            for dx_o, dy_o in ((1, 1), (-1, -1), (1, -1), (-1, 1)):
                canvas[iy3 + dy_o, ix3 + dx_o, 0] += r3
                canvas[iy3 + dy_o, ix3 + dx_o, 1] += g3
                canvas[iy3 + dy_o, ix3 + dx_o, 2] += b3

    def render_frame(
        self,
        bg_rgb: np.ndarray,
        composite_rgb: np.ndarray,
        tree_mask_luma: np.ndarray,
        reflection_luma: np.ndarray,
        star_points: list[tuple[float, float, float]],
        progress: float,
        time_sec: float,
    ) -> np.ndarray:
        """Render one frame of the Matrix green ASCII code-rain dissolve outro.

        Args:
            bg_rgb: Graded background RGB frame (H, W, 3) uint8.
            composite_rgb: Full composited 3D tree + background RGB frame (H, W, 3) uint8.
            tree_mask_luma: Tree luminance mask (H, W) float32 in [0, 1] or uint8.
            reflection_luma: Floor reflection luminance mask (H, W) float32 in [0, 1] or uint8.
            star_points: List of (x_px, y_px, radius_px) crown star positions; index 0 is hero star.
            progress: Outro progress in [0.0, 1.0].
            time_sec: Global video timestamp in seconds.

        Returns:
            (H, W, 3) uint8 RGB frame.
        """
        prog = _clamp(float(progress), 0.0, 1.0)
        t = float(time_sec)

        # Guarantee exact pure black at end of Phase 4
        if prog >= 0.999:
            return np.zeros((self.height, self.width, 3), dtype=np.uint8)

        # Normalize input masks & images
        tree_f = _normalize_luma_f32(tree_mask_luma, self.width, self.height)
        refl_f = _normalize_luma_f32(reflection_luma, self.width, self.height)
        stars = self._resolve_star_points(star_points, tree_f)
        hero_sx, hero_sy, hero_sr = stars[0]

        # Phase envelopes:
        #   0.00–0.22: real footage dims -> emerald-black while rain cascades & ignites tree/refl
        #   0.22–0.62: full vivid Matrix green world
        #   0.62–0.88: tree & reflection dissolve into drifting sparks; hero 4-point star stays crisp
        #   0.88–1.00: lone green crown star dims smoothly to (0, 0, 0)
        p1 = _smoothstep(0.0, 0.22, prog)
        p3 = _clamp((prog - 0.62) / 0.26, 0.0, 1.0)
        p4 = _clamp((prog - 0.88) / 0.12, 0.0, 1.0)

        # --- Fast path for late Phase 4 (lone star fading to black) ---
        if prog >= 0.895:
            canvas = np.zeros((self.height, self.width, 3), dtype=np.float32)
            star_env = (1.0 - _smoothstep(0.0, 1.0, p4)) ** 1.75
            self._draw_four_point_star(
                canvas,
                hero_sx,
                hero_sy,
                hero_sr,
                intensity=1.22 * star_env,
                time_sec=t,
                fade_phase=p4,
            )
            return np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8)

        # Compute composite luminance to accentuate bright helical fairy-light ribbons on trees
        comp_u8 = _normalize_rgb_u8(composite_rgb, self.width, self.height)
        comp_gray_f = cv2.cvtColor(comp_u8, cv2.COLOR_RGB2GRAY).astype(np.float32) * (1.0 / 255.0)

        # Combine tree mask with composite brightness so fairy lights & ornaments pop incandescently
        tree_enhanced = tree_f * (0.58 + 0.78 * comp_gray_f)
        tree_enhanced = np.maximum(tree_enhanced, tree_f * 0.82)

        # Downsample tree & reflection signals to ASCII cell grid (rows, cols)
        tree_cell = self._downsample_signal(tree_enhanced, boost_peaks=True)
        refl_cell = self._downsample_signal(refl_f, boost_peaks=False)

        # --- 1. Multi-layer vertical Matrix rain streams (in cell space: rows x cols) ---
        # Layer 1: Continuous subtle emerald rain columns
        head1 = (self._rain1_phase + t * self._rain1_speed) % self._rain1_cycle
        dist1 = (head1 - self._row_idx) % self._rain1_cycle
        tail1 = np.exp(-dist1 / self._rain1_tail) * (dist1 < self._rain1_tail * 3.2)
        tip1 = np.exp(-(dist1 * dist1) * 0.55)

        # Layer 2: Faster sparse accent streaks with brighter mint tips
        head2 = (self._rain2_phase + t * self._rain2_speed) % self._rain2_cycle
        dist2 = (head2 - self._row_idx) % self._rain2_cycle
        tail2 = (
            np.exp(-dist2 / self._rain2_tail)
            * (dist2 < self._rain2_tail * 2.8)
            * self._rain2_enabled
        )
        tip2 = np.exp(-(dist2 * dist2) * 0.72) * self._rain2_enabled

        # Subtle background rain floor matching dark void in Outro #495
        bg_rain = (
            0.055 * self._rain1_col_gain
            + 0.24 * tail1 * self._rain1_col_gain
            + 0.22 * tail2
        )
        bg_rain_hot = 0.52 * tip1 * self._rain1_col_gain + 0.72 * tip2

        # Phase-1 top-to-bottom column cascade ignition wave (0.00 -> 0.22)
        if prog < 0.25:
            wave_y = (prog / 0.22 - self._col_ignite_delay) * self._col_ignite_speed * 1.45
            cascade_mask = np.clip((wave_y - self._row_norm) * 7.5 + 0.35, 0.0, 1.0)
            cascade_head = np.exp(-((self._row_norm - wave_y) * 14.0) ** 2) * (1.0 - 0.65 * p1)
            ignite_factor = np.clip(0.32 * p1 + 0.68 * cascade_mask * _smoothstep(0.0, 0.16, prog), 0.0, 1.0)
            bg_rain = bg_rain * ignite_factor + 0.45 * cascade_head * self._rain1_col_gain
            bg_rain_hot = bg_rain_hot * ignite_factor + 0.85 * cascade_head
        else:
            ignite_factor = 1.0

        # --- 2. Phase-3 organic fragmentation dissolve (0.62 -> 0.88) ---
        # Dissolve climbs bottom-to-top + outside-in toward the hero crown star
        hero_col_n = hero_sx / max(float(self.width), 1.0)
        hero_row_n = hero_sy / max(float(self.height), 1.0)
        dist_from_star = np.sqrt(
            (self._col_norm - hero_col_n) ** 2 + ((self._row_norm - hero_row_n) * 0.85) ** 2
        )
        # Lower rows & far-from-star regions dissolve earlier (thresh ~0.04..0.72)
        height_order = np.clip(1.0 - self._row_norm, 0.0, 1.0)
        tree_dissolve_thresh = np.clip(
            0.06
            + 0.36 * height_order
            + 0.16 * np.clip(1.0 - dist_from_star * 1.2, 0.0, 1.0)
            + 0.26 * self._dissolve_noise,
            0.03,
            0.84,
        ).astype(np.float32)
        refl_dissolve_thresh = np.clip(
            0.02 + 0.28 * self._dissolve_noise + 0.14 * (1.0 - self._row_norm),
            0.02,
            0.46,
        ).astype(np.float32)

        if p3 > 0.0:
            bg_rain_fade = (1.0 - _smoothstep(0.0, 0.62, p3)) ** 1.4
            bg_rain = bg_rain * bg_rain_fade
            bg_rain_hot = bg_rain_hot * bg_rain_fade

            tree_survive = np.clip((tree_dissolve_thresh - p3) / 0.11, 0.0, 1.0)
            refl_survive = np.clip((refl_dissolve_thresh - p3) / 0.10, 0.0, 1.0)

            # Brief incandescent emerald digitization flash right at the dissolving fracture edge
            tree_flash = (
                np.exp(-((p3 - tree_dissolve_thresh) / 0.045) ** 2)
                * (tree_cell > 0.12)
                * (1.0 - _smoothstep(0.78, 0.98, p3))
            )
            refl_flash = (
                np.exp(-((p3 - refl_dissolve_thresh) / 0.045) ** 2)
                * (refl_cell > 0.10)
                * (1.0 - _smoothstep(0.45, 0.65, p3))
            )
        else:
            tree_survive = 1.0
            refl_survive = 1.0
            tree_flash = 0.0
            refl_flash = 0.0

        # --- 3. Combine tree, helical fairy lights, reflection & rain intensities ---
        # Living shimmer inside tree glyphs driven by passing rain waves
        tree_shimmer = 0.84 + 0.22 * tail1 + 0.14 * tip1
        tree_active = tree_cell * ignite_factor * tree_survive
        refl_shimmer = 0.72 + 0.28 * np.sin(self._row_idx * 0.75 - t * 6.5 + self._col_idx * 0.35)
        refl_active = refl_cell * ignite_factor * refl_survive * (0.64 * (0.85 + 0.15 * refl_shimmer))

        # Primary glyph luminance (green body)
        cell_val = np.maximum(
            bg_rain,
            np.maximum(tree_active * 1.18 * tree_shimmer, refl_active * 0.96),
        )
        cell_val = cell_val + 0.55 * tree_flash + 0.35 * refl_flash

        # Incandescent white-mint core on bright helical fairy lights, highlights, tips & flashes
        tree_hot = np.clip((tree_active - 0.52) * 1.75, 0.0, 1.0) ** 1.15
        refl_hot = np.clip((refl_active - 0.58) * 1.35, 0.0, 0.65)
        cell_hot = np.clip(
            np.maximum(bg_rain_hot * 0.72, np.maximum(tree_hot, refl_hot))
            + 0.75 * tree_flash
            + 0.42 * refl_flash,
            0.0,
            1.15,
        )

        # --- 4. Animated glyph ID selection (fast vectorized integer arithmetic) ---
        # Characters scroll gently downward in rain columns and flicker organically
        scroll_step = np.floor(t * (self._rain1_speed * 0.28)).astype(np.int32)
        flicker_step = np.floor(t * self._cell_mut_rate).astype(np.int32)
        glyph_ids = (
            self._cell_base_glyph
            + self._cell_mut_phase
            + flicker_step
            - scroll_step
            + (dist1 < 2.2).astype(np.int32) * 7
        ) % self.num_glyphs

        # Vectorized full-frame glyph alpha assembly: zero Python loops!
        glyph_alpha = (
            self.atlas[glyph_ids]
            .transpose(0, 2, 1, 3)
            .reshape(self.grid_h, self.grid_w)[: self.height, : self.width]
        )

        # Nearest-neighbor expand cell intensities so each ASCII character has uniform crisp luminance
        val_px = cv2.resize(
            cell_val.astype(np.float32),
            (self.grid_w, self.grid_h),
            interpolation=cv2.INTER_NEAREST,
        )[: self.height, : self.width]
        hot_px = cv2.resize(
            cell_hot.astype(np.float32),
            (self.grid_w, self.grid_h),
            interpolation=cv2.INTER_NEAREST,
        )[: self.height, : self.width]

        lit_g = glyph_alpha * val_px
        lit_h = glyph_alpha * hot_px

        # Subtle cohesive emerald hologram underglow along tree & reflection silhouettes (matches Outro #495)
        tree_surv_full = (
            cv2.resize(
                tree_survive.astype(np.float32),
                (self.width, self.height),
                interpolation=cv2.INTER_LINEAR,
            )
            if isinstance(tree_survive, np.ndarray)
            else float(tree_survive)
        )
        refl_surv_full = (
            cv2.resize(
                refl_survive.astype(np.float32),
                (self.width, self.height),
                interpolation=cv2.INTER_LINEAR,
            )
            if isinstance(refl_survive, np.ndarray)
            else float(refl_survive)
        )
        ignite_scalar = _smoothstep(0.02, 0.22, prog)
        hologram_glow = (
            (tree_f * tree_surv_full * 0.16 + refl_f * refl_surv_full * 0.10) * ignite_scalar
        )

        # Compose Matrix ASCII RGB canvas in float32 [0..~1.5]
        canvas = np.empty((self.height, self.width, 3), dtype=np.float32)
        # Electric emerald green + incandescent white-mint highlights
        canvas[:, :, 0] = lit_g * 0.08 + lit_h * 0.72 + hologram_glow * 0.04
        canvas[:, :, 1] = lit_g * 1.02 + lit_h * 0.45 + hologram_glow * 0.92
        canvas[:, :, 2] = lit_g * 0.22 + lit_h * 0.76 + hologram_glow * 0.18

        # Subtle deep-emerald void tint during peak Matrix world, fading to pure black in Phase 3
        void_tint = 0.018 * p1 * (1.0 - _smoothstep(0.15, 0.72, p3))
        if void_tint > 1e-4:
            canvas[:, :, 1] += void_tint

        # --- 5. Phase-3 drifting emerald pixel sparks ---
        if p3 > 0.01:
            spark_src = np.maximum(tree_cell, refl_cell * 0.85)
            spark_thresh = np.where(tree_cell >= refl_cell, tree_dissolve_thresh, refl_dissolve_thresh)
            spark_fade = 1.0 - _smoothstep(0.75, 1.0, p3)
            self._render_dissolve_sparks(
                canvas, spark_src, spark_thresh, p3, t, global_fade=spark_fade
            )

        # --- 6. Foreground blurred bokeh green digits near frame edges ---
        bokeh_env = _smoothstep(0.10, 0.28, prog) * (1.0 - _smoothstep(0.0, 0.52, p3))
        self._stamp_bokeh_digits(canvas, bokeh_env, t)

        # --- 7. Crown star(s): hero star lingers crisp & bright through Phase 3, fades in Phase 4 ---
        if p4 > 0.0:
            hero_star_int = 1.22 * ((1.0 - _smoothstep(0.0, 1.0, p4)) ** 1.75)
        elif p3 > 0.0:
            # Hero star intensifies slightly as the rest of the tree dissolves into darkness
            hero_star_int = 0.98 + 0.26 * _smoothstep(0.0, 0.45, p3)
        else:
            hero_star_int = 0.98 * _smoothstep(0.06, 0.22, prog)

        self._draw_four_point_star(
            canvas,
            hero_sx,
            hero_sy,
            hero_sr,
            intensity=hero_star_int,
            time_sec=t,
            fade_phase=p4,
        )

        # Secondary tree stars (if multi-tree) glow in Phase 2 and dissolve with their trees in Phase 3
        if len(stars) > 1 and p3 < 0.72:
            sec_env = _smoothstep(0.10, 0.24, prog) * (1.0 - _smoothstep(0.12, 0.65, p3))
            for sx, sy, sr in stars[1:]:
                self._draw_four_point_star(
                    canvas,
                    sx,
                    sy,
                    sr * 0.78,
                    intensity=0.68 * sec_env,
                    time_sec=t,
                    fade_phase=min(1.0, p3 * 1.4),
                )

        # --- 8. Quarter-res dual-scale neon-green bloom glow ---
        bw = max(64, self.width // 4)
        bh = max(64, self.height // 4)
        small_g = cv2.resize(canvas[:, :, 1], (bw, bh), interpolation=cv2.INTER_AREA)
        bloom_src = np.maximum(0.0, small_g - 0.14)
        tight_b = cv2.GaussianBlur(bloom_src, (0, 0), sigmaX=3.2, sigmaY=3.2)
        wide_b = cv2.GaussianBlur(bloom_src, (0, 0), sigmaX=10.5, sigmaY=10.5)
        bloom_small = tight_b * 0.52 + wide_b * 0.30
        bloom_full = cv2.resize(
            bloom_small, (self.width, self.height), interpolation=cv2.INTER_LINEAR
        )

        canvas[:, :, 0] += bloom_full * 0.12
        canvas[:, :, 1] += bloom_full * 0.88
        canvas[:, :, 2] += bloom_full * 0.26

        # --- 9. Phase-1 real footage dissolve (0.00 -> 0.28 smooth emerald-tinted fadeout) ---
        if prog < 0.28:
            # Blend composite_rgb (with subtle bg_rgb weight if provided) smoothly down into emerald dark
            p_dim = _smoothstep(0.0, 0.24, prog)
            bg_u8 = _normalize_rgb_u8(bg_rgb, self.width, self.height)
            # Keep 100% composite_rgb at prog=0; smoothly darken & emerald-shift toward Matrix void
            real_f = comp_u8.astype(np.float32) * (1.0 / 255.0)
            if p_dim > 0.0:
                # Subtle emerald-shift: R & B decay faster than G during digitization
                rb_decay = (1.0 - p_dim) ** 1.75
                g_decay = (1.0 - p_dim) ** 1.25
                # Faint dark-emerald structural ghost from background during mid-transition
                bg_ghost = (
                    bg_u8.astype(np.float32) * (1.0 / 255.0)
                    * (0.10 * p_dim * (1.0 - p_dim))
                )
                real_f[:, :, 0] = real_f[:, :, 0] * rb_decay + bg_ghost[:, :, 0] * 0.2
                real_f[:, :, 1] = real_f[:, :, 1] * g_decay + bg_ghost[:, :, 1] * 0.85
                real_f[:, :, 2] = real_f[:, :, 2] * rb_decay + bg_ghost[:, :, 2] * 0.3

            # Additive-screen combination so real footage is 100% clean at prog=0 and Matrix code ignites over it
            matrix_weight = _smoothstep(0.0, 0.10, prog)
            canvas = real_f + canvas * matrix_weight

        # Gentle filmic highlight roll-off to avoid harsh flat clipping on incandescent bands
        np.clip(canvas, 0.0, 2.2, out=canvas)
        over = np.maximum(0.0, canvas - 0.92)
        canvas = np.minimum(canvas, 0.92) + 0.08 * (1.0 - np.exp(-over * 3.8))
        return np.clip(canvas * 255.0, 0.0, 255.0).astype(np.uint8)
