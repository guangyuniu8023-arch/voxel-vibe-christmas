"""Procedural 3D voxel tree & botanical archetype builders for `voxel-vibe-christmas`.

Generates fine crystal-like sculpted micro-cube voxel assemblies, golden architectural
central mast + upturned pagoda-rib skeletons (strictly sorted bottom-to-top), localized
3D CAD HUD tracking boxes, helical sparkle trajectories, faceted 5-point crown stars,
and crisp thin-ribboned 3D gift boxes using fast vectorized NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
from typing import Optional

import numpy as np

SUPPORTED_ARCHETYPES: tuple[str, ...] = (
    "christmas_pine",
    "red_ribbon_tree",
    "champagne_tree",
    "cyan_bonsai",
    "pink_sakura",
    "autumn_ginkgo",
    "frosted_magnolia",
    "mini_pine",
)

# Voxel kind enum constants
KIND_FOLIAGE: int = 0
KIND_ORNAMENT: int = 1
KIND_FAIRY_LIGHT: int = 2
KIND_STAR: int = 3
KIND_GIFT_BOX: int = 4
KIND_GIFT_RIBBON: int = 5


@dataclass
class VoxelModel:
    """Self-contained procedural 3D voxel geometry + AR overlay metadata.

    Coordinate convention (local space):
      - y = 0.0 is ground base, y = 1.0 is crown top (except compact shrub ~0.48)
      - x, z are centered near 0 with typical outer radius 0.28..0.38
    """

    archetype: str
    centers: np.ndarray        # (N, 3) float32
    sizes: np.ndarray          # (N, 3) float32 full cube edge widths (sx, sy, sz)
    colors: np.ndarray         # (N, 3) float32 sRGB in [0, 1]
    emissive: np.ndarray       # (N,) float32 in [0, 1]
    reveal_order: np.ndarray   # (N,) float32 in [0, 1]
    kind: np.ndarray           # (N,) uint8: 0=foliage/trunk, 1=ornament/ribbon, 2=fairy_light, 3=star, 4=gift_box, 5=gift_ribbon
    rib_segments: np.ndarray   # (M, 2, 3) float32 golden skeleton segments sorted bottom-to-top by midpoint y
    hud_boxes: list[tuple[np.ndarray, np.ndarray, float]]  # (min_xyz, max_xyz, reveal_t)
    star_pos: Optional[np.ndarray]  # (3,) float32 or None
    spiral_curve: np.ndarray   # (K, 3) float32 smooth ~3.5-turn helical sparkle trajectory


# ---------------------------------------------------------------------------
# Internal vectorized geometry helpers
# ---------------------------------------------------------------------------

class _VoxelBatch:
    """Accumulates vectorized voxel chunks and concatenates into contiguous arrays."""

    def __init__(self) -> None:
        self._centers: list[np.ndarray] = []
        self._sizes: list[np.ndarray] = []
        self._colors: list[np.ndarray] = []
        self._emissive: list[np.ndarray] = []
        self._reveal: list[np.ndarray] = []
        self._kind: list[np.ndarray] = []

    def add(
        self,
        centers: np.ndarray,
        sizes: np.ndarray | float,
        colors: np.ndarray,
        emissive: np.ndarray | float,
        reveal: np.ndarray | float,
        kind: int,
    ) -> None:
        c = np.asarray(centers, dtype=np.float32)
        if c.size == 0:
            return
        if c.ndim == 1:
            c = c.reshape(1, 3)
        n = c.shape[0]

        if np.ndim(sizes) == 0:
            s = np.full((n, 3), float(sizes), dtype=np.float32)
        else:
            s_arr = np.asarray(sizes, dtype=np.float32)
            if s_arr.ndim == 1:
                if s_arr.shape[0] == 3 and n != 3:
                    s = np.broadcast_to(s_arr.reshape(1, 3), (n, 3)).copy()
                else:
                    s = np.repeat(s_arr.reshape(n, 1), 3, axis=1)
            else:
                s = s_arr.astype(np.float32, copy=False)

        col = np.asarray(colors, dtype=np.float32)
        if col.ndim == 1:
            col = np.broadcast_to(col.reshape(1, 3), (n, 3)).copy()

        em = (
            np.full(n, float(emissive), dtype=np.float32)
            if np.ndim(emissive) == 0
            else np.asarray(emissive, dtype=np.float32).reshape(n)
        )
        rv = (
            np.full(n, float(reveal), dtype=np.float32)
            if np.ndim(reveal) == 0
            else np.asarray(reveal, dtype=np.float32).reshape(n)
        )
        kd = np.full(n, int(kind), dtype=np.uint8)

        self._centers.append(c)
        self._sizes.append(s)
        self._colors.append(col)
        self._emissive.append(em)
        self._reveal.append(rv)
        self._kind.append(kd)

    def finalize(
        self,
        archetype: str,
        rib_segments: np.ndarray,
        hud_boxes: list[tuple[np.ndarray, np.ndarray, float]],
        star_pos: Optional[np.ndarray],
        spiral_curve: np.ndarray,
    ) -> VoxelModel:
        centers = np.ascontiguousarray(np.concatenate(self._centers, axis=0), dtype=np.float32)
        sizes = np.ascontiguousarray(np.concatenate(self._sizes, axis=0), dtype=np.float32)
        colors = np.ascontiguousarray(
            np.clip(np.concatenate(self._colors, axis=0), 0.0, 1.0), dtype=np.float32
        )
        emissive = np.ascontiguousarray(
            np.clip(np.concatenate(self._emissive, axis=0), 0.0, 1.0), dtype=np.float32
        )
        reveal = np.ascontiguousarray(
            np.clip(np.concatenate(self._reveal, axis=0), 0.0, 1.0), dtype=np.float32
        )
        kind = np.ascontiguousarray(np.concatenate(self._kind, axis=0), dtype=np.uint8)

        # Keep every voxel cleanly resting on or above ground y = 0
        min_y = sizes[:, 1] * 0.5
        centers[:, 1] = np.maximum(centers[:, 1], min_y)

        # Strictly order rib_segments bottom-to-top by segment midpoint y for progressive unfurl
        ribs = np.asarray(rib_segments, dtype=np.float32).reshape(-1, 2, 3)
        if len(ribs) > 1:
            mid_y = 0.5 * (ribs[:, 0, 1] + ribs[:, 1, 1])
            order = np.argsort(mid_y, kind="stable")
            ribs = np.ascontiguousarray(ribs[order], dtype=np.float32)
        else:
            ribs = np.ascontiguousarray(ribs, dtype=np.float32)

        curve = np.ascontiguousarray(spiral_curve, dtype=np.float32).reshape(-1, 3)
        star = None if star_pos is None else np.ascontiguousarray(star_pos, dtype=np.float32).reshape(3)

        norm_boxes: list[tuple[np.ndarray, np.ndarray, float]] = []
        for bmin, bmax, rt in hud_boxes:
            lo = np.ascontiguousarray(bmin, dtype=np.float32).reshape(3)
            hi = np.ascontiguousarray(bmax, dtype=np.float32).reshape(3)
            norm_boxes.append((np.minimum(lo, hi), np.maximum(lo, hi), float(np.clip(rt, 0.0, 1.0))))

        return VoxelModel(
            archetype=archetype,
            centers=centers,
            sizes=sizes,
            colors=colors,
            emissive=emissive,
            reveal_order=reveal,
            kind=kind,
            rib_segments=ribs,
            hud_boxes=norm_boxes,
            star_pos=star,
            spiral_curve=curve,
        )


def _palette_sample(
    rng: np.random.Generator,
    palette: np.ndarray,
    weights: Optional[np.ndarray],
    n: int,
    jitter: float = 0.035,
) -> np.ndarray:
    """Vectorized weighted sampling from an sRGB palette with subtle luminance/hue jitter."""
    idx = rng.choice(len(palette), size=n, p=weights)
    cols = palette[idx].astype(np.float32)
    if jitter > 0.0:
        cols += rng.uniform(-jitter, jitter, size=(n, 3)).astype(np.float32)
    return np.clip(cols, 0.0, 1.0)


def _conifer_radius(
    y: np.ndarray,
    theta: np.ndarray,
    base_radius: float,
    y_min: float = 0.05,
    y_max: float = 0.99,
    n_tiers: int = 9,
    n_lobes: int = 7,
    lobe_amp: float = 0.14,
    tier_amp: float = 0.16,
    taper_power: float = 0.92,
) -> np.ndarray:
    """Scalloped layered conifer outer envelope radius r(y, theta)."""
    t = np.clip((y - y_min) / max(y_max - y_min, 1e-5), 0.0, 1.0)
    cone = base_radius * np.power(1.0 - t, taper_power) + 0.010 * (1.0 - t)

    # Drooping scalloped bough tiers (wider at bottom lip of each tier)
    tier_phase = (t * n_tiers) % 1.0
    tier_flare = 1.0 + tier_amp * (1.0 - tier_phase) * np.power(1.0 - 0.65 * t, 0.6)

    # Azimuthal scalloped branch tips, phase-shifted per tier
    tier_idx = np.floor(t * n_tiers)
    scallop = 1.0 + lobe_amp * np.cos(n_lobes * theta + tier_idx * 1.15) * (0.45 + 0.55 * (1.0 - tier_phase))

    return np.maximum(cone * tier_flare * scallop, 0.006)


def _build_spiral_curve(
    base_radius: float,
    y_start: float = 0.03,
    y_end: float = 0.99,
    turns: float = 3.5,
    n_points: int = 160,
    phase: float = 0.0,
    taper_power: float = 0.90,
    x_shift: float = 0.0,
) -> np.ndarray:
    """Smooth 3.5-turn ascending helical sparkle trajectory hugging tree exterior."""
    t = np.linspace(0.0, 1.0, n_points, dtype=np.float32)
    y = y_start + (y_end - y_start) * t
    theta = phase + (2.0 * math.pi * turns) * t
    r = (base_radius * 1.14) * np.power(1.0 - 0.88 * t, taper_power) + 0.022
    x = x_shift * (1.0 - t * 0.5) + r * np.cos(theta)
    z = r * np.sin(theta)
    return np.stack([x, y, z], axis=1).astype(np.float32)


def _build_pagoda_ribs(
    base_radius: float,
    top_y: float = 0.95,
    n_tiers: int = 6,
    n_spokes: int = 8,
    phase: float = 0.0,
) -> np.ndarray:
    """Distinct golden vertical central mast + upturned pagoda-eave golden frond ribs (S4 #275).

    Segments are strictly sorted ascending by midpoint y so progressive bottom-to-top
    unfurling works cleanly tier-by-tier.
    """
    segs: list[tuple[np.ndarray, np.ndarray]] = []

    # 1. Distinct glowing vertical central mast (x, z near 0, y = 0.0 .. top_y)
    # 6 tapered golden rails + central core axis + delicate horizontal collar rings
    mast_steps = 16
    mast_ys = np.linspace(0.005, top_y, mast_steps + 1, dtype=np.float32)
    n_rails = 6
    for i in range(mast_steps):
        y0, y1 = float(mast_ys[i]), float(mast_ys[i + 1])
        f0 = y0 / max(top_y, 1e-5)
        f1 = y1 / max(top_y, 1e-5)
        # Tapered architectural lighthouse pillar profile (wider base pedestal -> slender luminous spire)
        r0 = 0.022 * (1.0 - 0.62 * f0) + 0.010 * math.exp(-f0 * 8.0)
        r1 = 0.022 * (1.0 - 0.62 * f1) + 0.010 * math.exp(-f1 * 8.0)

        # Central glowing core axis line
        segs.append((
            np.array([0.0, y0, 0.0], dtype=np.float32),
            np.array([0.0, y1, 0.0], dtype=np.float32),
        ))
        for k in range(n_rails):
            a0 = phase + k * (2.0 * math.pi / n_rails)
            p0 = np.array([r0 * math.cos(a0), y0, r0 * math.sin(a0)], dtype=np.float32)
            p1 = np.array([r1 * math.cos(a0), y1, r1 * math.sin(a0)], dtype=np.float32)
            segs.append((p0, p1))

            # Subtle horizontal collar rings along the mast
            if i % 2 == 0:
                a_next = phase + ((k + 1) % n_rails) * (2.0 * math.pi / n_rails)
                q0 = np.array([r0 * math.cos(a_next), y0, r0 * math.sin(a_next)], dtype=np.float32)
                segs.append((p0, q0))

    # 2. Gracefully arched, upturned golden pagoda frond ribs per tier (matching S4 #275)
    # Leave upper ~28% of glowing central mast exposed like S4 #275!
    tier_ys = np.linspace(0.14, top_y * 0.72, n_tiers, dtype=np.float32)
    n_arc = 8
    u = np.linspace(0.0, 1.0, n_arc + 1, dtype=np.float32)

    for ti, y_attach in enumerate(tier_ys):
        frac = float(y_attach) / max(top_y, 1e-5)
        r_tip = base_radius * (1.06 - 0.76 * frac)
        droop = 0.098 * (1.0 - 0.48 * frac)
        upturn = 0.050 * (1.0 - 0.38 * frac)
        rib_depth = 0.020 * (1.0 - 0.55 * frac)
        tier_rot = phase + ti * (math.pi / n_spokes)

        tip_pts: list[np.ndarray] = []

        for si in range(n_spokes):
            ang = tier_rot + si * (2.0 * math.pi / n_spokes)
            ca, sa = math.cos(ang), math.sin(ang)

            # Upper graceful swept pagoda spine: arches outward, swoops low, curls gracefully upward at tip
            r_u = 0.014 + (r_tip - 0.014) * np.power(u, 0.86)
            y_top = (
                float(y_attach)
                - droop * np.sin(math.pi * np.power(u, 0.68))
                + upturn * np.power(u, 2.55)
            )
            y_top = np.maximum(y_top, 0.022)

            # Tapered lower architectural rib underside meeting cleanly at upturned tip
            y_bot = np.maximum(y_top - rib_depth * np.power(1.0 - u, 0.85), 0.016)

            pts_top = np.stack([r_u * ca, y_top, r_u * sa], axis=1).astype(np.float32)
            pts_bot = np.stack([r_u * ca, y_bot, r_u * sa], axis=1).astype(np.float32)

            for j in range(n_arc):
                segs.append((pts_top[j], pts_top[j + 1]))
                if j >= 1:
                    segs.append((pts_bot[j], pts_bot[j + 1]))

            # Subtle vertical strut joining upper & lower rib edge near mid-span
            segs.append((pts_top[n_arc // 2], pts_bot[n_arc // 2]))
            tip_pts.append(pts_top[-1])

        # Delicate scalloped outer eave ring connecting upturned pagoda tips
        for si in range(n_spokes):
            p_a = tip_pts[si]
            p_b = tip_pts[(si + 1) % n_spokes]
            p_mid = 0.5 * (p_a + p_b)
            p_mid[1] -= 0.014 * (1.0 - 0.5 * frac)
            segs.append((p_a, p_mid))
            segs.append((p_mid, p_b))

    arr = np.asarray(segs, dtype=np.float32)
    mid_y = 0.5 * (arr[:, 0, 1] + arr[:, 1, 1])
    return np.ascontiguousarray(arr[np.argsort(mid_y, kind="stable")], dtype=np.float32)


def _polyline_segments(points: np.ndarray) -> np.ndarray:
    """Convert a (K, 3) polyline into (K-1, 2, 3) line segments."""
    if len(points) < 2:
        return np.zeros((0, 2, 3), dtype=np.float32)
    return np.stack([points[:-1], points[1:]], axis=1).astype(np.float32)


def _add_voxel_tube(
    batch: _VoxelBatch,
    curve_pts: np.ndarray,
    radii: np.ndarray,
    voxel_step: float,
    palette: np.ndarray,
    weights: Optional[np.ndarray],
    emissive_range: tuple[float, float],
    reveal_range: tuple[float, float],
    rng: np.random.Generator,
    kind: int = KIND_FOLIAGE,
    jitter_pos: float = 0.003,
) -> None:
    """Sculpt a gnarled volumetric 3D voxel trunk/branch along a centerline polyline."""
    pts_list: list[np.ndarray] = []
    size_list: list[np.ndarray] = []
    t_list: list[np.ndarray] = []

    n_seg = len(curve_pts) - 1
    if n_seg <= 0:
        return

    for i in range(n_seg):
        p0 = curve_pts[i]
        p1 = curve_pts[i + 1]
        r0 = float(radii[i])
        r1 = float(radii[i + 1])
        t0 = i / n_seg
        t1 = (i + 1) / n_seg

        seg_len = float(np.linalg.norm(p1 - p0))
        steps = max(1, int(math.ceil(seg_len / (voxel_step * 0.72))))
        u_vals = np.linspace(0.0, 1.0, steps, endpoint=(i == n_seg - 1), dtype=np.float32)

        for u in u_vals:
            c = p0 * (1.0 - u) + p1 * u
            r = r0 * (1.0 - u) + r1 * u
            tv = t0 * (1.0 - u) + t1 * u

            if r <= voxel_step * 0.65:
                pts_list.append(c.reshape(1, 3))
                size_list.append(np.array([max(r * 1.85, voxel_step)], dtype=np.float32))
                t_list.append(np.array([tv], dtype=np.float32))
            else:
                n_ring = max(6, int(round(2.0 * math.pi * r / (voxel_step * 0.85))))
                ang = np.linspace(0.0, 2.0 * math.pi, n_ring, endpoint=False, dtype=np.float32)
                ang += rng.uniform(0.0, 2.0 * math.pi / n_ring)
                ring = np.stack(
                    [
                        c[0] + r * np.cos(ang),
                        np.full(n_ring, c[1], dtype=np.float32),
                        c[2] + r * np.sin(ang),
                    ],
                    axis=1,
                )
                pts_list.append(ring)
                size_list.append(np.full(n_ring, voxel_step * 1.12, dtype=np.float32))
                t_list.append(np.full(n_ring, tv, dtype=np.float32))
                if r > voxel_step * 1.25:
                    r_in = r * 0.48
                    n_in = max(3, n_ring // 2)
                    ang_in = np.linspace(0.0, 2.0 * math.pi, n_in, endpoint=False, dtype=np.float32)
                    inner = np.stack(
                        [
                            c[0] + r_in * np.cos(ang_in),
                            np.full(n_in, c[1], dtype=np.float32),
                            c[2] + r_in * np.sin(ang_in),
                        ],
                        axis=1,
                    )
                    pts_list.append(inner)
                    size_list.append(np.full(n_in, voxel_step * 1.25, dtype=np.float32))
                    t_list.append(np.full(n_in, tv, dtype=np.float32))

    centers = np.concatenate(pts_list, axis=0)
    base_sizes = np.concatenate(size_list, axis=0)
    t_vals = np.concatenate(t_list, axis=0)
    n = len(centers)

    centers += rng.uniform(-jitter_pos, jitter_pos, size=(n, 3)).astype(np.float32)
    sizes = base_sizes * rng.uniform(0.86, 1.16, size=n).astype(np.float32)
    colors = _palette_sample(rng, palette, weights, n, jitter=0.03)
    em = rng.uniform(emissive_range[0], emissive_range[1], size=n).astype(np.float32)
    rev = reveal_range[0] + (reveal_range[1] - reveal_range[0]) * t_vals
    rev += rng.uniform(-0.02, 0.02, size=n).astype(np.float32)

    batch.add(centers, sizes, colors, em, np.clip(rev, 0.0, 1.0), kind)


def _add_crown_star(
    batch: _VoxelBatch,
    center_y: float,
    outer_r: float,
    rng: np.random.Generator,
    voxel_size: float = 0.0082,
    reveal_range: tuple[float, float] = (0.96, 1.00),
) -> np.ndarray:
    """Build a crisp faceted 3D 5-point glowing golden crown star held in reveal_order 0.96..1.00."""
    inner_r = outer_r * 0.40
    pts: list[np.ndarray] = []
    cols: list[np.ndarray] = []
    szs: list[float] = []

    step = voxel_size * 0.86
    grid_1d = np.arange(-outer_r, outer_r + step * 0.5, step, dtype=np.float32)
    gx, gy = np.meshgrid(grid_1d, grid_1d)
    gx = gx.ravel()
    gy = gy.ravel()

    r = np.hypot(gx, gy)
    ang = np.arctan2(gy, gx) - math.pi * 0.5  # vertical top ray (+Y)
    sector = (ang % (2.0 * math.pi / 5.0)) - (math.pi / 5.0)
    cos_s = np.cos(sector)
    sin_s = np.abs(np.sin(sector))
    c36 = math.cos(math.pi / 5.0)
    s36 = math.sin(math.pi / 5.0)
    dx = inner_r * c36 - outer_r
    dy = inner_r * s36
    denom = cos_s * dy - sin_s * dx
    r_bound = np.where(np.abs(denom) > 1e-6, (outer_r * dy) / np.maximum(denom, 1e-6), inner_r)

    mask = r <= r_bound * 1.02
    sx = gx[mask]
    sy = gy[mask]
    sr = r[mask]
    sbound = np.maximum(r_bound[mask], 1e-5)

    thickness_frac = np.clip(1.0 - sr / (outer_r * 1.05), 0.0, 1.0)
    max_z = outer_r * 0.25 * thickness_frac

    for x0, y0, r0, rb0, mz in zip(sx, sy, sr, sbound, max_z):
        z_layers = [0.0]
        if mz > step * 0.85:
            z_layers.extend([-step * 0.72, step * 0.72])
        edge_ratio = r0 / rb0
        if edge_ratio < 0.50:
            col = np.array([1.0, 0.99, 0.90], dtype=np.float32)
        elif edge_ratio < 0.82:
            col = np.array([1.0, 0.91, 0.58], dtype=np.float32)
        else:
            col = np.array([1.0, 0.81, 0.26], dtype=np.float32)

        for z0 in z_layers:
            pts.append(np.array([x0, center_y + y0, z0], dtype=np.float32))
            cols.append(col)
            szs.append(voxel_size * (1.04 if z0 == 0.0 else 0.86))

    # Crisp 5 star apex tips
    for k in range(5):
        a = math.pi * 0.5 + k * (2.0 * math.pi / 5.0)
        tip = np.array([outer_r * math.cos(a), center_y + outer_r * math.sin(a), 0.0], dtype=np.float32)
        pts.append(tip)
        cols.append(np.array([1.0, 0.96, 0.76], dtype=np.float32))
        szs.append(voxel_size * 0.92)

    centers = np.asarray(pts, dtype=np.float32)
    colors = np.asarray(cols, dtype=np.float32)
    sizes = np.asarray(szs, dtype=np.float32)
    n = len(centers)
    em = np.full(n, 1.0, dtype=np.float32)
    rev = rng.uniform(reveal_range[0], reveal_range[1], size=n).astype(np.float32)
    batch.add(centers, sizes, colors, em, rev, KIND_STAR)

    return np.array([0.0, center_y, 0.0], dtype=np.float32)


def _add_gift_boxes(
    batch: _VoxelBatch,
    gifts: int,
    base_radius: float,
    rng: np.random.Generator,
    style: str = "classic",
) -> None:
    """Build crisp finer-voxel 3D gift boxes with neat thin gold cross-ribbons & sculpted bows.

    Choreography reveal_order: 0.40..0.58 (box body 0.40..0.52, thin gold ribbons & bows 0.48..0.58).
    """
    if gifts <= 0:
        return

    count = min(int(gifts), 8)
    # Front & flanking hemisphere first (+Z visible) so red & green gifts anchor both sides cleanly
    base_angles = np.array(
        [2.36, 0.74, 0.24, 2.86, 1.56, -0.78, -2.36, -1.56], dtype=np.float32
    )
    angle_offset = float(rng.uniform(-0.08, 0.08))

    red_pal = np.array(
        [[0.80, 0.11, 0.14], [0.70, 0.08, 0.11], [0.87, 0.15, 0.18]], dtype=np.float32
    )
    green_pal = np.array(
        [[0.10, 0.35, 0.19], [0.08, 0.28, 0.15], [0.15, 0.41, 0.23]], dtype=np.float32
    )
    champagne_pal = np.array(
        [[0.82, 0.69, 0.43], [0.74, 0.61, 0.37], [0.89, 0.77, 0.51]], dtype=np.float32
    )
    gold_ribbon = np.array([0.99, 0.86, 0.36], dtype=np.float32)
    gold_highlight = np.array([1.0, 0.94, 0.62], dtype=np.float32)

    for gi in range(count):
        ang = float(base_angles[gi] + angle_offset + rng.uniform(-0.07, 0.07))
        w = float(rng.uniform(0.112, 0.146))
        d = float(rng.uniform(0.098, 0.130))
        h = float(rng.uniform(0.084, 0.122))
        dist = base_radius * float(rng.uniform(0.96, 1.13))
        cx = dist * math.cos(ang)
        cz = dist * math.sin(ang)

        # Finer crisp voxel grid (9 x 7 x 9) skipping hidden ground bottom face iy == 0
        nx, ny, nz = 9, 7, 9
        sx = w / nx
        sy = h / ny
        sz = d / nz
        cell_sz = np.array([sx * 1.03, sy * 1.03, sz * 1.03], dtype=np.float32)

        ix, iy, iz = np.meshgrid(
            np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij"
        )
        # Visible 5-face shell (top + 4 vertical walls; skip unseen bottom)
        on_shell = (
            (ix == 0) | (ix == nx - 1) |
            (iy == ny - 1) |
            (iz == 0) | (iz == nz - 1)
        )
        ix = ix[on_shell]
        iy = iy[on_shell]
        iz = iz[on_shell]

        mid_x = nx // 2
        mid_z = nz // 2
        is_ribbon = (ix == mid_x) | (iz == mid_z)

        px = cx + (ix - (nx - 1) * 0.5) * sx
        py = (iy + 0.5) * sy
        pz = cz + (iz - (nz - 1) * 0.5) * sz
        pts = np.stack([px, py, pz], axis=1).astype(np.float32)

        if style == "champagne" and gi % 3 == 2:
            pal = champagne_pal
        elif gi % 2 == 0:
            pal = red_pal
        else:
            pal = green_pal

        box_mask = ~is_ribbon
        rib_mask = is_ribbon
        stagger = 0.018 * min(gi, 3)

        # Gift box body (reveal_order in 0.40..0.52)
        if np.any(box_mask):
            b_pts = pts[box_mask]
            nb = len(b_pts)
            b_cols = _palette_sample(rng, pal, None, nb, jitter=0.022)
            # Subtle gold star-dots on red boxes (like S4 #320)
            if pal is red_pal and nb > 12:
                dot_mask = rng.random(nb) < 0.065
                b_cols[dot_mask] = gold_ribbon
            b_em = np.full(nb, 0.11, dtype=np.float32)
            b_rev = np.clip(0.40 + stagger + (b_pts[:, 1] / max(h, 1e-4)) * 0.065, 0.40, 0.52)
            batch.add(b_pts, np.broadcast_to(cell_sz, (nb, 3)).copy(), b_cols, b_em, b_rev, KIND_GIFT_BOX)

        # Neat thin gold cross-ribbon (narrower transverse width ~0.62x + proud offset, reveal_order 0.46..0.55)
        if np.any(rib_mask):
            r_pts = pts[rib_mask].copy()
            r_ix = ix[rib_mask]
            r_iy = iy[rib_mask]
            r_iz = iz[rib_mask]
            nr = len(r_pts)
            r_pts[:, 0] += np.sign(r_pts[:, 0] - cx) * 0.0014
            r_pts[:, 2] += np.sign(r_pts[:, 2] - cz) * 0.0014
            r_pts[:, 1] += np.where(r_iy == ny - 1, 0.0015, 0.0)

            r_sizes = np.broadcast_to(cell_sz, (nr, 3)).copy()
            # Keep box shell covered underneath while ribbon strip itself stays slim & neat
            is_x_band = (r_ix == mid_x) & (r_iz != mid_z)
            is_z_band = (r_iz == mid_z) & (r_ix != mid_x)
            r_sizes[is_x_band, 0] = sx * 0.62
            r_sizes[is_z_band, 2] = sz * 0.62
            # Add underlying wrap fill for slim-ribbon sides so there is zero gap next to thin ribbon
            r_fill_cols = _palette_sample(rng, pal, None, nr, jitter=0.02)
            batch.add(
                pts[rib_mask],
                np.broadcast_to(cell_sz, (nr, 3)).copy(),
                r_fill_cols,
                0.11,
                np.clip(0.40 + stagger + (pts[rib_mask, 1] / max(h, 1e-4)) * 0.065, 0.40, 0.52),
                KIND_GIFT_BOX,
            )

            r_cols = np.broadcast_to(gold_ribbon, (nr, 3)).copy()
            r_cols += rng.uniform(-0.025, 0.025, size=(nr, 3)).astype(np.float32)
            r_em = np.full(nr, 0.44, dtype=np.float32)
            r_rev = np.clip(0.46 + stagger + (r_pts[:, 1] / max(h, 1e-4)) * 0.045, 0.45, 0.55)
            batch.add(r_pts, r_sizes, r_cols, r_em, r_rev, KIND_GIFT_RIBBON)

        # Delicate sculpted 3D golden bow loops on top (reveal_order 0.52..0.58)
        bow_pts: list[np.ndarray] = []
        bow_cols: list[np.ndarray] = []
        bow_r = min(w, d) * 0.27
        bow_voxel = max(sx, sz) * 0.64
        top_y = h + bow_voxel * 0.5

        bow_pts.append(np.array([cx, top_y, cz], dtype=np.float32))
        bow_cols.append(gold_highlight)

        for b_ang in (0.38, math.pi + 0.38, -0.38, math.pi - 0.38):
            cb, sb = math.cos(b_ang), math.sin(b_ang)
            for t_b in np.linspace(0.20, 1.0, 6):
                loop_r = bow_r * math.sin(t_b * math.pi * 0.88)
                loop_y = top_y + bow_r * 0.64 * math.sin(t_b * math.pi)
                bow_pts.append(
                    np.array([cx + loop_r * cb, loop_y, cz + loop_r * sb], dtype=np.float32)
                )
                bow_cols.append(gold_highlight if t_b > 0.55 else gold_ribbon)

        b_arr = np.asarray(bow_pts, dtype=np.float32)
        bc_arr = np.asarray(bow_cols, dtype=np.float32)
        batch.add(
            b_arr,
            bow_voxel,
            bc_arr,
            0.50,
            np.full(len(b_arr), min(0.52 + stagger, 0.58), dtype=np.float32),
            KIND_GIFT_RIBBON,
        )


def _add_conifer_core_and_foliage(
    batch: _VoxelBatch,
    rng: np.random.Generator,
    base_radius: float,
    y_min: float,
    y_max: float,
    n_core: int,
    n_foliage: int,
    core_color: np.ndarray,
    foliage_palette: np.ndarray,
    foliage_weights: Optional[np.ndarray],
    tip_palette: Optional[np.ndarray] = None,
    n_tiers: int = 9,
    n_lobes: int = 7,
    lobe_amp: float = 0.14,
    tier_amp: float = 0.16,
    taper_power: float = 0.92,
    core_emissive: float = 0.03,
    foliage_emissive_range: tuple[float, float] = (0.05, 0.14),
    size_range: tuple[float, float] = (0.0095, 0.0148),
    core_size_range: tuple[float, float] = (0.0175, 0.0235),
    vertical_blend: bool = False,
) -> None:
    """Populate a high-res crystal-pine conifer with dense dark inner core + delicate outer micro-voxels.

    Choreography reveal_order:
      - 0.00..0.12: base trunk & lower core
      - 0.12..0.74: layered conifer boughs bottom-to-top, inner-to-outer
    """
    # 1. Short voxel trunk base (reveal_order 0.00..0.08)
    trunk_pts = np.array(
        [[0.0, 0.0, 0.0], [0.0, y_min + 0.055, 0.0]], dtype=np.float32
    )
    trunk_pal = np.array(
        [[0.20, 0.12, 0.07], [0.15, 0.08, 0.05], [0.26, 0.16, 0.09]], dtype=np.float32
    )
    _add_voxel_tube(
        batch,
        trunk_pts,
        np.array([0.040, 0.032], dtype=np.float32),
        voxel_step=0.015,
        palette=trunk_pal,
        weights=None,
        emissive_range=(0.02, 0.05),
        reveal_range=(0.0, 0.08),
        rng=rng,
        kind=KIND_FOLIAGE,
        jitter_pos=0.002,
    )

    # 2. Dense dark inner shadow core (seals silhouette completely with zero hollow gaps)
    u_core = rng.random(n_core).astype(np.float32)
    t_core = 1.0 - np.power(1.0 - u_core * 0.99, 0.58)
    y_core = y_min + (y_max - y_min - 0.03) * t_core
    th_core = rng.uniform(0.0, 2.0 * math.pi, size=n_core).astype(np.float32)
    r_env_c = _conifer_radius(
        y_core, th_core, base_radius, y_min, y_max, n_tiers, n_lobes, lobe_amp, tier_amp, taper_power
    )
    r_frac_c = rng.uniform(0.12, 0.72, size=n_core).astype(np.float32)
    r_core = r_env_c * r_frac_c
    c_core = np.stack([r_core * np.cos(th_core), y_core, r_core * np.sin(th_core)], axis=1)
    spire_shrink_c = 1.0 - 0.30 * t_core
    s_core = rng.uniform(core_size_range[0], core_size_range[1], size=n_core).astype(np.float32) * spire_shrink_c
    col_core = np.broadcast_to(core_color, (n_core, 3)).copy()
    col_core += rng.uniform(-0.018, 0.018, size=(n_core, 3)).astype(np.float32)
    # Base core reveals in 0.02..0.12; upper core sweeps cleanly up to 0.62 ahead of outer foliage
    rev_core = np.clip(
        0.02 + 0.54 * t_core + 0.06 * r_frac_c + rng.uniform(-0.025, 0.025, size=n_core),
        0.01,
        0.64,
    ).astype(np.float32)
    batch.add(c_core, s_core, col_core, core_emissive, rev_core, KIND_FOLIAGE)

    # 3. Delicate high-resolution micro-voxel outer foliage shell (0.58x finer than blocky cubes!)
    u_fol = rng.random(n_foliage).astype(np.float32)
    t_fol = 1.0 - np.sqrt(1.0 - u_fol * 0.994)
    y_fol = y_min + (y_max - y_min) * t_fol
    th_fol = rng.uniform(0.0, 2.0 * math.pi, size=n_foliage).astype(np.float32)
    r_env = _conifer_radius(
        y_fol, th_fol, base_radius, y_min, y_max, n_tiers, n_lobes, lobe_amp, tier_amp, taper_power
    )
    shell_f = rng.uniform(0.70, 1.04, size=n_foliage).astype(np.float32)
    r_fol = r_env * shell_f

    tier_phase = (t_fol * n_tiers) % 1.0
    droop_y = -0.012 * np.maximum(shell_f - 0.78, 0.0) * (1.0 - tier_phase) * (1.0 - 0.5 * t_fol)
    y_fol_adj = np.clip(y_fol + droop_y, y_min * 0.62, y_max)

    c_fol = np.stack([r_fol * np.cos(th_fol), y_fol_adj, r_fol * np.sin(th_fol)], axis=1)
    spire_shrink = 1.0 - 0.24 * t_fol
    s_fol = rng.uniform(size_range[0], size_range[1], size=n_foliage).astype(np.float32) * spire_shrink

    if vertical_blend and tip_palette is not None:
        base_cols = _palette_sample(rng, foliage_palette, foliage_weights, n_foliage, jitter=0.028)
        top_cols = _palette_sample(rng, tip_palette, None, n_foliage, jitter=0.028)
        mix = np.clip(
            0.60 * t_fol + 0.44 * np.clip((shell_f - 0.76) / 0.28, 0.0, 1.0)
            + rng.uniform(-0.16, 0.16, size=n_foliage),
            0.0,
            1.0,
        ).astype(np.float32)[:, None]
        col_fol = base_cols * (1.0 - mix) + top_cols * mix
    else:
        col_fol = _palette_sample(rng, foliage_palette, foliage_weights, n_foliage, jitter=0.032)
        if tip_palette is not None:
            tip_mask = (shell_f > 0.94) & (rng.random(n_foliage) < 0.40)
            if np.any(tip_mask):
                col_fol[tip_mask] = _palette_sample(rng, tip_palette, None, int(np.sum(tip_mask)), jitter=0.028)

    shade = (0.82 + 0.26 * np.clip((shell_f - 0.70) / 0.34, 0.0, 1.0)).astype(np.float32)[:, None]
    col_fol = np.clip(col_fol * shade, 0.0, 1.0)

    em_fol = rng.uniform(foliage_emissive_range[0], foliage_emissive_range[1], size=n_foliage).astype(np.float32)
    # Layered bottom-to-top + inner-to-outer strictly mapped to 0.12..0.74
    radial_norm = np.clip((shell_f - 0.70) / 0.34, 0.0, 1.0)
    rev_fol = np.clip(
        0.12 + 0.54 * t_fol + 0.08 * radial_norm + rng.uniform(-0.02, 0.02, size=n_foliage),
        0.12,
        0.74,
    ).astype(np.float32)

    batch.add(c_fol, s_fol, col_fol, em_fol, rev_fol, KIND_FOLIAGE)


def _add_helical_fairy_lights(
    batch: _VoxelBatch,
    rng: np.random.Generator,
    base_radius: float,
    y_min: float,
    y_max: float,
    n_spiral: int,
    n_scatter: int,
    turns: float,
    phase: float,
    palette: np.ndarray,
    n_tiers: int = 9,
    n_lobes: int = 7,
    lobe_amp: float = 0.14,
    tier_amp: float = 0.16,
    taper_power: float = 0.92,
    size_range: tuple[float, float] = (0.0068, 0.0102),
    radius_mult: float = 1.045,
    reveal_range: tuple[float, float] = (0.68, 0.94),
) -> None:
    """Delicate sparkling warm-white helical fairy-light garland sweeping smoothly bottom-to-top (0.68..0.94)."""
    t_sp = np.linspace(0.015, 0.975, n_spiral, dtype=np.float32)
    t_sp = np.clip(t_sp + rng.uniform(-0.006, 0.006, size=n_spiral).astype(np.float32), 0.01, 0.985)
    y_sp = y_min + (y_max - y_min) * t_sp
    th_sp = phase + (2.0 * math.pi * turns) * t_sp + rng.uniform(-0.05, 0.05, size=n_spiral).astype(np.float32)
    r_env = _conifer_radius(
        y_sp, th_sp, base_radius, y_min, y_max, n_tiers, n_lobes, lobe_amp, tier_amp, taper_power
    )
    sag = -0.007 * np.abs(np.sin(n_lobes * 0.5 * th_sp)) * (1.0 - 0.6 * t_sp)
    r_sp = r_env * (radius_mult + rng.uniform(-0.025, 0.04, size=n_spiral).astype(np.float32))
    c_sp = np.stack([r_sp * np.cos(th_sp), np.clip(y_sp + sag, y_min, y_max), r_sp * np.sin(th_sp)], axis=1)
    s_sp = rng.uniform(size_range[0], size_range[1], size=n_spiral).astype(np.float32)
    col_sp = _palette_sample(rng, palette, None, n_spiral, jitter=0.018)
    rev_sp = reveal_range[0] + (reveal_range[1] - reveal_range[0]) * t_sp
    batch.add(c_sp, s_sp, col_sp, 1.0, np.clip(rev_sp, reveal_range[0], reveal_range[1]), KIND_FAIRY_LIGHT)

    if n_scatter > 0:
        u_sc = rng.random(n_scatter).astype(np.float32)
        t_sc = 1.0 - np.sqrt(1.0 - u_sc * 0.98)
        y_sc = y_min + (y_max - y_min) * t_sc
        th_sc = rng.uniform(0.0, 2.0 * math.pi, size=n_scatter).astype(np.float32)
        r_env_sc = _conifer_radius(
            y_sc, th_sc, base_radius, y_min, y_max, n_tiers, n_lobes, lobe_amp, tier_amp, taper_power
        )
        r_sc = r_env_sc * rng.uniform(0.95, 1.06, size=n_scatter).astype(np.float32)
        c_sc = np.stack([r_sc * np.cos(th_sc), y_sc, r_sc * np.sin(th_sc)], axis=1)
        s_sc = rng.uniform(size_range[0] * 0.88, size_range[1] * 0.96, size=n_scatter).astype(np.float32)
        col_sc = _palette_sample(rng, palette, None, n_scatter, jitter=0.018)
        rev_sc = np.clip(
            reveal_range[0] + (reveal_range[1] - reveal_range[0]) * t_sc + 0.02,
            reveal_range[0],
            reveal_range[1],
        )
        batch.add(c_sc, s_sc, col_sc, 1.0, rev_sc, KIND_FAIRY_LIGHT)


def _add_baubles(
    batch: _VoxelBatch,
    rng: np.random.Generator,
    base_radius: float,
    y_min: float,
    y_max: float,
    n_baubles: int,
    palette: np.ndarray,
    weights: Optional[np.ndarray],
    emissive_val: float = 0.45,
    n_tiers: int = 9,
    n_lobes: int = 7,
    lobe_amp: float = 0.14,
    tier_amp: float = 0.16,
    taper_power: float = 0.92,
    size_range: tuple[float, float] = (0.0115, 0.0165),
) -> None:
    """Place crisp jewel-like bauble micro-cubes nestled across outer conifer boughs (reveal 0.22..0.74)."""
    if n_baubles <= 0:
        return
    u = rng.random(n_baubles).astype(np.float32)
    t = 1.0 - np.sqrt(1.0 - u * 0.95)
    t = np.clip(t * 0.93 + 0.02, 0.02, 0.95)
    y = y_min + (y_max - y_min) * t
    th = rng.uniform(0.0, 2.0 * math.pi, size=n_baubles).astype(np.float32)
    r_env = _conifer_radius(
        y, th, base_radius, y_min, y_max, n_tiers, n_lobes, lobe_amp, tier_amp, taper_power
    )
    r = r_env * rng.uniform(0.95, 1.05, size=n_baubles).astype(np.float32)
    c = np.stack([r * np.cos(th), y, r * np.sin(th)], axis=1)
    s = rng.uniform(size_range[0], size_range[1], size=n_baubles).astype(np.float32) * (1.0 - 0.18 * t)
    col = _palette_sample(rng, palette, weights, n_baubles, jitter=0.025)
    rev = np.clip(0.22 + 0.50 * t + rng.uniform(-0.02, 0.02, size=n_baubles), 0.18, 0.74)
    batch.add(c, s, col, emissive_val, rev, KIND_ORNAMENT)


def _conifer_hud_boxes(base_radius: float, top_y: float = 1.0) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """4 crisp localized 3D CAD tracking boxes anchored to key architectural zones (matching S1/S4)."""
    r = base_radius
    return [
        # Lower-right eave & gift zone
        (
            np.array([0.08, 0.04, -r * 0.34], dtype=np.float32),
            np.array([r * 1.02, 0.27 * top_y, r * 0.52], dtype=np.float32),
            0.14,
        ),
        # Mid-left branch cluster
        (
            np.array([-r * 0.86, 0.30 * top_y, -r * 0.36], dtype=np.float32),
            np.array([-0.06, 0.56 * top_y, r * 0.36], dtype=np.float32),
            0.34,
        ),
        # Upper-right crown spire segment
        (
            np.array([0.00, 0.56 * top_y, -r * 0.28], dtype=np.float32),
            np.array([r * 0.52, 0.80 * top_y, r * 0.30], dtype=np.float32),
            0.54,
        ),
        # Slender glowing vertical mast / top star spire (matches S4 #275!)
        (
            np.array([-0.10, 0.74 * top_y, -0.10], dtype=np.float32),
            np.array([0.10, 1.07 * top_y, 0.10], dtype=np.float32),
            0.70,
        ),
    ]


# ---------------------------------------------------------------------------
# Individual Archetype Builders
# ---------------------------------------------------------------------------

def _build_christmas_pine(rng: np.random.Generator, gifts: int) -> VoxelModel:
    batch = _VoxelBatch()
    base_r = 0.355
    phase = float(rng.uniform(0.0, 2.0 * math.pi))

    pine_pal = np.array(
        [
            [0.10, 0.34, 0.15],  # classic pine green
            [0.07, 0.24, 0.11],  # deep forest
            [0.15, 0.43, 0.20],  # vibrant emerald
            [0.12, 0.36, 0.18],  # rich spruce
            [0.21, 0.48, 0.24],  # bright needle highlight
        ],
        dtype=np.float32,
    )
    pine_w = np.array([0.30, 0.24, 0.20, 0.18, 0.08], dtype=np.float32)
    tip_pal = np.array(
        [[0.28, 0.52, 0.28], [0.42, 0.60, 0.38], [0.58, 0.68, 0.52]], dtype=np.float32
    )

    _add_conifer_core_and_foliage(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.055,
        y_max=0.985,
        n_core=960,
        n_foliage=3250,
        core_color=np.array([0.04, 0.13, 0.07], dtype=np.float32),
        foliage_palette=pine_pal,
        foliage_weights=pine_w,
        tip_palette=tip_pal,
        n_tiers=9,
        n_lobes=7,
        lobe_amp=0.14,
        tier_amp=0.17,
        taper_power=0.92,
        core_emissive=0.04,
        foliage_emissive_range=(0.08, 0.18),
        size_range=(0.0108, 0.0165),
        core_size_range=(0.0190, 0.0255),
    )

    bauble_pal = np.array(
        [
            [0.96, 0.10, 0.14],  # vivid crimson red
            [0.85, 0.06, 0.10],  # deep ruby red
            [1.00, 0.80, 0.18],  # rich festive gold
            [1.00, 0.89, 0.36],  # luminous warm gold
        ],
        dtype=np.float32,
    )
    bauble_w = np.array([0.36, 0.20, 0.28, 0.16], dtype=np.float32)
    _add_baubles(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.07,
        y_max=0.96,
        n_baubles=380,
        palette=bauble_pal,
        weights=bauble_w,
        emissive_val=0.58,
        n_tiers=9,
        n_lobes=7,
        size_range=(0.0128, 0.0180),
    )

    light_pal = np.array(
        [
            [1.00, 0.96, 0.82],
            [1.00, 0.91, 0.64],
            [1.00, 0.98, 0.90],
            [1.00, 0.84, 0.44],
        ],
        dtype=np.float32,
    )
    _add_helical_fairy_lights(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.065,
        y_max=0.975,
        n_spiral=520,
        n_scatter=160,
        turns=5.6,
        phase=phase,
        palette=light_pal,
        n_tiers=9,
        n_lobes=7,
        size_range=(0.0068, 0.0102),
        reveal_range=(0.68, 0.94),
    )

    star_pos = _add_crown_star(batch, center_y=1.03, outer_r=0.088, rng=rng, voxel_size=0.0086)
    _add_gift_boxes(batch, gifts, base_radius=base_r, rng=rng, style="classic")

    ribs = _build_pagoda_ribs(base_radius=base_r, top_y=0.95, n_tiers=6, n_spokes=8, phase=phase)
    hud = _conifer_hud_boxes(base_r, top_y=1.0)
    spiral = _build_spiral_curve(base_r, y_start=0.03, y_end=1.01, turns=3.5, phase=phase)
    return batch.finalize("christmas_pine", ribs, hud, star_pos, spiral)


def _build_red_ribbon_tree(rng: np.random.Generator, gifts: int) -> VoxelModel:
    batch = _VoxelBatch()
    base_r = 0.335  # Lush grand hero conifer silhouette with bold crimson+gold ribbons
    phase = float(rng.uniform(0.0, 2.0 * math.pi))

    spruce_pal = np.array(
        [
            [0.07, 0.25, 0.12],
            [0.05, 0.19, 0.09],
            [0.11, 0.34, 0.17],
            [0.15, 0.38, 0.20],
        ],
        dtype=np.float32,
    )
    spruce_w = np.array([0.34, 0.28, 0.24, 0.14], dtype=np.float32)

    _add_conifer_core_and_foliage(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.045,
        y_max=0.985,
        n_core=840,
        n_foliage=2550,
        core_color=np.array([0.04, 0.11, 0.06], dtype=np.float32),
        foliage_palette=spruce_pal,
        foliage_weights=spruce_w,
        tip_palette=None,
        n_tiers=10,
        n_lobes=8,
        lobe_amp=0.10,
        tier_amp=0.12,
        taper_power=0.95,
        core_emissive=0.02,
        foliage_emissive_range=(0.04, 0.10),
        size_range=(0.0088, 0.0138),
        core_size_range=(0.0165, 0.0220),
    )

    # Fine high-res crimson-red & champagne-gold double-helical 3D voxel ribbon (reveal 0.20..0.74)
    red_rib_pal = np.array(
        [[0.92, 0.10, 0.14], [0.82, 0.07, 0.11], [0.98, 0.17, 0.19]], dtype=np.float32
    )
    gold_trim_pal = np.array(
        [[0.98, 0.82, 0.38], [1.00, 0.89, 0.54]], dtype=np.float32
    )

    turns_rib = 5.0
    n_steps = 220
    t_rib = np.linspace(0.02, 0.96, n_steps, dtype=np.float32)

    for strand_idx, (ang_off, band_offsets, is_primary) in enumerate(
        [
            (0.0, (-0.013, -0.004, 0.004, 0.013), True),
            (math.pi, (-0.007, 0.004), False),
        ]
    ):
        for bi, dy in enumerate(band_offsets):
            y_b = np.clip(0.045 + 0.94 * t_rib + dy * (1.0 - 0.35 * t_rib), 0.045, 0.98)
            th_b = phase + ang_off + (2.0 * math.pi * turns_rib) * t_rib
            r_env = _conifer_radius(
                y_b, th_b, base_r, 0.045, 0.985, 10, 8, 0.10, 0.12, 0.95
            )
            r_b = r_env * (1.055 if is_primary else 1.038)
            pts_b = np.stack([r_b * np.cos(th_b), y_b, r_b * np.sin(th_b)], axis=1)
            is_edge = (bi == len(band_offsets) - 1) and (strand_idx == 0 or not is_primary)
            if is_edge:
                cols_b = _palette_sample(rng, gold_trim_pal, None, n_steps, jitter=0.018)
                sz_b = np.full(n_steps, 0.0086, dtype=np.float32) * (1.0 - 0.22 * t_rib)
                em_b = 0.60
            else:
                cols_b = _palette_sample(rng, red_rib_pal, None, n_steps, jitter=0.025)
                sz_b = rng.uniform(0.0098, 0.0132, size=n_steps).astype(np.float32) * (1.0 - 0.22 * t_rib)
                em_b = 0.55
            rev_b = np.clip(0.20 + 0.54 * t_rib, 0.20, 0.74)
            batch.add(pts_b, sz_b, cols_b, em_b, rev_b, KIND_ORNAMENT)

    bauble_pal = np.array(
        [[0.94, 0.12, 0.16], [0.99, 0.80, 0.32], [1.0, 0.92, 0.66]], dtype=np.float32
    )
    _add_baubles(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.06,
        y_max=0.95,
        n_baubles=160,
        palette=bauble_pal,
        weights=np.array([0.45, 0.35, 0.20], dtype=np.float32),
        emissive_val=0.52,
        n_tiers=10,
        n_lobes=8,
        lobe_amp=0.10,
        tier_amp=0.12,
        taper_power=0.95,
        size_range=(0.011, 0.0155),
    )

    pearl_pal = np.array(
        [[1.00, 0.98, 0.92], [1.00, 0.95, 0.80], [1.00, 0.89, 0.64]], dtype=np.float32
    )
    _add_helical_fairy_lights(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.055,
        y_max=0.975,
        n_spiral=480,
        n_scatter=140,
        turns=turns_rib,
        phase=phase + 0.35,
        palette=pearl_pal,
        n_tiers=10,
        n_lobes=8,
        lobe_amp=0.10,
        tier_amp=0.12,
        taper_power=0.95,
        size_range=(0.0066, 0.0098),
        radius_mult=1.08,
        reveal_range=(0.68, 0.94),
    )

    star_pos = _add_crown_star(batch, center_y=1.03, outer_r=0.086, rng=rng, voxel_size=0.0086)
    _add_gift_boxes(batch, gifts, base_radius=base_r, rng=rng, style="classic")

    ribs = _build_pagoda_ribs(base_radius=base_r, top_y=0.95, n_tiers=6, n_spokes=8, phase=phase)
    hud = _conifer_hud_boxes(base_r, top_y=1.0)
    spiral = _build_spiral_curve(base_r, y_start=0.03, y_end=1.01, turns=3.6, phase=phase)
    return batch.finalize("red_ribbon_tree", ribs, hud, star_pos, spiral)


def _build_champagne_tree(rng: np.random.Generator, gifts: int) -> VoxelModel:
    batch = _VoxelBatch()
    base_r = 0.370  # Opulent luxury gold-emerald crystal conifer (high contrast even on bright indoor walls!)
    phase = float(rng.uniform(0.0, 2.0 * math.pi))

    sage_pal = np.array(
        [
            [0.12, 0.27, 0.22],
            [0.18, 0.35, 0.28],
            [0.26, 0.42, 0.33],
            [0.10, 0.21, 0.18],
        ],
        dtype=np.float32,
    )
    sage_w = np.array([0.32, 0.32, 0.20, 0.16], dtype=np.float32)

    champagne_pal = np.array(
        [
            [0.96, 0.85, 0.48],  # rich burnished champagne gold
            [0.92, 0.76, 0.34],  # deep antique gold
            [0.99, 0.92, 0.66],  # luminous warm cream-gold
            [0.84, 0.64, 0.24],  # amber bronze gold
        ],
        dtype=np.float32,
    )

    _add_conifer_core_and_foliage(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.055,
        y_max=0.985,
        n_core=960,
        n_foliage=3250,
        core_color=np.array([0.07, 0.15, 0.13], dtype=np.float32),
        foliage_palette=sage_pal,
        foliage_weights=sage_w,
        tip_palette=champagne_pal,
        n_tiers=9,
        n_lobes=8,
        lobe_amp=0.14,
        tier_amp=0.16,
        taper_power=0.88,
        core_emissive=0.04,
        foliage_emissive_range=(0.08, 0.22),
        size_range=(0.0108, 0.0165),
        core_size_range=(0.0190, 0.0255),
        vertical_blend=True,
    )

    orn_pal = np.array(
        [
            [0.98, 0.78, 0.26],
            [0.90, 0.16, 0.18],  # subtle ruby jewel accents for pop on bright walls
            [0.92, 0.68, 0.20],
            [1.00, 0.90, 0.56],
        ],
        dtype=np.float32,
    )
    _add_baubles(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.07,
        y_max=0.96,
        n_baubles=320,
        palette=orn_pal,
        weights=np.array([0.38, 0.20, 0.22, 0.20], dtype=np.float32),
        emissive_val=0.62,
        n_tiers=9,
        n_lobes=8,
        taper_power=0.88,
        size_range=(0.0128, 0.0178),
    )

    gold_lights = np.array(
        [
            [1.00, 0.95, 0.78],
            [1.00, 0.88, 0.56],
            [1.00, 0.99, 0.92],
            [0.98, 0.82, 0.42],
        ],
        dtype=np.float32,
    )
    _add_helical_fairy_lights(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.06,
        y_max=0.98,
        n_spiral=580,
        n_scatter=180,
        turns=5.8,
        phase=phase,
        palette=gold_lights,
        n_tiers=9,
        n_lobes=8,
        taper_power=0.88,
        size_range=(0.0068, 0.0104),
        reveal_range=(0.68, 0.94),
    )

    star_pos = _add_crown_star(batch, center_y=1.03, outer_r=0.074, rng=rng, voxel_size=0.0080)
    _add_gift_boxes(batch, gifts, base_radius=base_r, rng=rng, style="champagne")

    ribs = _build_pagoda_ribs(base_radius=base_r, top_y=0.95, n_tiers=6, n_spokes=8, phase=phase)
    hud = _conifer_hud_boxes(base_r, top_y=1.0)
    spiral = _build_spiral_curve(base_r, y_start=0.03, y_end=1.01, turns=3.5, phase=phase)
    return batch.finalize("champagne_tree", ribs, hud, star_pos, spiral)


def _build_cyan_bonsai(rng: np.random.Generator) -> VoxelModel:
    """Gnarled dark-teal S-curved bonsai trunk splitting into glowing cyan/aqua/mint horizontal cloud pads."""
    batch = _VoxelBatch()
    mirror = 1.0 if rng.random() > 0.35 else -1.0

    s_t = np.linspace(0.0, 1.0, 26, dtype=np.float32)
    trunk_x = mirror * (-0.08 * np.sin(s_t * math.pi * 1.45) + 0.06 * s_t - 0.04 * (1.0 - s_t))
    trunk_y = 0.015 + 0.56 * np.power(s_t, 0.92)
    trunk_z = 0.045 * np.sin(s_t * math.pi * 1.2)
    trunk_pts = np.stack([trunk_x, trunk_y, trunk_z], axis=1)
    trunk_r = 0.056 * np.power(1.0 - 0.58 * s_t, 1.15) + 0.012 * np.exp(-s_t * 7.0)

    trunk_pal = np.array(
        [
            [0.08, 0.32, 0.34],
            [0.12, 0.44, 0.44],
            [0.06, 0.24, 0.27],
            [0.16, 0.52, 0.50],
        ],
        dtype=np.float32,
    )
    _add_voxel_tube(
        batch,
        trunk_pts,
        trunk_r,
        voxel_step=0.019,
        palette=trunk_pal,
        weights=np.array([0.34, 0.28, 0.22, 0.16], dtype=np.float32),
        emissive_range=(0.18, 0.34),
        reveal_range=(0.0, 0.24),
        rng=rng,
        kind=KIND_FOLIAGE,
    )

    limb_specs = [
        (11, np.array([-0.30 * mirror, 0.46, 0.10], dtype=np.float32), (0.165, 0.062, 0.135), 480, 0.26),
        (14, np.array([0.29 * mirror, 0.43, 0.09], dtype=np.float32), (0.155, 0.058, 0.125), 430, 0.32),
        (16, np.array([-0.14 * mirror, 0.58, -0.18], dtype=np.float32), (0.155, 0.060, 0.130), 420, 0.38),
        (19, np.array([0.21 * mirror, 0.66, -0.07], dtype=np.float32), (0.170, 0.066, 0.140), 480, 0.46),
        (22, np.array([-0.22 * mirror, 0.72, 0.06], dtype=np.float32), (0.145, 0.058, 0.125), 400, 0.52),
        (25, np.array([0.02 * mirror, 0.87, -0.02], dtype=np.float32), (0.185, 0.074, 0.155), 540, 0.58),
        (24, np.array([0.13 * mirror, 0.80, 0.14], dtype=np.float32), (0.120, 0.050, 0.105), 320, 0.62),
    ]

    rib_list: list[np.ndarray] = [_polyline_segments(trunk_pts[::2])]

    cyan_bright = np.array(
        [
            [0.24, 0.96, 0.93],
            [0.42, 0.99, 0.95],
            [0.62, 1.00, 0.91],
            [0.14, 0.86, 0.88],
        ],
        dtype=np.float32,
    )
    cyan_under = np.array(
        [[0.08, 0.50, 0.54], [0.11, 0.62, 0.64], [0.06, 0.38, 0.44]], dtype=np.float32
    )
    glint_pal = np.array([[0.82, 1.00, 0.98], [0.95, 1.00, 1.00]], dtype=np.float32)

    for idx_t, tip, (rx, ry, rz), n_pad, rev0 in limb_specs:
        p_start = trunk_pts[idx_t]
        p_end = tip.copy()
        p_end[1] -= ry * 0.45
        p_ctrl = 0.5 * (p_start + p_end) + np.array([0.0, 0.045, 0.0], dtype=np.float32)

        bt = np.linspace(0.0, 1.0, 11, dtype=np.float32)[:, None]
        b_pts = (1.0 - bt) ** 2 * p_start + 2.0 * (1.0 - bt) * bt * p_ctrl + (bt ** 2) * p_end
        b_rad = np.linspace(trunk_r[idx_t] * 0.75, 0.012, 11, dtype=np.float32)

        _add_voxel_tube(
            batch,
            b_pts,
            b_rad,
            voxel_step=0.017,
            palette=trunk_pal,
            weights=None,
            emissive_range=(0.20, 0.36),
            reveal_range=(max(0.10, rev0 - 0.12), rev0 + 0.06),
            rng=rng,
            kind=KIND_FOLIAGE,
        )
        rib_list.append(_polyline_segments(b_pts[::2]))

        ring_ang = np.linspace(0.0, 2.0 * math.pi, 13, dtype=np.float32)
        ring_pts = np.stack(
            [
                tip[0] + rx * 0.92 * np.cos(ring_ang),
                np.full_like(ring_ang, tip[1]),
                tip[2] + rz * 0.92 * np.sin(ring_ang),
            ],
            axis=1,
        )
        rib_list.append(_polyline_segments(ring_pts))

        dirs = rng.normal(size=(n_pad, 3)).astype(np.float32)
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-5)
        rad_f = np.power(rng.random(n_pad).astype(np.float32), 0.38)
        dx = dirs[:, 0] * rx * rad_f
        dz = dirs[:, 2] * rz * rad_f
        dy = dirs[:, 1] * ry * rad_f
        dy = np.where(dy < 0.0, dy * 0.55, dy * 1.15)
        lobe = 1.0 + 0.16 * np.cos(3.0 * np.arctan2(dz, dx) + idx_t)
        pad_pts = np.stack([tip[0] + dx * lobe, tip[1] + dy, tip[2] + dz * lobe], axis=1)

        pad_sz = rng.uniform(0.0115, 0.0185, size=n_pad).astype(np.float32)
        top_frac = np.clip((dy / max(ry, 1e-4) + 0.55) / 1.65, 0.0, 1.0).astype(np.float32)
        c_top = _palette_sample(rng, cyan_bright, None, n_pad, jitter=0.028)
        c_bot = _palette_sample(rng, cyan_under, None, n_pad, jitter=0.024)
        pad_cols = c_bot * (1.0 - top_frac[:, None]) + c_top * top_frac[:, None]
        pad_em = np.clip(0.55 + 0.40 * top_frac + rng.uniform(-0.04, 0.04, size=n_pad), 0.55, 0.95).astype(np.float32)
        pad_rev = np.clip(rev0 + 0.16 * rad_f + rng.uniform(-0.025, 0.025, size=n_pad), 0.16, 0.78)
        batch.add(pad_pts, pad_sz, pad_cols, pad_em, pad_rev, KIND_FOLIAGE)

        n_g = max(18, n_pad // 20)
        g_idx = rng.choice(n_pad, size=n_g, replace=False)
        g_pts = pad_pts[g_idx] + np.array([0.0, 0.010, 0.0], dtype=np.float32)
        batch.add(
            g_pts,
            rng.uniform(0.0075, 0.0115, size=n_g).astype(np.float32),
            _palette_sample(rng, glint_pal, None, n_g, jitter=0.02),
            1.0,
            np.clip(0.68 + 0.24 * (tip[1] / 0.90) + rng.uniform(-0.03, 0.03, size=n_g), 0.68, 0.94),
            KIND_FAIRY_LIGHT,
        )

    t_s = np.linspace(0.0, 1.0, 160, dtype=np.float32)
    th_s = (2.0 * math.pi * 3.2) * t_s + 0.4
    r_s = 0.40 * (0.42 + 0.68 * np.sin(t_s * math.pi * 0.88)) + 0.06
    spiral = np.stack(
        [r_s * np.cos(th_s), 0.05 + 0.92 * t_s, r_s * np.sin(th_s)], axis=1
    ).astype(np.float32)

    hud = [
        (
            np.array([0.08 * mirror if mirror > 0 else -0.35, 0.37, -0.14], dtype=np.float32),
            np.array([0.35 * mirror if mirror > 0 else -0.08, 0.62, 0.18], dtype=np.float32),
            0.34,
        ),
        (
            np.array([-0.36 if mirror > 0 else 0.06, 0.44, -0.16], dtype=np.float32),
            np.array([-0.06 if mirror > 0 else 0.36, 0.76, 0.18], dtype=np.float32),
            0.52,
        ),
        (
            np.array([-0.18, 0.74, -0.16], dtype=np.float32),
            np.array([0.20, 0.96, 0.16], dtype=np.float32),
            0.68,
        ),
    ]

    ribs = np.concatenate(rib_list, axis=0)
    return batch.finalize("cyan_bonsai", ribs, hud, None, spiral)


def _build_pink_sakura(rng: np.random.Generator) -> VoxelModel:
    """Leaning dark-bark curved voxel trunk branching into lush magenta/hot-pink/blush-white weeping blossoms."""
    batch = _VoxelBatch()
    lean = -1.0 if rng.random() > 0.3 else 1.0

    t = np.linspace(0.0, 1.0, 28, dtype=np.float32)
    tx = lean * (-0.18 + 0.28 * np.power(t, 0.85) + 0.04 * np.sin(t * math.pi * 1.6))
    ty = 0.015 + 0.64 * np.power(t, 0.92)
    tz = 0.03 * np.sin(t * math.pi * 1.4)
    trunk_pts = np.stack([tx, ty, tz], axis=1)
    trunk_r = 0.046 * (1.0 - 0.56 * t) + 0.010 * np.exp(-t * 6.0)

    bark_pal = np.array(
        [
            [0.34, 0.12, 0.22],
            [0.48, 0.16, 0.32],
            [0.24, 0.08, 0.16],
            [0.62, 0.22, 0.42],
        ],
        dtype=np.float32,
    )
    _add_voxel_tube(
        batch,
        trunk_pts,
        trunk_r,
        voxel_step=0.018,
        palette=bark_pal,
        weights=np.array([0.32, 0.30, 0.18, 0.20], dtype=np.float32),
        emissive_range=(0.18, 0.34),
        reveal_range=(0.0, 0.24),
        rng=rng,
        kind=KIND_FOLIAGE,
    )

    branch_specs = [
        (14, np.array([lean * 0.28, 0.64, 0.10], dtype=np.float32), 0.14, 0.20, 420, 0.26),
        (18, np.array([lean * -0.12, 0.72, 0.14], dtype=np.float32), 0.13, 0.22, 400, 0.34),
        (20, np.array([lean * 0.30, 0.79, -0.12], dtype=np.float32), 0.15, 0.25, 480, 0.40),
        (23, np.array([lean * -0.02, 0.87, -0.14], dtype=np.float32), 0.15, 0.22, 460, 0.48),
        (26, np.array([lean * 0.14, 0.94, 0.03], dtype=np.float32), 0.16, 0.24, 520, 0.54),
        (27, np.array([lean * -0.24, 0.82, -0.04], dtype=np.float32), 0.14, 0.26, 440, 0.46),
    ]

    sakura_pal = np.array(
        [
            [0.96, 0.24, 0.62],
            [1.00, 0.42, 0.76],
            [1.00, 0.64, 0.85],
            [1.00, 0.86, 0.94],
            [0.84, 0.16, 0.52],
        ],
        dtype=np.float32,
    )
    sakura_w = np.array([0.24, 0.28, 0.24, 0.14, 0.10], dtype=np.float32)
    glint_pal = np.array([[1.00, 0.92, 0.97], [1.00, 0.98, 1.00], [1.00, 0.74, 0.90]], dtype=np.float32)

    rib_list: list[np.ndarray] = [_polyline_segments(trunk_pts[::2])]

    for idx_t, tip, rad_c, drape_h, n_blos, rev0 in branch_specs:
        p0 = trunk_pts[idx_t]
        p_ctrl = 0.5 * (p0 + tip) + np.array([0.0, 0.08, 0.0], dtype=np.float32)
        bt = np.linspace(0.0, 1.0, 10, dtype=np.float32)[:, None]
        b_pts = (1.0 - bt) ** 2 * p0 + 2.0 * (1.0 - bt) * bt * p_ctrl + (bt ** 2) * tip
        b_rad = np.linspace(trunk_r[idx_t] * 0.72, 0.011, 10, dtype=np.float32)

        _add_voxel_tube(
            batch,
            b_pts,
            b_rad,
            voxel_step=0.015,
            palette=bark_pal,
            weights=None,
            emissive_range=(0.16, 0.30),
            reveal_range=(max(0.10, rev0 - 0.10), rev0 + 0.06),
            rng=rng,
            kind=KIND_FOLIAGE,
        )
        rib_list.append(_polyline_segments(b_pts[::2]))

        n_dome = int(n_blos * 0.58)
        dirs = rng.normal(size=(n_dome, 3)).astype(np.float32)
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-5)
        rf = np.power(rng.random(n_dome).astype(np.float32), 0.42)
        dome_pts = np.stack(
            [
                tip[0] + dirs[:, 0] * rad_c * 1.15 * rf,
                tip[1] + dirs[:, 1] * rad_c * 0.65 * rf + 0.015,
                tip[2] + dirs[:, 2] * rad_c * 1.05 * rf,
            ],
            axis=1,
        )
        dome_sz = rng.uniform(0.0105, 0.0170, size=n_dome).astype(np.float32)
        dome_col = _palette_sample(rng, sakura_pal, sakura_w, n_dome, jitter=0.028)
        dome_em = rng.uniform(0.42, 0.80, size=n_dome).astype(np.float32)
        dome_rev = np.clip(rev0 + 0.18 * rf + rng.uniform(-0.025, 0.025, size=n_dome), 0.20, 0.74)
        batch.add(dome_pts, dome_sz, dome_col, dome_em, dome_rev, KIND_FOLIAGE)

        n_curtain = n_blos - n_dome
        n_strands = 12
        per_strand = max(6, n_curtain // n_strands)
        c_pts_l: list[np.ndarray] = []
        c_u_l: list[np.ndarray] = []

        for _ in range(n_strands):
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            dist = float(rng.uniform(0.35, 1.05) * rad_c)
            sx = tip[0] + dist * math.cos(ang)
            sz = tip[2] + dist * math.sin(ang)
            sy0 = tip[1] + float(rng.uniform(-0.02, 0.03))
            strand_len = drape_h * float(rng.uniform(0.55, 1.12))
            u = np.linspace(0.0, 1.0, per_strand, dtype=np.float32)
            sway_x = 0.016 * np.sin(u * math.pi * 1.3 + ang) + rng.uniform(-0.008, 0.008, size=per_strand)
            sway_z = 0.016 * np.cos(u * math.pi * 1.1 + ang) + rng.uniform(-0.008, 0.008, size=per_strand)
            pts_s = np.stack([sx + sway_x, sy0 - strand_len * u, sz + sway_z], axis=1).astype(np.float32)
            c_pts_l.append(pts_s)
            c_u_l.append(u)

        curt_pts = np.concatenate(c_pts_l, axis=0)
        curt_u = np.concatenate(c_u_l, axis=0)
        nc = len(curt_pts)
        curt_sz = rng.uniform(0.0092, 0.0148, size=nc).astype(np.float32) * (1.0 - 0.25 * curt_u)
        curt_col = _palette_sample(rng, sakura_pal, sakura_w, nc, jitter=0.028)
        blush = np.array([1.00, 0.86, 0.94], dtype=np.float32)
        curt_col = curt_col * (1.0 - 0.35 * curt_u[:, None]) + blush * (0.35 * curt_u[:, None])
        curt_em = np.clip(0.45 + 0.38 * curt_u + rng.uniform(-0.05, 0.05, size=nc), 0.40, 0.85).astype(np.float32)
        curt_rev = np.clip(rev0 + 0.08 + 0.18 * curt_u, 0.24, 0.78).astype(np.float32)
        batch.add(curt_pts, curt_sz, curt_col, curt_em, curt_rev, KIND_FOLIAGE)

        n_glint = 34
        g_src = np.concatenate([dome_pts, curt_pts], axis=0)
        g_idx = rng.choice(len(g_src), size=min(n_glint, len(g_src)), replace=False)
        g_pts = g_src[g_idx] + rng.uniform(-0.008, 0.008, size=(len(g_idx), 3)).astype(np.float32)
        batch.add(
            g_pts,
            rng.uniform(0.0072, 0.0112, size=len(g_idx)).astype(np.float32),
            _palette_sample(rng, glint_pal, None, len(g_idx), jitter=0.02),
            1.0,
            np.clip(0.68 + rng.uniform(0.02, 0.25, size=len(g_idx)), 0.68, 0.94),
            KIND_FAIRY_LIGHT,
        )

    hud = [
        (
            np.array([min(lean * -0.26, lean * 0.02), 0.48, -0.16], dtype=np.float32),
            np.array([max(lean * -0.26, lean * 0.02), 0.76, 0.16], dtype=np.float32),
            0.30,
        ),
        (
            np.array([min(lean * 0.04, lean * 0.34), 0.58, -0.18], dtype=np.float32),
            np.array([max(lean * 0.04, lean * 0.34), 0.94, 0.16], dtype=np.float32),
            0.52,
        ),
        (
            np.array([-0.16, 0.76, -0.16], dtype=np.float32),
            np.array([0.20, 0.98, 0.15], dtype=np.float32),
            0.70,
        ),
    ]

    spiral = _build_spiral_curve(0.36, y_start=0.04, y_end=0.98, turns=3.4, phase=0.8, x_shift=lean * 0.06)
    ribs = np.concatenate(rib_list, axis=0)
    return batch.finalize("pink_sakura", ribs, hud, None, spiral)


def _build_autumn_ginkgo(rng: np.random.Generator) -> VoxelModel:
    """Slender dark trunk with golden-amber/marigold rounded voxel canopy (1,500-2,300 cubes)."""
    batch = _VoxelBatch()

    t = np.linspace(0.0, 1.0, 18, dtype=np.float32)
    tx = 0.028 * np.sin(t * math.pi * 1.1)
    ty = 0.015 + 0.53 * t
    tz = 0.018 * np.cos(t * math.pi * 0.9) - 0.018
    trunk_pts = np.stack([tx, ty, tz], axis=1)
    trunk_r = 0.036 * (1.0 - 0.52 * t) + 0.008 * np.exp(-t * 6.0)

    bark_pal = np.array(
        [[0.20, 0.12, 0.08], [0.15, 0.09, 0.06], [0.26, 0.16, 0.10]], dtype=np.float32
    )
    _add_voxel_tube(
        batch,
        trunk_pts,
        trunk_r,
        voxel_step=0.021,
        palette=bark_pal,
        weights=None,
        emissive_range=(0.03, 0.06),
        reveal_range=(0.0, 0.24),
        rng=rng,
        kind=KIND_FOLIAGE,
    )

    rib_list: list[np.ndarray] = [_polyline_segments(trunk_pts[::2])]

    lobe_specs = [
        (np.array([-0.15, 0.58, 0.08], dtype=np.float32), 0.165, 230, 0.26),
        (np.array([0.16, 0.60, 0.06], dtype=np.float32), 0.165, 230, 0.34),
        (np.array([-0.08, 0.66, -0.14], dtype=np.float32), 0.160, 220, 0.42),
        (np.array([0.10, 0.72, -0.10], dtype=np.float32), 0.155, 210, 0.48),
        (np.array([0.00, 0.82, 0.01], dtype=np.float32), 0.185, 310, 0.54),
    ]

    ginkgo_pal = np.array(
        [
            [0.98, 0.69, 0.12],
            [0.92, 0.52, 0.08],
            [1.00, 0.84, 0.24],
            [0.74, 0.38, 0.06],
            [0.99, 0.76, 0.18],
        ],
        dtype=np.float32,
    )
    ginkgo_w = np.array([0.28, 0.22, 0.22, 0.10, 0.18], dtype=np.float32)

    all_canopy: list[np.ndarray] = []
    for tip, rad, n_v, rev0 in lobe_specs:
        p0 = trunk_pts[-3]
        b_pts = np.stack([p0, 0.5 * (p0 + tip), tip], axis=0)
        _add_voxel_tube(
            batch,
            b_pts,
            np.array([0.018, 0.014, 0.010], dtype=np.float32),
            voxel_step=0.020,
            palette=bark_pal,
            weights=None,
            emissive_range=(0.04, 0.07),
            reveal_range=(0.18, rev0 + 0.05),
            rng=rng,
            kind=KIND_FOLIAGE,
        )
        rib_list.append(_polyline_segments(b_pts))

        dirs = rng.normal(size=(n_v, 3)).astype(np.float32)
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-5)
        rf = np.power(rng.random(n_v).astype(np.float32), 0.36)
        pts = np.stack(
            [
                tip[0] + dirs[:, 0] * rad * 1.05 * rf,
                tip[1] + dirs[:, 1] * rad * 0.88 * rf,
                tip[2] + dirs[:, 2] * rad * 1.02 * rf,
            ],
            axis=1,
        )
        all_canopy.append(pts)
        sz = rng.uniform(0.0125, 0.0195, size=n_v).astype(np.float32)
        col = _palette_sample(rng, ginkgo_pal, ginkgo_w, n_v, jitter=0.028)
        sun = (0.86 + 0.22 * np.clip(dirs[:, 1] * 0.5 + 0.5, 0.0, 1.0)).astype(np.float32)[:, None]
        col = np.clip(col * sun, 0.0, 1.0)
        em = np.clip(0.30 + 0.14 * rf + rng.uniform(-0.04, 0.04, size=n_v), 0.24, 0.46).astype(np.float32)
        rev = np.clip(rev0 + 0.20 * rf + rng.uniform(-0.025, 0.025, size=n_v), 0.22, 0.74)
        batch.add(pts, sz, col, em, rev, KIND_FOLIAGE)

    cat = np.concatenate(all_canopy, axis=0)
    g_idx = rng.choice(len(cat), size=90, replace=False)
    batch.add(
        cat[g_idx],
        rng.uniform(0.0085, 0.0125, size=90).astype(np.float32),
        np.full((90, 3), [1.0, 0.94, 0.62], dtype=np.float32),
        0.95,
        rng.uniform(0.68, 0.94, size=90).astype(np.float32),
        KIND_FAIRY_LIGHT,
    )

    hud = [
        (
            np.array([-0.30, 0.46, -0.24], dtype=np.float32),
            np.array([0.04, 0.76, 0.22], dtype=np.float32),
            0.35,
        ),
        (
            np.array([-0.04, 0.64, -0.20], dtype=np.float32),
            np.array([0.30, 0.96, 0.22], dtype=np.float32),
            0.60,
        ),
    ]
    spiral = _build_spiral_curve(0.34, y_start=0.03, y_end=0.98, turns=3.3, phase=1.2)
    ribs = np.concatenate(rib_list, axis=0)
    return batch.finalize("autumn_ginkgo", ribs, hud, None, spiral)


def _build_frosted_magnolia(rng: np.random.Generator) -> VoxelModel:
    """Compact low frosted-white/champagne-silver glowing voxel shrub cluster (height ~0.48)."""
    batch = _VoxelBatch()

    stem_pal = np.array(
        [[0.46, 0.44, 0.42], [0.58, 0.56, 0.52], [0.36, 0.35, 0.36]], dtype=np.float32
    )
    cluster_specs = [
        (np.array([0.00, 0.36, 0.00], dtype=np.float32), (0.145, 0.115, 0.140), 260, 0.22),
        (np.array([-0.18, 0.26, 0.09], dtype=np.float32), (0.135, 0.105, 0.125), 215, 0.30),
        (np.array([0.19, 0.28, 0.07], dtype=np.float32), (0.135, 0.105, 0.125), 215, 0.36),
        (np.array([-0.12, 0.25, -0.15], dtype=np.float32), (0.130, 0.100, 0.125), 195, 0.42),
        (np.array([0.13, 0.24, -0.14], dtype=np.float32), (0.125, 0.098, 0.120), 190, 0.48),
        (np.array([0.01, 0.17, 0.16], dtype=np.float32), (0.120, 0.090, 0.110), 175, 0.34),
    ]

    frost_pal = np.array(
        [
            [0.96, 0.97, 1.00],
            [0.94, 0.90, 0.82],
            [0.84, 0.83, 0.80],
            [0.76, 0.81, 0.88],
            [0.89, 0.84, 0.74],
        ],
        dtype=np.float32,
    )
    frost_w = np.array([0.30, 0.24, 0.20, 0.12, 0.14], dtype=np.float32)

    rib_list: list[np.ndarray] = []
    all_pts: list[np.ndarray] = []

    for tip, (rx, ry, rz), n_v, rev0 in cluster_specs:
        p0 = np.array([tip[0] * 0.12, 0.01, tip[2] * 0.12], dtype=np.float32)
        p_mid = np.array([tip[0] * 0.55, tip[1] * 0.45, tip[2] * 0.55], dtype=np.float32)
        stem_pts = np.stack([p0, p_mid, tip * np.array([1.0, 0.78, 1.0], dtype=np.float32)], axis=0)
        _add_voxel_tube(
            batch,
            stem_pts,
            np.array([0.020, 0.014, 0.010], dtype=np.float32),
            voxel_step=0.018,
            palette=stem_pal,
            weights=None,
            emissive_range=(0.14, 0.24),
            reveal_range=(0.02, 0.22),
            rng=rng,
            kind=KIND_FOLIAGE,
        )
        rib_list.append(_polyline_segments(stem_pts))

        dirs = rng.normal(size=(n_v, 3)).astype(np.float32)
        dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-5)
        rf = np.power(rng.random(n_v).astype(np.float32), 0.40)
        pts = np.stack(
            [
                tip[0] + dirs[:, 0] * rx * rf,
                np.clip(tip[1] + dirs[:, 1] * ry * rf, 0.03, 0.48),
                tip[2] + dirs[:, 2] * rz * rf,
            ],
            axis=1,
        )
        all_pts.append(pts)
        sz = rng.uniform(0.010, 0.0165, size=n_v).astype(np.float32)
        col = _palette_sample(rng, frost_pal, frost_w, n_v, jitter=0.022)
        em = np.clip(0.36 + 0.30 * rf + rng.uniform(-0.04, 0.04, size=n_v), 0.32, 0.68).astype(np.float32)
        rev = np.clip(rev0 + 0.24 * rf + rng.uniform(-0.025, 0.025, size=n_v), 0.16, 0.74)
        batch.add(pts, sz, col, em, rev, KIND_FOLIAGE)

    cat = np.concatenate(all_pts, axis=0)
    g_idx = rng.choice(len(cat), size=110, replace=False)
    batch.add(
        cat[g_idx],
        rng.uniform(0.0070, 0.0105, size=110).astype(np.float32),
        np.full((110, 3), [1.0, 0.99, 0.95], dtype=np.float32),
        1.0,
        rng.uniform(0.68, 0.94, size=110).astype(np.float32),
        KIND_FAIRY_LIGHT,
    )

    hud = [
        (
            np.array([-0.32, 0.04, -0.24], dtype=np.float32),
            np.array([0.04, 0.40, 0.24], dtype=np.float32),
            0.25,
        ),
        (
            np.array([-0.04, 0.12, -0.22], dtype=np.float32),
            np.array([0.32, 0.48, 0.24], dtype=np.float32),
            0.52,
        ),
    ]
    spiral = _build_spiral_curve(0.36, y_start=0.03, y_end=0.50, turns=3.2, phase=0.5, taper_power=0.55)
    ribs = np.concatenate(rib_list, axis=0)
    return batch.finalize("frosted_magnolia", ribs, hud, None, spiral)


def _build_mini_pine(rng: np.random.Generator, gifts: int) -> VoxelModel:
    """Compact frosted sage-green baby pine with fine micro-voxels, warm fairy lights & small golden star."""
    batch = _VoxelBatch()
    base_r = 0.325
    top_y = 0.92
    phase = float(rng.uniform(0.0, 2.0 * math.pi))

    sage_pal = np.array(
        [
            [0.24, 0.44, 0.32],
            [0.16, 0.35, 0.24],
            [0.34, 0.54, 0.42],
            [0.12, 0.28, 0.19],
        ],
        dtype=np.float32,
    )
    sage_w = np.array([0.32, 0.28, 0.22, 0.18], dtype=np.float32)
    frost_tips = np.array(
        [[0.66, 0.78, 0.72], [0.80, 0.86, 0.82], [0.54, 0.68, 0.60]], dtype=np.float32
    )

    _add_conifer_core_and_foliage(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.05,
        y_max=top_y,
        n_core=360,
        n_foliage=1220,
        core_color=np.array([0.08, 0.18, 0.13], dtype=np.float32),
        foliage_palette=sage_pal,
        foliage_weights=sage_w,
        tip_palette=frost_tips,
        n_tiers=6,
        n_lobes=6,
        lobe_amp=0.14,
        tier_amp=0.18,
        taper_power=0.88,
        core_emissive=0.04,
        foliage_emissive_range=(0.06, 0.16),
        size_range=(0.0105, 0.0158),
        core_size_range=(0.0185, 0.0245),
    )

    orn_pal = np.array(
        [[0.92, 0.18, 0.20], [0.98, 0.82, 0.38], [0.96, 0.93, 0.84]], dtype=np.float32
    )
    _add_baubles(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.07,
        y_max=top_y - 0.03,
        n_baubles=80,
        palette=orn_pal,
        weights=np.array([0.36, 0.38, 0.26], dtype=np.float32),
        emissive_val=0.45,
        n_tiers=6,
        n_lobes=6,
        taper_power=0.88,
        size_range=(0.011, 0.0155),
    )

    warm_lights = np.array(
        [[1.00, 0.94, 0.74], [1.00, 0.88, 0.56], [1.00, 0.98, 0.88]], dtype=np.float32
    )
    _add_helical_fairy_lights(
        batch,
        rng,
        base_radius=base_r,
        y_min=0.065,
        y_max=top_y - 0.01,
        n_spiral=185,
        n_scatter=50,
        turns=4.0,
        phase=phase,
        palette=warm_lights,
        n_tiers=6,
        n_lobes=6,
        taper_power=0.88,
        size_range=(0.0070, 0.0105),
        reveal_range=(0.68, 0.94),
    )

    star_pos = _add_crown_star(batch, center_y=top_y + 0.042, outer_r=0.056, rng=rng, voxel_size=0.0076)
    _add_gift_boxes(batch, gifts, base_radius=base_r, rng=rng, style="classic")

    ribs = _build_pagoda_ribs(base_radius=base_r, top_y=top_y - 0.02, n_tiers=4, n_spokes=6, phase=phase)
    hud = _conifer_hud_boxes(base_r, top_y=top_y)[:3]
    spiral = _build_spiral_curve(base_r, y_start=0.03, y_end=top_y + 0.02, turns=3.4, phase=phase)
    return batch.finalize("mini_pine", ribs, hud, star_pos, spiral)


# ---------------------------------------------------------------------------
# Public Cached Factory
# ---------------------------------------------------------------------------

@lru_cache(maxsize=64)
def build_archetype(name: str, seed: int = 42, gifts: int = 0) -> VoxelModel:
    """Build (or retrieve from LRU cache) a procedural 3D `VoxelModel` for `name`.

    Args:
        name: One of `SUPPORTED_ARCHETYPES`.
        seed: Deterministic RNG seed controlling natural organic variation.
        gifts: Number of 3D voxel gift boxes to place around tree base (used by conifers).

    Returns:
        `VoxelModel` containing contiguous float32/uint8 geometry and AR metadata.
    """
    if name not in SUPPORTED_ARCHETYPES:
        raise ValueError(
            f"Unsupported archetype {name!r}. Supported: {', '.join(SUPPORTED_ARCHETYPES)}"
        )

    seed_int = int(seed)
    gifts_int = max(0, int(gifts))
    arch_salt = SUPPORTED_ARCHETYPES.index(name) * 10007
    rng = np.random.default_rng((seed_int ^ arch_salt) & 0xFFFFFFFF)

    if name == "christmas_pine":
        return _build_christmas_pine(rng, gifts_int)
    if name == "red_ribbon_tree":
        return _build_red_ribbon_tree(rng, gifts_int)
    if name == "champagne_tree":
        return _build_champagne_tree(rng, gifts_int)
    if name == "cyan_bonsai":
        return _build_cyan_bonsai(rng)
    if name == "pink_sakura":
        return _build_pink_sakura(rng)
    if name == "autumn_ginkgo":
        return _build_autumn_ginkgo(rng)
    if name == "frosted_magnolia":
        return _build_frosted_magnolia(rng)
    if name == "mini_pine":
        return _build_mini_pine(rng, gifts_int)

    raise ValueError(f"Unhandled archetype {name!r}")


__all__ = [
    "SUPPORTED_ARCHETYPES",
    "KIND_FOLIAGE",
    "KIND_ORNAMENT",
    "KIND_FAIRY_LIGHT",
    "KIND_STAR",
    "KIND_GIFT_BOX",
    "KIND_GIFT_RIBBON",
    "VoxelModel",
    "build_archetype",
]
