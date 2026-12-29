"""Configuration dataclasses, canvas sizing, CV-assisted suitable-spot randomized anchor placement,
and beat-locked timeline builders for `voxel-vibe-christmas`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
import re
import secrets
from typing import Any, Optional

import cv2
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

CHRISTMAS_HERO_ARCHETYPES: tuple[str, ...] = (
    "christmas_pine",
    "red_ribbon_tree",
    "champagne_tree",
)

ALL_HERO_ARCHETYPES: tuple[str, ...] = (
    "christmas_pine",
    "red_ribbon_tree",
    "champagne_tree",
    "pink_sakura",
    "cyan_bonsai",
    "autumn_ginkgo",
)

SUPPORTED_PRESETS: tuple[str, ...] = (
    "festive_full",
    "christmas_pure",
    "sakura_night",
    "cyber_bonsai",
)

SUPPORTED_AUDIO_MODES: tuple[str, ...] = (
    "reference",
    "bgm",
    "sfx",
    "original",
    "mix",
    "mute",
)

# Exact verified Douyin 7722839311258832137 reference timeline (21.00s @ 147.66 BPM)
REF_DURATION_SEC = 21.0
REF_BPM = 147.66
REF_COLD_OPEN_END = 0.28
REF_SCENE_BOUNDS: list[tuple[str, float, float]] = [
    ("plaza", 0.28, 3.40),
    ("bonsai", 3.40, 7.04),
    ("sakura", 7.04, 10.08),
    ("facade", 10.08, 15.80),
    ("finale", 15.80, 21.00),
]
# Half-beat (~0.20s) rapid flashback strobe during Scene 4: Sakura(2) -> Bonsai(1) -> Plaza(0)
REF_FLASHBACK_CLIPS: list[tuple[float, float, int]] = [
    (13.76, 13.96, 2),
    (13.96, 14.16, 1),
    (14.16, 14.36, 0),
]
REF_MATRIX_OUTRO_DUR = 1.80
SINGLE_DEFAULT_DURATION = 5.0
SINGLE_MATRIX_DEFAULT_DURATION = 6.8
SINGLE_REFERENCE_SLICE_OFFSET = 0.0  # Start at 0.00s; trimmed & faded to natural video/photo duration


@dataclass
class AnchorSpec:
    x: float
    y: float
    scale: float
    archetype: str
    spawn_t: float
    grow_dur: float = 1.4
    gifts: int = 0
    yaw: float = 0.0
    hud_ids: list[str] = field(default_factory=list)
    seed: int = 42
    show_ribs: bool = True
    show_star: bool = True
    reflection_strength: float = 0.55
    depth_z: float = 1.0
    comet_from: Optional[tuple[float, float]] = None
    pitch_deg: float = 0.0
    horizon_y: float = 0.50


@dataclass
class NeonStripSpec:
    p0: tuple[float, float]
    p1: tuple[float, float]
    color_a: tuple[float, float, float]
    color_b: tuple[float, float, float]
    phase: float
    width_px: float = 4.0


@dataclass
class SceneSpec:
    index: int
    source_path: str
    is_video: bool
    start_t: float
    end_t: float
    preset: str
    role: str  # "plaza"|"bonsai"|"sakura"|"facade"|"finale"|"single"
    anchors: list[AnchorSpec]
    neon_strips: list[NeonStripSpec] = field(default_factory=list)
    bouncing_ball: bool = False
    tilt_up_intro: bool = False
    petals: str = "none"
    grade_strength: float = 0.72
    outgoing_comet: Optional[dict] = None
    incoming_comet: Optional[dict] = None
    horizon_y: float = 0.50
    vp_x: float = 0.50
    camera_pitch_deg: float = 0.0
    content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)


@dataclass
class RenderConfig:
    inputs: list[str]
    out_mp4: str
    qa_path: Optional[str]
    width: int
    height: int
    fps: int
    mode: str  # "montage"|"single"
    duration: float
    audio_mode: str  # "reference"|"bgm"|"sfx"|"original"|"mix"|"mute"
    bgm_path: Optional[str]
    bgm_volume: float
    sfx_volume: float
    crf: int
    preset: str  # "festive_full"|"christmas_pure"|"sakura_night"|"cyber_bonsai"
    archetype: Optional[str]
    cold_open: bool
    flashback: bool
    matrix_outro: bool
    matrix_outro_dur: float
    grade_strength: float
    seed: int
    scenes: list[SceneSpec]
    beats: list[float]
    bpm: float
    flashback_clips: list[tuple[float, float, int]]
    multi_tree: bool = False


def reference_slice_offset(mode: str, duration: float, audio_mode: str = "reference") -> float:
    """Return start offset (sec) into assets/reference.m4a for synchronized slicing."""
    if audio_mode != "reference":
        return 0.0
    if mode == "single" and duration <= 16.5:
        return SINGLE_REFERENCE_SLICE_OFFSET
    return 0.0


def _make_even(val: float, minimum: int = 64) -> int:
    return max(minimum, (int(round(val)) // 2) * 2)


def resolve_canvas_size(
    aspect: str,
    probed_inputs: list[dict],
    max_size: int = 1920,
) -> tuple[int, int]:
    """Resolve even (width, height) output canvas dimensions from aspect spec & probed inputs."""
    spec = (aspect or "auto").strip().lower()
    cap = max(256, int(max_size)) if max_size and max_size > 0 else 4096

    if spec == "auto":
        # Adaptive zero-crop canvas: preserve primary input's exact native aspect ratio!
        if probed_inputs:
            src_w = max(64, int(probed_inputs[0].get("width", 1920)))
            src_h = max(64, int(probed_inputs[0].get("height", 1080)))
            long_src = max(src_w, src_h)
            if long_src < 720:
                s_up = 960.0 / float(long_src)
                base_w, base_h = src_w * s_up, src_h * s_up
            else:
                base_w, base_h = float(src_w), float(src_h)
        else:
            base_w, base_h = (1920.0, 1080.0)
    elif spec in ("16:9", "landscape"):
        base_w, base_h = (1920, 1080)
    elif spec in ("9:16", "portrait", "vertical"):
        base_w, base_h = (1080, 1920)
    elif spec in ("1.89:1", "2036:1080", "2036x1080", "cinematic", "reference"):
        if max_size in (0, 1920) or max_size >= 2036:
            return (2036, 1080)
        base_w, base_h = (2036, 1080)
    elif spec == "3:4":
        base_w, base_h = (1080, 1440)
    elif spec == "4:3":
        base_w, base_h = (1440, 1080)
    elif spec in ("1:1", "square"):
        base_w, base_h = (1080, 1080)
    elif spec in ("original", "keep", "source"):
        if probed_inputs:
            base_w = max(64, int(probed_inputs[0].get("width", 1920)))
            base_h = max(64, int(probed_inputs[0].get("height", 1080)))
        else:
            base_w, base_h = (1920, 1080)
    else:
        m_ratio = re.match(r"^(\d+(?:\.\d+)?)\s*[:/]\s*(\d+(?:\.\d+)?)$", spec)
        m_dims = re.match(r"^(\d+)\s*[xX]\s*(\d+)$", spec)
        if m_dims:
            base_w, base_h = int(m_dims.group(1)), int(m_dims.group(2))
        elif m_ratio:
            rw, rh = float(m_ratio.group(1)), float(m_ratio.group(2))
            if rw <= 0 or rh <= 0:
                raise ValueError(f"Invalid aspect ratio: {aspect!r}")
            if rw >= rh:
                base_w = min(cap, 1920)
                base_h = base_w * (rh / rw)
            else:
                base_h = min(cap, 1920)
                base_w = base_h * (rw / rh)
        else:
            raise ValueError(
                f"Unsupported aspect {aspect!r}. Use auto, 16:9, 9:16, 1.89:1, 3:4, 1:1, or original."
            )

    long_edge = max(base_w, base_h)
    if long_edge > cap:
        s = cap / float(long_edge)
        base_w *= s
        base_h *= s

    return _make_even(base_w), _make_even(base_h)


def _detect_face_regions_norm(small_rgb: np.ndarray, gray_small: np.ndarray) -> list[tuple[float, float, float, float]]:
    """Pure OpenCV-5/NumPy skin-blob face detector (upper 65% of frame, fair-to-deep skin tones).

    Returns normalized `(x1, y1, x2, y2)` bounding boxes of compact face-like regions so
    tree placement strongly avoids occluding human faces and upper torsos.
    """
    ah, aw = gray_small.shape[:2]
    ycrcb = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2YCrCb)
    y_ch = ycrcb[:, :, 0]
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    r = small_rgb[:, :, 0].astype(np.int16)
    g = small_rgb[:, :, 1].astype(np.int16)
    b = small_rgb[:, :, 2].astype(np.int16)

    # Broadened skin range catching warm/deep skin AND bright flash-lit fair skin (excludes dark warm night sky)
    skin = (
        (y_ch >= 82)
        & (cr >= 131)
        & (cr <= 178)
        & (cb >= 76)
        & (cb <= 133)
        & ((r - b) >= 6)
        & ((r - g) >= -4)
    ).astype(np.uint8)

    # Restrict primary face search to upper 66% of frame where portrait heads live
    skin[int(round(ah * 0.66)) :, :] = 0
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, k)

    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(skin, connectivity=8)
    frame_area = float(aw * ah)
    faces: list[tuple[float, float, float, float]] = []
    for lbl in range(1, n_labels):
        fx, fy, fw, fh, area = [int(v) for v in stats[lbl]]
        area_frac = area / max(1.0, frame_area)
        aspect = fw / float(max(1, fh))
        fill = area / float(max(1, fw * fh))
        # Compact head/face-sized blob (not sky haze touching top margin)
        if (
            0.007 <= area_frac <= 0.22
            and 0.42 <= aspect <= 1.75
            and fill >= 0.40
            and fy > int(ah * 0.02)
            and fh <= int(ah * 0.44)
        ):
            faces.append((fx / float(aw), fy / float(ah), (fx + fw) / float(aw), (fy + fh) / float(ah)))
    return faces


def _box_iou_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Fraction of box `b` covered by box `a` (in 0..1)."""
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_b = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return float(min(1.0, inter / area_b))


def estimate_scene_perspective(
    frame_rgb: Optional[np.ndarray],
    fov_y_deg: float = 38.0,
    content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    depth_map: Optional[np.ndarray] = None,
    plane_map: Optional[np.ndarray] = None,
) -> dict[str, float]:
    """Estimate scene optical horizon, primary vanishing point, and camera pitch angle (pure CPU CV).

    Analyzes strictly inside `content_box` (ignoring blurred pillarbox/letterbox margins on
    mixed-aspect inputs) and maps `(horizon_y, vp_x)` back to full-canvas normalized coordinates.

    Combines:
      1. Weighted RANSAC consensus of oblique receding architectural/road lines (`HoughLinesP`)
         to locate the dominant vanishing point `(vp_x, vp_y)`.
      2. Sky-bottom boundary & vertical-structure-to-horizontal-plane transition fallback
         for organic, snow, indoor, or portrait images without strong straight perspective lines.

    Returns dict with `horizon_y`, `vp_x`, `camera_pitch_deg` (-14..+26 deg, positive = pitched
    downward), and `vp_conf` (0..1).
    """
    bx0, by0, bx1, by1 = content_box
    bw = max(0.15, float(bx1) - float(bx0))
    bh = max(0.15, float(by1) - float(by0))
    default_out = {
        "horizon_y": round(by0 + 0.50 * bh, 4),
        "vp_x": round(bx0 + 0.50 * bw, 4),
        "camera_pitch_deg": 0.0,
        "vp_conf": 0.0,
    }
    if frame_rgb is None or frame_rgb.size == 0:
        return default_out

    full_h, full_w = frame_rgb.shape[:2]
    cx0 = max(0, min(full_w - 4, int(round(bx0 * full_w))))
    cy0 = max(0, min(full_h - 4, int(round(by0 * full_h))))
    cx1 = max(cx0 + 4, min(full_w, int(round(bx1 * full_w))))
    cy1 = max(cy0 + 4, min(full_h, int(round(by1 * full_h))))
    crop_rgb = frame_rgb[cy0:cy1, cx0:cx1]

    h, w = crop_rgb.shape[:2]
    aw = 320
    ah = max(80, int(round(aw * h / max(1, w))))
    small = cv2.resize(crop_rgb, (aw, ah), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 55, 145)
    edge_density = cv2.GaussianBlur((edges > 0).astype(np.float32), (13, 13), 0)
    edge_norm = np.clip(edge_density / (float(np.percentile(edge_density, 95)) + 1e-5), 0.0, 1.5)

    # --- Cue 1: Vanishing point from oblique receding line segments ---
    lines = cv2.HoughLinesP(
        edges,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=24,
        minLineLength=max(16, int(min(aw, ah) * 0.085)),
        maxLineGap=6,
    )
    oblique: list[tuple[float, float, float, float, float, float]] = []
    vert_tilt_votes: list[tuple[float, float]] = []  # (signed_tilt_toward_top_center, length)
    if lines is not None:
        for seg in lines.reshape(-1, 4):
            x1, y1, x2, y2 = float(seg[0]), float(seg[1]), float(seg[2]), float(seg[3])
            dx, dy = x2 - x1, y2 - y1
            length = math.hypot(dx, dy)
            if length < 14.0:
                continue
            mx, my = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            ang = abs(math.degrees(math.atan2(dy, dx)))
            if ang > 90.0:
                ang = 180.0 - ang
            if 9.0 <= ang <= 76.0:
                # Weight lower-frame ground/road/curb/sidewalk lines 2.2x over upper roof ornaments
                ground_w = 2.2 if my >= ah * 0.42 else 1.0
                oblique.append((mx, my, dx / length, dy / length, length * ground_w, math.atan2(dy, dx)))
            elif 78.0 <= ang <= 89.2:
                # 3-point vertical convergence cue: orient segment upward (dy < 0)
                if dy > 0:
                    dx, dy = -dx, -dy
                side = (mx - aw * 0.5) / max(1.0, aw * 0.5)
                if abs(side) >= 0.14:
                    # Leaning inward toward top center -> dx * side < 0 => low-angle camera looking UP (+1)
                    # Leaning outward away from top center -> dx * side > 0 => high-angle camera looking DOWN (-1)
                    inward_slope = -(dx / max(1.0, -dy)) * (1.0 if side > 0 else -1.0)
                    vert_tilt_votes.append((inward_slope, length))

    oblique.sort(key=lambda t: t[4], reverse=True)
    oblique = oblique[:48]

    vp_x_norm, vp_y_norm, vp_conf = 0.50, 0.50, 0.0
    if len(oblique) >= 4:
        mxs = np.array([s[0] for s in oblique], dtype=np.float32)
        mys = np.array([s[1] for s in oblique], dtype=np.float32)
        uxs = np.array([s[2] for s in oblique], dtype=np.float32)
        uys = np.array([s[3] for s in oblique], dtype=np.float32)
        lens = np.array([s[4] for s in oblique], dtype=np.float32)
        total_len = float(np.sum(lens)) + 1e-5

        best_score = -1.0
        best_vx, best_vy = aw * 0.5, ah * 0.5
        best_inliers = 0
        sin_thresh = math.sin(math.radians(4.5))

        n_seg = len(oblique)
        for i in range(n_seg):
            ax0, ay0, u1x, u1y = mxs[i], mys[i], uxs[i], uys[i]
            for j in range(i + 1, n_seg):
                u2x, u2y = uxs[j], uys[j]
                det = u1x * u2y - u1y * u2x
                if abs(det) < 0.22:
                    continue
                seg_bx0, seg_by0 = mxs[j], mys[j]
                t1 = ((seg_bx0 - ax0) * u2y - (seg_by0 - ay0) * u2x) / det
                vx = ax0 + t1 * u1x
                vy = ay0 + t1 * u1y
                if vx < -0.25 * aw or vx > 1.25 * aw or vy < -0.15 * ah or vy > 0.80 * ah:
                    continue
                rx = vx - mxs
                ry = vy - mys
                rn = np.hypot(rx, ry) + 1e-5
                sin_err = np.abs(uxs * ry - uys * rx) / rn
                inliers = sin_err < sin_thresh
                cnt = int(np.sum(inliers))
                if cnt < 4:
                    continue
                weights = lens[inliers] * (1.0 - sin_err[inliers] / sin_thresh)
                sc = float(np.sum(weights))
                if sc > best_score:
                    best_score = sc
                    best_vx = float(vx)
                    best_vy = float(vy)
                    best_inliers = cnt

        if best_inliers >= 4 and best_score > 0.0:
            vp_x_norm = float(np.clip(best_vx / float(aw), 0.12, 0.88))
            vp_y_norm = float(np.clip(best_vy / float(ah), 0.08, 0.76))
            len_ratio = best_score / total_len
            vp_conf = float(np.clip((best_inliers - 3) / 10.0 * 0.65 + len_ratio * 0.70, 0.0, 0.92))

    # --- Cue 2: Skyline / vertical-structure-to-ground transition fallback ---
    sky_mask = _estimate_sky_mask(small, edge_norm)
    sky_frac = float(np.mean(sky_mask))
    fallback_y = 0.50

    if sky_frac >= 0.06:
        sky_cols = np.where(np.any(sky_mask > 0, axis=0))[0]
        if len(sky_cols) >= aw * 0.15:
            bottoms = [int(np.max(np.where(sky_mask[:, c] > 0)[0])) for c in sky_cols]
            sky_bottom = float(np.median(bottoms)) / float(ah)
            fallback_y = float(np.clip(sky_bottom + 0.14, 0.30, 0.66))
    else:
        gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
        row_vert = np.mean(gx, axis=1)
        upper_v = float(np.mean(row_vert[: int(ah * 0.5)])) + 1e-4
        lower_v = float(np.mean(row_vert[int(ah * 0.55) :])) + 1e-4
        fallback_y = 0.44 if lower_v < upper_v * 0.68 else 0.50

    horizon_y = float(np.clip(vp_conf * vp_y_norm + (1.0 - vp_conf) * fallback_y, 0.12, 0.74))
    vp_x_final = float(np.clip(vp_conf * vp_x_norm + (1.0 - vp_conf) * 0.50, 0.15, 0.85))

    # --- Cue 3: 3-point vertical architectural convergence (detects looking UP vs looking DOWN) ---
    if len(vert_tilt_votes) >= 4:
        v_slopes = np.array([v[0] for v in vert_tilt_votes], dtype=np.float32)
        v_lens = np.array([v[1] for v in vert_tilt_votes], dtype=np.float32)
        med_inward = float(np.median(v_slopes))
        # Consistent inward lean (buildings tapering upward) -> low-angle shot, true ground horizon is lower!
        if med_inward > 0.018 and float(np.mean(v_slopes > 0.008)) >= 0.62:
            up_target_h = float(np.clip(0.56 + min(0.18, med_inward * 2.2), 0.56, 0.74))
            horizon_y = max(horizon_y, 0.65 * up_target_h + 0.35 * horizon_y)
        # Consistent outward flare -> high-angle shot looking down, horizon is higher!
        elif med_inward < -0.018 and float(np.mean(v_slopes < -0.008)) >= 0.62:
            dn_target_h = float(np.clip(0.44 - min(0.24, abs(med_inward) * 2.2), 0.18, 0.44))
            horizon_y = min(horizon_y, 0.65 * dn_target_h + 0.35 * horizon_y)
        _ = v_lens

    # --- Cue 4: Projective 3D Depth-Plane Horizon Solver (D(y) = a*y + b -> D(y_h) = d_far) ---
    # For any large continuous horizontal walkway/road/plaza plane, inverse depth 1/Z is strictly
    # linear in image y, giving a direct geometric solve for the true vanishing horizon line!
    if depth_map is not None and plane_map is not None and depth_map.size > 0 and plane_map.size > 0:
        dm_c = depth_map[cy0:cy1, cx0:cx1]
        pm_c = plane_map[cy0:cy1, cx0:cx1]
        ch_d, cw_d = dm_c.shape[:2]
        if ch_d >= 32 and cw_d >= 32:
            step = max(1, min(ch_d, cw_d) // 160)
            dm_s = dm_c[::step, ::step]
            pm_s = pm_c[::step, ::step]
            sh_s, sw_s = dm_s.shape[:2]
            p_thr = max(0.35, float(np.percentile(pm_s, 86)))
            p_mask = pm_s >= p_thr
            if int(np.sum(p_mask)) >= max(80, int(0.045 * sh_s * sw_s)):
                yy_s = np.broadcast_to(np.linspace(0.0, 1.0, sh_s, dtype=np.float32)[:, None], (sh_s, sw_s))
                ys_p = yy_s[p_mask]
                ds_p = dm_s[p_mask]
                if float(np.std(ys_p)) >= 0.045:
                    a_lin, b_lin = np.polyfit(ys_p, ds_p, 1)
                    if a_lin > 0.30:
                        pred_d = a_lin * ys_p + b_lin
                        ss_res = float(np.sum((ds_p - pred_d) ** 2))
                        ss_tot = float(np.sum((ds_p - float(np.mean(ds_p))) ** 2)) + 1e-6
                        r2 = 1.0 - ss_res / ss_tot
                        if r2 >= 0.72:
                            d_far = float(np.percentile(dm_s, 3.0))
                            h3d_local = float((d_far - b_lin) / a_lin)
                            if 0.18 <= h3d_local <= 0.64:
                                w_3d = float(np.clip(0.55 + 0.30 * (r2 - 0.72) / 0.28, 0.55, 0.80))
                                horizon_y = float(np.clip(w_3d * h3d_local + (1.0 - w_3d) * horizon_y, 0.14, 0.72))

    tan_half = math.tan(math.radians(0.5 * fov_y_deg))
    pitch_deg = math.degrees(math.atan((0.5 - horizon_y) * 2.0 * tan_half))
    if horizon_y < 0.28 and vp_conf >= 0.35:
        pitch_deg *= 1.35
    camera_pitch_deg = float(np.clip(pitch_deg, -14.0, 26.0))

    # Map local content-box horizon & vanishing point back into full-canvas normalized coordinates
    full_horizon_y = float(np.clip(by0 + horizon_y * bh, by0 + 0.12 * bh, by0 + 0.74 * bh))
    full_vp_x = float(np.clip(bx0 + vp_x_final * bw, bx0 + 0.15 * bw, bx0 + 0.85 * bw))

    return {
        "horizon_y": round(full_horizon_y, 4),
        "vp_x": round(full_vp_x, 4),
        "camera_pitch_deg": round(camera_pitch_deg, 2),
        "vp_conf": round(vp_conf, 3),
    }


def _perspective_scale(
    y: float,
    aspect_portrait: bool,
    horizon_y: float = 0.50,
    pitch_deg: float = 0.0,
    content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    canvas_ar: float = 1.3333,
    anchor_depth: Optional[float] = None,
) -> float:
    """Derive bold, architecturally grand pinhole + depth-driven tree height scale.

    Combines projective pinhole geometry on a horizontal ground plane
    (`apparent_height ~ (H_tree / H_cam) * (y - horizon_y)`) with monocular inverse depth
    `anchor_depth` from Depth Anything V2 (when available) so hero trees feel genuinely tall
    and proportional to streets, walkways, archways, benches, and standing people (~0.46-0.68).
    """
    bx0, by0, bx1, by1 = content_box
    bw = max(0.15, float(bx1) - float(bx0))
    bh = max(0.15, float(by1) - float(by0))
    eff_portrait = (bh / max(1e-4, bw * max(0.25, float(canvas_ar)))) > 1.02 if content_box != (0.0, 0.0, 1.0, 1.0) else aspect_portrait

    dy = max(0.08 * bh, float(y) - float(horizon_y))
    elev_atten = 1.0 + 0.036 * max(0.0, float(pitch_deg))
    ratio = (1.96 if eff_portrait else 2.28) / elev_atten
    p_scale = ratio * dy

    if anchor_depth is not None and math.isfinite(float(anchor_depth)):
        # Depth Anything V2 normalized inverse depth: higher = closer foreground plane
        d_norm = float(np.clip((float(anchor_depth) - 0.14) / 0.72, 0.0, 1.0))
        d_base_lo = 0.48 if eff_portrait else 0.50
        d_span = 0.28 if eff_portrait else 0.30
        d_scale = (d_base_lo + d_span * d_norm) * bh / math.sqrt(elev_atten)
        raw_scale = 0.52 * p_scale + 0.48 * d_scale
    else:
        raw_scale = p_scale

    if eff_portrait:
        scale = float(np.clip(raw_scale, 0.52 * bh, 0.74 * bh))
    else:
        scale = float(np.clip(raw_scale, 0.54 * bh, 0.78 * bh))

    # Preserve crown star headroom inside content_box and keep canopy comfortably inside box width
    max_headroom = max(0.36 * bh, (float(y) - by0 - 0.032 * bh) / 1.03)
    max_width_scale = max(0.40 * bh, 1.06 * bw * max(0.35, float(canvas_ar)) / 0.66)
    return round(float(min(scale, max_headroom, max_width_scale)), 4)


def _estimate_sky_mask(small_rgb: np.ndarray, edge_norm: np.ndarray) -> np.ndarray:
    """Detect top-connected sky regions so trees never land on sky or above the skyline."""
    ah, aw = small_rgb.shape[:2]
    lab = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
    luma = lab[:, :, 0] / 255.0
    # Top 8% border color reference
    top_strip = lab[: max(2, int(ah * 0.08)), :, :]
    top_med = np.median(top_strip.reshape(-1, 3), axis=0)
    lab_dist = np.linalg.norm(lab - top_med[None, None, :], axis=2)

    # Candidate sky pixels: low structural edge clutter + similar to top border OR clear blue/bright sky
    blue_sky = (hsv[:, :, 0] >= 85) & (hsv[:, :, 0] <= 135) & (hsv[:, :, 1] >= 35) & (luma >= 0.28)
    bright_overcast = (luma >= 0.72) & (edge_norm < 0.25)
    top_like = (lab_dist < 22.0) & (edge_norm < 0.32)
    cand = (blue_sky | bright_overcast | top_like).astype(np.uint8)

    # Keep only connected components touching the top row (y=0), and NEVER misclassify
    # bright white indoor walls / studio backdrops (which reach below y=0.62) as outdoor sky!
    n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(cand, connectivity=4)
    sky = np.zeros((ah, aw), dtype=np.float32)
    for lbl in range(1, n_lbl):
        if int(stats[lbl, cv2.CC_STAT_TOP]) <= 2:
            comp = labels == lbl
            comp_bottom = (int(stats[lbl, cv2.CC_STAT_TOP]) + int(stats[lbl, cv2.CC_STAT_HEIGHT])) / float(max(1, ah))
            blue_frac = float(np.mean(blue_sky[comp])) if np.any(comp) else 0.0
            # Neutral bright white surface extending down past 65% height is an indoor wall, not sky
            if comp_bottom > 0.66 and blue_frac < 0.15:
                continue
            sky[comp] = 1.0
    # Sky rejection only applies to the upper 62% of the photo; lower ground/floor is never sky
    sky[int(round(ah * 0.62)) :, :] = 0.0
    return cv2.GaussianBlur(sky, (9, 9), 0)


def _score_suitable_spots(
    frame_rgb: np.ndarray,
    aspect_portrait: bool,
    perspective: Optional[dict[str, float]] = None,
    content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    depth_map: Optional[np.ndarray] = None,
    human_mask: Optional[np.ndarray] = None,
    plane_map: Optional[np.ndarray] = None,
) -> tuple[list[tuple[float, float, float, float]], np.ndarray]:
    """Find genuine flat 3D horizontal planar surfaces (plaza, walkway, patio, wet road, tabletop)
    strictly INSIDE `content_box` and strictly BELOW the optical horizon (`y >= horizon_y + 0.08*bh`).

    When bundled `Depth Anything V2` (`depth_map`, `plane_map`) & `PP-HumanSeg V2` (`human_mask`)
    are provided:
      - Strongly prioritizes true 3D horizontal ground planes (`∂D/∂y > 0`, `|∂D/∂x| ≈ 0`, smooth ramp).
      - Rejects placing the tree base on vertical walls, bushes, sky, or a person's shoes/body.
      - Allows & gently rewards natural partial foreground occlusion (10-36% of tree silhouette neatly
        behind a closer foreground person, bag, or bench!) while protecting background faces and
        keeping >=55% of the hero tree + its crown star clearly visible.

    Returns `(top_distinct_candidates, edges_map)` where each candidate is `(score, x, y, scale)`.
    """
    bx0, by0, bx1, by1 = content_box
    bw = max(0.15, float(bx1) - float(bx0))
    bh = max(0.15, float(by1) - float(by0))
    persp = perspective if perspective is not None else estimate_scene_perspective(frame_rgb, content_box=content_box)
    horizon_y = float(persp.get("horizon_y", by0 + 0.50 * bh))
    pitch_deg = float(persp.get("camera_pitch_deg", 0.0))

    if frame_rgb is None or frame_rgb.size == 0:
        edges = np.zeros((180, 320), dtype=np.uint8)
        y_def = min(by1 - 0.08 * bh, max(horizon_y + 0.16 * bh, by0 + (0.80 if aspect_portrait else 0.82) * bh))
        y_mid = max(horizon_y + 0.12 * bh, y_def - 0.04 * bh)
        y_low = min(by1 - 0.07 * bh, y_def + 0.04 * bh)
        fallback = [
            (0.90, bx0 + 0.50 * bw, y_def, _perspective_scale(y_def, aspect_portrait, horizon_y, pitch_deg, content_box)),
            (0.86, bx0 + 0.34 * bw, y_mid, _perspective_scale(y_mid, aspect_portrait, horizon_y, pitch_deg, content_box)),
            (0.86, bx0 + 0.66 * bw, y_mid, _perspective_scale(y_mid, aspect_portrait, horizon_y, pitch_deg, content_box)),
            (0.82, bx0 + 0.72 * bw, y_low, _perspective_scale(y_low, aspect_portrait, horizon_y, pitch_deg, content_box)),
        ]
        return fallback, edges

    h, w = frame_rgb.shape[:2]
    aspect_ratio = float(w) / float(max(1, h))
    eff_portrait = (bh / max(1e-4, bw * aspect_ratio)) > 1.02 if content_box != (0.0, 0.0, 1.0, 1.0) else aspect_portrait

    aw = 320
    ah = max(80, int(round(aw * h / max(1, w))))
    small = cv2.resize(frame_rgb, (aw, ah), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    # Compact depth / human / horizontal-plane maps aligned to (aw, ah)
    d_small = (
        cv2.resize(depth_map.astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA)
        if (depth_map is not None and depth_map.size > 0)
        else None
    )
    h_small = (
        cv2.resize(human_mask.astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA)
        if (human_mask is not None and human_mask.size > 0)
        else None
    )
    p_small = (
        cv2.resize(plane_map.astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA)
        if (plane_map is not None and plane_map.size > 0)
        else None
    )
    has_3d_depth = d_small is not None and p_small is not None

    # 1. Directional gradients & structural edges: distinguish flat horizontal planes vs vertical walls/clutter
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 55, 145)
    edge_density = cv2.GaussianBlur((edges > 0).astype(np.float32), (13, 13), 0)
    edge_norm = np.clip(edge_density / (float(np.percentile(edge_density, 95)) + 1e-5), 0.0, 1.5)

    gx = np.abs(cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3))
    gy = np.abs(cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3))
    gx_norm = cv2.GaussianBlur(np.clip(gx / (float(np.percentile(gx, 94)) + 1e-5), 0.0, 1.5), (11, 11), 0)
    gy_norm = cv2.GaussianBlur(np.clip(gy / (float(np.percentile(gy, 94)) + 1e-5), 0.0, 1.5), (11, 11), 0)

    # Bright localized blobs (headlights, lamps, bright signs)
    luma = gray.astype(np.float32) * (1.0 / 255.0)
    bright_blobs = cv2.GaussianBlur((luma > 0.78).astype(np.float32), (11, 11), 0)
    row_clutter = np.mean(edge_norm, axis=1) + 0.85 * np.mean(bright_blobs, axis=1)

    # Sky rejection mask computed strictly inside content_box
    sbx0 = max(0, min(aw - 4, int(round(bx0 * aw))))
    sby0 = max(0, min(ah - 4, int(round(by0 * ah))))
    sbx1 = max(sbx0 + 4, min(aw, int(round(bx1 * aw))))
    sby1 = max(sby0 + 4, min(ah, int(round(by1 * ah))))
    sky_mask = np.zeros((ah, aw), dtype=np.float32)
    sky_mask[sby0:sby1, sbx0:sbx1] = _estimate_sky_mask(
        small[sby0:sby1, sbx0:sbx1], edge_norm[sby0:sby1, sbx0:sbx1]
    )

    # 2. Lab color space for planar homogeneity + fallback subject/face saliency
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab_blur = cv2.GaussianBlur(lab, (41, 41), 0)
    lab_mean = np.mean(lab[sby0:sby1, sbx0:sbx1], axis=(0, 1), keepdims=True)
    sal = 0.55 * np.linalg.norm(lab - lab_blur, axis=2) + 0.45 * np.linalg.norm(lab - lab_mean, axis=2)
    sal_norm = np.clip(sal / (float(np.percentile(sal[sby0:sby1, sbx0:sbx1], 95)) + 1e-5), 0.0, 1.5)

    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    sat = hsv[:, :, 1] * (1.0 / 255.0)

    ycrcb = cv2.cvtColor(small, cv2.COLOR_RGB2YCrCb)
    cr = ycrcb[:, :, 1]
    cb = ycrcb[:, :, 2]
    skin = ((cr >= 130) & (cr <= 178) & (cb >= 76) & (cb <= 134) & (gray >= 48)).astype(np.float32)
    skin_smooth = cv2.GaussianBlur(skin, (15, 15), 0)

    # Extract structured person components from PP-HumanSeg V2 (works BOTH with AND without Depth Anything V2!)
    has_human_seg = h_small is not None and float(np.max(h_small)) > 0.25
    person_comps: list[dict[str, Any]] = []
    if has_human_seg and h_small is not None:
        h_bin = (h_small > 0.26).astype(np.uint8)
        h_bin = cv2.morphologyEx(h_bin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        n_plbl, p_labels, p_stats, _ = cv2.connectedComponentsWithStats(h_bin, connectivity=8)
        box_px_area = max(1, (sbx1 - sbx0) * (sby1 - sby0))
        min_p_area = max(24, int(0.004 * box_px_area))
        for lbl in range(1, n_plbl):
            p_area = int(p_stats[lbl, cv2.CC_STAT_AREA])
            if p_area < min_p_area:
                continue
            p_mask = p_labels == lbl
            px1_i = int(p_stats[lbl, cv2.CC_STAT_LEFT])
            py1_i = int(p_stats[lbl, cv2.CC_STAT_TOP])
            pw_i = int(p_stats[lbl, cv2.CC_STAT_WIDTH])
            ph_i = int(p_stats[lbl, cv2.CC_STAT_HEIGHT])
            px2_i = px1_i + pw_i
            py2_i = py1_i + ph_i
            head_y2_i = min(py2_i, py1_i + max(3, int(round(ph_i * 0.38))))
            head_mask = np.zeros((ah, aw), dtype=bool)
            head_mask[py1_i:head_y2_i, px1_i:px2_i] = p_mask[py1_i:head_y2_i, px1_i:px2_i]
            area_frac = p_area / float(box_px_area)
            py2_n = py2_i / float(max(1, ah))
            touches_bot = py2_n >= by1 - 0.045 * bh
            d_pers: Optional[float] = None
            if d_small is not None:
                d_pers = float(np.percentile(d_small[p_mask], 68))
            is_fg_subj = (
                area_frac >= 0.016
                or touches_bot
                or (d_pers is not None and d_pers >= 0.36 and area_frac >= 0.007)
                or (py2_n >= by0 + 0.68 * bh and area_frac >= 0.008)
            )
            person_comps.append(
                {
                    "mask": p_mask,
                    "head_mask": head_mask,
                    "area": max(1, p_area),
                    "head_area": max(1, int(np.sum(head_mask))),
                    "area_frac": area_frac,
                    "x1": px1_i / float(aw),
                    "y1": py1_i / float(ah),
                    "x2": px2_i / float(aw),
                    "y2": py2_n,
                    "touches_bottom": touches_bot,
                    "d_person": d_pers,
                    "is_fg": is_fg_subj,
                }
            )

    fg_people = [p for p in person_comps if p["is_fg"]]
    min_fg_y2 = min((p["y2"] for p in fg_people), default=by1)
    faces_norm = _detect_face_regions_norm(small, gray) if (not has_human_seg) else []

    hazard_map = np.clip(
        0.38 * sal_norm
        + 0.28 * edge_norm
        + 0.25 * bright_blobs
        + 0.16 * sat
        + (0.35 if (has_3d_depth or has_human_seg) else 1.35) * skin_smooth,
        0.0,
        2.5,
    )

    # Planar surface search STRICTLY inside `content_box` and strictly BELOW `horizon_y`
    # Include receding mid-ground planes down to `0.54*bh` so trees can stand cleanly BEHIND full-body foreground people!
    x_lo = bx0 + bw * (0.17 if eff_portrait else 0.18)
    x_hi = bx1 - bw * (0.17 if eff_portrait else 0.18)
    y_lo = max(horizon_y + 0.07 * bh, by0 + bh * 0.54)
    y_hi = by1 - bh * 0.095
    if y_lo >= y_hi - 0.04 * bh:
        y_lo = max(by0 + 0.50 * bh, y_hi - 0.16 * bh)
    x_grid = np.linspace(x_lo, x_hi, 17)
    y_grid = np.linspace(y_lo, y_hi, 13)

    # Store `(blocks_fg_person, score, x, y, scale)` so non-blocking candidates ALWAYS outrank blocking ones
    raw_tagged: list[tuple[bool, float, float, float, float]] = []

    for y in y_grid:
        yf = float(y)
        if yf > by1 - 0.04 * bh:
            continue

        # Horizontal planar landing strip: (x ± 0.065*bw, y .. min(by1, y + 0.055*bh))
        py0 = max(sby0, int(round(yf * ah)))
        py1 = min(sby1, max(py0 + 3, int(round(min(by1, yf + 0.055 * bh) * ah))))

        # Foot contact patch right around base (y - 0.020*bh .. y + 0.025*bh)
        fy0 = max(sby0, int(round((yf - 0.020 * bh) * ah)))
        fy1 = min(sby1, max(fy0 + 2, int(round((yf + 0.025 * bh) * ah))))

        # Anti-floating scan below base
        by_s0 = min(sby1 - 1, int(round((yf + 0.02 * bh) * ah)))
        by_s1 = min(sby1, int(round(min(by1 - 0.01 * bh, yf + 0.15 * bh) * ah)))

        for x in x_grid:
            xf = float(x)
            strip_rx = max(0.045, 0.072 * bw)
            px0 = max(sbx0, int(round((xf - strip_rx) * aw)))
            px1 = min(sbx1, max(px0 + 3, int(round((xf + strip_rx) * aw))))

            # Hard foot-on-person rejection ALWAYS active whenever PP-HumanSeg V2 is available
            # (even in minimal CPU sandboxes without onnxruntime!)
            if h_small is not None:
                h_foot_patch = h_small[fy0:py1, px0:px1]
                if h_foot_patch.size > 0 and float(np.mean(h_foot_patch)) > 0.14:
                    continue

            # Sample local anchor ground depth if Depth Anything V2 map is available
            anchor_depth: Optional[float] = None
            if d_small is not None:
                d_patch_foot = d_small[fy0:py1, px0:px1]
                if h_small is not None:
                    h_foot_patch = h_small[fy0:py1, px0:px1]
                    valid_d = h_foot_patch < 0.25
                    if int(np.sum(valid_d)) >= 6:
                        anchor_depth = float(np.median(d_patch_foot[valid_d]))
                    elif d_patch_foot.size > 0:
                        anchor_depth = float(np.median(d_patch_foot))
                elif d_patch_foot.size > 0:
                    anchor_depth = float(np.median(d_patch_foot))
                # Reject infinitely far sky/horizon slivers
                if anchor_depth is not None and anchor_depth < 0.11:
                    continue

            sc = _perspective_scale(
                yf,
                aspect_portrait,
                horizon_y=horizon_y,
                pitch_deg=pitch_deg,
                content_box=content_box,
                canvas_ar=aspect_ratio,
                anchor_depth=anchor_depth,
            )
            top_y = yf - sc * 1.03
            if top_y < by0 + 0.015 * bh:
                continue

            half_canopy_x = float(np.clip(0.30 * sc / max(0.45, aspect_ratio), 0.06 * bw, 0.36 * bw))
            # Keep tree trunk, canopy & flanking gifts comfortably inside active content_box
            edge_keep = 0.72 if eff_portrait else 0.86
            if xf - half_canopy_x * edge_keep < bx0 or xf + half_canopy_x * edge_keep > bx1:
                continue

            cx0 = max(sbx0, int(round((xf - half_canopy_x) * aw)))
            cx1 = min(sbx1, max(cx0 + 2, int(round((xf + half_canopy_x) * aw))))
            cy0 = max(sby0, int(round(max(by0 + 0.015 * bh, yf - sc * 1.06) * ah)))
            cy1 = min(sby1, max(cy0 + 4, int(round((yf - sc * 0.06) * ah))))

            # Hard sky rejection
            sky_val = float(np.mean(sky_mask[fy0:py1, px0:px1]))
            if sky_val > 0.32:
                continue

            # 1. Visual horizontal plane continuity & Lab homogeneity on landing strip
            strip_gy = float(np.mean(gy_norm[py0:py1, px0:px1]))
            strip_gx = float(np.mean(gx_norm[py0:py1, px0:px1]))
            strip_edges = float(np.mean(edge_norm[py0:py1, px0:px1]))
            strip_blobs = float(np.mean(bright_blobs[py0:py1, px0:px1]))

            lab_patch = lab[py0:py1, px0:px1]
            std_l = float(np.std(lab_patch[:, :, 0])) / 38.0
            std_ab = float(np.sqrt(np.var(lab_patch[:, :, 1]) + np.var(lab_patch[:, :, 2]))) / 16.0
            lab_homog = 1.0 - min(1.0, 0.45 * std_l + 0.55 * std_ab)

            wall_ratio = max(0.0, strip_gx - strip_gy * 1.15)
            wall_penalty = 0.70 * min(1.0, wall_ratio * 2.2) + 0.55 * max(0.0, strip_edges - 0.30)

            plane_score = (
                0.38 * (1.0 - min(1.0, strip_gy * 0.80))
                + 0.22 * (1.0 - min(1.0, strip_edges * 0.68))
                + 0.40 * lab_homog
                - 0.70 * min(1.0, strip_blobs * 2.2)
                - wall_penalty
            )

            # 2. True 3D Depth Horizontal Plane Score (`Depth Anything V2` surface physics!)
            depth_plane_term = 0.0
            if has_3d_depth and p_small is not None and d_small is not None:
                p_foot = float(np.mean(p_small[fy0:py1, px0:px1]))
                fwd_y1 = min(sby1, py1 + max(2, int(round(0.035 * bh * ah))))
                p_fwd = float(np.mean(p_small[py0:fwd_y1, px0:px1]))
                # Horizontal depth consistency across left/right of base (penalizes curbs/steps/edges)
                d_row_slice = d_small[fy0:fy1, px0:px1]
                d_horiz_std = float(np.std(np.mean(d_row_slice, axis=0))) if d_row_slice.size > 0 else 0.0
                depth_plane_term = (
                    1.15 * p_foot
                    + 0.42 * p_fwd
                    - 1.10 * min(1.0, d_horiz_std * 7.5)
                )
                if p_foot < 0.16:
                    # Reject vertical walls, foliage bushes, railings, and mid-air surfaces
                    depth_plane_term -= 1.05 * ((0.16 - p_foot) / 0.16)

            # 3. Foot contact clarity (avoid sitting on bright lights, clutter, skin)
            foot_edges = float(np.mean(edge_norm[fy0:fy1, px0:px1]))
            foot_blobs = float(np.mean(bright_blobs[fy0:fy1, px0:px1]))
            foot_skin = float(np.mean(skin_smooth[fy0:fy1, px0:px1]))
            foot_score = (
                1.0
                - min(1.0, foot_edges * 0.72)
                - 0.75 * min(1.0, foot_blobs * 2.4)
                - 0.95 * min(1.0, foot_skin * 3.0)
            )

            # 4. Anti-floating penalty (when no 3D depth, guard against floating above street clutter)
            below_hazard = 0.0
            if by_s1 > by_s0 and not has_3d_depth:
                below_edges = float(np.max(np.mean(edge_norm[by_s0:by_s1, px0:px1], axis=1)))
                below_blobs = float(np.max(np.mean(bright_blobs[by_s0:by_s1, px0:px1], axis=1)))
                below_row = float(np.max(row_clutter[by_s0:by_s1]))
                elev_weight = 1.35 if yf < by0 + 0.77 * bh else 0.95
                below_hazard = elev_weight * (
                    max(0.0, below_edges - 0.28) * 0.72
                    + below_blobs * 1.05
                    + max(0.0, below_row - 0.50) * 0.40
                )

            # 5. Strict Person-Protection & Priority Placement:
            #    Priority 1: Clearly open space (zero person overlap!)
            #    Priority 2: Cleanly BEHIND a foreground person (person stands in front via Z-occlusion!)
            #    FORBIDDEN: Standing IN FRONT OF & blocking any foreground/subject person!
            canopy_hazard = float(np.mean(hazard_map[cy0:cy1, cx0:cx1]))
            canopy_clear = 1.0 - min(1.0, canopy_hazard * (0.28 if has_3d_depth else 0.45))
            skin_penalty = 0.0
            face_penalty = 0.0
            occlusion_term = 0.0
            blocks_fg_person = False

            can_area = max(1, (cy1 - cy0) * (cx1 - cx0))

            if person_comps:
                fg_human_behind_ov = 0.0
                total_fg_human_ov = 0.0
                block_penalty = 0.0
                bg_human_penalty = 0.0

                for p in person_comps:
                    p_ov_px = int(np.sum(p["mask"][cy0:cy1, cx0:cx1]))
                    if p_ov_px == 0:
                        # Also guard against planting tree base directly in front of a foreground subject's shoes
                        if (
                            p["is_fg"]
                            and (p["x1"] - 0.025 * bw) <= xf <= (p["x2"] + 0.025 * bw)
                            and yf >= p["y2"] - 0.015 * bh
                            and not p["touches_bottom"]
                        ):
                            blocks_fg_person = True
                            block_penalty += 2.6
                        continue

                    tree_ov = p_ov_px / float(can_area)
                    person_ov = p_ov_px / float(p["area"])
                    head_ov = int(np.sum(p["head_mask"][cy0:cy1, cx0:cx1])) / float(p["head_area"])

                    if p["is_fg"]:
                        total_fg_human_ov += tree_ov
                        # Is the tree strictly BEHIND this foreground person?
                        if anchor_depth is not None and p["d_person"] is not None:
                            behind_p = (anchor_depth < p["d_person"] - 0.025) and (
                                p["touches_bottom"] or yf <= p["y2"] - 0.015 * bh
                            )
                        else:
                            behind_p = (
                                (p["touches_bottom"] and yf <= by1 - 0.11 * bh)
                                or yf <= p["y2"] - 0.045 * bh
                            )

                        if behind_p:
                            fg_human_behind_ov += tree_ov
                        else:
                            # Tree stands IN FRONT OF a foreground person -> strongly reject blocking!
                            if head_ov > 0.02 or person_ov > 0.05 or tree_ov > 0.04:
                                blocks_fg_person = True
                            block_penalty += 9.5 * head_ov + 6.5 * person_ov + 5.0 * tree_ov + (1.2 if blocks_fg_person else 0.0)
                    else:
                        # Distant background person: still avoid covering their face/body needlessly
                        bg_human_penalty += 2.2 * head_ov + 1.3 * person_ov

                occlusion_term -= block_penalty + bg_human_penalty

                # Evaluate non-blocking foreground depth occlusion (people + benches/planters/bags)
                if has_3d_depth and d_small is not None and anchor_depth is not None:
                    d_can = d_small[cy0:cy1, cx0:cx1]
                    h_can = h_small[cy0:cy1, cx0:cx1] if h_small is not None else np.zeros_like(d_can)
                    fg_occ = (d_can > anchor_depth + 0.055) | ((h_can > 0.28) & (d_can >= anchor_depth - 0.015))
                    fg_occ_frac = float(np.mean(fg_occ))
                    crown_rows = max(2, int(round(fg_occ.shape[0] * 0.36)))
                    crown_occ_frac = float(np.mean(fg_occ[:crown_rows, :]))
                else:
                    fg_occ_frac = fg_human_behind_ov
                    crown_occ_frac = 0.0
                    if h_small is not None and fg_human_behind_ov > 0.0:
                        crown_rows = max(2, int(round((cy1 - cy0) * 0.36)))
                        crown_occ_frac = float(np.mean(h_small[cy0 : cy0 + crown_rows, cx0:cx1] > 0.28))

                if not blocks_fg_person:
                    # Auto scale-up compensation when standing behind a foreground person so the upper tiers
                    # and glowing crown star tower unmistakably ABOVE/BESIDE the subject!
                    if fg_occ_frac >= 0.06:
                        boost = 1.0 + min(0.24, fg_occ_frac * 0.75)
                        max_hr = max(0.38 * bh, (yf - by0 - 0.028 * bh) / 1.03)
                        max_ws = max(0.42 * bh, 1.12 * bw * max(0.35, float(aspect_ratio)) / 0.66)
                        sc = round(float(min(sc * boost, 0.82 * bh, max_hr, max_ws)), 4)
                        # Re-evaluate crown visibility with boosted tall tree so star always shines in the open!
                        cy0_b = max(sby0, int(round(max(by0 + 0.015 * bh, yf - sc * 1.06) * ah)))
                        crown_rows_b = max(2, int(round((cy1 - cy0_b) * 0.36)))
                        if h_small is not None and cy0_b + crown_rows_b <= sby1:
                            crown_occ_frac = float(np.mean(h_small[cy0_b : cy0_b + crown_rows_b, cx0:cx1] > 0.28))

                    if total_fg_human_ov < 0.035:
                        # PRIORITY 1: Clearly open horizontal area with zero blocking of foreground people!
                        occlusion_term += 0.64
                    elif fg_occ_frac <= 0.34 and crown_occ_frac <= 0.24:
                        # PRIORITY 2: Cleanly BEHIND foreground person with towering visible upper tree & crown star!
                        peak_w = 1.0 - abs(fg_occ_frac - 0.16) / 0.22
                        occlusion_term += 0.36 + 0.20 * max(0.0, peak_w)
                    # Strict prominence floor: never let >36% of tree or >24% of crown/star disappear behind subject!
                    if fg_occ_frac > 0.35:
                        occlusion_term -= 4.4 * (fg_occ_frac - 0.35)
                    if crown_occ_frac > 0.24:
                        occlusion_term -= 3.8 * (crown_occ_frac - 0.24)

            elif has_3d_depth and d_small is not None and anchor_depth is not None:
                # No people detected: reward natural non-human foreground depth layering (benches/planters/foliage)
                d_can = d_small[cy0:cy1, cx0:cx1]
                fg_occ = d_can > anchor_depth + 0.055
                fg_occ_frac = float(np.mean(fg_occ))
                crown_rows = max(2, int(round(fg_occ.shape[0] * 0.36)))
                crown_occ_frac = float(np.mean(fg_occ[:crown_rows, :]))
                if 0.04 <= fg_occ_frac <= 0.34 and crown_occ_frac <= 0.38:
                    occlusion_term += 0.24
                elif fg_occ_frac > 0.38:
                    occlusion_term -= 3.2 * (fg_occ_frac - 0.38)
                if crown_occ_frac > 0.40:
                    occlusion_term -= 2.2 * (crown_occ_frac - 0.40)
            else:
                # Fallback when neither PP-HumanSeg nor Depth Anything V2 loaded
                canopy_skin = float(np.max(skin_smooth[cy0:cy1, cx0:cx1]))
                skin_penalty = 0.85 * min(1.0, canopy_skin * 2.6)
                if faces_norm:
                    tree_box = (xf - half_canopy_x * 1.10, max(0.0, yf - sc * 1.10), xf + half_canopy_x * 1.10, yf + 0.03)
                    for fx1, fy1n, fx2, fy2n in faces_norm:
                        fw, fh = fx2 - fx1, fy2n - fy1n
                        pad_x = min(0.05, 0.18 * fw)
                        face_pad = (max(0.0, fx1 - pad_x), max(0.0, fy1n - 0.18 * fh), min(1.0, fx2 + pad_x), min(1.0, fy2n + 0.22 * fh))
                        torso_box = (max(0.0, fx1 - pad_x), fy2n, min(1.0, fx2 + pad_x), min(1.0, fy2n + 2.4 * fh))
                        f_ov = _box_iou_overlap(tree_box, face_pad)
                        t_ov = _box_iou_overlap(tree_box, torso_box)
                        foot_on_person = 1.0 if (torso_box[0] <= xf <= torso_box[2] and face_pad[1] <= yf <= torso_box[3]) else 0.0
                        fcx = 0.5 * (fx1 + fx2)
                        col_prox = max(0.0, 1.0 - abs(xf - fcx) / max(0.14, min(0.24, fw * 0.70)))
                        if f_ov > 0.04 or t_ov > 0.12 or foot_on_person > 0.5:
                            blocks_fg_person = True
                        face_penalty = max(face_penalty, 4.5 * f_ov + 2.4 * t_ov + 2.2 * foot_on_person + 0.80 * col_prox)

            # 6. Grounding prior inside content_box:
            #    When foreground people stand on mid-lower floor (`min_fg_y2 < 0.88`), shift grounding preference
            #    smoothly behind their feet instead of dragging the tree forward in front of them!
            y_pref_base = by0 + (0.83 if eff_portrait else 0.84) * bh
            if fg_people and min_fg_y2 < by0 + 0.90 * bh:
                y_pref = min(y_pref_base, max(y_lo + 0.05 * bh, min_fg_y2 - 0.04 * bh))
            else:
                y_pref = y_pref_base
            y_bonus = math.exp(-0.5 * ((yf - y_pref) / (0.125 * bh)) ** 2)
            # Relax elevation penalty when standing cleanly behind a foreground person on valid mid-ground floor
            mid_elev_floor = min(by0 + 0.72 * bh, min_fg_y2 - 0.03 * bh) if fg_people else (by0 + 0.72 * bh)
            mid_elev_pen = max(0.0, (mid_elev_floor - yf) * (0.65 if has_3d_depth else 1.35))
            box_cx = 0.5 * (bx0 + bx1)
            edge_comfort = 1.0 - 0.20 * ((abs(xf - box_cx) / max(0.18 * bw, (x_hi - x_lo) * 0.5)) ** 2.0)

            score = (
                (0.26 if has_3d_depth else 0.40) * plane_score
                + depth_plane_term
                + 0.22 * foot_score
                + 0.14 * canopy_clear
                + 0.24 * y_bonus
                + 0.10 * edge_comfort
                + occlusion_term
                - mid_elev_pen
                - 1.80 * sky_val
                - below_hazard
                - skin_penalty
                - face_penalty
            )
            raw_tagged.append((blocks_fg_person, float(score), round(xf, 4), round(yf, 4), sc))

    # Hard priority gate: if ANY valid candidate does NOT block a foreground person, discard all blocking spots!
    non_blocking = [(s, x, y, sc) for blk, s, x, y, sc in raw_tagged if not blk]
    raw_candidates = non_blocking if non_blocking else [(s, x, y, sc) for _, s, x, y, sc in raw_tagged]

    if not raw_candidates:
        y_def = by0 + (0.82 if eff_portrait else 0.84) * bh
        x_def = 0.5 * (bx0 + bx1)
        # Smart fallback: pick the open side with lowest human_mask overlap instead of burying behind center subject!
        if h_small is not None and float(np.max(h_small)) > 0.25:
            best_fx, best_ov = x_def, 1e9
            for frac_x in (0.24, 0.76, 0.32, 0.68, 0.50):
                cx_t = bx0 + frac_x * bw
                ix0 = max(sbx0, int(round((cx_t - 0.14 * bw) * aw)))
                ix1 = min(sbx1, int(round((cx_t + 0.14 * bw) * aw)))
                iy0 = max(sby0, int(round((by0 + 0.20 * bh) * ah)))
                iy1 = min(sby1, int(round((y_def + 0.04 * bh) * ah)))
                ov = float(np.mean(h_small[iy0:iy1, ix0:ix1])) if (ix1 > ix0 and iy1 > iy0) else 0.0
                if ov < best_ov:
                    best_ov = ov
                    best_fx = cx_t
            x_def = best_fx
        return [
            (
                0.85,
                round(x_def, 4),
                round(y_def, 4),
                _perspective_scale(y_def, aspect_portrait, horizon_y, pitch_deg, content_box, aspect_ratio),
            )
        ], edges

    raw_candidates.sort(key=lambda item: item[0], reverse=True)
    best_score = raw_candidates[0][0]

    # Select up to 6 spatially distinct suitable planar spots inside content_box
    distinct: list[tuple[float, float, float, float]] = []
    min_dist = (0.13 if eff_portrait else 0.12) * bw
    for cand in raw_candidates:
        sc_val, cx, cy, _ = cand
        if all(math.hypot(cx - ox, (cy - oy) * 1.45) >= min_dist for _, ox, oy, _ in distinct):
            distinct.append(cand)
        if len(distinct) >= 8:
            break

    margin_pool = [c for c in distinct if c[0] >= best_score - 0.22][:4]
    if not margin_pool:
        margin_pool = distinct[:1]

    return margin_pool, edges


def _pick_random_spot(
    candidates: list[tuple[float, float, float, float]],
    rng: np.random.Generator,
    aspect_portrait: bool = False,
    horizon_y: float = 0.50,
    pitch_deg: float = 0.0,
    content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> tuple[float, float, float]:
    """Randomly pick one planar spot from the top suitable candidate pool (score-weighted softmax)."""
    bx0, by0, bx1, by1 = content_box
    bw = max(0.15, float(bx1) - float(bx0))
    bh = max(0.15, float(by1) - float(by0))
    if len(candidates) == 1:
        _, x, y, s = candidates[0]
        return x, y, s
    scores = np.array([c[0] for c in candidates], dtype=np.float64)
    logits = (scores - np.max(scores)) / 0.08
    probs = np.exp(np.clip(logits, -20.0, 0.0))
    probs /= np.sum(probs)
    idx = int(rng.choice(len(candidates), p=probs))
    _, x, y, s = candidates[idx]
    x_lo = bx0 + bw * 0.17
    x_hi = bx1 - bw * 0.17
    y_lo = max(horizon_y + 0.07 * bh, by0 + 0.54 * bh)
    y_hi = by1 - 0.095 * bh
    if y_lo >= y_hi - 0.04 * bh:
        y_lo = max(by0 + 0.50 * bh, y_hi - 0.16 * bh)
    jx = round(float(np.clip(x + rng.uniform(-0.012, 0.012) * bw, x_lo, x_hi)), 4)
    jy = round(float(np.clip(y + rng.uniform(-0.006, 0.006) * bh, y_lo, y_hi)), 4)
    # Preserve the depth-calibrated scale `s`, adjusting smoothly only for tiny vertical jitter
    dy_orig = max(0.08 * bh, y - horizon_y)
    dy_new = max(0.08 * bh, jy - horizon_y)
    js = round(float(np.clip(s * (dy_new / dy_orig), 0.44 * bh, max(0.46 * bh, (jy - by0 - 0.030 * bh) / 1.03))), 4)
    return jx, jy, js


def _detect_or_build_neon_strips(
    edges: np.ndarray,
    aspect_portrait: bool,
    hero_x: float = 0.42,
    num_strips: int = 7,
) -> list[NeonStripSpec]:
    """Detect architectural/stair diagonal segments via HoughLinesP or build perspective fallback
    on the opposite side of the hero anchor so strips frame the tree cleanly.
    """
    gold = (1.0, 0.82, 0.28)
    cyan = (0.20, 0.96, 1.0)
    strips: list[NeonStripSpec] = []

    eh, ew = edges.shape[:2]
    place_right = hero_x <= 0.56
    mask = np.zeros_like(edges)
    ry0 = int(round(eh * 0.24))
    ry1 = int(round(eh * 0.88))
    if place_right:
        rx0 = int(round(ew * (0.50 if aspect_portrait else 0.54)))
        mask[ry0:ry1, rx0:ew] = edges[ry0:ry1, rx0:ew]
    else:
        rx1 = int(round(ew * (0.50 if aspect_portrait else 0.46)))
        mask[ry0:ry1, 0:rx1] = edges[ry0:ry1, 0:rx1]

    min_len = max(18, int(round(ew * 0.08)))
    raw_lines = cv2.HoughLinesP(
        mask,
        rho=1.0,
        theta=np.pi / 180.0,
        threshold=24,
        minLineLength=min_len,
        maxLineGap=10,
    )

    candidates: list[tuple[float, float, float, float, float]] = []
    if raw_lines is not None:
        for seg in raw_lines.reshape(-1, 4):
            x1, y1, x2, y2 = [float(v) for v in seg]
            if x2 < x1:
                x1, y1, x2, y2 = x2, y2, x1, y1
            dx = x2 - x1
            dy = y2 - y1
            if math.hypot(dx, dy) < min_len:
                continue
            angle = abs(math.degrees(math.atan2(dy, dx)))
            if 5.0 <= angle <= 58.0:
                ymid = 0.5 * (y1 + y2) / float(eh)
                candidates.append((ymid, x1 / ew, y1 / eh, x2 / ew, y2 / eh))

    selected: list[tuple[float, float, float, float, float]] = []
    if len(candidates) >= 4:
        candidates.sort(key=lambda c: c[0])
        for c in candidates:
            if not selected or (c[0] - selected[-1][0]) >= 0.042:
                selected.append(c)
            if len(selected) >= num_strips:
                break

    if len(selected) >= 4:
        for i, (_, x1, y1, x2, y2) in enumerate(selected):
            col_a, col_b = (gold, cyan) if i % 2 == 0 else (cyan, gold)
            strips.append(
                NeonStripSpec(
                    p0=(round(x1, 4), round(y1, 4)),
                    p1=(round(x2, 4), round(y2, 4)),
                    color_a=col_a,
                    color_b=col_b,
                    phase=round(i * 0.35, 3),
                    width_px=4.5,
                )
            )
        return strips

    # Clean geometric perspective staircase tread fallback on open side opposite hero
    for i in range(num_strips):
        u = i / float(max(1, num_strips - 1))
        if place_right:
            x0 = (0.58 if aspect_portrait else 0.64) + 0.04 * u
            x1 = (0.91 if aspect_portrait else 0.89) + 0.03 * u
            y0 = (0.44 if aspect_portrait else 0.38) + 0.38 * u
            y1 = y0 + 0.038 + 0.02 * u
        else:
            x0 = (0.08 if aspect_portrait else 0.10) - 0.02 * u
            x1 = (0.40 if aspect_portrait else 0.35) - 0.03 * u
            y0 = (0.44 if aspect_portrait else 0.38) + 0.38 * u
            y1 = y0 + 0.038 + 0.02 * u
        col_a, col_b = (gold, cyan) if i % 2 == 0 else (cyan, gold)
        strips.append(
            NeonStripSpec(
                p0=(round(max(0.03, x0), 4), round(y0, 4)),
                p1=(round(min(0.97, x1), 4), round(y1, 4)),
                color_a=col_a,
                color_b=col_b,
                phase=round(i * 0.35, 3),
                width_px=4.5,
            )
        )
    return strips


def _map_archetype_for_preset(archetype: str, preset: str, rng: np.random.Generator, is_hero: bool = False) -> str:
    """Adapt an archetype to the requested thematic preset."""
    if preset == "festive_full":
        return archetype
    if preset == "christmas_pure":
        if is_hero and archetype not in CHRISTMAS_HERO_ARCHETYPES:
            return str(rng.choice(CHRISTMAS_HERO_ARCHETYPES))
        mapping = {
            "cyan_bonsai": "champagne_tree" if is_hero else "mini_pine",
            "pink_sakura": "red_ribbon_tree" if is_hero else "mini_pine",
            "autumn_ginkgo": "champagne_tree" if is_hero else "christmas_pine",
        }
        return mapping.get(archetype, archetype)
    if preset == "sakura_night":
        mapping = {
            "christmas_pine": "pink_sakura" if is_hero else "frosted_magnolia",
            "red_ribbon_tree": "pink_sakura",
            "champagne_tree": "pink_sakura",
            "mini_pine": "frosted_magnolia",
            "autumn_ginkgo": "pink_sakura",
        }
        return mapping.get(archetype, archetype)
    if preset == "cyber_bonsai":
        mapping = {
            "christmas_pine": "cyan_bonsai" if is_hero else "mini_pine",
            "red_ribbon_tree": "cyan_bonsai" if is_hero else "champagne_tree",
            "pink_sakura": "cyan_bonsai" if is_hero else "frosted_magnolia",
            "autumn_ginkgo": "champagne_tree",
        }
        return mapping.get(archetype, archetype)
    return archetype


def _is_star_tree(archetype: str) -> bool:
    return archetype in CHRISTMAS_HERO_ARCHETYPES


def auto_place_anchors(
    frame_rgb: np.ndarray,
    scene_role: str,
    preset: str,
    aspect_portrait: bool,
    seed: Optional[int] = 42,
    multi_tree: bool = False,
    scene_analysis: Optional[dict[str, Any]] = None,
) -> tuple[list[AnchorSpec], list[NeonStripSpec]]:
    """Analyze frame suitability, randomly pick an optimal 3D horizontal plane spot, and build hero anchor(s).

    Default (`multi_tree=False`): places exactly 1 heroic tree per scene/input on a real horizontal
    ground plane inside `content_box`, sized to true perspective & depth, ready for foreground Z-occlusion.
    Opt-in (`multi_tree=True`): additionally places flanking trees at distinct suitable spots.
    """
    resolved_seed = int(seed) if seed is not None else secrets.randbelow(2**31 - 1)
    rng = np.random.default_rng(resolved_seed)

    analysis = scene_analysis or {}
    content_box = tuple(analysis.get("content_box", (0.0, 0.0, 1.0, 1.0)))
    bx0, by0, bx1, by1 = content_box
    bw = max(0.15, float(bx1) - float(bx0))
    bh = max(0.15, float(by1) - float(by0))
    depth_map = analysis.get("depth_map")
    human_mask = analysis.get("human_mask")
    plane_map = analysis.get("plane_map")

    persp = estimate_scene_perspective(
        frame_rgb, content_box=content_box, depth_map=depth_map, plane_map=plane_map
    )
    horizon_y = float(persp["horizon_y"])
    pitch_deg = float(persp["camera_pitch_deg"])
    candidates, edges = _score_suitable_spots(
        frame_rgb,
        aspect_portrait=aspect_portrait,
        perspective=persp,
        content_box=content_box,
        depth_map=depth_map,
        human_mask=human_mask,
        plane_map=plane_map,
    )
    hx, hy, hs = _pick_random_spot(
        candidates,
        rng,
        aspect_portrait=aspect_portrait,
        horizon_y=horizon_y,
        pitch_deg=pitch_deg,
        content_box=content_box,
    )

    def make_anchor(
        x: float,
        y: float,
        scale: float,
        raw_arch: str,
        spawn_t: float,
        grow_dur: float = 1.45,
        gifts: int = 0,
        yaw: float = 0.0,
        hud_ids: Optional[list[str]] = None,
        idx_offset: int = 0,
        show_ribs: bool = True,
        show_star: Optional[bool] = None,
        reflection_strength: float = 0.62,
        depth_z: float = 1.0,
        comet_from: Optional[tuple[float, float]] = None,
        is_hero: bool = False,
    ) -> AnchorSpec:
        arch = _map_archetype_for_preset(raw_arch, preset, rng=rng, is_hero=is_hero)
        star_flag = _is_star_tree(arch) if show_star is None else (show_star and _is_star_tree(arch))
        actual_gifts = gifts if arch in CHRISTMAS_HERO_ARCHETYPES else 0
        dy_h = max(0.08 * bh, float(y) - horizon_y)
        persp_depth = round(float(np.clip(depth_z * (0.34 * bh / dy_h), 0.55, 1.85)), 3)
        return AnchorSpec(
            x=round(float(np.clip(x, bx0 + 0.10 * bw, bx1 - 0.10 * bw)), 4),
            y=round(float(np.clip(y, max(by0 + 0.50 * bh, horizon_y + 0.06 * bh), by1 - 0.08 * bh)), 4),
            scale=round(float(scale), 4),
            archetype=arch,
            spawn_t=round(float(spawn_t), 3),
            grow_dur=round(float(grow_dur), 3),
            gifts=actual_gifts,
            yaw=round(float(yaw), 3),
            hud_ids=list(hud_ids) if hud_ids else [],
            seed=int((resolved_seed + idx_offset * 17) & 0x7FFFFFFF),
            show_ribs=show_ribs,
            show_star=star_flag,
            reflection_strength=round(float(reflection_strength), 3),
            depth_z=persp_depth,
            comet_from=comet_from,
            pitch_deg=round(pitch_deg, 2),
            horizon_y=round(horizon_y, 4),
        )

    # Role-specific hero archetype, timing, HUD telemetry IDs, and subtle random yaw
    hero_yaw = float(rng.uniform(-0.24, 0.24))
    neon_strips: list[NeonStripSpec] = []

    if scene_role == "single":
        # Christmas-tree-first priority: pick 1 of the 3 hero Christmas trees.
        # On very bright white indoor rooms (luma > 0.62), favor deep-emerald pine/red_ribbon for max pop!
        bg_luma = float(np.mean(frame_rgb[::12, ::12])) / 255.0 if (frame_rgb is not None and frame_rgb.size > 0) else 0.4
        if bg_luma > 0.62:
            raw_hero = str(rng.choice(["christmas_pine", "red_ribbon_tree"]))
        else:
            raw_hero = str(rng.choice(CHRISTMAS_HERO_ARCHETYPES))
        hero_hud = ["380", "200"]
        spawn_t, grow_dur = 0.28, 2.20
    elif scene_role == "plaza":
        raw_hero = "christmas_pine"
        hero_hud = ["380", "200"]
        spawn_t, grow_dur = 0.50, 1.45
    elif scene_role == "bonsai":
        raw_hero = "cyan_bonsai"
        hero_hud = ["339", "254"]
        spawn_t, grow_dur = 0.22, 2.00
    elif scene_role == "sakura":
        raw_hero = "pink_sakura"
        hero_hud = ["340", "303"]
        spawn_t, grow_dur = 0.18, 1.40
    elif scene_role == "facade":
        raw_hero = "champagne_tree"
        hero_hud = ["348", "452", "269"]
        spawn_t, grow_dur = 0.24, 1.55
    elif scene_role == "finale":
        raw_hero = "red_ribbon_tree"
        hero_hud = ["512", "408"]
        spawn_t, grow_dur = 0.36, 1.35
    else:
        raw_hero = str(rng.choice(CHRISTMAS_HERO_ARCHETYPES))
        hero_hud = ["380", "200"]
        spawn_t, grow_dur = 0.45, 1.45

    # Tree-only clean default: no wall neon strips unless explicitly supplied via scene override / config
    _ = edges

    hero = make_anchor(
        x=hx,
        y=hy,
        scale=hs,
        raw_arch=raw_hero,
        spawn_t=spawn_t,
        grow_dur=grow_dur,
        gifts=3,
        yaw=hero_yaw,
        hud_ids=hero_hud,
        idx_offset=0,
        show_ribs=True,
        show_star=None,
        reflection_strength=0.64,
        depth_z=1.0,
        is_hero=True,
    )
    anchors: list[AnchorSpec] = [hero]

    if not multi_tree:
        return anchors, neon_strips

    # Opt-in --multi-tree: add flanking accents at spatially separated suitable spots
    s_mid = hs * 0.62
    s_small = hs * 0.46
    used_spots = [(hx, hy)]

    def pick_flank_spot(fallback_x: float, fallback_y: float) -> tuple[float, float]:
        for _, cx, cy, _ in candidates:
            if all(abs(cx - ux) >= 0.16 for ux, _ in used_spots):
                used_spots.append((cx, cy))
                return cx, cy
        fx = float(np.clip(fallback_x, 0.14, 0.86))
        fy = float(np.clip(fallback_y, 0.70, 0.90))
        used_spots.append((fx, fy))
        return fx, fy

    if scene_role == "plaza":
        lx, ly = pick_flank_spot(hx - 0.27, hy - 0.025)
        rx, ry = pick_flank_spot(hx + 0.25, hy - 0.015)
        frx, fry = pick_flank_spot(min(0.88, rx + 0.11), hy + 0.03)
        anchors.extend([
            make_anchor(lx, ly, s_small * 1.10, "mini_pine", 1.25, 1.05, yaw=-0.35, hud_ids=["142"], idx_offset=1, show_ribs=False, show_star=False, reflection_strength=0.45, depth_z=1.20),
            make_anchor(rx, ry, s_mid * 0.95, "autumn_ginkgo", 1.55, 1.10, yaw=0.42, hud_ids=["284"], idx_offset=2, show_ribs=False, show_star=False, reflection_strength=0.48, depth_z=1.12),
            make_anchor(frx, fry, s_small * 0.85, "frosted_magnolia", 1.88, 0.90, yaw=-0.20, idx_offset=3, show_ribs=False, show_star=False, reflection_strength=0.42, depth_z=0.92),
        ])
    elif scene_role == "sakura":
        sx, sy = pick_flank_spot(0.28 if hx > 0.5 else 0.72, hy - 0.02)
        anchors.append(
            make_anchor(
                sx, sy, s_mid * 1.02, "pink_sakura", 1.35, 1.15, yaw=-0.50, hud_ids=["538"],
                idx_offset=21, show_ribs=False, show_star=False, reflection_strength=0.48, depth_z=1.16,
                comet_from=(hx, round(max(0.12, hy - hs * 0.58), 4)),
            )
        )
    elif scene_role == "facade":
        rx, ry = pick_flank_spot(0.76 if hx < 0.5 else 0.24, hy - 0.02)
        anchors.append(
            make_anchor(rx, ry, s_small * 1.05, "mini_pine", 1.45, 1.05, yaw=0.38, idx_offset=31, show_ribs=False, show_star=False, reflection_strength=0.44, depth_z=1.18)
        )
    elif scene_role == "finale":
        lx, ly = pick_flank_spot(hx - 0.28, hy - 0.01)
        rx, ry = pick_flank_spot(hx + 0.23, hy - 0.02)
        frx, fry = pick_flank_spot(min(0.88, rx + 0.10), hy + 0.03)
        anchors.extend([
            make_anchor(lx, ly, s_mid * 1.02, "pink_sakura", 0.95, 1.05, yaw=-0.28, hud_ids=["316"], idx_offset=41, show_ribs=False, show_star=False, reflection_strength=0.50, depth_z=1.10),
            make_anchor(rx, ry, s_small * 1.12, "mini_pine", 1.35, 0.95, yaw=0.32, idx_offset=42, show_ribs=False, show_star=False, reflection_strength=0.46, depth_z=1.16),
            make_anchor(frx, fry, s_small * 0.84, "frosted_magnolia", 1.70, 0.85, yaw=-0.15, idx_offset=43, show_ribs=False, show_star=False, reflection_strength=0.42, depth_z=0.92),
        ])
    elif scene_role == "single":
        lx, ly = pick_flank_spot(hx - 0.27, hy - 0.015)
        rx, ry = pick_flank_spot(hx + 0.27, hy - 0.015)
        comet_origin = (hx, round(max(0.14, hy - hs * 0.72), 4))
        anchors.extend([
            make_anchor(lx, ly, s_mid * 0.98, "pink_sakura", 2.45, 1.35, yaw=-0.30, hud_ids=["340"], idx_offset=51, show_ribs=False, show_star=False, reflection_strength=0.50, depth_z=1.12, comet_from=comet_origin),
            make_anchor(rx, ry, s_mid * 0.94, "autumn_ginkgo", 3.60, 1.35, yaw=0.36, hud_ids=["452"], idx_offset=52, show_ribs=False, show_star=False, reflection_strength=0.50, depth_z=1.12, comet_from=(hx, round(max(0.16, hy - hs * 0.62), 4))),
        ])

    return anchors, neon_strips


def _snap_time_to_beat(t: float, beats: list[float], max_shift: float = 0.30) -> float:
    if not beats:
        return round(t, 4)
    nearest = min(beats, key=lambda b: abs(b - t))
    if abs(nearest - t) <= max_shift:
        return round(float(nearest), 4)
    return round(t, 4)


def _petals_for_role(role: str, preset: str, hero_archetype: Optional[str] = None) -> str:
    if preset == "sakura_night" or hero_archetype == "pink_sakura":
        return "sakura"
    if preset == "christmas_pure":
        return "snow" if role in ("plaza", "facade", "finale", "single") else "gold"
    if preset == "cyber_bonsai" or hero_archetype in ("cyan_bonsai", "autumn_ginkgo"):
        return "gold" if role in ("bonsai", "single") else "none"
    if role == "sakura":
        return "sakura"
    if role in ("finale", "single"):
        return "snow"
    if role == "facade":
        return "gold"
    return "none"


def _parse_anchor_override(item: dict, default_seed: int) -> AnchorSpec:
    arch = str(item.get("archetype", "christmas_pine"))
    if arch not in SUPPORTED_ARCHETYPES:
        raise ValueError(f"Unsupported archetype {arch!r}. Supported: {', '.join(SUPPORTED_ARCHETYPES)}")
    comet_from = item.get("comet_from")
    comet_tuple = (float(comet_from[0]), float(comet_from[1])) if comet_from is not None else None
    return AnchorSpec(
        x=float(item.get("x", 0.5)),
        y=float(item.get("y", 0.84)),
        scale=float(item.get("scale", 0.55)),
        archetype=arch,
        spawn_t=float(item.get("spawn_t", 0.4)),
        grow_dur=float(item.get("grow_dur", 1.4)),
        gifts=int(item.get("gifts", 0)),
        yaw=float(item.get("yaw", 0.0)),
        hud_ids=[str(h) for h in item.get("hud_ids", [])],
        seed=int(item.get("seed", default_seed)),
        show_ribs=bool(item.get("show_ribs", True)),
        show_star=bool(item.get("show_star", _is_star_tree(arch))),
        reflection_strength=float(item.get("reflection_strength", 0.58)),
        depth_z=float(item.get("depth_z", 1.0)),
        comet_from=comet_tuple,
        pitch_deg=float(item.get("pitch_deg", 0.0)),
        horizon_y=float(item.get("horizon_y", 0.50)),
    )


def _parse_strip_override(item: dict) -> NeonStripSpec:
    p0 = item["p0"]
    p1 = item["p1"]
    ca = item.get("color_a", (1.0, 0.82, 0.28))
    cb = item.get("color_b", (0.20, 0.96, 1.0))
    return NeonStripSpec(
        p0=(float(p0[0]), float(p0[1])),
        p1=(float(p1[0]), float(p1[1])),
        color_a=(float(ca[0]), float(ca[1]), float(ca[2])),
        color_b=(float(cb[0]), float(cb[1]), float(cb[2])),
        phase=float(item.get("phase", 0.0)),
        width_px=float(item.get("width_px", 4.5)),
    )


def _map_inputs_to_montage_indices(n_inputs: int) -> list[int]:
    if n_inputs <= 1:
        return [0, 0, 0, 0, 0]
    if n_inputs == 2:
        return [0, 1, 0, 1, 0]
    if n_inputs == 3:
        return [0, 1, 2, 1, 0]
    if n_inputs == 4:
        return [0, 1, 2, 3, 0]
    return [0, 1, 2, 3, 4]


def build_render_config(
    raw_cfg: dict[str, Any],
    probed_inputs: list[dict],
    first_frames: list[np.ndarray],
    beats_info: dict,
    scene_analyses: Optional[list[dict[str, Any]]] = None,
) -> RenderConfig:
    """Build a fully validated RenderConfig with suitable-spot randomized anchors & beat alignment."""
    inputs = [str(p) for p in raw_cfg.get("inputs", [])]
    if not inputs:
        raise ValueError("build_render_config requires at least one input path in raw_cfg['inputs'].")
    if len(probed_inputs) != len(inputs) or len(first_frames) != len(inputs):
        raise ValueError("probed_inputs and first_frames must match len(inputs).")

    # Resolve output paths
    out_raw = str(raw_cfg.get("out_mp4") or raw_cfg.get("out") or "").strip()
    if not out_raw:
        raise ValueError("Output path required ('out_mp4' or 'out').")
    out_path = Path(out_raw)
    if out_path.suffix.lower() == ".mp4":
        out_mp4 = str(out_path)
        default_qa = str(out_path.parent / "qa_keyframes.jpg")
    else:
        out_mp4 = str(out_path / "output.mp4")
        default_qa = str(out_path / "qa_keyframes.jpg")

    no_qa = bool(raw_cfg.get("no_qa", False))
    if "qa_path" in raw_cfg:
        qa_path = None if (no_qa or not raw_cfg["qa_path"]) else str(raw_cfg["qa_path"])
    else:
        qa_path = None if no_qa else default_qa

    # Validate preset & optional hero archetype
    preset = str(raw_cfg.get("preset", "festive_full")).strip().lower()
    if preset not in SUPPORTED_PRESETS:
        raise ValueError(f"Unsupported preset {preset!r}. Choose from: {', '.join(SUPPORTED_PRESETS)}")

    archetype_raw = raw_cfg.get("archetype")
    archetype = str(archetype_raw).strip().lower() if archetype_raw else None
    if archetype and archetype not in SUPPORTED_ARCHETYPES:
        raise ValueError(f"Unsupported archetype {archetype!r}. Choose from: {', '.join(SUPPORTED_ARCHETYPES)}")

    # Mode: auto -> single for 1 input, montage for 2+ inputs
    mode_req = str(raw_cfg.get("mode", "auto")).strip().lower()
    if mode_req == "auto":
        mode = "single" if len(inputs) == 1 else "montage"
    elif mode_req in ("montage", "single"):
        mode = mode_req
    else:
        raise ValueError(f"Invalid mode {mode_req!r}. Use auto, montage, or single.")

    # Default = 1 hero tree per scene/input unless multi_tree=True
    multi_tree = bool(raw_cfg.get("multi_tree", False))

    # Audio mode & bgm path
    bgm_raw = raw_cfg.get("bgm_path") or raw_cfg.get("bgm")
    bgm_path = str(bgm_raw) if bgm_raw else None
    audio_mode = str(raw_cfg.get("audio_mode") or raw_cfg.get("audio") or "reference").strip().lower()
    if bgm_path and audio_mode == "reference":
        audio_mode = "bgm"
    if audio_mode not in SUPPORTED_AUDIO_MODES:
        raise ValueError(f"Unsupported audio_mode {audio_mode!r}. Choose from: {', '.join(SUPPORTED_AUDIO_MODES)}")

    bgm_volume = float(raw_cfg.get("bgm_volume", 1.0))
    sfx_volume = float(raw_cfg.get("sfx_volume", 0.45))
    crf = int(raw_cfg.get("crf", 18))

    # Default seed=None -> fresh random seed each run; stored on RenderConfig for reproducibility
    seed_raw = raw_cfg.get("seed")
    seed = int(seed_raw) if seed_raw is not None else secrets.randbelow(2**31 - 1)

    grade_strength = float(np.clip(float(raw_cfg.get("grade_strength", raw_cfg.get("grade", 0.0))), 0.0, 1.0))
    fps = int(np.clip(int(raw_cfg.get("fps", 30)), 15, 60))

    # Resolution
    if raw_cfg.get("width") and raw_cfg.get("height"):
        width = _make_even(int(raw_cfg["width"]))
        height = _make_even(int(raw_cfg["height"]))
    else:
        aspect = str(raw_cfg.get("aspect", "auto"))
        max_size = int(raw_cfg.get("max_size", 1920))
        width, height = resolve_canvas_size(aspect, probed_inputs, max_size=max_size)
    aspect_portrait = height > width

    # Tree-only clean defaults: cold_open & flashback default OFF; Matrix green code-rain outro defaults ON
    cold_open = bool(raw_cfg.get("cold_open", False))
    if mode == "single":
        cold_open = False
    flashback = bool(raw_cfg.get("flashback", False))
    if mode == "single":
        flashback = False
    matrix_outro = bool(raw_cfg.get("matrix_outro", True))

    # Natural duration (NEVER force short inputs to stretch out to play the whole 21s track!):
    # - 1 photo: ~5.0s (1 crisp complete bouncy tree emergence + brief sparkle hold)
    # - 1 video: follows uploaded video's own natural duration (clamped [3.0s, 21.0s])
    # - N inputs (2+): 1 scene per input (~4.5s per photo; natural clip dur [3.5s..7.0s] per video)
    dur_override = raw_cfg.get("duration")
    per_scene_durs: list[float] = []
    if mode == "single":
        is_vid0 = bool(probed_inputs[0].get("is_video", False))
        src_dur0 = float(probed_inputs[0].get("duration", 0.0) or 0.0)
        if dur_override is not None and float(dur_override) > 0.0:
            duration = max(2.5, float(dur_override))
        elif is_vid0 and src_dur0 >= 2.0:
            duration = round(float(np.clip(src_dur0, 3.0, REF_DURATION_SEC)), 3)
        else:
            duration = SINGLE_MATRIX_DEFAULT_DURATION if matrix_outro else SINGLE_DEFAULT_DURATION
    else:
        for p_info in probed_inputs:
            if bool(p_info.get("is_video", False)) and float(p_info.get("duration", 0.0) or 0.0) >= 2.0:
                per_scene_durs.append(round(float(np.clip(float(p_info["duration"]), 3.5, 7.0)), 3))
            else:
                per_scene_durs.append(4.5)
        natural_total = sum(per_scene_durs) + (REF_MATRIX_OUTRO_DUR if matrix_outro else 0.0)
        if dur_override is not None and float(dur_override) > 0.0:
            duration = max(3.0, float(dur_override))
        else:
            duration = round(natural_total, 3)

    matrix_outro_dur = float(raw_cfg.get("matrix_outro_dur", REF_MATRIX_OUTRO_DUR)) if matrix_outro else 0.0
    matrix_outro_dur = min(matrix_outro_dur, max(0.0, duration * 0.30))

    # Extract & align beats to the final timeline
    bpm = float(beats_info.get("bpm", REF_BPM))
    raw_beats = [float(b) for b in beats_info.get("beats", [])]
    slice_offset = reference_slice_offset(mode=mode, duration=duration, audio_mode=audio_mode)

    if raw_beats:
        shifted = [round(b - slice_offset, 4) for b in raw_beats if -1e-4 <= (b - slice_offset) <= duration + 1e-4]
        beat_step = 60.0 / max(60.0, bpm)
        if not shifted:
            shifted = [round(t, 4) for t in np.arange(0.0, duration, beat_step)]
        else:
            while shifted[-1] + beat_step <= duration + 1e-4:
                shifted.append(round(shifted[-1] + beat_step, 4))
        beats = shifted
    else:
        beat_step = 60.0 / max(60.0, bpm)
        beats = [round(t, 4) for t in np.arange(0.0, duration, beat_step)]

    scene_overrides = raw_cfg.get("scenes") or []
    scenes: list[SceneSpec] = []
    flashback_clips: list[tuple[float, float, int]] = []

    # Optional user scale / scale_mult override (default None -> natural planar perspective sizing ~0.24-0.45)
    scale_override = raw_cfg.get("scale")
    scale_mult = float(raw_cfg.get("scale_mult", 1.0)) if raw_cfg.get("scale_mult") is not None else 1.0

    def _apply_scale_override(ancs: list[AnchorSpec]) -> None:
        if scale_override is None and abs(scale_mult - 1.0) <= 1e-4:
            return
        for idx_a, a in enumerate(ancs):
            base_s = a.scale
            if scale_override is not None:
                sv = float(scale_override)
                if sv <= 0.75:
                    # Explicit normalized height for hero; keep flanking ratio proportional
                    hero_ref = max(0.15, ancs[0].scale) if idx_a > 0 else base_s
                    new_s = sv if idx_a == 0 else sv * (base_s / hero_ref)
                else:
                    # Values > 0.75 treated as scale multiplier (e.g. --scale 1.2)
                    new_s = base_s * sv
            else:
                new_s = base_s
            new_s *= scale_mult
            a.scale = round(float(np.clip(new_s, 0.14, max(0.22, min(0.75, a.y - 0.06)))), 4)

    if mode == "single":
        analysis0 = scene_analyses[0] if (scene_analyses and len(scene_analyses) > 0) else {}
        cbox0 = tuple(analysis0.get("content_box", (0.0, 0.0, 1.0, 1.0)))
        anchors, neon_strips = auto_place_anchors(
            frame_rgb=first_frames[0],
            scene_role="single",
            preset=preset,
            aspect_portrait=aspect_portrait,
            seed=seed,
            multi_tree=multi_tree,
            scene_analysis=analysis0,
        )
        _apply_scale_override(anchors)
        if archetype and anchors:
            anchors[0].archetype = archetype
            anchors[0].show_star = _is_star_tree(archetype)
            anchors[0].gifts = 3 if archetype in CHRISTMAS_HERO_ARCHETYPES else 0
            if archetype != "cyan_bonsai" and preset != "cyber_bonsai":
                neon_strips = []

        active_span = max(1.6, duration - matrix_outro_dur)
        if abs(active_span - SINGLE_DEFAULT_DURATION) > 0.35:
            ratio = active_span / SINGLE_DEFAULT_DURATION
            for a in anchors:
                new_spawn = max(0.10, a.spawn_t * ratio)
                # Ensure Stage 4 climax crown-star elastic pop (u=1.25) completes cleanly before hold/outro!
                max_grow = max(0.40, (active_span * 0.82 - new_spawn) / 1.25)
                new_grow = min(max_grow, max(0.45, a.grow_dur * min(1.20, ratio)))
                a.spawn_t = round(new_spawn, 3)
                a.grow_dur = round(new_grow, 3)

        persp0 = estimate_scene_perspective(
            first_frames[0],
            content_box=cbox0,
            depth_map=analysis0.get("depth_map"),
            plane_map=analysis0.get("plane_map"),
        )
        # Pure tree-only clean single scene: zero crop/pan, zero background petals/strips/comets
        sc = SceneSpec(
            index=0,
            source_path=inputs[0],
            is_video=bool(probed_inputs[0].get("is_video", False)),
            start_t=0.0,
            end_t=round(duration, 4),
            preset=preset,
            role="single",
            anchors=anchors,
            neon_strips=[],
            bouncing_ball=False,
            tilt_up_intro=False,
            petals="none",
            grade_strength=grade_strength,
            incoming_comet=None,
            horizon_y=float(persp0["horizon_y"]),
            vp_x=float(persp0["vp_x"]),
            camera_pitch_deg=float(persp0["camera_pitch_deg"]),
            content_box=cbox0,
        )
        if scene_overrides and isinstance(scene_overrides[0], dict):
            _apply_scene_override(sc, scene_overrides[0], seed)
        scenes.append(sc)

    else:
        # Multi-input mode: EXACTLY 1 scene per uploaded photo/video (never duplicates inputs to pad 21s!)
        # Christmas-tree-first, zero-duplicate archetype sequence across all inputs:
        #   - 1~3 inputs: distinct Christmas trees (christmas_pine / red_ribbon_tree / champagne_tree)
        #   - 4~8 inputs: all 3 Christmas trees first, then distinct non-repeating botanicals (pink_sakura, cyan_bonsai, ...)
        n_scenes = len(inputs)
        cold_end = 0.28 if cold_open else 0.0
        # Reserve matrix_outro_dur strictly on the tail of the final scene so every input keeps full live growth time
        live_usable = max(1.0, duration - cold_end - matrix_outro_dur)
        raw_sum = sum(per_scene_durs) if per_scene_durs else float(n_scenes) * 4.5
        t_scale = live_usable / max(raw_sum, 0.5)

        seq_rng = np.random.default_rng((seed ^ 0x5A3C91) & 0x7FFFFFFF)
        xmas_order = list(CHRISTMAS_HERO_ARCHETYPES)
        seq_rng.shuffle(xmas_order)
        extra_order = ["pink_sakura", "cyan_bonsai", "autumn_ginkgo", "mini_pine", "frosted_magnolia"]
        seq_rng.shuffle(extra_order)
        if preset == "christmas_pure":
            base_unique = xmas_order + ["mini_pine"]
        elif preset == "sakura_night":
            base_unique = ["pink_sakura", "frosted_magnolia"] + xmas_order + ["autumn_ginkgo"]
        elif preset == "cyber_bonsai":
            base_unique = ["cyan_bonsai"] + xmas_order + ["pink_sakura", "autumn_ginkgo"]
        else:
            base_unique = xmas_order + extra_order

        if archetype:
            base_unique = [archetype] + [a for a in base_unique if a != archetype]

        scene_archetypes: list[str] = []
        while len(scene_archetypes) < n_scenes:
            batch = list(base_unique)
            if scene_archetypes and batch[0] == scene_archetypes[-1] and len(batch) > 1:
                batch.append(batch.pop(0))
            scene_archetypes.extend(batch)
        scene_archetypes = scene_archetypes[:n_scenes]

        # Smart contrast routing: if champagne_tree is assigned alongside deep-green Christmas trees,
        # place champagne_tree on the darker photo and deep-emerald pine/red_ribbon on bright white-wall photos!
        if (
            not archetype
            and "champagne_tree" in scene_archetypes
            and any(a in ("christmas_pine", "red_ribbon_tree") for a in scene_archetypes)
            and len(scene_archetypes) == len(first_frames)
        ):
            lumas = []
            for idx_l, frm_l in enumerate(first_frames):
                an_l = scene_analyses[idx_l] if (scene_analyses and idx_l < len(scene_analyses)) else {}
                lx0, ly0, lx1, ly1 = an_l.get("content_box", (0.0, 0.0, 1.0, 1.0))
                fh_l, fw_l = frm_l.shape[:2]
                crop_l = frm_l[int(ly0 * fh_l) : max(1, int(ly1 * fh_l)), int(lx0 * fw_l) : max(1, int(lx1 * fw_l))]
                lumas.append(float(np.mean(crop_l[::8, ::8])) / 255.0)
            champ_i = scene_archetypes.index("champagne_tree")
            dark_cands = [
                j for j, a in enumerate(scene_archetypes)
                if a in ("christmas_pine", "red_ribbon_tree")
            ]
            if dark_cands:
                best_dark = min(dark_cands, key=lambda j: lumas[j])
                if lumas[champ_i] > lumas[best_dark] + 0.06 and lumas[champ_i] > 0.50:
                    scene_archetypes[champ_i], scene_archetypes[best_dark] = (
                        scene_archetypes[best_dark],
                        scene_archetypes[champ_i],
                    )

        arch_to_role = {
            "christmas_pine": "plaza",
            "cyan_bonsai": "bonsai",
            "pink_sakura": "sakura",
            "champagne_tree": "facade",
            "red_ribbon_tree": "finale",
        }
        arch_to_hud = {
            "christmas_pine": ["380", "200"],
            "red_ribbon_tree": ["512", "408"],
            "champagne_tree": ["348", "452", "269"],
            "cyan_bonsai": ["339", "254"],
            "pink_sakura": ["340", "303"],
            "autumn_ginkgo": ["284", "348"],
            "frosted_magnolia": ["216", "340"],
            "mini_pine": ["142", "286"],
        }

        bounds: list[tuple[str, float, float]] = []
        t_cur = cold_end
        for si in range(n_scenes):
            sc_len = (per_scene_durs[si] if si < len(per_scene_durs) else 4.5) * t_scale
            t_next = duration if si == n_scenes - 1 else round(t_cur + sc_len, 4)
            bounds.append((arch_to_role.get(scene_archetypes[si], "single"), round(t_cur, 4), round(t_next, 4)))
            t_cur = t_next

        if flashback and n_scenes >= 3:
            step = 0.20
            fb_sc = bounds[min(n_scenes - 1, 3)]
            fb_start = max(fb_sc[1] + 0.6, fb_sc[2] - 3 * step - 0.5)
            flashback_clips = [
                (round(fb_start, 4), round(fb_start + step, 4), min(2, n_scenes - 1)),
                (round(fb_start + step, 4), round(fb_start + 2 * step, 4), min(1, n_scenes - 1)),
                (round(fb_start + 2 * step, 4), round(fb_start + 3 * step, 4), 0),
            ]

        for si, (role, t0, t1) in enumerate(bounds):
            ov = scene_overrides[si] if (si < len(scene_overrides) and isinstance(scene_overrides[si], dict)) else {}
            in_idx = max(0, min(len(inputs) - 1, int(ov.get("input_index", si))))
            src_path = str(ov.get("source_path") or ov.get("source") or inputs[in_idx])
            is_vid = bool(probed_inputs[in_idx].get("is_video", False))
            sc_role = str(ov.get("role", role))
            sc_preset = str(ov.get("preset", preset))

            analysis_i = scene_analyses[in_idx] if (scene_analyses and in_idx < len(scene_analyses)) else {}
            cbox_i = tuple(analysis_i.get("content_box", (0.0, 0.0, 1.0, 1.0)))
            anchors, _ = auto_place_anchors(
                frame_rgb=first_frames[in_idx],
                scene_role=sc_role,
                preset=sc_preset,
                aspect_portrait=aspect_portrait,
                seed=(seed + si * 101) & 0x7FFFFFFF,
                multi_tree=multi_tree,
                scene_analysis=analysis_i,
            )
            _apply_scale_override(anchors)
            if anchors:
                chosen_arch = scene_archetypes[si]
                anchors[0].archetype = chosen_arch
                anchors[0].show_star = _is_star_tree(chosen_arch)
                anchors[0].gifts = 3 if chosen_arch in CHRISTMAS_HERO_ARCHETYPES else 0
                anchors[0].hud_ids = list(arch_to_hud.get(chosen_arch, ["380", "200"]))

            sc_dur = max(1.0, t1 - t0)
            active_sc = max(1.0, sc_dur - (matrix_outro_dur if (si == n_scenes - 1 and matrix_outro) else 0.0))
            for a in anchors:
                a.spawn_t = round(min(0.32, active_sc * 0.08), 3)
                a.grow_dur = round(min(2.20, max(0.85, (active_sc * 0.72 - a.spawn_t) / 1.25)), 3)

            persp_i = estimate_scene_perspective(
                first_frames[in_idx],
                content_box=cbox_i,
                depth_map=analysis_i.get("depth_map"),
                plane_map=analysis_i.get("plane_map"),
            )
            sc = SceneSpec(
                index=si,
                source_path=src_path,
                is_video=is_vid,
                start_t=round(t0, 4),
                end_t=round(t1, 4),
                preset=sc_preset,
                role=sc_role,
                anchors=anchors,
                neon_strips=[],
                bouncing_ball=False,
                tilt_up_intro=False,
                petals="none",
                grade_strength=grade_strength,
                outgoing_comet=None,
                incoming_comet=None,
                horizon_y=float(persp_i["horizon_y"]),
                vp_x=float(persp_i["vp_x"]),
                camera_pitch_deg=float(persp_i["camera_pitch_deg"]),
                content_box=cbox_i,
            )
            if ov:
                _apply_scene_override(sc, ov, (seed + si * 101) & 0x7FFFFFFF)
            scenes.append(sc)

    return RenderConfig(
        inputs=inputs,
        out_mp4=out_mp4,
        qa_path=qa_path,
        width=width,
        height=height,
        fps=fps,
        mode=mode,
        duration=round(duration, 4),
        audio_mode=audio_mode,
        bgm_path=bgm_path,
        bgm_volume=bgm_volume,
        sfx_volume=sfx_volume,
        crf=crf,
        preset=preset,
        archetype=archetype,
        cold_open=cold_open,
        flashback=flashback,
        matrix_outro=matrix_outro,
        matrix_outro_dur=round(matrix_outro_dur, 4),
        grade_strength=grade_strength,
        seed=seed,
        scenes=scenes,
        beats=beats,
        bpm=round(bpm, 3),
        flashback_clips=flashback_clips,
        multi_tree=multi_tree,
    )


def _apply_scene_override(sc: SceneSpec, ov: dict, base_seed: int) -> None:
    if "horizon_y" in ov:
        sc.horizon_y = float(np.clip(float(ov["horizon_y"]), 0.05, 0.85))
    if "vp_x" in ov:
        sc.vp_x = float(np.clip(float(ov["vp_x"]), 0.05, 0.95))
    if "camera_pitch_deg" in ov:
        sc.camera_pitch_deg = float(np.clip(float(ov["camera_pitch_deg"]), -25.0, 40.0))
    if "anchors" in ov and isinstance(ov["anchors"], list):
        sc.anchors = [_parse_anchor_override(a, (base_seed + idx * 17) & 0x7FFFFFFF) for idx, a in enumerate(ov["anchors"])]
        for a, raw_a in zip(sc.anchors, ov["anchors"]):
            if "pitch_deg" not in raw_a:
                a.pitch_deg = sc.camera_pitch_deg
            if "horizon_y" not in raw_a:
                a.horizon_y = sc.horizon_y
    if "neon_strips" in ov and isinstance(ov["neon_strips"], list):
        sc.neon_strips = [_parse_strip_override(s) for s in ov["neon_strips"]]
    if "bouncing_ball" in ov:
        sc.bouncing_ball = bool(ov["bouncing_ball"])
    if "tilt_up_intro" in ov:
        sc.tilt_up_intro = bool(ov["tilt_up_intro"])
    if "petals" in ov:
        sc.petals = str(ov["petals"])
    if "grade_strength" in ov:
        sc.grade_strength = float(np.clip(float(ov["grade_strength"]), 0.0, 1.0))
    if "outgoing_comet" in ov:
        sc.outgoing_comet = ov["outgoing_comet"]
    if "incoming_comet" in ov:
        sc.incoming_comet = ov["incoming_comet"]
