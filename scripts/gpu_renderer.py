"""GPU-accelerated (ModernGL OpenGL 3.3) 3D instanced voxel scene renderer with pure-NumPy/OpenCV
CPU fallback for `voxel-vibe-christmas`.

Renders:
  - Instanced 3D micro-voxel trees/gifts/stars with directional warm-key + cool-sky + rim shading,
    bevel micro-contrast, elastic spring pop-in, and beat-synced emissive fairy-light twinkle.
  - 3D curved golden pagoda rib-cage skeleton fading out smoothly as voxels fill in.
  - 3D perspective golden CAD wireframe HUD bounding boxes + crisp 3-digit telemetry tags.
  - True 3D mirrored wet-ground reflection pass across y=0 with vertical Fresnel fade,
    anisotropic wet-floor blur, and colored radial ambient ground bounce light pools.
  - Ground spawn beacons, orbiting golden magic spiral sparkle comets, 4-point starburst flares,
    glowing 5-point crown stars, parabolic shooting-star comets, beat-synced stair neon strips
    with bouncing 3D ornament ball, and drifting sakura / snow / gold atmospheric particles.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

_MODERNGL_MOD: Any = None
_MODERNGL_CHECKED: bool = False


def _load_moderngl() -> Any:
    """Strictly lazy optional import of moderngl so pure-CPU sandboxes never require it."""
    global _MODERNGL_MOD, _MODERNGL_CHECKED
    if not _MODERNGL_CHECKED:
        _MODERNGL_CHECKED = True
        try:
            import moderngl as _mgl  # type: ignore

            _MODERNGL_MOD = _mgl
        except Exception:
            _MODERNGL_MOD = None
    return _MODERNGL_MOD


SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
ASSETS_DIR = SKILL_DIR / "assets"

# Voxel kind constants matching voxel_archetypes.py
KIND_FOLIAGE = 0
KIND_ORNAMENT = 1
KIND_FAIRY_LIGHT = 2
KIND_STAR = 3
KIND_GIFT_BOX = 4
KIND_GIFT_RIBBON = 5

# 12 edge index pairs for an axis-aligned 3D bounding box (8 corners)
_BOX_EDGE_IDX = (
    (0, 1), (1, 2), (2, 3), (3, 0),  # bottom loop
    (4, 5), (5, 6), (6, 7), (7, 4),  # top loop
    (0, 4), (1, 5), (2, 6), (3, 7),  # vertical pillars
)

# ---------------------------------------------------------------------------
# GLSL 330 Shaders
# ---------------------------------------------------------------------------

_CUBE_VERT_SRC = """
#version 330 core

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec3 in_normal;
layout(location = 2) in vec2 in_uv;

layout(location = 3) in vec3 inst_center;
layout(location = 4) in vec3 inst_size;
layout(location = 5) in vec3 inst_color;
layout(location = 6) in float inst_emissive;
layout(location = 7) in float inst_scale;

uniform mat4 u_mvp;
uniform mat3 u_normal_mat;
uniform float u_mirror;

out vec3 v_normal;
out vec3 v_color;
out float v_emissive;
out vec2 v_uv;
out float v_local_y;

void main() {
    vec3 local_p = inst_center + in_pos * (inst_size * inst_scale);
    v_local_y = max(local_p.y, 0.0);
    vec3 n = in_normal;
    if (u_mirror < 0.0) {
        local_p.y = -local_p.y;
        n.y = -n.y;
    }
    gl_Position = u_mvp * vec4(local_p, 1.0);
    v_normal = normalize(u_normal_mat * n);
    v_color = inst_color;
    v_emissive = inst_emissive;
    v_uv = in_uv;
}
"""

_CUBE_FRAG_SRC = """
#version 330 core

in vec3 v_normal;
in vec3 v_color;
in float v_emissive;
in vec2 v_uv;
in float v_local_y;

uniform float u_beat_pulse;
uniform float u_mirror;
uniform float u_refl_strength;

out vec4 fragColor;

void main() {
    vec3 N = normalize(v_normal);

    // Warm key light (upper-front-right), cool midnight sky fill, crisp back-left rim
    vec3 L_key = normalize(vec3(0.52, 0.78, 0.64));
    vec3 L_rim = normalize(vec3(-0.62, 0.48, -0.58));

    float ndl = max(dot(N, L_key), 0.0);
    float hemi = 0.5 + 0.5 * N.y;
    float rim = pow(max(dot(N, L_rim), 0.0), 2.2) * 0.42;

    // Subtle specular sheen along forward-top faces for glossy ornaments & gift boxes
    vec3 V = vec3(0.0, 0.14, 0.99);
    vec3 H = normalize(L_key + V);
    float spec = pow(max(dot(N, H), 0.0), 22.0) * 0.24;

    // Subtle micro-bevel accent near voxel face borders for crisp Cinema4D-style cube readability
    vec2 edge_d = min(v_uv, 1.0 - v_uv);
    float edge_min = min(edge_d.x, edge_d.y);
    float bevel = 1.0 + 0.14 * (1.0 - smoothstep(0.0, 0.14, edge_min));

    vec3 key_col = vec3(1.16, 1.06, 0.92) * (0.20 + 0.86 * ndl);
    vec3 sky_col = mix(vec3(0.14, 0.18, 0.28), vec3(0.32, 0.40, 0.56), hemi) * 0.62;
    vec3 rim_col = vec3(0.70, 0.78, 0.96) * rim;

    vec3 lit = v_color * (key_col + sky_col) * bevel + rim_col * (0.35 + 0.65 * v_color) + vec3(1.0, 0.95, 0.86) * spec;

    // Smooth blend toward self-illuminated incandescent emissive glow
    float em = clamp(v_emissive, 0.0, 1.5);
    float em_blend = clamp(em, 0.0, 1.0);
    float boost = 1.0 + 0.34 * em + 0.14 * u_beat_pulse * em_blend;
    vec3 hot_tint = mix(v_color, vec3(1.0, 0.98, 0.92), clamp((em - 0.65) * 0.65, 0.0, 0.45));
    vec3 em_col = hot_tint * boost;

    vec3 rgb = mix(lit, em_col, em_blend);
    float alpha = 1.0;

    if (u_mirror < 0.0) {
        // Wet-ground Fresnel vertical attenuation: strongest near y=0 contact line
        float fresnel = exp(-v_local_y * 2.15) * clamp(1.0 - v_local_y * 0.62, 0.0, 1.0);
        alpha = clamp(u_refl_strength * (0.28 + 0.72 * fresnel) * (0.72 + 0.42 * em_blend), 0.0, 0.92);
        rgb = rgb * (0.76 + 0.34 * em_blend);
    }

    rgb = clamp(rgb, 0.0, 1.0);
    fragColor = vec4(rgb * alpha, alpha);
}
"""

_LINE_VERT_SRC = """
#version 330 core

layout(location = 0) in vec3 in_pos;
layout(location = 1) in vec4 in_color;

uniform mat4 u_mvp;
uniform float u_mirror;

out vec4 v_color;

void main() {
    vec3 p = in_pos;
    if (u_mirror < 0.0) {
        p.y = -p.y;
    }
    gl_Position = u_mvp * vec4(p, 1.0);
    v_color = in_color;
}
"""

_LINE_FRAG_SRC = """
#version 330 core

in vec4 v_color;
out vec4 fragColor;

void main() {
    float a = clamp(v_color.a, 0.0, 1.0);
    vec3 rgb = clamp(v_color.rgb, 0.0, 1.0);
    fragColor = vec4(rgb * a, a);
}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get(obj: Any, key: str, default: Any = None) -> Any:
    """Duck-type getter supporting both dataclass attributes and dicts."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = _clamp((x - edge0) / (edge1 - edge0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def elastic_spring(t: float, freq: float = 14.0, decay: float = 5.8) -> float:
    """Underdamped elastic spring step response: snappy launch -> overshoot -> rebound -> settle."""
    if t <= 0.0:
        return 0.0
    if t >= 1.85:
        return 1.0
    return 1.0 - math.exp(-decay * t) * math.cos(freq * t)


def _elastic_spring_np(t: np.ndarray, freq: float = 14.0, decay: float = 5.8) -> np.ndarray:
    """Vectorized underdamped elastic spring response on float32 arrays."""
    out = np.zeros_like(t, dtype=np.float32)
    pos = t > 0.0
    if np.any(pos):
        tp = t[pos]
        val = 1.0 - np.exp(-float(decay) * tp) * np.cos(float(freq) * tp)
        out[pos] = np.where(tp >= 1.85, 1.0, val)
    return out


def _union_roi(
    a: Optional[tuple[int, int, int, int]],
    b: Optional[tuple[int, int, int, int]],
) -> Optional[tuple[int, int, int, int]]:
    if a is None:
        return b
    if b is None:
        return a
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _clip_roi(
    roi: Optional[tuple[int, int, int, int]], w: int, h: int
) -> Optional[tuple[int, int, int, int]]:
    if roi is None:
        return None
    x0 = max(0, min(w, int(roi[0])))
    y0 = max(0, min(h, int(roi[1])))
    x1 = max(0, min(w, int(roi[2])))
    y1 = max(0, min(h, int(roi[3])))
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _build_unit_cube_mesh() -> tuple[np.ndarray, np.ndarray]:
    """Build 24-vertex, 36-index unit cube [-0.5, 0.5]^3 with outward normals and per-face UVs.

    Vertex layout: 8 float32s per vertex -> (x, y, z, nx, ny, nz, u, v).
    """
    h = 0.5
    faces = [
        # +Z front
        ((-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h), (0.0, 0.0, 1.0)),
        # -Z back
        ((h, -h, -h), (-h, -h, -h), (-h, h, -h), (h, h, -h), (0.0, 0.0, -1.0)),
        # +X right
        ((h, -h, h), (h, -h, -h), (h, h, -h), (h, h, h), (1.0, 0.0, 0.0)),
        # -X left
        ((-h, -h, -h), (-h, -h, h), (-h, h, h), (-h, h, -h), (-1.0, 0.0, 0.0)),
        # +Y top
        ((-h, h, h), (h, h, h), (h, h, -h), (-h, h, -h), (0.0, 1.0, 0.0)),
        # -Y bottom
        ((-h, -h, -h), (h, -h, -h), (h, -h, h), (-h, -h, h), (0.0, -1.0, 0.0)),
    ]
    uvs = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))

    verts: list[list[float]] = []
    indices: list[int] = []
    for fi, (p0, p1, p2, p3, n) in enumerate(faces):
        base = fi * 4
        for pt, uv in zip((p0, p1, p2, p3), uvs):
            verts.append([pt[0], pt[1], pt[2], n[0], n[1], n[2], uv[0], uv[1]])
        indices.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    return (
        np.asarray(verts, dtype=np.float32),
        np.asarray(indices, dtype=np.uint32),
    )


def _perspective_matrix(fov_y_rad: float, aspect: float, near: float, far: float) -> np.ndarray:
    f = 1.0 / math.tan(0.5 * fov_y_rad)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = (2.0 * far * near) / (near - far)
    m[3, 2] = -1.0
    return m


def _build_anchor_camera(
    ax: float,
    ay: float,
    eff_scale: float,
    yaw: float,
    depth_z: float,
    width: int,
    height: int,
    fov_y_deg: float = 38.0,
    pitch_deg: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Compute exact 4x4 row-major MVP matrix and 3x3 normal rotation matrix for an anchor.

    Guarantees:
      - Local (0, 0, 0) projects to exact pixel (ax * width, ay * height).
      - Local (0, 1, 0) projects to exact pixel (ax * width, (ay - eff_scale) * height).
      - Slight downward camera pitch gives authentic 3D depth on gifts, canopies, and reflections.

    Returns `(mvp_row_major, normal_rot_3x3, world_scale, cam_dist)`.
    """
    aspect = float(width) / float(max(height, 1))
    fov_rad = math.radians(fov_y_deg)
    f = 1.0 / math.tan(0.5 * fov_rad)
    pitch = math.radians(pitch_deg)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    ndc_x0 = 2.0 * ax - 1.0
    ndc_y0 = 1.0 - 2.0 * ay
    ndc_y1 = ndc_y0 + 2.0 * eff_scale

    # Place anchor along -Z in camera space ordered by depth_z
    dz = max(0.35, float(depth_z))
    cam_dist = 3.2 + 1.35 * dz

    # Exact linear solve so local (0,1,0) lands on ndc_y1 after pitch + perspective divide
    denom = max(0.45, f * cp + ndc_y1 * sp)
    world_scale = (2.0 * eff_scale * cam_dist) / denom

    # Camera-space base origin so local (0,0,0) lands on (ndc_x0, ndc_y0)
    x0 = ndc_x0 * cam_dist * aspect / f
    y0 = ndc_y0 * cam_dist / f
    z0 = -cam_dist

    # R_yaw around Y: [cy, 0, sy; 0, 1, 0; -sy, 0, cy]
    r_yaw = np.array(
        [
            [cy, 0.0, sy],
            [0.0, 1.0, 0.0],
            [-sy, 0.0, cy],
        ],
        dtype=np.float32,
    )
    # Camera pitched down by `pitch` around X:
    # world +Y -> (0, cp, sp) [closer to camera along +Z], world +Z -> (0, -sp, cp) [lower on screen]
    r_pitch = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, cp, -sp],
            [0.0, sp, cp],
        ],
        dtype=np.float32,
    )
    rot3 = (r_pitch @ r_yaw).astype(np.float32)

    mv = np.eye(4, dtype=np.float32)
    mv[:3, :3] = rot3 * float(world_scale)
    mv[0, 3] = float(x0)
    mv[1, 3] = float(y0)
    mv[2, 3] = float(z0)

    proj = _perspective_matrix(fov_rad, aspect, near=0.25, far=40.0)
    mvp = (proj @ mv).astype(np.float32)
    return mvp, rot3, float(world_scale), float(cam_dist)


def _project_points(
    pts_local: np.ndarray,
    mvp: np.ndarray,
    width: int,
    height: int,
    mirror: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project `(N, 3)` local points via row-major `mvp` to `(px, py, z_ndc)` top-down pixel coords."""
    p = np.asarray(pts_local, dtype=np.float32)
    if p.ndim == 1:
        p = p.reshape(1, 3)
    if mirror:
        m = mvp.copy()
        m[:, 1] = -m[:, 1]
    else:
        m = mvp
    clip_xyz = p @ m[:3, :3].T + m[:3, 3]
    clip_w = p @ m[3, :3] + m[3, 3]
    inv_w = 1.0 / np.where(np.abs(clip_w) < 1e-5, 1e-5, clip_w)
    ndc_x = clip_xyz[:, 0] * inv_w
    ndc_y = clip_xyz[:, 1] * inv_w
    ndc_z = clip_xyz[:, 2] * inv_w
    px = (ndc_x * 0.5 + 0.5) * float(width)
    py = (0.5 - ndc_y * 0.5) * float(height)
    return px, py, ndc_z


def _project_points_with_w(
    pts_local: np.ndarray,
    mvp: np.ndarray,
    width: int,
    height: int,
    mirror: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fast projection returning `(px, py, z_ndc, inv_w)` in one matmul (no concat allocation)."""
    p = np.asarray(pts_local, dtype=np.float32)
    if p.ndim == 1:
        p = p.reshape(1, 3)
    if mirror:
        m = mvp.copy()
        m[:, 1] = -m[:, 1]
    else:
        m = mvp
    clip_xyz = p @ m[:3, :3].T + m[:3, 3]
    clip_w = p @ m[3, :3] + m[3, 3]
    inv_w = 1.0 / np.where(np.abs(clip_w) < 1e-5, 1e-5, clip_w)
    px = (clip_xyz[:, 0] * inv_w * 0.5 + 0.5) * float(width)
    py = (0.5 - clip_xyz[:, 1] * inv_w * 0.5) * float(height)
    z_ndc = clip_xyz[:, 2] * inv_w
    return px, py, z_ndc, inv_w


def _ambient_pool_color(archetype: str) -> tuple[float, float, float]:
    """Signature colored radial ground bounce tint per botanical archetype (RGB in [0, 1])."""
    a = (archetype or "").lower()
    if "cyan" in a or "bonsai" in a:
        return (0.16, 0.92, 0.96)
    if "sakura" in a or "pink" in a:
        return (0.98, 0.42, 0.74)
    if "red_ribbon" in a:
        return (1.00, 0.62, 0.28)
    if "champagne" in a:
        return (1.00, 0.86, 0.56)
    if "ginkgo" in a or "autumn" in a:
        return (1.00, 0.72, 0.22)
    if "magnolia" in a or "frosted" in a:
        return (0.86, 0.90, 0.98)
    return (1.00, 0.76, 0.34)


def _flare_tint_for_archetype(archetype: str) -> tuple[float, float, float]:
    a = (archetype or "").lower()
    if "cyan" in a or "bonsai" in a:
        return (0.68, 0.98, 1.00)
    if "sakura" in a or "pink" in a:
        return (1.00, 0.80, 0.93)
    return (1.00, 0.92, 0.70)


def _resolve_mono_font(font_mono_path: Optional[str]) -> Optional[str]:
    candidates: list[Path] = []
    if font_mono_path:
        candidates.append(Path(font_mono_path))
    candidates.extend([
        ASSETS_DIR / "fonts" / "JetBrainsMono-Bold.ttf",
        ASSETS_DIR / "fonts" / "SpaceGrotesk-Bold.ttf",
        Path(r"C:\Windows\Fonts\consolab.ttf"),
        Path(r"C:\Windows\Fonts\consola.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
    ])
    for path in candidates:
        try:
            if path.is_file():
                return str(path)
        except Exception:
            continue
    return None


def _box_edges_from_minmax(min_xyz: np.ndarray, max_xyz: np.ndarray) -> np.ndarray:
    """Return `(24, 3)` float32 line-list vertices (12 edges) for a 3D AABB."""
    x0, y0, z0 = float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2])
    x1, y1, z1 = float(max_xyz[0]), float(max_xyz[1]), float(max_xyz[2])
    corners = np.array(
        [
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y0, z1],
            [x0, y0, z1],
            [x0, y1, z0],
            [x1, y1, z0],
            [x1, y1, z1],
            [x0, y1, z1],
        ],
        dtype=np.float32,
    )
    segs = np.empty((24, 3), dtype=np.float32)
    for ei, (a, b) in enumerate(_BOX_EDGE_IDX):
        segs[2 * ei] = corners[a]
        segs[2 * ei + 1] = corners[b]
    return segs


def _box_corner_ticks(min_xyz: np.ndarray, max_xyz: np.ndarray, frac: float = 0.16) -> np.ndarray:
    """Return subtle bright corner bracket segments `(48, 3)` at the 8 AABB corners."""
    x0, y0, z0 = float(min_xyz[0]), float(min_xyz[1]), float(min_xyz[2])
    x1, y1, z1 = float(max_xyz[0]), float(max_xyz[1]), float(max_xyz[2])
    dx = (x1 - x0) * frac
    dy = (y1 - y0) * frac
    dz = (z1 - z0) * frac
    pts: list[list[float]] = []
    for cx, sx in ((x0, dx), (x1, -dx)):
        for cy, sy in ((y0, dy), (y1, -dy)):
            for cz, sz in ((z0, dz), (z1, -dz)):
                pts.append([cx, cy, cz]); pts.append([cx + sx, cy, cz])
                pts.append([cx, cy, cz]); pts.append([cx, cy + sy, cz])
                pts.append([cx, cy, cz]); pts.append([cx, cy, cz + sz])
    return np.asarray(pts, dtype=np.float32)


def _add_radial_glow_patch(
    buf_rgb: np.ndarray,
    cx: float,
    cy: float,
    rx: float,
    ry: float,
    color: tuple[float, float, float],
    intensity: float,
    power: float = 2.0,
) -> None:
    """Fast local-ROI elliptical additive glow directly into a float32 RGB buffer."""
    if intensity <= 1e-4 or rx < 0.8 or ry < 0.8:
        return
    h, w = buf_rgb.shape[:2]
    irx = int(math.ceil(rx))
    iry = int(math.ceil(ry))
    x0 = max(0, int(math.floor(cx)) - irx)
    x1 = min(w, int(math.ceil(cx)) + irx + 1)
    y0 = max(0, int(math.floor(cy)) - iry)
    y1 = min(h, int(math.ceil(cy)) + iry + 1)
    if x1 <= x0 or y1 <= y0:
        return
    xs = (np.arange(x0, x1, dtype=np.float32) - float(cx)) * (1.0 / max(rx, 1e-4))
    ys = (np.arange(y0, y1, dtype=np.float32) - float(cy)) * (1.0 / max(ry, 1e-4))
    r2 = xs[None, :] ** 2 + ys[:, None] ** 2
    falloff = np.clip(1.0 - r2, 0.0, 1.0)
    if power != 1.0:
        falloff = np.power(falloff, float(power))
    falloff *= float(intensity)
    roi = buf_rgb[y0:y1, x0:x1]
    roi[:, :, 0] += falloff * float(color[0])
    roi[:, :, 1] += falloff * float(color[1])
    roi[:, :, 2] += falloff * float(color[2])


def _draw_starburst(
    glow_rgb: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    color: tuple[float, float, float],
    intensity: float,
    rays: int = 4,
    angle_offset: float = 0.0,
) -> None:
    """Draw a radiant 4-point or 8-point starburst flare + incandescent core onto float32 RGB."""
    h, w = glow_rgb.shape[:2]
    if intensity <= 0.01 or radius < 2.0:
        return
    if cx < -radius * 2 or cx > w + radius * 2 or cy < -radius * 2 or cy > h + radius * 2:
        return

    # Soft radial aura + tight bright core
    _add_radial_glow_patch(glow_rgb, cx, cy, radius * 0.65, radius * 0.65, color, intensity * 0.55, power=2.2)
    _add_radial_glow_patch(
        glow_rgb, cx, cy, max(2.2, radius * 0.22), max(2.2, radius * 0.22), (1.0, 0.99, 0.95), intensity * 1.10, power=1.7
    )

    # Tapered sharp diffraction spikes drawn directly into local ROI via OpenCV float lines
    pad = int(math.ceil(radius * 1.15)) + 2
    x0 = max(0, int(round(cx)) - pad)
    x1 = min(w, int(round(cx)) + pad + 1)
    y0 = max(0, int(round(cy)) - pad)
    y1 = min(h, int(round(cy)) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return

    lcx = cx - x0
    lcy = cy - y0
    patch = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)

    n_pairs = max(2, rays // 2)
    for k in range(n_pairs):
        ang = angle_offset + (k * math.pi) / float(n_pairs)
        is_diag = (n_pairs >= 4) and (k % 2 == 1)
        ray_len = radius * (0.58 if is_diag else 1.0)
        ca, sa = math.cos(ang), math.sin(ang)

        # Outer tapered spike + bright inner needle
        for frac, weight, thick in ((1.0, 0.42, 1), (0.62, 0.72, 1), (0.34, 1.0, 2 if radius > 26 else 1)):
            dx = ca * ray_len * frac
            dy = sa * ray_len * frac
            p_a = (int(round(lcx - dx)), int(round(lcy - dy)))
            p_b = (int(round(lcx + dx)), int(round(lcy + dy)))
            tmp = np.zeros_like(patch)
            cv2.line(tmp, p_a, p_b, float(weight), thickness=thick, lineType=cv2.LINE_AA)
            patch += tmp

    patch *= float(intensity) * 0.65
    roi = glow_rgb[y0:y1, x0:x1]
    cr = 0.55 + 0.45 * float(color[0])
    cg = 0.55 + 0.45 * float(color[1])
    cb = 0.55 + 0.45 * float(color[2])
    roi[:, :, 0] += patch * cr
    roi[:, :, 1] += patch * cg
    roi[:, :, 2] += patch * cb


def _draw_crown_five_point_star(
    glow_rgb: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    intensity: float,
    beat_pulse: float,
) -> None:
    """Draw luminous golden 5-point crown star halo + crisp 8-point starburst."""
    if intensity <= 0.01 or radius < 3.0:
        return
    r = radius * (1.0 + 0.14 * beat_pulse)
    gold = (1.00, 0.86, 0.36)
    warm_white = (1.00, 0.97, 0.84)

    # Outer warm bloom halo
    _add_radial_glow_patch(glow_rgb, cx, cy, r * 2.1, r * 2.1, gold, intensity * 0.45, power=2.4)
    _add_radial_glow_patch(glow_rgb, cx, cy, r * 0.95, r * 0.95, warm_white, intensity * 0.75, power=2.0)

    # Crisp 5-point star silhouette overlay for unmistakable golden star glint
    h, w = glow_rgb.shape[:2]
    pad = int(math.ceil(r * 1.4)) + 4
    x0 = max(0, int(round(cx)) - pad)
    x1 = min(w, int(round(cx)) + pad + 1)
    y0 = max(0, int(round(cy)) - pad)
    y1 = min(h, int(round(cy)) + pad + 1)
    if x1 > x0 and y1 > y0:
        lcx = cx - x0
        lcy = cy - y0
        pts = []
        for i in range(10):
            ang = -0.5 * math.pi + i * (math.pi / 5.0)
            rad = r * (0.95 if i % 2 == 0 else 0.40)
            pts.append([int(round(lcx + rad * math.cos(ang))), int(round(lcy + rad * math.sin(ang)))])
        poly = np.asarray(pts, dtype=np.int32).reshape(-1, 1, 2)
        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
        cv2.fillPoly(mask, [poly], 0.70, lineType=cv2.LINE_AA)
        cv2.polylines(mask, [poly], True, 1.0, thickness=max(1, int(round(r * 0.09))), lineType=cv2.LINE_AA)
        mask *= float(intensity)
        roi = glow_rgb[y0:y1, x0:x1]
        roi[:, :, 0] += mask * 1.00
        roi[:, :, 1] += mask * 0.92
        roi[:, :, 2] += mask * 0.56

    # Radiant 8-ray starburst flare on top
    _draw_starburst(glow_rgb, cx, cy, r * 2.25, gold, intensity * 0.95, rays=8, angle_offset=0.0)


def _draw_neon_segment(
    glow_rgb: np.ndarray,
    p0: tuple[float, float],
    p1: tuple[float, float],
    color: tuple[float, float, float],
    width_px: float,
    intensity: float,
) -> None:
    """Draw multi-pass glowing neon tube segment into float32 RGB buffer (local ROI fast path)."""
    h, w = glow_rgb.shape[:2]
    x0f, y0f = float(p0[0]), float(p0[1])
    x1f, y1f = float(p1[0]), float(p1[1])
    pad = max(14, int(math.ceil(width_px * 4.5)))
    rx0 = max(0, int(math.floor(min(x0f, x1f))) - pad)
    rx1 = min(w, int(math.ceil(max(x0f, x1f))) + pad + 1)
    ry0 = max(0, int(math.floor(min(y0f, y1f))) - pad)
    ry1 = min(h, int(math.ceil(max(y0f, y1f))) + pad + 1)
    if rx1 <= rx0 or ry1 <= ry0:
        return

    a = (int(round(x0f - rx0)), int(round(y0f - ry0)))
    b = (int(round(x1f - rx0)), int(round(y1f - ry0)))
    rw, rh = rx1 - rx0, ry1 - ry0

    outer = np.zeros((rh, rw), dtype=np.float32)
    cv2.line(outer, a, b, 1.0, thickness=max(2, int(round(width_px * 1.7))), lineType=cv2.LINE_AA)
    sigma = max(2.2, width_px * 1.35)
    outer = cv2.GaussianBlur(outer, (0, 0), sigmaX=sigma, sigmaY=sigma)

    core = np.zeros((rh, rw), dtype=np.float32)
    cv2.line(core, a, b, 1.0, thickness=max(1, int(round(width_px * 0.65))), lineType=cv2.LINE_AA)

    roi = glow_rgb[ry0:ry1, rx0:rx1]
    cr, cg, cb = float(color[0]), float(color[1]), float(color[2])
    halo_gain = float(intensity) * 1.15
    core_gain = float(intensity) * 0.95
    roi[:, :, 0] += outer * (cr * halo_gain) + core * ((0.55 + 0.45 * cr) * core_gain)
    roi[:, :, 1] += outer * (cg * halo_gain) + core * ((0.55 + 0.45 * cg) * core_gain)
    roi[:, :, 2] += outer * (cb * halo_gain) + core * ((0.55 + 0.45 * cb) * core_gain)


# ---------------------------------------------------------------------------
# Main Renderer Class
# ---------------------------------------------------------------------------

class VoxelSceneRenderer:
    """ModernGL 3D instanced voxel AR overlay & reflection renderer with CPU fallback."""

    def __init__(
        self,
        width: int,
        height: int,
        font_mono_path: Optional[str] = None,
        prefer_gpu: bool = True,
    ) -> None:
        self.width = int(max(64, width))
        self.height = int(max(64, height))
        self.refl_w = max(64, self.width // 2)
        self.refl_h = max(64, self.height // 2)

        self.font_path = _resolve_mono_font(font_mono_path)
        # ~1.35x crisp readable white 3-digit HUD counter matching s4_frame_by_frame.jpg
        self._font_size = max(18, int(round(self.height * 0.0285)))
        self._font = self._load_pil_font(self._font_size)
        self._hud_label_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._model_cache: dict[int, dict[str, Any]] = {}

        # ModernGL resource handles (initialized lazily in _init_moderngl only if prefer_gpu=True)
        self._mgl: Any = None
        self.ctx: Any = None
        self._cube_prog: Any = None
        self._line_prog: Any = None
        self._cube_vbo: Any = None
        self._cube_ibo: Any = None
        self._inst_vbo: Any = None
        self._inst_vbo_cap: int = 0
        self._cube_vao: Any = None
        self._line_vbo: Any = None
        self._line_vbo_cap: int = 0
        self._line_vao: Any = None
        self._color_tex: Any = None
        self._depth_rbo: Any = None
        self._fbo: Any = None
        self._refl_tex: Any = None
        self._refl_depth_rbo: Any = None
        self._refl_fbo: Any = None

        self.backend: str = "cpu"
        if prefer_gpu:
            if self._init_moderngl():
                self.backend = "moderngl"

        # Reusable zero-churn work buffers + previous dirty ROIs for fast pure-CPU compositing
        self._tree_premul_buf = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self._comb_premul_buf = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        self._refl_half_buf = np.zeros((self.refl_h, self.refl_w, 4), dtype=np.uint8)
        self._glow_rgb_buf = np.zeros((self.height, self.width, 3), dtype=np.float32)
        self._tree_glow_rgb_buf = np.zeros((self.height, self.width, 3), dtype=np.float32)
        self._prev_tree_roi: Optional[tuple[int, int, int, int]] = None
        self._prev_comb_roi: Optional[tuple[int, int, int, int]] = None
        self._prev_refl_roi: Optional[tuple[int, int, int, int]] = None
        self._prev_glow_roi: Optional[tuple[int, int, int, int]] = None
        self._prev_tglow_roi: Optional[tuple[int, int, int, int]] = None

        # Pre-generate deterministic atmospheric particle table (68 particles)
        self._particles = self._build_particle_table(68)
        # Fixed-point Q8 LUT for fast sparse uint8 un-premultiply: round(255*256 / a)
        a_vals = np.arange(256, dtype=np.uint32)
        self._unpremul_q8 = np.zeros(256, dtype=np.uint32)
        self._unpremul_q8[1:] = (255 * 256 + (a_vals[1:] >> 1)) // a_vals[1:]

    def _load_pil_font(self, size: int) -> Any:
        if self.font_path:
            try:
                return ImageFont.truetype(self.font_path, size)
            except Exception:
                pass
        return ImageFont.load_default()

    @staticmethod
    def _build_particle_table(count: int) -> dict[str, np.ndarray]:
        rng = np.random.default_rng(20251225)
        return {
            "x0": rng.uniform(0.0, 1.0, size=count).astype(np.float32),
            "y0": rng.uniform(0.0, 1.0, size=count).astype(np.float32),
            "vx": rng.uniform(-0.045, 0.065, size=count).astype(np.float32),
            "vy": rng.uniform(0.035, 0.135, size=count).astype(np.float32),
            "phase": rng.uniform(0.0, 2.0 * math.pi, size=count).astype(np.float32),
            "size": rng.uniform(0.55, 1.45, size=count).astype(np.float32),
            "depth": rng.uniform(0.35, 1.0, size=count).astype(np.float32),
            "spin": rng.uniform(-3.0, 3.0, size=count).astype(np.float32),
        }

    def _init_moderngl(self) -> bool:
        mgl = _load_moderngl()
        if mgl is None:
            return False
        self._mgl = mgl
        try:
            ctx = mgl.create_standalone_context(require=330)
            self.ctx = ctx

            # Offscreen main FBO (full resolution, RGBA8 + depth)
            self._color_tex = ctx.texture((self.width, self.height), 4)
            self._color_tex.filter = (mgl.LINEAR, mgl.LINEAR)
            self._depth_rbo = ctx.depth_renderbuffer((self.width, self.height))
            self._fbo = ctx.framebuffer(
                color_attachments=[self._color_tex],
                depth_attachment=self._depth_rbo,
            )

            # Offscreen reflection FBO (half resolution for fast readback + wet blur)
            self._refl_tex = ctx.texture((self.refl_w, self.refl_h), 4)
            self._refl_tex.filter = (mgl.LINEAR, mgl.LINEAR)
            self._refl_depth_rbo = ctx.depth_renderbuffer((self.refl_w, self.refl_h))
            self._refl_fbo = ctx.framebuffer(
                color_attachments=[self._refl_tex],
                depth_attachment=self._refl_depth_rbo,
            )

            # Compile programs
            self._cube_prog = ctx.program(
                vertex_shader=_CUBE_VERT_SRC,
                fragment_shader=_CUBE_FRAG_SRC,
            )
            self._line_prog = ctx.program(
                vertex_shader=_LINE_VERT_SRC,
                fragment_shader=_LINE_FRAG_SRC,
            )

            # Static unit cube geometry
            verts, indices = _build_unit_cube_mesh()
            self._cube_vbo = ctx.buffer(verts.tobytes())
            self._cube_ibo = ctx.buffer(indices.tobytes())

            # Initial dynamic instance VBO (capacity for 12,000 instances * 11 float32s)
            self._inst_vbo_cap = 12000 * 11 * 4
            self._inst_vbo = ctx.buffer(reserve=self._inst_vbo_cap, dynamic=True)
            self._cube_vao = ctx.vertex_array(
                self._cube_prog,
                [
                    (self._cube_vbo, "3f 3f 2f", "in_pos", "in_normal", "in_uv"),
                    (
                        self._inst_vbo,
                        "3f 3f 3f 1f 1f /i",
                        "inst_center",
                        "inst_size",
                        "inst_color",
                        "inst_emissive",
                        "inst_scale",
                    ),
                ],
                index_buffer=self._cube_ibo,
            )

            # Initial dynamic 3D line VBO (capacity for 16,384 vertices * 7 float32s)
            self._line_vbo_cap = 16384 * 7 * 4
            self._line_vbo = ctx.buffer(reserve=self._line_vbo_cap, dynamic=True)
            self._line_vao = ctx.vertex_array(
                self._line_prog,
                [(self._line_vbo, "3f 4f", "in_pos", "in_color")],
            )
            return True
        except Exception:
            self.close()
            return False

    def _ensure_inst_capacity(self, needed_bytes: int) -> None:
        if needed_bytes <= self._inst_vbo_cap:
            return
        new_cap = max(needed_bytes, int(self._inst_vbo_cap * 1.6))
        if self._cube_vao is not None:
            self._cube_vao.release()
        if self._inst_vbo is not None:
            self._inst_vbo.release()
        self._inst_vbo_cap = new_cap
        self._inst_vbo = self.ctx.buffer(reserve=new_cap, dynamic=True)
        self._cube_vao = self.ctx.vertex_array(
            self._cube_prog,
            [
                (self._cube_vbo, "3f 3f 2f", "in_pos", "in_normal", "in_uv"),
                (
                    self._inst_vbo,
                    "3f 3f 3f 1f 1f /i",
                    "inst_center",
                    "inst_size",
                    "inst_color",
                    "inst_emissive",
                    "inst_scale",
                ),
            ],
            index_buffer=self._cube_ibo,
        )

    def _ensure_line_capacity(self, needed_bytes: int) -> None:
        if needed_bytes <= self._line_vbo_cap:
            return
        new_cap = max(needed_bytes, int(self._line_vbo_cap * 1.6))
        if self._line_vao is not None:
            self._line_vao.release()
        if self._line_vbo is not None:
            self._line_vbo.release()
        self._line_vbo_cap = new_cap
        self._line_vbo = self.ctx.buffer(reserve=new_cap, dynamic=True)
        self._line_vao = self.ctx.vertex_array(
            self._line_prog,
            [(self._line_vbo, "3f 4f", "in_pos", "in_color")],
        )

    # -----------------------------------------------------------------------
    # Per-model cached geometry metadata & per-anchor elastic choreography
    # -----------------------------------------------------------------------

    def _get_model_cache(self, model: Any) -> dict[str, Any]:
        """Precompute & cache contiguous arrays, 6-tier rib split, and gift clusters per model."""
        key = id(model)
        cached = self._model_cache.get(key)
        if cached is not None and cached.get("_model_ref") is model:
            return cached

        centers_raw = _get(model, "centers", None)
        if centers_raw is not None and len(centers_raw) > 0:
            centers = np.ascontiguousarray(centers_raw, dtype=np.float32)
            sizes = np.ascontiguousarray(_get(model, "sizes"), dtype=np.float32)
            colors = np.ascontiguousarray(_get(model, "colors"), dtype=np.float32)
            emissive = np.ascontiguousarray(_get(model, "emissive"), dtype=np.float32)
            reveal = np.ascontiguousarray(_get(model, "reveal_order"), dtype=np.float32)
            kind = np.ascontiguousarray(_get(model, "kind"), dtype=np.uint8)
        else:
            centers = np.zeros((0, 3), dtype=np.float32)
            sizes = np.zeros((0, 3), dtype=np.float32)
            colors = np.zeros((0, 3), dtype=np.float32)
            emissive = np.zeros((0,), dtype=np.float32)
            reveal = np.zeros((0,), dtype=np.float32)
            kind = np.zeros((0,), dtype=np.uint8)

        # Model envelope stats (base radius & top height)
        fol_mask = (kind == KIND_FOLIAGE) | (kind == KIND_ORNAMENT)
        if np.any(fol_mask):
            fc = centers[fol_mask]
            r_fol = np.hypot(fc[:, 0], fc[:, 2])
            tree_base_r = float(max(0.18, np.percentile(r_fol, 95)))
            model_top_y = float(max(0.45, np.max(fc[:, 1])))
        else:
            tree_base_r = 0.34
            model_top_y = 0.95

        # Precompute remapped reveal_order for Stage 2 foliage/ornaments (0.28..0.74)
        # and Stage 3 helical fairy lights (0.62..0.95)
        eff_rev = reveal.copy()
        if np.any(fol_mask):
            r_f = reveal[fol_mask]
            r_lo = float(np.min(r_f))
            r_hi = float(max(r_lo + 1e-4, np.max(r_f)))
            norm_f = np.clip((r_f - r_lo) / (r_hi - r_lo), 0.0, 1.0)
            eff_rev[fol_mask] = (0.28 + 0.46 * norm_f).astype(np.float32)

        fairy_mask = kind == KIND_FAIRY_LIGHT
        if np.any(fairy_mask):
            r_l = reveal[fairy_mask]
            r_lo = float(np.min(r_l))
            r_hi = float(max(r_lo + 1e-4, np.max(r_l)))
            norm_l = np.clip((r_l - r_lo) / (r_hi - r_lo), 0.0, 1.0)
            eff_rev[fairy_mask] = (0.62 + 0.33 * norm_l).astype(np.float32)

        # Cluster gift box voxels (kind 4 & 5) by angular sector so each gift squashes/stretches coherently
        gift_mask = (kind == KIND_GIFT_BOX) | (kind == KIND_GIFT_RIBBON)
        gift_clusters: list[tuple[np.ndarray, float, float]] = []
        if np.any(gift_mask):
            g_idx = np.flatnonzero(gift_mask)
            g_c = centers[g_idx]
            ang = np.arctan2(g_c[:, 2], g_c[:, 0])
            order_a = np.argsort(ang)
            ang_s = ang[order_a]
            idx_s = g_idx[order_a]
            # Split whenever angular gap > 0.20 rad (~11.5 deg); check wrap-around too
            gaps = np.diff(ang_s)
            splits = np.flatnonzero(gaps > 0.20) + 1
            raw_groups = np.split(idx_s, splits)
            # Merge first & last group if they wrap across +-pi within 0.20 rad
            if len(raw_groups) >= 2:
                wrap_gap = (ang_s[0] + 2.0 * math.pi) - ang_s[-1]
                if wrap_gap <= 0.20:
                    raw_groups[0] = np.concatenate([raw_groups[-1], raw_groups[0]])
                    raw_groups = raw_groups[:-1]
            # Sort gift clusters front-facing (+Z) first so visible front gifts pop first
            cluster_meta: list[tuple[float, np.ndarray, float, float]] = []
            for grp in raw_groups:
                if len(grp) == 0:
                    continue
                gc = centers[grp]
                gx = float(np.mean(gc[:, 0]))
                gz = float(np.mean(gc[:, 2]))
                # Front-left, front-right, flanking, back order
                score = -gz + 0.15 * abs(gx)
                cluster_meta.append((score, grp.astype(np.int32), gx, gz))
            cluster_meta.sort(key=lambda item: item[0])
            gift_clusters = [(grp, gx, gz) for _, grp, gx, gz in cluster_meta]

        # Split rib_segments into central mast segments vs 6 vertical branch tiers
        rib_raw = _get(model, "rib_segments", None)
        mast_segs = np.zeros((0, 2, 3), dtype=np.float32)
        branch_tiers: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        mast_max_y = min(0.95, model_top_y)
        if rib_raw is not None and len(rib_raw) > 0:
            segs = np.ascontiguousarray(rib_raw, dtype=np.float32).reshape(-1, 2, 3)
            r0 = np.hypot(segs[:, 0, 0], segs[:, 0, 2])
            r1 = np.hypot(segs[:, 1, 0], segs[:, 1, 2])
            r_max = np.maximum(r0, r1)
            is_mast = r_max < 0.036
            if np.any(is_mast):
                mast_segs = np.ascontiguousarray(segs[is_mast], dtype=np.float32)
                mast_max_y = float(max(0.30, np.max(mast_segs[:, :, 1])))
            b_segs = segs[~is_mast]
            if len(b_segs) > 0:
                mid_y = 0.5 * (b_segs[:, 0, 1] + b_segs[:, 1, 1])
                y_lo = float(np.min(mid_y))
                y_hi = float(max(y_lo + 1e-4, np.max(mid_y)))
                t_idx = np.clip(((mid_y - y_lo) / (y_hi - y_lo) * 6.0).astype(np.int32), 0, 5)
                for k in range(6):
                    sel = t_idx == k
                    if np.any(sel):
                        ts = np.ascontiguousarray(b_segs[sel], dtype=np.float32)
                        tr = np.hypot(ts[:, :, 0], ts[:, :, 2])  # (K, 2)
                        rmax_t = float(max(0.06, np.max(tr)))
                        r_frac = np.clip(tr / rmax_t, 0.0, 1.0).astype(np.float32)
                        ty_lo = float(np.min(ts[:, :, 1]))
                        ty_hi = float(np.max(ts[:, :, 1]))
                        branch_tiers.append((ts, r_frac, ty_lo, ty_hi))
                    else:
                        branch_tiers.append(
                            (np.zeros((0, 2, 3), dtype=np.float32), np.zeros((0, 2), dtype=np.float32), 0.0, 0.0)
                        )

        star_pos_raw = _get(model, "star_pos", None)
        star_pos = (
            np.ascontiguousarray(star_pos_raw, dtype=np.float32).reshape(3)
            if star_pos_raw is not None
            else None
        )
        curve_raw = _get(model, "spiral_curve", None)
        spiral_curve = (
            np.ascontiguousarray(curve_raw, dtype=np.float32).reshape(-1, 3)
            if curve_raw is not None and len(curve_raw) >= 4
            else None
        )

        # Precompute radial normals (nx, nz) for fast 3D directional shading on CPU
        r_c = np.hypot(centers[:, 0], centers[:, 2])
        inv_rc = np.where(r_c > 1e-4, 1.0 / np.maximum(r_c, 1e-4), 0.0)
        norm_xz = np.stack([centers[:, 0] * inv_rc, centers[:, 2] * inv_rc], axis=1).astype(np.float32)

        entry = {
            "_model_ref": model,
            "centers": centers,
            "sizes": sizes,
            "colors": colors,
            "emissive": emissive,
            "reveal": reveal,
            "eff_rev": eff_rev,
            "kind": kind,
            "norm_xz": norm_xz,
            "fol_mask": fol_mask,
            "fairy_mask": fairy_mask,
            "star_mask": kind == KIND_STAR,
            "gift_clusters": gift_clusters,
            "mast_segs": mast_segs,
            "mast_max_y": mast_max_y,
            "branch_tiers": branch_tiers,
            "tree_base_r": tree_base_r,
            "model_top_y": model_top_y,
            "star_pos": star_pos,
            "spiral_curve": spiral_curve,
        }
        if len(self._model_cache) >= 32:
            self._model_cache.clear()
        self._model_cache[key] = entry
        return entry

    def _prepare_anchor_state(
        self,
        anchor: Any,
        model: Any,
        scene_time: float,
        beat_phase: float,
        beat_pulse: float,
        camera_offset: tuple[float, float, float],
    ) -> dict[str, Any]:
        dx_norm, dy_norm, scale_ratio = (
            float(camera_offset[0]),
            float(camera_offset[1]),
            float(camera_offset[2]) if len(camera_offset) >= 3 else 1.0,
        )
        raw_x = float(_get(anchor, "x", 0.5))
        raw_y = float(_get(anchor, "y", 0.84))
        raw_scale = float(_get(anchor, "scale", 0.50))
        archetype = str(_get(anchor, "archetype", _get(model, "archetype", "christmas_pine")))
        spawn_t = float(_get(anchor, "spawn_t", 0.4))
        grow_dur = max(0.10, float(_get(anchor, "grow_dur", 2.6)))
        yaw = float(_get(anchor, "yaw", 0.0))
        hud_ids = list(_get(anchor, "hud_ids", []) or [])
        seed = int(_get(anchor, "seed", 42))
        show_ribs = bool(_get(anchor, "show_ribs", True))
        show_star = bool(_get(anchor, "show_star", True))
        refl_strength = float(_get(anchor, "reflection_strength", 0.58))
        depth_z = float(_get(anchor, "depth_z", 1.0))
        pitch_deg = float(_get(anchor, "pitch_deg", 0.0))
        horizon_y = float(_get(anchor, "horizon_y", 0.50))

        # Apply handheld camera lock (scale around screen center + translation)
        ax = 0.5 + (raw_x - 0.5) * scale_ratio + dx_norm
        ay = 0.5 + (raw_y - 0.5) * scale_ratio + dy_norm
        eff_scale = max(0.05, raw_scale * scale_ratio)

        # Gentle alive breathing yaw micro-sway (< 0.8 deg) once spawned
        t_local = scene_time - spawn_t
        alive_yaw = yaw + 0.012 * math.sin(scene_time * 1.05 + seed * 0.13)

        mvp, rot3, world_scale, cam_dist = _build_anchor_camera(
            ax=ax,
            ay=ay,
            eff_scale=eff_scale,
            yaw=alive_yaw,
            depth_z=depth_z,
            width=self.width,
            height=self.height,
            pitch_deg=pitch_deg,
        )

        # Exact perspective ground-plane foreshortening ratio at anchor (ax, ay) below horizon_y
        ray_elev = math.atan(max(0.05, ay - horizon_y) * 2.0 * math.tan(math.radians(19.0)))
        ground_aspect = float(_clamp(math.sin(ray_elev), 0.10, 0.58))

        anchor_px = ax * self.width
        anchor_py = ay * self.height
        scale_px = eff_scale * self.height

        # Unclamped normalized growth clock u = t_local / grow_dur (Stages 0..4 span u in 0.0..1.55+)
        u = (t_local / grow_dur) if t_local >= 0.0 else (t_local / grow_dur)
        g = _clamp(u, 0.0, 1.0) if u >= 0.0 else 0.0

        mc = self._get_model_cache(model)
        centers_arr: np.ndarray = mc["centers"]
        sizes_arr: np.ndarray = mc["sizes"]
        colors_arr: np.ndarray = mc["colors"]
        emissive_arr: np.ndarray = mc["emissive"]
        eff_rev_arr: np.ndarray = mc["eff_rev"]
        kind_arr: np.ndarray = mc["kind"]
        norm_xz_arr: np.ndarray = mc["norm_xz"]
        tree_base_r: float = mc["tree_base_r"]
        model_top_y: float = mc["model_top_y"]
        mast_max_y: float = mc["mast_max_y"]

        # -------------------------------------------------------------------
        # Stage 0 (u in 0.00..0.22): Elastic Rising Golden Central Mast
        # -------------------------------------------------------------------
        mast_alpha = 0.0
        h_mast = 0.0
        if show_ribs and u >= -0.02 and u <= 0.90:
            mast_fade_in = _smoothstep(-0.02, 0.035, u)
            mast_fade_out = 1.0 - _smoothstep(0.55, 0.86, u)
            mast_alpha = mast_fade_in * mast_fade_out
            if u > 0.0:
                # Snappy launch from floor -> peaks ~1.12x height -> elastic rebound -> settles at mast_max_y
                s_mast = elastic_spring(max(0.0, u - 0.008) / 0.56, freq=12.0, decay=5.5)
                # Keep peak dramatic yet tidy near crown (0 -> ~1.14x -> ~0.93x -> 1.00x)
                mast_mult = s_mast if s_mast <= 1.0 else (1.0 + 0.65 * (s_mast - 1.0))
                h_mast = max(0.02, mast_max_y * mast_mult)

        # -------------------------------------------------------------------
        # Stage 1 (u in 0.12..0.52): Staggered 6-Tier Elastic Umbrella-Rib Pop-Out
        # -------------------------------------------------------------------
        rib_line_verts: Optional[np.ndarray] = None
        tier_r_mults = [0.08] * 6
        rib_alpha = 0.0
        if show_ribs and u >= -0.02 and u <= 0.88:
            rib_fade_in = _smoothstep(-0.02, 0.04, u)
            rib_fade_out = 1.0 - _smoothstep(0.55, 0.85, u)
            rib_alpha = rib_fade_in * rib_fade_out
            if rib_alpha > 0.015:
                rib_chunks: list[np.ndarray] = []

                # (1a) Central mast architectural wireframe rails rising elastically with h_mast
                mast_segs = mc["mast_segs"]
                if len(mast_segs) > 0 and h_mast > 0.02:
                    y_scale = h_mast / max(mast_max_y, 1e-4)
                    m_pts = mast_segs.reshape(-1, 3).copy()
                    m_pts[:, 1] *= y_scale
                    n_mv = m_pts.shape[0]
                    mv_lv = np.empty((n_mv, 7), dtype=np.float32)
                    mv_lv[:, 0:3] = m_pts
                    # Rich warm luminous champagne-gold (NOT harsh flat white)
                    mv_lv[:, 3] = 1.00
                    mv_lv[:, 4] = 0.87
                    mv_lv[:, 5] = 0.56
                    mv_lv[:, 6] = np.clip(rib_alpha * 0.82, 0.0, 0.94)
                    rib_chunks.append(mv_lv)

                # (1b) 6 staggered pagoda umbrella-rib tiers popping radially with elastic overshoot & tip whip
                branch_tiers = mc["branch_tiers"]
                for k in range(min(6, len(branch_tiers))):
                    u_start_k = 0.12 + k * 0.055
                    if u <= u_start_k:
                        continue
                    tau_k = (u - u_start_k) / 0.26
                    s_k = elastic_spring(tau_k, freq=15.0, decay=5.4)
                    r_mult_k = 0.08 + 0.92 * s_k  # 0.08 -> ~1.27x -> ~0.91x -> 1.03x -> 1.00x
                    tier_r_mults[k] = r_mult_k
                    t_segs, t_rfrac, _, _ = branch_tiers[k]
                    if len(t_segs) == 0:
                        continue

                    # Apply radial spring expansion + upward vertical tip whip
                    pts = t_segs.copy()  # (K, 2, 3)
                    pts[:, :, 0] *= r_mult_k
                    pts[:, :, 2] *= r_mult_k
                    y_whip = -0.055 * (1.0 - r_mult_k) * t_rfrac
                    pts[:, :, 1] = np.maximum(0.014, pts[:, :, 1] + y_whip)

                    pts_flat = pts.reshape(-1, 3)
                    rf_flat = t_rfrac.reshape(-1)
                    tier_pop_alpha = _smoothstep(0.0, 0.035, u - u_start_k)
                    n_bv = pts_flat.shape[0]
                    bv = np.empty((n_bv, 7), dtype=np.float32)
                    bv[:, 0:3] = pts_flat
                    # Warm translucent champagne-gold: (255, 222, 145) core -> rich amber-gold outer tips
                    core_w = 1.0 - 0.52 * rf_flat
                    bv[:, 3] = 0.98 + 0.02 * core_w
                    bv[:, 4] = 0.79 + 0.10 * core_w
                    bv[:, 5] = 0.42 + 0.16 * core_w
                    # Subtle golden highlight flash right as each tier snaps open
                    pop_flash = 0.14 * math.exp(-tau_k * 5.0)
                    bv[:, 6] = np.clip(
                        rib_alpha * tier_pop_alpha * (0.78 + 0.16 * core_w + pop_flash),
                        0.0,
                        0.96,
                    )
                    rib_chunks.append(bv)

                if rib_chunks:
                    rib_line_verts = np.concatenate(rib_chunks, axis=0)

        # -------------------------------------------------------------------
        # Stage 2, 3, 4: Elastic Spring-Pop Gold-to-Color Voxels,
        # Squash-and-Stretch Gifts, Helical Fairy Lights & Delayed Crown Star
        # -------------------------------------------------------------------
        inst_data: Optional[np.ndarray] = None
        inst_norm_xz: Optional[np.ndarray] = None
        fairy_flare_pts: list[tuple[float, float, float, float]] = []
        star_screen_pt: Optional[tuple[float, float, float]] = None
        star_vis = 0.0
        star_flash = 0.0

        # Stage 4: Delayed Climax Crown Star Elastic Pop at u >= 1.25
        star_pos = mc["star_pos"]
        star_spring = 0.0
        if show_star and star_pos is not None:
            if u >= 1.25:
                star_age = (u - 1.25) / 0.28
                star_spring = max(0.0, elastic_spring(star_age, freq=15.5, decay=4.1))
                star_vis = _clamp(star_spring, 0.0, 1.48)
                star_flash = math.exp(-star_age * 4.2) * _smoothstep(0.0, 0.08, star_age)
            # Subtle alive post-growth crown bounce synced to beat
            breath_y = 0.010 * beat_pulse * _smoothstep(0.85, 1.15, u)
            sp = star_pos.reshape(1, 3).copy()
            sp[0, 1] *= (1.0 + breath_y)
            spx, spy, _ = _project_points(sp, mvp, self.width, self.height)
            star_rad = max(13.0, 0.046 * scale_px) * (0.85 + 0.15 * min(star_spring, 1.45) if star_vis > 0 else 1.0)
            star_screen_pt = (float(spx[0]), float(spy[0]), float(star_rad))

        if u > 0.26 and len(centers_arr) > 0:
            n_all = len(centers_arr)
            # Allocate working buffers only for visible voxels
            vis_mask = np.zeros(n_all, dtype=bool)
            out_centers = centers_arr.copy()
            out_sizes = sizes_arr.copy()
            out_colors = colors_arr.copy()
            out_em = emissive_arr.copy()
            out_scales = np.ones(n_all, dtype=np.float32)

            # Alive post-growth subtle elastic beat breath (+-1.2%)
            breath_env = _smoothstep(0.85, 1.15, u)
            breath_r = 1.0 + 0.012 * beat_pulse * breath_env
            breath_y = 1.0 + 0.010 * beat_pulse * breath_env

            # (2a) Stage 2: Foliage & Ornaments (kind 0 & 1) — Elastic Radial + Size Spring & Gold-to-Color Morph
            fol_idx = np.flatnonzero(mc["fol_mask"] & (u > eff_rev_arr + 0.001))
            if len(fol_idx) > 0:
                age_f = ((u - eff_rev_arr[fol_idx]) * (1.0 / 0.22)).astype(np.float32)
                vis_mask[fol_idx] = True

                r_spr = _elastic_spring_np(age_f, freq=14.5, decay=5.4)
                r_pos_mult = (0.62 + 0.38 * r_spr) * breath_r
                out_centers[fol_idx, 0] *= r_pos_mult
                out_centers[fol_idx, 2] *= r_pos_mult
                # Subtle upward vertical bounce pop + alive vertical breath
                out_centers[fol_idx, 1] = np.maximum(
                    out_sizes[fol_idx, 1] * 0.5,
                    out_centers[fol_idx, 1] * breath_y + 0.016 * (r_spr - 1.0),
                )

                s_mult = np.clip(_elastic_spring_np(age_f, freq=16.0, decay=5.8), 0.05, 1.32)
                out_scales[fol_idx] = s_mult

                # Gold-to-Color Morph: rich shaded 3D champagne-gold first (no white blowout!), then true color!
                morph_raw = np.clip((age_f - 0.15) * (1.0 / 0.70), 0.0, 1.0)
                c_blend = morph_raw * morph_raw * (3.0 - 2.0 * morph_raw)
                inv_cb = (1.0 - c_blend)[:, None]
                cb_col = c_blend[:, None]
                gold_vec = np.array([[0.98, 0.80, 0.44]], dtype=np.float32)
                out_colors[fol_idx] = gold_vec * inv_cb + out_colors[fol_idx] * cb_col
                out_em[fol_idx] = out_em[fol_idx] * c_blend + 0.30 * (1.0 - c_blend)

            # (2b) Stage 2: Juicy Squash-and-Stretch Gift Boxes (kind 4 & 5) staggered around floor
            gift_starts = (0.40, 0.47, 0.54, 0.60, 0.65, 0.69, 0.73, 0.76)
            for ci, (g_idx, gx, gz) in enumerate(mc["gift_clusters"]):
                u_gs = gift_starts[ci if ci < len(gift_starts) else -1]
                if u <= u_gs + 0.001:
                    continue
                g_age = (u - u_gs) / 0.24
                sy = elastic_spring(g_age, freq=16.0, decay=4.8)
                if sy <= 0.02:
                    continue
                if sy > 0.55:
                    sxz = 1.0 / math.sqrt(max(0.45, sy))
                else:
                    sxz = (sy / 0.55) * (1.0 / math.sqrt(0.55))

                # Subtle post-growth beat squash pulse on gifts
                g_breath_y = 1.0 + 0.008 * beat_pulse * breath_env
                g_breath_xz = 1.0 / math.sqrt(g_breath_y)
                eff_sy = sy * g_breath_y
                eff_sxz = sxz * g_breath_xz

                vis_mask[g_idx] = True
                out_centers[g_idx, 0] = gx + (centers_arr[g_idx, 0] - gx) * eff_sxz
                out_centers[g_idx, 2] = gz + (centers_arr[g_idx, 2] - gz) * eff_sxz
                out_centers[g_idx, 1] = centers_arr[g_idx, 1] * eff_sy
                out_sizes[g_idx, 0] *= eff_sxz
                out_sizes[g_idx, 1] *= eff_sy
                out_sizes[g_idx, 2] *= eff_sxz
                out_scales[g_idx] = 1.0

                # Brief warm-gold magic spawn gleam over initial g_age in [0..0.35] (shaded gold, not white)
                if g_age < 0.35:
                    g_m = _smoothstep(0.04, 0.34, g_age)
                    out_colors[g_idx] = (
                        np.array([[0.96, 0.78, 0.40]], dtype=np.float32) * (1.0 - g_m)
                        + out_colors[g_idx] * g_m
                    )
                    out_em[g_idx] = out_em[g_idx] * g_m + 0.30 * (1.0 - g_m)

            # (3) Stage 3: Helical Fairy-Light Wrap (kind 2) — Elastic Pop & Twinkle
            fairy_idx = np.flatnonzero(mc["fairy_mask"] & (u > eff_rev_arr + 0.001))
            if len(fairy_idx) > 0:
                f_age = ((u - eff_rev_arr[fairy_idx]) * (1.0 / 0.16)).astype(np.float32)
                vis_mask[fairy_idx] = True
                f_spr = np.clip(_elastic_spring_np(f_age, freq=18.0, decay=6.0), 0.08, 1.42)
                out_centers[fairy_idx, 0] *= breath_r
                out_centers[fairy_idx, 2] *= breath_r
                out_centers[fairy_idx, 1] *= breath_y

                f_pos = out_centers[fairy_idx]
                phi = (
                    f_pos[:, 0] * 37.3 + f_pos[:, 1] * 71.1 + f_pos[:, 2] * 53.7 + seed * 0.7
                ).astype(np.float32)
                tw = (
                    0.68
                    + 0.34 * np.sin(scene_time * 5.8 + phi)
                    + 0.36 * beat_pulse * (0.45 + 0.55 * np.cos(phi * 1.9 + beat_phase * 2.0 * math.pi))
                )
                # Extra golden ignition flare right as each bulb pops on
                ignite_boost = 0.45 * np.exp(-f_age * 6.5)
                out_em[fairy_idx] = np.clip(out_em[fairy_idx] * tw + ignite_boost, 0.40, 1.48)
                out_scales[fairy_idx] = f_spr * (0.94 + 0.16 * np.clip(tw - 0.55, 0.0, 1.0))

                # Select top sparkling front-facing fairy bulbs for crisp 4-point starburst flares
                sy_a, cy_a = math.sin(alive_yaw), math.cos(alive_yaw)
                z_rot = -sy_a * f_pos[:, 0] + cy_a * f_pos[:, 2]
                front_sel = (z_rot > -0.05) & ((tw > 0.90) | (f_age < 0.30)) & (f_age > 0.04)
                cand_sub = np.flatnonzero(front_sel)
                if len(cand_sub) > 0:
                    cand_all = fairy_idx[cand_sub]
                    if len(cand_all) > 22:
                        order = np.argsort(out_em[cand_all])[-22:]
                        cand_all = cand_all[order]
                    fpx, fpy, _ = _project_points(out_centers[cand_all], mvp, self.width, self.height)
                    f_int = np.clip((out_em[cand_all] - 0.62) * 1.25, 0.25, 1.0)
                    base_rad = max(7.0, 0.020 * scale_px)
                    for j in range(len(cand_all)):
                        rad_j = base_rad * (0.65 + 0.68 * float(f_int[j]))
                        fairy_flare_pts.append(
                            (float(fpx[j]), float(fpy[j]), float(rad_j), float(f_int[j]))
                        )

            # (4) Stage 4: Delayed Climax Crown Star (kind 3) — Big Elastic Pop at u >= 1.25!
            if show_star and star_vis > 0.01:
                star_idx = np.flatnonzero(mc["star_mask"])
                if len(star_idx) > 0:
                    vis_mask[star_idx] = True
                    sp_c = star_pos if star_pos is not None else np.array([0.0, 1.02, 0.0], dtype=np.float32)
                    s_eff = star_spring * (1.0 + 0.08 * beat_pulse)
                    out_centers[star_idx] = sp_c + (centers_arr[star_idx] - sp_c) * s_eff
                    out_centers[star_idx, 1] += sp_c[1] * (breath_y - 1.0)
                    out_scales[star_idx] = max(0.10, s_eff)
                    out_em[star_idx] = np.clip(
                        out_em[star_idx] * (1.12 + 0.28 * beat_pulse + 0.45 * star_flash),
                        0.95,
                        1.50,
                    )

            if np.any(vis_mask):
                n_vis = int(np.sum(vis_mask))
                inst_data = np.empty((n_vis, 11), dtype=np.float32)
                inst_data[:, 0:3] = out_centers[vis_mask]
                inst_data[:, 3:6] = out_sizes[vis_mask]
                inst_data[:, 6:9] = out_colors[vis_mask]
                inst_data[:, 9] = out_em[vis_mask]
                inst_data[:, 10] = out_scales[vis_mask]
                inst_norm_xz = norm_xz_arr[vis_mask]

        # -------------------------------------------------------------------
        # Live-Stretching & Live-Expanding 1px Golden 3D HUD Boxes (509 / 348 / 404)
        # Cleanly fade to 0 by u >= 1.15 so finished hero tree is crystal clean!
        # -------------------------------------------------------------------
        hud_line_verts: Optional[np.ndarray] = None
        hud_labels: list[tuple[float, float, str, float]] = []
        if u >= 0.008 and u <= 1.16:
            hud_global_fade = 1.0 - _smoothstep(0.92, 1.15, u)
            if hud_global_fade > 0.015:
                default_tags = ["509", "348", "404", "286"]
                hud_chunks: list[np.ndarray] = []

                # Build dynamic tracking boxes matching s4_frame_by_frame.jpg
                live_boxes: list[tuple[np.ndarray, np.ndarray, float, bool, int]] = []

                # Box 0 ("509"): Vertical box hugging the rising golden mast (u in 0.01..0.64)
                if h_mast > 0.04 and u <= 0.66:
                    b0_in = _smoothstep(0.008, 0.055, u)
                    b0_out = 1.0 - _smoothstep(0.46, 0.64, u)
                    b0_a = b0_in * b0_out * hud_global_fade
                    if b0_a > 0.02:
                        mw = max(0.068, tree_base_r * 0.22)
                        live_boxes.append((
                            np.array([-mw, 0.0, -mw], dtype=np.float32),
                            np.array([mw, max(0.09, h_mast + 0.018), mw], dtype=np.float32),
                            b0_a,
                            True,
                            0,
                        ))

                # Box 1 ("348"): Wide lower pagoda-tier box expanding & bouncing LIVE with tier 0-1 r_mult!
                if u >= 0.14 and u <= 0.88:
                    b1_in = _smoothstep(0.14, 0.20, u)
                    b1_out = 1.0 - _smoothstep(0.68, 0.86, u)
                    b1_a = b1_in * b1_out * hud_global_fade
                    if b1_a > 0.02:
                        r_live1 = max(0.11, tree_base_r * 1.04 * max(tier_r_mults[0], tier_r_mults[1], 0.35))
                        live_boxes.append((
                            np.array([-r_live1, 0.02, -r_live1 * 0.82], dtype=np.float32),
                            np.array([r_live1, 0.34 * model_top_y, r_live1 * 0.82], dtype=np.float32),
                            b1_a,
                            False,
                            1,
                        ))

                # Box 2 ("404"): Mid-upper canopy tier box expanding & bouncing LIVE with tier 2-3 r_mult!
                if u >= 0.31 and u <= 1.08:
                    b2_in = _smoothstep(0.31, 0.38, u)
                    b2_out = 1.0 - _smoothstep(0.86, 1.06, u)
                    b2_a = b2_in * b2_out * hud_global_fade
                    if b2_a > 0.02:
                        r_live2 = max(0.10, tree_base_r * 0.72 * max(tier_r_mults[2], tier_r_mults[3], 0.45))
                        live_boxes.append((
                            np.array([-r_live2, 0.33 * model_top_y, -r_live2 * 0.82], dtype=np.float32),
                            np.array([r_live2, 0.67 * model_top_y, r_live2 * 0.82], dtype=np.float32),
                            b2_a,
                            True,
                            2,
                        ))

                # Box 3: Compact upper spire tracking box (u in 0.56..1.15)
                if u >= 0.56 and u <= 1.15:
                    b3_in = _smoothstep(0.56, 0.64, u)
                    b3_a = b3_in * hud_global_fade * 0.86
                    if b3_a > 0.02:
                        r_live3 = max(0.075, tree_base_r * 0.38 * max(tier_r_mults[4], tier_r_mults[5], 0.70))
                        live_boxes.append((
                            np.array([-r_live3, 0.66 * model_top_y, -r_live3], dtype=np.float32),
                            np.array([r_live3, min(1.04, model_top_y * 1.03), r_live3], dtype=np.float32),
                            b3_a,
                            False,
                            3,
                        ))

                for min_a, max_a, box_alpha, prefer_left, bi in live_boxes:
                    edges = _box_edges_from_minmax(min_a, max_a)
                    ev = np.empty((edges.shape[0], 7), dtype=np.float32)
                    ev[:, 0:3] = edges
                    ev[:, 3] = 0.98
                    ev[:, 4] = 0.84
                    ev[:, 5] = 0.36
                    ev[:, 6] = box_alpha * 0.78
                    hud_chunks.append(ev)

                    ticks = _box_corner_ticks(min_a, max_a, frac=0.13)
                    tv = np.empty((ticks.shape[0], 7), dtype=np.float32)
                    tv[:, 0:3] = ticks
                    tv[:, 3] = 1.00
                    tv[:, 4] = 0.94
                    tv[:, 5] = 0.64
                    tv[:, 6] = min(1.0, box_alpha * 0.96)
                    hud_chunks.append(tv)

                    if bi < len(hud_ids) and hud_ids[bi]:
                        tag_str = str(hud_ids[bi])
                    else:
                        tag_str = default_tags[bi % len(default_tags)]

                    use_left = prefer_left and (ax > 0.22)
                    corner_3d = np.array(
                        [[min_a[0] if use_left else max_a[0], max_a[1], 0.0]],
                        dtype=np.float32,
                    )
                    cpx, cpy, _ = _project_points(corner_3d, mvp, self.width, self.height)
                    # Clean outer-corner offset so numbers never collide with box lines
                    x_off = -(self._font_size * 2.55) if use_left else 10.0
                    y_off = -self._font_size * 0.55
                    lx = _clamp(float(cpx[0]) + x_off, 12.0, self.width - self._font_size * 2.8)
                    ly = _clamp(float(cpy[0]) + y_off, 12.0, self.height - self._font_size * 1.4)
                    hud_labels.append((lx, ly, tag_str, float(box_alpha)))

                if hud_chunks:
                    hud_line_verts = np.concatenate(hud_chunks, axis=0)

        return {
            "anchor": anchor,
            "model": model,
            "mc": mc,
            "archetype": archetype,
            "ax": ax,
            "ay": ay,
            "eff_scale": eff_scale,
            "anchor_px": anchor_px,
            "anchor_py": anchor_py,
            "scale_px": scale_px,
            "t_local": t_local,
            "grow_dur": grow_dur,
            "u": u,
            "g": g,
            "seed": seed,
            "show_ribs": show_ribs,
            "show_star": show_star,
            "refl_strength": refl_strength,
            "depth_z": depth_z,
            "ground_aspect": ground_aspect,
            "mvp": mvp,
            "rot3": rot3,
            "h_mast": h_mast,
            "mast_alpha": mast_alpha,
            "rib_alpha": rib_alpha,
            "inst_data": inst_data,
            "inst_norm_xz": inst_norm_xz,
            "rib_line_verts": rib_line_verts,
            "hud_line_verts": hud_line_verts,
            "hud_labels": hud_labels,
            "fairy_flare_pts": fairy_flare_pts,
            "star_screen_pt": star_screen_pt,
            "star_vis": star_vis,
            "star_flash": star_flash,
        }

    # -----------------------------------------------------------------------
    # ModernGL GPU Passes
    # -----------------------------------------------------------------------

    def _upload_and_draw_cubes_gl(
        self,
        inst_data: np.ndarray,
        mvp: np.ndarray,
        rot3: np.ndarray,
        beat_pulse: float,
        mirror: bool,
        refl_strength: float,
    ) -> None:
        raw = np.ascontiguousarray(inst_data, dtype=np.float32).tobytes()
        self._ensure_inst_capacity(len(raw))
        self._inst_vbo.write(raw)

        # ModernGL expects column-major float32 bytes -> transpose row-major numpy matrices!
        self._cube_prog["u_mvp"].write(np.ascontiguousarray(mvp.T, dtype=np.float32).tobytes())
        self._cube_prog["u_normal_mat"].write(np.ascontiguousarray(rot3.T, dtype=np.float32).tobytes())
        self._cube_prog["u_mirror"].value = -1.0 if mirror else 1.0
        self._cube_prog["u_beat_pulse"].value = float(beat_pulse)
        self._cube_prog["u_refl_strength"].value = float(refl_strength)

        self._cube_vao.render(mode=self._mgl.TRIANGLES, instances=int(inst_data.shape[0]))

    def _upload_and_draw_lines_gl(
        self,
        line_verts: np.ndarray,
        mvp: np.ndarray,
        mirror: bool = False,
    ) -> None:
        raw = np.ascontiguousarray(line_verts, dtype=np.float32).tobytes()
        self._ensure_line_capacity(len(raw))
        self._line_vbo.write(raw)

        self._line_prog["u_mvp"].write(np.ascontiguousarray(mvp.T, dtype=np.float32).tobytes())
        self._line_prog["u_mirror"].value = -1.0 if mirror else 1.0

        self._line_vao.render(mode=self._mgl.LINES, vertices=int(line_verts.shape[0]))

    def _render_3d_gpu(
        self,
        states: list[dict[str, Any]],
        beat_pulse: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Render main 3D cubes + ribs + HUD boxes, and half-res mirrored reflections on GPU.

        Returns `(tree_premul_rgba_u8, combined_premul_rgba_u8, refl_half_premul_u8)` all top-down.
        """
        ctx = self.ctx
        mgl = self._mgl

        # 1. Main 3D tree + golden rib-cage pass (used for both overlay AND clean tree_mask_luma)
        self._fbo.use()
        ctx.viewport = (0, 0, self.width, self.height)
        ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx.enable(mgl.DEPTH_TEST)
        ctx.depth_func = "<="

        # Opaque instanced cubes first (depth write ON, blend OFF)
        ctx.disable(mgl.BLEND)
        ctx.depth_mask = True
        for st in states:
            inst = st["inst_data"]
            if inst is not None and len(inst) > 0:
                self._upload_and_draw_cubes_gl(
                    inst, st["mvp"], st["rot3"], beat_pulse, mirror=False, refl_strength=1.0
                )

        # Translucent glowing golden rib-cage lines (depth test ON, depth write OFF, premul SRC_OVER)
        ctx.enable(mgl.BLEND)
        ctx.blend_func = (mgl.ONE, mgl.ONE_MINUS_SRC_ALPHA)
        ctx.depth_mask = False
        try:
            ctx.line_width = 1.6
        except Exception:
            pass
        for st in states:
            rlv = st["rib_line_verts"]
            if rlv is not None and len(rlv) > 0:
                self._upload_and_draw_lines_gl(rlv, st["mvp"], mirror=False)

        # Readback main tree pass (flip bottom-up OpenGL -> top-down image)
        raw_tree = self._fbo.read(components=4, alignment=1)
        tree_premul = np.frombuffer(raw_tree, dtype=np.uint8).reshape(self.height, self.width, 4)[::-1].copy()

        # Blend solid luminous golden central mast column under/into tree_premul for Stage 0/1
        for st in states:
            if st["mast_alpha"] > 0.015 and st["h_mast"] > 0.02:
                self._draw_mast_column_cpu(tree_premul, st, mirror=False, under_existing=True)

        # 2. Render crisp 1px 3D HUD wireframe boxes on top
        combined_premul = tree_premul.copy()
        for st in states:
            hlv = st["hud_line_verts"]
            if hlv is not None and len(hlv) > 0:
                self._draw_lines_cpu(combined_premul, hlv, st["mvp"], thickness=1)

        # 3. Mirrored wet-ground reflection pass into half-res FBO
        self._refl_fbo.use()
        ctx.viewport = (0, 0, self.refl_w, self.refl_h)
        ctx.clear(0.0, 0.0, 0.0, 0.0, depth=1.0)
        ctx.enable(mgl.DEPTH_TEST)
        ctx.depth_mask = True
        ctx.disable(mgl.BLEND)

        has_refl = False
        for st in states:
            inst = st["inst_data"]
            if inst is not None and len(inst) > 0 and st["refl_strength"] > 0.02:
                has_refl = True
                self._upload_and_draw_cubes_gl(
                    inst,
                    st["mvp"],
                    st["rot3"],
                    beat_pulse,
                    mirror=True,
                    refl_strength=st["refl_strength"],
                )

        if has_refl:
            raw_refl = self._refl_fbo.read(components=4, alignment=1)
            refl_half = (
                np.frombuffer(raw_refl, dtype=np.uint8).reshape(self.refl_h, self.refl_w, 4)[::-1].copy()
            )
        else:
            refl_half = np.zeros((self.refl_h, self.refl_w, 4), dtype=np.uint8)

        # Mirror golden mast + springing ribs into half-res reflection buffer too
        for st in states:
            if st["refl_strength"] <= 0.02:
                continue
            if st["mast_alpha"] > 0.015 and st["h_mast"] > 0.02:
                self._draw_mast_column_cpu(refl_half, st, mirror=True, under_existing=False)
            rlv = st["rib_line_verts"]
            if rlv is not None and len(rlv) > 0:
                self._draw_lines_cpu(refl_half, rlv, st["mvp"], thickness=1, mirror=True, alpha_scale=st["refl_strength"] * 0.55)

        ctx.depth_mask = True
        ctx.disable(mgl.BLEND)
        return tree_premul, combined_premul, refl_half

    # -----------------------------------------------------------------------
    # Pure-NumPy / OpenCV Fast CPU Passes (Packed uint32 + Tight Dirty ROIs)
    # -----------------------------------------------------------------------

    def _rasterize_voxels_cpu(
        self,
        canvas_premul: np.ndarray,
        inst_data: np.ndarray,
        inst_norm_xz: Optional[np.ndarray],
        mvp: np.ndarray,
        rot3: np.ndarray,
        beat_pulse: float,
        mirror: bool = False,
        refl_strength: float = 1.0,
    ) -> Optional[tuple[int, int, int, int]]:
        """Fast vectorized painter's-algorithm 3D voxel rasterizer with packed uint32 blits."""
        ch, cw = canvas_premul.shape[:2]
        centers = inst_data[:, 0:3]
        sizes = inst_data[:, 3:6]
        colors = inst_data[:, 6:9]
        emissive = inst_data[:, 9]
        scales = inst_data[:, 10]

        px, py, z_ndc, inv_w = _project_points_with_w(centers, mvp, cw, ch, mirror=mirror)

        # Analytical perspective screen half-extents (avoids a second full matrix multiply!)
        proj_y_gain = abs(float(mvp[1, 1])) * (0.5 * float(ch))
        proj_x_gain = abs(float(mvp[0, 0])) * (0.5 * float(cw))
        max_ext = max(cw, ch) * 0.08
        half_h = np.clip(0.54 * sizes[:, 1] * scales * proj_y_gain * np.abs(inv_w), 0.9, max_ext)
        half_w = np.clip(
            0.54 * np.maximum(sizes[:, 0], sizes[:, 2]) * scales * proj_x_gain * np.abs(inv_w),
            0.9,
            max_ext,
        )

        # Cull off-screen cubes
        valid = (
            (z_ndc >= -1.0)
            & (z_ndc <= 1.0)
            & (px + half_w >= 0.0)
            & (px - half_w < float(cw))
            & (py + half_h >= 0.0)
            & (py - half_h < float(ch))
        )
        if not np.any(valid):
            return None

        px = px[valid]
        py = py[valid]
        z_ndc = z_ndc[valid]
        half_w = half_w[valid]
        half_h = half_h[valid]
        colors_v = colors[valid]
        em_v = emissive[valid]
        local_y = np.maximum(centers[valid, 1], 0.0)

        # Painter's sort: far (higher z_ndc) -> near (lower z_ndc)
        order = np.argsort(z_ndc)[::-1]
        px = px[order]
        py = py[order]
        half_w = half_w[order]
        half_h = half_h[order]
        colors_v = colors_v[order]
        em_v = em_v[order]
        local_y = local_y[order]

        # Directional warm-key + cool-sky + subtle rim shading for crisp 3D depth on CPU
        if inst_norm_xz is not None and len(inst_norm_xz) == len(centers):
            nxz = inst_norm_xz[valid][order]
            # Rotate radial (nx, 0, nz) by rot3 into camera space
            cam_nx = nxz[:, 0] * float(rot3[0, 0]) + nxz[:, 1] * float(rot3[0, 2])
            cam_nz = nxz[:, 0] * float(rot3[2, 0]) + nxz[:, 1] * float(rot3[2, 2])
            # Warm key from upper-front-right (0.52, 0.78, 0.64)
            ndl = np.clip(0.45 + 0.42 * cam_nx + 0.48 * cam_nz, 0.14, 1.15)[:, None]
            rim = (np.clip(-0.62 * cam_nx - 0.58 * cam_nz, 0.0, 1.0) ** 2 * 0.28)[:, None]
        else:
            ndl = 0.85
            rim = 0.0

        em_blend = np.clip(em_v, 0.0, 1.0)[:, None]
        key_tint = np.array([[1.10, 1.02, 0.90]], dtype=np.float32)
        sky_fill = np.array([[0.10, 0.13, 0.20]], dtype=np.float32)
        rim_col = np.array([[0.68, 0.78, 0.96]], dtype=np.float32)

        lit_body = colors_v * (key_tint * ndl + 0.24) + sky_fill * (0.28 + 0.72 * colors_v) + rim_col * rim * (0.35 + 0.65 * colors_v)
        lit_top = np.clip(lit_body * 1.24 + 0.055, 0.0, 1.0)

        em_boost = (1.0 + 0.34 * np.clip(em_v, 0.0, 1.5) + 0.14 * beat_pulse)[:, None]
        hot_mix = np.clip((em_v - 0.65) * 0.55, 0.0, 0.42)[:, None]
        hot_col = colors_v * (1.0 - hot_mix) + np.array([[1.0, 0.97, 0.88]], dtype=np.float32) * hot_mix
        em_col = np.clip(hot_col * em_boost, 0.0, 1.0)

        rgb_body = np.clip(lit_body * (1.0 - em_blend) + em_col * em_blend, 0.0, 1.0)
        rgb_top = np.clip(lit_top * (1.0 - em_blend) + em_col * em_blend, 0.0, 1.0)

        if mirror:
            fresnel = np.exp(-local_y * 2.15) * np.clip(1.0 - local_y * 0.62, 0.0, 1.0)
            alpha = np.clip(
                refl_strength * (0.28 + 0.72 * fresnel) * (0.72 + 0.42 * em_blend[:, 0]),
                0.0,
                0.92,
            )
            rgb_body *= (0.76 + 0.34 * em_blend)
        else:
            alpha = np.ones(len(px), dtype=np.float32)

        x0 = np.clip(np.floor(px - half_w).astype(np.int32), 0, cw - 1)
        x1 = np.clip(np.ceil(px + half_w).astype(np.int32), 1, cw)
        y0 = np.clip(np.floor(py - half_h).astype(np.int32), 0, ch - 1)
        y1 = np.clip(np.ceil(py + half_h).astype(np.int32), 1, ch)

        roi = (int(x0.min()), int(y0.min()), int(x1.max()), int(y1.max()))

        # Pack RGBA uint8 into single uint32 words (little-endian: R | G<<8 | B<<16 | A<<24)
        body_u8 = np.clip(rgb_body * alpha[:, None] * 255.0 + 0.5, 0, 255).astype(np.uint32)
        a_u32 = np.clip(alpha * 255.0 + 0.5, 0, 255).astype(np.uint32)
        packed_body = (
            body_u8[:, 0] | (body_u8[:, 1] << 8) | (body_u8[:, 2] << 16) | (a_u32 << 24)
        )

        canvas_u32 = canvas_premul.view(np.uint32).reshape(ch, cw)
        x0_l = x0.tolist()
        x1_l = x1.tolist()
        y0_l = y0.tolist()
        y1_l = y1.tolist()
        pb_l = packed_body.tolist()

        if mirror:
            for ix0, ix1, iy0, iy1, pb in zip(x0_l, x1_l, y0_l, y1_l, pb_l):
                canvas_u32[iy0:iy1, ix0:ix1] = pb
        else:
            top_u8 = np.clip(rgb_top * alpha[:, None] * 255.0 + 0.5, 0, 255).astype(np.uint32)
            packed_top = (
                top_u8[:, 0] | (top_u8[:, 1] << 8) | (top_u8[:, 2] << 16) | (a_u32 << 24)
            )
            pt_l = packed_top.tolist()
            for ix0, ix1, iy0, iy1, pb, pt in zip(x0_l, x1_l, y0_l, y1_l, pb_l, pt_l):
                canvas_u32[iy0:iy1, ix0:ix1] = pb
                dh = iy1 - iy0
                if dh >= 3:
                    canvas_u32[iy0 : iy0 + (dh >> 1 if dh <= 4 else dh // 3), ix0:ix1] = pt

        return roi

    def _draw_mast_column_cpu(
        self,
        canvas_premul: np.ndarray,
        st: dict[str, Any],
        mirror: bool = False,
        under_existing: bool = False,
    ) -> Optional[tuple[int, int, int, int]]:
        """Render the solid luminous warm-champagne-gold vertical central column (Stage 0/1)."""
        mast_alpha = float(st["mast_alpha"])
        h_mast = float(st["h_mast"])
        if mast_alpha <= 0.015 or h_mast <= 0.02:
            return None
        ch, cw = canvas_premul.shape[:2]
        mvp = st["mvp"]
        a_scale = (st["refl_strength"] * 0.52) if mirror else 1.0
        eff_a = mast_alpha * a_scale
        if eff_a <= 0.015:
            return None

        # Project 6 tapered vertical cross-section slices of the glowing champagne-gold cylinder
        n_bands = 10
        ys = np.linspace(0.0, h_mast, n_bands + 1, dtype=np.float32)
        fracs = ys / max(h_mast, 1e-4)
        # Architectural lighthouse pillar taper (wider warm pedestal base -> slender spire)
        rads = (0.032 * (1.0 - 0.42 * fracs) + 0.012 * np.exp(-fracs * 6.0)).astype(np.float32)

        # Build left/right silhouette edges in camera-facing X direction using yaw inverse
        rot3 = st["rot3"]
        # World-space camera right vector is row 0 of rot3
        rx_dir = float(rot3[0, 0])
        rz_dir = float(rot3[0, 2])
        rlen = math.hypot(rx_dir, rz_dir)
        if rlen > 1e-4:
            rx_dir /= rlen
            rz_dir /= rlen
        else:
            rx_dir, rz_dir = 1.0, 0.0

        pts_l = np.stack([-rads * rx_dir, ys, -rads * rz_dir], axis=1)
        pts_r = np.stack([rads * rx_dir, ys, rads * rz_dir], axis=1)
        pts_all = np.concatenate([pts_l, pts_r], axis=0)
        px, py, z_ndc = _project_points(pts_all, mvp, cw, ch, mirror=mirror)
        if np.any(z_ndc > 1.0) or np.any(z_ndc < -1.0):
            return None

        m = n_bands + 1
        l_pts = np.stack([px[:m], py[:m]], axis=1)
        r_pts = np.stack([px[m:], py[m:]], axis=1)

        # Tight bounding ROI
        pad = 6
        rx0 = max(0, int(math.floor(float(np.min(px)))) - pad)
        rx1 = min(cw, int(math.ceil(float(np.max(px)))) + pad + 1)
        ry0 = max(0, int(math.floor(float(np.min(py)))) - pad)
        ry1 = min(ch, int(math.ceil(float(np.max(py)))) + pad + 1)
        if rx1 <= rx0 or ry1 <= ry0:
            return None

        rw, rh = rx1 - rx0, ry1 - ry0
        layer = np.zeros((rh, rw, 4), dtype=np.float32)

        # Outer warm champagne-gold translucent sheath polygon
        poly_outer = np.concatenate([l_pts, r_pts[::-1]], axis=0)
        poly_outer[:, 0] -= rx0
        poly_outer[:, 1] -= ry0
        a_outer = float(np.clip(eff_a * 0.62, 0.0, 0.88))
        cv2.fillPoly(
            layer,
            [np.round(poly_outer).astype(np.int32).reshape(-1, 1, 2)],
            (0.95 * a_outer, 0.74 * a_outer, 0.36 * a_outer, a_outer),
            lineType=cv2.LINE_AA,
        )

        # Brighter luminous warm-champagne inner core column (50% width)
        c_pts = 0.5 * (l_pts + r_pts)
        inner_l = c_pts + 0.50 * (l_pts - c_pts)
        inner_r = c_pts + 0.50 * (r_pts - c_pts)
        poly_inner = np.concatenate([inner_l, inner_r[::-1]], axis=0)
        poly_inner[:, 0] -= rx0
        poly_inner[:, 1] -= ry0
        a_inner = float(np.clip(eff_a * 0.76, 0.0, 0.92))
        cv2.fillPoly(
            layer,
            [np.round(poly_inner).astype(np.int32).reshape(-1, 1, 2)],
            (1.00 * a_inner, 0.89 * a_inner, 0.58 * a_inner, a_inner),
            lineType=cv2.LINE_AA,
        )

        # Subtle glowing horizontal architectural collar notches along the rising mast
        for bi in range(1, n_bands, 2):
            p_a = (int(round(l_pts[bi, 0] - rx0)), int(round(l_pts[bi, 1] - ry0)))
            p_b = (int(round(r_pts[bi, 0] - rx0)), int(round(r_pts[bi, 1] - ry0)))
            a_ring = float(np.clip(eff_a * 0.80, 0.0, 0.95))
            cv2.line(
                layer,
                p_a,
                p_b,
                (1.00 * a_ring, 0.92 * a_ring, 0.68 * a_ring, a_ring),
                thickness=1,
                lineType=cv2.LINE_AA,
            )

        # Vertical Fresnel attenuation when mirrored on wet ground
        if mirror:
            ys_roi = np.linspace(1.0, 0.15, rh, dtype=np.float32)[:, None, None]
            layer *= ys_roi

        dst_roi = canvas_premul[ry0:ry1, rx0:rx1]
        dst_f = dst_roi.astype(np.float32) * (1.0 / 255.0)
        if under_existing:
            # Blend mast BEHIND existing opaque voxels (DST_OVER)
            inv_dst_a = 1.0 - dst_f[:, :, 3:4]
            out = np.clip(dst_f + layer * inv_dst_a, 0.0, 1.0)
        else:
            inv_src_a = 1.0 - layer[:, :, 3:4]
            out = np.clip(layer + dst_f * inv_src_a, 0.0, 1.0)
        dst_roi[:] = (out * 255.0 + 0.5).astype(np.uint8)
        return (rx0, ry0, rx1, ry1)

    def _draw_lines_cpu(
        self,
        canvas_premul: np.ndarray,
        line_verts: np.ndarray,
        mvp: np.ndarray,
        thickness: int = 1,
        mirror: bool = False,
        alpha_scale: float = 1.0,
    ) -> Optional[tuple[int, int, int, int]]:
        """Fast tight-ROI 3D line rasterizer (avoids full-frame float32 allocations)."""
        ch, cw = canvas_premul.shape[:2]
        pts = line_verts[:, 0:3]
        cols = line_verts[:, 3:7]
        px, py, z_ndc = _project_points(pts, mvp, cw, ch, mirror=mirror)

        n_segs = len(pts) // 2
        if n_segs == 0:
            return None

        p0x = px[0::2]
        p1x = px[1::2]
        p0y = py[0::2]
        p1y = py[1::2]
        z0 = z_ndc[0::2]
        z1 = z_ndc[1::2]
        c_mid = 0.5 * (cols[0::2] + cols[1::2])
        a_seg = np.clip(c_mid[:, 3] * float(alpha_scale), 0.0, 1.0)

        keep = (
            (z0 >= -1.0) & (z0 <= 1.0)
            & (z1 >= -1.0) & (z1 <= 1.0)
            & (a_seg > 0.015)
            & (np.maximum(p0x, p1x) >= -4.0)
            & (np.minimum(p0x, p1x) < cw + 4.0)
            & (np.maximum(p0y, p1y) >= -4.0)
            & (np.minimum(p0y, p1y) < ch + 4.0)
        )
        if not np.any(keep):
            return None

        p0x = p0x[keep]
        p1x = p1x[keep]
        p0y = p0y[keep]
        p1y = p1y[keep]
        c_mid = c_mid[keep]
        a_seg = a_seg[keep]

        # Tight bounding box ROI around visible line endpoints
        pad = thickness + 3
        rx0 = max(0, int(math.floor(float(min(p0x.min(), p1x.min())))) - pad)
        rx1 = min(cw, int(math.ceil(float(max(p0x.max(), p1x.max())))) + pad + 1)
        ry0 = max(0, int(math.floor(float(min(p0y.min(), p1y.min())))) - pad)
        ry1 = min(ch, int(math.ceil(float(max(p0y.max(), p1y.max())))) + pad + 1)
        if rx1 <= rx0 or ry1 <= ry0:
            return None

        rw, rh = rx1 - rx0, ry1 - ry0
        layer = np.zeros((rh, rw, 4), dtype=np.uint8)

        x0_i = np.rint(p0x - rx0).astype(np.int32).tolist()
        y0_i = np.rint(p0y - ry0).astype(np.int32).tolist()
        x1_i = np.rint(p1x - rx0).astype(np.int32).tolist()
        y1_i = np.rint(p1y - ry0).astype(np.int32).tolist()
        cr_l = np.clip(c_mid[:, 0] * a_seg * 255.0 + 0.5, 0, 255).astype(np.uint8).tolist()
        cg_l = np.clip(c_mid[:, 1] * a_seg * 255.0 + 0.5, 0, 255).astype(np.uint8).tolist()
        cb_l = np.clip(c_mid[:, 2] * a_seg * 255.0 + 0.5, 0, 255).astype(np.uint8).tolist()
        ca_l = np.clip(a_seg * 255.0 + 0.5, 0, 255).astype(np.uint8).tolist()

        for xa, ya, xb, yb, cr, cg, cb, ca in zip(x0_i, y0_i, x1_i, y1_i, cr_l, cg_l, cb_l, ca_l):
            cv2.line(layer, (xa, ya), (xb, yb), (cr, cg, cb, ca), thickness=thickness, lineType=cv2.LINE_AA)

        # Sparse uint16 SRC_OVER blend ONLY on drawn line pixels (~2-5% of ROI!)
        nz = layer[:, :, 3] > 0
        if np.any(nz):
            dst_roi = canvas_premul[ry0:ry1, rx0:rx1]
            src_px = layer[nz].astype(np.uint16)
            dst_px = dst_roi[nz].astype(np.uint16)
            inv_a = 255 - src_px[:, 3:4]
            out_px = np.minimum(255, src_px + ((dst_px * inv_a + 127) // 255))
            dst_roi[nz] = out_px.astype(np.uint8)
        return (rx0, ry0, rx1, ry1)

    def _render_3d_cpu(
        self,
        states: list[dict[str, Any]],
        beat_pulse: float,
    ) -> tuple[
        np.ndarray,
        np.ndarray,
        np.ndarray,
        Optional[tuple[int, int, int, int]],
        Optional[tuple[int, int, int, int]],
        Optional[tuple[int, int, int, int]],
    ]:
        # Clear ONLY previous frame's dirty ROIs (sub-millisecond instead of clearing 30MB!)
        if self._prev_tree_roi is not None:
            x0, y0, x1, y1 = self._prev_tree_roi
            self._tree_premul_buf[y0:y1, x0:x1] = 0
        if self._prev_comb_roi is not None:
            x0, y0, x1, y1 = self._prev_comb_roi
            self._comb_premul_buf[y0:y1, x0:x1] = 0
        if self._prev_refl_roi is not None:
            x0, y0, x1, y1 = self._prev_refl_roi
            self._refl_half_buf[y0:y1, x0:x1] = 0

        tree_premul = self._tree_premul_buf
        refl_half = self._refl_half_buf
        tree_roi: Optional[tuple[int, int, int, int]] = None
        refl_roi: Optional[tuple[int, int, int, int]] = None

        # Render anchors far-to-near (larger depth_z first)
        ordered = sorted(states, key=lambda s: float(s["depth_z"]), reverse=True)
        for st in ordered:
            # 1. Stage 0/1 solid luminous champagne-gold rising central mast (under voxels)
            if st["mast_alpha"] > 0.015 and st["h_mast"] > 0.02:
                r = self._draw_mast_column_cpu(tree_premul, st, mirror=False, under_existing=False)
                tree_roi = _union_roi(tree_roi, r)
                if st["refl_strength"] > 0.02:
                    rr = self._draw_mast_column_cpu(refl_half, st, mirror=True, under_existing=False)
                    refl_roi = _union_roi(refl_roi, rr)

            # 2. Stage 1 elastic springing pagoda-eave ribs (lush warm translucent champagne-gold)
            rlv = st["rib_line_verts"]
            if rlv is not None and len(rlv) > 0:
                r = self._draw_lines_cpu(tree_premul, rlv, st["mvp"], thickness=2, mirror=False)
                tree_roi = _union_roi(tree_roi, r)
                if st["refl_strength"] > 0.02:
                    rr = self._draw_lines_cpu(
                        refl_half, rlv, st["mvp"], thickness=1, mirror=True, alpha_scale=st["refl_strength"] * 0.55
                    )
                    refl_roi = _union_roi(refl_roi, rr)

            # 3. Stage 2-4 elastic voxels (foliage, baubles, squash-stretch gifts, fairy lights, crown star)
            inst = st["inst_data"]
            if inst is not None and len(inst) > 0:
                r = self._rasterize_voxels_cpu(
                    tree_premul,
                    inst,
                    st["inst_norm_xz"],
                    st["mvp"],
                    st["rot3"],
                    beat_pulse,
                    mirror=False,
                    refl_strength=1.0,
                )
                tree_roi = _union_roi(tree_roi, r)
                if st["refl_strength"] > 0.02:
                    rr = self._rasterize_voxels_cpu(
                        refl_half,
                        inst,
                        st["inst_norm_xz"],
                        st["mvp"],
                        st["rot3"],
                        beat_pulse,
                        mirror=True,
                        refl_strength=st["refl_strength"],
                    )
                    refl_roi = _union_roi(refl_roi, rr)

        # Copy ONLY tree_roi into combined buffer before drawing crisp 1px golden 3D HUD boxes
        comb_premul = self._comb_premul_buf
        comb_roi = tree_roi
        if tree_roi is not None:
            tx0, ty0, tx1, ty1 = tree_roi
            comb_premul[ty0:ty1, tx0:tx1] = tree_premul[ty0:ty1, tx0:tx1]

        for st in ordered:
            hlv = st["hud_line_verts"]
            if hlv is not None and len(hlv) > 0:
                hr = self._draw_lines_cpu(comb_premul, hlv, st["mvp"], thickness=1, mirror=False)
                comb_roi = _union_roi(comb_roi, hr)

        self._prev_tree_roi = tree_roi
        self._prev_comb_roi = comb_roi
        self._prev_refl_roi = refl_roi
        return tree_premul, comb_premul, refl_half, tree_roi, comb_roi, refl_roi

    # -----------------------------------------------------------------------
    # 2D Visual FX Layers (Beacons, Spirals, Flares, HUD Tags, Comets, Neon, Particles)
    # -----------------------------------------------------------------------

    def _render_ground_beacon(self, glow_rgb: np.ndarray, st: dict[str, Any]) -> None:
        t_local = st["t_local"]
        u = st["u"]
        if t_local < -0.35 or u > 0.58:
            return
        cx, cy = st["anchor_px"], st["anchor_py"]
        scale_px = st["scale_px"]
        fade_in = _smoothstep(-0.35, -0.02, t_local)
        fade_out = 1.0 - _smoothstep(0.24, 0.56, u)
        vis = fade_in * fade_out
        if vis <= 0.01:
            return

        gold = (1.00, 0.85, 0.44)
        warm_core = (1.00, 0.96, 0.80)

        # Warm glowing floor seed pedestal foreshortened by true ground-plane perspective
        ga = float(st.get("ground_aspect", 0.24))
        rx = max(18.0, scale_px * 0.20 * (0.48 + 0.52 * fade_in))
        ry = max(3.5, rx * ga)
        _add_radial_glow_patch(glow_rgb, cx, cy, rx, ry, gold, vis * 0.68, power=2.0)
        _add_radial_glow_patch(glow_rgb, cx, cy, rx * 0.36, ry * 0.42, warm_core, vis * 0.95, power=1.6)

        # Expanding delicate golden 3D-projected perspective ripple ring lying flat on y=0.002
        h, w = glow_rgb.shape[:2]
        ring_u = _clamp((u + 0.10) / 0.55, 0.0, 1.0)
        ring_r_local = 0.08 + 0.30 * ring_u
        ring_a = vis * (1.0 - 0.58 * ring_u)
        if ring_a > 0.015:
            thetas = np.linspace(0.0, 2.0 * math.pi, 48, endpoint=False, dtype=np.float32)
            ring_3d = np.stack(
                [np.cos(thetas) * ring_r_local, np.full_like(thetas, 0.002), np.sin(thetas) * ring_r_local],
                axis=1,
            )
            rpx, rpy, _ = _project_points(ring_3d, st["mvp"], w, h)
            pts_i = np.stack([np.rint(rpx), np.rint(rpy)], axis=1).astype(np.int32)
            x0 = max(0, int(np.min(pts_i[:, 0])) - 6)
            x1 = min(w, int(np.max(pts_i[:, 0])) + 7)
            y0 = max(0, int(np.min(pts_i[:, 1])) - 6)
            y1 = min(h, int(np.max(pts_i[:, 1])) + 7)
            if x1 > x0 and y1 > y0:
                ring_mask = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
                pts_local = pts_i.copy()
                pts_local[:, 0] -= x0
                pts_local[:, 1] -= y0
                cv2.polylines(
                    ring_mask,
                    [pts_local.reshape(-1, 1, 2)],
                    isClosed=True,
                    color=float(ring_a * 0.78),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
                roi = glow_rgb[y0:y1, x0:x1]
                roi[:, :, 0] += ring_mask * gold[0]
                roi[:, :, 1] += ring_mask * gold[1]
                roi[:, :, 2] += ring_mask * gold[2]

        # Soft vertical golden aura hugging the rising mast during Stage 0-1
        if st["mast_alpha"] > 0.02 and st["h_mast"] > 0.04:
            mast_h_px = max(14.0, st["h_mast"] * scale_px)
            aura_w = max(8.0, scale_px * 0.045)
            _add_radial_glow_patch(
                glow_rgb,
                cx,
                cy - mast_h_px * 0.48,
                aura_w,
                mast_h_px * 0.56,
                gold,
                st["mast_alpha"] * 0.34,
                power=2.2,
            )

    def _render_spiral_comet(
        self,
        glow_rgb: np.ndarray,
        tree_glow_rgb: np.ndarray,
        st: dict[str, Any],
        scene_time: float,
    ) -> None:
        """Render orbiting golden magic spiral sparkle ribbon + falling golden stardust droplets."""
        u = st["u"]
        if u < 0.0 or u > 1.18:
            return
        curve_arr = st["mc"]["spiral_curve"]
        if curve_arr is None or len(curve_arr) < 4:
            return

        n_pts = curve_arr.shape[0]
        prog = _clamp(u / 1.04, 0.0, 1.0)
        fade_end = 1.0 - _smoothstep(0.92, 1.16, u)
        fade_start = _smoothstep(0.0, 0.04, u)
        vis = fade_start * fade_end
        if vis <= 0.01:
            return

        head_idx = prog * (n_pts - 1)
        tail_len = max(8.0, 0.34 * (n_pts - 1))
        i_end = min(n_pts - 1, int(math.ceil(head_idx)))
        i_start = max(0, int(math.floor(head_idx - tail_len)))
        if i_end <= i_start:
            return

        sub_pts = curve_arr[i_start : i_end + 1]
        px, py, _ = _project_points(sub_pts, st["mvp"], self.width, self.height)
        tint = _flare_tint_for_archetype(st["archetype"])
        gold = (1.00, 0.88, 0.48)
        col = (0.68 * gold[0] + 0.32 * tint[0], 0.68 * gold[1] + 0.32 * tint[1], 0.68 * gold[2] + 0.32 * tint[2])

        # Draw tapered glittering comet ribbon
        h, w = glow_rgb.shape[:2]
        m = len(px)
        for j in range(m - 1):
            frac = (j + 1) / float(max(1, m - 1))
            alpha = (frac ** 1.7) * vis
            if alpha < 0.03:
                continue
            p0 = (int(round(px[j])), int(round(py[j])))
            p1 = (int(round(px[j + 1])), int(round(py[j + 1])))
            if (
                max(p0[0], p1[0]) < -10
                or min(p0[0], p1[0]) > w + 10
                or max(p0[1], p1[1]) < -10
                or min(p0[1], p1[1]) > h + 10
            ):
                continue
            thick = 2 if frac > 0.50 else 1
            c_tup = (float(col[0] * alpha * 0.92), float(col[1] * alpha * 0.92), float(col[2] * alpha * 0.92))
            cv2.line(glow_rgb, p0, p1, c_tup, thickness=thick, lineType=cv2.LINE_AA)
            cv2.line(tree_glow_rgb, p0, p1, c_tup, thickness=thick, lineType=cv2.LINE_AA)

        # Deterministic glittering sparkle dust + falling golden stardust droplets toward floor (f258-f268)
        seed = st["seed"]
        anchor_py = st["anchor_py"]
        n_sparks = min(56, max(16, m * 2))
        spread = max(5.0, st["scale_px"] * 0.022)
        drop_span = max(24.0, st["scale_px"] * 0.18)
        for s in range(n_sparks):
            u_s = s / float(n_sparks)
            idx_f = u_s * (m - 1)
            k0 = min(m - 1, int(idx_f))
            h1 = math.sin(s * 127.1 + seed * 3.1 + int(scene_time * 16.0) * 0.13) * 43758.5453
            h2 = math.sin(s * 269.5 + seed * 7.3) * 43758.5453
            h3 = math.sin(s * 419.2 + seed * 11.7) * 43758.5453
            r1 = h1 - math.floor(h1)
            r2 = h2 - math.floor(h2)
            r3 = h3 - math.floor(h3)

            # Half of wake motes hug the sparkling ribbon; half cascade downward as falling stardust droplets!
            if s % 2 == 0:
                jx = (r1 - 0.5) * 2.0 * spread * (1.20 - 0.65 * u_s)
                jy = (r2 - 0.5) * 2.0 * spread * (1.20 - 0.65 * u_s)
                sx = float(px[k0]) + jx
                sy = float(py[k0]) + jy
                twinkle = 0.45 + 0.55 * abs(math.sin(scene_time * 14.0 + s * 2.1))
                sp_int = (u_s ** 1.25) * vis * twinkle * 0.95
                rad = 1.9 + 2.3 * u_s * twinkle
            else:
                fall_age = (scene_time * (1.35 + 0.85 * r3) + r2) % 1.0
                jx = (r1 - 0.5) * 1.8 * spread
                jy = (fall_age * fall_age) * drop_span * (0.45 + 0.75 * r3)
                sx = float(px[k0]) + jx
                sy = min(anchor_py + 4.0, float(py[k0]) + jy)
                twinkle = 0.40 + 0.60 * abs(math.sin(scene_time * 16.0 + s * 3.1))
                sp_int = (1.0 - fall_age) * (0.35 + 0.65 * u_s) * vis * twinkle * 0.88
                rad = 1.6 + 1.8 * (1.0 - fall_age)

            if sp_int > 0.08:
                _add_radial_glow_patch(glow_rgb, sx, sy, rad, rad, (1.0, 0.94, 0.72), sp_int, power=1.8)
                _add_radial_glow_patch(tree_glow_rgb, sx, sy, rad, rad, (1.0, 0.94, 0.72), sp_int * 0.82, power=1.8)

        # Blazing 4-point starburst head at leading spiral tip
        hx, hy = float(px[-1]), float(py[-1])
        head_r = max(14.0, st["scale_px"] * 0.055)
        _draw_starburst(glow_rgb, hx, hy, head_r, col, vis * 1.15, rays=4, angle_offset=scene_time * 0.9)
        _draw_starburst(tree_glow_rgb, hx, hy, head_r * 0.75, col, vis * 0.90, rays=4, angle_offset=scene_time * 0.9)

    def _render_parabolic_comets(
        self,
        glow_rgb: np.ndarray,
        active_comets: Optional[list[dict[str, Any]]],
        scene_time: float,
    ) -> None:
        """Render parabolic shooting-star comets (cross-cut & intra-scene ignition comets)."""
        if not active_comets:
            return
        h, w = glow_rgb.shape[:2]
        for ci, c in enumerate(active_comets):
            p0 = _get(c, "p0", (0.1, 0.2))
            p1 = _get(c, "p1", (0.9, 0.2))
            arc_h = float(_get(c, "arc_h", 0.14))
            prog = _clamp(float(_get(c, "progress", 0.5)), 0.0, 1.0)
            col_raw = _get(c, "color", (1.0, 0.88, 0.50))
            col = (float(col_raw[0]), float(col_raw[1]), float(col_raw[2]))

            x0, y0 = float(p0[0]), float(p0[1])
            x1, y1 = float(p1[0]), float(p1[1])
            # Convert normalized coords -> pixels
            if abs(x0) <= 2.5 and abs(y0) <= 2.5 and abs(x1) <= 2.5 and abs(y1) <= 2.5:
                x0 *= w; y0 *= h
                x1 *= w; y1 *= h
                arc_px = arc_h * h
            else:
                arc_px = arc_h * h if arc_h <= 1.5 else arc_h

            def eval_pt(u: float) -> tuple[float, float]:
                px_u = (1.0 - u) * x0 + u * x1
                py_u = (1.0 - u) * y0 + u * y1 - arc_px * 4.0 * u * (1.0 - u)
                return px_u, py_u

            # Fade gracefully only at very end (arrival flash)
            head_vis = 1.0 - _smoothstep(0.92, 1.0, prog) * 0.25
            tail_u0 = max(0.0, prog - 0.36)
            steps = 28
            us = np.linspace(tail_u0, prog, steps, dtype=np.float32)
            pts = [eval_pt(float(u)) for u in us]

            for j in range(steps - 1):
                frac = (j + 1) / float(steps - 1)
                a = (frac ** 1.9) * head_vis
                if a < 0.02:
                    continue
                pa = (int(round(pts[j][0])), int(round(pts[j][1])))
                pb = (int(round(pts[j + 1][0])), int(round(pts[j + 1][1])))
                # Soft colored outer trail + bright white-gold inner core
                outer_c = (col[0] * a * 0.72, col[1] * a * 0.72, col[2] * a * 0.72)
                inner_c = (
                    (0.60 + 0.40 * col[0]) * a * 1.15,
                    (0.60 + 0.40 * col[1]) * a * 1.15,
                    (0.60 + 0.40 * col[2]) * a * 1.15,
                )
                cv2.line(glow_rgb, pa, pb, outer_c, thickness=max(2, int(round(2 + 6 * frac))), lineType=cv2.LINE_AA)
                cv2.line(glow_rgb, pa, pb, inner_c, thickness=max(1, int(round(1 + 2.5 * frac))), lineType=cv2.LINE_AA)

                # Shedding wake sparkles
                if j % 2 == 0 and frac > 0.15:
                    ang = j * 2.4 + ci * 1.7 + scene_time * 9.0
                    rad_off = (1.0 - frac) * 14.0 + 3.0
                    sx = pts[j][0] + math.cos(ang) * rad_off
                    sy = pts[j][1] + math.sin(ang) * rad_off
                    _add_radial_glow_patch(glow_rgb, sx, sy, 3.2, 3.2, col, a * 0.85, power=1.8)

            hx, hy = pts[-1]
            star_r = max(22.0, min(w, h) * 0.042)
            _add_radial_glow_patch(glow_rgb, hx, hy, star_r * 0.9, star_r * 0.9, col, head_vis * 0.85, power=2.0)
            _draw_starburst(glow_rgb, hx, hy, star_r * 1.35, col, head_vis * 1.25, rays=8, angle_offset=scene_time * 1.2)

    def _render_neon_strips_and_ball(
        self,
        glow_rgb: np.ndarray,
        neon_strips: Optional[list[Any]],
        bouncing_ball: bool,
        scene_time: float,
        beat_phase: float,
        beat_pulse: float,
    ) -> None:
        if not neon_strips:
            return
        h, w = glow_rgb.shape[:2]
        strip_pts: list[tuple[tuple[float, float], tuple[float, float], tuple[float, float, float]]] = []

        for i, stp in enumerate(neon_strips):
            p0_raw = _get(stp, "p0", (0.6, 0.4))
            p1_raw = _get(stp, "p1", (0.9, 0.45))
            ca = _get(stp, "color_a", (1.0, 0.82, 0.28))
            cb = _get(stp, "color_b", (0.20, 0.96, 1.0))
            phase = float(_get(stp, "phase", i * 0.35))
            width_px = float(_get(stp, "width_px", 4.2))

            p0 = (float(p0_raw[0]) * w, float(p0_raw[1]) * h)
            p1 = (float(p1_raw[0]) * w, float(p1_raw[1]) * h)

            mix_w = 0.5 + 0.5 * math.sin(2.0 * math.pi * (beat_phase * 0.5 + phase) + scene_time * 2.2)
            col = (
                float(ca[0]) * (1.0 - mix_w) + float(cb[0]) * mix_w,
                float(ca[1]) * (1.0 - mix_w) + float(cb[1]) * mix_w,
                float(ca[2]) * (1.0 - mix_w) + float(cb[2]) * mix_w,
            )
            # Traveling wave highlight down the stair treads synced to beat
            wave = 0.55 + 0.45 * math.sin(scene_time * 5.0 - i * 0.75)
            intensity = (0.62 + 0.38 * wave) * (0.80 + 0.42 * beat_pulse)
            _draw_neon_segment(glow_rgb, p0, p1, col, width_px, intensity)
            strip_pts.append((p0, p1, col))

        if bouncing_ball and len(strip_pts) >= 2:
            # Bouncing 3D glowing golden/cyan ornament ball hopping down stair treads on the beat
            n_s = len(strip_pts)
            hop_rate = 2.46  # ~147.6 BPM -> 2.46 beats/sec
            pos_f = (scene_time * hop_rate) % float(n_s)
            idx0 = int(math.floor(pos_f)) % n_s
            idx1 = (idx0 + 1) % n_s
            u = pos_f - math.floor(pos_f)

            def tread_pt(idx: int) -> tuple[float, float]:
                a, b, _ = strip_pts[idx]
                t_along = 0.35 + 0.30 * math.sin(idx * 1.15 + 0.4)
                return (a[0] * (1.0 - t_along) + b[0] * t_along, a[1] * (1.0 - t_along) + b[1] * t_along)

            xa, ya = tread_pt(idx0)
            xb, yb = tread_pt(idx1)
            # Wrap back to top smoothly without giant line jump by fading at wrap seam
            wrap_fade = 1.0
            if idx1 == 0:
                wrap_fade = 1.0 - _smoothstep(0.65, 1.0, u)
                xb, yb = xa + (w * 0.05), ya + (h * 0.05)

            bx = xa * (1.0 - u) + xb * u
            hop_arc = max(24.0, h * 0.062) * 4.0 * u * (1.0 - u)
            by = ya * (1.0 - u) + yb * u - hop_arc

            ball_r = max(10.0, min(w, h) * 0.015)
            ball_col = strip_pts[idx0][2]
            gold_mix = (
                0.55 * ball_col[0] + 0.45 * 1.0,
                0.55 * ball_col[1] + 0.45 * 0.86,
                0.55 * ball_col[2] + 0.45 * 0.38,
            )

            # Outer glowing aura + glossy 3D shaded orb + specular dot
            _add_radial_glow_patch(glow_rgb, bx, by, ball_r * 3.0, ball_r * 3.0, gold_mix, 0.70 * wrap_fade, power=2.2)
            _add_radial_glow_patch(glow_rgb, bx, by, ball_r * 1.15, ball_r * 1.15, gold_mix, 1.15 * wrap_fade, power=1.2)
            _add_radial_glow_patch(
                glow_rgb,
                bx - ball_r * 0.32,
                by - ball_r * 0.34,
                ball_r * 0.48,
                ball_r * 0.48,
                (1.0, 0.99, 0.96),
                1.25 * wrap_fade,
                power=1.6,
            )
            # Contact splash on landing (u near 0)
            if u < 0.25:
                splash = (1.0 - u / 0.25) * wrap_fade
                _add_radial_glow_patch(
                    glow_rgb, xa, ya, ball_r * 3.6, ball_r * 0.9, gold_mix, splash * 0.95, power=2.0
                )

    def _render_atmospheric_particles(
        self,
        glow_rgb: np.ndarray,
        petals_mode: str,
        scene_time: float,
    ) -> None:
        mode = (petals_mode or "none").strip().lower()
        if mode in ("none", "", "off"):
            return

        h, w = glow_rgb.shape[:2]
        p = self._particles
        n = len(p["x0"])
        scale_unit = min(w, h) / 1080.0

        if mode == "sakura":
            count = min(n, 56)
            for i in range(count):
                d = float(p["depth"][i])
                px = ((float(p["x0"][i]) + float(p["vx"][i]) * scene_time + 0.025 * math.sin(scene_time * 1.5 + float(p["phase"][i]))) % 1.08 - 0.04) * w
                py = ((float(p["y0"][i]) + float(p["vy"][i]) * scene_time * (0.7 + 0.5 * d)) % 1.08 - 0.04) * h
                if px < -16 or px > w + 16 or py < -16 or py > h + 16:
                    continue
                rad_x = max(2.8, float(p["size"][i]) * 5.2 * d * scale_unit)
                rad_y = max(1.6, rad_x * (0.42 + 0.26 * abs(math.cos(scene_time * float(p["spin"][i]) + float(p["phase"][i])))))
                ang_deg = math.degrees(scene_time * float(p["spin"][i]) + float(p["phase"][i]))
                alpha = (0.42 + 0.45 * d)
                # Soft pink petal via local ROI rotated ellipse
                ir = int(math.ceil(rad_x)) + 4
                x0, x1 = max(0, int(round(px)) - ir), min(w, int(round(px)) + ir + 1)
                y0, y1 = max(0, int(round(py)) - ir), min(h, int(round(py)) + ir + 1)
                if x1 <= x0 or y1 <= y0:
                    continue
                pm = np.zeros((y1 - y0, x1 - x0), dtype=np.float32)
                cv2.ellipse(
                    pm,
                    (int(round(px - x0)), int(round(py - y0))),
                    (max(1, int(round(rad_x))), max(1, int(round(rad_y)))),
                    ang_deg,
                    0.0,
                    360.0,
                    float(alpha),
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )
                roi = glow_rgb[y0:y1, x0:x1]
                roi[:, :, 0] += pm * 1.00
                roi[:, :, 1] += pm * (0.58 + 0.22 * d)
                roi[:, :, 2] += pm * (0.82 + 0.14 * d)

        elif mode == "snow":
            count = min(n, 64)
            for i in range(count):
                d = float(p["depth"][i])
                px = ((float(p["x0"][i]) + float(p["vx"][i]) * 0.45 * scene_time + 0.018 * math.sin(scene_time * 1.2 + float(p["phase"][i]))) % 1.06 - 0.03) * w
                py = ((float(p["y0"][i]) + float(p["vy"][i]) * 0.72 * scene_time * (0.5 + 0.7 * d)) % 1.06 - 0.03) * h
                rad = max(1.8, float(p["size"][i]) * (2.2 + 3.4 * d) * scale_unit)
                alpha = 0.34 + 0.48 * d
                _add_radial_glow_patch(glow_rgb, px, py, rad, rad, (0.88, 0.94, 1.00), alpha, power=1.7)

        elif mode == "gold":
            count = min(n, 50)
            for i in range(count):
                d = float(p["depth"][i])
                px = ((float(p["x0"][i]) + 0.016 * math.sin(scene_time * 0.9 + float(p["phase"][i]))) % 1.04 - 0.02) * w
                # Gently rising golden dust motes
                py = ((float(p["y0"][i]) - float(p["vy"][i]) * 0.38 * scene_time * (0.5 + 0.6 * d)) % 1.04 - 0.02) * h
                tw = 0.40 + 0.60 * abs(math.sin(scene_time * 3.8 + float(p["phase"][i])))
                rad = max(2.0, float(p["size"][i]) * 3.6 * d * scale_unit)
                _add_radial_glow_patch(glow_rgb, px, py, rad, rad, (1.00, 0.88, 0.48), (0.38 + 0.52 * d) * tw, power=2.0)

    def _get_hud_label_patch(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """Cache small crisp PIL-rendered telemetry text patch `(rgb_f32, alpha_f32)`."""
        cached = self._hud_label_cache.get(text)
        if cached is not None:
            return cached

        # Measure text cleanly
        dummy = Image.new("RGBA", (16, 16), (0, 0, 0, 0))
        d = ImageDraw.Draw(dummy)
        bbox = d.textbbox((0, 0), text, font=self._font)
        tw = max(8, bbox[2] - bbox[0])
        th = max(8, bbox[3] - bbox[1])
        pad = 6
        img = Image.new("RGBA", (tw + pad * 2, th + pad * 2), (0, 0, 0, 0))
        draw = ImageDraw.Draw(img)
        tx = pad - bbox[0]
        ty = pad - bbox[1]
        # Subtle dark drop-shadow for razor readability on bright night facades
        for ox, oy in ((1, 1), (2, 2), (-1, 1)):
            draw.text((tx + ox, ty + oy), text, font=self._font, fill=(8, 12, 18, 190))
        # Crisp warm cream-white numeric readout (matches reference 380 / 200 / 339 / 340 / 452)
        draw.text((tx, ty), text, font=self._font, fill=(252, 248, 232, 255))

        arr = np.asarray(img, dtype=np.float32) * (1.0 / 255.0)
        rgb = arr[:, :, :3].copy()
        alpha = arr[:, :, 3:4].copy()
        # Keep cache bounded
        if len(self._hud_label_cache) > 256:
            self._hud_label_cache.clear()
        self._hud_label_cache[text] = (rgb, alpha)
        return rgb, alpha

    def _blit_hud_labels(
        self,
        premul_rgba_f: np.ndarray,
        states: list[dict[str, Any]],
    ) -> None:
        h, w = premul_rgba_f.shape[:2]
        for st in states:
            for lx, ly, text, alpha in st["hud_labels"]:
                if alpha <= 0.02 or not text:
                    continue
                t_rgb, t_a = self._get_hud_label_patch(text)
                ph, pw = t_rgb.shape[:2]
                x0 = int(round(lx))
                y0 = int(round(ly))
                sx0 = max(0, -x0)
                sy0 = max(0, -y0)
                dx0 = max(0, x0)
                dy0 = max(0, y0)
                dx1 = min(w, x0 + pw)
                dy1 = min(h, y0 + ph)
                if dx1 <= dx0 or dy1 <= dy0:
                    continue
                sx1 = sx0 + (dx1 - dx0)
                sy1 = sy0 + (dy1 - dy0)

                sa = t_a[sy0:sy1, sx0:sx1] * float(_clamp(alpha, 0.0, 1.0))
                s_premul = t_rgb[sy0:sy1, sx0:sx1] * sa
                dst = premul_rgba_f[dy0:dy1, dx0:dx1]
                inv = 1.0 - sa
                dst[:, :, :3] = s_premul + dst[:, :, :3] * inv
                dst[:, :, 3:4] = sa + dst[:, :, 3:4] * inv

    def _finalize_reflection_buffer(
        self,
        refl_half_premul_u8: np.ndarray,
        states: list[dict[str, Any]],
        beat_pulse: float,
        refl_roi: Optional[tuple[int, int, int, int]] = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Fast half-res wet-floor blur + ground bounce pools + SIMD uint8 upscale (zero 1080p float32 churn).

        Returns `(reflection_rgba_u8 (H,W,4), reflection_luma_f32 (H,W))`.
        """
        rh, rw = self.refl_h, self.refl_w
        active_anchors = [st for st in states if st["t_local"] >= -0.25 and st["refl_strength"] > 0.01]
        if not active_anchors and refl_roi is None:
            return (
                np.zeros((self.height, self.width, 4), dtype=np.uint8),
                np.zeros((self.height, self.width), dtype=np.float32),
            )

        # Compute tight active half-res band covering mirrored geometry + ground bounce pools
        min_ground_y = 0
        work_roi = refl_roi
        if active_anchors:
            min_ground_y = max(0, min(int(round(st["anchor_py"] * 0.5)) - 2 for st in active_anchors))
            for st in active_anchors:
                ga = float(st.get("ground_aspect", 0.26))
                cx = st["anchor_px"] * 0.5
                cy = st["anchor_py"] * 0.5 + max(1.5, st["scale_px"] * 0.014 * (ga / 0.26))
                rx = max(14.0, st["scale_px"] * 0.5 * (0.28 + 0.24 * max(st["g"], 0.25)))
                ry = max(3.5, rx * ga)
                pr = (
                    int(math.floor(cx - rx)) - 4,
                    int(math.floor(cy - ry)) - 4,
                    int(math.ceil(cx + rx)) + 5,
                    int(math.ceil(cy + ry)) + 5,
                )
                work_roi = _union_roi(work_roi, pr)

        if work_roi is not None:
            # Pad for anisotropic Gaussian blur (sigmaX=2.6, sigmaY=4.8)
            wx0 = max(0, work_roi[0] - 12)
            wy0 = max(min_ground_y, work_roi[1] - 18)
            wx1 = min(rw, work_roi[2] + 12)
            wy1 = min(rh, work_roi[3] + 18)
        else:
            wx0, wy0, wx1, wy1 = 0, min_ground_y, rw, rh

        if wx1 <= wx0 or wy1 <= wy0:
            return (
                np.zeros((self.height, self.width, 4), dtype=np.uint8),
                np.zeros((self.height, self.width), dtype=np.float32),
            )

        # Process ONLY inside the compact half-res wet reflection ROI!
        rf_roi = refl_half_premul_u8[wy0:wy1, wx0:wx1].astype(np.float32) * (1.0 / 255.0)
        if np.any(rf_roi[:, :, 3] > 0.005):
            rf_roi = cv2.GaussianBlur(rf_roi, (0, 0), sigmaX=2.4, sigmaY=4.4)

        # Colored radial ambient ground bounce light pool under each tree base (in ROI coords)
        pool_roi = np.zeros((wy1 - wy0, wx1 - wx0, 3), dtype=np.float32)
        for st in active_anchors:
            vis_g = max(st["g"], st["mast_alpha"] * 0.45)
            if vis_g <= 0.01:
                continue
            rs = st["refl_strength"]
            ga = float(st.get("ground_aspect", 0.26))
            col = _ambient_pool_color(st["archetype"]) if st["u"] > 0.36 else (1.00, 0.82, 0.38)
            cx = st["anchor_px"] * 0.5 - wx0
            cy = st["anchor_py"] * 0.5 + max(1.5, st["scale_px"] * 0.014 * (ga / 0.26)) - wy0
            rx = max(14.0, st["scale_px"] * 0.5 * (0.24 + 0.28 * vis_g))
            ry = max(3.5, rx * ga)
            pool_int = rs * (0.24 + 0.58 * vis_g) * (0.92 + 0.16 * beat_pulse)
            _add_radial_glow_patch(pool_roi, cx, cy, rx, ry, col, pool_int, power=2.1)
            _add_radial_glow_patch(pool_roi, cx, cy - ry * 0.18, rx * 0.45, ry * 0.50, col, pool_int * 0.65, power=1.7)

        rf_roi[:, :, :3] = np.clip(rf_roi[:, :, :3] + pool_roi, 0.0, 1.0)
        pool_a = np.clip(np.max(pool_roi, axis=2), 0.0, 0.85)
        rf_roi[:, :, 3] = np.clip(np.maximum(rf_roi[:, :, 3], pool_a), 0.0, 1.0)

        # Convert premul -> straight uint8 RGBA inside ROI, then fast SIMD cv2.resize into full-res ROI!
        a = rf_roi[:, :, 3:4]
        straight_rgb = np.where(a > 1e-4, np.clip(rf_roi[:, :, :3] / np.maximum(a, 1e-4), 0.0, 1.0), 0.0)
        roi_rgba_u8 = np.empty((wy1 - wy0, wx1 - wx0, 4), dtype=np.uint8)
        roi_rgba_u8[:, :, :3] = (straight_rgb * 255.0 + 0.5).astype(np.uint8)
        roi_rgba_u8[:, :, 3] = (a[:, :, 0] * 255.0 + 0.5).astype(np.uint8)

        roi_luma_f32 = (
            (0.2126 * straight_rgb[:, :, 0] + 0.7152 * straight_rgb[:, :, 1] + 0.0722 * straight_rgb[:, :, 2])
            * a[:, :, 0]
        ).astype(np.float32)

        fx0 = min(self.width, wx0 * 2)
        fy0 = min(self.height, wy0 * 2)
        fx1 = min(self.width, wx1 * 2)
        fy1 = min(self.height, wy1 * 2)

        refl_rgba_u8 = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        refl_luma = np.zeros((self.height, self.width), dtype=np.float32)
        if fx1 > fx0 and fy1 > fy0:
            refl_rgba_u8[fy0:fy1, fx0:fx1] = cv2.resize(
                roi_rgba_u8, (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_LINEAR
            )
            refl_luma[fy0:fy1, fx0:fx1] = cv2.resize(
                roi_luma_f32, (fx1 - fx0, fy1 - fy0), interpolation=cv2.INTER_LINEAR
            )
        return refl_rgba_u8, refl_luma

    # -----------------------------------------------------------------------
    # Public Render Method
    # -----------------------------------------------------------------------

    def render_scene_overlay(
        self,
        scene_time: float,
        beat_phase: float,
        beat_pulse: float,
        anchors: list,
        models: list,
        camera_offset: tuple[float, float, float] = (0.0, 0.0, 1.0),
        neon_strips: Optional[list] = None,
        bouncing_ball: bool = False,
        petals_mode: str = "none",
        active_comets: Optional[list[dict]] = None,
    ) -> dict[str, Any]:
        """Render all 3D voxel geometry, HUD boxes, reflections, comets, strips, and particles."""
        scene_time = float(scene_time)
        beat_phase = float(beat_phase)
        beat_pulse = float(_clamp(beat_pulse, 0.0, 1.5))

        anchors_list = list(anchors or [])
        models_list = list(models or [])
        n_pairs = min(len(anchors_list), len(models_list))

        states: list[dict[str, Any]] = []
        star_screen_points: list[tuple[float, float, float]] = []

        for idx in range(n_pairs):
            st = self._prepare_anchor_state(
                anchors_list[idx],
                models_list[idx],
                scene_time=scene_time,
                beat_phase=beat_phase,
                beat_pulse=beat_pulse,
                camera_offset=camera_offset,
            )
            states.append(st)
            if st["star_screen_pt"] is not None:
                star_screen_points.append(st["star_screen_pt"])

        # 1. Render 3D voxel cubes + solid golden mast + elastic ribs + HUD boxes + half-res reflections
        if self.backend == "moderngl" and self.ctx is not None:
            tree_premul_u8, combined_premul_u8, refl_half_u8 = self._render_3d_gpu(states, beat_pulse)
            full_roi = (0, 0, self.width, self.height)
            tree_roi: Optional[tuple[int, int, int, int]] = full_roi
            comb_roi: Optional[tuple[int, int, int, int]] = full_roi
            refl_roi: Optional[tuple[int, int, int, int]] = (0, 0, self.refl_w, self.refl_h)
        else:
            tree_premul_u8, combined_premul_u8, refl_half_u8, tree_roi, comb_roi, refl_roi = (
                self._render_3d_cpu(states, beat_pulse)
            )

        # 2. Additive luminous 2D effects into reusable ROI-cleared buffers (zero 50MB/frame mallocs!)
        if self._prev_glow_roi is not None:
            gx0, gy0, gx1, gy1 = self._prev_glow_roi
            self._glow_rgb_buf[gy0:gy1, gx0:gx1] = 0.0
        if self._prev_tglow_roi is not None:
            tx0, ty0, tx1, ty1 = self._prev_tglow_roi
            self._tree_glow_rgb_buf[ty0:ty1, tx0:tx1] = 0.0

        glow_rgb = self._glow_rgb_buf
        tree_glow_rgb = self._tree_glow_rgb_buf

        glow_roi: Optional[tuple[int, int, int, int]] = None
        tglow_roi: Optional[tuple[int, int, int, int]] = None

        for st in states:
            if st["t_local"] < -0.35:
                continue
            # Conservative tight ROI around each active anchor for beacons, spiral, flares & crown star
            apx, apy, spx = st["anchor_px"], st["anchor_py"], st["scale_px"]
            ar = _clip_roi(
                (
                    int(apx - spx * 0.58) - 48,
                    int(apy - spx * 1.26) - 56,
                    int(apx + spx * 0.58) + 48,
                    int(apy + spx * 0.22) + 36,
                ),
                self.width,
                self.height,
            )
            glow_roi = _union_roi(glow_roi, ar)
            tglow_roi = _union_roi(tglow_roi, ar)

            self._render_ground_beacon(glow_rgb, st)
            self._render_spiral_comet(glow_rgb, tree_glow_rgb, st, scene_time)

            # 4-point starburst flares on sparkling fairy lights
            flare_tint = _flare_tint_for_archetype(st["archetype"])
            for fpx, fpy, frad, fint in st["fairy_flare_pts"]:
                _draw_starburst(glow_rgb, fpx, fpy, frad, flare_tint, fint * 0.85, rays=4, angle_offset=0.0)
                _add_radial_glow_patch(tree_glow_rgb, fpx, fpy, frad * 0.45, frad * 0.45, flare_tint, fint * 0.65, power=1.8)

            # Stage 4: Radiant 5-point crown star halo + elastic ignition starburst flash!
            if st["star_screen_pt"] is not None and st["star_vis"] > 0.02:
                sx, sy, srad = st["star_screen_pt"]
                _draw_crown_five_point_star(glow_rgb, sx, sy, srad, min(1.35, st["star_vis"]), beat_pulse)
                if st["star_flash"] > 0.02:
                    flash_r = srad * (3.2 + 1.8 * st["star_flash"])
                    _draw_starburst(
                        glow_rgb, sx, sy, flash_r, (1.00, 0.92, 0.56), st["star_flash"] * 1.45, rays=4, angle_offset=0.0
                    )
                    _add_radial_glow_patch(
                        glow_rgb, sx, sy, srad * 2.4, srad * 2.4, (1.00, 0.95, 0.76), st["star_flash"] * 0.95, power=1.8
                    )
                _add_radial_glow_patch(
                    tree_glow_rgb, sx, sy, srad * 1.15, srad * 1.15, (1.0, 0.96, 0.78), min(1.25, st["star_vis"]) * 1.15, power=1.7
                )

        # Full-screen atmospheric FX expand glow_roi only when actually enabled
        if active_comets:
            self._render_parabolic_comets(glow_rgb, active_comets, scene_time)
            glow_roi = (0, 0, self.width, self.height)
        if neon_strips:
            self._render_neon_strips_and_ball(
                glow_rgb, neon_strips, bouncing_ball, scene_time, beat_phase, beat_pulse
            )
            glow_roi = (0, 0, self.width, self.height)
        if petals_mode and petals_mode.strip().lower() not in ("none", "", "off"):
            self._render_atmospheric_particles(glow_rgb, petals_mode, scene_time)
            glow_roi = (0, 0, self.width, self.height)

        self._prev_glow_roi = glow_roi
        self._prev_tglow_roi = tglow_roi

        # Include HUD label footprints in final composite dirty ROI
        label_roi: Optional[tuple[int, int, int, int]] = None
        for st in states:
            for lx, ly, text, alpha in st["hud_labels"]:
                if alpha <= 0.02 or not text:
                    continue
                t_rgb, _ = self._get_hud_label_patch(text)
                ph, pw = t_rgb.shape[:2]
                lr = _clip_roi((int(lx) - 2, int(ly) - 2, int(lx) + pw + 4, int(ly) + ph + 4), self.width, self.height)
                label_roi = _union_roi(label_roi, lr)

        # 3. Fast SIMD uint8 Tight-ROI Combine: 3D premul + additive glow + PIL HUD tags -> straight RGBA uint8
        overlay_rgba = np.zeros((self.height, self.width, 4), dtype=np.uint8)
        # Ensure perspective ground AO contact shadow is never clipped by tight voxel ROI!
        shadow_roi: Optional[tuple[int, int, int, int]] = None
        for st in states:
            vis_sh = max(st["g"], st["mast_alpha"] * 0.35)
            if vis_sh <= 0.02:
                continue
            ga = float(st.get("ground_aspect", 0.24))
            s_rx = max(16.0, st["scale_px"] * (0.16 + 0.25 * vis_sh))
            s_ry = max(4.0, s_rx * ga * 0.96)
            scx = st["anchor_px"]
            scy = st["anchor_py"] + max(1.0, s_ry * 0.14)
            shadow_roi = _union_roi(
                shadow_roi,
                (
                    int(math.floor(scx - s_rx)) - 2,
                    int(math.floor(scy - s_ry)) - 2,
                    int(math.ceil(scx + s_rx)) + 3,
                    int(math.ceil(scy + s_ry)) + 3,
                ),
            )

        final_roi = _clip_roi(
            _union_roi(_union_roi(_union_roi(comb_roi, glow_roi), label_roi), shadow_roi),
            self.width,
            self.height,
        )
        if final_roi is not None:
            ux0, uy0, ux1, uy1 = final_roi
            comb_slice = combined_premul_u8[uy0:uy1, ux0:ux1]
            glow_u8 = cv2.convertScaleAbs(glow_rgb[uy0:uy1, ux0:ux1], alpha=255.0)

            premul_rgb = cv2.add(comb_slice[:, :, :3], glow_u8)
            glow_a = cv2.max(cv2.max(glow_u8[:, :, 0], glow_u8[:, :, 1]), glow_u8[:, :, 2])
            comb_a = comb_slice[:, :, 3]
            # Exact uint8 screen alpha: comb_a + glow_a * (255 - comb_a) / 255
            inv_ca = 255 - comb_a
            add_a = ((glow_a.astype(np.uint16) * inv_ca.astype(np.uint16) + 127) // 255).astype(np.uint8)
            premul_a = cv2.add(comb_a, add_a)

            # Perspective-foreshortened ground AO contact shadow (`dst_under` beneath voxels/gifts, never darkens tree!)
            # Two-lobe contact shadow (tight dark umbra right under trunk/gifts + soft wide outer penumbra)
            rh_f, rw_f = premul_a.shape[:2]
            for st in states:
                vis_sh = max(st["g"], st["mast_alpha"] * 0.35)
                if vis_sh <= 0.02:
                    continue
                ga = float(st.get("ground_aspect", 0.24))
                s_rx = max(16.0, st["scale_px"] * (0.16 + 0.25 * vis_sh))
                s_ry = max(4.0, s_rx * ga * 0.96)
                scx = st["anchor_px"] - ux0
                scy = st["anchor_py"] + max(1.0, s_ry * 0.14) - uy0
                sx0 = max(0, int(math.floor(scx - s_rx)))
                sx1 = min(rw_f, int(math.ceil(scx + s_rx)) + 1)
                sy0 = max(0, int(math.floor(scy - s_ry)))
                sy1 = min(rh_f, int(math.ceil(scy + s_ry)) + 1)
                if sx1 <= sx0 or sy1 <= sy0:
                    continue
                xs = (np.arange(sx0, sx1, dtype=np.float32) - scx) / max(s_rx, 1.0)
                ys = (np.arange(sy0, sy1, dtype=np.float32) - scy) / max(s_ry, 1.0)
                r2 = xs[None, :] ** 2 + ys[:, None] ** 2
                falloff = np.maximum(0.0, 1.0 - r2)
                umbra = np.power(falloff, 2.2) * 0.42
                penumbra = np.power(falloff, 1.05) * 0.18
                sh_a = (np.clip((umbra + penumbra) * vis_sh, 0.0, 0.62) * 255.0).astype(np.uint16)
                dst_a = premul_a[sy0:sy1, sx0:sx1]
                inv_da = (255 - dst_a).astype(np.uint16)
                add_sh = ((sh_a * inv_da + 127) // 255).astype(np.uint8)
                premul_a[sy0:sy1, sx0:sx1] = cv2.add(dst_a, add_sh)

            # Blit crisp PIL HUD telemetry numbers directly into premul_rgb / premul_a (tiny patches)
            if label_roi is not None:
                rh, rw = premul_a.shape[:2]
                for st in states:
                    for lx, ly, text, alpha in st["hud_labels"]:
                        if alpha <= 0.02 or not text:
                            continue
                        t_rgb, t_a = self._get_hud_label_patch(text)
                        ph, pw = t_rgb.shape[:2]
                        x0 = int(round(lx)) - ux0
                        y0 = int(round(ly)) - uy0
                        sx0 = max(0, -x0)
                        sy0 = max(0, -y0)
                        dx0 = max(0, x0)
                        dy0 = max(0, y0)
                        dx1 = min(rw, x0 + pw)
                        dy1 = min(rh, y0 + ph)
                        if dx1 <= dx0 or dy1 <= dy0:
                            continue
                        sx1 = sx0 + (dx1 - dx0)
                        sy1 = sy0 + (dy1 - dy0)
                        sa = t_a[sy0:sy1, sx0:sx1] * float(_clamp(alpha, 0.0, 1.0))
                        inv = 1.0 - sa
                        dst_rgb_f = premul_rgb[dy0:dy1, dx0:dx1].astype(np.float32) * (1.0 / 255.0)
                        dst_a_f = premul_a[dy0:dy1, dx0:dx1].astype(np.float32)[..., None] * (1.0 / 255.0)
                        out_rgb_f = np.clip(t_rgb[sy0:sy1, sx0:sx1] * sa + dst_rgb_f * inv, 0.0, 1.0)
                        out_a_f = np.clip(sa + dst_a_f * inv, 0.0, 1.0)
                        premul_rgb[dy0:dy1, dx0:dx1] = (out_rgb_f * 255.0 + 0.5).astype(np.uint8)
                        premul_a[dy0:dy1, dx0:dx1] = (out_a_f[:, :, 0] * 255.0 + 0.5).astype(np.uint8)

            # Fast sparse un-premultiply: opaque pixels (a==255) & empty pixels (a==0) need ZERO math!
            semi = (premul_a > 0) & (premul_a < 255)
            if np.any(semi):
                q8 = self._unpremul_q8[premul_a[semi]][:, None]
                px_s = premul_rgb[semi].astype(np.uint32)
                premul_rgb[semi] = np.minimum(255, (px_s * q8 + 128) >> 8).astype(np.uint8)

            ov_slice = overlay_rgba[uy0:uy1, ux0:ux1]
            ov_slice[:, :, :3] = premul_rgb
            ov_slice[:, :, 3] = premul_a

        # 4. Fast SIMD `tree_mask_luma` computed ONLY inside tree dirty ROI!
        tree_mask_luma = np.zeros((self.height, self.width), dtype=np.float32)
        mask_roi = _clip_roi(_union_roi(tree_roi, tglow_roi), self.width, self.height)
        if mask_roi is not None:
            mx0, my0, mx1, my1 = mask_roi
            t_slice = tree_premul_u8[my0:my1, mx0:mx1]
            tg_u8 = cv2.convertScaleAbs(tree_glow_rgb[my0:my1, mx0:mx1], alpha=255.0)
            t_rgb_u8 = cv2.add(t_slice[:, :, :3], tg_u8)
            luma_u8 = cv2.cvtColor(t_rgb_u8, cv2.COLOR_RGB2GRAY)
            alpha_floor = (t_slice[:, :, 3] >> 2)
            cv2.max(luma_u8, alpha_floor, dst=luma_u8)
            tree_mask_luma[my0:my1, mx0:mx1] = luma_u8.astype(np.float32) * (1.0 / 255.0)

        # 5. Finalize wet-ground mirrored reflection + radial ground bounce pools
        reflection_rgba, reflection_luma = self._finalize_reflection_buffer(
            refl_half_u8, states, beat_pulse, refl_roi=refl_roi
        )

        return {
            "overlay_rgba": overlay_rgba,
            "reflection_rgba": reflection_rgba,
            "tree_mask_luma": tree_mask_luma,
            "reflection_luma": reflection_luma,
            "star_screen_points": star_screen_points,
        }

    # -----------------------------------------------------------------------
    # Resource Cleanup
    # -----------------------------------------------------------------------

    def close(self) -> None:
        """Release all ModernGL resources cleanly (safe to call multiple times)."""
        for attr in (
            "_cube_vao",
            "_line_vao",
            "_cube_vbo",
            "_cube_ibo",
            "_inst_vbo",
            "_line_vbo",
            "_cube_prog",
            "_line_prog",
            "_fbo",
            "_color_tex",
            "_depth_rbo",
            "_refl_fbo",
            "_refl_tex",
            "_refl_depth_rbo",
            "ctx",
        ):
            obj = getattr(self, attr, None)
            if obj is not None:
                try:
                    obj.release()
                except Exception:
                    pass
                setattr(self, attr, None)
        self._inst_vbo_cap = 0
        self._line_vbo_cap = 0

    def __enter__(self) -> "VoxelSceneRenderer":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
