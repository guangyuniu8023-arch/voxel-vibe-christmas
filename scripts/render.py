#!/usr/bin/env python3
"""Main CLI and rendering orchestrator for voxel-vibe-christmas.

Replicates Douyin video 7722839311258832137 ("万物皆可 Vibe｜圣诞氛围拉满")
100% locally offline: 3D instanced voxel Christmas/sakura/bonsai trees with
rib-cage skeletons, golden 3D HUD boxes, wet-ground reflections, beat-synced
montage (cold-open, neon strips, parabolic & cross-cut shooting stars,
half-beat flashback strobe), and Matrix green ASCII code-rain dissolve outro.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent
ASSETS_DIR = SKILL_DIR / "assets"

if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from audio_engine import (
    detect_beats,
    load_reference_beats,
    prepare_soundtrack,
)
from config_schema import (
    AnchorSpec,
    RenderConfig,
    SceneSpec,
    build_render_config,
    resolve_canvas_size,
)
from depth_occlusion import get_depth_engine
from gpu_renderer import VoxelSceneRenderer
from matrix_outro import MatrixOutroRenderer
from media_io import (
    VideoWriter,
    apply_night_grade,
    composite_scene_frame,
    compute_content_box,
    estimate_camera_motion,
    extract_video_frames,
    find_ffmpeg,
    load_image_rgb,
    mux_audio,
    probe_media,
    synthesize_photo_clip,
)
from voxel_archetypes import SUPPORTED_ARCHETYPES, VoxelModel, build_archetype


def log(msg: str) -> None:
    """Emit progress and diagnostic logs strictly to stderr."""
    sys.stderr.write(f"[voxel-vibe-christmas] {msg}\n")
    sys.stderr.flush()


def _clamp(val: float, lo: float, hi: float) -> float:
    return lo if val < lo else (hi if val > hi else val)


def _find_mono_font() -> Optional[str]:
    candidates = [
        ASSETS_DIR / "fonts" / "JetBrainsMono-Bold.ttf",
        ASSETS_DIR / "fonts" / "SpaceGrotesk-Bold.ttf",
        Path(r"C:\Windows\Fonts\consolab.ttf"),
        Path(r"C:\Windows\Fonts\consola.ttf"),
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"),
        Path("/System/Library/Fonts/Menlo.ttc"),
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _compute_beat_state(
    t: float, beats: list[float], bpm: float
) -> tuple[float, float]:
    """Return (beat_phase in [0, 1], beat_pulse in [0, 1]) for timestamp t."""
    period = 60.0 / max(float(bpm or 147.7), 40.0)
    if not beats:
        phase = (t % period) / period
        pulse = math.exp(-phase * 5.2)
        return phase, pulse

    # Binary search for enclosing beat interval
    lo, hi = 0, len(beats) - 1
    if t < beats[0]:
        dt = (t - beats[0]) % period
        phase = dt / period
    elif t >= beats[hi]:
        dt = (t - beats[hi]) % period
        phase = dt / period
    else:
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            if beats[mid] <= t:
                lo = mid
            else:
                hi = mid
        b0, b1 = beats[lo], beats[hi]
        span = max(b1 - b0, 1e-4)
        phase = _clamp((t - b0) / span, 0.0, 1.0)

    pulse = math.exp(-phase * 5.2)
    return phase, pulse


def _comet_color_for_archetype(archetype: str) -> tuple[float, float, float]:
    if archetype == "pink_sakura":
        return (1.0, 0.72, 0.90)
    if archetype == "cyan_bonsai":
        return (0.42, 0.96, 1.0)
    if archetype == "red_ribbon_tree":
        return (1.0, 0.78, 0.42)
    return (1.0, 0.88, 0.50)


def _normalize_comet_point(
    pt: tuple[float, float], width: int, height: int
) -> tuple[float, float]:
    """Ensure a 2D point is in normalized [0..1] (with small off-edge allowance)."""
    x, y = float(pt[0]), float(pt[1])
    if abs(x) > 2.5 or abs(y) > 2.5:
        return (x / max(width, 1), y / max(height, 1))
    return (x, y)


def _build_active_comets(
    scene: SceneSpec,
    scene_time: float,
    scene_dur: float,
    width: int,
    height: int,
    hero_star_norm: Optional[tuple[float, float]] = None,
) -> list[dict[str, Any]]:
    """Build active parabolic/shooting-star comet descriptors for this frame."""
    comets: list[dict[str, Any]] = []

    # 1. Intra-scene comets igniting secondary anchors (e.g. Scene 3 sakura -> sakura)
    for anc in scene.anchors:
        if anc.comet_from is None:
            continue
        comet_dur = 0.58
        t_end = anc.spawn_t + 0.06
        t_start = max(0.05, anc.spawn_t - comet_dur)
        if t_start <= scene_time <= t_end:
            prog = _clamp((scene_time - t_start) / max(t_end - t_start, 1e-4), 0.0, 1.0)
            p0 = _normalize_comet_point(anc.comet_from, width, height)
            p1 = (float(anc.x), max(0.10, float(anc.y) - 0.16 * float(anc.scale)))
            comets.append(
                {
                    "p0": p0,
                    "p1": p1,
                    "arc_h": 0.18,
                    "progress": prog,
                    "color": _comet_color_for_archetype(anc.archetype),
                }
            )

    # 2. Outgoing cross-cut shooting star (e.g. Scene 4 star -> upper-right edge)
    if scene.outgoing_comet:
        out_cfg = scene.outgoing_comet
        out_dur = float(out_cfg.get("duration", 0.40))
        out_off = float(out_cfg.get("start_offset_from_end", out_dur))
        out_start = max(0.0, scene_dur - out_off)
        if out_start <= scene_time <= out_start + out_dur + 0.04:
            prog = _clamp((scene_time - out_start) / max(out_dur, 1e-4), 0.0, 1.0)
            if hero_star_norm is not None:
                p0 = hero_star_norm
            elif "p0" in out_cfg and out_cfg["p0"] is not None:
                p0 = _normalize_comet_point(tuple(out_cfg["p0"]), width, height)
            elif scene.anchors:
                h0 = scene.anchors[0]
                p0 = (float(h0.x), max(0.08, float(h0.y) - 0.52 * float(h0.scale)))
            else:
                p0 = (0.42, 0.28)
            p1_raw = out_cfg.get("p1", (1.06, 0.12))
            p1 = _normalize_comet_point(tuple(p1_raw), width, height)
            arc_h = float(out_cfg.get("arc_h", 0.10))
            col = tuple(out_cfg.get("color", (1.0, 0.88, 0.48)))
            comets.append(
                {
                    "p0": p0,
                    "p1": p1,
                    "arc_h": arc_h,
                    "progress": prog,
                    "color": col,
                }
            )

    # 3. Incoming cross-cut shooting star (e.g. Scene 5 upper-left -> hero tree, or single intro)
    if scene.incoming_comet:
        in_cfg = scene.incoming_comet
        in_dur = float(in_cfg.get("duration", 0.44))
        in_start = float(in_cfg.get("start_local", in_cfg.get("start_t", 0.0)))
        if in_start <= scene_time <= in_start + in_dur:
            prog = _clamp((scene_time - in_start) / max(in_dur, 1e-4), 0.0, 1.0)
            p0_raw = in_cfg.get("p0", (-0.06, 0.14))
            p0 = _normalize_comet_point(tuple(p0_raw), width, height)
            if "p1" in in_cfg and in_cfg["p1"] is not None:
                p1 = _normalize_comet_point(tuple(in_cfg["p1"]), width, height)
            elif scene.anchors:
                h0 = scene.anchors[0]
                p1 = (float(h0.x), max(0.14, float(h0.y) - 0.30 * float(h0.scale)))
            else:
                p1 = (0.58, 0.48)
            arc_h = float(in_cfg.get("arc_h", 0.08))
            col = tuple(in_cfg.get("color", (1.0, 0.86, 0.46)))
            comets.append(
                {
                    "p0": p0,
                    "p1": p1,
                    "arc_h": arc_h,
                    "progress": prog,
                    "color": col,
                }
            )

    return comets


def _fallback_star_point(
    scene: SceneSpec, width: int, height: int
) -> list[tuple[float, float, float]]:
    """Fallback hero crown point in pixels if star_screen_points is empty."""
    if scene.anchors:
        h0 = scene.anchors[0]
        px = float(h0.x) * width
        py = max(0.08, float(h0.y) - 0.85 * float(h0.scale)) * height
        rad = max(14.0, 0.035 * float(h0.scale) * height)
        return [(px, py, rad)]
    return [(0.5 * width, 0.25 * height, max(16.0, 0.022 * height))]


def _plan_qa_keyframes(config: RenderConfig) -> list[tuple[int, str]]:
    """Select 9 representative (frame_index, label) checkpoints for the 3x3 QA sheet."""
    fps = config.fps
    total_frames = max(1, int(round(config.duration * fps)))
    outro_start = (
        max(0.0, config.duration - config.matrix_outro_dur)
        if config.matrix_outro and config.matrix_outro_dur > 0.05
        else config.duration
    )

    def fidx(t_sec: float) -> int:
        return int(_clamp(round(t_sec * fps), 0, total_frames - 1))

    targets: list[tuple[float, str]] = []
    if config.mode == "montage" and len(config.scenes) >= 5:
        s0, s1, s2, s3, s4 = config.scenes[:5]
        if config.cold_open and s0.start_t > 0.08:
            targets.append((min(0.04, s0.start_t * 0.25), "COLD OPEN"))
        else:
            targets.append((s0.start_t + 0.35, "S1 INTRO"))
        s0_dur = max(0.5, s0.end_t - s0.start_t)
        s1_dur = max(0.5, s1.end_t - s1.start_t)
        s2_dur = max(0.5, s2.end_t - s2.start_t)
        s3_dur = max(0.5, s3.end_t - s3.start_t)
        s4_live_end = min(max(s4.end_t, outro_start), outro_start)
        s4_dur = max(0.5, s4_live_end - s4.start_t)

        targets.append((s0.start_t + min(1.05, 0.36 * s0_dur), "S1 RIBS+HUD"))
        targets.append((s0.end_t - min(0.28, 0.12 * s0_dur), "S1 PLAZA BLOOM"))
        targets.append((s1.start_t + 0.65 * s1_dur, "S2 CYAN BONSAI"))
        targets.append((s2.start_t + 0.72 * s2_dur, "S3 PINK SAKURA"))
        targets.append((s3.start_t + 0.46 * s3_dur, "S4 CHAMPAGNE"))
        if config.flashback and config.flashback_clips:
            fb0 = config.flashback_clips[0]
            targets.append((fb0[0] + 0.5 * (fb0[1] - fb0[0]), "FLASHBACK"))
        else:
            targets.append((s3.end_t - min(0.18, 0.08 * s3_dur), "S4 COMET CUT"))
        targets.append((s4.start_t + 0.62 * s4_dur, "S5 FINALE"))
        if config.matrix_outro and config.matrix_outro_dur > 0.05:
            targets.append(
                (outro_start + 0.46 * config.matrix_outro_dur, "MATRIX OUTRO")
            )
        else:
            targets.append((config.duration - 0.18, "FINAL FRAME"))
    elif config.mode == "montage" and len(config.scenes) > 1:
        # General multi-scene montage with != 5 scenes
        n_sc = len(config.scenes)
        for slot in range(9):
            frac = (slot + 0.5) / 9.0
            t_slot = frac * config.duration
            if config.matrix_outro and t_slot >= outro_start:
                label = "MATRIX OUTRO"
            else:
                sc_label = f"SCENE {min(n_sc, int(frac * n_sc) + 1)}"
                label = sc_label
            targets.append((t_slot, label))
    else:
        # Single-scene showreel: lock 9 QA slots to exact reference choreography milestones
        live_dur = max(0.8, outro_start)
        h0 = config.scenes[0].anchors[0] if (config.scenes and config.scenes[0].anchors) else None
        has_matrix = bool(config.matrix_outro and config.matrix_outro_dur > 0.05)

        if not has_matrix:
            if h0 is not None:
                st = float(h0.spawn_t)
                gd = max(0.25, float(h0.grow_dur))
                t01 = _clamp(st + 0.06 * gd, 0.03, live_dur * 0.20)
                t02 = _clamp(st + 0.16 * gd, t01 + 0.03, live_dur * 0.32)
                t03 = _clamp(st + 0.28 * gd, t02 + 0.03, live_dur * 0.44)
                t04 = _clamp(st + 0.42 * gd, t03 + 0.03, live_dur * 0.56)
                t05 = _clamp(st + 0.56 * gd, t04 + 0.03, live_dur * 0.68)
                t06 = _clamp(st + 0.72 * gd, t05 + 0.03, live_dur * 0.78)
                t07 = _clamp(st + 0.92 * gd, t06 + 0.03, live_dur * 0.86)
                t08 = _clamp(st + 1.28 * gd, t07 + 0.03, live_dur * 0.93)
                t09 = _clamp(
                    min(config.duration - 0.35, st + 1.85 * gd),
                    t08 + 0.04,
                    max(t08 + 0.04, config.duration - 0.05),
                )
            else:
                t01, t02, t03, t04, t05, t06, t07, t08, t09 = [
                    f * config.duration
                    for f in (0.06, 0.12, 0.19, 0.27, 0.36, 0.46, 0.58, 0.72, 0.90)
                ]
            targets = [
                (t01, "GROUND SEED"),
                (t02, "MAST RISE"),
                (t03, "RIBS POP-OUT"),
                (t04, "RIBS BOUNCE"),
                (t05, "GOLD VOXEL"),
                (t06, "GIFTS SQUASH"),
                (t07, "FAIRY WRAP"),
                (t08, "STAR POP"),
                (t09, "FULL HERO"),
            ]
        else:
            if h0 is not None:
                st = float(h0.spawn_t)
                gd = max(0.25, float(h0.grow_dur))
                t_seed = _clamp(st + 0.06 * gd, 0.03, live_dur * 0.25)
                t_ribs = _clamp(st + 0.28 * gd, t_seed + 0.04, live_dur * 0.48)
                t_gold = _clamp(st + 0.48 * gd, t_ribs + 0.04, live_dur * 0.62)
                t_color = _clamp(st + 0.72 * gd, t_gold + 0.04, live_dur * 0.75)
                t_fairy = _clamp(st + 0.92 * gd, t_color + 0.04, live_dur * 0.84)
                t_star = _clamp(st + 1.28 * gd, t_fairy + 0.04, live_dur * 0.93)
                t_glow = _clamp(max(t_star + 0.06, live_dur * 0.92), t_star + 0.03, live_dur - 0.03)
            else:
                t_seed = 0.07 * live_dur
                t_ribs = 0.16 * live_dur
                t_gold = 0.26 * live_dur
                t_color = 0.36 * live_dur
                t_fairy = 0.46 * live_dur
                t_star = 0.58 * live_dur
                t_glow = 0.88 * live_dur
            targets = [
                (t_seed, "GROUND SEED"),
                (t_ribs, "MAST+RIBS"),
                (t_gold, "GOLD VOXEL"),
                (t_color, "COLOR BLOOM"),
                (t_fairy, "FAIRY WRAP"),
                (t_star, "STAR POP"),
                (t_glow, "FULL GLOW"),
                (outro_start + 0.36 * config.matrix_outro_dur, "MATRIX SWEEP"),
                (outro_start + 0.90 * config.matrix_outro_dur, "LONE STAR"),
            ]

    # Deduplicate frame indices while preserving all 9 slots
    used: set[int] = set()
    planned: list[tuple[int, str]] = []
    for t_sec, lbl in targets[:9]:
        idx = fidx(t_sec)
        while idx in used and idx + 1 < total_frames:
            idx += 1
        while idx in used and idx - 1 >= 0:
            idx -= 1
        used.add(idx)
        planned.append((idx, lbl))
    planned.sort(key=lambda item: item[0])
    return planned


def _save_qa_contact_sheet(
    captured: list[tuple[int, str, np.ndarray]],
    fps: int,
    out_path: Path,
    font_path: Optional[str],
) -> None:
    """Render a crisp 3x3 labeled QA contact sheet and save via PIL."""
    if not captured:
        return
    # Pad to 9 frames if fewer captured
    while len(captured) < 9:
        captured.append(captured[-1])

    src_h, src_w = captured[0][2].shape[:2]
    portrait = src_h > src_w
    tile_w = 360 if portrait else 640
    tile_h = max(120, int(round(tile_w * (src_h / max(src_w, 1)))))
    pad = 4
    grid_w = tile_w * 3 + pad * 4
    grid_h = tile_h * 3 + pad * 4

    canvas = Image.new("RGB", (grid_w, grid_h), (12, 14, 18))
    font_size = 16 if portrait else 20
    try:
        font = (
            ImageFont.truetype(font_path, font_size)
            if font_path
            else ImageFont.load_default()
        )
    except Exception:
        font = ImageFont.load_default()

    for i, (fi, label, frame_rgb) in enumerate(captured[:9]):
        row, col = divmod(i, 3)
        x0 = pad + col * (tile_w + pad)
        y0 = pad + row * (tile_h + pad)
        tile_img = Image.fromarray(frame_rgb).resize(
            (tile_w, tile_h), Image.Resampling.LANCZOS
        )
        # Overlay subtle dark translucent header pill on the tile
        tile_rgba = tile_img.convert("RGBA")
        draw = ImageDraw.Draw(tile_rgba)
        t_sec = fi / max(fps, 1)
        text = f"#{i + 1:02d}  {t_sec:05.2f}s  {label}"
        bbox = draw.textbbox((0, 0), text, font=font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        bar_h = th + 14
        bar_w = min(tile_w, tw + 22)
        draw.rectangle([(0, 0), (bar_w, bar_h)], fill=(8, 12, 18, 195))
        draw.rectangle([(0, bar_h - 2), (bar_w, bar_h)], fill=(235, 196, 84, 220))
        draw.text((10, 6), text, font=font, fill=(245, 248, 255, 255))
        canvas.paste(tile_rgba.convert("RGB"), (x0, y0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path), format="JPEG", quality=93, subsampling=0)


def _load_scene_media(
    scene: SceneSpec,
    width: int,
    height: int,
    fps: int,
    total_duration: float,
    ffmpeg: str,
    seed: int,
) -> tuple[list[np.ndarray], list[tuple[float, float, float]]]:
    """Load/synthesize frames and camera tracking offsets for one scene."""
    # Ensure final scene covers through the end of the timeline (including outro)
    eff_end = max(scene.end_t, total_duration) if scene.role == "finale" or scene.role == "single" else scene.end_t
    dur = max(0.5, eff_end - scene.start_t)
    # Add small buffer frames so rounding at scene boundaries never runs short
    num_frames = max(2, int(math.ceil(dur * fps)) + 4)

    if scene.is_video:
        frames = extract_video_frames(
            scene.source_path,
            ffmpeg=ffmpeg,
            target_w=width,
            target_h=height,
            fps=fps,
            num_frames=num_frames,
            start_sec=0.0,
        )
        anchor_xy = (
            (float(scene.anchors[0].x), float(scene.anchors[0].y))
            if scene.anchors
            else None
        )
        cam_offsets = estimate_camera_motion(frames, anchor_xy=anchor_xy)
    else:
        img_rgb = load_image_rgb(scene.source_path, width, height)
        # Pre-grade still photos ONCE before camera-drift warping (saves ~100ms/frame on CPU)
        img_graded = apply_night_grade(img_rgb, strength=scene.grade_strength)
        frames, cam_offsets = synthesize_photo_clip(
            img_graded,
            num_frames=num_frames,
            fps=fps,
            tilt_up_intro=bool(scene.tilt_up_intro),
            seed=seed + scene.index * 131,
        )

    # Guarantee aligned lengths
    if len(cam_offsets) < len(frames):
        last_off = cam_offsets[-1] if cam_offsets else (0.0, 0.0, 1.0)
        cam_offsets.extend([last_off] * (len(frames) - len(cam_offsets)))
    return frames, cam_offsets


def _select_cold_open_scenes(scenes: list[SceneSpec]) -> list[SceneSpec]:
    """Select 3 teaser scenes for cold-open: Sakura -> Cyan Bonsai -> Facade."""
    by_role = {s.role: s for s in scenes}
    n = len(scenes)
    s_sakura = by_role.get("sakura", scenes[min(2, n - 1)])
    s_bonsai = by_role.get("bonsai", scenes[min(1, n - 1)])
    s_facade = by_role.get("facade", scenes[min(3, n - 1)])
    return [s_sakura, s_bonsai, s_facade]


def _get_or_build_models(
    scene: SceneSpec,
    cache: dict[tuple[str, int, int], VoxelModel],
) -> list[VoxelModel]:
    models: list[VoxelModel] = []
    for anc in scene.anchors:
        arch = anc.archetype if anc.archetype in SUPPORTED_ARCHETYPES else "christmas_pine"
        key = (arch, int(anc.seed), int(anc.gifts))
        if key not in cache:
            cache[key] = build_archetype(arch, seed=int(anc.seed), gifts=int(anc.gifts))
        models.append(cache[key])
    return models


def _parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="voxel-vibe-christmas",
        description=(
            "Offline 3D voxel Christmas/sakura/bonsai AR growth, beat-synced montage, "
            "and Matrix green ASCII code-rain dissolve video renderer."
        ),
    )
    parser.add_argument(
        "--input",
        "-i",
        action="append",
        default=[],
        help="Input photo or video path (repeatable).",
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        default=[],
        help="One or more input photo/video paths (1-5+).",
    )
    parser.add_argument(
        "--config-file",
        "--config",
        dest="config_file",
        default=None,
        help="Path to JSON configuration file.",
    )
    parser.add_argument(
        "--config-json",
        dest="config_json",
        default=None,
        help="Inline JSON configuration string.",
    )
    parser.add_argument(
        "--out",
        "-o",
        default=None,
        help="Output directory (writes output.mp4 + qa_keyframes.jpg) or direct .mp4 path.",
    )
    parser.add_argument(
        "--mode",
        choices=("auto", "montage", "single"),
        default=None,
        help="Timeline mode (default: auto; 1 input -> 11s single, 2+ -> 21s montage).",
    )
    parser.add_argument(
        "--aspect",
        choices=("auto", "16:9", "9:16", "1.89:1", "3:4", "1:1", "original"),
        default=None,
        help="Output canvas aspect ratio (default: auto).",
    )
    parser.add_argument(
        "--max-size",
        type=int,
        default=None,
        help="Maximum long-edge dimension when --aspect original (default: 1920).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=None,
        help="Output frame rate (default: 30; supports 25, 30, 60).",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=None,
        help="Optional explicit duration override in seconds.",
    )
    parser.add_argument(
        "--preset",
        choices=("festive_full", "christmas_pure", "sakura_night", "cyber_bonsai"),
        default=None,
        help="Visual theme preset (default: festive_full).",
    )
    parser.add_argument(
        "--archetype",
        choices=SUPPORTED_ARCHETYPES,
        default=None,
        help="Hero tree archetype override for single mode.",
    )
    parser.add_argument(
        "--scale",
        type=float,
        default=None,
        help="Optional tree height scale override/multiplier (default: natural planar perspective 0.24-0.45).",
    )
    parser.add_argument(
        "--audio",
        choices=("reference", "bgm", "sfx", "original", "mix", "mute"),
        default=None,
        help="Audio strategy (default: reference; --bgm auto-selects bgm unless mix).",
    )
    parser.add_argument(
        "--bgm",
        "--soundtrack",
        dest="bgm",
        default=None,
        help="Custom external audio path (auto-detects BPM and snaps cuts).",
    )
    parser.add_argument(
        "--bgm-volume",
        type=float,
        default=None,
        help="Background music volume multiplier (default: 1.0).",
    )
    parser.add_argument(
        "--sfx-volume",
        type=float,
        default=None,
        help="Procedural SFX volume multiplier (default: 0.45).",
    )
    parser.add_argument(
        "--grade",
        type=float,
        default=None,
        help="Optional night cinematic color grade strength in [0.0, 1.0] (default: 0.0 = untouched original media).",
    )
    parser.add_argument(
        "--crf",
        type=int,
        default=None,
        help="H.264 CRF quality parameter (default: 18).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed for reproducible spot/tree selection (default: fresh random each run).",
    )
    parser.add_argument(
        "--multi-tree",
        action="store_true",
        help="Enable flanking secondary trees per scene (default: single clean hero tree per scene).",
    )
    parser.add_argument(
        "--cold-open",
        action="store_true",
        help="Enable optional 0.28s 3-flash cold-open teaser in multi-input mode (default: off).",
    )
    parser.add_argument(
        "--no-cold-open",
        action="store_true",
        help="Disable 0.28s 3-flash cold-open teaser (default behavior; kept for compatibility).",
    )
    parser.add_argument(
        "--flashback",
        action="store_true",
        help="Enable optional half-beat flashback strobe in multi-input mode (default: off).",
    )
    parser.add_argument(
        "--no-flashback",
        action="store_true",
        help="Disable half-beat flashback strobe (default behavior; kept for compatibility).",
    )
    parser.add_argument(
        "--matrix-outro",
        action="store_true",
        help="Enable 1.8s Matrix green ASCII code-rain dissolve outro (default: enabled).",
    )
    parser.add_argument(
        "--no-matrix-outro",
        action="store_true",
        help="Disable 1.8s Matrix green ASCII code-rain dissolve outro.",
    )
    parser.add_argument(
        "--no-gpu",
        action="store_true",
        help="Disable ModernGL GPU renderer and force pure-NumPy software fallback.",
    )
    parser.add_argument(
        "--no-occlusion",
        action="store_true",
        help="Disable 3D depth/human foreground Z-occlusion compositing (default: enabled).",
    )
    parser.add_argument(
        "--no-qa",
        action="store_true",
        help="Skip generating the 3x3 qa_keyframes.jpg contact sheet.",
    )
    return parser.parse_args(argv)


def _merge_raw_config(args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
    """Merge --config-file, --config-json, and explicit CLI overrides."""
    raw: dict[str, Any] = {}
    if args.config_file:
        cfg_path = Path(args.config_file)
        if not cfg_path.is_file():
            raise FileNotFoundError(f"Config file not found: {cfg_path}")
        raw.update(json.loads(cfg_path.read_text(encoding="utf-8-sig")))
    if args.config_json:
        raw.update(json.loads(args.config_json))

    # Merge inputs from CLI (--input / --inputs) or JSON
    cli_inputs: list[str] = []
    if args.input:
        cli_inputs.extend(args.input)
    if args.inputs:
        cli_inputs.extend(args.inputs)
    if cli_inputs:
        raw["inputs"] = cli_inputs
    else:
        if "inputs" not in raw:
            if "input" in raw:
                val = raw["input"]
                raw["inputs"] = [val] if isinstance(val, str) else list(val)
            elif "source" in raw:
                raw["inputs"] = [raw["source"]]
            elif "scenes" in raw and isinstance(raw["scenes"], list):
                inferred = [
                    sc.get("source_path") or sc.get("source")
                    for sc in raw["scenes"]
                    if isinstance(sc, dict) and (sc.get("source_path") or sc.get("source"))
                ]
                if inferred:
                    raw["inputs"] = inferred

    if not raw.get("inputs"):
        raise ValueError("No input files provided. Pass --input / --inputs or JSON 'inputs'.")

    # Validate inputs exist
    resolved_inputs: list[str] = []
    for inp in raw["inputs"]:
        p = Path(str(inp))
        if not p.is_file():
            raise FileNotFoundError(f"Input media not found: {p}")
        resolved_inputs.append(str(p.resolve()))
    raw["inputs"] = resolved_inputs

    # Output path
    out_val = args.out or raw.get("out") or raw.get("out_mp4")
    if not out_val:
        raise ValueError("Output destination required. Pass --out <dir_or_mp4>.")
    out_path = Path(str(out_val))
    no_qa = bool(args.no_qa or raw.get("no_qa", False))
    if out_path.suffix.lower() == ".mp4":
        out_mp4 = out_path.resolve()
        qa_path = None if no_qa else (out_mp4.parent / "qa_keyframes.jpg")
    else:
        out_dir = out_path.resolve()
        out_mp4 = out_dir / "output.mp4"
        qa_path = None if no_qa else (out_dir / "qa_keyframes.jpg")
    raw["out_mp4"] = str(out_mp4)
    raw["qa_path"] = str(qa_path) if qa_path is not None else None

    # Explicit CLI overrides
    if args.mode is not None:
        raw["mode"] = args.mode
    raw.setdefault("mode", "auto")

    if args.aspect is not None:
        raw["aspect"] = args.aspect
    raw.setdefault("aspect", "auto")

    if args.max_size is not None:
        raw["max_size"] = int(args.max_size)
    raw.setdefault("max_size", 1920)

    if args.fps is not None:
        raw["fps"] = int(args.fps)
    raw.setdefault("fps", 30)

    if args.duration is not None:
        raw["duration"] = float(args.duration)

    if args.preset is not None:
        raw["preset"] = args.preset
    raw.setdefault("preset", "festive_full")

    if args.archetype is not None:
        raw["archetype"] = args.archetype

    if args.scale is not None:
        raw["scale"] = float(args.scale)

    if args.bgm is not None:
        bgm_p = Path(args.bgm)
        if not bgm_p.is_file():
            raise FileNotFoundError(f"Custom BGM file not found: {bgm_p}")
        raw["bgm_path"] = str(bgm_p.resolve())
    elif raw.get("bgm_path"):
        bgm_p = Path(str(raw["bgm_path"]))
        if not bgm_p.is_file():
            raise FileNotFoundError(f"Custom BGM file not found: {bgm_p}")
        raw["bgm_path"] = str(bgm_p.resolve())

    # Audio mode resolution: --bgm automatically selects "bgm" unless "mix" requested
    explicit_audio = args.audio or raw.get("audio_mode") or raw.get("audio")
    if raw.get("bgm_path"):
        if explicit_audio == "mix":
            raw["audio_mode"] = "mix"
        elif explicit_audio in (None, "reference", "bgm"):
            raw["audio_mode"] = "bgm"
        else:
            raw["audio_mode"] = explicit_audio
    else:
        raw["audio_mode"] = explicit_audio or "reference"

    if args.bgm_volume is not None:
        raw["bgm_volume"] = float(args.bgm_volume)
    raw.setdefault("bgm_volume", 1.0)

    if args.sfx_volume is not None:
        raw["sfx_volume"] = float(args.sfx_volume)
    raw.setdefault("sfx_volume", 0.45)

    if args.grade is not None:
        raw["grade_strength"] = float(_clamp(args.grade, 0.0, 1.0))
    elif "grade" in raw and "grade_strength" not in raw:
        raw["grade_strength"] = float(_clamp(float(raw["grade"]), 0.0, 1.0))
    raw.setdefault("grade_strength", 0.0)

    if args.crf is not None:
        raw["crf"] = int(args.crf)
    raw.setdefault("crf", 18)

    if args.seed is not None:
        raw["seed"] = int(args.seed)
    elif raw.get("seed") is not None:
        raw["seed"] = int(raw["seed"])
    else:
        raw["seed"] = None

    if args.multi_tree:
        raw["multi_tree"] = True
    raw.setdefault("multi_tree", False)

    if args.cold_open:
        raw["cold_open"] = True
    elif args.no_cold_open:
        raw["cold_open"] = False
    raw.setdefault("cold_open", False)
    if args.flashback:
        raw["flashback"] = True
    elif args.no_flashback:
        raw["flashback"] = False
    raw.setdefault("flashback", False)
    if args.matrix_outro:
        raw["matrix_outro"] = True
    elif args.no_matrix_outro:
        raw["matrix_outro"] = False
    raw.setdefault("matrix_outro", True)

    if args.no_occlusion:
        raw["occlusion"] = False
    raw.setdefault("occlusion", True)

    prefer_gpu = (not args.no_gpu) and bool(raw.get("prefer_gpu", True))
    return raw, prefer_gpu


def _ensure_star_ignition_fits(config: RenderConfig) -> None:
    """Scale anchor spawn_t/grow_dur on short --duration runs so climax star ignites before cut/outro."""
    outro_start = (
        max(0.0, config.duration - config.matrix_outro_dur)
        if config.matrix_outro and config.matrix_outro_dur > 0.05
        else config.duration
    )
    for sc in config.scenes:
        is_last = sc.index == len(config.scenes) - 1
        live_end = min(sc.end_t, outro_start) if is_last else sc.end_t
        live_span = max(0.6, live_end - sc.start_t)
        budget = live_span * 0.88
        for anc in sc.anchors:
            # Stage 4 crown-star elastic pop triggers at u >= 1.25 -> reserve 1.32 * grow_dur
            needed = float(anc.spawn_t) + 1.32 * float(anc.grow_dur)
            if needed > budget and needed > 1e-4:
                scale = budget / needed
                anc.spawn_t = round(max(0.05, float(anc.spawn_t) * scale), 3)
                anc.grow_dur = round(max(0.30, float(anc.grow_dur) * scale), 3)


def _detect_renderer_backend(renderer: VoxelSceneRenderer) -> str:
    for attr in ("backend", "backend_name"):
        val = getattr(renderer, attr, None)
        if isinstance(val, str) and val:
            return val
    if getattr(renderer, "use_gpu", None) is True or getattr(renderer, "ctx", None) is not None:
        return "moderngl"
    return "numpy"


def render_pipeline(raw_cfg: dict[str, Any], prefer_gpu: bool = True) -> dict[str, Any]:
    """Execute the complete offline rendering pipeline and return summary dict."""
    t0 = time.perf_counter()
    ffmpeg = find_ffmpeg()
    log(f"Using ffmpeg: {ffmpeg}")

    # 1. Probe all input files
    probed_inputs: list[dict[str, Any]] = []
    for p in raw_cfg["inputs"]:
        info = probe_media(p, ffmpeg)
        probed_inputs.append(info)
        kind = "video" if info.get("is_video") else "image"
        log(
            f"Probed {Path(p).name}: {kind} "
            f"{info.get('width')}x{info.get('height')} dur={info.get('duration', 0):.2f}s"
        )

    # 2. Resolve target canvas size and extract first frames for auto anchor placement
    width, height = resolve_canvas_size(
        raw_cfg.get("aspect", "auto"),
        probed_inputs,
        max_size=int(raw_cfg.get("max_size", 1920)),
    )
    log(f"Resolved canvas: {width}x{height} @ {raw_cfg['fps']} fps")

    first_frames: list[np.ndarray] = []
    content_boxes: list[tuple[float, float, float, float]] = []
    for p, info in zip(raw_cfg["inputs"], probed_inputs):
        cbox = compute_content_box(
            int(info.get("width", width)),
            int(info.get("height", height)),
            width,
            height,
        )
        content_boxes.append(cbox)
        if info.get("is_video"):
            frames0 = extract_video_frames(
                p, ffmpeg=ffmpeg, target_w=width, target_h=height, fps=10, num_frames=1, start_sec=0.0
            )
            first_frames.append(frames0[0])
        else:
            first_frames.append(load_image_rgb(p, width, height))

    # 2b. Offline pure-CPU 3D depth, horizontal plane detection & foreground human matte analysis
    use_occlusion = bool(raw_cfg.get("occlusion", True))
    depth_engine = get_depth_engine(ASSETS_DIR)
    scene_analyses: list[dict[str, Any]] = []
    for p, frm, cbox in zip(raw_cfg["inputs"], first_frames, content_boxes):
        if use_occlusion and (depth_engine.depth_available or depth_engine.human_available):
            t_an = time.perf_counter()
            an = depth_engine.analyze_scene(frm, content_box=cbox)
            log(
                f"3D depth+plane analysis for {Path(p).name}: "
                f"depth={an['depth_map'] is not None} human={float(np.max(an['human_mask'])):.2f} "
                f"box={cbox} ({(time.perf_counter() - t_an) * 1000.0:.0f}ms)"
            )
            scene_analyses.append(an)
        else:
            scene_analyses.append(
                {"depth_map": None, "human_mask": None, "plane_map": None, "content_box": cbox}
            )

    # 3. Load reference beats or detect custom BGM beats
    est_mode = raw_cfg.get("mode", "auto")
    if est_mode == "auto":
        est_mode = "single" if len(raw_cfg["inputs"]) == 1 else "montage"
    default_single_dur = 6.8 if raw_cfg.get("matrix_outro", True) else 5.0
    est_dur = float(
        raw_cfg.get("duration") or (default_single_dur if est_mode == "single" else 21.0)
    )

    if raw_cfg.get("bgm_path") and raw_cfg.get("audio_mode") in ("bgm", "mix"):
        log(f"Detecting beats from custom BGM: {Path(raw_cfg['bgm_path']).name}")
        beats_info = detect_beats(raw_cfg["bgm_path"], ffmpeg, est_dur)
    else:
        beats_info = load_reference_beats(str(ASSETS_DIR))

    # 4. Build normalized RenderConfig (scenes, anchors, neon strips, flashbacks, beats)
    config: RenderConfig = build_render_config(
        raw_cfg, probed_inputs, first_frames, beats_info, scene_analyses=scene_analyses
    )
    # Respect resolved output paths explicitly
    config.out_mp4 = raw_cfg["out_mp4"]
    config.qa_path = raw_cfg["qa_path"]
    config.width = width
    config.height = height
    _ensure_star_ignition_fits(config)

    out_mp4_path = Path(config.out_mp4)
    out_mp4_path.parent.mkdir(parents=True, exist_ok=True)

    log(
        f"Plan: mode={config.mode}, scenes={len(config.scenes)}, "
        f"duration={config.duration:.2f}s, preset={config.preset}, "
        f"audio={config.audio_mode}, bpm={config.bpm:.1f}, "
        f"cold_open={config.cold_open}, flashback={config.flashback}, "
        f"matrix_outro={config.matrix_outro}"
    )

    # Map source_path -> first_frame & analysis for instant cold-open / static occlusion precomputation
    first_frame_by_path: dict[str, np.ndarray] = {
        p: frm for p, frm in zip(raw_cfg["inputs"], first_frames)
    }
    analysis_by_path: dict[str, dict[str, Any]] = {
        p: an for p, an in zip(raw_cfg["inputs"], scene_analyses)
    }

    # Precompute per-scene static foreground occlusion masks ONCE (0ms/frame in still-photo loop!)
    static_occ_by_scene: dict[int, Optional[np.ndarray]] = {}
    for sc in config.scenes:
        an = analysis_by_path.get(sc.source_path) or {}
        cbox = tuple(getattr(sc, "content_box", an.get("content_box", (0.0, 0.0, 1.0, 1.0))))
        if sc.anchors:
            h0 = sc.anchors[0]
            if use_occlusion and (an.get("depth_map") is not None or an.get("human_mask") is not None):
                static_occ_by_scene[sc.index] = depth_engine.build_occlusion_mask(
                    depth_map=an.get("depth_map"),
                    human_mask=an.get("human_mask"),
                    anchor_x=float(h0.x),
                    anchor_y=float(h0.y),
                    anchor_scale=float(h0.scale),
                    content_box=cbox,
                    out_hw=(config.height, config.width),
                    rgb=first_frame_by_path.get(sc.source_path),
                )
            elif cbox != (0.0, 0.0, 1.0, 1.0):
                # Still enforce strict content_box clipping so trees never bleed onto letterbox bars
                static_occ_by_scene[sc.index] = depth_engine.build_occlusion_mask(
                    depth_map=None,
                    human_mask=None,
                    anchor_x=float(h0.x),
                    anchor_y=float(h0.y),
                    anchor_scale=float(h0.scale),
                    content_box=cbox,
                    out_hw=(config.height, config.width),
                )
            else:
                static_occ_by_scene[sc.index] = None
        else:
            static_occ_by_scene[sc.index] = None

    # 5. Initialize 3D Voxel Renderer & Matrix Outro Renderer
    mono_font = _find_mono_font()
    renderer = VoxelSceneRenderer(
        width=config.width,
        height=config.height,
        font_mono_path=mono_font,
        prefer_gpu=prefer_gpu,
    )
    backend_name = _detect_renderer_backend(renderer)
    log(f"3D renderer initialized: backend={backend_name}")

    matrix_renderer: Optional[MatrixOutroRenderer] = None
    if config.matrix_outro and config.matrix_outro_dur > 0.05:
        matrix_renderer = MatrixOutroRenderer(
            width=config.width,
            height=config.height,
            font_mono_path=mono_font,
            seed=config.seed + 77,
        )

    model_cache: dict[tuple[str, int, int], VoxelModel] = {}
    scene_models: dict[int, list[VoxelModel]] = {
        sc.index: _get_or_build_models(sc, model_cache) for sc in config.scenes
    }
    log(f"Built {len(model_cache)} unique 3D voxel model(s) across {len(config.scenes)} scene(s)")

    # Helper to render a single preview/flash frame (used for cold-open & unseen flashback fallback)
    graded_preview_cache: dict[int, np.ndarray] = {}

    def render_preview_frame(
        scene: SceneSpec,
        preview_scene_time: float,
        beat_phase: float,
        beat_pulse: float,
        cam_off: tuple[float, float, float] = (0.0, 0.0, 1.0),
    ) -> np.ndarray:
        if scene.index not in graded_preview_cache:
            raw_img = first_frame_by_path.get(scene.source_path)
            if raw_img is None:
                if scene.is_video:
                    raw_img = extract_video_frames(
                        scene.source_path, ffmpeg, config.width, config.height, 10, 1, 0.0
                    )[0]
                else:
                    raw_img = load_image_rgb(scene.source_path, config.width, config.height)
            graded_preview_cache[scene.index] = apply_night_grade(
                raw_img, strength=scene.grade_strength
            )
        graded_bg = graded_preview_cache[scene.index]
        res = renderer.render_scene_overlay(
            scene_time=preview_scene_time,
            beat_phase=beat_phase,
            beat_pulse=beat_pulse,
            anchors=scene.anchors,
            models=scene_models[scene.index],
            camera_offset=cam_off,
            neon_strips=scene.neon_strips,
            bouncing_ball=scene.bouncing_ball,
            petals_mode=scene.petals,
            active_comets=[],
        )
        return composite_scene_frame(
            graded_bg,
            res["overlay_rgba"],
            res["reflection_rgba"],
            bloom_intensity=0.90 + 0.16 * beat_pulse,
            occlusion_mask=static_occ_by_scene.get(scene.index),
            content_box=tuple(getattr(scene, "content_box", (0.0, 0.0, 1.0, 1.0))),
        )

    # Pre-plan QA capture checkpoints
    qa_plan = _plan_qa_keyframes(config) if config.qa_path else []
    qa_lookup: dict[int, str] = {fi: lbl for fi, lbl in qa_plan}
    qa_captured: list[tuple[int, str, np.ndarray]] = []

    cold_open_scenes = (
        _select_cold_open_scenes(config.scenes)
        if config.cold_open and config.mode == "montage" and len(config.scenes) > 0
        else []
    )
    cold_open_end = config.scenes[0].start_t if (cold_open_scenes and config.scenes) else 0.0
    outro_start = (
        max(0.0, config.duration - config.matrix_outro_dur)
        if matrix_renderer is not None
        else config.duration + 10.0
    )

    total_frames = max(1, int(round(config.duration * config.fps)))
    scene_peak_cache: dict[int, list[np.ndarray]] = {}
    hero_star_norm_by_scene: dict[int, tuple[float, float]] = {}

    loaded_scene_idx: Optional[int] = None
    loaded_frames: list[np.ndarray] = []
    loaded_cam_offsets: list[tuple[float, float, float]] = []
    vid_depth_cache: Optional[np.ndarray] = None
    vid_human_cache: Optional[np.ndarray] = None
    vid_depth_frame: int = -999
    vid_human_frame: int = -999

    try:
        with tempfile.TemporaryDirectory(prefix="voxel_vibe_") as work_dir:
            video_only_mp4 = str(Path(work_dir) / "video_only.mp4")

            with VideoWriter(
                video_only_mp4,
                width=config.width,
                height=config.height,
                fps=config.fps,
                crf=config.crf,
                ffmpeg=ffmpeg,
            ) as writer:
                for fi in range(total_frames):
                    t = fi / config.fps
                    beat_phase, beat_pulse = _compute_beat_state(
                        t, config.beats, config.bpm
                    )

                    final_rgb: Optional[np.ndarray] = None

                    # --- Phase 1: Cold-Open 3-Flash Teaser (0.00 - cold_open_end) ---
                    if cold_open_scenes and t < cold_open_end - 1e-6:
                        frac = _clamp(t / max(cold_open_end, 1e-4), 0.0, 0.999)
                        if frac < 0.43:
                            slot_i = 0
                            sub_t = t
                        elif frac < 0.71:
                            slot_i = 1
                            sub_t = t - 0.43 * cold_open_end
                        else:
                            slot_i = 2
                            sub_t = t - 0.71 * cold_open_end
                        teaser_sc = cold_open_scenes[slot_i]
                        teaser_dur = max(1.0, teaser_sc.end_t - teaser_sc.start_t)
                        preview_st = min(teaser_dur - 0.15, max(1.85, 0.74 * teaser_dur)) + sub_t
                        cam_off = (0.003 * (slot_i - 1), -0.002 * sub_t, 1.0 + 0.015 * sub_t)
                        final_rgb = render_preview_frame(
                            teaser_sc,
                            preview_scene_time=preview_st,
                            beat_phase=beat_phase,
                            beat_pulse=max(0.75, beat_pulse),
                            cam_off=cam_off,
                        )

                    # --- Phase 2: Half-Beat Flashback Strobe (e.g. 13.76 - 14.36s) ---
                    if final_rgb is None and config.flashback and config.flashback_clips:
                        for fb_start, fb_end, fb_idx in config.flashback_clips:
                            if fb_start <= t < fb_end - 1e-6:
                                fb_idx_clamped = int(_clamp(fb_idx, 0, len(config.scenes) - 1))
                                cached = scene_peak_cache.get(fb_idx_clamped)
                                local_f = int(round((t - fb_start) * config.fps))
                                if cached:
                                    frame_pick = cached[min(local_f, len(cached) - 1)]
                                    if local_f == 0:
                                        # Crisp 1-frame beat-cut flash boost
                                        final_rgb = np.clip(
                                            frame_pick.astype(np.float32) * 1.12 + 8.0,
                                            0,
                                            255,
                                        ).astype(np.uint8)
                                    else:
                                        final_rgb = frame_pick
                                else:
                                    fb_sc = config.scenes[fb_idx_clamped]
                                    fb_dur = max(1.0, fb_sc.end_t - fb_sc.start_t)
                                    final_rgb = render_preview_frame(
                                        fb_sc,
                                        preview_scene_time=0.78 * fb_dur + (t - fb_start),
                                        beat_phase=beat_phase,
                                        beat_pulse=0.9,
                                    )
                                break

                    # --- Phase 3: Normal Scene Playback (+ optional Matrix Outro) ---
                    if final_rgb is None:
                        active_scene = config.scenes[-1]
                        for sc in config.scenes:
                            if sc.start_t - 1e-6 <= t < sc.end_t - 1e-6:
                                active_scene = sc
                                break

                        if loaded_scene_idx != active_scene.index:
                            log(
                                f"Loading Scene {active_scene.index + 1}/{len(config.scenes)} "
                                f"({active_scene.role}): {Path(active_scene.source_path).name} "
                                f"[{active_scene.start_t:.2f}s -> {active_scene.end_t:.2f}s]"
                            )
                            loaded_frames, loaded_cam_offsets = _load_scene_media(
                                active_scene,
                                width=config.width,
                                height=config.height,
                                fps=config.fps,
                                total_duration=config.duration,
                                ffmpeg=ffmpeg,
                                seed=config.seed,
                            )
                            loaded_scene_idx = active_scene.index
                            vid_depth_cache = None
                            vid_human_cache = None
                            vid_depth_frame = -999
                            vid_human_frame = -999

                        scene_time = max(0.0, t - active_scene.start_t)
                        scene_dur = max(0.5, active_scene.end_t - active_scene.start_t)
                        local_idx = min(
                            int(round(scene_time * config.fps)),
                            len(loaded_frames) - 1,
                        )
                        raw_bg = loaded_frames[local_idx]
                        cam_off = loaded_cam_offsets[local_idx]

                        graded_bg = (
                            apply_night_grade(
                                raw_bg, strength=active_scene.grade_strength
                            )
                            if active_scene.is_video
                            else raw_bg
                        )

                        active_comets = _build_active_comets(
                            scene=active_scene,
                            scene_time=scene_time,
                            scene_dur=scene_dur,
                            width=config.width,
                            height=config.height,
                            hero_star_norm=hero_star_norm_by_scene.get(active_scene.index),
                        )

                        res = renderer.render_scene_overlay(
                            scene_time=scene_time,
                            beat_phase=beat_phase,
                            beat_pulse=beat_pulse,
                            anchors=active_scene.anchors,
                            models=scene_models[active_scene.index],
                            camera_offset=cam_off,
                            neon_strips=active_scene.neon_strips,
                            bouncing_ball=active_scene.bouncing_ball,
                            petals_mode=active_scene.petals,
                            active_comets=active_comets,
                        )

                        star_pts = res.get("star_screen_points") or []
                        if star_pts:
                            sx, sy = float(star_pts[0][0]), float(star_pts[0][1])
                            hero_star_norm_by_scene[active_scene.index] = (
                                sx / max(config.width, 1),
                                sy / max(config.height, 1),
                            )

                        # Resolve foreground/background 3D Z-occlusion matte
                        if active_scene.is_video and active_scene.anchors and use_occlusion and (
                            depth_engine.depth_available or depth_engine.human_available
                        ):
                            cbox_act = tuple(getattr(active_scene, "content_box", (0.0, 0.0, 1.0, 1.0)))
                            if depth_engine.depth_available and (
                                vid_depth_cache is None or (local_idx - vid_depth_frame) >= 6
                            ):
                                vid_depth_cache = depth_engine.predict_depth(raw_bg, content_box=cbox_act)
                                vid_depth_frame = local_idx
                            if depth_engine.human_available and (
                                vid_human_cache is None or (local_idx - vid_human_frame) >= 2
                            ):
                                vid_human_cache = depth_engine.predict_human_mask(
                                    raw_bg, content_box=cbox_act, refine=True
                                )
                                vid_human_frame = local_idx
                            h0_v = active_scene.anchors[0]
                            dx_c, dy_c, sc_c = float(cam_off[0]), float(cam_off[1]), float(cam_off[2])
                            live_ax = 0.5 + (float(h0_v.x) - 0.5) * sc_c + dx_c
                            live_ay = 0.5 + (float(h0_v.y) - 0.5) * sc_c + dy_c
                            live_sc = max(0.05, float(h0_v.scale) * sc_c)
                            occ_mask = depth_engine.build_occlusion_mask(
                                depth_map=vid_depth_cache,
                                human_mask=vid_human_cache,
                                anchor_x=live_ax,
                                anchor_y=live_ay,
                                anchor_scale=live_sc,
                                content_box=cbox_act,
                                out_hw=(config.height, config.width),
                                rgb=raw_bg,
                            )
                        else:
                            occ_mask = static_occ_by_scene.get(active_scene.index)

                        composite_rgb = composite_scene_frame(
                            graded_bg,
                            res["overlay_rgba"],
                            res["reflection_rgba"],
                            bloom_intensity=0.90 + 0.16 * beat_pulse,
                            occlusion_mask=occ_mask,
                            content_box=tuple(getattr(active_scene, "content_box", (0.0, 0.0, 1.0, 1.0))),
                        )

                        # Save peak-bloom window frames of earlier scenes for zero-cost flashback strobe
                        if (
                            config.flashback
                            and active_scene.index < len(config.scenes) - 1
                            and (active_scene.end_t - 0.55) <= t < active_scene.end_t
                        ):
                            buf = scene_peak_cache.setdefault(active_scene.index, [])
                            if len(buf) < max(8, int(round(0.35 * config.fps))):
                                buf.append(composite_rgb.copy())

                        # --- Phase 4: Matrix Green ASCII Code-Rain Dissolve Outro ---
                        if matrix_renderer is not None and t >= outro_start - 1e-6:
                            outro_prog = _clamp(
                                (t - outro_start) / max(config.matrix_outro_dur, 1e-4),
                                0.0,
                                1.0,
                            )
                            eff_stars = (
                                star_pts
                                if star_pts
                                else _fallback_star_point(
                                    active_scene, config.width, config.height
                                )
                            )
                            # Respect foreground occlusion & content_box clipping seamlessly during Matrix dissolve
                            tree_luma_m = res["tree_mask_luma"]
                            refl_luma_m = res["reflection_luma"]
                            if occ_mask is not None and occ_mask.size > 0 and occ_mask.shape[:2] == tree_luma_m.shape[:2]:
                                vis_f = np.clip(1.0 - occ_mask, 0.0, 1.0)
                                tree_luma_m = tree_luma_m * vis_f
                                refl_luma_m = refl_luma_m * vis_f
                            final_rgb = matrix_renderer.render_frame(
                                bg_rgb=graded_bg,
                                composite_rgb=composite_rgb,
                                tree_mask_luma=tree_luma_m,
                                reflection_luma=refl_luma_m,
                                star_points=eff_stars,
                                progress=outro_prog,
                                time_sec=t,
                            )
                        else:
                            final_rgb = composite_rgb

                    writer.write(final_rgb)

                    if fi in qa_lookup:
                        qa_captured.append((fi, qa_lookup[fi], final_rgb.copy()))

                    if (fi + 1) % max(1, config.fps * 2) == 0 or fi + 1 == total_frames:
                        elapsed = time.perf_counter() - t0
                        pct = 100.0 * (fi + 1) / total_frames
                        log(
                            f"Rendered {fi + 1}/{total_frames} frames ({pct:5.1f}%) "
                            f"in {elapsed:.1f}s"
                        )

            # 6. Prepare soundtrack & mux final H.264 + AAC MP4
            log(f"Preparing soundtrack (mode={config.audio_mode})...")
            audio_path = prepare_soundtrack(
                config=config,
                assets_dir=str(ASSETS_DIR),
                ffmpeg=ffmpeg,
                work_dir=work_dir,
            )
            log(f"Muxing final MP4 -> {config.out_mp4}")
            mux_audio(video_only_mp4, audio_path, config.out_mp4, ffmpeg=ffmpeg)

    finally:
        renderer.close()

    # 7. Save 3x3 labeled QA contact sheet (unless --no-qa)
    if config.qa_path and qa_captured:
        qa_out = Path(config.qa_path)
        _save_qa_contact_sheet(qa_captured, config.fps, qa_out, mono_font)
        log(f"Saved 3x3 QA contact sheet -> {qa_out}")

    render_seconds = round(time.perf_counter() - t0, 2)
    placements = [
        {
            "scene_index": int(sc.index),
            "role": str(sc.role),
            "perspective": {
                "horizon_y": round(float(getattr(sc, "horizon_y", 0.50)), 4),
                "vp_x": round(float(getattr(sc, "vp_x", 0.50)), 4),
                "camera_pitch_deg": round(float(getattr(sc, "camera_pitch_deg", 0.0)), 2),
                "content_box": [round(float(v), 4) for v in getattr(sc, "content_box", (0.0, 0.0, 1.0, 1.0))],
            },
            "anchors": [
                {
                    "archetype": str(a.archetype),
                    "x": round(float(a.x), 4),
                    "y": round(float(a.y), 4),
                    "scale": round(float(a.scale), 4),
                    "pitch_deg": round(float(getattr(a, "pitch_deg", 0.0)), 2),
                    "gifts": int(a.gifts),
                }
                for a in sc.anchors
            ],
        }
        for sc in config.scenes
    ]
    hero_anchor = (
        config.scenes[0].anchors[0]
        if (config.scenes and config.scenes[0].anchors)
        else None
    )
    summary = {
        "status": "success",
        "output_mp4": str(out_mp4_path),
        "qa_keyframes": str(config.qa_path) if config.qa_path else None,
        "width": int(config.width),
        "height": int(config.height),
        "fps": int(config.fps),
        "duration": round(float(config.duration), 3),
        "mode": str(config.mode),
        "audio_mode": str(config.audio_mode),
        "scenes_count": len(config.scenes),
        "multi_tree": bool(getattr(config, "multi_tree", raw_cfg.get("multi_tree", False))),
        "seed": int(config.seed),
        "archetype": str(hero_anchor.archetype) if hero_anchor else None,
        "x": round(float(hero_anchor.x), 4) if hero_anchor else None,
        "y": round(float(hero_anchor.y), 4) if hero_anchor else None,
        "scale": round(float(hero_anchor.scale), 4) if hero_anchor else None,
        "placements": placements,
        "depth_occlusion": {
            "enabled": bool(use_occlusion),
            "depth_model_loaded": bool(depth_engine.depth_available),
            "human_model_loaded": bool(depth_engine.human_available),
        },
        "renderer_backend": backend_name,
        "render_seconds": render_seconds,
    }
    log(f"Done in {render_seconds:.2f}s -> {out_mp4_path}")
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    try:
        args = _parse_args(argv)
        raw_cfg, prefer_gpu = _merge_raw_config(args)
        summary = render_pipeline(raw_cfg, prefer_gpu=prefer_gpu)
        sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 0
    except Exception as exc:
        log(f"ERROR: {exc}")
        err_payload = {"status": "error", "error": str(exc)}
        sys.stdout.write(json.dumps(err_payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
