"""Media I/O, camera motion tracking, synthetic handheld photo drift, night grading,
multi-scale bloom compositing, and FFmpeg video encoding/muxing for `voxel-vibe-christmas`.

Windows-safe:
- Resolves FFmpeg via `imageio_ffmpeg` -> env vars -> PATH -> sibling `.venv*` binaries (never uses `ffprobe`).
- Uses PIL for Unicode-safe image loading with EXIF auto-transpose.
"""

from __future__ import annotations

import glob
import io
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageOps


def _savgol_smooth(y: np.ndarray, window_length: int = 9, polyorder: int = 2) -> np.ndarray:
    """Pure-NumPy Savitzky-Golay polynomial smoother (zero `scipy` dependency)."""
    arr = np.asarray(y, dtype=np.float64)
    n = len(arr)
    win = min(int(window_length), n if n % 2 == 1 else n - 1)
    if win < 3 or win <= polyorder:
        return arr.copy()
    half = win // 2
    x = np.arange(-half, half + 1, dtype=np.float64)
    A = np.vander(x, N=polyorder + 1, increasing=True)
    coeffs = np.linalg.pinv(A)[0]
    padded = np.pad(arr, (half, half), mode="edge")
    return np.convolve(padded, coeffs[::-1], mode="valid")

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_DIR = SCRIPT_DIR.parent

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".jfif"}
VIDEO_EXTS = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".flv", ".wmv", ".ts", ".mts", ".gif"}

_VIGNETTE_CACHE: dict[tuple[int, int], np.ndarray] = {}
_GRADE_LUT_CACHE: dict[tuple[int, int, int], np.ndarray] = {}


def find_ffmpeg() -> str:
    """Locate a working FFmpeg executable without requiring `ffmpeg` on system PATH."""
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.isfile(exe):
            return exe
    except Exception:
        pass

    env_ff = os.environ.get("FFMPEG_BINARY") or os.environ.get("IMAGEIO_FFMPEG_EXE")
    if env_ff and os.path.isfile(env_ff):
        return env_ff

    which_ff = shutil.which("ffmpeg")
    if which_ff:
        return which_ff

    repo_root = SKILL_DIR.parent.parent.parent
    for pattern in (
        str(repo_root / ".venv*" / "Lib" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*"),
        str(repo_root / ".venv*" / "lib" / "python*" / "site-packages" / "imageio_ffmpeg" / "binaries" / "ffmpeg*"),
    ):
        for match in sorted(glob.glob(pattern)):
            if os.path.isfile(match):
                return match

    raise FileNotFoundError(
        "FFmpeg not found. Install imageio-ffmpeg (`pip install imageio-ffmpeg`) or add ffmpeg to PATH."
    )


def _is_image_path(path: Path) -> bool:
    ext = path.suffix.lower()
    if ext in IMAGE_EXTS:
        return True
    if ext in VIDEO_EXTS:
        if ext == ".gif":
            try:
                with Image.open(path) as im:
                    return getattr(im, "n_frames", 1) <= 1
            except Exception:
                return False
        return False
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def probe_media(path: str, ffmpeg: str) -> dict:
    """Probe photo or video metadata (Unicode-safe, zero ffprobe dependency).

    Returns dict: {is_video, width, height, fps, duration, has_audio}.
    """
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Input media not found: {p}")

    if _is_image_path(p):
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
        return {
            "is_video": False,
            "width": int(w),
            "height": int(h),
            "fps": 0.0,
            "duration": 0.0,
            "has_audio": False,
        }

    # Probe video using ffmpeg only (decodes 1 PNG frame so phone rotation metadata is applied)
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-i",
        str(p),
        "-vframes",
        "1",
        "-f",
        "image2pipe",
        "-vcodec",
        "png",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    stderr_text = proc.stderr.decode("utf-8", errors="replace")

    w, h = 0, 0
    if proc.stdout:
        try:
            with Image.open(io.BytesIO(proc.stdout)) as im:
                w, h = im.size
        except Exception:
            w, h = 0, 0

    if w == 0 or h == 0:
        m_dim = re.search(r"Video:.*?,\s*(\d{2,5})x(\d{2,5})", stderr_text)
        if m_dim:
            w, h = int(m_dim.group(1)), int(m_dim.group(2))
        else:
            raise RuntimeError(f"Unable to probe video dimensions for {p}:\n{stderr_text[-400:]}")

    dur = 0.0
    m_dur = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", stderr_text)
    if m_dur:
        dur = int(m_dur.group(1)) * 3600.0 + int(m_dur.group(2)) * 60.0 + float(m_dur.group(3))

    fps = 30.0
    m_fps = re.search(r"(\d+(?:\.\d+)?)\s*fps", stderr_text)
    if m_fps:
        fps = float(m_fps.group(1))
    else:
        m_tbr = re.search(r"(\d+(?:\.\d+)?)\s*tbr", stderr_text)
        if m_tbr:
            fps = float(m_tbr.group(1))
    fps = max(1.0, min(120.0, fps))

    has_audio = bool(re.search(r"Stream\s+#\d+:\d+.*?:\s*Audio:", stderr_text))
    return {
        "is_video": True,
        "width": int(w),
        "height": int(h),
        "fps": round(fps, 3),
        "duration": round(dur, 4),
        "has_audio": has_audio,
    }


def compute_content_box(
    src_w: int,
    src_h: int,
    target_w: int,
    target_h: int,
) -> tuple[float, float, float, float]:
    """Return normalized active `(x0, y0, x1, y1)` content rect after zero-crop contain fit.

    Matches exact geometry of `load_image_rgb` and `extract_video_frames`: returns
    `(0.0, 0.0, 1.0, 1.0)` when aspect ratios match within 2.5%, or the exact inner unpadded
    photo/video bounds when mixed-aspect inputs are pillarboxed/letterboxed.
    """
    sw, sh = max(1, int(src_w)), max(1, int(src_h))
    tw, th = max(1, int(target_w)), max(1, int(target_h))
    src_ar = sw / float(sh)
    dst_ar = tw / float(th)
    if abs(src_ar - dst_ar) <= 0.025:
        return (0.0, 0.0, 1.0, 1.0)
    scale = min(tw / float(sw), th / float(sh))
    nw = max(2, int(round(sw * scale)))
    nh = max(2, int(round(sh * scale)))
    ox = (tw - nw) // 2
    oy = (th - nh) // 2
    return (
        round(ox / float(tw), 5),
        round(oy / float(th), 5),
        round((ox + nw) / float(tw), 5),
        round((oy + nh) / float(th), 5),
    )


def load_image_rgb(path: str, target_w: int, target_h: int) -> np.ndarray:
    """Load an image Unicode-safely with EXIF transpose and ZERO-CROP aspect-preserving fit -> (H, W, 3) uint8 RGB."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Image not found: {p}")

    tw, th = int(target_w), int(target_h)
    with Image.open(p) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        sw, sh = im.size
        lanczos = getattr(getattr(Image, "Resampling", Image), "LANCZOS")
        src_ar = sw / float(max(1, sh))
        dst_ar = tw / float(max(1, th))
        # Direct exact resize when aspect ratios match (always true under default --aspect auto!)
        if abs(src_ar - dst_ar) <= 0.025:
            resized = im if (sw == tw and sh == th) else im.resize((tw, th), resample=lanczos)
            return np.ascontiguousarray(np.asarray(resized, dtype=np.uint8))
        # Otherwise ZERO-CROP contain fit onto soft blurred backdrop (never chops user's media!)
        scale = min(tw / float(max(1, sw)), th / float(max(1, sh)))
        nw = max(2, int(round(sw * scale)))
        nh = max(2, int(round(sh * scale)))
        fg = np.asarray(im.resize((nw, nh), resample=lanczos), dtype=np.uint8)
        bg_small = np.asarray(im.resize((max(16, tw // 12), max(16, th // 12)), resample=lanczos), dtype=np.uint8)
        bg = cv2.GaussianBlur(cv2.resize(bg_small, (tw, th), interpolation=cv2.INTER_LINEAR), (0, 0), sigmaX=24.0)
        bg = (bg.astype(np.float32) * 0.42).astype(np.uint8)
        ox = (tw - nw) // 2
        oy = (th - nh) // 2
        bg[oy : oy + nh, ox : ox + nw] = fg
        return np.ascontiguousarray(bg)


def extract_video_frames(
    path: str,
    ffmpeg: str,
    target_w: int,
    target_h: int,
    fps: int,
    num_frames: int,
    start_sec: float = 0.0,
) -> list[np.ndarray]:
    """Extract zero-crop aspect-preserving RGB frames from a video clip via FFmpeg pipe."""
    p = Path(path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Video not found: {p}")
    target_w, target_h = int(target_w), int(target_h)
    num_frames = max(1, int(num_frames))

    # Zero-crop contain scale + pad (exact 1:1 no-pad when video aspect matches canvas under --aspect auto)
    vf = (
        f"scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
        f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2:color=black,fps={int(fps)}"
    )
    cmd = [ffmpeg, "-hide_banner", "-loglevel", "error"]
    if start_sec > 0.001:
        cmd += ["-ss", f"{start_sec:.4f}"]
    cmd += [
        "-i",
        str(p),
        "-vf",
        vf,
        "-frames:v",
        str(num_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]

    frame_bytes = target_w * target_h * 3
    frames: list[np.ndarray] = []
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    try:
        while len(frames) < num_frames:
            buf = bytearray()
            while len(buf) < frame_bytes:
                chunk = proc.stdout.read(frame_bytes - len(buf))
                if not chunk:
                    break
                buf.extend(chunk)
            if len(buf) < frame_bytes:
                break
            arr = np.frombuffer(bytes(buf), dtype=np.uint8).reshape(target_h, target_w, 3).copy()
            frames.append(arr)
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
        if proc.poll() is None:
            proc.terminate()
        try:
            err_bytes = proc.stderr.read() if proc.stderr else b""
            proc.wait(timeout=5)
        except Exception:
            err_bytes = b""
            proc.kill()
            proc.wait()

    if not frames:
        err_msg = err_bytes.decode("utf-8", errors="replace") if err_bytes else ""
        raise RuntimeError(f"Failed to extract frames from video {p}:\n{err_msg}")

    # Smooth ping-pong extension if source clip ended earlier than num_frames
    if len(frames) < num_frames:
        if len(frames) == 1:
            frames = [frames[0].copy() for _ in range(num_frames)]
        else:
            cycle = frames + frames[-2:0:-1]
            out: list[np.ndarray] = []
            for i in range(num_frames):
                out.append(cycle[i % len(cycle)])
            frames = out

    return frames[:num_frames]


def _fb_lk_correspondences(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    pts_prev: np.ndarray,
    lk_params: dict,
    fb_thresh: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Forward-backward Lucas-Kanade correspondence filtering (rejects moving foreground/blur)."""
    if pts_prev is None or len(pts_prev) < 4:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    p1, st_fwd, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts_prev, None, **lk_params)
    if p1 is None or st_fwd is None:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)
    p0_back, st_bwd, _ = cv2.calcOpticalFlowPyrLK(curr_gray, prev_gray, p1, None, **lk_params)
    if p0_back is None or st_bwd is None:
        return np.empty((0, 2), dtype=np.float32), np.empty((0, 2), dtype=np.float32)

    p0_2d = pts_prev.reshape(-1, 2)
    p1_2d = p1.reshape(-1, 2)
    pb_2d = p0_back.reshape(-1, 2)
    fb_err = np.linalg.norm(p0_2d - pb_2d, axis=1)
    good = (st_fwd.reshape(-1) == 1) & (st_bwd.reshape(-1) == 1) & (fb_err < fb_thresh)
    return p0_2d[good].astype(np.float32), p1_2d[good].astype(np.float32)


def _project_point_homography(
    H: np.ndarray,
    x: float,
    y: float,
    eps: float = 18.0,
) -> Optional[tuple[float, float, float]]:
    """Project `(x, y)` through 3x3 homography `H` and return `(nx, ny, local_scale_ratio)`."""
    pts = np.array([[x, y, 1.0], [x + eps, y, 1.0], [x, y + eps, 1.0]], dtype=np.float64)
    proj = (H @ pts.T).T
    if np.any(np.abs(proj[:, 2]) < 1e-6):
        return None
    xy = proj[:, :2] / proj[:, 2:3]
    nx, ny = float(xy[0, 0]), float(xy[0, 1])
    dx_v = float(np.linalg.norm(xy[1] - xy[0])) / eps
    dy_v = float(np.linalg.norm(xy[2] - xy[0])) / eps
    if not (0.85 <= dx_v <= 1.18 and 0.85 <= dy_v <= 1.18):
        return None
    local_scale = math.sqrt(max(1e-4, dx_v * dy_v))
    return nx, ny, local_scale


def estimate_camera_motion(
    frames_rgb: list[np.ndarray],
    anchor_xy: Optional[tuple[float, float]] = None,
) -> list[tuple[float, float, float]]:
    """Estimate smooth dynamic anchor-plane camera tracking across video frames.

    When `anchor_xy = (ax, ay)` is provided:
      - Concentrates corners both densely on the local surface plane around the live anchor
        (`±0.24` around `(ax, ay)` + lower ground plane) AND globally across the frame.
      - Runs forward-backward LK optical flow (`err < 1.5px`) + RANSAC planar `cv2.findHomography`
        (with `estimateAffinePartial2D` fallback) and projects the ACTUAL anchor point `(ax, ay)`
        and local surface perspective scale through the homography each frame.
      - Keeps 3D trees glued solidly to the exact pavement/table/sidewalk plane under handheld pan,
        tilt, rotation, walking forward/zoom, and parallax.

    Sign convention:
      `(dx_norm, dy_norm, scale_ratio)` relative to frame 0 so the anchor moves to
      `(anchor.x + dx_norm, anchor.y + dy_norm, anchor.scale * scale_ratio)`.
    """
    n = len(frames_rgb)
    if n == 0:
        return []
    if n == 1:
        return [(0.0, 0.0, 1.0)]

    h0, w0 = frames_rgb[0].shape[:2]
    track_w = min(640, w0)
    track_h = max(64, int(round(track_w * h0 / max(1, w0))))

    def to_gray(rgb: np.ndarray) -> np.ndarray:
        small = cv2.resize(rgb, (track_w, track_h), interpolation=cv2.INTER_AREA)
        return cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)

    ax = float(anchor_xy[0]) if anchor_xy is not None else 0.5
    ay = float(anchor_xy[1]) if anchor_xy is not None else 0.5
    orig_px_x = ax * float(track_w)
    orig_px_y = ay * float(track_h)
    cur_x = orig_px_x
    cur_y = orig_px_y

    prev_gray = to_gray(frames_rgb[0])
    dx_cum = np.zeros(n, dtype=np.float64)
    dy_cum = np.zeros(n, dtype=np.float64)
    log_s_cum = np.zeros(n, dtype=np.float64)

    lk_params = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 28, 0.025),
    )

    diag = math.hypot(track_w, track_h)

    for i in range(1, n):
        curr_gray = to_gray(frames_rgb[i])
        step_dx_px = 0.0
        step_dy_px = 0.0
        step_ls = 0.0

        # 1. Local anchor-plane corner detection (concentrated around live tracked anchor & ground plane)
        p0_local = np.empty((0, 2), dtype=np.float32)
        p1_local = np.empty((0, 2), dtype=np.float32)
        if anchor_xy is not None:
            local_mask = np.zeros((track_h, track_w), dtype=np.uint8)
            rx0 = max(0, int(round(cur_x - 0.24 * track_w)))
            rx1 = min(track_w, int(round(cur_x + 0.24 * track_w)))
            ry0 = max(0, int(round(cur_y - 0.16 * track_h)))
            ry1 = min(track_h, int(round(cur_y + 0.22 * track_h)))
            if rx1 > rx0 + 16 and ry1 > ry0 + 16:
                local_mask[ry0:ry1, rx0:rx1] = 255
                pts_loc = cv2.goodFeaturesToTrack(
                    prev_gray,
                    maxCorners=160,
                    qualityLevel=0.008,
                    minDistance=8,
                    blockSize=5,
                    mask=local_mask,
                )
                p0_local, p1_local = _fb_lk_correspondences(prev_gray, curr_gray, pts_loc, lk_params, fb_thresh=1.5)

        # 2. Global + ground-plane context features (ensures rock-solid fallback on low-texture asphalt)
        pts_glob = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=180,
            qualityLevel=0.012,
            minDistance=14,
            blockSize=7,
        )
        p0_glob, p1_glob = _fb_lk_correspondences(prev_gray, curr_gray, pts_glob, lk_params, fb_thresh=1.5)

        solved = False

        # Prefer local-plane RANSAC Homography when >=12 well-spread FB-verified points exist on the surface
        candidate_sets: list[tuple[np.ndarray, np.ndarray]] = []
        if len(p0_local) >= 12 and float(np.std(p0_local[:, 0])) > 14.0 and float(np.std(p0_local[:, 1])) > 10.0:
            candidate_sets.append((p0_local, p1_local))
        if len(p0_local) > 0 and len(p0_glob) > 0:
            # Weight local plane points 2x when combined with global context
            candidate_sets.append((np.vstack([p0_local, p0_local, p0_glob]), np.vstack([p1_local, p1_local, p1_glob])))
        elif len(p0_glob) >= 6:
            candidate_sets.append((p0_glob, p1_glob))
        elif len(p0_local) >= 6:
            candidate_sets.append((p0_local, p1_local))

        for p0_set, p1_set in candidate_sets:
            if len(p0_set) >= 10:
                H, mask_h = cv2.findHomography(p0_set, p1_set, cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=800)
                if H is not None and mask_h is not None:
                    inliers = int(np.sum(mask_h))
                    if inliers >= max(8, int(0.40 * len(p0_set))):
                        res = _project_point_homography(H, cur_x, cur_y, eps=18.0)
                        if res is not None:
                            nx, ny, lsc = res
                            ddx, ddy = nx - cur_x, ny - cur_y
                            if math.hypot(ddx, ddy) < 0.085 * diag and 0.94 <= lsc <= 1.06:
                                step_dx_px = ddx
                                step_dy_px = ddy
                                step_ls = math.log(lsc)
                                solved = True
                                break

            if not solved and len(p0_set) >= 6:
                M, _ = cv2.estimateAffinePartial2D(
                    p0_set, p1_set, method=cv2.RANSAC, ransacReprojThreshold=2.5, maxIters=500
                )
                if M is not None:
                    a, b, tx = float(M[0, 0]), float(M[0, 1]), float(M[0, 2])
                    c, d, ty = float(M[1, 0]), float(M[1, 1]), float(M[1, 2])
                    sc = math.hypot(a, c)
                    nx = a * cur_x + b * cur_y + tx
                    ny = c * cur_x + d * cur_y + ty
                    ddx, ddy = nx - cur_x, ny - cur_y
                    if 0.94 <= sc <= 1.06 and math.hypot(ddx, ddy) < 0.085 * diag:
                        step_dx_px = ddx
                        step_dy_px = ddy
                        step_ls = math.log(sc)
                        solved = True
                        break

        if not solved:
            # Robust median translation fallback
            p0_fb = p0_local if len(p0_local) >= 4 else p0_glob
            p1_fb = p1_local if len(p0_local) >= 4 else p1_glob
            if len(p0_fb) >= 3:
                diff = p1_fb - p0_fb
                step_dx_px = float(np.clip(np.median(diff[:, 0]), -0.05 * track_w, 0.05 * track_w))
                step_dy_px = float(np.clip(np.median(diff[:, 1]), -0.05 * track_h, 0.05 * track_h))

        # Update live tracked anchor coordinates (clamped softly so re-detection stays inside valid frame)
        cur_x = float(np.clip(cur_x + step_dx_px, -0.15 * track_w, 1.15 * track_w))
        cur_y = float(np.clip(cur_y + step_dy_px, 0.10 * track_h, 1.15 * track_h))

        dx_cum[i] = float(np.clip((cur_x - orig_px_x) / float(track_w), -0.45, 0.45))
        dy_cum[i] = float(np.clip((cur_y - orig_px_y) / float(track_h), -0.35, 0.35))
        log_s_cum[i] = float(np.clip(log_s_cum[i - 1] + step_ls, math.log(0.68), math.log(1.55)))
        prev_gray = curr_gray

    # Light Savitzky-Golay smoothing removes sub-pixel LK jitter while preserving true planar lock
    if n >= 7:
        win = min(9, n if n % 2 == 1 else n - 1)
        if win >= 5:
            dx_cum = _savgol_smooth(dx_cum, window_length=win, polyorder=2)
            dy_cum = _savgol_smooth(dy_cum, window_length=win, polyorder=2)
            log_s_cum = _savgol_smooth(log_s_cum, window_length=win, polyorder=2)
            dx_cum -= dx_cum[0]
            dy_cum -= dy_cum[0]
            log_s_cum -= log_s_cum[0]

    out_offsets: list[tuple[float, float, float]] = []
    for i in range(n):
        s_i = float(math.exp(log_s_cum[i]))
        # Compensate for renderer's center-scaled zoom transform `0.5 + (a - 0.5) * s + d`
        # so the anchor base projects to exact `(cur_x / W, cur_y / H)` with zero zoom double-counting.
        dx_i = float(dx_cum[i]) - (ax - 0.5) * (s_i - 1.0)
        dy_i = float(dy_cum[i]) - (ay - 0.5) * (s_i - 1.0)
        out_offsets.append((round(dx_i, 5), round(dy_i, 5), round(s_i, 5)))
    return out_offsets


def synthesize_photo_clip(
    img_rgb: np.ndarray,
    num_frames: int,
    fps: int,
    tilt_up_intro: bool = False,
    seed: int = 0,
    camera_drift: bool = False,
) -> tuple[list[np.ndarray], list[tuple[float, float, float]]]:
    """Build frame sequence for a still photo.

    Default (`tilt_up_intro=False`, `camera_drift=False`): keeps the **100% uncropped original photo**
    with zero zoom/pan distortion (`offset=(0.0, 0.0, 1.0)`), saving CPU and preserving every pixel.
    When `tilt_up_intro=True` or `camera_drift=True`, synthesizes subtle handheld sway/tilt-up.
    """
    num_frames = max(1, int(num_frames))
    if not tilt_up_intro and not camera_drift:
        return [img_rgb] * num_frames, [(0.0, 0.0, 1.0)] * num_frames
    h, w = img_rgb.shape[:2]
    rng = np.random.default_rng(seed + 1337)

    # Overscan base zoom ensures zero black borders even during tilt-up and drift
    base_zoom = 1.17 if tilt_up_intro else 1.06
    push_zoom = 0.032  # Gentle forward push-in over clip duration
    tilt_dur = 0.72
    tilt_dy_start = -0.072 if tilt_up_intro else 0.0

    # Random smooth multi-frequency handheld sway phases
    p1, p2, p3, p4 = rng.uniform(0.0, 2.0 * math.pi, size=4)
    cx, cy = w * 0.5, h * 0.5

    frames: list[np.ndarray] = []
    offsets: list[tuple[float, float, float]] = []

    # Reference sway offset at settle time so settled view sits cleanly near (0, 0, 1.0)
    t_ref = min(tilt_dur, (num_frames - 1) / float(max(1, fps))) if tilt_up_intro else 0.0
    ref_sx = 0.0045 * math.sin(1.15 * t_ref + p1) + 0.0022 * math.sin(2.45 * t_ref + p2)
    ref_sy = 0.0032 * math.sin(0.95 * t_ref + p3) + 0.0018 * math.sin(2.10 * t_ref + p4)

    for i in range(num_frames):
        t = i / float(max(1, fps))
        u = i / float(max(1, num_frames - 1))

        # Subtle handheld micro-drift
        sway_x = 0.0045 * math.sin(1.15 * t + p1) + 0.0022 * math.sin(2.45 * t + p2) - ref_sx
        sway_y = 0.0032 * math.sin(0.95 * t + p3) + 0.0018 * math.sin(2.10 * t + p4) - ref_sy

        # Optional Scene 1 tilt-up reveal from dark floor tiles in first 0.72s (ease-out cubic)
        if tilt_up_intro and t < tilt_dur:
            k = t / tilt_dur
            ease = 1.0 - (1.0 - k) ** 3
            tilt_y = tilt_dy_start * (1.0 - ease)
        else:
            tilt_y = 0.0

        dx_norm = sway_x
        dy_norm = sway_y + tilt_y
        scale_ratio = 1.0 + push_zoom * u

        s = base_zoom * scale_ratio
        dx_px = dx_norm * w
        dy_px = dy_norm * h
        M = np.array(
            [
                [s, 0.0, cx * (1.0 - s) + dx_px],
                [0.0, s, cy * (1.0 - s) + dy_px],
            ],
            dtype=np.float32,
        )
        warped = cv2.warpAffine(
            img_rgb,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT_101,
        )
        frames.append(warped)
        offsets.append((round(float(dx_norm), 5), round(float(dy_norm), 5), round(float(scale_ratio), 5)))

    return frames, offsets


def _get_vignette_u8(h: int, w: int) -> np.ndarray:
    """Cached 3-channel uint8 radial vignette mask (144..255) for SIMD cv2.multiply."""
    key = (h, w)
    vig = _VIGNETTE_CACHE.get(key)
    if vig is None:
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        r2 = xx * xx * 0.85 + yy * yy * 1.05
        v1 = np.clip(1.0 - 0.34 * np.power(np.clip(r2, 0.0, 2.0), 1.25), 0.56, 1.0)
        v_u8 = np.clip(v1 * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)
        vig = np.repeat(v_u8[:, :, None], 3, axis=2)
        _VIGNETTE_CACHE[key] = vig
    return vig


def _get_night_grade_lut(gamma: float, gain: float, strength: float) -> np.ndarray:
    """Cached 1x256x3 uint8 split-tone LUT: moody deep-blue shadows + warm amber highlights."""
    key = (int(round(gamma * 50.0)), int(round(gain * 100.0)), int(round(strength * 100.0)))
    lut = _GRADE_LUT_CACHE.get(key)
    if lut is not None:
        return lut

    x = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    base = np.power(x, gamma) * gain
    base = base * (0.72 + 0.28 * base * (3.0 - 2.0 * base))

    shadow_w = np.clip(1.0 - x * 1.45, 0.0, 1.0)
    sw_factor = 0.45 + 0.55 * shadow_w
    hi_w = np.clip((x - 0.54) * (1.0 / 0.36), 0.0, 1.0) * 0.52

    r = base * (1.0 - 0.24 * sw_factor)
    g = base * (1.0 - 0.10 * sw_factor)
    b = base * (1.0 + 0.22 * sw_factor) + 0.015 * shadow_w

    # Preserve warm amber streetlights & golden window highlights
    r = r + (x * 1.14 - r) * hi_w
    g = g + (x * 0.96 - g) * hi_w
    b = b + (x * 0.72 - b) * hi_w

    s = float(np.clip(strength, 0.0, 1.0))
    r = np.clip(x * (1.0 - s) + np.clip(r, 0.0, 1.0) * s, 0.0, 1.0)
    g = np.clip(x * (1.0 - s) + np.clip(g, 0.0, 1.0) * s, 0.0, 1.0)
    b = np.clip(x * (1.0 - s) + np.clip(b, 0.0, 1.0) * s, 0.0, 1.0)

    lut = np.empty((1, 256, 3), dtype=np.uint8)
    lut[0, :, 0] = (r * 255.0 + 0.5).astype(np.uint8)
    lut[0, :, 1] = (g * 255.0 + 0.5).astype(np.uint8)
    lut[0, :, 2] = (b * 255.0 + 0.5).astype(np.uint8)
    _GRADE_LUT_CACHE[key] = lut
    return lut


def apply_night_grade(frame_rgb: np.ndarray, strength: float = 0.72) -> np.ndarray:
    """Apply fast SIMD uint8-LUT dark moody deep-blue night grade + warm amber highlights + vignette.

    Runs in ~6-10ms per 1080p frame on pure CPU.
    """
    s = float(np.clip(strength, 0.0, 1.0))
    if s <= 1e-4:
        return frame_rgb.copy()

    h, w = frame_rgb.shape[:2]
    sample = frame_rgb[::16, ::16]
    mean_luma = (
        0.2126 * float(np.mean(sample[:, :, 0]))
        + 0.7152 * float(np.mean(sample[:, :, 1]))
        + 0.0722 * float(np.mean(sample[:, :, 2]))
    ) * (1.0 / 255.0)

    target_mean = 0.165
    if mean_luma > target_mean:
        gamma = float(np.clip(1.0 + (mean_luma - target_mean) * 3.1, 1.15, 2.55))
        gain = float(np.clip(0.82 - (mean_luma - target_mean) * 0.55, 0.48, 0.85))
    else:
        gamma = 1.12
        gain = 0.86

    lut = _get_night_grade_lut(gamma, gain, s)
    graded = cv2.LUT(frame_rgb, lut)

    vig = _get_vignette_u8(h, w)
    vignetted = cv2.multiply(graded, vig, scale=1.0 / 255.0)
    if s >= 0.95:
        return vignetted
    return cv2.addWeighted(vignetted, s, graded, 1.0 - s, 0.0)


def apply_bloom(
    overlay_rgba: np.ndarray,
    threshold: float = 0.44,
    intensity: float = 0.92,
    vis_mask_u8: Optional[np.ndarray] = None,
    content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> np.ndarray:
    """Compute ultra-fast quarter-res multi-scale OpenCV Gaussian bloom/halation on bright RGBA pixels.

    When `vis_mask_u8` (`255` = visible, `0` = occluded by foreground object or outside content_box)
    is provided:
      - Hidden voxels do not emit bloom, keeping foreground subjects' faces & bodies crisp.
      - Allows a subtle photographic 28% optical edge light-wrap along the ~6px silhouette border
        of foreground occluders (strictly inside `content_box`, zero pillarbox bleed!), so a giant
        glowing Christmas tree standing behind a person visibly backlights their hair & shoulders!
    Returns `(H, W, 3)` uint8 additive glow RGB buffer (~4-6ms @ 1080p on pure CPU).
    """
    h, w = overlay_rgba.shape[:2]
    if intensity <= 1e-4 or overlay_rgba is None or overlay_rgba.size == 0:
        return np.zeros((h, w, 3), dtype=np.uint8)

    w4, h4 = max(16, w // 4), max(16, h // 4)
    w12, h12 = max(8, w // 12), max(8, h // 12)
    ov4 = cv2.resize(overlay_rgba, (w4, h4), interpolation=cv2.INTER_LINEAR)

    rgb4 = ov4[:, :, :3].astype(np.float32) * (1.0 / 255.0)
    a4 = ov4[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
    if vis_mask_u8 is not None and vis_mask_u8.shape[:2] == (h, w):
        v4 = cv2.resize(vis_mask_u8, (w4, h4), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
        a4 = a4 * v4[:, :, None]
    premul4 = rgb4 * a4

    luma4 = 0.2126 * premul4[:, :, 0] + 0.7152 * premul4[:, :, 1] + 0.0722 * premul4[:, :, 2]
    knee = max(0.05, 1.0 - float(threshold))
    bw4 = np.clip((luma4 - float(threshold)) * (1.0 / knee), 0.0, 1.0)
    bright4 = premul4 * (bw4 * bw4)[:, :, None]

    b4 = cv2.GaussianBlur(bright4, (0, 0), sigmaX=5.4, sigmaY=5.4)
    b12 = cv2.resize(b4, (w12, h12), interpolation=cv2.INTER_LINEAR)
    b12 = cv2.GaussianBlur(b12, (0, 0), sigmaX=7.0, sigmaY=7.0)

    glow4 = b4 * 0.76 + cv2.resize(b12, (w4, h4), interpolation=cv2.INTER_LINEAR) * 0.68
    glow4 *= float(intensity)
    np.clip(glow4, 0.0, 1.0, out=glow4)
    glow4_u8 = (glow4 * 255.0 + 0.5).astype(np.uint8)
    glow_full = cv2.resize(glow4_u8, (w, h), interpolation=cv2.INTER_LINEAR)
    if vis_mask_u8 is not None and vis_mask_u8.shape[:2] == (h, w):
        # Optical backlight rim wrap (~30% warm edge spill onto 4-10px boundary of foreground subject)
        blur_v = cv2.GaussianBlur(vis_mask_u8, (0, 0), sigmaX=max(2.5, min(w, h) * 0.0055))
        rim_wrap = cv2.subtract(blur_v, vis_mask_u8)
        eff_vis = cv2.addWeighted(vis_mask_u8, 1.0, rim_wrap, 0.42, 0.0)
        # Strictly zero outside active content_box so bloom NEVER leaks onto pillarbox/letterbox margins!
        cx0, cy0, cx1, cy1 = content_box
        if cx0 > 0.001 or cy0 > 0.001 or cx1 < 0.999 or cy1 < 0.999:
            bx0 = max(0, min(w - 1, int(round(cx0 * w))))
            by0 = max(0, min(h - 1, int(round(cy0 * h))))
            bx1 = max(bx0 + 1, min(w, int(round(cx1 * w))))
            by1 = max(by0 + 1, min(h, int(round(cy1 * h))))
            c_clip = np.zeros_like(eff_vis)
            c_clip[by0:by1, bx0:bx1] = eff_vis[by0:by1, bx0:bx1]
            eff_vis = c_clip
        vis3 = cv2.cvtColor(eff_vis, cv2.COLOR_GRAY2RGB)
        glow_full = cv2.multiply(glow_full, vis3, scale=1.0 / 255.0)
    return glow_full


def _alpha_bbox(alpha_u8: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Fast tight bounding box `(y0, y1, x0, x1)` of non-zero pixels in a 2D uint8 alpha mask."""
    rows_coarse = np.any(alpha_u8[::4, ::4], axis=1)
    if not np.any(rows_coarse):
        if not np.any(alpha_u8):
            return None
        ys = np.flatnonzero(np.any(alpha_u8, axis=1))
        xs = np.flatnonzero(np.any(alpha_u8, axis=0))
        return int(ys[0]), int(ys[-1]) + 1, int(xs[0]), int(xs[-1]) + 1
    h, w = alpha_u8.shape
    ry = np.flatnonzero(rows_coarse)
    y0 = max(0, int(ry[0]) * 4 - 4)
    y1 = min(h, int(ry[-1]) * 4 + 5)
    cols = np.flatnonzero(np.any(alpha_u8[y0:y1, ::2], axis=0))
    if len(cols) == 0:
        return None
    x0 = max(0, int(cols[0]) * 2 - 2)
    x1 = min(w, int(cols[-1]) * 2 + 3)
    return y0, y1, x0, x1


def composite_scene_frame(
    graded_bg_rgb: np.ndarray,
    overlay_rgba: np.ndarray,
    reflection_rgba: np.ndarray,
    bloom_intensity: float = 0.90,
    occlusion_mask: Optional[np.ndarray] = None,
    content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> np.ndarray:
    """Fast ROI + SIMD uint8 composite of wet-ground reflection, 3D voxel overlay, and bloom.

    Features:
      - Adaptive bright-wall ambient separation halo directly behind the tree (strictly masked by
        `1 - occlusion_mask` so foreground subjects are 100% untouched) so trees pop boldly off
        white indoor walls & bright daylight rooms.
      - Subtle optical golden rim light-wrap along foreground occluder silhouette edges.
    """
    out = graded_bg_rgb.copy()
    h, w = out.shape[:2]

    vis_u8: Optional[np.ndarray] = None
    if occlusion_mask is not None and occlusion_mask.size > 0:
        om = (
            cv2.resize(occlusion_mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
            if occlusion_mask.shape[:2] != (h, w)
            else occlusion_mask
        )
        if float(np.max(om)) > 0.005:
            vis_u8 = np.clip((1.0 - om) * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)

    # 1. Wet-ground mirrored reflection & bounce light via SIMD uint8 screen+add inside tight ROI
    if reflection_rgba is not None and reflection_rgba.size > 0:
        r_a_full = reflection_rgba[:, :, 3]
        rbbox = _alpha_bbox(r_a_full)
        if rbbox is not None:
            y0, y1, x0, x1 = rbbox
            bg_roi = out[y0:y1, x0:x1]
            r_rgb = reflection_rgba[y0:y1, x0:x1, :3]
            r_a_roi = r_a_full[y0:y1, x0:x1]
            if vis_u8 is not None:
                r_a_roi = cv2.multiply(r_a_roi, vis_u8[y0:y1, x0:x1], scale=1.0 / 255.0)
            r_a3 = cv2.cvtColor(r_a_roi, cv2.COLOR_GRAY2RGB)
            refl = cv2.multiply(r_rgb, r_a3, scale=0.92 / 255.0)
            inv_bg = cv2.bitwise_not(bg_roi)
            screen_add = cv2.multiply(inv_bg, refl, scale=0.88 / 255.0)
            out[y0:y1, x0:x1] = cv2.addWeighted(cv2.add(bg_roi, screen_add), 1.0, refl, 0.14, 0.0)

    # 2. Alpha-composite crisp 3D voxel geometry, HUD boxes, particles, strips, comets inside tight ROI
    if overlay_rgba is not None and overlay_rgba.size > 0:
        o_a_full = overlay_rgba[:, :, 3]
        obbox = _alpha_bbox(o_a_full)
        if obbox is not None:
            y0, y1, x0, x1 = obbox
            o_a_roi = o_a_full[y0:y1, x0:x1]
            if vis_u8 is not None:
                o_a_roi = cv2.multiply(o_a_roi, vis_u8[y0:y1, x0:x1], scale=1.0 / 255.0)

            # 2a. Bright-background ambient depth halo behind tree silhouette (makes tree POP on white indoor walls!)
            pad_h = max(14, min(42, int(round(min(h, w) * 0.028))))
            hy0, hy1 = max(0, y0 - pad_h), min(h, y1 + pad_h)
            hx0, hx1 = max(0, x0 - pad_h), min(w, x1 + pad_h)
            bg_h_roi = out[hy0:hy1, hx0:hx1]
            mean_bg_luma = float(np.mean(bg_h_roi[::4, ::4])) * (1.0 / 255.0)
            if mean_bg_luma > 0.42:
                # Smooth localized contact/depth darkening strictly behind visible tree pixels (0% on foreground people)
                # Stronger subtle halo on bright white indoor walls so tree + crown star pop off cleanly!
                halo_strength = float(np.clip((mean_bg_luma - 0.42) * 0.65, 0.0, 0.34))
                if halo_strength > 0.015:
                    a_pad = np.zeros((hy1 - hy0, hx1 - hx0), dtype=np.uint8)
                    a_pad[y0 - hy0 : y1 - hy0, x0 - hx0 : x1 - hx0] = o_a_roi
                    # Quarter-res fast blur for soft natural wall/room depth shadow
                    hw_s = max(8, (hx1 - hx0) // 4)
                    hh_s = max(8, (hy1 - hy0) // 4)
                    a_s = cv2.resize(a_pad, (hw_s, hh_s), interpolation=cv2.INTER_AREA)
                    a_s = cv2.GaussianBlur(a_s, (0, 0), sigmaX=max(2.8, pad_h * 0.32))
                    a_blur = cv2.resize(a_s, (hx1 - hx0, hy1 - hy0), interpolation=cv2.INTER_LINEAR)
                    if vis_u8 is not None:
                        a_blur = cv2.multiply(a_blur, vis_u8[hy0:hy1, hx0:hx1], scale=1.0 / 255.0)
                    # Darken factor in [1 - halo_strength .. 1.0]
                    atten = np.clip(255.0 - a_blur.astype(np.float32) * halo_strength, 145.0, 255.0).astype(np.uint8)
                    atten3 = cv2.cvtColor(atten, cv2.COLOR_GRAY2RGB)
                    out[hy0:hy1, hx0:hx1] = cv2.multiply(bg_h_roi, atten3, scale=1.0 / 255.0)

            bg_roi = out[y0:y1, x0:x1].astype(np.uint16)
            o_rgb = overlay_rgba[y0:y1, x0:x1, :3].astype(np.uint16)
            a16 = o_a_roi[:, :, None].astype(np.uint16)
            inv_a16 = 255 - a16
            out[y0:y1, x0:x1] = ((bg_roi * inv_a16 + o_rgb * a16 + 127) // 255).astype(np.uint8)

            # 3. Quarter-res multi-scale luminous bloom/halation via SIMD uint8 screen+add
            if bloom_intensity > 1e-4:
                glow_u8 = apply_bloom(
                    overlay_rgba,
                    threshold=0.43,
                    intensity=bloom_intensity,
                    vis_mask_u8=vis_u8,
                    content_box=content_box,
                )
                inv_out = cv2.bitwise_not(out)
                screen_glow = cv2.multiply(inv_out, glow_u8, scale=0.92 / 255.0)
                out = cv2.addWeighted(cv2.add(out, screen_glow), 1.0, glow_u8, 0.22, 0.0)

    return out


class VideoWriter:
    """Context manager streaming raw RGB24 frames into FFmpeg H.264 (yuv420p, faststart)."""

    def __init__(
        self,
        out_path: str,
        width: int,
        height: int,
        fps: int,
        ffmpeg: str,
        crf: int = 18,
        preset: str = "medium",
    ) -> None:
        self.out_path = str(out_path)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.ffmpeg = ffmpeg
        self.crf = int(crf)
        self.preset = preset
        self._proc: Optional[subprocess.Popen] = None
        self.frames_written = 0

    def __enter__(self) -> "VideoWriter":
        Path(self.out_path).parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            self.ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            self.preset,
            "-crf",
            str(self.crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            self.out_path,
        ]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        return self

    def write(self, frame_rgb: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("VideoWriter is not open. Use inside a `with` block.")
        if frame_rgb.shape != (self.height, self.width, 3) or frame_rgb.dtype != np.uint8:
            raise ValueError(
                f"Expected uint8 RGB frame ({self.height}, {self.width}, 3), got {frame_rgb.shape} {frame_rgb.dtype}"
            )
        if not frame_rgb.flags["C_CONTIGUOUS"]:
            frame_rgb = np.ascontiguousarray(frame_rgb)
        self._proc.stdin.write(frame_rgb.tobytes())
        self.frames_written += 1

    def close(self) -> None:
        if self._proc is None:
            return
        proc = self._proc
        self._proc = None
        try:
            if proc.stdin:
                proc.stdin.close()
        except Exception:
            pass
        err_text = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        if ret != 0:
            raise RuntimeError(f"FFmpeg video encoding failed (exit {ret}):\n{err_text}")

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if exc_type is not None and self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
            except Exception:
                pass
            self._proc.wait()
            self._proc = None
            return
        self.close()


def mux_audio(
    video_only_mp4: str,
    audio_path: Optional[str],
    out_mp4: str,
    ffmpeg: str,
) -> None:
    """Mux video-only MP4 with an optional audio track into final faststart H.264+AAC MP4."""
    v_path = Path(video_only_mp4).resolve()
    o_path = Path(out_mp4).resolve()
    o_path.parent.mkdir(parents=True, exist_ok=True)

    if not audio_path or not Path(audio_path).is_file():
        if v_path != o_path:
            shutil.copy2(v_path, o_path)
        return

    a_path = Path(audio_path).resolve()
    use_copy = a_path.suffix.lower() in (".m4a", ".aac")

    def _run_mux(copy_audio: bool) -> subprocess.CompletedProcess:
        cmd = [
            ffmpeg,
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(v_path),
            "-i",
            str(a_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "copy",
        ]
        if copy_audio:
            cmd += ["-c:a", "copy"]
        else:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-ar", "44100", "-ac", "2"]
        cmd += ["-shortest", "-movflags", "+faststart", str(o_path)]
        return subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    res = _run_mux(copy_audio=use_copy)
    if res.returncode != 0 and use_copy:
        res = _run_mux(copy_audio=False)
    if res.returncode != 0:
        err = res.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"FFmpeg audio mux failed (exit {res.returncode}):\n{err}")
