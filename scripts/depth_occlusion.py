"""Pure-CPU offline monocular depth, horizontal plane detection, and 3D foreground occlusion
for `voxel-vibe-christmas`.

Uses bundled offline Apache-2.0 ONNX models (zero network calls, zero disk writes at runtime):
  - `assets/depth-anything-v2-small.onnx.part0..4` (FP16 Depth Anything V2 Small, ~165ms/frame CPU)
  - `assets/pphumanseg.onnx` (PP-HumanSeg V2 portrait/body matte, ~4ms/frame CPU)

Supports `onnxruntime` (CPUExecutionProvider) with automatic `cv2.dnn` fallback, and degrades
gracefully to geometry-only heuristics if neither backend can load a model.
"""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np

try:
    import onnxruntime as ort
except Exception:
    ort = None  # type: ignore[assignment]

ASSETS_DIR = Path(__file__).resolve().parent.parent / "assets"
BUNDLED_DEPTH_FP16_SHA256 = "9fbdc0ba8a0eeef6642dac9f73dd613096572852f67c6363e39182e7f2230b22"


def _guided_refine(rgb: np.ndarray, mask: np.ndarray, radius: int = 8, eps: float = 1e-3) -> np.ndarray:
    """Fast edge-preserving guided filter (pure OpenCV boxFilter) for crisp hair/shoulder occlusion seams."""
    h, w = rgb.shape[:2]
    # Run guided filter at compact working res for speed (~2ms) then upsample
    work_w = min(480, w)
    work_h = max(32, int(round(work_w * h / max(1, w))))
    I = cv2.cvtColor(cv2.resize(rgb, (work_w, work_h), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    p = cv2.resize(mask.astype(np.float32), (work_w, work_h), interpolation=cv2.INTER_LINEAR)
    k = (2 * radius + 1, 2 * radius + 1)
    mean_I = cv2.boxFilter(I, cv2.CV_32F, k)
    mean_p = cv2.boxFilter(p, cv2.CV_32F, k)
    corr_I = cv2.boxFilter(I * I, cv2.CV_32F, k)
    corr_Ip = cv2.boxFilter(I * p, cv2.CV_32F, k)
    var_I = np.maximum(0.0, corr_I - mean_I * mean_I)
    cov_Ip = corr_Ip - mean_I * mean_p
    a = cov_Ip / (var_I + eps)
    b = mean_p - a * mean_I
    mean_a = cv2.boxFilter(a, cv2.CV_32F, k)
    mean_b = cv2.boxFilter(b, cv2.CV_32F, k)
    q = np.clip(mean_a * I + mean_b, 0.0, 1.0)
    if (work_w, work_h) != (w, h):
        q = cv2.resize(q, (w, h), interpolation=cv2.INTER_LINEAR)
    return np.clip(q, 0.0, 1.0).astype(np.float32)


def _smoothstep_arr(edge0: float | np.ndarray, edge1: float | np.ndarray, x: np.ndarray) -> np.ndarray:
    denom = np.maximum(edge1 - edge0, 1e-5)
    t = np.clip((x - edge0) / denom, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


class _OnnxRunner:
    """Unified CPU ONNX runner: uses `onnxruntime` if available, else falls back natively to `cv2.dnn`."""

    def __init__(self, model_source: Path | bytes, threads: int = 6, allow_cv2_dnn: bool = True):
        self.backend: Optional[str] = None
        self.ort_sess = None
        self.in_name: str = ""
        self.out_names: list[str] = []
        self.fixed_hw: Optional[tuple[int, int]] = None
        self.cv_net = None

        is_bytes = isinstance(model_source, (bytes, bytearray, memoryview))
        if not is_bytes and not Path(model_source).is_file():
            return

        if ort is not None:
            try:
                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                opts.intra_op_num_threads = min(os.cpu_count() or 1, threads)
                src_arg = bytes(model_source) if is_bytes else str(model_source)
                self.ort_sess = ort.InferenceSession(src_arg, opts, providers=["CPUExecutionProvider"])
                inp = self.ort_sess.get_inputs()[0]
                self.in_name = inp.name
                self.out_names = [o.name for o in self.ort_sess.get_outputs()]
                if len(inp.shape) == 4 and isinstance(inp.shape[2], int) and isinstance(inp.shape[3], int):
                    self.fixed_hw = (int(inp.shape[2]), int(inp.shape[3]))
                self.backend = "ort"
                return
            except Exception:
                self.ort_sess = None

        if allow_cv2_dnn:
            try:
                weights = (
                    np.frombuffer(model_source, dtype=np.uint8)
                    if is_bytes
                    else np.fromfile(Path(model_source), dtype=np.uint8)
                )
                net = cv2.dnn.readNetFromONNX(weights)
                self.cv_net = net
                self.out_names = list(net.getUnconnectedOutLayersNames())
                self.backend = "cv2"
            except Exception:
                self.cv_net = None

    @property
    def available(self) -> bool:
        return self.backend is not None

    def run(self, tensor: np.ndarray) -> list[np.ndarray]:
        arr = np.ascontiguousarray(tensor, dtype=np.float32)
        if self.backend == "ort" and self.ort_sess is not None:
            return list(self.ort_sess.run(self.out_names, {self.in_name: arr}))
        if self.backend == "cv2" and self.cv_net is not None:
            self.cv_net.setInput(arr)
            if len(self.out_names) > 1:
                outs = self.cv_net.forward(self.out_names)
                return list(outs) if isinstance(outs, (list, tuple)) else [outs]
            return [self.cv_net.forward()]
        return []


def _crop_to_content_box(
    rgb: np.ndarray,
    content_box: tuple[float, float, float, float],
) -> tuple[np.ndarray, int, int, int, int]:
    h, w = rgb.shape[:2]
    cx0, cy0, cx1, cy1 = content_box
    x0 = max(0, min(w - 2, int(round(cx0 * w))))
    y0 = max(0, min(h - 2, int(round(cy0 * h))))
    x1 = max(x0 + 2, min(w, int(round(cx1 * w))))
    y1 = max(y0 + 2, min(h, int(round(cy1 * h))))
    return rgb[y0:y1, x0:x1], x0, y0, x1, y1


class DepthOcclusionEngine:
    """Offline pure-CPU Depth Anything V2 + PP-HumanSeg V2 scene geometry & occlusion analyzer."""

    def __init__(self, assets_dir: Optional[Path | str] = None):
        self.assets_dir = Path(assets_dir) if assets_dir is not None else ASSETS_DIR
        self.depth_runner: Optional[_OnnxRunner] = None
        self.depth_hw: tuple[int, int] = (560, 420)
        self.human_runner: Optional[_OnnxRunner] = None
        self._load_models()

    def _load_models(self) -> None:
        # 1. Load Depth Anything V2 Small FP16 shards purely in memory (zero disk writes!)
        parts = sorted(self.assets_dir.glob("depth-anything-v2-small.onnx.part*"))
        if parts:
            try:
                raw = b"".join(p.read_bytes() for p in parts)
                if hashlib.sha256(raw).hexdigest() == BUNDLED_DEPTH_FP16_SHA256:
                    runner = _OnnxRunner(raw, threads=6, allow_cv2_dnn=False)
                    if runner.available:
                        self.depth_runner = runner
                        self.depth_hw = runner.fixed_hw or (560, 420)
            except Exception:
                self.depth_runner = None
        if self.depth_runner is None:
            single = self.assets_dir / "depth-anything-v2-small.onnx"
            if single.is_file():
                runner = _OnnxRunner(single, threads=6, allow_cv2_dnn=False)
                if runner.available:
                    self.depth_runner = runner
                    self.depth_hw = runner.fixed_hw or (560, 420)

        # 2. Load PP-HumanSeg V2 (6.1 MB; works on BOTH onnxruntime AND pure cv2.dnn!)
        hp = self.assets_dir / "pphumanseg.onnx"
        if hp.is_file():
            h_runner = _OnnxRunner(hp, threads=4, allow_cv2_dnn=True)
            if h_runner.available:
                self.human_runner = h_runner

    @property
    def depth_available(self) -> bool:
        return self.depth_runner is not None and self.depth_runner.available

    @property
    def human_available(self) -> bool:
        return self.human_runner is not None and self.human_runner.available

    def predict_depth(
        self,
        rgb: np.ndarray,
        content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    ) -> Optional[np.ndarray]:
        """Predict linear normalized inverse depth `D ∈ [0, 1]` (1.0 = closest, 0.0 = farthest).

        Runs strictly on the active unpadded `content_box` so pillarbox/letterbox bars never
        distort depth percentiles or plane gradients.
        """
        if not self.depth_available or self.depth_runner is None:
            return None
        h, w = rgb.shape[:2]
        crop, x0, y0, x1, y1 = _crop_to_content_box(rgb, content_box)
        ch, cw = crop.shape[:2]
        th, tw = self.depth_hw
        try:
            small = cv2.resize(crop, (tw, th), interpolation=cv2.INTER_AREA).astype(np.float32) * (1.0 / 255.0)
            norm = (small - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
                [0.229, 0.224, 0.225], dtype=np.float32
            )
            outs = self.depth_runner.run(norm.transpose(2, 0, 1)[None])
            if not outs:
                return None
            pred = outs[0].squeeze().astype(np.float32)
            if pred.ndim != 2 or not np.isfinite(pred).all():
                return None
            d_crop = cv2.resize(pred, (cw, ch), interpolation=cv2.INTER_CUBIC)
            lo, hi = np.percentile(d_crop, [2.0, 98.5])
            d_crop = np.clip((d_crop - lo) / max(float(hi - lo), 1e-5), 0.0, 1.0).astype(np.float32)
            if x0 == 0 and y0 == 0 and x1 == w and y1 == h:
                return d_crop
            full = np.zeros((h, w), dtype=np.float32)
            full[y0:y1, x0:x1] = d_crop
            return full
        except Exception:
            return None

    def predict_human_mask(
        self,
        rgb: np.ndarray,
        content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        refine: bool = True,
    ) -> np.ndarray:
        """Predict crisp studio human silhouette matte `H ∈ [0, 1]` inside `content_box` (~4ms CPU)."""
        h, w = rgb.shape[:2]
        if not self.human_available or self.human_runner is None:
            return np.zeros((h, w), dtype=np.float32)
        crop, x0, y0, x1, y1 = _crop_to_content_box(rgb, content_box)
        ch, cw = crop.shape[:2]
        try:
            small = cv2.resize(crop, (192, 192), interpolation=cv2.INTER_LINEAR).astype(np.float32) * (1.0 / 255.0)
            inp = ((small - 0.5) / 0.5).transpose(2, 0, 1)[None]
            outs = self.human_runner.run(inp)
            if not outs:
                return np.zeros((h, w), dtype=np.float32)
            out = outs[0][0]
            if out.min() >= -0.02 and out.max() <= 1.02:
                prob = out[1]
            else:
                logits = out - out.max(axis=0, keepdims=True)
                ex = np.exp(logits)
                prob = ex[1] / np.maximum(ex.sum(axis=0), 1e-6)
            mask_c = cv2.resize(prob.astype(np.float32), (cw, ch), interpolation=cv2.INTER_CUBIC)
            mask_c = np.clip(mask_c, 0.0, 1.0)
            if refine:
                mask_c = _guided_refine(crop, mask_c, radius=6, eps=2e-3)
            # Crisp studio curve removing background halo while preserving sunlit caps/hair/clothing
            mask_c = np.clip((mask_c - 0.18) / 0.46, 0.0, 1.0).astype(np.float32)
            if x0 == 0 and y0 == 0 and x1 == w and y1 == h:
                return mask_c
            full = np.zeros((h, w), dtype=np.float32)
            full[y0:y1, x0:x1] = mask_c
            return full
        except Exception:
            return np.zeros((h, w), dtype=np.float32)

    def analyze_scene(
        self,
        rgb: np.ndarray,
        content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
    ) -> dict[str, Any]:
        """Run full single-frame 3D depth + human matte + horizontal plane analysis."""
        depth_map = self.predict_depth(rgb, content_box=content_box)
        human_mask = self.predict_human_mask(rgb, content_box=content_box, refine=True)
        plane_map = compute_horizontal_plane_map(depth_map, human_mask, content_box=content_box)
        return {
            "depth_map": depth_map,
            "human_mask": human_mask,
            "plane_map": plane_map,
            "content_box": content_box,
        }

    def build_occlusion_mask(
        self,
        depth_map: Optional[np.ndarray],
        human_mask: Optional[np.ndarray],
        anchor_x: float,
        anchor_y: float,
        anchor_scale: float,
        content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        depth_margin: float = 0.055,
        out_hw: Optional[tuple[int, int]] = None,
        rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Compute per-pixel foreground occluder matte `occ ∈ [0, 1]` for a 3D tree at `(anchor_x, anchor_y)`.

        Pixels with `occ = 1.0` belong to real-world objects strictly CLOSER to the camera than the
        tree's ground anchor (foreground people, bags, benches, cars, railings, planters) — they
        stand cleanly IN FRONT OF the 3D tree, gifts, ribs, and reflection.
        Pixels outside `content_box` also get `occ = 1.0` so trees never bleed onto letterbox bars.
        """
        if out_hw is not None:
            h, w = out_hw
        elif depth_map is not None:
            h, w = depth_map.shape[:2]
        elif human_mask is not None:
            h, w = human_mask.shape[:2]
        else:
            return np.zeros((1, 1), dtype=np.float32)

        occ = np.zeros((h, w), dtype=np.float32)

        cx0, cy0, cx1, cy1 = content_box
        bx0 = max(0, min(w - 1, int(round(cx0 * w))))
        by0 = max(0, min(h - 1, int(round(cy0 * h))))
        bx1 = max(bx0 + 1, min(w, int(round(cx1 * w))))
        by1 = max(by0 + 1, min(h, int(round(cy1 * h))))

        if depth_map is None and human_mask is None:
            # Still clip strictly to content_box
            if bx0 > 0 or by0 > 0 or bx1 < w or by1 < h:
                clip_m = np.ones((h, w), dtype=np.float32)
                clip_m[by0:by1, bx0:bx1] = 0.0
                return clip_m
            return occ

        dm = (
            cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)
            if (depth_map is not None and depth_map.shape[:2] != (h, w))
            else depth_map
        )
        hm = (
            cv2.resize(human_mask, (w, h), interpolation=cv2.INTER_LINEAR)
            if (human_mask is not None and human_mask.shape[:2] != (h, w))
            else human_mask
        )

        ax_px = int(round(np.clip(anchor_x, 0.02, 0.98) * w))
        ay_px = int(round(np.clip(anchor_y, 0.02, 0.98) * h))

        # 1. Sample anchor ground-plane depth `d_base` and forward ground ramp slope `slope_y`
        d_base = 0.50
        slope_y = 0.0
        if dm is not None:
            rx = max(6, int(round(w * 0.032)))
            ry_up = max(4, int(round(h * 0.015)))
            ry_dn = max(5, int(round(h * 0.022)))
            px0 = max(bx0, ax_px - rx)
            px1 = min(bx1, ax_px + rx + 1)
            py0 = max(by0, ay_px - ry_up)
            py1 = min(by1, ay_px + ry_dn + 1)
            patch_d = dm[py0:py1, px0:px1]
            if hm is not None:
                patch_h = hm[py0:py1, px0:px1]
                valid = patch_h < 0.25
                if np.sum(valid) >= 12:
                    d_base = float(np.median(patch_d[valid]))
                elif patch_d.size > 0:
                    d_base = float(np.median(patch_d))
            elif patch_d.size > 0:
                d_base = float(np.median(patch_d))

            # Estimate local ground-plane linear inverse-depth ramp D(y) = d_base + slope_y * (y - anchor_y)
            # In projective geometry, inverse depth 1/Z on a flat horizontal floor is strictly linear in y!
            fy0 = max(by0, ay_px - max(4, int(round(h * 0.030))))
            fy1 = min(by1, ay_px + max(12, int(round(h * 0.140))))
            fpx0 = max(bx0, ax_px - max(10, int(round(w * 0.08))))
            fpx1 = min(bx1, ax_px + max(10, int(round(w * 0.08))) + 1)
            if fy1 > fy0 + 5 and fpx1 > fpx0 + 5:
                f_d = dm[fy0:fy1, fpx0:fpx1]
                f_valid = (hm[fy0:fy1, fpx0:fpx1] < 0.25) if hm is not None else np.ones_like(f_d, dtype=bool)
                ys_row = np.linspace(fy0 / float(max(1, h)), (fy1 - 1) / float(max(1, h)), fy1 - fy0, dtype=np.float32)
                row_y: list[float] = []
                row_d: list[float] = []
                for ri in range(fy1 - fy0):
                    v_row = f_valid[ri]
                    if int(np.sum(v_row)) >= 6:
                        row_y.append(float(ys_row[ri]))
                        row_d.append(float(np.median(f_d[ri, v_row])))
                if len(row_y) >= 4:
                    ry_arr = np.asarray(row_y, dtype=np.float32)
                    rd_arr = np.asarray(row_d, dtype=np.float32)
                    dy_arr = ry_arr - float(np.mean(ry_arr))
                    denom = float(np.sum(dy_arr * dy_arr))
                    if denom > 1e-5:
                        fit_slope = float(np.sum(dy_arr * (rd_arr - float(np.mean(rd_arr)))) / denom)
                        slope_y = float(np.clip(fit_slope, 0.0, 2.8))

            # 2. General 3D depth occluder (catches foreground benches, planters, bags, cars, railings, pillars!)
            yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
            # Above & at base: compare against d_base; below base: compare against linear ground ramp
            # (+ extra margin below base so flat foreground pavement never clips front gifts or reflections)
            below_dy = np.maximum(0.0, yy - float(anchor_y))
            d_ref = d_base + slope_y * below_dy + np.where(below_dy > 0.010, 0.038, 0.0).astype(np.float32)

            # Soft depth threshold -> only genuinely closer 3D foreground structures occlude
            occ_depth = _smoothstep_arr(d_ref + depth_margin, d_ref + depth_margin + 0.090, dm)

            # Remove tiny depth speckles and snap occluder boundaries crisply to RGB edges via guided filter!
            k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            occ_depth = cv2.morphologyEx(occ_depth, cv2.MORPH_OPEN, k3)
            if rgb is not None and rgb.shape[:2] == (h, w) and float(np.max(occ_depth)) > 0.05:
                occ_depth = _guided_refine(rgb, occ_depth, radius=6, eps=2.5e-3)
                occ_depth = np.clip((occ_depth - 0.16) / 0.72, 0.0, 1.0).astype(np.float32)
            else:
                occ_depth = cv2.GaussianBlur(occ_depth, (0, 0), sigmaX=max(1.2, min(w, h) * 0.0020))

            occ = np.maximum(occ, occ_depth)

        # 3. Razor-sharp PP-HumanSeg V2 foreground person occluder (hair/shoulder/bag/clothing studio seams!)
        # Guarantees dominant foreground subjects NEVER get blocked by branches, gifts, or bloom —
        # works reliably BOTH with Depth Anything V2 (onnxruntime) AND pure cv2.dnn fallback!
        if hm is not None and float(np.max(hm)) > 0.24:
            hm_bin = (hm > 0.24).astype(np.uint8)
            k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
            hm_bin = cv2.morphologyEx(hm_bin, cv2.MORPH_CLOSE, k_close)
            n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(hm_bin, connectivity=8)
            fg_human = np.zeros((h, w), dtype=np.float32)
            box_area = max(1, (bx1 - bx0) * (by1 - by0))
            box_y0_n = by0 / float(max(1, h))
            box_y1_n = by1 / float(max(1, h))
            box_h_n = max(0.15, box_y1_n - box_y0_n)
            min_area = max(100, int(0.0035 * box_area))
            for lbl in range(1, n_lbl):
                area = int(stats[lbl, cv2.CC_STAT_AREA])
                if area < min_area:
                    continue
                comp_mask = labels == lbl
                area_frac = area / float(box_area)
                py_bottom = (int(stats[lbl, cv2.CC_STAT_TOP]) + int(stats[lbl, cv2.CC_STAT_HEIGHT])) / float(max(1, h))
                touches_bottom = py_bottom >= box_y1_n - 0.045 * box_h_n
                is_hero_fg = area_frac >= 0.025 and (
                    touches_bottom or py_bottom >= box_y0_n + 0.65 * box_h_n
                )
                is_fg_person = False
                if dm is not None:
                    d_vals = dm[comp_mask]
                    d_person = float(np.percentile(d_vals, 68))
                    # 1. Strictly closer in 3D depth
                    if d_person > d_base + 0.015:
                        is_fg_person = True
                    # 2. Stands lower/closer in foreground with matching or closer depth
                    elif py_bottom > anchor_y + 0.020 and d_person >= d_base - 0.030:
                        is_fg_person = True
                    # 3. Dominant foreground subject safety net: keep main subject cleanly in front of stray branches
                    elif is_hero_fg and (touches_bottom or (d_person >= d_base - 0.070 and py_bottom >= anchor_y - 0.050)):
                        is_fg_person = True
                else:
                    # Pure cv2.dnn fallback (no depth map): protect foreground & dominant portrait subjects
                    if py_bottom > anchor_y + 0.015:
                        is_fg_person = True
                    elif touches_bottom and area_frac >= 0.015:
                        is_fg_person = True
                    elif is_hero_fg and py_bottom >= anchor_y - 0.060:
                        is_fg_person = True

                if is_fg_person:
                    # Dilate component mask slightly to capture full guided soft hair/sleeve alpha from `hm`
                    comp_u8 = comp_mask.astype(np.uint8)
                    comp_dil = cv2.dilate(comp_u8, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                    fg_human = np.maximum(fg_human, hm * comp_dil.astype(np.float32))

            # Crisp foreground human silhouette dominates blurry depth halo around people
            occ = np.maximum(occ, fg_human)

        # 4. Clip strictly to active content_box (prevents any bleed onto pillarbox/letterbox margins!)
        if bx0 > 0 or by0 > 0 or bx1 < w or by1 < h:
            out_pad = np.ones((h, w), dtype=np.float32)
            out_pad[by0:by1, bx0:bx1] = occ[by0:by1, bx0:bx1]
            occ = out_pad

        return np.clip(occ, 0.0, 1.0).astype(np.float32)


def compute_horizontal_plane_map(
    depth_map: Optional[np.ndarray],
    human_mask: Optional[np.ndarray] = None,
    content_box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
) -> Optional[np.ndarray]:
    """Identify true 3D horizontal ground/floor/walkway/tabletop planes directly from inverse depth `D`.

    Physics of a horizontal plane in inverse-depth space `D(x, y) ∝ 1/Z`:
      - Positive downward slope `∂D/∂y > 0` (closer toward bottom of frame)
      - Horizontally flat `|∂D/∂x| ≈ 0` (uniform depth left-to-right across the plane)
      - Smooth continuous ramp `|∂²D/∂y²| ≈ 0` (excludes step edges, walls, curbs, people)
      - Strictly excludes foreground human bodies (`human_mask`) and far sky (`D < 0.08`)
    """
    if depth_map is None or depth_map.size == 0:
        return None
    h, w = depth_map.shape[:2]
    aw = 240
    ah = max(60, int(round(aw * h / max(1, w))))
    d_small = cv2.resize(depth_map.astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA)
    d_smooth = cv2.GaussianBlur(d_small, (9, 9), 0)

    # Normalized directional derivatives (in depth-units per full frame span)
    gx = cv2.Sobel(d_smooth, cv2.CV_32F, 1, 0, ksize=3) * (aw / 8.0)
    gy = cv2.Sobel(d_smooth, cv2.CV_32F, 0, 1, ksize=3) * (ah / 8.0)
    g2y = np.abs(cv2.Sobel(gy, cv2.CV_32F, 0, 1, ksize=3)) * (ah / 8.0)

    # Horizontal ground plane criteria:
    # 1. Positive downward slope (receding floor has gy ~ 0.35..2.8; vertical wall has gy ~ 0)
    slope_score = _smoothstep_arr(0.16, 0.55, gy) * (1.0 - _smoothstep_arr(3.4, 5.8, gy))
    # 2. Horizontal flatness (low |gx| relative to gy)
    horiz_flat = 1.0 - _smoothstep_arr(0.35, 1.45, np.abs(gx))
    # 3. Ramp continuity (low curvature |d2D/dy2|, rejects sharp wall-floor seams & object boundaries)
    ramp_smooth = 1.0 - _smoothstep_arr(2.5, 11.0, g2y)
    # 4. Valid depth range (not infinitely far sky, not extreme nose-to-lens blocker)
    depth_valid = _smoothstep_arr(0.08, 0.18, d_smooth) * (1.0 - _smoothstep_arr(0.92, 0.99, d_smooth))

    plane = slope_score * (0.55 + 0.45 * horiz_flat) * (0.45 + 0.55 * ramp_smooth) * depth_valid

    # Exclude foreground people from being mistaken for horizontal ground!
    if human_mask is not None and human_mask.size > 0:
        h_small = cv2.resize(human_mask.astype(np.float32), (aw, ah), interpolation=cv2.INTER_AREA)
        plane *= np.clip(1.0 - h_small * 1.4, 0.0, 1.0)

    # Zero outside active content_box
    cx0, cy0, cx1, cy1 = content_box
    bx0 = max(0, int(round(cx0 * aw)))
    by0 = max(0, int(round(cy0 * ah)))
    bx1 = min(aw, int(round(cx1 * aw)))
    by1 = min(ah, int(round(cy1 * ah)))
    mask_box = np.zeros((ah, aw), dtype=np.float32)
    if bx1 > bx0 and by1 > by0:
        mask_box[by0:by1, bx0:bx1] = 1.0
    plane *= mask_box

    plane = cv2.GaussianBlur(plane, (7, 7), 0)
    return cv2.resize(plane, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32)


# Shared module-level lazy singleton so multiple scenes reuse the loaded ONNX sessions (~0ms reload!)
_SHARED_ENGINE: Optional[DepthOcclusionEngine] = None


def get_depth_engine(assets_dir: Optional[Path | str] = None) -> DepthOcclusionEngine:
    global _SHARED_ENGINE
    if _SHARED_ENGINE is None:
        _SHARED_ENGINE = DepthOcclusionEngine(assets_dir=assets_dir)
    return _SHARED_ENGINE
