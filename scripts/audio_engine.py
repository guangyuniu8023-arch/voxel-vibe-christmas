"""Audio beat detection (zero-librosa / zero-SciPy pure-NumPy STFT), festive procedural SFX synthesis,
and synchronized soundtrack preparation for `voxel-vibe-christmas`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Optional
import wave

import numpy as np

from config_schema import RenderConfig, reference_slice_offset


def _np_stft_mag(samples: np.ndarray, fs: int, nperseg: int = 1024, hop: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Hann-windowed STFT magnitude (replaces `scipy.signal.stft`)."""
    sig = np.asarray(samples, dtype=np.float32)
    pad = nperseg // 2
    padded = np.pad(sig, (pad, pad), mode="constant")
    n_frames = max(1, 1 + (len(padded) - nperseg) // hop)
    idx = np.arange(nperseg, dtype=np.int64)[None, :] + (np.arange(n_frames, dtype=np.int64) * hop)[:, None]
    idx = np.clip(idx, 0, max(0, len(padded) - 1))
    win = np.hanning(nperseg).astype(np.float32)
    frames = padded[idx] * win[None, :]
    spec = np.abs(np.fft.rfft(frames, axis=1)).T.astype(np.float32)
    times = (np.arange(n_frames, dtype=np.float64) * hop) / float(fs)
    return times, spec


def _np_find_peaks(x: np.ndarray, height: float = 0.0, distance: int = 1) -> np.ndarray:
    """Pure-NumPy local-maximum peak finder with minimum spacing (replaces `scipy.signal.find_peaks`)."""
    arr = np.asarray(x, dtype=np.float64)
    n = len(arr)
    if n < 3:
        return np.empty(0, dtype=np.int64)
    cand = np.flatnonzero((arr[1:-1] >= arr[:-2]) & (arr[1:-1] > arr[2:]) & (arr[1:-1] >= height)) + 1
    if len(cand) == 0:
        return np.empty(0, dtype=np.int64)
    dist = max(1, int(distance))
    order = cand[np.argsort(arr[cand])[::-1]]
    keep = np.ones(n, dtype=bool)
    picked: list[int] = []
    for p in order:
        if keep[p]:
            picked.append(int(p))
            lo = max(0, int(p) - dist + 1)
            hi = min(n, int(p) + dist)
            keep[lo:hi] = False
    picked.sort()
    return np.asarray(picked, dtype=np.int64)


def _np_butter_lowpass(samples: np.ndarray, fs: int, cutoff_hz: float, order: int = 4) -> np.ndarray:
    """Pure-NumPy zero-phase Butterworth lowpass via rFFT (replaces `scipy.signal.butter` + `sosfilt`)."""
    sig = np.asarray(samples, dtype=np.float32)
    if len(sig) < 8:
        return sig.copy()
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / float(fs))
    ratio = freqs / max(1e-3, float(cutoff_hz))
    resp = (1.0 / np.sqrt(1.0 + np.power(ratio, 2 * order))).astype(np.float32)
    return np.fft.irfft(np.fft.rfft(sig) * resp, n=len(sig)).astype(np.float32)


def _np_butter_bandpass(samples: np.ndarray, fs: int, lo_hz: float, hi_hz: float, order: int = 2) -> np.ndarray:
    """Pure-NumPy Butterworth bandpass via rFFT (replaces `scipy.signal.butter` + `sosfilt`)."""
    sig = np.asarray(samples, dtype=np.float32)
    if len(sig) < 8:
        return sig.copy()
    freqs = np.fft.rfftfreq(len(sig), d=1.0 / float(fs))
    lp = 1.0 / np.sqrt(1.0 + np.power(freqs / max(1e-3, float(hi_hz)), 2 * order))
    hp = 1.0 / np.sqrt(1.0 + np.power(max(1e-3, float(lo_hz)) / np.maximum(freqs, 1e-3), 2 * order))
    resp = (lp * hp).astype(np.float32)
    resp[0] = 0.0
    return np.fft.irfft(np.fft.rfft(sig) * resp, n=len(sig)).astype(np.float32)


def load_reference_beats(assets_dir: str) -> dict:
    """Load bundled `reference_beats.json` from skill `assets/` directory."""
    p = Path(assets_dir) / "reference_beats.json"
    if not p.is_file():
        raise FileNotFoundError(f"Bundled reference_beats.json not found at {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _decode_audio_mono_f32(audio_path: str, ffmpeg: str, sample_rate: int = 22050) -> np.ndarray:
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(Path(audio_path).expanduser().resolve()),
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-",
    ]
    proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace")
        raise RuntimeError(f"Failed to decode audio {audio_path}:\n{err}")
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def detect_beats(audio_path: str, ffmpeg: str, target_duration: float) -> dict:
    """Analyze any audio/video soundtrack using pure NumPy/SciPy STFT spectral flux + autocorrelation.

    Returns dict with `bpm`, `duration`, `beats`, `half_beats`, `onsets`, `energy_step_sec`,
    `energy_curve`, and `bass_curve`. Zero `librosa` dependency.
    """
    sr = 22050
    samples = _decode_audio_mono_f32(audio_path, ffmpeg, sample_rate=sr)
    src_dur = len(samples) / float(sr)
    out_dur = max(1.0, float(target_duration) if target_duration > 0 else src_dur)

    # STFT spectral flux onset envelope (pure NumPy)
    nperseg = 1024
    hop = 256
    times, mag = _np_stft_mag(samples, fs=sr, nperseg=nperseg, hop=hop)
    log_mag = np.log1p(10.0 * mag)
    flux = np.maximum(0.0, np.diff(log_mag, axis=1, prepend=log_mag[:, :1]))
    onset_env = np.mean(flux, axis=0).astype(np.float64)

    # Normalize & smooth baseline removal
    if len(onset_env) > 9:
        kernel = np.ones(9, dtype=np.float64) / 9.0
        local_mean = np.convolve(onset_env, kernel, mode="same")
        onset_env = np.maximum(0.0, onset_env - local_mean * 0.72)
    env_max = float(np.percentile(onset_env, 99.0)) + 1e-8
    onset_norm = np.clip(onset_env / env_max, 0.0, 1.5)

    # Autocorrelation BPM search across [85, 175] BPM with gentle tempo prior
    frame_rate = sr / float(hop)
    min_lag = max(1, int(round(frame_rate * 60.0 / 175.0)))
    max_lag = min(len(onset_norm) - 2, int(round(frame_rate * 60.0 / 85.0)))

    bpm = 128.0
    if max_lag > min_lag + 2:
        centered = onset_norm - float(np.mean(onset_norm))
        ac = np.correlate(centered, centered, mode="full")[len(centered) - 1 :]
        lags = np.arange(min_lag, max_lag + 1)
        bpms = 60.0 * frame_rate / lags.astype(np.float64)
        # Perceptual prior favoring lively 115..155 BPM dance/festive tracks
        prior = np.exp(-0.5 * ((np.log2(bpms / 132.0)) / 0.42) ** 2)
        scores = np.maximum(0.0, ac[lags]) * prior
        best_i = int(np.argmax(scores))
        # Parabolic refinement around peak lag
        lag_f = float(lags[best_i])
        if 0 < best_i < len(scores) - 1:
            y0, y1, y2 = scores[best_i - 1], scores[best_i], scores[best_i + 1]
            denom = (y0 - 2.0 * y1 + y2)
            if abs(denom) > 1e-12:
                lag_f += 0.5 * (y0 - y2) / denom
        bpm = float(np.clip(60.0 * frame_rate / max(1.0, lag_f), 85.0, 175.0))

    # Extract strong onset peaks
    min_peak_dist = max(2, int(round(frame_rate * 0.14)))
    peak_idxs = _np_find_peaks(onset_norm, height=0.22, distance=min_peak_dist)
    onsets = [round(float(times[i]), 4) for i in peak_idxs if times[i] <= out_dur]

    # Phase-align regular beat grid to onset strength envelope
    beat_period = 60.0 / bpm
    best_phase = 0.0
    best_score = -1.0
    env_times = times
    for ph in np.linspace(0.0, beat_period, 180, endpoint=False):
        grid = np.arange(ph, min(src_dur, out_dur), beat_period)
        idxs = np.clip(np.round(grid * frame_rate).astype(np.int64), 0, len(onset_norm) - 1)
        score = float(np.sum(onset_norm[idxs]))
        if score > best_score:
            best_score = score
            best_phase = float(ph)

    beats = [round(float(t), 4) for t in np.arange(best_phase, out_dur - 1e-4, beat_period)]
    half_beats = [round(float(t), 4) for t in np.arange(best_phase, out_dur - 1e-4, beat_period * 0.5)]

    # 50ms energy + low-band bass curves (repeating audio seamlessly if target_duration > src_dur)
    bass_sig = _np_butter_lowpass(samples, fs=sr, cutoff_hz=180.0, order=4)

    step_sec = 0.05
    n_steps = int(round(out_dur / step_sec)) + 1
    win = int(round(0.08 * sr))
    half_w = win // 2
    n_src = max(1, len(samples))

    e_raw = np.zeros(n_steps, dtype=np.float32)
    b_raw = np.zeros(n_steps, dtype=np.float32)
    for i in range(n_steps):
        c = int(round(i * step_sec * sr)) % n_src
        a = max(0, c - half_w)
        b = min(n_src, c + half_w)
        if b > a:
            seg = samples[a:b]
            bseg = bass_sig[a:b]
            e_raw[i] = float(np.sqrt(np.mean(seg * seg) + 1e-12))
            b_raw[i] = float(np.sqrt(np.mean(bseg * bseg) + 1e-12))

    e_max = float(np.percentile(e_raw, 99.0)) + 1e-8
    b_max = float(np.percentile(b_raw, 99.0)) + 1e-8
    energy_curve = [round(float(np.clip(v / e_max, 0.0, 1.0)), 4) for v in e_raw]
    bass_curve = [round(float(np.clip(v / b_max, 0.0, 1.0)), 4) for v in b_raw]

    return {
        "source": str(Path(audio_path).name),
        "duration": round(out_dur, 4),
        "audio_duration_actual": round(src_dur, 4),
        "bpm": round(bpm, 2),
        "beat_period_sec": round(beat_period, 6),
        "beat_phase_sec": round(best_phase, 4),
        "beats": beats,
        "half_beats": half_beats,
        "onsets": onsets,
        "energy_step_sec": step_sec,
        "energy_curve": energy_curve,
        "bass_curve": bass_curve,
    }


def _mix_stereo(buf: np.ndarray, t0_sec: float, mono: np.ndarray, sr: int, pan: float = 0.0, gain: float = 1.0) -> None:
    if len(mono) == 0 or gain <= 0.0:
        return
    i0 = int(round(t0_sec * sr))
    n_tot = buf.shape[0]
    if i0 >= n_tot:
        return
    s0 = 0
    if i0 < 0:
        s0 = -i0
        i0 = 0
    rem = min(len(mono) - s0, n_tot - i0)
    if rem <= 0:
        return
    p = float(np.clip(pan, -1.0, 1.0))
    angle = (p + 1.0) * (math.pi * 0.25)
    gl = math.cos(angle) * gain
    gr = math.sin(angle) * gain
    seg = mono[s0 : s0 + rem]
    buf[i0 : i0 + rem, 0] += seg * gl
    buf[i0 : i0 + rem, 1] += seg * gr


def _bell_chime(freq: float, dur: float, sr: int) -> np.ndarray:
    """Warm festive celesta / crystal bell harmonic note."""
    n = max(16, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.minimum(1.0, t / 0.008) * np.exp(-t * (5.2 / max(0.25, dur)))
    # Fundamental + 2nd + 3rd + slightly inharmonic shimmer partial
    sig = (
        0.58 * np.sin(2.0 * math.pi * freq * t)
        + 0.26 * np.sin(2.0 * math.pi * freq * 2.0 * t) * np.exp(-t * 8.0)
        + 0.11 * np.sin(2.0 * math.pi * freq * 3.01 * t) * np.exp(-t * 14.0)
        + 0.05 * np.sin(2.0 * math.pi * freq * 5.42 * t) * np.exp(-t * 22.0)
    )
    return (sig * env).astype(np.float32)


def _hud_tick(freq: float, sr: int) -> np.ndarray:
    """Crisp short voxel HUD telemetry pop-tick."""
    dur = 0.055
    n = int(round(dur * sr))
    t = np.arange(n, dtype=np.float32) / float(sr)
    env = np.minimum(1.0, t / 0.002) * np.exp(-t * 68.0)
    sig = 0.72 * np.sin(2.0 * math.pi * freq * t) + 0.28 * np.sin(2.0 * math.pi * freq * 1.5 * t)
    return (sig * env).astype(np.float32)


def _comet_whoosh(dur: float, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Filtered sparkling comet air-whoosh with rising crystal shimmer."""
    n = max(64, int(round(dur * sr)))
    t = np.arange(n, dtype=np.float32) / float(sr)
    u = t / max(1e-4, dur)
    noise = rng.standard_normal(n).astype(np.float32)
    band = _np_butter_bandpass(noise, fs=sr, lo_hz=600.0, hi_hz=4200.0, order=2)
    band /= float(np.max(np.abs(band)) + 1e-6)
    env = np.sin(math.pi * np.clip(u, 0.0, 1.0)) ** 1.4
    # Rising magical glide tone
    f_sweep = 480.0 * np.power(3.2, u)
    phase = 2.0 * math.pi * np.cumsum(f_sweep) / float(sr)
    tone = 0.32 * np.sin(phase) * env
    return ((band * 0.42 * env) + tone).astype(np.float32)


def synthesize_procedural_sfx(config: RenderConfig, sample_rate: int = 44100) -> np.ndarray:
    """Synthesize lush festive chimes, sparkle spirals, HUD ticks, comet whooshes, beat hits & Matrix tail.

    Returns stereo float32 ndarray of shape `(n_samples, 2)` in `[-1.0, 1.0]`.
    """
    sr = int(sample_rate)
    n_total = max(sr, int(round(config.duration * sr)))
    buf = np.zeros((n_total, 2), dtype=np.float32)
    rng = np.random.default_rng(config.seed + 2026)

    # Festive luminous Lydian/Major bell scale (Hz): C5 D5 E5 G5 A5 B5 C6 D6 E6 G6
    scale = [523.25, 587.33, 659.25, 783.99, 880.00, 987.77, 1046.50, 1174.66, 1318.51, 1567.98]

    # 1. Cold-open 3-flash teaser clicks
    if config.cold_open and config.mode == "montage":
        for i, tc in enumerate((0.0, 0.12, 0.20)):
            _mix_stereo(buf, tc, _hud_tick(1500.0 + i * 260.0, sr), sr, pan=(i - 1) * 0.35, gain=0.28)
            _mix_stereo(buf, tc, _bell_chime(scale[3 + i * 2], 0.30, sr), sr, pan=(i - 1) * 0.35, gain=0.18)

    # 2. Per-scene voxel blooms, sparkles, HUD ticks, neon beats, and comets
    for sc in config.scenes:
        # Subtle warm scene entry breath
        if sc.start_t > 0.05:
            _mix_stereo(buf, sc.start_t, _bell_chime(scale[sc.index % 4] * 0.5, 0.65, sr), sr, pan=0.0, gain=0.16)

        for ai, a in enumerate(sc.anchors):
            t_spawn = sc.start_t + a.spawn_t
            pan = (a.x - 0.5) * 1.15

            # Intra-scene incoming comet leading to this anchor
            if a.comet_from is not None:
                c_dur = 0.48
                _mix_stereo(buf, t_spawn - c_dur, _comet_whoosh(c_dur, sr, rng), sr, pan=pan * 0.6, gain=0.34)

            # Rising sparkle spiral arpeggio across growth window
            n_notes = 6 if ai == 0 else 4
            for k in range(n_notes):
                tk = t_spawn + (k / float(n_notes)) * min(a.grow_dur, 1.35)
                freq = scale[(ai * 2 + k) % len(scale)]
                if a.archetype == "cyan_bonsai":
                    freq *= 1.12
                elif a.archetype == "pink_sakura":
                    freq *= 1.06
                _mix_stereo(
                    buf,
                    tk,
                    _bell_chime(freq, 0.52 if ai == 0 else 0.36, sr),
                    sr,
                    pan=pan + (k - n_notes * 0.5) * 0.08,
                    gain=0.22 if ai == 0 else 0.14,
                )

            # Crisp HUD wireframe lock-in ticks
            for hi, _ in enumerate(a.hud_ids[:3]):
                th = t_spawn + 0.18 + hi * 0.24
                _mix_stereo(buf, th, _hud_tick(1620.0 + hi * 240.0 + ai * 90.0, sr), sr, pan=pan, gain=0.16)

            # Star topper radiant chord burst at bloom completion
            if a.show_star:
                t_star = t_spawn + a.grow_dur * 0.90
                _mix_stereo(buf, t_star, _bell_chime(scale[6], 0.95, sr), sr, pan=pan, gain=0.26)
                _mix_stereo(buf, t_star + 0.04, _bell_chime(scale[8], 0.90, sr), sr, pan=pan * 0.5, gain=0.20)

        # Outgoing / incoming cross-cut shooting star comets
        if sc.outgoing_comet:
            c_dur = float(sc.outgoing_comet.get("duration", 0.40))
            t_out = sc.end_t - float(sc.outgoing_comet.get("start_offset_from_end", c_dur))
            _mix_stereo(buf, t_out, _comet_whoosh(c_dur, sr, rng), sr, pan=0.45, gain=0.42)
        if sc.incoming_comet:
            c_dur = float(sc.incoming_comet.get("duration", 0.48))
            t_in = sc.start_t + float(sc.incoming_comet.get("start_local", 0.0))
            _mix_stereo(buf, t_in, _comet_whoosh(c_dur, sr, rng), sr, pan=-0.20, gain=0.38)

        # Neon staircase beat-synced crystalline percussion ticks
        if sc.neon_strips or sc.bouncing_ball:
            for bi, bt in enumerate(config.beats):
                if sc.start_t <= bt < sc.end_t:
                    _mix_stereo(
                        buf,
                        bt,
                        _hud_tick(1150.0 if bi % 2 == 0 else 1540.0, sr),
                        sr,
                        pan=0.55,
                        gain=0.19,
                    )

    # 3. Half-beat flashback strobe shutter hits
    for fi, (ft0, _, _) in enumerate(config.flashback_clips):
        _mix_stereo(buf, ft0, _hud_tick(1950.0 + fi * 180.0, sr), sr, pan=(fi - 1) * 0.45, gain=0.30)

    # 4. Gentle festive pulse bed on musical beats (subtle so SFX-only mode feels complete & rhythmic)
    outro_start = config.duration - config.matrix_outro_dur if config.matrix_outro else config.duration
    for bi, bt in enumerate(config.beats):
        if 0.25 <= bt < outro_start:
            # Soft warm sub-kick + subtle sleigh shimmer on off-beats
            n_k = int(0.11 * sr)
            tk = np.arange(n_k, dtype=np.float32) / float(sr)
            fk = 98.0 * np.exp(-tk * 26.0) + 42.0
            kick = np.sin(2.0 * math.pi * np.cumsum(fk) / float(sr)) * np.exp(-tk * 24.0) * 0.16
            _mix_stereo(buf, bt, kick.astype(np.float32), sr, pan=0.0, gain=1.0)
            if bi % 2 == 1:
                _mix_stereo(buf, bt, _bell_chime(scale[(bi // 2) % len(scale)] * 2.0, 0.16, sr), sr, pan=0.25 if (bi % 4 == 1) else -0.25, gain=0.07)

    # 5. Matrix green ASCII code-rain dissolve tail
    if config.matrix_outro and config.matrix_outro_dur > 0.2:
        t0_m = max(0.0, config.duration - config.matrix_outro_dur)
        dur_m = config.duration - t0_m
        n_m = int(round(dur_m * sr))
        tm = np.arange(n_m, dtype=np.float32) / float(sr)
        um = tm / max(1e-4, dur_m)
        # Ethereal digital shimmer pad swelling then dissolving to silence
        env_m = np.minimum(1.0, um / 0.18) * np.power(np.clip(1.0 - um, 0.0, 1.0), 1.35)
        pad = (
            0.22 * np.sin(2.0 * math.pi * 261.63 * tm)
            + 0.16 * np.sin(2.0 * math.pi * 392.00 * tm)
            + 0.12 * np.sin(2.0 * math.pi * 523.25 * tm)
            + 0.08 * np.sin(2.0 * math.pi * 783.99 * tm)
        ) * env_m
        _mix_stereo(buf, t0_m, pad.astype(np.float32), sr, pan=0.0, gain=0.45)

        # Digital rain droplet pings
        for k in range(22):
            dt = (k / 22.0) * dur_m * 0.78
            freq = float(rng.choice([1046.5, 1318.5, 1568.0, 1975.5, 2093.0, 2637.0]))
            _mix_stereo(buf, t0_m + dt, _hud_tick(freq, sr), sr, pan=float(rng.uniform(-0.8, 0.8)), gain=0.11 * (1.0 - dt / dur_m))

        # Lone lingering top star crystalline note near 72% of Matrix outro
        _mix_stereo(buf, t0_m + dur_m * 0.62, _bell_chime(1567.98, max(0.45, dur_m * 0.36), sr), sr, pan=0.0, gain=0.22)

    # Gentle soft-clipping limiter & smooth final fade-out
    peak = float(np.max(np.abs(buf)))
    if peak > 0.92:
        buf = np.tanh(buf * (0.95 / peak) * 1.15) * 0.90
    fade_n = min(int(0.08 * sr), n_total // 4)
    if fade_n > 0:
        ramp = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]
        buf[-fade_n:] *= ramp

    return np.clip(buf, -1.0, 1.0).astype(np.float32)


def _write_wav_stereo(path: Path, stereo_f32: np.ndarray, sample_rate: int = 44100) -> None:
    pcm = np.clip(stereo_f32 * 32767.0, -32768.0, 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


def _encode_wav_to_m4a(wav_path: Path, m4a_path: Path, ffmpeg: str) -> None:
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(wav_path),
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(m4a_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg AAC encode failed:\n{res.stderr.decode('utf-8', errors='replace')}")


def _render_trimmed_bgm_m4a(
    src_audio: Path,
    out_m4a: Path,
    ffmpeg: str,
    duration: float,
    start_offset: float = 0.0,
    volume: float = 1.0,
    fade_in: float = 0.0,
    fade_out: float = 0.65,
) -> None:
    dur = max(0.5, float(duration))
    fo = min(float(fade_out), dur * 0.25)
    fo_st = max(0.0, dur - fo)

    af_parts = [f"volume={float(volume):.4f}"]
    if fade_in > 0.01:
        af_parts.append(f"afade=t=in:st=0:d={fade_in:.3f}")
    if fo > 0.01:
        af_parts.append(f"afade=t=out:st={fo_st:.4f}:d={fo:.3f}")
    af = ",".join(af_parts)

    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-stream_loop", "-1", "-i", str(src_audio)]
    if start_offset > 0.001:
        cmd += ["-ss", f"{start_offset:.4f}"]
    cmd += [
        "-vn",
        "-t",
        f"{dur:.4f}",
        "-af",
        af,
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-ar",
        "44100",
        "-ac",
        "2",
        "-movflags",
        "+faststart",
        str(out_m4a),
    ]
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg BGM trim/encode failed:\n{res.stderr.decode('utf-8', errors='replace')}")


def _extract_original_video_audio_f32(config: RenderConfig, ffmpeg: str, sample_rate: int = 44100) -> tuple[np.ndarray, bool]:
    """Build a stereo float32 track stitching original audio from any video scenes (silence for photos)."""
    n_total = max(sample_rate, int(round(config.duration * sample_rate)))
    out = np.zeros((n_total, 2), dtype=np.float32)
    any_audio = False

    for sc in config.scenes:
        if not sc.is_video:
            continue
        sc_dur = max(0.1, sc.end_t - sc.start_t)
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(Path(sc.source_path).expanduser().resolve()),
            "-vn",
            "-t",
            f"{sc_dur:.4f}",
            "-ac",
            "2",
            "-ar",
            str(sample_rate),
            "-f",
            "f32le",
            "-",
        ]
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if proc.returncode == 0 and proc.stdout:
            arr = np.frombuffer(proc.stdout, dtype=np.float32)
            n_frames = len(arr) // 2
            if n_frames > 0:
                seg = arr[: n_frames * 2].reshape(n_frames, 2)
                i0 = max(0, int(round(sc.start_t * sample_rate)))
                rem = min(n_frames, n_total - i0)
                if rem > 0:
                    out[i0 : i0 + rem] = seg[:rem]
                    any_audio = True
    return out, any_audio


def prepare_soundtrack(
    config: RenderConfig,
    assets_dir: str,
    ffmpeg: str,
    work_dir: str,
) -> Optional[str]:
    """Prepare the final synced `.m4a` soundtrack matching exact `config.duration` (or None for mute)."""
    mode = config.audio_mode.strip().lower()
    if mode == "mute":
        return None

    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    out_m4a = wdir / "soundtrack.m4a"
    ref_m4a = Path(assets_dir) / "reference.m4a"

    if mode == "reference":
        if not ref_m4a.is_file():
            raise FileNotFoundError(f"Bundled reference audio missing: {ref_m4a}")
        offset = reference_slice_offset(config.mode, config.duration, audio_mode="reference")
        # Full 21s montage at unity gain -> instant lossless copy!
        if offset == 0.0 and abs(config.duration - 21.0) <= 0.10 and abs(config.bgm_volume - 1.0) <= 0.01:
            shutil.copy2(ref_m4a, out_m4a)
            return str(out_m4a)
        _render_trimmed_bgm_m4a(
            src_audio=ref_m4a,
            out_m4a=out_m4a,
            ffmpeg=ffmpeg,
            duration=config.duration,
            start_offset=offset,
            volume=config.bgm_volume,
            fade_in=0.14 if offset > 0.0 else 0.0,
            fade_out=0.65,
        )
        return str(out_m4a)

    if mode == "bgm":
        src = Path(config.bgm_path).expanduser().resolve() if config.bgm_path else ref_m4a
        if not src.is_file():
            raise FileNotFoundError(f"BGM audio file not found: {src}")
        _render_trimmed_bgm_m4a(
            src_audio=src,
            out_m4a=out_m4a,
            ffmpeg=ffmpeg,
            duration=config.duration,
            start_offset=0.0,
            volume=config.bgm_volume,
            fade_in=0.08,
            fade_out=0.70,
        )
        return str(out_m4a)

    if mode == "sfx":
        sfx_buf = synthesize_procedural_sfx(config, sample_rate=44100) * float(max(0.1, config.sfx_volume * 2.0))
        sfx_buf = np.clip(sfx_buf, -1.0, 1.0)
        wav_path = wdir / "sfx.wav"
        _write_wav_stereo(wav_path, sfx_buf, sample_rate=44100)
        _encode_wav_to_m4a(wav_path, out_m4a, ffmpeg)
        return str(out_m4a)

    if mode == "original":
        orig_buf, has_any = _extract_original_video_audio_f32(config, ffmpeg, sample_rate=44100)
        if not has_any:
            # Graceful fallback to procedural SFX if user passed only still photos with --audio original
            orig_buf = synthesize_procedural_sfx(config, sample_rate=44100) * float(max(0.2, config.sfx_volume * 1.8))
        wav_path = wdir / "original.wav"
        _write_wav_stereo(wav_path, np.clip(orig_buf, -1.0, 1.0), sample_rate=44100)
        _encode_wav_to_m4a(wav_path, out_m4a, ffmpeg)
        return str(out_m4a)

    if mode == "mix":
        sr = 44100
        n_total = max(sr, int(round(config.duration * sr)))
        bgm_src = Path(config.bgm_path).expanduser().resolve() if config.bgm_path else ref_m4a
        offset = 0.0 if config.bgm_path else reference_slice_offset(config.mode, config.duration, audio_mode="reference")

        bgm_tmp = wdir / "bgm_part.m4a"
        _render_trimmed_bgm_m4a(
            src_audio=bgm_src,
            out_m4a=bgm_tmp,
            ffmpeg=ffmpeg,
            duration=config.duration,
            start_offset=offset,
            volume=1.0,
            fade_in=0.12 if offset > 0.0 else 0.0,
            fade_out=0.65,
        )
        # Decode BGM to stereo float32
        dec = subprocess.run(
            [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(bgm_tmp), "-ac", "2", "-ar", str(sr), "-f", "f32le", "-"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        raw_bgm = np.frombuffer(dec.stdout, dtype=np.float32)
        n_bgm = min(n_total, len(raw_bgm) // 2)
        mix_buf = np.zeros((n_total, 2), dtype=np.float32)
        if n_bgm > 0:
            mix_buf[:n_bgm] += raw_bgm[: n_bgm * 2].reshape(n_bgm, 2) * float(config.bgm_volume)

        # Layer procedural SFX
        if config.sfx_volume > 1e-4:
            sfx_buf = synthesize_procedural_sfx(config, sample_rate=sr)
            n_s = min(n_total, sfx_buf.shape[0])
            mix_buf[:n_s] += sfx_buf[:n_s] * float(config.sfx_volume)

        # Layer subtle ambient original video audio if present
        orig_buf, has_any = _extract_original_video_audio_f32(config, ffmpeg, sample_rate=sr)
        if has_any:
            n_o = min(n_total, orig_buf.shape[0])
            mix_buf[:n_o] += orig_buf[:n_o] * 0.30

        peak = float(np.max(np.abs(mix_buf)))
        if peak > 0.94:
            mix_buf = np.tanh(mix_buf * (0.95 / peak) * 1.1) * 0.92
        wav_path = wdir / "mixed.wav"
        _write_wav_stereo(wav_path, np.clip(mix_buf, -1.0, 1.0), sample_rate=sr)
        _encode_wav_to_m4a(wav_path, out_m4a, ffmpeg)
        return str(out_m4a)

    raise ValueError(f"Unsupported audio_mode: {config.audio_mode!r}")
