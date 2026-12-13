"""Silence detection and multi-band normalized cross-correlation (ZNCC) alignment engine.

Sign convention used throughout this module:
    offset_ms = (t_remaster - t_dub) * 1000.0

- Positive offset_ms (> 0): the dub event occurs earlier in the dub file than in the remaster,
  so the dub track must be DELAYED (silence inserted) to align with the remaster.
- Negative offset_ms (< 0): the dub event occurs later in the dub file than in the remaster,
  so the dub track must be ADVANCED (audio trimmed) to align with the remaster.
- Sample mapping: d_sample = r_sample - offset_samples.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage, signal as sp_signal

EPS = 1e-10
DEFAULT_SUBBANDS_HZ: tuple[tuple[float, float], ...] = (
    (40.0, 300.0),
    (300.0, 1800.0),
    (1800.0, 3800.0),
)


@dataclass(frozen=True)
class SilenceInterval:
    """Contiguous low-energy interval detected in an audio signal."""

    start_sec: float
    end_sec: float
    min_rms_db: float

    @property
    def center_sec(self) -> float:
        return 0.5 * (self.start_sec + self.end_sec)

    @property
    def duration_sec(self) -> float:
        return self.end_sec - self.start_sec


@dataclass(frozen=True)
class SegmentAlignment:
    """Alignment result for one continuous act/segment."""

    segment_index: int
    start_sec: float
    end_sec: float
    offset_ms: float
    confidence: float
    mid_act_jump_ms: float
    is_break_boundary: bool


@dataclass(frozen=True)
class AlignmentResult:
    """Full alignment output for an episode pair."""

    remaster_duration_sec: float
    dub_duration_sec: float
    sample_rate: int
    segments: list[SegmentAlignment]
    detected_silences: list[SilenceInterval]


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Convert 1D or 2D (samples, channels) audio to 1D float32 mono."""
    if audio.ndim == 1:
        return audio.astype(np.float32, copy=False)
    if audio.ndim == 2:
        return np.mean(audio, axis=1, dtype=np.float32)
    raise ValueError(f"Expected 1D or 2D audio array, got shape {audio.shape}")


def compute_rms_envelope(
    sig: np.ndarray,
    sample_rate: int,
    win_sec: float = 0.020,
    hop_sec: float = 0.010,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a centered sliding RMS envelope using O(N) cumulative sums."""
    mono = to_mono(sig).astype(np.float64, copy=False)
    n_samples = len(mono)
    if n_samples == 0:
        return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)

    win_n = max(1, int(round(win_sec * sample_rate)))
    hop_n = max(1, int(round(hop_sec * sample_rate)))

    half_left = win_n // 2
    half_right = win_n - 1 - half_left
    sq = np.square(mono)
    sq_pad = np.pad(sq, (half_left, half_right), mode="constant")
    cs = np.concatenate(([0.0], np.cumsum(sq_pad)))
    win_energy = cs[win_n:] - cs[:-win_n]

    indices = np.arange(0, n_samples, hop_n)
    rms = np.sqrt(np.maximum(win_energy[indices] / float(win_n), 0.0))
    times_sec = indices.astype(np.float64) / float(sample_rate)
    return times_sec, rms


def detect_silences_rms(
    sig: np.ndarray,
    sample_rate: int,
    min_silence_sec: float = 0.4,
    threshold_db: float = -35.0,
    relative: bool = True,
) -> list[SilenceInterval]:
    """Detect contiguous silence intervals below an adaptive or absolute dBFS RMS threshold."""
    times_sec, rms = compute_rms_envelope(sig, sample_rate, win_sec=0.020, hop_sec=0.010)
    if len(rms) == 0:
        return []

    rms_db = 20.0 * np.log10(np.maximum(rms, EPS))
    if relative:
        ref_db = float(np.percentile(rms_db, 95))
        eff_thresh_db = min(ref_db + threshold_db, -30.0)
    else:
        eff_thresh_db = threshold_db

    is_silent = rms_db <= eff_thresh_db
    hop_sec = 0.010
    if len(times_sec) > 1:
        hop_sec = float(times_sec[1] - times_sec[0])

    intervals: list[SilenceInterval] = []
    padded = np.concatenate(([False], is_silent, [False]))
    changes = np.diff(padded.astype(np.int8))
    starts = np.where(changes == 1)[0]
    ends = np.where(changes == -1)[0]

    total_dur = len(sig) / float(sample_rate)
    for st_idx, en_idx in zip(starts, ends):
        start_t = float(times_sec[st_idx])
        end_t = min(total_dur, float(times_sec[en_idx - 1] + hop_sec))
        if (end_t - start_t) >= min_silence_sec:
            min_db = float(np.min(rms_db[st_idx:en_idx]))
            intervals.append(SilenceInterval(start_sec=start_t, end_sec=end_t, min_rms_db=min_db))

    return intervals


def _parabolic_peak_suboffset(offsets: np.ndarray, curve: np.ndarray, best_idx: int) -> tuple[float, float]:
    """Refine discrete correlation peak via parabolic interpolation."""
    peak_val = float(curve[best_idx])
    if best_idx <= 0 or best_idx >= len(curve) - 1:
        return float(offsets[best_idx]), peak_val

    y_m1 = float(curve[best_idx - 1])
    y_0 = float(curve[best_idx])
    y_p1 = float(curve[best_idx + 1])
    denom = y_m1 - 2.0 * y_0 + y_p1
    if denom < -1e-12:
        delta = float(np.clip(0.5 * (y_m1 - y_p1) / denom, -0.5, 0.5))
    else:
        delta = 0.0

    # offsets decreases linearly by 1 per index step
    step = float(offsets[best_idx] - offsets[best_idx + 1]) if (offsets[0] > offsets[-1]) else -1.0
    refined_offset = float(offsets[best_idx]) - delta * step
    return refined_offset, peak_val


def sliding_zncc(
    template: np.ndarray,
    target: np.ndarray,
    seg_start: int,
    o_min: int,
    o_max: int,
    min_overlap_ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact zero-mean normalized cross-correlation (ZNCC) across lag range [o_min, o_max].

    Sign convention: lag `o` aligns `template[m]` (at `seg_start + m`) with `target[seg_start + m - o]`.
    Returns `(offsets_samples, zncc_curve)`.
    """
    n_len = len(template)
    l_target = len(target)
    if n_len < 4 or o_max < o_min or l_target == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)

    x = np.asarray(template, dtype=np.float64)
    x0 = x - np.mean(x)
    e_x = float(np.dot(x0, x0))
    if e_x <= 1e-15:
        offsets = np.arange(o_max, o_min - 1, -1, dtype=np.int64)
        return offsets, np.zeros(len(offsets), dtype=np.float64)

    # For k in [0, o_max - o_min], lag o = o_max - k maps template[0] to j = (seg_start - o_max) + k.
    j_min = seg_start - o_max
    l_buf = (o_max - o_min) + n_len
    j_end = j_min + l_buf

    y_buf = np.zeros(l_buf, dtype=np.float64)
    valid_mask = np.zeros(l_buf, dtype=np.float64)

    src_lo = max(0, j_min)
    src_hi = min(l_target, j_end)
    if src_hi > src_lo:
        dst_lo = src_lo - j_min
        dst_hi = dst_lo + (src_hi - src_lo)
        y_buf[dst_lo:dst_hi] = target[src_lo:src_hi]
        valid_mask[dst_lo:dst_hi] = 1.0

    numerator = sp_signal.correlate(y_buf, x0, mode="valid", method="fft")

    cs_y = np.concatenate(([0.0], np.cumsum(y_buf)))
    cs_y2 = np.concatenate(([0.0], np.cumsum(y_buf * y_buf)))
    cs_v = np.concatenate(([0.0], np.cumsum(valid_mask)))

    sum_y = cs_y[n_len:] - cs_y[:-n_len]
    sum_y2 = cs_y2[n_len:] - cs_y2[:-n_len]
    overlap = cs_v[n_len:] - cs_v[:-n_len]

    var_y = np.maximum(sum_y2 - (sum_y * sum_y) / float(n_len), 0.0)
    denom = np.sqrt(e_x * var_y)

    zncc = np.zeros_like(numerator, dtype=np.float64)
    valid = (overlap >= min_overlap_ratio * float(n_len)) & (var_y > 1e-9 * e_x) & (denom > 1e-15)
    zncc[valid] = np.clip(numerator[valid] / denom[valid], -1.0, 1.0)

    offsets = np.arange(o_max, o_min - 1, -1, dtype=np.int64)
    return offsets, zncc


def _compute_multiband_envelopes(
    sig: np.ndarray,
    sample_rate: int,
    env_hop_sec: float = 0.004,
) -> tuple[float, list[np.ndarray]]:
    """Compute detrended log-RMS envelopes for shared music/SFX frequency bands."""
    mono = to_mono(sig).astype(np.float64, copy=False)
    hop_n = max(1, int(round(env_hop_sec * sample_rate)))
    env_sr = float(sample_rate) / float(hop_n)
    win_n = max(1, int(round(0.020 * sample_rate)))
    half_left = win_n // 2
    half_right = win_n - 1 - half_left
    detrend_frames = max(3, int(round(2.0 * env_sr)))

    nyq = 0.5 * float(sample_rate)
    envelopes: list[np.ndarray] = []

    for low_hz, high_hz in DEFAULT_SUBBANDS_HZ:
        hi = min(high_hz, 0.90 * nyq)
        lo = low_hz
        if lo >= hi * 0.85 or len(mono) < 24:
            continue
        sos = sp_signal.butter(4, [lo / nyq, hi / nyq], btype="bandpass", output="sos")
        filtered = sp_signal.sosfiltfilt(sos, mono)

        sq = np.square(filtered)
        sq_pad = np.pad(sq, (half_left, half_right), mode="constant")
        cs = np.concatenate(([0.0], np.cumsum(sq_pad)))
        win_energy = cs[win_n:] - cs[:-win_n]
        rms = np.sqrt(np.maximum(win_energy[::hop_n] / float(win_n), 0.0))

        if len(rms) == 0:
            continue
        ref = max(float(np.percentile(rms, 75)), float(np.percentile(rms, 95)) * 0.25, 1e-7)
        log_env = np.log1p(rms / (0.1 * ref + 1e-8))
        trend = ndimage.uniform_filter1d(log_env, size=detrend_frames, mode="nearest")
        envelopes.append((log_env - trend).astype(np.float64))

    return env_sr, envelopes


def estimate_segment_offset(
    remaster_mono: np.ndarray,
    dub_mono: np.ndarray,
    sample_rate: int,
    seg_start_sec: float,
    seg_end_sec: float,
    max_offset_sec: float = 30.0,
    center_offset_sec: float = 0.0,
    _precomputed_envs: Optional[tuple[float, list[np.ndarray], list[np.ndarray]]] = None,
) -> tuple[float, float]:
    """Estimate (offset_ms, confidence) for [seg_start_sec, seg_end_sec] using multi-band ZNCC."""
    raw_dur = seg_end_sec - seg_start_sec
    crop_sec = 0.5 if raw_dur > 4.0 else 0.0
    s0 = max(0, int(round((seg_start_sec + crop_sec) * sample_rate)))
    s1 = min(len(remaster_mono), int(round((seg_end_sec - crop_sec) * sample_rate)))
    if s1 <= s0 or (s1 - s0) < int(0.5 * sample_rate):
        return center_offset_sec * 1000.0, 0.0

    x_wav = remaster_mono[s0:s1]
    if float(np.std(x_wav)) < 1e-7:
        return center_offset_sec * 1000.0, 0.0

    seg_dur = (s1 - s0) / float(sample_rate)
    eff_max_offset = min(max_offset_sec, max(1.0, 0.65 * seg_dur))

    if _precomputed_envs is not None:
        env_sr, rem_envs, dub_envs = _precomputed_envs
    else:
        env_sr, rem_envs = _compute_multiband_envelopes(remaster_mono, sample_rate)
        _, dub_envs = _compute_multiband_envelopes(dub_mono, sample_rate)

    # 1. Multi-band envelope ZNCC
    conf_env = 0.0
    offset_env_sec = center_offset_sec
    e0 = max(0, int(round((seg_start_sec + crop_sec) * env_sr)))
    e1 = int(round((seg_end_sec - crop_sec) * env_sr))

    if rem_envs and dub_envs and (e1 - e0) >= 16:
        o_min_e = int(np.floor((center_offset_sec - eff_max_offset) * env_sr))
        o_max_e = int(np.ceil((center_offset_sec + eff_max_offset) * env_sr))
        accum_curve: Optional[np.ndarray] = None
        offsets_e: Optional[np.ndarray] = None
        active_bands = 0

        for r_env, d_env in zip(rem_envs, dub_envs):
            e1_clamped = min(e1, len(r_env))
            if e1_clamped - e0 < 16:
                continue
            tmpl = r_env[e0:e1_clamped]
            if float(np.std(tmpl)) < 1e-6 or float(np.std(d_env)) < 1e-6:
                continue
            offs, curve = sliding_zncc(tmpl, d_env, e0, o_min_e, o_max_e)
            if len(curve) == 0:
                continue
            if accum_curve is None:
                accum_curve = curve.copy()
                offsets_e = offs
            else:
                accum_curve += curve
            active_bands += 1

        if accum_curve is not None and offsets_e is not None and active_bands > 0:
            mean_curve = accum_curve / float(active_bands)
            best_idx = int(np.argmax(mean_curve))
            best_off_e, peak_e = _parabolic_peak_suboffset(offsets_e, mean_curve, best_idx)
            conf_env = float(np.clip(peak_e, 0.0, 1.0))
            offset_env_sec = best_off_e / env_sr

    # 2. Local raw waveform ZNCC refinement within +-50ms of envelope estimate
    conf_wav = 0.0
    offset_wav_sec = offset_env_sec
    refine_pad = 0.050
    o_min_w = int(np.floor((offset_env_sec - refine_pad) * sample_rate))
    o_max_w = int(np.ceil((offset_env_sec + refine_pad) * sample_rate))
    offs_w, curve_w = sliding_zncc(x_wav, dub_mono, s0, o_min_w, o_max_w)
    if len(curve_w) > 0:
        best_idx_w = int(np.argmax(curve_w))
        best_off_w, peak_w = _parabolic_peak_suboffset(offs_w, curve_w, best_idx_w)
        med_w = float(np.median(curve_w))
        std_w = float(np.std(curve_w))
        if peak_w > 0.25 and (peak_w - med_w) > 3.0 * std_w:
            conf_wav = float(np.clip(peak_w, 0.0, 1.0))
            offset_wav_sec = best_off_w / float(sample_rate)

    # 3. Full-range waveform fallback if envelope modulation is weak (e.g. steady test tones)
    if conf_env < 0.25 and conf_wav < 0.25:
        o_min_full = int(np.floor((center_offset_sec - eff_max_offset) * sample_rate))
        o_max_full = int(np.ceil((center_offset_sec + eff_max_offset) * sample_rate))
        offs_f, curve_f = sliding_zncc(x_wav, dub_mono, s0, o_min_full, o_max_full)
        if len(curve_f) > 0:
            best_idx_f = int(np.argmax(curve_f))
            best_off_f, peak_f = _parabolic_peak_suboffset(offs_f, curve_f, best_idx_f)
            if peak_f > max(conf_env, conf_wav):
                conf_wav = float(np.clip(peak_f, 0.0, 1.0))
                offset_wav_sec = best_off_f / float(sample_rate)

    if conf_wav > 0.25:
        chosen_offset_sec = offset_wav_sec
    else:
        chosen_offset_sec = offset_env_sec

    confidence = float(np.clip(max(conf_env, conf_wav), 0.0, 1.0))
    return chosen_offset_sec * 1000.0, confidence


def _select_candidate_breaks(
    silences: list[SilenceInterval],
    total_duration_sec: float,
    min_act_sec: float,
) -> list[SilenceInterval]:
    """Filter and cluster silence intervals into act break candidates."""
    interior = [
        s
        for s in silences
        if s.center_sec >= min_act_sec and (total_duration_sec - s.center_sec) >= min_act_sec
    ]
    if not interior:
        return []

    interior.sort(key=lambda s: s.center_sec)
    clusters: list[list[SilenceInterval]] = [[interior[0]]]
    for s in interior[1:]:
        if (s.center_sec - clusters[-1][-1].center_sec) < min_act_sec:
            clusters[-1].append(s)
        else:
            clusters.append([s])

    selected: list[SilenceInterval] = []
    for cluster in clusters:
        # Prefer deepest silence, then longest duration
        best = min(cluster, key=lambda s: (s.min_rms_db, -s.duration_sec))
        selected.append(best)
    return selected


def measure_mid_act_jump_ms(
    remaster_mono: np.ndarray,
    dub_mono: np.ndarray,
    sample_rate: int,
    start_sec: float,
    end_sec: float,
    act_offset_ms: float,
    max_offset_sec: float = 30.0,
    _precomputed_envs: Optional[tuple[float, list[np.ndarray], list[np.ndarray]]] = None,
) -> float:
    """Measure maximum offset drift across sub-windows inside a single consolidated act."""
    act_dur = end_sec - start_sec
    if act_dur < 12.0:
        return 0.0

    n_windows = min(12, max(2, int(act_dur // 15.0)))
    if act_dur < 30.0:
        n_windows = 2
    win_dur = act_dur / float(n_windows)
    if win_dur < 6.0:
        n_windows = max(2, int(act_dur // 6.0))
        win_dur = act_dur / float(n_windows)

    center_sec = act_offset_ms / 1000.0
    sub_offsets: list[float] = []
    for idx in range(n_windows):
        w_start = start_sec + idx * win_dur
        w_end = end_sec if idx == n_windows - 1 else start_sec + (idx + 1) * win_dur
        off_ms, conf = estimate_segment_offset(
            remaster_mono,
            dub_mono,
            sample_rate,
            w_start,
            w_end,
            max_offset_sec=max_offset_sec,
            center_offset_sec=center_sec,
            _precomputed_envs=_precomputed_envs,
        )
        if conf >= 0.35:
            sub_offsets.append(off_ms)

    if len(sub_offsets) < 2:
        return 0.0

    return float(max(sub_offsets) - min(sub_offsets))


def align_audio(
    remaster_mono: np.ndarray,
    dub_mono: np.ndarray,
    sample_rate: int,
    max_offset_sec: float = 30.0,
    min_silence_sec: float = 0.4,
    silence_threshold_db: float = -35.0,
    min_act_sec: float = 10.0,
    merge_tolerance_ms: float = 20.0,
) -> AlignmentResult:
    """Detect act breaks, estimate per-act offsets, merge unchanged acts, and check mid-act drift."""
    rem_mono = to_mono(remaster_mono)
    dub_mono_arr = to_mono(dub_mono)
    rem_dur = len(rem_mono) / float(sample_rate)
    dub_dur = len(dub_mono_arr) / float(sample_rate)

    silences = detect_silences_rms(
        rem_mono,
        sample_rate,
        min_silence_sec=min_silence_sec,
        threshold_db=silence_threshold_db,
        relative=True,
    )
    breaks = _select_candidate_breaks(silences, rem_dur, min_act_sec=min_act_sec)

    boundaries = [0.0] + [b.center_sec for b in breaks] + [rem_dur]

    # Precompute multi-band envelopes once per episode for speed
    env_sr, rem_envs = _compute_multiband_envelopes(rem_mono, sample_rate)
    _, dub_envs = _compute_multiband_envelopes(dub_mono_arr, sample_rate)
    precomputed = (env_sr, rem_envs, dub_envs)

    raw_segments: list[tuple[float, float, float, float, bool]] = []
    prev_offset_sec = 0.0
    for idx in range(len(boundaries) - 1):
        st = boundaries[idx]
        en = boundaries[idx + 1]
        off_ms, conf = estimate_segment_offset(
            rem_mono,
            dub_mono_arr,
            sample_rate,
            st,
            en,
            max_offset_sec=max_offset_sec,
            center_offset_sec=prev_offset_sec if idx > 0 else 0.0,
            _precomputed_envs=precomputed,
        )
        if conf >= 0.20:
            prev_offset_sec = off_ms / 1000.0
        raw_segments.append((st, en, off_ms, conf, idx > 0))

    # Merge consecutive acts whose offset difference is within tolerance
    merged_bounds: list[tuple[float, float, bool]] = []
    if raw_segments:
        cur_st, cur_en, cur_off, _, cur_brk = raw_segments[0]
        for st, en, off_ms, _, _ in raw_segments[1:]:
            if abs(off_ms - cur_off) <= merge_tolerance_ms:
                cur_en = en
                cur_off = 0.5 * (cur_off + off_ms)
            else:
                merged_bounds.append((cur_st, cur_en, cur_brk))
                cur_st, cur_en, cur_off, cur_brk = st, en, off_ms, True
        merged_bounds.append((cur_st, cur_en, cur_brk))

    # Re-estimate offset, confidence, and mid-act drift on consolidated acts
    final_segments: list[SegmentAlignment] = []
    prev_off_sec = 0.0
    for idx, (st, en, is_brk) in enumerate(merged_bounds):
        off_ms, conf = estimate_segment_offset(
            rem_mono,
            dub_mono_arr,
            sample_rate,
            st,
            en,
            max_offset_sec=max_offset_sec,
            center_offset_sec=prev_off_sec if idx > 0 else 0.0,
            _precomputed_envs=precomputed,
        )
        if conf >= 0.20:
            prev_off_sec = off_ms / 1000.0
        jump_ms = measure_mid_act_jump_ms(
            rem_mono,
            dub_mono_arr,
            sample_rate,
            st,
            en,
            act_offset_ms=off_ms,
            max_offset_sec=max_offset_sec,
            _precomputed_envs=precomputed,
        )
        final_segments.append(
            SegmentAlignment(
                segment_index=idx,
                start_sec=st,
                end_sec=en,
                offset_ms=off_ms,
                confidence=conf,
                mid_act_jump_ms=jump_ms,
                is_break_boundary=is_brk,
            )
        )

    return AlignmentResult(
        remaster_duration_sec=rem_dur,
        dub_duration_sec=dub_dur,
        sample_rate=sample_rate,
        segments=final_segments,
        detected_silences=silences,
    )
