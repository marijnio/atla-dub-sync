"""Audio reconstruction via silence-minimum splicing (silence insertion and gap trimming)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.alignment import EPS, SegmentAlignment, to_mono


@dataclass(frozen=True)
class SpliceRecord:
    """Details for one splice boundary applied during dub track reconstruction."""

    splice_index: int
    timestamp_sec: float
    offset_before_ms: float
    offset_after_ms: float
    delta_ms: float
    action: str  # "insert_silence", "trim_gap", or "noop"
    splice_rms_db: float


def _sliding_rms_samples(mono: np.ndarray, win_n: int) -> np.ndarray:
    """Compute centered sliding RMS for every sample in O(N) time."""
    n_samples = len(mono)
    if n_samples == 0:
        return np.zeros(0, dtype=np.float64)
    win_n = max(1, win_n)
    half_left = win_n // 2
    half_right = win_n - 1 - half_left
    sq = np.square(mono.astype(np.float64, copy=False))
    sq_pad = np.pad(sq, (half_left, half_right), mode="edge")
    cs = np.concatenate(([0.0], np.cumsum(sq_pad)))
    win_energy = cs[win_n:] - cs[:-win_n]
    return np.sqrt(np.maximum(win_energy / float(win_n), 0.0))


def _span_rms(cs_sq: np.ndarray, lo: int, hi: int) -> float:
    """Compute exact RMS over dub slice [lo, hi) using cumulative squared sum."""
    lo_c = max(0, lo)
    hi_c = min(len(cs_sq) - 1, hi)
    if hi_c <= lo_c:
        return 0.0
    mean_sq = max(0.0, float(cs_sq[hi_c] - cs_sq[lo_c]) / float(hi_c - lo_c))
    return float(np.sqrt(mean_sq))


def _apply_fade_in(buf: np.ndarray, fade_n: int) -> None:
    n = min(fade_n, buf.shape[0])
    if n <= 1:
        return
    ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
    if buf.ndim == 2:
        buf[:n] *= ramp[:, None]
    else:
        buf[:n] *= ramp


def _apply_fade_out(buf: np.ndarray, fade_n: int) -> None:
    n = min(fade_n, buf.shape[0])
    if n <= 1:
        return
    ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)
    if buf.ndim == 2:
        buf[-n:] *= ramp[:, None]
    else:
        buf[-n:] *= ramp


def reconstruct_audio(
    dub_audio: np.ndarray,
    dub_sr: int,
    remaster_duration_sec: float,
    segments: list[SegmentAlignment],
    search_window_sec: float = 1.5,
    crossfade_ms: float = 10.0,
) -> tuple[np.ndarray, list[SpliceRecord]]:
    """Reconstruct a synced dub track aligned to the remaster timeline.

    All silence insertions and gap trims are placed at local RMS silence minima
    within +-`search_window_sec` of detected commercial/act breaks so dialogue is
    never clipped. Preserves 1D/2D channel layout and exact remaster duration.
    """
    is_1d = dub_audio.ndim == 1
    dub_2d = dub_audio[:, None] if is_1d else dub_audio
    dub_2d = dub_2d.astype(np.float32, copy=False)
    l_d, n_ch = dub_2d.shape

    l_r = max(0, int(round(remaster_duration_sec * dub_sr)))
    out = np.zeros((l_r, n_ch), dtype=np.float32)

    if not segments or l_r == 0 or l_d == 0:
        return (out[:, 0] if is_1d else out), []

    dub_mono = to_mono(dub_2d)
    rms_50ms = _sliding_rms_samples(dub_mono, max(1, int(round(0.050 * dub_sr))))
    rms_100ms = _sliding_rms_samples(dub_mono, max(1, int(round(0.100 * dub_sr))))
    rms_250ms = _sliding_rms_samples(dub_mono, max(1, int(round(0.250 * dub_sr))))
    cs_sq = np.concatenate(([0.0], np.cumsum(np.square(dub_mono.astype(np.float64)))))

    offsets = [int(round(seg.offset_ms * float(dub_sr) / 1000.0)) for seg in segments]
    search_n = max(1, int(round(search_window_sec * dub_sr)))
    grid_step = max(1, int(round(0.002 * dub_sr)))  # 2ms fine search grid
    fade_n = max(1, int(round(crossfade_ms * float(dub_sr) / 1000.0)))

    n_segs = len(segments)
    r_starts = [0] * n_segs
    r_ends = [0] * n_segs
    d_starts = [0] * n_segs
    d_ends = [0] * n_segs
    boundary_actions: list[str] = []
    splices: list[SpliceRecord] = []

    # Initial boundary at r = 0
    o0 = offsets[0]
    if o0 >= 0:
        r_starts[0] = min(o0, l_r)
        d_starts[0] = 0
    else:
        r_starts[0] = 0
        d_starts[0] = min(-o0, l_d)

    # Interior act boundaries
    for k in range(1, n_segs):
        o_prev = offsets[k - 1]
        o_curr = offsets[k]
        delta = o_curr - o_prev
        r_break = int(round(segments[k].start_sec * dub_sr))

        if delta > 0:
            # Positive jump -> insert digital silence of length `delta` at Dub silence valley
            d_center = int(round(r_break - 0.5 * (o_prev + o_curr)))
            lo_d = max(d_starts[k - 1] + 1, -o_prev + r_starts[k - 1] + 1, d_center - search_n)
            hi_d = min(l_d - 1, l_r - o_curr - 1, d_center + search_n)

            if lo_d <= hi_d:
                cand = np.arange(lo_d, hi_d + 1, grid_step, dtype=np.int64)
                if cand[-1] != hi_d:
                    cand = np.append(cand, hi_d)
                scores = rms_50ms[cand] + 0.5 * rms_250ms[cand] + 1e-6 * np.abs(cand - d_center)
                d_cut = int(cand[int(np.argmin(scores))])
            else:
                d_cut = int(np.clip(d_center, 0, l_d))

            r_end_prev = int(np.clip(d_cut + o_prev, r_starts[k - 1], l_r))
            r_start_curr = int(np.clip(d_cut + o_curr, r_end_prev, l_r))

            r_ends[k - 1] = r_end_prev
            d_ends[k - 1] = d_cut
            r_starts[k] = r_start_curr
            d_starts[k] = d_cut
            boundary_actions.append("insert_silence")

            val_rms = float(rms_50ms[min(max(d_cut, 0), l_d - 1)])
            splice_db = float(20.0 * np.log10(max(val_rms, EPS)))
            splices.append(
                SpliceRecord(
                    splice_index=k,
                    timestamp_sec=0.5 * (r_end_prev + r_start_curr) / float(dub_sr),
                    offset_before_ms=segments[k - 1].offset_ms,
                    offset_after_ms=segments[k].offset_ms,
                    delta_ms=segments[k].offset_ms - segments[k - 1].offset_ms,
                    action="insert_silence",
                    splice_rms_db=splice_db,
                )
            )

        elif delta < 0:
            # Negative jump -> trim |delta| samples from Dub where trimmed span is quietest
            lo_r = max(r_starts[k - 1] + 1, d_starts[k - 1] + o_prev + 1, o_curr, r_break - search_n)
            hi_r = min(l_r - 1, l_d + o_curr - 1, r_break + search_n)

            if lo_r <= hi_r:
                cand_r = np.arange(lo_r, hi_r + 1, grid_step, dtype=np.int64)
                if cand_r[-1] != hi_r:
                    cand_r = np.append(cand_r, hi_r)
                best_r = int(cand_r[0])
                best_score = float("inf")
                for r_val in cand_r:
                    r_int = int(r_val)
                    d1 = r_int - o_prev
                    d2 = r_int - o_curr
                    span_r = _span_rms(cs_sq, d1, d2)
                    edge_r = 0.5 * (rms_100ms[min(max(d1, 0), l_d - 1)] + rms_100ms[min(max(d2, 0), l_d - 1)])
                    score = span_r + edge_r + 1e-6 * abs(r_int - r_break)
                    if score < best_score:
                        best_score = score
                        best_r = r_int
                r_cut = best_r
            else:
                r_cut = int(np.clip(r_break, r_starts[k - 1], l_r))

            d_end_prev = int(np.clip(r_cut - o_prev, d_starts[k - 1], l_d))
            d_start_curr = int(np.clip(r_cut - o_curr, d_end_prev, l_d))

            r_ends[k - 1] = r_cut
            d_ends[k - 1] = d_end_prev
            r_starts[k] = r_cut
            d_starts[k] = d_start_curr
            boundary_actions.append("trim_gap")

            trimmed_rms = max(
                _span_rms(cs_sq, d_end_prev, d_start_curr),
                float(rms_50ms[min(max(d_end_prev, 0), l_d - 1)]),
                float(rms_50ms[min(max(d_start_curr, 0), l_d - 1)]),
            )
            splice_db = float(20.0 * np.log10(max(trimmed_rms, EPS)))
            splices.append(
                SpliceRecord(
                    splice_index=k,
                    timestamp_sec=float(r_cut) / float(dub_sr),
                    offset_before_ms=segments[k - 1].offset_ms,
                    offset_after_ms=segments[k].offset_ms,
                    delta_ms=segments[k].offset_ms - segments[k - 1].offset_ms,
                    action="trim_gap",
                    splice_rms_db=splice_db,
                )
            )
        else:
            r_cut = int(np.clip(r_break, r_starts[k - 1], l_r))
            d_cut = int(np.clip(r_cut - o_prev, d_starts[k - 1], l_d))
            r_ends[k - 1] = r_cut
            d_ends[k - 1] = d_cut
            r_starts[k] = r_cut
            d_starts[k] = d_cut
            boundary_actions.append("noop")

    # Final segment end
    o_last = offsets[-1]
    r_end_last = min(l_r, l_d + o_last)
    r_ends[-1] = max(r_starts[-1], r_end_last)
    d_ends[-1] = min(l_d, d_starts[-1] + (r_ends[-1] - r_starts[-1]))

    # Copy segments into output buffer with clean fade edges
    for k in range(n_segs):
        r_len = r_ends[k] - r_starts[k]
        d_len = d_ends[k] - d_starts[k]
        seg_len = min(r_len, d_len)
        if seg_len <= 0:
            continue

        chunk = dub_2d[d_starts[k] : d_starts[k] + seg_len].copy()

        # Leading edge fade if trimmed or after silence insertion
        if k == 0 and d_starts[0] > 0:
            _apply_fade_in(chunk, fade_n)
        elif k > 0 and boundary_actions[k - 1] == "insert_silence":
            _apply_fade_in(chunk, fade_n)

        # Trailing edge fade before silence insertion or truncated end
        if k < n_segs - 1 and boundary_actions[k] == "insert_silence":
            _apply_fade_out(chunk, fade_n)
        elif k == n_segs - 1 and d_ends[k] < l_d:
            _apply_fade_out(chunk, fade_n)

        out[r_starts[k] : r_starts[k] + seg_len] = chunk

    # Smooth crossfades across trim_gap splice seams
    half_fade = max(1, fade_n // 2)
    for k in range(1, n_segs):
        if boundary_actions[k - 1] != "trim_gap":
            continue
        r_cut = r_starts[k]
        d_end_prev = d_ends[k - 1]
        d_start_curr = d_starts[k]

        avail_left = min(
            half_fade,
            r_cut - r_starts[k - 1],
            d_end_prev - d_starts[k - 1],
            l_d - d_end_prev,
            l_r - r_cut,
        )
        avail_right = min(
            half_fade,
            r_ends[k] - r_cut,
            d_ends[k] - d_start_curr,
            d_start_curr,
            r_cut,
        )
        span = min(avail_left, avail_right)
        if span <= 1:
            continue

        w_len = 2 * span
        left_dub = dub_2d[d_end_prev - span : d_end_prev + span]
        right_dub = dub_2d[d_start_curr - span : d_start_curr + span]
        fade_out = np.linspace(1.0, 0.0, w_len, dtype=np.float32)[:, None]
        fade_in = 1.0 - fade_out
        out[r_cut - span : r_cut + span] = left_dub * fade_out + right_dub * fade_in

    return (out[:, 0] if is_1d else out), splices
