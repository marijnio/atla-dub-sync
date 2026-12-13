"""Automated quality control (QC) evaluation, CSV reporting, and splice waveform plotting."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import numpy as np

from src.alignment import SegmentAlignment, compute_rms_envelope
from src.media import extract_video_still
from src.reconstruct import SpliceRecord

MIN_CONFIDENCE = 0.35
MAX_MID_ACT_JUMP_MS = 500.0
MAX_DURATION_DELTA_MS = 100.0

QC_CSV_COLUMNS = [
    "episode",
    "segment_index",
    "segment_start_sec",
    "segment_end_sec",
    "splice_timestamp_sec",
    "applied_offset_ms",
    "offset_delta_ms",
    "mid_act_jump_ms",
    "confidence",
    "duration_delta_ms",
    "status",
    "review_reasons",
]


@dataclass(frozen=True)
class QCRow:
    """One QC record per aligned act/segment in an episode."""

    episode: str
    segment_index: int
    segment_start_sec: float
    segment_end_sec: float
    splice_timestamp_sec: float
    applied_offset_ms: float
    offset_delta_ms: float
    mid_act_jump_ms: float
    confidence: float
    duration_delta_ms: float
    status: str
    review_reasons: str


def evaluate_segment_qc(
    confidence: float,
    mid_act_jump_ms: float,
    duration_delta_ms: float,
    min_confidence: float = MIN_CONFIDENCE,
    max_mid_act_jump_ms: float = MAX_MID_ACT_JUMP_MS,
    max_duration_delta_ms: float = MAX_DURATION_DELTA_MS,
) -> tuple[str, list[str]]:
    """Evaluate QC pass/review criteria for a single aligned segment."""
    reasons: list[str] = []
    if confidence < min_confidence:
        reasons.append(f"confidence<{min_confidence:.2f} ({confidence:.3f})")
    if abs(mid_act_jump_ms) > max_mid_act_jump_ms:
        reasons.append(f"mid_act_jump>{max_mid_act_jump_ms:.0f}ms ({mid_act_jump_ms:.1f}ms)")
    if abs(duration_delta_ms) > max_duration_delta_ms:
        reasons.append(f"duration_delta>{max_duration_delta_ms:.0f}ms ({duration_delta_ms:.1f}ms)")
    return ("PASS", []) if not reasons else ("REVIEW", reasons)


def build_qc_rows(
    episode: str,
    segments: list[SegmentAlignment],
    splices: list[SpliceRecord],
    duration_delta_ms: float,
    min_confidence: float = MIN_CONFIDENCE,
    max_mid_act_jump_ms: float = MAX_MID_ACT_JUMP_MS,
    max_duration_delta_ms: float = MAX_DURATION_DELTA_MS,
) -> list[QCRow]:
    """Build QCRow objects for all aligned segments of an episode."""
    splice_by_idx = {sp.splice_index: sp for sp in splices}
    rows: list[QCRow] = []

    for idx, seg in enumerate(segments):
        if seg.segment_index == 0:
            splice_ts = seg.start_sec
            offset_delta = seg.offset_ms
        else:
            sp = splice_by_idx.get(seg.segment_index)
            if sp is not None:
                splice_ts = sp.timestamp_sec
                offset_delta = sp.delta_ms
            else:
                splice_ts = seg.start_sec
                offset_delta = seg.offset_ms - segments[idx - 1].offset_ms

        status, reasons = evaluate_segment_qc(
            confidence=seg.confidence,
            mid_act_jump_ms=seg.mid_act_jump_ms,
            duration_delta_ms=duration_delta_ms,
            min_confidence=min_confidence,
            max_mid_act_jump_ms=max_mid_act_jump_ms,
            max_duration_delta_ms=max_duration_delta_ms,
        )
        rows.append(
            QCRow(
                episode=episode,
                segment_index=seg.segment_index,
                segment_start_sec=seg.start_sec,
                segment_end_sec=seg.end_sec,
                splice_timestamp_sec=splice_ts,
                applied_offset_ms=seg.offset_ms,
                offset_delta_ms=offset_delta,
                mid_act_jump_ms=seg.mid_act_jump_ms,
                confidence=seg.confidence,
                duration_delta_ms=duration_delta_ms,
                status=status,
                review_reasons="; ".join(reasons),
            )
        )

    return rows


def _row_to_dict(row: QCRow) -> dict[str, str]:
    return {
        "episode": row.episode,
        "segment_index": str(row.segment_index),
        "segment_start_sec": f"{row.segment_start_sec:.3f}",
        "segment_end_sec": f"{row.segment_end_sec:.3f}",
        "splice_timestamp_sec": f"{row.splice_timestamp_sec:.3f}",
        "applied_offset_ms": f"{row.applied_offset_ms:.2f}",
        "offset_delta_ms": f"{row.offset_delta_ms:.2f}",
        "mid_act_jump_ms": f"{row.mid_act_jump_ms:.2f}",
        "confidence": f"{row.confidence:.4f}",
        "duration_delta_ms": f"{row.duration_delta_ms:.2f}",
        "status": row.status,
        "review_reasons": row.review_reasons,
    }


def write_qc_report(
    csv_path: Path,
    rows: list[QCRow],
    merge_existing: bool = False,
) -> Path:
    """Write QC metrics to csv_path, optionally preserving rows from other episodes."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new_dicts = [_row_to_dict(r) for r in rows]
    new_episodes = {r.episode for r in rows}

    combined: list[dict[str, str]] = []
    if merge_existing and csv_path.exists():
        with csv_path.open("r", newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for existing in reader:
                if existing.get("episode") not in new_episodes:
                    combined.append(existing)

    combined.extend(new_dicts)
    combined.sort(key=lambda d: (d.get("episode", ""), int(d.get("segment_index", "0"))))

    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=QC_CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(combined)

    return csv_path


def generate_splice_plots(
    episode: str,
    remaster_mono: np.ndarray,
    synced_mono: np.ndarray,
    sample_rate: int,
    splices: list[SpliceRecord],
    segments: list[SegmentAlignment],
    qc_rows: list[QCRow],
    output_dir: Path,
    window_sec: float = 10.0,
) -> list[Path]:
    """Generate +-10s waveform & RMS envelope inspection PNGs for every splice point."""
    output_dir.mkdir(parents=True, exist_ok=True)
    qc_by_seg = {r.segment_index: r for r in qc_rows}
    seg_by_idx = {s.segment_index: s for s in segments}
    total_dur = min(len(remaster_mono), len(synced_mono)) / float(sample_rate)

    targets: list[SpliceRecord] = list(splices)
    if not targets and segments:
        first = segments[0]
        targets = [
            SpliceRecord(
                splice_index=0,
                timestamp_sec=0.0,
                offset_before_ms=first.offset_ms,
                offset_after_ms=first.offset_ms,
                delta_ms=0.0,
                action="initial_align",
                splice_rms_db=-90.0,
            )
        ]

    created: list[Path] = []
    for sp in targets:
        t_center = sp.timestamp_sec
        t_lo = max(0.0, t_center - window_sec)
        t_hi = min(total_dur, t_center + window_sec)
        if t_hi <= t_lo:
            continue

        i_lo = int(round(t_lo * sample_rate))
        i_hi = int(round(t_hi * sample_rate))
        rem_slice = remaster_mono[i_lo:i_hi]
        syn_slice = synced_mono[i_lo:i_hi]
        n_pts = min(len(rem_slice), len(syn_slice))
        if n_pts < 2:
            continue
        rem_slice = rem_slice[:n_pts]
        syn_slice = syn_slice[:n_pts]

        t_axis = t_lo + np.arange(n_pts, dtype=np.float64) / float(sample_rate)

        # Normalize slices independently to peak=1 for visual comparison of timing
        rem_peak = max(float(np.max(np.abs(rem_slice))), 1e-6)
        syn_peak = max(float(np.max(np.abs(syn_slice))), 1e-6)
        rem_norm = rem_slice / rem_peak
        syn_norm = syn_slice / syn_peak

        env_t_rem, env_rem = compute_rms_envelope(rem_norm, sample_rate, win_sec=0.050, hop_sec=0.010)
        env_t_syn, env_syn = compute_rms_envelope(syn_norm, sample_rate, win_sec=0.050, hop_sec=0.010)

        qc_row = qc_by_seg.get(sp.splice_index)
        seg = seg_by_idx.get(sp.splice_index)
        conf_val = qc_row.confidence if qc_row else (seg.confidence if seg else 0.0)
        status_val = qc_row.status if qc_row else "PASS"

        fig, axes = plt.subplots(3, 1, figsize=(14, 7), sharex=True, dpi=130)

        # Panel 1: Remaster waveform
        axes[0].plot(t_axis, rem_norm, color="#1f77b4", linewidth=0.6)
        axes[0].axvline(t_center, color="#d62728", linestyle="--", linewidth=1.2, label="Splice point")
        axes[0].set_ylabel("Remaster")
        axes[0].set_ylim(-1.08, 1.08)
        axes[0].grid(alpha=0.25)
        axes[0].legend(loc="upper right", fontsize=8)

        # Panel 2: Synced Dub waveform
        axes[1].plot(t_axis, syn_norm, color="#2ca02c", linewidth=0.6)
        axes[1].axvline(t_center, color="#d62728", linestyle="--", linewidth=1.2, label="Splice point")
        if sp.action == "insert_silence" and sp.delta_ms > 0:
            half_gap = 0.5 * (sp.delta_ms / 1000.0)
            axes[1].axvspan(
                t_center - half_gap,
                t_center + half_gap,
                color="#ffbf00",
                alpha=0.25,
                label=f"Inserted silence ({sp.delta_ms:.0f} ms)",
            )
        axes[1].set_ylabel("Synced Dub")
        axes[1].set_ylim(-1.08, 1.08)
        axes[1].grid(alpha=0.25)
        axes[1].legend(loc="upper right", fontsize=8)

        # Panel 3: Overlaid RMS envelopes
        axes[2].plot(t_lo + env_t_rem, env_rem, color="#1f77b4", linewidth=1.1, alpha=0.85, label="Remaster RMS")
        axes[2].plot(t_lo + env_t_syn, env_syn, color="#2ca02c", linewidth=1.1, alpha=0.85, label="Synced Dub RMS")
        axes[2].axvline(t_center, color="#d62728", linestyle="--", linewidth=1.2)
        axes[2].set_ylabel("RMS Env")
        axes[2].set_xlabel("Timeline Position (seconds)")
        axes[2].grid(alpha=0.25)
        axes[2].legend(loc="upper right", fontsize=8)

        title = (
            f"{episode} | Splice #{sp.splice_index} @ {t_center:.2f}s ({sp.action}) | "
            f"Offset: {sp.offset_before_ms:+.1f} -> {sp.offset_after_ms:+.1f} ms "
            f"(delta {sp.delta_ms:+.1f} ms) | Conf: {conf_val:.3f} | Status: {status_val}"
        )
        fig.suptitle(title, fontsize=11, fontweight="bold")
        fig.tight_layout(rect=(0, 0, 1, 0.96))

        out_path = output_dir / f"{episode}_splice_{sp.splice_index:02d}_{t_center:.1f}s.png"
        fig.savefig(out_path)
        plt.close(fig)
        created.append(out_path)

    return created


def _lookup_offset_ms(timestamp_sec: float, segments: list[SegmentAlignment]) -> float:
    """Return the alignment offset (ms) for the segment covering timestamp_sec."""
    if not segments:
        return 0.0
    for seg in segments:
        if seg.start_sec <= timestamp_sec <= seg.end_sec:
            return seg.offset_ms
    closest = min(
        segments,
        key=lambda seg: min(abs(timestamp_sec - seg.start_sec), abs(timestamp_sec - seg.end_sec)),
    )
    return closest.offset_ms


def sample_before_after_stills(
    episode: str,
    before_video_path: Path,
    after_video_path: Path,
    segments: list[SegmentAlignment],
    duration_sec: float,
    output_dir: Path,
    num_samples: int = 3,
    before_stream_index: Optional[int] = None,
    after_stream_index: Optional[int] = None,
    before_label: str = "Before (Dub Source)",
    after_label: str = "After (Remaster)",
) -> list[Path]:
    """Sample matching before/after video stills and side-by-side comparison PNGs."""
    if num_samples <= 0 or duration_sec <= 0.0:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    if num_samples == 1:
        timestamps = [0.5 * duration_sec]
    else:
        timestamps = [
            float(t)
            for t in np.linspace(0.12 * duration_sec, 0.88 * duration_sec, num_samples)
        ]

    created: list[Path] = []
    for idx, rem_ts in enumerate(timestamps, start=1):
        offset_ms = _lookup_offset_ms(rem_ts, segments)
        dub_ts = max(0.0, rem_ts - offset_ms / 1000.0)

        stem = f"{episode}_sample_{idx:02d}_{rem_ts:.1f}s"
        before_png = output_dir / f"{stem}_before.png"
        after_png = output_dir / f"{stem}_after.png"
        compare_png = output_dir / f"{stem}_compare.png"

        extract_video_still(
            before_video_path,
            dub_ts,
            before_png,
            video_stream_index=before_stream_index,
        )
        extract_video_still(
            after_video_path,
            rem_ts,
            after_png,
            video_stream_index=after_stream_index,
        )

        before_img = mpimg.imread(before_png)
        after_img = mpimg.imread(after_png)
        bh, bw = before_img.shape[:2]
        ah, aw = after_img.shape[:2]

        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), dpi=130)
        axes[0].imshow(before_img)
        axes[0].set_title(f"{before_label} @ {dub_ts:.2f}s ({bw}x{bh})", fontsize=10)
        axes[0].axis("off")

        axes[1].imshow(after_img)
        axes[1].set_title(f"{after_label} @ {rem_ts:.2f}s ({aw}x{ah})", fontsize=10)
        axes[1].axis("off")

        fig.suptitle(
            f"{episode} | Sample #{idx} | Matched Offset: {offset_ms:+.1f} ms",
            fontsize=11,
            fontweight="bold",
        )
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        fig.savefig(compare_png)
        plt.close(fig)

        created.extend([before_png, after_png, compare_png])

    return created
