"""Synthetic and end-to-end tests for atla-dub-sync."""

from __future__ import annotations

import csv
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy import signal as sp_signal

from src.alignment import align_audio, compute_rms_envelope
from src.media import read_wav_float, write_wav_float
from src.qc import build_qc_rows, evaluate_segment_qc, generate_splice_plots, write_qc_report
from src.reconstruct import reconstruct_audio
from src.sync_remux import main as cli_main


def _bandpass_noise(rng: np.random.Generator, n_samples: int, sr: int, lo_hz: float, hi_hz: float) -> np.ndarray:
    noise = rng.standard_normal(n_samples)
    nyq = 0.5 * sr
    sos = sp_signal.butter(4, [lo_hz / nyq, min(hi_hz, 0.90 * nyq) / nyq], btype="bandpass", output="sos")
    return sp_signal.sosfiltfilt(sos, noise).astype(np.float32)


def _generate_shared_music_sfx(n_samples: int, sr: int, seed: int = 101) -> np.ndarray:
    """Create a rich, time-varying shared music + percussion bed with silent edges/break ready for masking."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)

    # Modulated harmonic chord progression (low + mid bands)
    mod1 = 0.55 + 0.45 * np.sin(2.0 * np.pi * 0.42 * t + 0.3) * np.cos(2.0 * np.pi * 0.17 * t)
    mod2 = 0.50 + 0.50 * np.sin(2.0 * np.pi * 0.67 * t + 1.1)
    chord = (
        0.16 * np.sin(2.0 * np.pi * 110.0 * t) * mod1
        + 0.12 * np.sin(2.0 * np.pi * 164.81 * t + 0.5) * mod2
        + 0.10 * np.sin(2.0 * np.pi * 220.0 * t + 1.2) * mod1
        + 0.08 * np.sin(2.0 * np.pi * 329.63 * t) * mod2
    )

    # Irregular percussion / SFX transients spanning mid & high bands (non-periodic so lag is unique)
    perc = np.zeros(n_samples, dtype=np.float64)
    cursor = int(0.4 * sr)
    broadband = _bandpass_noise(rng, n_samples, sr, 500.0, min(3600.0, 0.44 * sr))
    while cursor < n_samples - int(0.25 * sr):
        dur = int(rng.uniform(0.06, 0.18) * sr)
        amp = float(rng.uniform(0.25, 0.55))
        env = np.exp(-np.linspace(0.0, 5.0, dur))
        perc[cursor : cursor + dur] += amp * env * broadband[cursor : cursor + dur]
        # Irregular spacing prevents periodic ambiguity
        cursor += int(rng.uniform(0.28, 0.95) * sr)

    return (chord + perc).astype(np.float32)


def _generate_simulated_voice(
    n_samples: int,
    sr: int,
    lo_hz: float,
    hi_hz: float,
    seed: int,
    silence_mask: np.ndarray,
) -> np.ndarray:
    """Create independent simulated speech bursts in a distinct frequency band."""
    rng = np.random.default_rng(seed)
    voice = np.zeros(n_samples, dtype=np.float32)
    t = np.arange(n_samples, dtype=np.float64) / float(sr)
    f0 = float(rng.uniform(lo_hz, 0.5 * (lo_hz + hi_hz)))
    carrier = (
        0.5 * np.sin(2.0 * np.pi * f0 * t)
        + 0.35 * np.sin(2.0 * np.pi * min(hi_hz, f0 * 1.47) * t + 0.4)
        + 0.25 * _bandpass_noise(rng, n_samples, sr, lo_hz, hi_hz)
    ).astype(np.float32)

    cursor = int(0.8 * sr)
    while cursor < n_samples - int(0.8 * sr):
        dur = int(rng.uniform(0.35, 1.1) * sr)
        end = min(n_samples, cursor + dur)
        if np.all(silence_mask[cursor:end] > 0.5):
            win = np.hanning(end - cursor).astype(np.float32)
            voice[cursor:end] += 0.28 * win * carrier[cursor:end]
        cursor += int(rng.uniform(0.8, 2.2) * sr)
    return voice


def _build_two_act_pair(
    sr: int,
    offset_act1_ms: float,
    offset_act2_ms: float,
    duration_sec: float = 60.0,
    break_start_sec: float = 29.0,
    break_end_sec: float = 31.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate synthetic (remaster, dub) mono arrays with exact ground-truth act offsets.

    Sign convention: offset_ms = (t_remaster - t_dub) * 1000.0.
    """
    n_rem = int(round(duration_sec * sr))
    dub_dur_sec = duration_sec + max(0.0, -min(offset_act1_ms, offset_act2_ms) / 1000.0) + 1.0
    n_dub = int(round(dub_dur_sec * sr))

    # Active mask for Remaster: silence at [0, 1.5s), [29.0, 31.0s), [58.5, 60.0s)
    rem_mask = np.ones(n_rem, dtype=np.float32)
    rem_mask[: int(1.5 * sr)] = 0.0
    rem_mask[int(break_start_sec * sr) : int(break_end_sec * sr)] = 0.0
    rem_mask[int((duration_sec - 1.5) * sr) :] = 0.0

    # Smooth edges slightly to avoid clicks
    fade_n = max(4, int(0.02 * sr))
    for edge in (int(1.5 * sr), int(break_end_sec * sr)):
        rem_mask[edge : edge + fade_n] = np.linspace(0.0, 1.0, fade_n, dtype=np.float32)
    for edge in (int(break_start_sec * sr), int((duration_sec - 1.5) * sr)):
        rem_mask[edge - fade_n : edge] = np.linspace(1.0, 0.0, fade_n, dtype=np.float32)

    shared_full = _generate_shared_music_sfx(max(n_rem, n_dub) + 4 * sr, sr, seed=42)
    shared_rem = shared_full[:n_rem] * rem_mask

    rem_voice = _generate_simulated_voice(n_rem, sr, lo_hz=220.0, hi_hz=550.0, seed=7, silence_mask=rem_mask)
    remaster = (shared_rem + rem_voice).astype(np.float32)

    # Construct Dub by placing Act 1 and Act 2 shared beds at t_dub = t_remaster - offset
    dub_shared = np.zeros(n_dub, dtype=np.float32)
    dub_mask = np.zeros(n_dub, dtype=np.float32)

    break_mid_r = int(round(0.5 * (break_start_sec + break_end_sec) * sr))
    o1 = int(round(offset_act1_ms * sr / 1000.0))
    o2 = int(round(offset_act2_ms * sr / 1000.0))

    # Act 1: remaster [0, break_mid_r) -> dub [0 - o1, break_mid_r - o1)
    for r_lo, r_hi, o_val in ((0, break_mid_r, o1), (break_mid_r, n_rem, o2)):
        d_lo = r_lo - o_val
        d_hi = r_hi - o_val
        src_lo = r_lo + max(0, -d_lo)
        dst_lo = max(0, d_lo)
        dst_hi = min(n_dub, d_hi)
        copy_len = min(r_hi - src_lo, dst_hi - dst_lo)
        if copy_len > 0:
            dub_shared[dst_lo : dst_lo + copy_len] += shared_rem[src_lo : src_lo + copy_len]
            dub_mask[dst_lo : dst_lo + copy_len] = np.maximum(
                dub_mask[dst_lo : dst_lo + copy_len],
                rem_mask[src_lo : src_lo + copy_len],
            )

    # Independent Dub "voice" in a non-overlapping frequency band (700-1300 Hz)
    dub_voice = _generate_simulated_voice(n_dub, sr, lo_hz=700.0, hi_hz=1300.0, seed=99, silence_mask=dub_mask)
    dub = (dub_shared + dub_voice).astype(np.float32)
    return remaster, dub


def test_alignment_positive_offset_and_silence_insertion(tmp_path: Path) -> None:
    """Detect positive initial offset (+420ms) and positive break drift (+1270ms), insert silence, and emit QC."""
    sr = 8000
    gt_act1_ms = 420.0
    gt_act2_ms = 1270.0
    remaster, dub = _build_two_act_pair(sr, offset_act1_ms=gt_act1_ms, offset_act2_ms=gt_act2_ms)

    rem_wav = tmp_path / "remaster.wav"
    dub_wav = tmp_path / "dub.wav"
    write_wav_float(rem_wav, sr, remaster)
    write_wav_float(dub_wav, sr, dub)

    sr_r, rem_loaded = read_wav_float(rem_wav)
    sr_d, dub_loaded = read_wav_float(dub_wav)
    assert sr_r == sr and sr_d == sr

    result = align_audio(rem_loaded, dub_loaded, sample_rate=sr_r, max_offset_sec=10.0)
    assert len(result.segments) == 2

    seg0, seg1 = result.segments
    assert abs(seg0.offset_ms - gt_act1_ms) <= 20.0
    assert abs(seg1.offset_ms - gt_act2_ms) <= 20.0
    assert seg0.confidence >= 0.35
    assert seg1.confidence >= 0.35
    assert seg0.mid_act_jump_ms <= 500.0
    assert seg1.mid_act_jump_ms <= 500.0

    synced, splices = reconstruct_audio(
        dub_loaded,
        sr_d,
        remaster_duration_sec=result.remaster_duration_sec,
        segments=result.segments,
    )
    assert len(splices) == 1
    assert splices[0].action == "insert_silence"
    assert splices[0].splice_rms_db < -30.0
    duration_delta_ms = (len(synced) / float(sr_d) - result.remaster_duration_sec) * 1000.0
    assert abs(duration_delta_ms) <= 1.0

    synced_wav = tmp_path / "synced.wav"
    write_wav_float(synced_wav, sr_d, synced)
    _, synced_loaded = read_wav_float(synced_wav)

    # Re-align remaster vs reconstructed dub: residual offset must be near 0ms in both acts
    re_check = align_audio(rem_loaded, synced_loaded, sample_rate=sr_r, max_offset_sec=5.0)
    for seg in re_check.segments:
        assert abs(seg.offset_ms) <= 10.0

    qc_rows = build_qc_rows("S01E01", result.segments, splices, duration_delta_ms=duration_delta_ms)
    assert len(qc_rows) == 2
    assert all(row.status == "PASS" for row in qc_rows)

    csv_path = write_qc_report(tmp_path / "qc_report.csv", qc_rows)
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8") as f:
        parsed = list(csv.DictReader(f))
    assert len(parsed) == 2
    assert all(r["status"] == "PASS" for r in parsed)

    plots = generate_splice_plots(
        "S01E01",
        rem_loaded,
        synced_loaded,
        sr_r,
        splices,
        result.segments,
        qc_rows,
        tmp_path / "qc_plots",
    )
    assert len(plots) == 1
    assert plots[0].exists()
    assert plots[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_alignment_negative_offset_and_gap_trimming(tmp_path: Path) -> None:
    """Detect negative initial offset (-380ms) and negative break drift (-1180ms), trim gap in silence, and emit QC."""
    sr = 8000
    gt_act1_ms = -380.0
    gt_act2_ms = -1180.0
    remaster, dub = _build_two_act_pair(sr, offset_act1_ms=gt_act1_ms, offset_act2_ms=gt_act2_ms)

    result = align_audio(remaster, dub, sample_rate=sr, max_offset_sec=10.0)
    assert len(result.segments) == 2

    seg0, seg1 = result.segments
    assert abs(seg0.offset_ms - gt_act1_ms) <= 20.0
    assert abs(seg1.offset_ms - gt_act2_ms) <= 20.0
    assert seg0.confidence >= 0.35
    assert seg1.confidence >= 0.35

    synced, splices = reconstruct_audio(
        dub,
        sr,
        remaster_duration_sec=result.remaster_duration_sec,
        segments=result.segments,
    )
    assert len(splices) == 1
    assert splices[0].action == "trim_gap"
    assert splices[0].splice_rms_db < -30.0

    # Verify residual offset after gap trimming is within +-10ms
    re_check = align_audio(remaster, synced, sample_rate=sr, max_offset_sec=5.0)
    for seg in re_check.segments:
        assert abs(seg.offset_ms) <= 10.0

    duration_delta_ms = (len(synced) / float(sr) - result.remaster_duration_sec) * 1000.0
    qc_rows = build_qc_rows("S01E02", result.segments, splices, duration_delta_ms=duration_delta_ms)
    assert all(row.status == "PASS" for row in qc_rows)

    csv_path = write_qc_report(tmp_path / "qc_report.csv", qc_rows)
    assert csv_path.exists()
    plots = generate_splice_plots(
        "S01E02",
        remaster,
        synced,
        sr,
        splices,
        result.segments,
        qc_rows,
        tmp_path / "qc_plots",
    )
    assert len(plots) == 1
    assert plots[0].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_qc_review_flags_and_mid_act_jump_detection() -> None:
    """Verify every QC REVIEW trigger (low confidence, mid-act jump >500ms, duration delta >100ms)."""
    status_ok, reasons_ok = evaluate_segment_qc(confidence=0.80, mid_act_jump_ms=12.0, duration_delta_ms=15.0)
    assert status_ok == "PASS"
    assert reasons_ok == []

    status_conf, reasons_conf = evaluate_segment_qc(confidence=0.34, mid_act_jump_ms=10.0, duration_delta_ms=0.0)
    assert status_conf == "REVIEW"
    assert any("confidence" in r for r in reasons_conf)

    status_jump, reasons_jump = evaluate_segment_qc(confidence=0.80, mid_act_jump_ms=550.0, duration_delta_ms=0.0)
    assert status_jump == "REVIEW"
    assert any("mid_act_jump" in r for r in reasons_jump)

    status_dur, reasons_dur = evaluate_segment_qc(confidence=0.80, mid_act_jump_ms=0.0, duration_delta_ms=-125.0)
    assert status_dur == "REVIEW"
    assert any("duration_delta" in r for r in reasons_dur)

    # Synthetic continuous audio (no silence break) with an unsplit +750ms jump at t=30s
    sr = 8000
    dur_sec = 60.0
    n_rem = int(dur_sec * sr)
    n_dub = int((dur_sec + 2.0) * sr)
    mask = np.ones(n_rem, dtype=np.float32)
    shared = _generate_shared_music_sfx(n_dub + 2 * sr, sr, seed=303)
    remaster = shared[:n_rem] + _generate_simulated_voice(n_rem, sr, 220.0, 520.0, seed=11, silence_mask=mask)

    dub = np.zeros(n_dub, dtype=np.float32)
    half = n_rem // 2
    o1 = int(round(0.200 * sr))
    o2 = int(round(0.950 * sr))
    dub[0 : half - o1] = shared[o1:half]
    dub[half - o2 : n_rem - o2] = shared[half:n_rem]
    dub += _generate_simulated_voice(n_dub, sr, 750.0, 1350.0, seed=22, silence_mask=np.ones(n_dub, dtype=np.float32))

    res = align_audio(remaster, dub, sample_rate=sr, max_offset_sec=10.0)
    assert len(res.segments) == 1
    assert res.segments[0].mid_act_jump_ms > 500.0

    rows = build_qc_rows("S01E03", res.segments, [], duration_delta_ms=0.0)
    assert len(rows) == 1
    assert rows[0].status == "REVIEW"
    assert "mid_act_jump" in rows[0].review_reasons

    # Sanity check: compute_rms_envelope yields finite values
    _, env = compute_rms_envelope(remaster, sr)
    assert len(env) > 0 and np.all(np.isfinite(env))


def test_end_to_end_cli_dry_run_and_remux(tmp_path: Path) -> None:
    """Exercise full CLI on 29.97fps remaster MP4 and multi-audio 23.976fps dub MP4."""
    sr = 48000
    gt_act1_ms = 350.0
    gt_act2_ms = 1050.0
    rem_mono, dub_nld_mono = _build_two_act_pair(
        sr=sr,
        offset_act1_ms=gt_act1_ms,
        offset_act2_ms=gt_act2_ms,
        duration_sec=60.0,
    )
    # Create dummy English stream on dub file so stream auto-selection for 'nld' is exercised
    dub_eng_mono = 0.05 * np.sin(2.0 * np.pi * 440.0 * np.arange(len(dub_nld_mono)) / sr).astype(np.float32)

    rem_wav = tmp_path / "rem_eng.wav"
    dub_eng_wav = tmp_path / "dub_eng.wav"
    dub_nld_wav = tmp_path / "dub_nld.wav"
    write_wav_float(rem_wav, sr, np.column_stack([rem_mono, rem_mono]))
    write_wav_float(dub_eng_wav, sr, np.column_stack([dub_eng_mono, dub_eng_mono]))
    write_wav_float(dub_nld_wav, sr, np.column_stack([dub_nld_mono, dub_nld_mono]))

    remaster_dir = tmp_path / "input" / "remaster"
    dub_dir = tmp_path / "input" / "dub"
    output_dir = tmp_path / "output"
    qc_plots_dir = tmp_path / "qc_plots"
    qc_report = tmp_path / "qc_report.csv"
    remaster_dir.mkdir(parents=True)
    dub_dir.mkdir(parents=True)

    rem_mp4 = remaster_dir / "ATLA.S01E01.Remaster.mp4"
    dub_mp4 = dub_dir / "ATLA.S01E01.Dub.mp4"

    # 29.97 fps MP4 with single eng audio stream
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=black:s=160x90:r=30000/1001:d=60",
            "-i",
            str(rem_wav),
            "-c:v",
            "mpeg4",
            "-q:v",
            "12",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-metadata:s:a:0",
            "language=eng",
            "-shortest",
            str(rem_mp4),
        ],
        check=True,
    )

    # 23.976 fps MP4 with eng (stream 1) + nld (stream 2)
    dub_dur_sec = len(dub_nld_mono) / float(sr)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c=black:s=160x90:r=24000/1001:d={dub_dur_sec:.3f}",
            "-i",
            str(dub_eng_wav),
            "-i",
            str(dub_nld_wav),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-map",
            "2:a:0",
            "-c:v",
            "mpeg4",
            "-q:v",
            "12",
            "-c:a",
            "aac",
            "-b:a",
            "128k",
            "-metadata:s:a:0",
            "language=eng",
            "-metadata:s:a:1",
            "language=nld",
            str(dub_mp4),
        ],
        check=True,
    )

    # 1. Dry run: generates QC report and plots, writes no MKV
    rc_dry = cli_main(
        [
            "--episode",
            "S01E01",
            "--remaster-dir",
            str(remaster_dir),
            "--dub-dir",
            str(dub_dir),
            "--output-dir",
            str(output_dir),
            "--qc-report",
            str(qc_report),
            "--qc-plots-dir",
            str(qc_plots_dir),
            "--dry-run",
        ]
    )
    assert rc_dry == 0
    assert not (output_dir / "S01E01.mkv").exists()
    assert qc_report.exists()
    assert len(list(qc_plots_dir.glob("S01E01_splice_*.png"))) == 1

    # 2. Full remux run with before/after still sampling
    stills_dir = tmp_path / "stills"
    rc_full = cli_main(
        [
            "--episode",
            "S01E01",
            "--remaster-dir",
            str(remaster_dir),
            "--dub-dir",
            str(dub_dir),
            "--output-dir",
            str(output_dir),
            "--qc-report",
            str(qc_report),
            "--qc-plots-dir",
            str(qc_plots_dir),
            "--sample-stills",
            "2",
            "--stills-dir",
            str(stills_dir),
        ]
    )
    assert rc_full == 0

    out_mkv = output_dir / "S01E01.mkv"
    assert out_mkv.exists()

    before_stills = sorted(stills_dir.glob("S01E01_sample_*_before.png"))
    after_stills = sorted(stills_dir.glob("S01E01_sample_*_after.png"))
    compare_stills = sorted(stills_dir.glob("S01E01_sample_*_compare.png"))
    assert len(before_stills) == 2
    assert len(after_stills) == 2
    assert len(compare_stills) == 2
    assert all(p.stat().st_size > 0 for p in before_stills + after_stills + compare_stills)

    # Verify mkvmerge output track structure and flags
    mkv_info = json.loads(subprocess.check_output(["mkvmerge", "-J", str(out_mkv)], text=True))
    video_tracks = [t for t in mkv_info["tracks"] if t["type"] == "video"]
    audio_tracks = [t for t in mkv_info["tracks"] if t["type"] == "audio"]
    assert len(video_tracks) == 1
    assert len(audio_tracks) == 2

    orig_audio = audio_tracks[0]
    synced_audio = audio_tracks[1]
    assert orig_audio["properties"]["default_track"] is False
    assert synced_audio["properties"]["language_ietf"] == "nl"
    assert synced_audio["properties"]["language"] == "dut"
    assert synced_audio["properties"]["default_track"] is True
    assert synced_audio["properties"].get("track_name") == "Dutch (Synced)"

    # Verify QC report metrics
    with qc_report.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert abs(float(rows[0]["applied_offset_ms"]) - gt_act1_ms) <= 20.0
    assert abs(float(rows[1]["applied_offset_ms"]) - gt_act2_ms) <= 20.0
    assert all(abs(float(r["duration_delta_ms"])) <= 100.0 for r in rows)
    assert all(r["status"] == "PASS" for r in rows)
