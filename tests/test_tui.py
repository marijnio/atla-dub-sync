"""Tests for the TUI batch state, log handler, and resilient batch worker."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import patch

from src.media import EpisodePair, extract_episode_id
from src.qc import QCRow
from src.sync_remux import build_parser
from src.tui import BatchState, EpisodeStatus, TuiLogHandler, run_batch_with_state


def _make_qc_row(episode: str, seg_idx: int, status: str, reasons: str = "") -> QCRow:
    return QCRow(
        episode=episode,
        segment_index=seg_idx,
        segment_start_sec=float(seg_idx * 100),
        segment_end_sec=float((seg_idx + 1) * 100),
        splice_timestamp_sec=float(seg_idx * 100),
        applied_offset_ms=120.0,
        offset_delta_ms=10.0,
        mid_act_jump_ms=15.0 if status == "PASS" else 900.0,
        confidence=0.82 if status == "PASS" else 0.21,
        duration_delta_ms=5.0,
        status=status,
        review_reasons=reasons,
    )


def test_tui_log_handler_captures_warnings_as_problems() -> None:
    state = BatchState(episodes=[EpisodeStatus(episode_id="S01E01")])
    state.set_stage("S01E01", "Probing media")

    handler = TuiLogHandler(state)
    test_logger = logging.getLogger("test_tui_handler")
    test_logger.setLevel(logging.INFO)
    test_logger.handlers = [handler]

    test_logger.info("Normal info message")
    test_logger.warning("Possible PAL vs NTSC mismatch")

    assert len(state.logs) == 2
    assert len(state.problems) == 1
    assert state.problems[0].episode_id == "S01E01"
    assert state.problems[0].severity == "WARN"
    assert "PAL vs NTSC" in state.problems[0].message


def test_run_batch_with_state_handles_pass_review_skip_and_error(tmp_path: Path) -> None:
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True)
    (out_dir / "S01E04.mkv").write_bytes(b"existing")

    pairs = [
        EpisodePair("S01E01", tmp_path / "r1.mp4", tmp_path / "d1.mp4"),
        EpisodePair("S01E02", tmp_path / "r2.mp4", tmp_path / "d2.mp4"),
        EpisodePair("S01E03", tmp_path / "r3.mp4", tmp_path / "d3.mp4"),
        EpisodePair("S01E04", tmp_path / "r4.mp4", tmp_path / "d4.mp4"),
    ]
    args = build_parser().parse_args(
        [
            "--output-dir",
            str(out_dir),
            "--qc-report",
            str(tmp_path / "qc_report.csv"),
            "--skip-existing",
        ]
    )
    state = BatchState(episodes=[EpisodeStatus(episode_id=p.episode_id) for p in pairs])

    def fake_process_episode(pair: EpisodePair, _args, progress_callback=None) -> list[QCRow]:
        if progress_callback:
            progress_callback(pair.episode_id, "Aligning segments")
        if pair.episode_id == "S01E01":
            return [_make_qc_row("S01E01", 0, "PASS")]
        if pair.episode_id == "S01E02":
            return [
                _make_qc_row("S01E02", 0, "PASS"),
                _make_qc_row("S01E02", 1, "REVIEW", "confidence<0.35 (0.210)"),
            ]
        raise RuntimeError("Corrupt input stream")

    with patch("src.tui.process_episode", side_effect=fake_process_episode):
        rc = run_batch_with_state(pairs, args, state)

    assert rc == 1  # because S01E03 raised an error
    assert state.finished is True
    by_id = {e.episode_id: e for e in state.episodes}
    assert by_id["S01E01"].state == "PASS"
    assert by_id["S01E02"].state == "REVIEW"
    assert by_id["S01E02"].review_segments == 1
    assert by_id["S01E03"].state == "ERROR"
    assert "Corrupt input stream" in by_id["S01E03"].error_message
    assert by_id["S01E04"].state == "SKIPPED"

    assert len(state.problems) == 2
    assert state.problems[0].severity == "REVIEW"
    assert state.problems[0].episode_id == "S01E02"
    assert state.problems[1].severity == "ERROR"
    assert state.problems[1].episode_id == "S01E03"
    assert (tmp_path / "qc_report.csv").exists()


def test_extract_episode_id_supports_compact_numbering() -> None:
    assert extract_episode_id("101 - The Boy in the Iceberg.mp4") == "S01E01"
    assert extract_episode_id("215 - The Tales of Ba Sing Se (1080p x265).mkv") == "S02E15"
    assert extract_episode_id("321 - Sozin's Comet Part 4.mp4") == "S03E21"
    assert extract_episode_id("Avatar.1080p.x264.mkv") is None
