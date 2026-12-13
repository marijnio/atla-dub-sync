"""Interactive terminal GUI (curses) for monitoring batch remux progress and QC problems."""

from __future__ import annotations

import argparse
import curses
import logging
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.media import EpisodePair, discover_episode_pairs
from src.qc import QCRow, write_qc_report
from src.sync_remux import build_parser, process_episode


@dataclass
class EpisodeStatus:
    """Live status and QC summary for one episode in a batch."""

    episode_id: str
    state: str = "PENDING"  # PENDING | RUNNING | PASS | REVIEW | SKIPPED | ERROR
    stage: str = "Queued"
    segments: int = 0
    review_segments: int = 0
    min_confidence: Optional[float] = None
    max_abs_jump_ms: Optional[float] = None
    duration_delta_ms: Optional[float] = None
    elapsed_sec: Optional[float] = None
    error_message: str = ""


@dataclass(frozen=True)
class ProblemEntry:
    """One warning, QC review issue, or error surfaced in the Problems panel."""

    episode_id: str
    severity: str  # REVIEW | WARN | ERROR
    message: str


@dataclass
class BatchState:
    """Thread-safe shared state between the batch worker and the curses UI."""

    episodes: list[EpisodeStatus] = field(default_factory=list)
    problems: list[ProblemEntry] = field(default_factory=list)
    logs: deque[str] = field(default_factory=lambda: deque(maxlen=250))
    start_time: float = field(default_factory=time.monotonic)
    end_time: Optional[float] = None
    current_episode: Optional[str] = None
    current_stage: str = "Initializing..."
    finished: bool = False
    stop_requested: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)

    def _find_episode(self, episode_id: str) -> Optional[EpisodeStatus]:
        for ep in self.episodes:
            if ep.episode_id == episode_id:
                return ep
        return None

    def set_stage(self, episode_id: str, stage: str) -> None:
        with self.lock:
            self.current_episode = episode_id
            self.current_stage = stage
            ep = self._find_episode(episode_id)
            if ep is not None:
                ep.state = "RUNNING"
                ep.stage = stage

    def mark_skipped(self, episode_id: str, reason: str = "Output exists") -> None:
        with self.lock:
            ep = self._find_episode(episode_id)
            if ep is not None:
                ep.state = "SKIPPED"
                ep.stage = reason
                ep.elapsed_sec = 0.0

    def mark_completed(self, episode_id: str, rows: list[QCRow], elapsed_sec: float) -> None:
        with self.lock:
            ep = self._find_episode(episode_id)
            if ep is None:
                return
            review_rows = [r for r in rows if r.status == "REVIEW"]
            ep.segments = len(rows)
            ep.review_segments = len(review_rows)
            ep.elapsed_sec = elapsed_sec
            if rows:
                ep.min_confidence = min(r.confidence for r in rows)
                ep.max_abs_jump_ms = max(abs(r.mid_act_jump_ms) for r in rows)
                ep.duration_delta_ms = rows[0].duration_delta_ms
            if review_rows:
                ep.state = "REVIEW"
                ep.stage = f"{len(review_rows)}/{len(rows)} seg(s) need review"
                for r in review_rows:
                    self.problems.append(
                        ProblemEntry(
                            episode_id=episode_id,
                            severity="REVIEW",
                            message=f"seg {r.segment_index} @ {r.segment_start_sec:.1f}s: {r.review_reasons}",
                        )
                    )
            else:
                ep.state = "PASS"
                ep.stage = "Completed"

    def mark_error(self, episode_id: str, error_message: str, elapsed_sec: float) -> None:
        with self.lock:
            ep = self._find_episode(episode_id)
            if ep is not None:
                ep.state = "ERROR"
                ep.stage = "Failed"
                ep.elapsed_sec = elapsed_sec
                ep.error_message = error_message
            self.problems.append(
                ProblemEntry(
                    episode_id=episode_id,
                    severity="ERROR",
                    message=error_message,
                )
            )

    def add_log(self, line: str, levelno: int, episode_hint: Optional[str] = None) -> None:
        with self.lock:
            self.logs.append(line)
            if levelno >= logging.WARNING:
                sev = "ERROR" if levelno >= logging.ERROR else "WARN"
                ep_id = episode_hint or self.current_episode or "-"
                self.problems.append(ProblemEntry(episode_id=ep_id, severity=sev, message=line))

    def mark_finished(self) -> None:
        with self.lock:
            self.finished = True
            self.end_time = time.monotonic()
            self.current_episode = None
            self.current_stage = "Stopped by user" if self.stop_requested else "Batch complete"


class TuiLogHandler(logging.Handler):
    """Logging handler that routes log records into BatchState without touching stdout/stderr."""

    def __init__(self, state: BatchState) -> None:
        super().__init__()
        self.state = state

    def emit(self, record: logging.LogRecord) -> None:
        try:
            msg = self.format(record)
            self.state.add_log(msg, record.levelno)
        except Exception:
            self.handleError(record)


def _format_duration(seconds: float) -> str:
    secs = max(0, int(round(seconds)))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


def run_batch_with_state(
    pairs: list[EpisodePair],
    args: argparse.Namespace,
    state: BatchState,
) -> int:
    """Execute the batch pipeline while updating BatchState after every stage and episode."""
    has_errors = False
    try:
        for pair in pairs:
            with state.lock:
                if state.stop_requested:
                    break

            ep = pair.episode_id
            if getattr(args, "skip_existing", False) and not args.dry_run:
                out_mkv = args.output_dir / f"{ep}.mkv"
                if out_mkv.exists():
                    state.mark_skipped(ep)
                    continue

            t0 = time.monotonic()
            try:
                rows = process_episode(
                    pair,
                    args,
                    progress_callback=lambda ep_id, stage: state.set_stage(ep_id, stage),
                )
                elapsed = time.monotonic() - t0
                write_qc_report(args.qc_report, rows, merge_existing=True)
                state.mark_completed(ep, rows, elapsed)
            except Exception as exc:
                elapsed = time.monotonic() - t0
                has_errors = True
                state.mark_error(ep, str(exc), elapsed)
    finally:
        state.mark_finished()

    return 1 if has_errors else 0


def _safe_addstr(win: curses.window, y: int, x: int, text: str, attr: int = 0) -> None:
    max_y, max_x = win.getmaxyx()
    if y < 0 or y >= max_y or x < 0 or x >= max_x:
        return
    avail = max_x - x - 1
    if avail <= 0:
        return
    clipped = text[:avail]
    try:
        win.addstr(y, x, clipped, attr)
    except curses.error:
        pass


def _init_colors() -> dict[str, int]:
    colors = {
        "header": curses.A_BOLD,
        "PASS": curses.A_BOLD,
        "REVIEW": curses.A_BOLD,
        "ERROR": curses.A_BOLD,
        "RUNNING": curses.A_BOLD,
        "SKIPPED": curses.A_DIM,
        "PENDING": curses.A_DIM,
        "WARN": curses.A_BOLD,
        "focus": curses.A_BOLD,
        "dim": curses.A_DIM,
    }
    if curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        curses.init_pair(1, curses.COLOR_GREEN, -1)
        curses.init_pair(2, curses.COLOR_YELLOW, -1)
        curses.init_pair(3, curses.COLOR_RED, -1)
        curses.init_pair(4, curses.COLOR_CYAN, -1)
        curses.init_pair(5, curses.COLOR_WHITE, curses.COLOR_BLUE)
        colors["PASS"] = curses.color_pair(1) | curses.A_BOLD
        colors["REVIEW"] = curses.color_pair(2) | curses.A_BOLD
        colors["WARN"] = curses.color_pair(2) | curses.A_BOLD
        colors["ERROR"] = curses.color_pair(3) | curses.A_BOLD
        colors["RUNNING"] = curses.color_pair(4) | curses.A_BOLD
        colors["header"] = curses.color_pair(5) | curses.A_BOLD
        colors["focus"] = curses.color_pair(4) | curses.A_BOLD
    return colors


def _render_frame(
    stdscr: curses.window,
    state: BatchState,
    args: argparse.Namespace,
    colors: dict[str, int],
    focus_panel: int,
    ep_scroll: int,
    prob_scroll: int,
    problems_only: bool,
) -> tuple[int, int]:
    stdscr.erase()
    max_y, max_x = stdscr.getmaxyx()
    if max_y < 14 or max_x < 50:
        _safe_addstr(stdscr, 0, 0, "Terminal too small (need >= 50x14).", colors["ERROR"])
        stdscr.refresh()
        return ep_scroll, prob_scroll

    with state.lock:
        episodes = list(state.episodes)
        problems = list(state.problems)
        logs = list(state.logs)
        finished = state.finished
        stop_requested = state.stop_requested
        current_ep = state.current_episode
        current_stage = state.current_stage
        now = state.end_time if state.end_time is not None else time.monotonic()
        elapsed = now - state.start_time

    total = len(episodes)
    done_count = sum(1 for e in episodes if e.state in {"PASS", "REVIEW", "ERROR", "SKIPPED"})
    pass_count = sum(1 for e in episodes if e.state == "PASS")
    review_count = sum(1 for e in episodes if e.state == "REVIEW")
    error_count = sum(1 for e in episodes if e.state == "ERROR")
    skipped_count = sum(1 for e in episodes if e.state == "SKIPPED")
    pending_count = total - done_count - (1 if current_ep else 0)

    processed_times = [e.elapsed_sec for e in episodes if e.elapsed_sec is not None and e.state in {"PASS", "REVIEW", "ERROR"}]
    remaining_to_process = sum(1 for e in episodes if e.state in {"PENDING", "RUNNING"})
    if processed_times and remaining_to_process > 0 and not finished:
        avg_sec = sum(processed_times) / len(processed_times)
        eta_str = _format_duration(avg_sec * remaining_to_process)
    elif finished:
        eta_str = "00:00"
    else:
        eta_str = "--:--"

    mode_str = "DRY RUN" if args.dry_run else "FULL REMUX"
    header = (
        f" atla-dub-sync TUI | {mode_str} | Elapsed: {_format_duration(elapsed)} | "
        f"ETA: {eta_str} | q:Quit Tab:Focus ↑↓:Scroll p:ProblemsOnly "
    )
    _safe_addstr(stdscr, 0, 0, header.ljust(max_x - 1), colors["header"])

    # Progress summary (lines 2..4)
    pct = (done_count / total * 100.0) if total > 0 else 100.0
    bar_width = max(10, min(40, max_x - 36))
    filled = int(round(bar_width * (done_count / total))) if total > 0 else bar_width
    bar = "#" * filled + "-" * (bar_width - filled)
    _safe_addstr(stdscr, 2, 1, f"Progress: [{bar}] {done_count}/{total} ({pct:5.1f}%)", curses.A_BOLD)

    counts_line = (
        f"PASS: {pass_count}  REVIEW: {review_count}  ERROR: {error_count}  "
        f"SKIPPED: {skipped_count}  PENDING: {max(0, pending_count)}"
    )
    _safe_addstr(stdscr, 3, 1, counts_line)

    if finished:
        status_text = "Status: Stopped by user. Press 'q' to exit." if stop_requested else "Status: Batch complete! Press 'q' to exit."
        status_attr = colors["WARN"] if stop_requested else colors["PASS"]
    elif stop_requested:
        status_text = f"Status: Stopping after {current_ep or 'current step'}..."
        status_attr = colors["WARN"]
    else:
        status_text = f"Active: {current_ep or '-'} — {current_stage}"
        status_attr = colors["RUNNING"]
    _safe_addstr(stdscr, 4, 1, status_text, status_attr)

    # Layout heights
    log_h = 5 if max_y >= 24 else 3
    body_top = 6
    body_avail = max_y - body_top - log_h - 1
    prob_h = max(5, body_avail // 3)
    ep_h = max(5, body_avail - prob_h)

    # Panel 1: Episodes table
    visible_eps = [e for e in episodes if e.state in {"REVIEW", "ERROR"}] if problems_only else episodes
    filter_tag = " [PROBLEMS ONLY]" if problems_only else ""
    ep_title = f" Episodes ({len(visible_eps)}/{total}){filter_tag} "
    ep_title_attr = colors["focus"] if focus_panel == 0 else curses.A_BOLD
    _safe_addstr(stdscr, body_top, 1, f"──{ep_title}" + "─" * max(0, max_x - len(ep_title) - 5), ep_title_attr)

    col_hdr = f"{'EPISODE':<9} {'STATUS':<8} {'STAGE':<28} {'SEGS':>4} {'MIN CONF':>8} {'MAX JUMP':>10} {'DUR Δ':>9} {'TIME':>7}"
    _safe_addstr(stdscr, body_top + 1, 1, col_hdr, curses.A_UNDERLINE)

    ep_rows_avail = max(1, ep_h - 2)
    max_ep_scroll = max(0, len(visible_eps) - ep_rows_avail)
    ep_scroll = min(max(0, ep_scroll), max_ep_scroll)

    for row_i in range(ep_rows_avail):
        idx = ep_scroll + row_i
        if idx >= len(visible_eps):
            break
        e = visible_eps[idx]
        conf_s = f"{e.min_confidence:.3f}" if e.min_confidence is not None else "-"
        jump_s = f"{e.max_abs_jump_ms:.1f}ms" if e.max_abs_jump_ms is not None else "-"
        dur_s = f"{e.duration_delta_ms:+.1f}ms" if e.duration_delta_ms is not None else "-"
        time_s = _format_duration(e.elapsed_sec) if e.elapsed_sec is not None else "-"
        segs_s = str(e.segments) if e.segments > 0 else "-"
        line = (
            f"{e.episode_id:<9} {e.state:<8} {e.stage[:28]:<28} "
            f"{segs_s:>4} {conf_s:>8} {jump_s:>10} {dur_s:>9} {time_s:>7}"
        )
        _safe_addstr(stdscr, body_top + 2 + row_i, 1, line, colors.get(e.state, 0))

    # Panel 2: Problems & Warnings
    prob_top = body_top + ep_h
    prob_title = f" Problems & Warnings ({len(problems)}) "
    prob_title_attr = colors["focus"] if focus_panel == 1 else curses.A_BOLD
    _safe_addstr(stdscr, prob_top, 1, f"──{prob_title}" + "─" * max(0, max_x - len(prob_title) - 5), prob_title_attr)

    prob_rows_avail = max(1, prob_h - 1)
    max_prob_scroll = max(0, len(problems) - prob_rows_avail)
    prob_scroll = min(max(0, prob_scroll), max_prob_scroll)

    if not problems:
        _safe_addstr(stdscr, prob_top + 1, 2, "No problems detected so far.", colors["PASS"])
    else:
        for row_i in range(prob_rows_avail):
            idx = prob_scroll + row_i
            if idx >= len(problems):
                break
            p = problems[idx]
            line = f"[{p.severity}] {p.episode_id}: {p.message}"
            _safe_addstr(stdscr, prob_top + 1 + row_i, 2, line, colors.get(p.severity, 0))

    # Panel 3: Live Logs
    log_top = prob_top + prob_h
    _safe_addstr(stdscr, log_top, 1, "── Activity Log " + "─" * max(0, max_x - 19), curses.A_BOLD)
    tail_count = max(1, max_y - log_top - 1)
    for row_i, msg in enumerate(logs[-tail_count:]):
        _safe_addstr(stdscr, log_top + 1 + row_i, 2, msg, colors["dim"])

    stdscr.refresh()
    return ep_scroll, prob_scroll


def _curses_main(
    stdscr: curses.window,
    pairs: list[EpisodePair],
    args: argparse.Namespace,
    state: BatchState,
) -> int:
    curses.curs_set(0)
    stdscr.nodelay(True)
    stdscr.keypad(True)
    colors = _init_colors()

    worker_rc: list[int] = [0]

    def _worker() -> None:
        worker_rc[0] = run_batch_with_state(pairs, args, state)

    thread = threading.Thread(target=_worker, name="atla-dub-sync-worker", daemon=True)
    thread.start()

    focus_panel = 0  # 0 = episodes, 1 = problems
    ep_scroll = 0
    prob_scroll = 0
    problems_only = False

    while True:
        ep_scroll, prob_scroll = _render_frame(
            stdscr,
            state,
            args,
            colors,
            focus_panel,
            ep_scroll,
            prob_scroll,
            problems_only,
        )

        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q")):
            with state.lock:
                is_done = state.finished
                if not is_done:
                    state.stop_requested = True
            if is_done:
                break
        elif ch == 9:  # Tab
            focus_panel = 1 - focus_panel
        elif ch in (ord("p"), ord("P")):
            problems_only = not problems_only
            ep_scroll = 0
        elif ch in (curses.KEY_UP, ord("k")):
            if focus_panel == 0:
                ep_scroll = max(0, ep_scroll - 1)
            else:
                prob_scroll = max(0, prob_scroll - 1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            if focus_panel == 0:
                ep_scroll += 1
            else:
                prob_scroll += 1

        time.sleep(0.1)

    thread.join(timeout=2.0)
    return worker_rc[0]


def run_tui(args: argparse.Namespace) -> int:
    """Discover episodes, attach TUI log handler, and launch the curses dashboard."""
    try:
        pairs = discover_episode_pairs(args.remaster_dir, args.dub_dir, episode=args.episode)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if not pairs:
        print(f"No matched episode pairs found between {args.remaster_dir} and {args.dub_dir}.")
        return 0

    state = BatchState(episodes=[EpisodeStatus(episode_id=p.episode_id) for p in pairs])

    root_logger = logging.getLogger()
    prev_handlers = list(root_logger.handlers)
    prev_level = root_logger.level

    tui_handler = TuiLogHandler(state)
    tui_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S"))
    root_logger.handlers = [tui_handler]
    root_logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)

    try:
        rc = curses.wrapper(_curses_main, pairs, args, state)
    finally:
        root_logger.handlers = prev_handlers
        root_logger.setLevel(prev_level)

    pass_count = sum(1 for e in state.episodes if e.state == "PASS")
    review_count = sum(1 for e in state.episodes if e.state == "REVIEW")
    error_count = sum(1 for e in state.episodes if e.state == "ERROR")
    skipped_count = sum(1 for e in state.episodes if e.state == "SKIPPED")
    print(
        f"Batch summary: {pass_count} PASS, {review_count} REVIEW, "
        f"{error_count} ERROR, {skipped_count} SKIPPED. QC report: {args.qc_report}"
    )
    return rc


def main(argv: Optional[list[str]] = None) -> int:
    """Entrypoint for atla-dub-sync-tui."""
    parser = build_parser()
    args = parser.parse_args(argv)
    args.tui = True
    return run_tui(args)


if __name__ == "__main__":
    raise SystemExit(main())
