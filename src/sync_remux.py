"""CLI orchestrator for dynamic audio alignment and MKV remuxing."""

from __future__ import annotations

import argparse
import logging
import sys
import tempfile
from pathlib import Path
from typing import Callable, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.alignment import AlignmentResult, align_audio
from src.media import (
    EpisodePair,
    default_track_name,
    discover_episode_pairs,
    encode_audio,
    extract_full_wav,
    extract_mono_wav,
    measure_post_mux_duration_delta_ms,
    probe_media,
    read_wav_float,
    remux_mkv,
    resolve_output_lang,
    select_audio_stream,
    write_wav_float,
)
from src.qc import QCRow, build_qc_rows, generate_splice_plots, sample_before_after_stills, write_qc_report
from src.reconstruct import SpliceRecord, reconstruct_audio

logger = logging.getLogger("atla_dub_sync")


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="atla-dub-sync",
        description="Dynamically align and remux dubbed audio tracks onto remastered video masters.",
    )
    parser.add_argument(
        "--episode",
        type=str,
        default=None,
        help="Single episode ID to process (e.g., S01E01). Omit to batch-process all matched pairs.",
    )
    parser.add_argument(
        "--remaster-dir",
        type=Path,
        default=Path("input/remaster"),
        help="Directory containing remastered video files (default: input/remaster).",
    )
    parser.add_argument(
        "--dub-dir",
        type=Path,
        default=Path("input/dub"),
        help="Directory containing dubbed media/audio files (default: input/dub).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Output directory for synced MKV files (default: output).",
    )
    parser.add_argument(
        "--qc-report",
        type=Path,
        default=Path("qc_report.csv"),
        help="Path for the generated QC CSV report (default: qc_report.csv).",
    )
    parser.add_argument(
        "--qc-plots-dir",
        type=Path,
        default=Path("qc_plots"),
        help="Directory for +-10s splice waveform QC PNGs (default: qc_plots).",
    )
    parser.add_argument(
        "--lang",
        type=str,
        default="nld",
        help="Target dub stream language to locate via ffprobe (default: nld).",
    )
    parser.add_argument(
        "--output-lang",
        type=str,
        default=None,
        help="Language tag written into the output MKV track (default: auto-mapped, e.g. nld -> nl).",
    )
    parser.add_argument(
        "--track-name",
        type=str,
        default=None,
        help="Track title for the synced dub stream in MKV (default: e.g. 'Dutch (Synced)').",
    )
    parser.add_argument(
        "--dub-stream-index",
        type=int,
        default=None,
        help="Explicit ffprobe stream index to use from the dub file (overrides --lang).",
    )
    parser.add_argument(
        "--remaster-stream-index",
        type=int,
        default=None,
        help="Explicit ffprobe audio stream index to use as the reference track in the remaster.",
    )
    parser.add_argument(
        "--codec",
        choices=["aac", "ac3"],
        default="aac",
        help="Audio codec for the reconstructed dub track (default: aac).",
    )
    parser.add_argument(
        "--bitrate",
        type=str,
        default=None,
        help="Encoder bitrate override (e.g., 256k, 384k, 640k). Defaults to high bitrate by codec/channels.",
    )
    parser.add_argument(
        "--analysis-sr",
        type=int,
        default=8000,
        help="Mono sample rate (Hz) used for alignment analysis (default: 8000).",
    )
    parser.add_argument(
        "--max-offset",
        type=float,
        default=30.0,
        help="Maximum cross-correlation offset search window in seconds (default: 30.0).",
    )
    parser.add_argument(
        "--min-silence",
        type=float,
        default=0.4,
        help="Minimum silence duration (seconds) to consider as a commercial/act break (default: 0.4).",
    )
    parser.add_argument(
        "--min-act-sec",
        type=float,
        default=10.0,
        help="Minimum act length (seconds) between candidate break points (default: 10.0).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Compute offsets and generate QC CSV + splice plots without encoding or writing final MKVs.",
    )
    parser.add_argument(
        "--sample-stills",
        nargs="?",
        const=3,
        default=0,
        type=int,
        help="Sample N before/after video stills per episode (default when flag is passed: 3).",
    )
    parser.add_argument(
        "--stills-dir",
        type=Path,
        default=Path("stills"),
        help="Directory for sampled before/after video stills (default: stills).",
    )
    parser.add_argument(
        "--skip-existing",
        action="store_true",
        help="Skip episodes whose output MKV already exists in --output-dir (ignored with --dry-run).",
    )
    parser.add_argument(
        "--tui",
        action="store_true",
        help="Launch the interactive terminal GUI showing batch progress and problematic episodes.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable verbose debug logging.",
    )
    return parser


def _check_pal_ntsc_warning(rem_fps: float, dub_fps: float, episode_id: str) -> None:
    if rem_fps <= 0.0 or dub_fps <= 0.0:
        return
    rem_is_pal = 24.5 <= rem_fps <= 25.5
    dub_is_pal = 24.5 <= dub_fps <= 25.5
    if rem_is_pal != dub_is_pal:
        logger.warning(
            "[%s] Possible PAL (25 fps) vs NTSC (23.976/29.97 fps) mismatch detected "
            "(remaster=%.3f fps, dub=%.3f fps). A ~4.27%% playback speed difference will cause continuous drift.",
            episode_id,
            rem_fps,
            dub_fps,
        )


def process_episode(
    pair: EpisodePair,
    args: argparse.Namespace,
    progress_callback: Optional[Callable[[str, str], None]] = None,
) -> list[QCRow]:
    """Run full alignment, optional encoding/remuxing, and QC for one episode pair."""
    ep = pair.episode_id

    def _report(stage: str) -> None:
        if progress_callback is not None:
            progress_callback(ep, stage)

    output_lang = args.output_lang or resolve_output_lang(args.lang)
    track_name = args.track_name or default_track_name(output_lang)

    _report("Probing media")
    rem_info = probe_media(pair.remaster_path)
    dub_info = probe_media(pair.dub_path)

    rem_fps = rem_info.video_streams[0].fps if rem_info.video_streams else 0.0
    dub_fps = dub_info.video_streams[0].fps if dub_info.video_streams else 0.0
    _check_pal_ntsc_warning(rem_fps, dub_fps, ep)

    rem_audio_stream = select_audio_stream(rem_info, lang=None, stream_index=args.remaster_stream_index)
    dub_audio_stream = select_audio_stream(dub_info, lang=args.lang, stream_index=args.dub_stream_index)

    logger.info(
        "[%s] Remaster: %s (%.3f fps, %.2fs, ref audio stream=%d [%s, %s])",
        ep,
        pair.remaster_path.name,
        rem_fps,
        rem_info.duration_sec,
        rem_audio_stream.index,
        rem_audio_stream.language or "und",
        rem_audio_stream.codec_name,
    )
    logger.info(
        "[%s] Dub:      %s (%.3f fps, %.2fs, target audio stream=%d [%s, %s, %dch])",
        ep,
        pair.dub_path.name,
        dub_fps,
        dub_info.duration_sec,
        dub_audio_stream.index,
        dub_audio_stream.language or "und",
        dub_audio_stream.codec_name,
        dub_audio_stream.channels,
    )

    with tempfile.TemporaryDirectory(prefix=f"atla_dub_sync_{ep}_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        rem_mono_wav = tmp_dir / f"{ep}_remaster_{args.analysis_sr}.wav"
        dub_mono_wav = tmp_dir / f"{ep}_dub_{args.analysis_sr}.wav"

        _report("Extracting audio")
        extract_mono_wav(pair.remaster_path, rem_mono_wav, rem_audio_stream.index, sample_rate=args.analysis_sr)
        extract_mono_wav(pair.dub_path, dub_mono_wav, dub_audio_stream.index, sample_rate=args.analysis_sr)

        sr_rem, rem_mono = read_wav_float(rem_mono_wav)
        sr_dub, dub_mono = read_wav_float(dub_mono_wav)
        if sr_rem != sr_dub:
            raise RuntimeError(f"Sample rate mismatch after extraction: {sr_rem} vs {sr_dub}")

        _report("Aligning segments")
        alignment: AlignmentResult = align_audio(
            rem_mono,
            dub_mono,
            sample_rate=sr_rem,
            max_offset_sec=args.max_offset,
            min_silence_sec=args.min_silence,
            min_act_sec=args.min_act_sec,
        )

        target_duration_sec = rem_info.duration_sec if rem_info.duration_sec > 0.0 else alignment.remaster_duration_sec

        for seg in alignment.segments:
            logger.info(
                "[%s] Act %d [%.2fs - %.2fs]: offset=%+.1f ms, conf=%.3f, mid_act_jump=%.1f ms",
                ep,
                seg.segment_index,
                seg.start_sec,
                seg.end_sec,
                seg.offset_ms,
                seg.confidence,
                seg.mid_act_jump_ms,
            )

        _report("Reconstructing audio")
        synced_analysis, splices_analysis = reconstruct_audio(
            dub_mono,
            sr_dub,
            remaster_duration_sec=alignment.remaster_duration_sec,
            segments=alignment.segments,
        )

        splices_for_qc: list[SpliceRecord] = splices_analysis
        if args.dry_run:
            duration_delta_ms = (len(synced_analysis) / float(sr_dub) - alignment.remaster_duration_sec) * 1000.0
            logger.info("[%s] Dry run complete — skipping encode and MKV mux.", ep)
        else:
            dub_full_wav = tmp_dir / f"{ep}_dub_full.wav"
            extract_full_wav(pair.dub_path, dub_full_wav, dub_audio_stream.index)
            full_sr, dub_full = read_wav_float(dub_full_wav)

            synced_full, splices_full = reconstruct_audio(
                dub_full,
                full_sr,
                remaster_duration_sec=target_duration_sec,
                segments=alignment.segments,
            )
            splices_for_qc = splices_full

            reconstructed_wav = tmp_dir / f"{ep}_synced.wav"
            write_wav_float(reconstructed_wav, full_sr, synced_full)

            _report("Encoding audio")
            channels = 1 if synced_full.ndim == 1 else synced_full.shape[1]
            ext = ".m4a" if args.codec == "aac" else ".ac3"
            encoded_audio = tmp_dir / f"{ep}_synced{ext}"
            encode_audio(
                reconstructed_wav,
                encoded_audio,
                codec=args.codec,
                bitrate=args.bitrate,
                channels=channels,
            )

            _report("Remuxing MKV")
            output_mkv = args.output_dir / f"{ep}.mkv"
            remux_mkv(
                remaster_path=pair.remaster_path,
                dub_audio_path=encoded_audio,
                output_mkv=output_mkv,
                output_lang=output_lang,
                track_name=track_name,
            )
            duration_delta_ms = measure_post_mux_duration_delta_ms(
                output_mkv=output_mkv,
                remaster_duration_sec=target_duration_sec,
                output_lang=output_lang,
            )
            logger.info("[%s] Wrote %s (post-mux duration delta: %+.1f ms)", ep, output_mkv, duration_delta_ms)

        _report("Running QC & plots")
        qc_rows = build_qc_rows(
            episode=ep,
            segments=alignment.segments,
            splices=splices_for_qc,
            duration_delta_ms=duration_delta_ms,
        )
        plots = generate_splice_plots(
            episode=ep,
            remaster_mono=rem_mono,
            synced_mono=synced_analysis,
            sample_rate=sr_rem,
            splices=splices_for_qc,
            segments=alignment.segments,
            qc_rows=qc_rows,
            output_dir=args.qc_plots_dir,
        )
        logger.info("[%s] Generated %d QC splice plot(s) in %s", ep, len(plots), args.qc_plots_dir)

        if args.sample_stills and args.sample_stills > 0:
            if dub_info.video_streams and rem_info.video_streams:
                _report("Sampling stills")
                output_mkv = args.output_dir / f"{ep}.mkv"
                use_output = not args.dry_run and output_mkv.exists()
                after_video = output_mkv if use_output else pair.remaster_path
                after_stream_idx = None if use_output else rem_info.video_streams[0].index
                stills = sample_before_after_stills(
                    episode=ep,
                    before_video_path=pair.dub_path,
                    after_video_path=after_video,
                    segments=alignment.segments,
                    duration_sec=target_duration_sec,
                    output_dir=args.stills_dir,
                    num_samples=args.sample_stills,
                    before_stream_index=dub_info.video_streams[0].index,
                    after_stream_index=after_stream_idx,
                    after_label="After (Output MKV)" if use_output else "After (Remaster)",
                )
                logger.info("[%s] Sampled %d still image(s) in %s", ep, len(stills), args.stills_dir)
            else:
                logger.warning("[%s] Skipping before/after stills: dub or remaster has no video stream.", ep)

        _report("Done")
        return qc_rows


def main(argv: Optional[list[str]] = None) -> int:
    """CLI entrypoint."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if getattr(args, "tui", False):
        from src.tui import run_tui

        return run_tui(args)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        pairs = discover_episode_pairs(args.remaster_dir, args.dub_dir, episode=args.episode)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        logger.error("%s", exc)
        return 1

    if not pairs:
        logger.warning(
            "No matched episode pairs found between %s and %s.",
            args.remaster_dir,
            args.dub_dir,
        )
        return 0

    all_rows: list[QCRow] = []
    for pair in pairs:
        if getattr(args, "skip_existing", False) and not args.dry_run:
            out_mkv = args.output_dir / f"{pair.episode_id}.mkv"
            if out_mkv.exists():
                logger.info("[%s] Skipping — output already exists: %s", pair.episode_id, out_mkv)
                continue
        rows = process_episode(pair, args)
        all_rows.extend(rows)

    write_qc_report(args.qc_report, all_rows, merge_existing=(args.episode is not None or getattr(args, "skip_existing", False)))

    pass_count = sum(1 for r in all_rows if r.status == "PASS")
    review_count = sum(1 for r in all_rows if r.status == "REVIEW")
    logger.info(
        "Completed %d episode(s), %d segment(s): %d PASS, %d REVIEW. QC report: %s",
        len(pairs),
        len(all_rows),
        pass_count,
        review_count,
        args.qc_report,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
