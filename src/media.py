"""Media discovery, ffprobe inspection, FFmpeg audio I/O, and mkvmerge remuxing."""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.io import wavfile

logger = logging.getLogger(__name__)

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".m4v", ".mov", ".avi", ".ts"}
DUB_EXTENSIONS = VIDEO_EXTENSIONS | {".mka", ".wav", ".aac", ".m4a", ".ac3", ".eac3", ".flac", ".dts"}

LANGUAGE_ALIASES: dict[str, set[str]] = {
    "nld": {"nld", "dut", "nl", "dutch", "nederlands"},
    "eng": {"eng", "en", "english"},
    "deu": {"deu", "ger", "de", "german", "deutsch"},
    "fra": {"fra", "fre", "fr", "french", "français", "francais"},
    "spa": {"spa", "es", "spanish", "español", "espanol"},
    "jpn": {"jpn", "ja", "japanese"},
}

OUTPUT_LANG_MAP: dict[str, str] = {
    "nld": "nl",
    "dut": "nl",
    "nl": "nl",
    "dutch": "nl",
    "nederlands": "nl",
    "deu": "de",
    "ger": "de",
    "de": "de",
    "german": "de",
    "deutsch": "de",
    "fra": "fr",
    "fre": "fr",
    "fr": "fr",
    "french": "fr",
    "spa": "es",
    "es": "es",
    "spanish": "es",
    "eng": "en",
    "en": "en",
    "english": "en",
    "jpn": "ja",
    "ja": "ja",
    "japanese": "ja",
}

DEFAULT_TRACK_NAMES: dict[str, str] = {
    "nl": "Dutch (Synced)",
    "en": "English (Synced)",
    "de": "German (Synced)",
    "fr": "French (Synced)",
    "es": "Spanish (Synced)",
    "ja": "Japanese (Synced)",
}

_EPISODE_SE_RE = re.compile(
    r"(?<![A-Za-z0-9])S(\d{1,2})E(\d{1,2})(?:[-_]?E(\d{1,2}))?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_EPISODE_X_RE = re.compile(
    r"(?<![A-Za-z0-9])(\d{1,2})x(\d{2})(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_EPISODE_COMPACT_RE = re.compile(
    r"(?<![A-Za-z0-9])([1-9])(\d{2})(?![A-Za-z0-9])",
)


@dataclass(frozen=True)
class VideoStreamInfo:
    """Metadata for a video stream reported by ffprobe."""

    index: int
    codec_name: str
    fps: float
    fps_raw: str
    width: int
    height: int
    duration_sec: float


@dataclass(frozen=True)
class AudioStreamInfo:
    """Metadata for an audio stream reported by ffprobe."""

    index: int
    codec_name: str
    channels: int
    sample_rate: int
    bit_rate: Optional[int]
    language: str
    title: str
    is_default: bool
    duration_sec: float


@dataclass(frozen=True)
class MediaInfo:
    """Parsed container and stream metadata for a media file."""

    path: Path
    format_name: str
    duration_sec: float
    video_streams: list[VideoStreamInfo]
    audio_streams: list[AudioStreamInfo]


@dataclass(frozen=True)
class EpisodePair:
    """Matched remaster and dub input files for one episode."""

    episode_id: str
    remaster_path: Path
    dub_path: Path


def normalize_lang_aliases(lang: str) -> set[str]:
    """Return known language tag aliases for a given language code or name."""
    key = lang.strip().lower()
    for aliases in LANGUAGE_ALIASES.values():
        if key in aliases:
            return set(aliases)
    return {key}


def resolve_output_lang(lang: str) -> str:
    """Map an input language specifier (e.g., 'nld') to an MKV output tag (e.g., 'nl')."""
    key = lang.strip().lower()
    return OUTPUT_LANG_MAP.get(key, key)


def default_track_name(output_lang: str) -> str:
    """Return a readable MKV track title for a resolved output language tag."""
    key = output_lang.strip().lower()
    if key in DEFAULT_TRACK_NAMES:
        return DEFAULT_TRACK_NAMES[key]
    return f"{output_lang.upper()} (Synced)"


def extract_episode_id(filename: str) -> Optional[str]:
    """Extract and normalize an episode token (e.g., 'S01E01') from a filename."""
    match = _EPISODE_SE_RE.search(filename)
    if match:
        season = int(match.group(1))
        ep1 = int(match.group(2))
        ep2 = match.group(3)
        if ep2 is not None:
            return f"S{season:02d}E{ep1:02d}E{int(ep2):02d}"
        return f"S{season:02d}E{ep1:02d}"

    match_x = _EPISODE_X_RE.search(filename)
    if match_x:
        season = int(match_x.group(1))
        ep = int(match_x.group(2))
        return f"S{season:02d}E{ep:02d}"

    match_compact = _EPISODE_COMPACT_RE.search(filename)
    if match_compact:
        season = int(match_compact.group(1))
        ep = int(match_compact.group(2))
        if ep >= 1:
            return f"S{season:02d}E{ep:02d}"

    return None


def _scan_episode_dir(directory: Path, valid_extensions: set[str], label: str) -> dict[str, Path]:
    if not directory.exists():
        raise FileNotFoundError(f"{label} directory does not exist: {directory}")
    if not directory.is_dir():
        raise NotADirectoryError(f"{label} path is not a directory: {directory}")

    mapping: dict[str, Path] = {}
    for entry in sorted(directory.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        if entry.suffix.lower() not in valid_extensions:
            continue
        ep_id = extract_episode_id(entry.name)
        if ep_id is None:
            logger.warning("Skipping %s file without recognizable episode ID: %s", label, entry.name)
            continue
        if ep_id in mapping:
            raise ValueError(
                f"Duplicate episode ID '{ep_id}' in {label} directory ({directory}): "
                f"'{mapping[ep_id].name}' and '{entry.name}'"
            )
        mapping[ep_id] = entry
    return mapping


def discover_episode_pairs(
    remaster_dir: Path,
    dub_dir: Path,
    episode: Optional[str] = None,
) -> list[EpisodePair]:
    """Discover matched remaster/dub episode pairs across input directories."""
    remaster_map = _scan_episode_dir(remaster_dir, VIDEO_EXTENSIONS, "remaster")
    dub_map = _scan_episode_dir(dub_dir, DUB_EXTENSIONS, "dub")

    if episode is not None:
        normalized = extract_episode_id(episode.strip()) or episode.strip().upper()
        missing = []
        if normalized not in remaster_map:
            missing.append(f"remaster ({remaster_dir})")
        if normalized not in dub_map:
            missing.append(f"dub ({dub_dir})")
        if missing:
            raise FileNotFoundError(
                f"Episode '{normalized}' not found in: {', '.join(missing)}. "
                f"Available remasters: {sorted(remaster_map.keys())}; "
                f"available dubs: {sorted(dub_map.keys())}"
            )
        return [EpisodePair(episode_id=normalized, remaster_path=remaster_map[normalized], dub_path=dub_map[normalized])]

    matched_ids = sorted(set(remaster_map.keys()) & set(dub_map.keys()))
    for ep_id in sorted(set(remaster_map.keys()) - set(dub_map.keys())):
        logger.warning("Unmatched remaster episode %s (%s) — no matching dub file", ep_id, remaster_map[ep_id].name)
    for ep_id in sorted(set(dub_map.keys()) - set(remaster_map.keys())):
        logger.warning("Unmatched dub episode %s (%s) — no matching remaster file", ep_id, dub_map[ep_id].name)

    return [
        EpisodePair(episode_id=ep_id, remaster_path=remaster_map[ep_id], dub_path=dub_map[ep_id])
        for ep_id in matched_ids
    ]


def _parse_rate(rate_str: str) -> float:
    if not rate_str or rate_str == "0/0":
        return 0.0
    if "/" in rate_str:
        num_str, den_str = rate_str.split("/", 1)
        try:
            num = float(num_str)
            den = float(den_str)
            return num / den if den != 0.0 else 0.0
        except ValueError:
            return 0.0
    try:
        return float(rate_str)
    except ValueError:
        return 0.0


def _parse_hms_duration(value: str) -> Optional[float]:
    parts = value.strip().split(":")
    if len(parts) != 3:
        return None
    try:
        hours = float(parts[0])
        minutes = float(parts[1])
        seconds = float(parts[2])
        return hours * 3600.0 + minutes * 60.0 + seconds
    except ValueError:
        return None


def parse_stream_duration(stream: dict, fmt: dict) -> float:
    """Parse stream duration in seconds, supporting MKV tag durations and format fallbacks."""
    raw_duration = stream.get("duration")
    if raw_duration is not None:
        try:
            val = float(raw_duration)
            if val > 0.0:
                return val
        except (TypeError, ValueError):
            pass

    tags = stream.get("tags") or {}
    for key, val in tags.items():
        if str(key).upper() == "DURATION" or str(key).upper().startswith("DURATION-"):
            parsed = _parse_hms_duration(str(val))
            if parsed is not None and parsed > 0.0:
                return parsed

    fmt_duration = fmt.get("duration")
    if fmt_duration is not None:
        try:
            val = float(fmt_duration)
            if val > 0.0:
                return val
        except (TypeError, ValueError):
            pass

    return 0.0


def _run_subprocess(cmd: list[str], allow_exit_codes: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess[str]:
    logger.debug("Running command: %s", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode not in allow_exit_codes:
        raise RuntimeError(
            f"Command failed (exit {proc.returncode}): {' '.join(cmd)}\n"
            f"STDOUT:\n{proc.stdout.strip()}\nSTDERR:\n{proc.stderr.strip()}"
        )
    return proc


def probe_media(path: Path) -> MediaInfo:
    """Inspect a media file using ffprobe and return structured stream info."""
    if not path.exists():
        raise FileNotFoundError(f"Media file not found: {path}")

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(path),
    ]
    proc = _run_subprocess(cmd)
    payload = json.loads(proc.stdout)
    fmt = payload.get("format") or {}
    streams = payload.get("streams") or []

    fmt_duration = 0.0
    if fmt.get("duration") is not None:
        try:
            fmt_duration = float(fmt["duration"])
        except (TypeError, ValueError):
            fmt_duration = 0.0

    video_streams: list[VideoStreamInfo] = []
    audio_streams: list[AudioStreamInfo] = []

    for st in streams:
        codec_type = st.get("codec_type", "")
        tags = st.get("tags") or {}
        disposition = st.get("disposition") or {}
        dur = parse_stream_duration(st, fmt)

        if codec_type == "video":
            if disposition.get("attached_pic", 0):
                continue
            fps_raw = st.get("avg_frame_rate") or st.get("r_frame_rate") or "0/0"
            fps = _parse_rate(fps_raw)
            if fps <= 0.0 and st.get("r_frame_rate"):
                fps_raw = st["r_frame_rate"]
                fps = _parse_rate(fps_raw)
            video_streams.append(
                VideoStreamInfo(
                    index=int(st["index"]),
                    codec_name=str(st.get("codec_name", "unknown")),
                    fps=fps,
                    fps_raw=str(fps_raw),
                    width=int(st.get("width") or 0),
                    height=int(st.get("height") or 0),
                    duration_sec=dur,
                )
            )
        elif codec_type == "audio":
            raw_br = st.get("bit_rate")
            bit_rate: Optional[int] = None
            if raw_br is not None:
                try:
                    bit_rate = int(raw_br)
                except (TypeError, ValueError):
                    bit_rate = None
            lang = str(tags.get("language") or tags.get("LANGUAGE") or "").strip().lower()
            title = str(tags.get("title") or tags.get("TITLE") or "").strip()
            audio_streams.append(
                AudioStreamInfo(
                    index=int(st["index"]),
                    codec_name=str(st.get("codec_name", "unknown")),
                    channels=int(st.get("channels") or 0),
                    sample_rate=int(st.get("sample_rate") or 0),
                    bit_rate=bit_rate,
                    language=lang,
                    title=title,
                    is_default=bool(disposition.get("default", 0)),
                    duration_sec=dur,
                )
            )

    if fmt_duration <= 0.0:
        durations = [s.duration_sec for s in video_streams + audio_streams if s.duration_sec > 0.0]
        if durations:
            fmt_duration = max(durations)

    return MediaInfo(
        path=path,
        format_name=str(fmt.get("format_name", "unknown")),
        duration_sec=fmt_duration,
        video_streams=video_streams,
        audio_streams=audio_streams,
    )


def select_audio_stream(
    media: MediaInfo,
    lang: Optional[str] = None,
    stream_index: Optional[int] = None,
) -> AudioStreamInfo:
    """Select an audio stream by explicit index, language tag/title, or default disposition."""
    if not media.audio_streams:
        raise ValueError(f"No audio streams found in: {media.path}")

    if stream_index is not None:
        for stream in media.audio_streams:
            if stream.index == stream_index:
                return stream
        available = [f"index={s.index} ({s.language or 'und'}, {s.codec_name})" for s in media.audio_streams]
        raise ValueError(
            f"Audio stream index {stream_index} not found in {media.path.name}. "
            f"Available audio streams: {', '.join(available)}"
        )

    if lang is not None:
        aliases = normalize_lang_aliases(lang)
        lang_matches = [s for s in media.audio_streams if s.language.lower() in aliases]
        if not lang_matches:
            lang_matches = [
                s for s in media.audio_streams if any(alias in s.title.lower() for alias in aliases)
            ]

        if lang_matches:
            lang_matches.sort(
                key=lambda s: (s.is_default, s.channels, s.bit_rate or 0, -s.index),
                reverse=True,
            )
            return lang_matches[0]

        if len(media.audio_streams) == 1 and media.audio_streams[0].language.lower() in {"", "und", "unk"}:
            only = media.audio_streams[0]
            logger.warning(
                "No '%s' language tag in %s; falling back to sole untagged audio stream (index=%d)",
                lang,
                media.path.name,
                only.index,
            )
            return only

        available = [
            f"index={s.index} lang={s.language or 'und'} title='{s.title}' codec={s.codec_name} ch={s.channels}"
            for s in media.audio_streams
        ]
        raise ValueError(
            f"Could not find audio stream matching language '{lang}' in {media.path.name}. "
            f"Available audio streams: [{'; '.join(available)}]. "
            f"Use --dub-stream-index or --remaster-stream-index to select explicitly."
        )

    defaults = [s for s in media.audio_streams if s.is_default]
    if defaults:
        return defaults[0]
    return media.audio_streams[0]


def extract_mono_wav(
    input_path: Path,
    output_wav: Path,
    stream_index: int,
    sample_rate: int = 8000,
) -> Path:
    """Extract a single audio stream as a mono 16-bit PCM WAV for alignment analysis."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-map",
        f"0:{stream_index}",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    _run_subprocess(cmd)
    return output_wav


def extract_full_wav(
    input_path: Path,
    output_wav: Path,
    stream_index: int,
) -> Path:
    """Extract a single audio stream as a full-quality float32 PCM WAV preserving channels/rate."""
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_path),
        "-map",
        f"0:{stream_index}",
        "-c:a",
        "pcm_f32le",
        str(output_wav),
    ]
    _run_subprocess(cmd)
    return output_wav


def read_wav_float(path: Path) -> tuple[int, np.ndarray]:
    """Read a WAV file into (sample_rate, float32 array normalized to [-1.0, 1.0])."""
    try:
        sr, data = wavfile.read(str(path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read WAV file {path}: {exc}") from exc

    if data.dtype == np.int16:
        arr = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float32) / 2147483648.0
    elif data.dtype == np.uint8:
        arr = (data.astype(np.float32) - 128.0) / 128.0
    elif data.dtype in (np.float32, np.float64):
        arr = data.astype(np.float32)
    else:
        raise ValueError(f"Unsupported WAV sample dtype {data.dtype} in {path}")
    return int(sr), arr


def write_wav_float(path: Path, sample_rate: int, data: np.ndarray) -> Path:
    """Write a float32 WAV file clipped safely to [-1.0, 1.0]."""
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(data, -1.0, 1.0).astype(np.float32)
    wavfile.write(str(path), int(sample_rate), clipped)
    return path


def encode_audio(
    input_wav: Path,
    output_path: Path,
    codec: str = "aac",
    bitrate: Optional[str] = None,
    channels: int = 2,
) -> Path:
    """Encode a reconstructed WAV file to high-bitrate AAC (.m4a) or AC3 (.ac3)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    codec_norm = codec.strip().lower()

    if codec_norm == "aac":
        chosen_bitrate = bitrate or ("256k" if channels <= 2 else "384k")
        encoder = "aac"
    elif codec_norm == "ac3":
        chosen_bitrate = bitrate or ("384k" if channels <= 2 else "640k")
        encoder = "ac3"
    else:
        raise ValueError(f"Unsupported codec '{codec}'. Supported codecs: aac, ac3")

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(input_wav),
        "-c:a",
        encoder,
        "-b:a",
        chosen_bitrate,
        str(output_path),
    ]
    _run_subprocess(cmd)
    return output_path


def get_mkvmerge_audio_track_ids(path: Path) -> list[int]:
    """Return mkvmerge track IDs for all audio tracks in a media container."""
    proc = _run_subprocess(["mkvmerge", "-J", str(path)])
    info = json.loads(proc.stdout)
    return [int(track["id"]) for track in info.get("tracks", []) if track.get("type") == "audio"]


def remux_mkv(
    remaster_path: Path,
    dub_audio_path: Path,
    output_mkv: Path,
    output_lang: str = "nl",
    track_name: str = "Dutch (Synced)",
) -> Path:
    """Remux untouched remaster streams with the synced dub audio track into MKV via mkvmerge."""
    output_mkv.parent.mkdir(parents=True, exist_ok=True)
    existing_audio_ids = get_mkvmerge_audio_track_ids(remaster_path)

    cmd: list[str] = ["mkvmerge", "-o", str(output_mkv)]
    for tid in existing_audio_ids:
        cmd.extend(["--default-track-flag", f"{tid}:no"])
    cmd.append(str(remaster_path))
    cmd.extend(
        [
            "--language",
            f"0:{output_lang}",
            "--track-name",
            f"0:{track_name}",
            "--default-track-flag",
            "0:yes",
            str(dub_audio_path),
        ]
    )

    proc = _run_subprocess(cmd, allow_exit_codes=(0, 1))
    if proc.returncode == 1:
        logger.warning("mkvmerge completed with warnings:\n%s", (proc.stdout + "\n" + proc.stderr).strip())
    return output_mkv


def measure_post_mux_duration_delta_ms(
    output_mkv: Path,
    remaster_duration_sec: float,
    output_lang: str,
) -> float:
    """Measure (synced_dub_duration - remaster_duration) in ms from the muxed MKV."""
    muxed_info = probe_media(output_mkv)
    if not muxed_info.audio_streams:
        raise ValueError(f"No audio streams found in muxed MKV: {output_mkv}")

    aliases = normalize_lang_aliases(output_lang)
    matching = [s for s in muxed_info.audio_streams if s.language.lower() in aliases]
    target = matching[-1] if matching else muxed_info.audio_streams[-1]

    dub_dur = target.duration_sec if target.duration_sec > 0.0 else muxed_info.duration_sec
    return (dub_dur - remaster_duration_sec) * 1000.0


def extract_video_still(
    media_path: Path,
    timestamp_sec: float,
    output_png: Path,
    video_stream_index: Optional[int] = None,
) -> Path:
    """Extract a single video frame at timestamp_sec as a PNG still."""
    output_png.parent.mkdir(parents=True, exist_ok=True)
    ts = max(0.0, float(timestamp_sec))
    stream_spec = f"0:{video_stream_index}" if video_stream_index is not None else "0:v:0"
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-ss",
        f"{ts:.3f}",
        "-i",
        str(media_path),
        "-map",
        stream_spec,
        "-frames:v",
        "1",
        str(output_png),
    ]
    _run_subprocess(cmd)
    if not output_png.exists():
        raise RuntimeError(f"FFmpeg did not produce still image at {ts:.3f}s from {media_path}")
    return output_png
