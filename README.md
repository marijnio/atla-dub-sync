# atla-dub-sync

Open-source, bring-your-own-media (BYOM) pipeline to dynamically align and remux dubbed audio tracks onto remastered video masters, outputting clean MKV files with automated quality control (QC).

> **Legal / BYOM Notice**
> No copyrighted video, audio, or subtitle files are included in or distributed with this repository. You must supply your own legally obtained source media in `input/remaster/` and `input/dub/` (both directories are git-ignored).

---

## Project Purpose

`atla-dub-sync` was created to align and remux the Dutch *Avatar: The Last Airbender* DVD/Netflix audio track (`23.976 fps` MP4s) onto the **ATLA Remaster Blu-ray** project (`29.97 fps` MP4s).

Even though `23.976 fps` (`24000/1001`) and `29.97 fps` (`30000/1001`) run at the **exact same real-time playback speed** (so no audio tempo/speed stretching is required), dubs and remastered masters frequently suffer from:
1. **Initial intro/studio-logo offsets** (constant lead/lag at `00:00`).
2. **Mid-episode drift across commercial breaks** caused by differing black-frame trims between DVD/streaming masters and the Blu-ray remaster.

`atla-dub-sync` solves this automatically:
- Inspects streams via `ffprobe` and locates the target dub language stream (default: `nld`, configurable via `--lang` for any language or show).
- Detects act/commercial-break silence intervals via RMS energy analysis.
- Uses **multi-band detrended log-RMS envelope + waveform normalized cross-correlation (ZNCC)** on shared music/SFX beds to measure millisecond-accurate offsets per act block (ignoring dialogue differences between languages).
- Reconstructs a sample-accurate synced dub track by inserting silence or trimming gaps **strictly at local RMS silence minima** (within `±1.5s` of break points) so spoken dialogue is never clipped.
- Encodes the synced dub to high-bitrate AAC or AC3 and remuxes it via `mkvmerge` onto the untouched remaster video/audio streams, setting the synced track's language tag (default: `nl`) and `--default-track-flag` to `yes`.
- Produces `qc_report.csv` and ±10s splice inspection PNGs in `qc_plots/`.

*(Note: If your source dub comes from a 25 fps PAL broadcast master rather than 23.976 fps NTSC, a warning is logged because PAL speedup requires tempo conversion prior to alignment.)*

---

## Prerequisites

### 1. System Tools

**macOS (Homebrew):**
```bash
brew install ffmpeg mkvtoolnix
```

**Ubuntu / Debian Linux:**
```bash
sudo apt-get update && sudo apt-get install -y ffmpeg mkvtoolnix
```

Verify both tools are available on your `PATH`:
```bash
ffmpeg -version
ffprobe -version
mkvmerge --version
```

### 2. Python Setup (Python 3.10+)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## Folder Structure

```text
atla-dub-sync/
├── input/
│   ├── remaster/          # Place ATLA Remaster Blu-ray MP4/MKV files here (git-ignored)
│   └── dub/               # Place Dutch DVD/Netflix MP4/MKV/MKA files here (git-ignored)
├── output/                # Synced output MKVs written here (git-ignored)
├── qc_plots/              # ±10s splice waveform PNGs written here (git-ignored)
├── stills/                # Sampled before/after video stills written here (git-ignored)
├── qc_report.csv          # Automated QC metrics for all processed episodes (git-ignored)
├── src/
│   ├── __init__.py
│   ├── alignment.py       # Silence detection & multi-band ZNCC offset engine
│   ├── media.py           # Discovery, ffprobe inspection, extraction, encoding, mkvmerge
│   ├── qc.py              # QC status evaluation, CSV writer, matplotlib splice plots
│   ├── reconstruct.py     # Silence-minimum splicing (silence insertion / gap trimming)
│   ├── sync_remux.py      # CLI orchestrator
│   └── tui.py             # Interactive curses terminal GUI for batch monitoring
├── tests/
│   └── test_alignment.py  # Synthetic WAV & end-to-end FFmpeg/mkvmerge pytest suite
├── .gitignore
├── LICENSE
├── pyproject.toml
└── README.md
```

Episode pairing matches standardized episode tokens in filenames (such as `S01E01`, `s01e01`, `S01E01E02`, `1x01`, or `101 - Title`) across `input/remaster/` and `input/dub/`.

---

## CLI Usage Examples

**Dry run on Episode 1 (compute offsets, generate `qc_report.csv` and `qc_plots/`, skip MKV muxing):**
```bash
atla-dub-sync --episode S01E01 --dry-run
# or:
python src/sync_remux.py --episode S01E01 --dry-run
```

**Align and remux Episode 1 (AAC 256k/384k default, Dutch `nld` -> `nl`):**
```bash
atla-dub-sync --episode S01E01
```

**Batch-process all matched episode pairs in `input/remaster/` and `input/dub/`:**
```bash
atla-dub-sync
```

**Launch the interactive Terminal GUI (recommended for large batches — shows live progress, ETA, and pinned `REVIEW`/`ERROR` problems):**
```bash
atla-dub-sync --tui
# or:
atla-dub-sync-tui
# resume a large batch by skipping episodes whose output MKV already exists:
atla-dub-sync --tui --skip-existing
```

**Custom language, track name, or AC3 encoding:**
```bash
atla-dub-sync --episode S01E01 --lang deu --output-lang de --track-name "German (Synced)" --codec ac3 --bitrate 448k
```

**Explicit stream index override (if source files lack language tags):**
```bash
atla-dub-sync --episode S01E01 --dub-stream-index 2 --remaster-stream-index 1
```

**Sample before/after comparison stills (writes `_before.png`, `_after.png`, and `_compare.png` to `stills/`):**
```bash
atla-dub-sync --episode S01E01 --dry-run --sample-stills 3
```

---

## Quality Control (`qc_report.csv` & `qc_plots/`)

Every run produces/updates `qc_report.csv` with per-segment metrics:
- `episode`, `segment_index`, `segment_start_sec`, `segment_end_sec`, `splice_timestamp_sec`
- `applied_offset_ms`, `offset_delta_ms`, `mid_act_jump_ms`
- `confidence` (`0.0`–`1.0` normalized cross-correlation score)
- `duration_delta_ms` (post-mux dub duration minus remaster duration)
- `status` (`PASS` or `REVIEW`) and `review_reasons`

A segment is automatically flagged `REVIEW` if any of these thresholds trigger:
- `confidence < 0.35`
- `|mid_act_jump_ms| > 500 ms` (unexpected mid-act jump without a break)
- `|duration_delta_ms| > 100 ms`

For visual verification, `qc_plots/` contains 3-panel PNG plots showing `±10` seconds around each splice point (Remaster waveform, Synced Dub waveform, and overlaid RMS envelopes).

---

## Running the Test Suite

Verify the alignment, silence splicing, QC flagging, and FFmpeg/mkvmerge pipeline using the synthetic test suite (no copyrighted media required):

```bash
pytest -v
```
