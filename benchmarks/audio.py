"""Opt-in audio experiments; stdlib and FFmpeg only, with original inputs retained.

Silence detection is a signal heuristic, not a speech recognizer. No transform is
assumed to preserve speech better than the unchanged control.
"""

from __future__ import annotations

import array
import json
import math
import re
import subprocess
import sys
import tempfile
import time
import unicodedata
import wave
from pathlib import Path

from .artifacts import file_identity, sha256_file

AUDIO_MODES = frozenset({"original", "mono", "center", "channel"})
CHUNK_STRATEGIES = frozenset({"fixed", "silence"})
ENHANCEMENTS = frozenset({"none", "highpass"})


def validate_options(request: dict) -> dict:
    """Validate explicit experimental choices without probing or importing models."""
    seconds = float(request.get("chunk_seconds", 30))
    overlap = float(request.get("overlap_seconds", 0))
    strategy = request.get("chunk_strategy", "fixed")
    mode = request.get("audio_mode", "original")
    enhancement = request.get("enhancement", "none")
    channel = request.get("audio_channel")
    if not math.isfinite(seconds) or not 0 < seconds <= 30:
        raise ValueError("chunk_seconds must be greater than zero and at most 30")
    if not math.isfinite(overlap) or not 0 <= overlap < seconds:
        raise ValueError(
            "overlap_seconds must be finite, nonnegative and smaller than chunk_seconds"
        )
    if strategy not in CHUNK_STRATEGIES:
        raise ValueError("chunk_strategy must be fixed or silence")
    if mode not in AUDIO_MODES:
        raise ValueError("audio_mode must be original, mono, center or channel")
    if enhancement not in ENHANCEMENTS:
        raise ValueError("enhancement must be none or highpass")
    if mode == "channel":
        if isinstance(channel, bool) or not isinstance(channel, int) or channel < 0:
            raise ValueError("channel mode requires a nonnegative integer audio_channel")
    elif channel is not None:
        raise ValueError("audio_channel is accepted only with channel mode")
    return {
        "chunk_seconds": seconds,
        "overlap_seconds": overlap,
        "chunk_strategy": strategy,
        "audio_mode": mode,
        "audio_channel": channel,
        "enhancement": enhancement,
    }


def is_control(options: dict) -> bool:
    """The historical path stays intact unless a new audio/chunk option is selected."""
    return all(
        options[key] == value
        for key, value in {
            "overlap_seconds": 0,
            "chunk_strategy": "fixed",
            "audio_mode": "original",
            "enhancement": "none",
        }.items()
    )


def _probe_audio(audio: Path) -> dict:
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(audio)],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout).get("streams", [])
    streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    if len(streams) != 1:
        raise ValueError("Audio experiments require exactly one selected audio stream")
    stream = streams[0]
    channels = stream.get("channels")
    if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
        raise ValueError("FFprobe did not report a valid channel count")
    return {
        "stream_index": stream["index"],
        "codec_name": stream.get("codec_name"),
        "sample_rate": stream.get("sample_rate"),
        "channels": channels,
        "channel_layout": stream.get("channel_layout"),
    }


def _filters(options: dict, stream: dict) -> tuple[list[str], dict]:
    mode, channels = options["audio_mode"], stream["channels"]
    filters = []
    matrix = None
    if mode == "center":
        # Never guess that c2 is the dialogue channel in an unlabeled layout.
        layout = stream.get("channel_layout") or ""
        center_layouts = {
            "3.0",
            "3.0(back)",
            "4.0",
            "4.1",
            "5.0",
            "5.0(side)",
            "5.1",
            "5.1(side)",
            "6.0",
            "6.0(front)",
            "6.1",
            "6.1(back)",
            "6.1(front)",
            "7.0",
            "7.0(front)",
            "7.1",
            "7.1(wide)",
            "7.1(wide-side)",
        }
        if layout not in center_layouts and "FC" not in layout.split("+"):
            raise ValueError("Center extraction requires a known layout containing the FC channel")
        matrix = "pan=mono|c0=FC"
        filters.append(matrix)
    elif mode == "channel":
        channel = options["audio_channel"]
        if channel >= channels:
            raise ValueError("audio_channel exceeds the selected stream channel count")
        matrix = f"pan=mono|c0=c{channel}"
        filters.append(matrix)
    elif mode == "mono":
        # FFmpeg's native layout-aware matrix excludes LFE and applies its channel weights.
        # Do not describe this as a simple arithmetic average of all channels.
        filters.append("aformat=channel_layouts=mono")
        matrix = "FFmpeg swresample layout-aware mono matrix"
    if options["enhancement"] == "highpass":
        filters.append("highpass=f=80")
    return filters, {
        "mode": mode,
        "channel_matrix": matrix,
        "enhancement": options["enhancement"],
        "enhancement_note": (
            "Experimental 80 Hz high-pass; can remove speech information; no quality claim"
            if options["enhancement"] != "none"
            else None
        ),
        "adapter_conversion": "pcm_s16le, mono, 16000 Hz required by the bounded ASR adapter",
        "control_note": (
            "Original means no optional transform; the ASR adapter still requires mono 16 kHz chunks"
            if mode == "original"
            else None
        ),
    }


def chunk_plan(
    duration: float,
    seconds: float = 30,
    overlap: float = 0,
    silence_intervals: list[tuple[float, float]] | None = None,
) -> list[dict]:
    """Cover the complete source; move boundaries into silence without discarding quiet audio."""
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Audio duration must be positive and finite")
    validate_options({"chunk_seconds": seconds, "overlap_seconds": overlap})
    silences = []
    for start, end in silence_intervals or []:
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start <= end <= duration):
            raise ValueError("Silence intervals must lie within the audio duration")
        silences.append((start, end))
    result, start = [], 0.0
    while start < duration:
        maximum = min(duration, start + seconds)
        end = maximum
        reason = "end_of_input" if maximum >= duration else "fixed_limit"
        if maximum < duration and silences:
            # Search the last 25% of the available non-overlap interval. This bounds
            # extra chunks and leaves enough progress even with almost-full overlap.
            lower = start + overlap + (seconds - overlap) * 0.75
            choices = [min(maximum, b) for a, b in silences if b >= lower and a <= maximum]
            if choices:
                end = max(choices)
                reason = "signal_silence_boundary"
        result.append(
            {
                "index": len(result),
                "offset_seconds": start,
                "duration_seconds": end - start,
                "boundary_reason": reason,
                "overlap_with_previous_seconds": (
                    max(0.0, result[-1]["offset_seconds"] + result[-1]["duration_seconds"] - start)
                    if result
                    else 0.0
                ),
            }
        )
        if end >= duration:
            break
        following = end - overlap
        if following <= start:
            raise ValueError("Chunk configuration cannot make forward progress")
        start = following
    return result


def _silences(audio: Path, duration: float, filters: list[str]) -> tuple[list[tuple], dict]:
    started = time.perf_counter()
    command = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "info",
        "-i",
        str(audio),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-af",
        ",".join(
            [
                *filters,
                "aformat=sample_rates=16000:channel_layouts=mono",
                "silencedetect=noise=-35dB:d=0.2",
            ]
        ),
        "-f",
        "null",
        "-",
    ]
    process = subprocess.run(command, check=True, capture_output=True, text=True)
    intervals, current = [], None
    for match in re.finditer(r"silence_(start|end):\s*(-?[0-9.]+)", process.stderr):
        value = min(duration, max(0.0, float(match[2])))
        if match[1] == "start":
            current = value
        elif current is not None:
            intervals.append((current, max(current, value)))
            current = None
    if current is not None:
        intervals.append((current, duration))
    return intervals, {
        "method": "FFmpeg silencedetect",
        "noise_db": -35,
        "minimum_silence_seconds": 0.2,
        "intervals": [{"start": a, "end": b} for a, b in intervals],
        "runtime_seconds": time.perf_counter() - started,
        "note": "Signal-level silence heuristic; quiet speech can be classified as silence. All audio is retained.",
    }


def pcm_diagnostics(path: Path) -> dict:
    """Signal diagnostics describe energy and clipping, never speech preservation accuracy."""
    total, squares, clipped, zeros = 0, 0, 0, 0
    with wave.open(str(path), "rb") as handle:
        if handle.getsampwidth() != 2 or handle.getnchannels() != 1:
            raise ValueError("Diagnostics require mono signed 16-bit PCM")
        sample_rate = handle.getframerate()
        while frames := handle.readframes(65536):
            values = array.array("h", frames)
            if sys.byteorder != "little":
                values.byteswap()
            total += len(values)
            squares += sum(value * value for value in values)
            clipped += sum(abs(value) >= 32767 for value in values)
            zeros += sum(value == 0 for value in values)
    return {
        "sample_count": total,
        "sample_rate": sample_rate,
        "duration_seconds": total / sample_rate,
        "rms_dbfs": 20 * math.log10(math.sqrt(squares / total) / 32768) if squares else None,
        "rms_unavailable_reason": "All samples are zero" if not squares else None,
        "clipped_sample_fraction": clipped / total if total else None,
        "zero_sample_fraction": zeros / total if total else None,
        "speech_preservation": None,
        "speech_preservation_unavailable_reason": (
            "Signal statistics cannot establish speech preservation; compare recognition and reviewed references"
        ),
    }


def compare_signal(control: dict, derived: dict) -> dict:
    """Flag large energy loss for listening review; energy does not identify speech."""
    original_rms, derived_rms = control["rms_dbfs"], derived["rms_dbfs"]
    difference = (
        derived_rms - original_rms if original_rms is not None and derived_rms is not None else None
    )
    attenuation = original_rms is not None and (derived_rms is None or difference <= -20)
    return {
        "rms_change_db": difference,
        "rms_change_unavailable_reason": (
            None if difference is not None else "Control or derived samples are all zero"
        ),
        "warning_threshold_db": -20,
        "flags": ["potential_signal_loss_requires_audio_review"] if attenuation else [],
        "speech_loss": None,
        "speech_loss_unavailable_reason": (
            "Energy attenuation can reflect removed speech, noise or music; reviewed listening/transcripts required"
        ),
        "control_note": (
            "Paired control uses the unchanged ASR adapter mono downmix; that conversion can itself lose channel information"
        ),
    }


def iter_chunks(audio: Path, duration: float, scratch: Path, request: dict):
    """Yield one derived chunk at a time; all data and metadata remain in owned scratch."""
    audio, scratch = Path(audio).resolve(strict=True), Path(scratch).resolve()
    if scratch.is_relative_to(audio.parent):
        raise ValueError("ASR scratch must be outside the read-only audio directory")
    options = validate_options(request)
    original = file_identity(audio)
    stream = _probe_audio(audio)
    filters, preparation = _filters(options, stream)
    silences, detection = (None, None)
    if options["chunk_strategy"] == "silence":
        silences, detection = _silences(audio, duration, filters)
    plan = chunk_plan(duration, options["chunk_seconds"], options["overlap_seconds"], silences)
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="asr-audio-", dir=scratch) as temporary:
        try:
            for window in plan:
                path = Path(temporary) / f"chunk-{window['index']:06d}.wav"
                control_path = Path(temporary) / f"control-{window['index']:06d}.wav"
                command = [
                    "ffmpeg",
                    "-nostdin",
                    "-v",
                    "error",
                    "-n",
                    "-ss",
                    str(window["offset_seconds"]),
                    "-i",
                    str(audio),
                    "-t",
                    str(window["duration_seconds"]),
                    "-map",
                    "0:a:0",
                    "-vn",
                    "-sn",
                    "-dn",
                ]
                control_command = [
                    *command,
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-acodec",
                    "pcm_s16le",
                    str(control_path),
                ]
                if filters:
                    command.extend(["-af", ",".join(filters)])
                command.extend(["-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le", str(path)])
                started = time.perf_counter()
                try:
                    subprocess.run(
                        command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
                    )
                    extraction_seconds = time.perf_counter() - started
                    diagnostics = pcm_diagnostics(path)
                    paired_control, comparison = None, None
                    if options["audio_mode"] != "original" or options["enhancement"] != "none":
                        control_started = time.perf_counter()
                        subprocess.run(
                            control_command,
                            check=True,
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE,
                        )
                        control_seconds = time.perf_counter() - control_started
                        control_diagnostics = pcm_diagnostics(control_path)
                        paired_control = {
                            "sha256": sha256_file(control_path),
                            "size_bytes": control_path.stat().st_size,
                            "extraction_command": control_command,
                            "extraction_runtime_seconds": control_seconds,
                            "signal_diagnostics": control_diagnostics,
                            "storage": "bounded temporary control removed after this chunk",
                        }
                        comparison = compare_signal(control_diagnostics, diagnostics)
                    yield (
                        path,
                        {
                            **window,
                            "sha256": sha256_file(path),
                            "size_bytes": path.stat().st_size,
                            "preparation": preparation,
                            "options": options,
                            "original_identity": original,
                            "source_stream": stream,
                            "extraction_command": command,
                            "extraction_runtime_seconds": extraction_seconds,
                            "silence_detection": detection,
                            "signal_diagnostics": diagnostics,
                            "paired_control": paired_control,
                            "signal_comparison": comparison,
                            "signal_comparison_unavailable_reason": (
                                "No optional audio transform; paired control is identical"
                                if comparison is None
                                else None
                            ),
                        },
                    )
                finally:
                    path.unlink(missing_ok=True)
                    control_path.unlink(missing_ok=True)
        finally:
            after = audio.stat()
            if (original["size_bytes"], original["mtime_ns"]) != (after.st_size, after.st_mtime_ns):
                raise ValueError("Original audio changed during preparation")


def reconcile_overlap(records: list[dict], chunks: list[dict]) -> tuple[list[dict], dict]:
    """Remove only exact text duplicates with coincident native times across chunks.

    Conflicting overlapping hypotheses survive as alternatives; this is deliberately
    conservative and never treats repetition, agreement or a decoder score as truth.
    """
    kept, duplicates, disagreements = [], [], []
    consumed_previous = set()
    windows = {
        chunk["index"]: (
            chunk["offset_seconds"],
            chunk["offset_seconds"] + chunk["duration_seconds"],
        )
        for chunk in chunks
    }

    def normalized(text):
        return "".join(c for c in unicodedata.normalize("NFC", text).casefold() if c.isalnum())

    for index, record in enumerate(records):
        start, end = record.get("start"), record.get("end")
        if (
            isinstance(start, bool)
            or isinstance(end, bool)
            or not isinstance(start, (int, float))
            or not isinstance(end, (int, float))
            or not math.isfinite(start)
            or not math.isfinite(end)
            or end <= start
        ):
            kept.append((index, record))
            continue
        chunk = record["chunk_index"]
        possible = []
        for prior_index, prior in reversed(kept):
            if prior["chunk_index"] == chunk or (prior_index, chunk) in consumed_previous:
                continue
            window_a, window_b = windows.get(prior["chunk_index"]), windows.get(chunk)
            if (
                not window_a
                or not window_b
                or min(window_a[1], window_b[1]) <= max(window_a[0], window_b[0])
            ):
                continue
            overlap_start, overlap_end = (
                max(window_a[0], window_b[0]),
                min(window_a[1], window_b[1]),
            )
            a, b = prior.get("start"), prior.get("end")
            if (
                not isinstance(a, (float, int))
                or not isinstance(b, (float, int))
                or not math.isfinite(a)
                or not math.isfinite(b)
                or b <= a
            ):
                continue
            if min(end, b, overlap_end) <= max(start, a, overlap_start):
                continue
            intersection = max(0, min(end, b) - max(start, a))
            union = max(end, b) - min(start, a)
            if intersection and intersection / union >= 0.5:
                possible.append((intersection / union, prior_index, prior))
        matches = [
            candidate
            for candidate in possible
            if normalized(record["text"])
            and normalized(record["text"]) == normalized(candidate[2]["text"])
        ]
        if matches:
            _, prior_index, _ = max(matches, key=lambda candidate: (candidate[0], -candidate[1]))
            consumed_previous.add((prior_index, chunk))
            duplicates.append(
                {
                    "retained_record_index": prior_index,
                    "duplicate_record_index": index,
                    "duplicate": record,
                    "reason": "same_normalized_text_and_time_iou_at_least_0.5",
                }
            )
        else:
            for _, prior_index, _ in possible:
                disagreements.append(
                    {
                        "record_indices": [prior_index, index],
                        "resolution": "both_retained_no_semantic_winner",
                    }
                )
            kept.append((index, record))
    # Native evidence remains in raw chunk order; the derived result follows the
    # actual native timeline, including conflicting alternatives.
    ordered = sorted(
        kept,
        key=lambda pair: (
            pair[1]["start"]
            if isinstance(pair[1].get("start"), (int, float)) and math.isfinite(pair[1]["start"])
            else math.inf,
            pair[0],
        ),
    )
    return [record for _, record in ordered], {
        "method": "conservative_within_model_native_timestamp_duplicate_removal",
        "duplicates": duplicates,
        "disagreements": disagreements,
        "original_record_count": len(records),
        "retained_record_count": len(kept),
        "note": "Raw chunks preserve all alternatives; different words and ambiguous timing are retained",
    }
