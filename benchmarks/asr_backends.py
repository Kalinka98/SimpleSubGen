"""Isolated, local ASR adapters; importing this module never imports inference libraries."""

from __future__ import annotations

import gc
import hashlib
import math
import os
import subprocess
import sys
import tempfile
import time
import unicodedata
from dataclasses import asdict
from pathlib import Path

from .audio import is_control, iter_chunks, reconcile_overlap, validate_options
from .reconciliation import STRATEGIES, reconstruct_transcript

PARAKEET_LANGUAGES = frozenset(
    [
        "bg",
        "hr",
        "cs",
        "da",
        "nl",
        "en",
        "et",
        "fi",
        "fr",
        "de",
        "el",
        "hu",
        "it",
        "lv",
        "lt",
        "mt",
        "pl",
        "pt",
        "ro",
        "sk",
        "sl",
        "es",
        "sv",
        "ru",
        "uk",
    ]
)
QWEN_LANGUAGES = {
    "zh": "Chinese",
    "en": "English",
    "yue": "Cantonese",
    "ar": "Arabic",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "pt": "Portuguese",
    "id": "Indonesian",
    "it": "Italian",
    "ko": "Korean",
    "ru": "Russian",
    "th": "Thai",
    "vi": "Vietnamese",
    "ja": "Japanese",
    "tr": "Turkish",
    "hi": "Hindi",
    "ms": "Malay",
    "nl": "Dutch",
    "sv": "Swedish",
    "da": "Danish",
    "fi": "Finnish",
    "pl": "Polish",
    "cs": "Czech",
    "fil": "Filipino",
    "fa": "Persian",
    "el": "Greek",
    "hu": "Hungarian",
    "mk": "Macedonian",
    "ro": "Romanian",
}


def _json_native(value):
    """Retain selected native evidence without serializing model states or logits."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {str(key): _json_native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_native(item) for item in value]
    if hasattr(value, "detach"):
        return _json_native(value.detach().cpu().tolist())
    if hasattr(value, "tolist"):
        return _json_native(value.tolist())
    if hasattr(value, "item"):
        return _json_native(value.item())
    raise TypeError(f"Unsupported native evidence type: {type(value).__name__}")


def _offset_stamps(stamps, offset: float, text_key: str) -> list[dict]:
    records = []
    for stamp in stamps or []:
        start, end = stamp.get("start"), stamp.get("end")
        if any(isinstance(t, bool) or not isinstance(t, (float, int)) for t in (start, end)):
            raise ValueError("Native timestamps are not numeric seconds")
        if not math.isfinite(start) or not math.isfinite(end):
            raise ValueError("Native timestamps are not finite")
        records.append(
            {
                "start": float(start) + offset,
                "end": float(end) + offset,
                "text": str(stamp.get(text_key, "")),
            }
        )
    return records


def _timed_text_is_complete(records: list[dict], chunks: list[dict]) -> bool:
    """Partial native timestamps must never replace unrepresented recognized words."""

    def normalized(text):
        return "".join(c for c in unicodedata.normalize("NFC", text).casefold() if c.isalnum())

    return all(
        normalized(
            " ".join(
                record["text"] for record in records if record["chunk_index"] == chunk["index"]
            )
        )
        == normalized(chunk["result"]["text"])
        for chunk in chunks
    )


def _chunks(audio: Path, duration: float, seconds: float, scratch: Path):
    """Decode one bounded mono 16 kHz chunk at a time; never copy the original WAV."""
    if scratch.resolve().is_relative_to(audio.parent.resolve()):
        raise ValueError("ASR scratch must be outside the read-only audio directory")
    scratch.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="asr-", dir=scratch) as temporary:
        offset = 0.0
        index = 0
        while offset < duration:
            length = min(seconds, duration - offset)
            path = Path(temporary) / f"chunk-{index:06d}.wav"
            command = [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-ss",
                str(offset),
                "-i",
                str(audio),
                "-t",
                str(length),
                "-map",
                "0:a:0",
                "-vn",
                "-sn",
                "-dn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-acodec",
                "pcm_s16le",
                str(path),
            ]
            try:
                subprocess.run(
                    command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE
                )
                identity = {
                    "index": index,
                    "offset_seconds": offset,
                    "duration_seconds": length,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "preparation": "FFmpeg pcm_s16le, mono conversion (-ac 1), 16000 Hz",
                }
                yield path, identity
            finally:
                path.unlink(missing_ok=True)
            offset += length
            index += 1


class ASRBackend:
    def __init__(self, backend: str, model_path: Path, request: dict):
        if backend not in {"whisper", "parakeet", "qwen-asr"}:
            raise ValueError(f"Unsupported experimental ASR backend: {backend}")
        self.backend = backend
        self.model_path = Path(model_path).resolve(strict=True)
        if backend != "parakeet" and not self.model_path.is_dir():
            raise ValueError("ASR model must be a prepared local model directory")
        self.request = dict(request)
        self.device = request.get("device", "cuda")
        self.chunk_seconds = float(request.get("chunk_seconds", 30))
        if not math.isfinite(self.chunk_seconds) or not 0 < self.chunk_seconds <= 30:
            raise ValueError("chunk_seconds must be greater than zero and at most 30")
        self.audio_options = validate_options(request)
        self.control = is_control(self.audio_options)
        self.reconciliation_strategy = request.get("reconciliation_strategy", "timestamp-iou")
        if self.reconciliation_strategy not in STRATEGIES:
            raise ValueError("Unsupported experimental reconciliation strategy")
        if self.reconciliation_strategy == "midpoint-ownership" and backend != "parakeet":
            raise ValueError("Midpoint ownership requires complete native Parakeet word timestamps")
        self.observed_settings = None
        self.model = None
        self._whisper_context = None
        self._deps = None
        self.settings = {
            "chunk_seconds": None if backend == "whisper" and self.control else self.chunk_seconds,
            "precision": "float16" if backend == "whisper" else None,
            "precision_note": None if backend == "whisper" else "Model has not been loaded",
            "audio_experiment": self.audio_options,
            "historical_control": self.control,
            "reconciliation_strategy": self.reconciliation_strategy,
        }

    def load(self) -> None:
        if self.model is not None:
            return
        # These flags supplement the documented Docker --network none boundary.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        if self.backend == "whisper":
            from .baseline import _components

            self._deps = _components()
            context = self._deps.WhisperTranscriber()
            context._model.config.whisper.model = str(self.model_path)
            context._model.config.whisper.device = self.device
            self._whisper_context = context
            self.model = context.__enter__()
        elif self.backend == "parakeet":
            import nemo.collections.asr as nemo_asr

            checkpoints = (
                [self.model_path]
                if self.model_path.is_file()
                else sorted(self.model_path.glob("*.nemo"))
            )
            if len(checkpoints) != 1 or checkpoints[0].suffix != ".nemo":
                raise ValueError("Parakeet requires exactly one prepared local .nemo checkpoint")
            self.model = nemo_asr.models.ASRModel.restore_from(
                restore_path=str(checkpoints[0]),
                map_location=self.device,
            )
            self.model.eval()
            try:
                self.settings["precision"] = str(next(self.model.parameters()).dtype)
                self.settings["precision_note"] = (
                    "Observed first parameter dtype; native NeMo execution"
                )
            except (AttributeError, StopIteration):
                self.settings["precision_note"] = "NeMo did not expose a parameter dtype"
        else:
            import torch
            from qwen_asr import Qwen3ASRModel

            precision = self.request.get("precision", "float16")
            if precision not in {"float16", "bfloat16", "float32"}:
                raise ValueError("Unsupported Qwen ASR precision")
            self.model = Qwen3ASRModel.from_pretrained(
                str(self.model_path),
                dtype=getattr(torch, precision),
                device_map=self.device,
                local_files_only=True,
                max_inference_batch_size=1,
                max_new_tokens=int(self.request.get("max_new_tokens", 512)),
            )
            self.settings.update(precision=precision, precision_note="Explicit loader dtype")

        from .model_telemetry import observe_model

        # The V1 wrapper does not expose parameters directly. Look through its
        # native model when available, retaining null reasons for opaque runtimes.
        native = getattr(self.model, "_model", self.model)
        if self.backend == "qwen-asr":
            native = getattr(self.model, "model", native)
        self.observed_settings = observe_model(native)

    def transcribe(self, audio: Path, language: str, duration: float) -> dict:
        if self.model is None:
            raise RuntimeError("Load the ASR backend before transcription")
        audio = Path(audio).resolve(strict=True)
        if not audio.is_file() or not math.isfinite(duration) or duration <= 0:
            raise ValueError("ASR needs a local audio file with positive finite duration")
        if self.backend == "whisper" and self.control:
            result = self.model.transcribe(audio, language=self._deps.get_language(language))
            segments = [asdict(segment) for segment in result.segments]
            return {
                "language": result.source_language.iso639_1,
                "segments": segments,
                "text": " ".join(s["text"] for s in segments),
                "settings": dict(self.settings),
                "native_evidence": {
                    "word_timestamps": None,
                    "confidence": None,
                    "language_evidence": {
                        "supplied_language": language,
                        "reported_language": result.source_language.iso639_1,
                        "probabilities": None,
                    },
                    "notes": [
                        "V1 settings and reading-duration timing adjustment are preserved.",
                        "V1 exposes segment timing only; word timing/confidence unavailable.",
                    ],
                },
                "raw": {"segments": segments},
            }
        supported = PARAKEET_LANGUAGES if self.backend == "parakeet" else QWEN_LANGUAGES
        if self.backend != "whisper" and language not in supported:
            raise ValueError(f"{self.backend} does not document support for {language}")
        if not self.request.get("scratch_dir"):
            raise ValueError("Alternative ASR requires an application-owned scratch_dir")
        segments, words, chunks, confidence = [], [], [], []
        notes = [
            "Sequential bounded chunks; chunk boundaries may affect recognition quality.",
            "Chunk offsets describe audio preparation, not inferred word or segment timing.",
        ]
        stream = (
            _chunks(audio, duration, self.chunk_seconds, Path(self.request["scratch_dir"]))
            if self.control
            else iter_chunks(audio, duration, Path(self.request["scratch_dir"]), self.audio_options)
        )
        tagged_segments, tagged_words = [], []
        try:
            for path, identity in stream:
                inference_started = time.perf_counter()
                if self.backend == "whisper":
                    output = self.model.transcribe(path, language=self._deps.get_language(language))
                    native_segments = [asdict(segment) for segment in output.segments]
                    chunk_segments = _offset_stamps(
                        native_segments, identity["offset_seconds"], "text"
                    )
                    segments.extend(chunk_segments)
                    tagged_segments.extend(
                        {**record, "chunk_index": identity["index"]} for record in chunk_segments
                    )
                    raw = {
                        "text": " ".join(record["text"] for record in native_segments),
                        "segments": native_segments,
                        "language": output.source_language.iso639_1,
                    }
                elif self.backend == "parakeet":
                    output = self.model.transcribe(
                        [str(path)],
                        batch_size=1,
                        return_hypotheses=True,
                        timestamps=True,
                        num_workers=0,
                        verbose=False,
                    )
                    # NeMo releases expose a hypothesis list, or a (best, all) tuple.
                    if isinstance(output, tuple):
                        output = output[0]
                    hypothesis = output[0]
                    native_stamps = _json_native(getattr(hypothesis, "timestamp", None))
                    native_stamps = native_stamps if isinstance(native_stamps, dict) else {}
                    offset = identity["offset_seconds"]
                    chunk_segments = _offset_stamps(native_stamps.get("segment"), offset, "segment")
                    chunk_words = _offset_stamps(native_stamps.get("word"), offset, "word")
                    segments.extend(chunk_segments)
                    words.extend(chunk_words)
                    tagged_segments.extend(
                        {**record, "chunk_index": identity["index"]} for record in chunk_segments
                    )
                    tagged_words.extend(
                        {**record, "chunk_index": identity["index"]} for record in chunk_words
                    )
                    native_confidence = {
                        name: _json_native(getattr(hypothesis, name, None))
                        for name in ("word_confidence", "token_confidence", "frame_confidence")
                    }
                    if any(value is not None for value in native_confidence.values()):
                        confidence.append({"chunk_index": identity["index"], **native_confidence})
                    raw = {
                        "text": str(hypothesis.text or ""),
                        "timestamp": native_stamps,
                        "confidence": native_confidence,
                        "decoder_score": _json_native(getattr(hypothesis, "score", None)),
                        "language": _json_native(getattr(hypothesis, "langs", None)),
                    }
                else:
                    output = self.model.transcribe(
                        audio=str(path),
                        language=QWEN_LANGUAGES[language],
                        return_time_stamps=False,
                    )
                    result = output[0]
                    raw = {"text": result.text, "language": result.language}
                chunks.append(
                    {
                        **identity,
                        "result": raw,
                        "inference_runtime_seconds": time.perf_counter() - inference_started,
                    }
                )
        finally:
            stream.close()
        reconciliation = (
            None
            if self.reconciliation_strategy == "midpoint-ownership"
            else {"method": None, "unavailable_reason": "No overlapping chunks requested"}
        )
        text = " ".join(chunk["result"]["text"] for chunk in chunks).strip()
        if (
            self.audio_options["overlap_seconds"]
            and self.reconciliation_strategy == "timestamp-iou"
        ):
            if (
                self.backend == "parakeet"
                and tagged_words
                and _timed_text_is_complete(tagged_words, chunks)
            ):
                resolved, reconciliation = reconcile_overlap(tagged_words, chunks)
                words = [
                    {key: record[key] for key in ("start", "end", "text")} for record in resolved
                ]
                segments = words.copy()
                text = " ".join(record["text"] for record in words)
                reconciliation["output_representation"] = "native_word_intervals"
                reconciliation["source_records"] = tagged_words
            elif (
                self.backend == "parakeet"
                and tagged_segments
                and _timed_text_is_complete(tagged_segments, chunks)
            ):
                resolved, reconciliation = reconcile_overlap(tagged_segments, chunks)
                segments = [
                    {key: record[key] for key in ("start", "end", "text")} for record in resolved
                ]
                text = " ".join(record["text"] for record in segments)
                reconciliation["output_representation"] = "native_segment_intervals"
                reconciliation["source_records"] = tagged_segments
            else:
                reconciliation = {
                    "method": None,
                    "unavailable_reason": (
                        "V1 Whisper segment ends include reading-duration adjustments; acoustic-native overlap timing unavailable"
                        if self.backend == "whisper"
                        else (
                            "Native timestamps do not cover all recognized chunk text; partial timing cannot safely replace the full transcript"
                            if self.backend == "parakeet"
                            else "The native ASR wrapper returned no acoustic timestamps; overlapping text is retained without guessed deduplication"
                        )
                    ),
                    "resolution": "all_chunk_outputs_retained_possible_duplicate_speech",
                }
        if self.backend == "parakeet":
            notes.extend(
                [
                    "Language is declared input metadata; Parakeet auto-detects without a language prompt.",
                    "Native decoder score is preserved separately and is not a calibrated probability.",
                    "Confidence is null when the native default decoder does not return it.",
                ]
            )
        elif self.backend == "qwen-asr":
            notes.extend(
                [
                    "No forced aligner was loaded; native ASR provides no acoustic timestamps/confidence.",
                    "Language was forced by request; returned language is not independent detection evidence.",
                    "Qwen public wrapper does not expose generated token IDs or stop reasons.",
                ]
            )
        else:
            notes.append(
                "V1 Whisper settings and adjusted segment ends retained on explicitly transformed chunks; no acoustic word timestamps"
            )
        result = {
            "language": language,
            "segments": segments,
            "settings": dict(self.settings),
            "text": text,
            "native_evidence": {
                "word_timestamps": words or None,
                "confidence": confidence or None,
                "language_evidence": {
                    "declared_language": language,
                    "forced_language": QWEN_LANGUAGES[language]
                    if self.backend == "qwen-asr"
                    else None,
                    "native_per_chunk": [chunk["result"]["language"] for chunk in chunks],
                    "probabilities": None,
                },
                "notes": notes,
                "overlap_reconciliation": reconciliation,
                "audio_preparation": {
                    "extraction_runtime_seconds": (
                        sum(
                            chunk["extraction_runtime_seconds"]
                            + (chunk.get("paired_control") or {}).get(
                                "extraction_runtime_seconds", 0
                            )
                            for chunk in chunks
                        )
                        if chunks and all("extraction_runtime_seconds" in chunk for chunk in chunks)
                        else None
                    ),
                    "extraction_runtime_unavailable_reason": (
                        "Historical control extraction does not expose a separate timer"
                        if self.control
                        else None
                    ),
                    "signal_loss_warnings": [
                        {
                            "chunk_index": chunk["index"],
                            "flags": chunk["signal_comparison"]["flags"],
                        }
                        for chunk in chunks
                        if chunk.get("signal_comparison", {})
                        and chunk["signal_comparison"]["flags"]
                    ],
                    "note": "Signal-loss warnings require listening review; they do not establish missing speech",
                },
            },
            "raw": {"chunks": chunks},
        }
        if self.reconciliation_strategy == "midpoint-ownership":
            return reconstruct_transcript(result, self.reconciliation_strategy)
        return result

    def close(self) -> None:
        if self._whisper_context is not None:
            context, self._whisper_context = self._whisper_context, None
            context.__exit__(None, None, None)
        self.model = None
        self._deps = None
        gc.collect()
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            torch.cuda.empty_cache()
