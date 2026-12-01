from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch
from stable_whisper import load_faster_whisper

from config.loader import load_config
from core.languages import Language, get_language
from core.models import Segment, TranscriptionResult

WORDS_PER_MINUTE = 180
MIN_DURATION = 1.2
MAX_DURATION = 6.0
MIN_GAP = 0.05


class FasterWhisperModel:
    def __init__(self) -> None:
        self._model: Any | None = None
        self._parked = False
        self.config = load_config()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self.loaded:
            if self._parked:
                try:
                    self._model.model.load_model()
                except Exception:
                    self.unload()
                    raise
                self._parked = False
            return

        self._model = load_faster_whisper(
            model_size_or_path=self.config.whisper.model,
            device=self.config.whisper.device,
            compute_type="float16",
        )

    def park(self) -> None:
        """Keep the weights in RAM while translation uses the GPU."""
        if self.loaded and not self._parked and self.config.whisper.device.startswith("cuda"):
            try:
                self._model.model.unload_model(to_cpu=True)
            except Exception:
                self.unload()
                raise
            self._parked = True

    def unload(self) -> None:
        if self._model is None:
            return

        del self._model
        self._model = None
        self._parked = False

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def detect_language(
        self,
        filepath: str | Path,
    ) -> Language:

        if self._model is None:
            raise RuntimeError("Whisper model is not loaded.")

        result = self._model.transcribe(
            str(filepath),
            beam_size=1,
            vad_filter=True,
            word_timestamps=False,
            verbose=None,
        )

        return get_language(result.language)

    def _reading_duration(self, text: str) -> float:
        words = len(text.split())
        seconds = words / (WORDS_PER_MINUTE / 60)

        return max(
            MIN_DURATION,
            min(MAX_DURATION, seconds + 0.3),
        )

    def _adjust_timings(self, result) -> None:
        segments = result.segments

        for i, segment in enumerate(segments):
            desired_end = segment.start + self._reading_duration(segment.text)

            if i < len(segments) - 1:
                desired_end = min(
                    desired_end,
                    segments[i + 1].start - MIN_GAP,
                )

            segment.end = max(segment.end, desired_end)

    def transcribe(
        self,
        filepath: str | Path,
        language: Language | None = None,
    ) -> TranscriptionResult:

        if self._model is None:
            raise RuntimeError("Whisper model is not loaded.")

        kwargs = {"beam_size": 5, "vad": True, "verbose": None}

        if language is not None:
            kwargs["language"] = language.iso639_1

        result = self._model.transcribe(
            str(filepath),
            **kwargs,
        )

        self._adjust_timings(result)

        segments = []

        for segment in result.segments:
            segments.append(
                Segment(
                    start=segment.start,
                    end=segment.end,
                    text=segment.text.strip(),
                )
            )

        return TranscriptionResult(
            source_language=get_language(result.language),
            segments=segments,
        )
