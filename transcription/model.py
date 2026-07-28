from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import torch
from stable_whisper import load_faster_whisper

from config.loader import load_config
from core.languages import get_language
from core.models import Segment, TranscriptionResult


class FasterWhisperModel:
    def __init__(self) -> None:
        self._model: Any | None = None
        self.config = load_config()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self.loaded:
            return

        self._model = load_faster_whisper(
            model_size_or_path=self.config.whisper.model,
            device=self.config.whisper.device,
            compute_type="float16",
        )

    def unload(self) -> None:
        if self._model is None:
            return

        del self._model
        self._model = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def transcribe(
        self,
        filepath: str | Path,
    ) -> TranscriptionResult:

        if self._model is None:
            raise RuntimeError("Whisper model is not loaded.")

        result = self._model.transcribe(
            str(filepath),
            beam_size=5,
            vad=True,
        )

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
