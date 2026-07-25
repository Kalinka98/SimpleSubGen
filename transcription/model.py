from __future__ import annotations

import gc
from pathlib import Path

import torch
from faster_whisper import WhisperModel

from config.loader import load_config
from core.logger import logger
from core.models import Segment, TranscriptionResult


class FasterWhisperModel:
    def __init__(self) -> None:
        self._model: WhisperModel | None = None
        self.config = load_config()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        logger.transcribe("Loading Whisper model...")
        if self.loaded:
            return

        self._model = WhisperModel(
            model_size_or_path=self.config.whisper.model,
            device=self.config.whisper.device,
            compute_type="float16",
        )

    def unload(self) -> None:
        logger.transcribe("Unloading Whisper model...")
        if self._model is None:
            return

        del self._model
        self._model = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def transcribe(self, filepath: str | Path) -> TranscriptionResult:
        if self._model is None:
            raise RuntimeError("Whisper model is not loaded.")

        segments, info = self._model.transcribe(
            str(filepath),
            beam_size=5,
            vad_filter=True,
        )

        result = []

        for segment in segments:
            result.append(
                Segment(
                    start=segment.start,
                    end=segment.end,
                    text=segment.text.strip(),
                )
            )
        return TranscriptionResult(
            source_language=info.language,
            segments=result,
        )
