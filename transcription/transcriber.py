from __future__ import annotations

import time
from pathlib import Path
from typing import Self

from core.languages import Language
from core.logger import logger
from core.models import TranscriptionResult

from .model import FasterWhisperModel


class WhisperTranscriber:
    def __init__(self) -> None:
        self._model = FasterWhisperModel()

    def __enter__(self) -> Self:
        logger.transcribe("Loading Whisper model...")
        self._model.load()

        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        logger.transcribe("Unloading Whisper model...")
        self._model.unload()

    def detect_language(self, filepath: str | Path) -> Language:
        filepath = Path(filepath)
        if not self._model.loaded:
            raise RuntimeError(
                "Whisper model is not loaded. Use WhisperTranscriber as a context manager."
            )

        start = time.perf_counter()

        try:
            logger.media(f"Detecting language from {filepath.name}")

            result = self._model.detect_language(filepath)

            elapsed = time.perf_counter() - start

            logger.success(
                f"Language detected from {filepath.name} "
                f"({elapsed:.1f}s, language={result.english_name})"
            )

            return result

        except Exception as exc:
            logger.error(f"Language detection failed for {filepath.name}: {exc}")
            raise
        return

    def transcribe(
        self, filepath: str | Path, language: Language | None = None
    ) -> TranscriptionResult:
        filepath = Path(filepath)

        if not self._model.loaded:
            raise RuntimeError(
                "Whisper model is not loaded. Use WhisperTranscriber as a context manager."
            )

        start = time.perf_counter()

        try:
            logger.transcribe(f"Transcribing {filepath.name}")

            result = self._model.transcribe(filepath, language)

            elapsed = time.perf_counter() - start

            logger.success(
                f"Finished transcription: {filepath.name} "
                f"({elapsed:.1f}s, language={result.source_language.english_name})"
            )

            return result

        except Exception as exc:
            logger.error(f"Transcription failed for {filepath.name}: {exc}")
            raise
