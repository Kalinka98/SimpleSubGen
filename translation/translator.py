from __future__ import annotations

from typing import Self

from core.logger import logger
from core.models import (
    SubtitleDocument,
    TranscriptionResult,
)

from .model import NLLBModel


class NLLBTranslator:
    def __init__(self) -> None:
        self._model = NLLBModel()

    def __enter__(self) -> Self:
        logger.translate("Loading NLLB translation model...")

        self._model.load()

        return self

    def __exit__(
        self,
        exc_type,
        exc_value,
        traceback,
    ) -> None:

        logger.translate("Unloading NLLB translation model...")

        self._model.unload()

    def translate(
        self,
        transcription: TranscriptionResult,
        target_language: str,
    ) -> SubtitleDocument:

        if transcription.source_language == target_language:
            logger.translate(f"Skipping translation ({target_language})")

            return SubtitleDocument(
                language=target_language,
                segments=transcription.segments,
            )

        logger.translate(f"Translating {transcription.source_language} -> {target_language}")

        segments = self._model.translate(
            transcription.segments,
            transcription.source_language,
            target_language,
        )

        return SubtitleDocument(
            language=target_language,
            segments=segments,
        )
