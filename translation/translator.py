from __future__ import annotations

from typing import Self

from rich.console import Console

from core.languages import Language
from core.logger import logger
from core.models import (
    SubtitleDocument,
    TranscriptionResult,
)

from .model import NLLBModel


class NLLBTranslator:
    def __init__(self) -> None:
        self._model = NLLBModel()
        self.console = Console()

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
        target_language: Language,
    ) -> SubtitleDocument:

        logger.translate(
            f"Translating {transcription.source_language.english_name} -> {target_language.english_name}"
        )
        with self.console.status(
            "[bold green]Translating...",
            spinner="dots",
        ):
            segments = self._model.translate(
                transcription.segments,
                transcription.source_language.nllb,
                target_language.nllb,
            )

        return SubtitleDocument(
            language=target_language,
            segments=segments,
        )
