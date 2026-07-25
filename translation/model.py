from __future__ import annotations

import gc

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
)

from config.loader import load_config
from core.languages import to_nllb
from core.models import Segment


class NLLBModel:
    def __init__(self) -> None:
        self._model = None
        self._tokenizer = None
        self.config = load_config()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self.loaded:
            return

        self._tokenizer = AutoTokenizer.from_pretrained(self.config.nllb.model)

        self._model = AutoModelForSeq2SeqLM.from_pretrained(
            self.config.nllb.model,
            dtype=torch.float16,
            use_safetensors=True,
        )

        self._model.to(self.config.whisper.device)

    def unload(self) -> None:
        if not self.loaded:
            return

        del self._model
        del self._tokenizer

        self._model = None
        self._tokenizer = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def translate(
        self,
        segments: list[Segment],
        source_language: str,
        target_language: str,
    ) -> list[Segment]:

        if not self.loaded:
            raise RuntimeError("NLLB model is not loaded.")

        source = to_nllb(source_language)
        target = to_nllb(target_language)

        self._tokenizer.src_lang = source

        translated_segments = []

        for segment in segments:
            inputs = self._tokenizer(
                segment.text,
                return_tensors="pt",
                truncation=True,
            ).to(self.config.whisper.device)

            translated = self._model.generate(
                **inputs,
                forced_bos_token_id=(self._tokenizer.convert_tokens_to_ids(target)),
                max_length=512,
            )

            text = self._tokenizer.decode(
                translated[0],
                skip_special_tokens=True,
            )

            translated_segments.append(
                Segment(
                    start=segment.start,
                    end=segment.end,
                    text=text,
                )
            )

        return translated_segments
