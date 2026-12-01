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
        self._parked = False
        self.config = load_config()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        if self.loaded:
            if self._parked:
                try:
                    self._model.to(self.config.whisper.device)
                except Exception:
                    self.unload()
                    raise
                self._parked = False
            return

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.nllb.model)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(
                self.config.nllb.model, dtype=torch.float16, use_safetensors=True
            )
            self._model.to(self.config.whisper.device)
        except Exception:
            self.unload()
            raise

    def park(self) -> None:
        """Keep the weights in RAM while transcription uses the GPU."""
        if self.loaded and not self._parked and self.config.whisper.device.startswith("cuda"):
            try:
                self._model.to("cpu")
            except Exception:
                self.unload()
                raise
            self._parked = True
            torch.cuda.empty_cache()

    def unload(self) -> None:
        if self._model is None and self._tokenizer is None:
            return

        del self._model
        del self._tokenizer

        self._model = None
        self._tokenizer = None
        self._parked = False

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

        batch_size = self.config.nllb.batch_size
        target_token_id = self._tokenizer.convert_tokens_to_ids(target)
        for offset in range(0, len(segments), batch_size):
            batch = segments[offset : offset + batch_size]
            inputs = self._tokenizer(
                [segment.text for segment in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
            ).to(self.config.whisper.device)

            translated = self._model.generate(
                **inputs,
                forced_bos_token_id=target_token_id,
                max_length=512,
            )

            texts = self._tokenizer.batch_decode(
                translated,
                skip_special_tokens=True,
            )

            for segment, text in zip(batch, texts, strict=True):
                translated_segments.append(
                    Segment(
                        start=segment.start,
                        end=segment.end,
                        text=text,
                    )
                )

        return translated_segments
