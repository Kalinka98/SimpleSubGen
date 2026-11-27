"""Local experimental translation adapters. Inference imports occur only at load time."""

from __future__ import annotations

import json
from pathlib import Path


def context_messages(unit: dict, source: str, target: str) -> list[dict]:
    """Instruction tuning is used only by EuroLLM, never by NLLB or TranslateGemma."""
    return [
        {
            "role": "user",
            "content": (
                f"Translate the current dialogue from {source} to {target}. Preserve names, titles, "
                "negation and deliberate repetitions. Neighboring dialogue is context only; do not "
                "translate or add it. Return exactly one JSON object with keys unit_id, source_ids, "
                "text. Copy unit_id and source_ids exactly. No other text.\n"
                + json.dumps(
                    {
                        "unit_id": unit["unit_id"],
                        "source_ids": unit["source_ids"],
                        "previous_dialogue": unit.get("previous_text", ""),
                        "current_dialogue": unit["text"],
                        "following_dialogue": unit.get("next_text", ""),
                    },
                    ensure_ascii=False,
                )
            ),
        }
    ]


def parse_context_output(raw: str, unit: dict) -> str:
    """Fail closed on invalid structure, preserving the raw candidate in the caller."""
    value = json.loads(raw)
    if not isinstance(value, dict) or set(value) != {"unit_id", "source_ids", "text"}:
        raise ValueError("Structured output needs exactly unit_id, source_ids and text")
    if value["unit_id"] != unit["unit_id"] or value["source_ids"] != unit["source_ids"]:
        raise ValueError("Structured output changed the source mapping")
    if not isinstance(value["text"], str):
        raise ValueError("Structured output text must be a string")  # noqa: TRY004 - Invalid structured-output schema.
    return value["text"]


class TranslationBackend:
    def __init__(self, backend: str, model_path: Path, request: dict):
        self.backend, self.path, self.request = backend, model_path, request
        self.model = self.tokenizer = self.processor = None

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoModelForSeq2SeqLM, AutoTokenizer

        device = self.request.get("device", "cuda")
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        options = {"local_files_only": True, "use_safetensors": True, "torch_dtype": dtype}
        if self.backend == "nllb":
            self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
            self.model = AutoModelForSeq2SeqLM.from_pretrained(self.path, **options).to(device)
        elif self.backend == "translategemma":
            from transformers import AutoModelForImageTextToText, AutoProcessor

            self.processor = AutoProcessor.from_pretrained(self.path, local_files_only=True)
            self.tokenizer = self.processor.tokenizer
            self.model = AutoModelForImageTextToText.from_pretrained(
                self.path,
                **options,
            ).to(device)
        elif self.backend == "eurollm":
            from transformers import BitsAndBytesConfig

            if not device.startswith("cuda"):
                raise ValueError("The EuroLLM experiment requires CUDA for NF4 quantization")
            self.tokenizer = AutoTokenizer.from_pretrained(self.path, local_files_only=True)
            options.update(
                device_map={"": device},
                quantization_config=BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=dtype,
                ),
            )
            self.model = AutoModelForCausalLM.from_pretrained(self.path, **options)
        else:
            raise ValueError(f"Unknown translation backend: {self.backend}")
        self.model.eval()

    def translate(self, unit: dict, source: str, target: str) -> dict:
        import torch

        from core.languages import get_language, to_nllb

        maximum = self.request.get("max_new_tokens", 512)
        generation = {
            "do_sample": False,
            "repetition_penalty": self.request.get("repetition_penalty", 1.0),
        }
        if self.backend == "nllb":
            self.tokenizer.src_lang = to_nllb(source)
            inputs = self.tokenizer(unit["text"], return_tensors="pt", truncation=False)
            # Training limit is not a document-context capability. Never silently truncate.
            input_limit = 512
            generation.update(
                forced_bos_token_id=self.tokenizer.convert_tokens_to_ids(to_nllb(target)),
                max_length=self.request.get("nllb_max_length", 512),
            )
        elif self.backend == "translategemma":
            messages = [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "source_lang_code": source,
                            "target_lang_code": target,
                            "text": unit["text"],
                        }
                    ],
                }
            ]
            inputs = self.processor.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            input_limit = 2048
            generation["max_new_tokens"] = maximum
        else:
            if self.request["strategy"] == "context":
                messages = context_messages(
                    unit, get_language(source).english_name, get_language(target).english_name
                )
            else:
                messages = [
                    {
                        "role": "user",
                        "content": (
                            f"Translate the following {get_language(source).english_name} dialogue into "
                            f"{get_language(target).english_name}. Return only the translation. "
                            "Preserve names, titles, meaning, negation and repetitions.\n"
                            + unit["text"]
                        ),
                    }
                ]
            inputs = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                return_dict=True,
                return_tensors="pt",
            )
            input_limit = int(getattr(self.model.config, "max_position_embeddings", 4096)) - maximum
            generation["max_new_tokens"] = maximum
        input_tokens = inputs["input_ids"].shape[-1]
        if input_tokens > input_limit:
            raise ValueError(
                f"Input has {input_tokens} tokens, limit {input_limit}; regroup explicitly"
            )
        inputs = inputs.to(self.model.device)
        with torch.inference_mode():
            output = self.model.generate(**inputs, **generation)[0]
        sequence_tokens = len(output)
        tokens = output if self.backend == "nllb" else output[input_tokens:]
        raw = self.tokenizer.decode(tokens, skip_special_tokens=True)
        eos = self.tokenizer.eos_token_id
        eos_ids = eos if isinstance(eos, list) else [eos]
        metadata = {
            "input_tokens": input_tokens,
            "output_tokens": len(tokens) - 1 if self.backend == "nllb" else len(tokens),
            "output_tokens_note": "Generated tokens include language/EOS specials; encoder-decoder start excluded",
            "output_sequence_tokens": sequence_tokens,
            "max_new_tokens": maximum if self.backend != "nllb" else None,
            "sequence_limit": generation.get("max_length"),
            "ended_with_eos": int(output[-1]) in eos_ids if len(output) else False,
            "decoding": generation,
        }
        return {"raw_output": raw, "generation": metadata}

    def close(self) -> None:
        import gc

        import torch

        self.model = self.tokenizer = self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
