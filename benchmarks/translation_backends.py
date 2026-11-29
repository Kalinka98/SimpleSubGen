"""Local experimental translation adapters. Inference imports occur only at load time."""

from __future__ import annotations

import json
from pathlib import Path

from .model_telemetry import generation_telemetry, observe_model


def context_messages(
    unit: dict,
    source: str,
    target: str,
    *,
    output_format: str = "json",
) -> list[dict]:
    if output_format not in {"json", "plain"}:
        raise ValueError("Context output format must be json or plain")
    expected_output = json.dumps(
        {
            "unit_id": unit["unit_id"],
            "source_ids": unit["source_ids"],
            "text": "<translation>",
        },
        ensure_ascii=False,
    )

    prompt = f"""
You are a professional subtitle translator.

Translate the CURRENT DIALOGUE from {source} into {target}.

PREVIOUS DIALOGUE:
{unit.get("previous_text", "")}

CURRENT DIALOGUE:
{unit["text"]}

FOLLOWING DIALOGUE:
{unit.get("next_text", "")}

Translation requirements:
- Translate every statement in the current dialogue.
- Use the previous and following dialogue only as context.
- Preserve meaning, names, titles, negation and formality.
- Preserve distinctions between speakers.
- Use natural grammar and punctuation in {target}.
- Do not invent, omit or summarize dialogue.
- Do not translate the neighboring dialogue.

""".strip()

    if output_format == "json":
        prompt += f"""

Return exactly one JSON object in the following format:

{expected_output}

Replace <translation> with the actual {target} translation
of the CURRENT DIALOGUE.

Keep unit_id and source_ids unchanged.
Do not repeat the original dialogue.
Do not include explanations or Markdown.
""".rstrip()
    else:
        # The caller owns the unit identity and attaches it to this one response.
        # Keep the successful labeled source-context prompt; IDs are not model work.
        prompt += """

Return only the translation of the CURRENT DIALOGUE as plain text.
Do not return identifiers, JSON, the original dialogue, explanations or Markdown.
""".rstrip()

    return [
        {
            "role": "user",
            "content": prompt,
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
        self.observed_settings = None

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

            if device.startswith("cuda"):
                if not torch.cuda.is_bf16_supported():
                    raise RuntimeError(
                        "TranslateGemma requires BF16 support for this CUDA experiment"
                    )

                options["torch_dtype"] = torch.bfloat16

            self.processor = AutoProcessor.from_pretrained(
                self.path,
                local_files_only=True,
            )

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
        self.observed_settings = observe_model(self.model)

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
                    unit,
                    get_language(source).english_name,
                    get_language(target).english_name,
                    output_format=self.request.get("context_output", "json"),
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
        output_tokens = len(tokens) - 1 if self.backend == "nllb" else len(tokens)
        metadata = {
            "input_tokens": input_tokens,
            "input_token_limit": input_limit,
            "input_truncation_requested": False,
            "input_limit_policy": (
                "NLLB encoder input bound"
                if self.backend == "nllb"
                else "TranslateGemma native-template input bound"
                if self.backend == "translategemma"
                else "Observed model context capacity minus requested maximum new tokens"
            ),
            "output_tokens": output_tokens,
            "output_tokens_note": "Generated tokens include language/EOS specials; encoder-decoder start excluded",
            "output_sequence_tokens": sequence_tokens,
            "max_new_tokens": maximum if self.backend != "nllb" else None,
            "sequence_limit": generation.get("max_length"),
            "decoding": generation,
            **generation_telemetry(
                self.model,
                self.tokenizer,
                tokens,
                output_tokens=output_tokens,
                output_sequence_tokens=sequence_tokens,
                max_new_tokens=maximum if self.backend != "nllb" else None,
                sequence_limit=generation.get("max_length"),
                generation_options=generation,
            ),
        }
        return {"raw_output": raw, "generation": metadata}

    def close(self) -> None:
        import gc

        import torch

        self.model = self.tokenizer = self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
