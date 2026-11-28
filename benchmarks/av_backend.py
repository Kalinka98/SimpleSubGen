"""Bounded Qwen2.5-Omni text-only feasibility adapter, with experimental NF4 loading."""

from __future__ import annotations

from pathlib import Path

from .model_telemetry import generation_telemetry, observe_model


def messages_for(
    audio: Path, video: Path | None, candidate: dict | None, language: str
) -> list[dict]:
    content = [{"type": "audio", "audio": str(audio)}]
    if video is not None:
        # Audio remains the identical explicitly selected stream in both conditions.
        content.append({"type": "video", "video": str(video), "fps": 1.0})
    prompt = f"Transcribe the audible {language} dialogue verbatim in its original language. "
    prompt += "Do not invent dialogue from the scene. Return transcription text only."
    if candidate is not None:
        prompt = (
            f"Review this candidate {language} transcript against the audible dialogue and "
            "video. Return the candidate, proposed corrections and uncertain passages, "
            "with reasons grounded in the audio. Do not treat visible scene plausibility "
            "as proof of spoken words. This is a hypothesis, not ground truth.\nCandidate:\n"
            + (" ".join(segment["text"] for segment in candidate["segments"])
               if candidate["segments"] else candidate["text"])
        )
    content.append({"type": "text", "text": prompt})
    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, capable of "
                    "perceiving auditory and visual inputs, as well as generating text and speech.",
                }
            ],
        },
        {"role": "user", "content": content},
    ]


class AVBackend:
    def __init__(self, backend: str, model_path: Path, request: dict):
        self.path, self.request = model_path, request
        self.model = self.processor = None
        self.observed_settings = None

    def load(self) -> None:
        import torch
        from transformers import (
            BitsAndBytesConfig,
            Qwen2_5OmniForConditionalGeneration,
            Qwen2_5OmniProcessor,
        )

        device = self.request.get("device", "cuda")
        if not device.startswith("cuda"):
            raise ValueError("Omni NF4 feasibility adapter requires CUDA")
        self.processor = Qwen2_5OmniProcessor.from_pretrained(self.path, local_files_only=True)
        self.model = Qwen2_5OmniForConditionalGeneration.from_pretrained(
            self.path,
            local_files_only=True,
            use_safetensors=True,
            torch_dtype=torch.float16,
            device_map={"": device},
            enable_audio_output=False,
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.float16,
                llm_int8_skip_modules=["visual", "audio_tower", "talker", "token2wav"],
            ),
        )
        self.model.eval()
        self.observed_settings = observe_model(self.model)

    def recognize(self, audio: Path, video: Path | None, candidate: dict | None) -> dict:
        import torch
        from qwen_omni_utils import process_mm_info

        from core.languages import get_language

        messages = messages_for(
            audio, video, candidate, get_language(self.request["language"]).english_name
        )
        text = self.processor.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=False
        )
        audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
        inputs = self.processor(
            text=text,
            audio=audios,
            images=images,
            videos=videos,
            return_tensors="pt",
            padding=True,
            use_audio_in_video=False,
        )
        inputs = inputs.to(self.model.device).to(self.model.dtype)
        input_tokens = inputs["input_ids"].shape[-1]
        maximum = self.request["max_new_tokens"]
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                use_audio_in_video=False,
                return_audio=False,
                thinker_max_new_tokens=maximum,
                thinker_do_sample=False,
            )
        # return_audio=False returns text IDs, with no talker waveform.
        tokens = output[0][input_tokens:]
        decoded = self.processor.batch_decode(
            [tokens], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        # The text thinker owns the applicable generation configuration, not the talker.
        thinker = getattr(self.model, "thinker", self.model)
        return {
            "text": decoded,
            "segments": [],
            "native_evidence": {
                "word_timestamps": None,
                "confidence": None,
                "note": "No native acoustic alignment/confidence exposed by this text generation path",
            },
            "generation": {
                "input_tokens": input_tokens,
                "output_tokens": len(tokens),
                "output_sequence_tokens": len(output[0]),
                "max_new_tokens": maximum,
                **generation_telemetry(
                    thinker,
                    getattr(self.processor, "tokenizer", None),
                    tokens,
                    output_tokens=len(tokens),
                    output_sequence_tokens=len(output[0]),
                    max_new_tokens=maximum,
                ),
            },
            "configuration": {
                "quantization": "experimental bitsandbytes NF4",
                "video_fps": 1,
                "audio_in_video": False,
                "talker_enabled": False,
                "observed_model": self.observed_settings,
            },
            "memory_note": "This NF4 path has not been validated against published AWQ memory figures",
        }

    def close(self) -> None:
        import gc

        import torch

        self.model = self.processor = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
