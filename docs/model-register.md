# Model and runtime register

Application licensing does not relicense model weights. Initial use is personal/noncommercial.
Check exact checkpoint terms before downloading or redistributing assets; retain required notices.
Model weights are downloaded separately, never bundled automatically into the application image.
Only V1 assets are used in Phase 0. Later candidates remain unselected experiments.

| Candidate | Licence / restrictions | Experiment and compatibility |
| --- | --- | --- |
| [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | Converted checkpoint lists MIT | V1 Whisper baseline, unchanged FP16/beam/VAD settings and stable-ts timing. Record the conversion and immutable revision. |
| [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | CC BY-NC 4.0; card describes research/sentence translation and production/length limitations | V1 translation baseline. Do not assume larger blocks provide reliable context handling. |
| [Parakeet TDT 0.6B V3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | CC BY 4.0, attribution required | Supported European languages include Bulgarian/Italian, not Japanese; native word/segment timing. Isolate NeMo requirements. |
| [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Apache 2.0 | Italian/Japanese supported; Bulgarian absent from its documented list. Separate alignment capability. |
| [TranslateGemma 4B](https://huggingface.co/google/translategemma-4b-it), [12B](https://huggingface.co/google/translategemma-12b-it) | Gemma terms, gated acceptance; preserve notices and usage restrictions | Official specialized translation template and bounded 2K input. Test 4B first, quantized 12B if feasible. Arbitrary system/JSON prompts are not assumed supported. |
| [EuroLLM-9B-Instruct](https://huggingface.co/utter-project/EuroLLM-9B-Instruct) | Apache 2.0 | Bulgarian supported. Compare quantized translation on identical ASR and manually corrected inputs separately. |
| [EuroLLM-22B-Instruct-2512](https://huggingface.co/utter-project/EuroLLM-22B-Instruct-2512) | Apache 2.0 on the inspected card; verify selected revision | Optional higher-capacity feasibility experiment, without an assumed shared-memory fit. |
| [SeamlessM4T V2](https://huggingface.co/facebook/seamless-m4t-v2-large) | CC BY-NC 4.0 | Speech-to-English/Bulgarian candidate alongside source transcription. |
| [Omni 3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B), [7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) | 3B: Qwen Research; 7B: Apache 2.0. Do not substitute one licence for another | Early audio-only, direct audiovisual and candidate-verification experiments. Quantized execution and memory require measurement. |
| [Qwen3-ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) | Apache 2.0 | Bounded source alignment; documented languages exclude Bulgarian. |
| [WhisperX](https://github.com/m-bain/whisperX), [stable-ts](https://github.com/jianfch/stable-ts) | Audit code and each auxiliary checkpoint separately at integration | Language-specific alignment resources are additional dependencies; do not infer Bulgarian support from Whisper's list. |
| [Demucs](https://github.com/facebookresearch/demucs), [AV-HuBERT](https://github.com/facebookresearch/av_hubert) | Verify checkpoint terms separately; original repositories are archived | Enhancement/lip-reading research only. Preserve original audio and verify language, dependencies and speech retention. |

The [Qwen-ASR dependency declaration](https://github.com/QwenLM/Qwen3-ASR/blob/main/pyproject.toml)
currently pins Transformers 4.57.6, conflicting with this application's requirement of at least
5.14.1. Keep isolated, pinned experimental environments instead of altering the V1 environment.
Verify the declaration again for the exact revision used.

Omni's [published memory tables](https://github.com/QwenLM/Qwen2.5-Omni) include approximately
18.4 GB for 3B BF16 and 11.6–11.8 GB for some quantized 7B configurations on 15-second video.
Those figures do not prove a safe fit on a shared 12 GB GPU. Measure actual short-clip, text-only,
bounded-frame configurations, including process RAM and co-tenant headroom. Production ceilings
are provisional controls, not arbitrary experimental exclusions.

Record requested model, immutable revision where exposed, runtime/dependency versions, precision,
audio variant and input hashes. Baseline V1 exposes only segment text/times and does not return
loaded revisions or acoustic confidence; missing evidence remains explicit. Using commit-named
local snapshot paths records a reproducible revision; retain downloaded asset checksums too.

Download tokenizers, VAD/alignment assets and all auxiliary resources during setup. Verify with
networking disabled. A complete main-model download does not prove offline readiness. No cloud
inference or media uploads are permitted.

Keep ASR and translation quality separate. Compare direct Bulgarian translation with English
pivoting, and assess quantization independently. Do not allow visual/context plausibility to
replace speech evidence. Align source language only. No production winner is selected yet.

For later public-data checks, [FLEURS](https://huggingface.co/datasets/google/fleurs) lists
CC BY 4.0. Keep its scores distinct from film/episode results and record dataset revisions.
