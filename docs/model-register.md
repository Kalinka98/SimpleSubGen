# Model and runtime register

Application licensing does not relicense model weights. Initial use is personal/noncommercial.
Check exact checkpoint terms before downloading or redistributing assets; retain required notices.
Model weights are downloaded separately, never bundled automatically into the application image.
Only V1 assets were used in Phase 0. Initial Phase 1 feasibility has now exercised every implemented
candidate on the bounded Italian inputs. Reference-backed accuracy and production model selection
remain open. The working V1 dependencies and original benchmark artifacts are preserved.

| Candidate | Licence / restrictions | Experiment and compatibility |
| --- | --- | --- |
| [Systran/faster-whisper-large-v3](https://huggingface.co/Systran/faster-whisper-large-v3) | Converted checkpoint lists MIT | V1 Whisper baseline, unchanged FP16/beam/VAD settings and stable-ts timing. Record the conversion and immutable revision. |
| [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M) | CC BY-NC 4.0; card describes research/sentence translation and production/length limitations | V1 translation baseline. Do not assume larger blocks provide reliable context handling. |
| [Parakeet TDT 0.6B V3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | CC BY 4.0, attribution required | Italian feasibility completed: native word/segment times, confidence unavailable in the measured default decoder. Supported European languages include English/German/Bulgarian/Italian, not Japanese. NeMo stays isolated. |
| [Qwen3-ASR 1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Apache 2.0 | Italian feasibility completed with untimed text/chunk coverage. English/German/Italian supported; Bulgarian absent from its documented list. No acoustic timing is invented. |
| [TranslateGemma 4B](https://huggingface.co/google/translategemma-4b-it), [12B](https://huggingface.co/google/translategemma-12b-it) | Gemma terms, gated acceptance; preserve notices and usage restrictions | 4B feasibility completed. Retain CUDA BF16: the recorded FP16 run produced twelve empty cap-hit outputs. Native specialized template, bounded 2K input; arbitrary system/JSON context unsupported by this adapter. 12B remains an unrun hypothesis. |
| [EuroLLM-9B-Instruct](https://huggingface.co/utter-project/EuroLLM-9B-Instruct) | Apache 2.0; account-gated access was required during preparation | NF4 sentence and revised contextual runs completed. The first context prompt copied input JSON and failed mapping validation. Context did not consistently improve meaning; reviewer usefulness remains untested. Includes Bulgarian/Italian/English/German. |
| [EuroLLM-22B-Instruct-2512](https://huggingface.co/utter-project/EuroLLM-22B-Instruct-2512) | Apache 2.0 on the inspected card; verify selected revision | Optional higher-capacity feasibility experiment, without an assumed shared-memory fit. |
| [SeamlessM4T V2](https://huggingface.co/facebook/seamless-m4t-v2-large) | CC BY-NC 4.0 | Speech-to-English/Bulgarian candidate alongside source transcription. |
| [Omni 3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B), [7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B) | 3B: Qwen Research; 7B: Apache 2.0. Do not substitute one licence for another | Deferred from initial V2. 7B NF4 loading crossed the GPU reserve; 3B ran audio/AV/verification, but AV repeated to its cap and verification was generic feedback. Preserve checkpoints and adapters; no further optimization this iteration. |
| [Qwen3-ForcedAligner](https://huggingface.co/Qwen/Qwen3-ForcedAligner-0.6B) | Apache 2.0 | Bounded source alignment; documented languages exclude Bulgarian. |
| [WhisperX](https://github.com/m-bain/whisperX), [stable-ts](https://github.com/jianfch/stable-ts) | Audit code and each auxiliary checkpoint separately at integration | Language-specific alignment resources are additional dependencies; do not infer Bulgarian support from Whisper's list. |
| [Demucs](https://github.com/facebookresearch/demucs), [AV-HuBERT](https://github.com/facebookresearch/av_hubert) | Verify checkpoint terms separately; original repositories are archived | Enhancement/lip-reading research only. Preserve original audio and verify language, dependencies and speech retention. |

The [Qwen-ASR dependency declaration](https://github.com/QwenLM/Qwen3-ASR/blob/main/pyproject.toml)
currently pins Transformers 4.57.6, conflicting with this application's requirement of at least
5.14.1. Keep isolated, pinned experimental environments instead of altering the V1 environment.
Verify the declaration again for the exact revision used.

Omni's [published memory tables](https://github.com/QwenLM/Qwen2.5-Omni) describe other runtime and
quantization configurations. They do not predict safe fit for this NF4 path on the shared GPU.
The actual 7B attempt fell below 2,048 MiB free whole-device memory during loading; the guard stopped
it. Actual 3B peaks were 5,904 MiB application GPU for audio and 7,380 MiB for AV/verification.
Those peaks establish these runs' resource use, not output quality or universal fit.

Record requested model, explicit variant, immutable revision where exposed, runtime/dependency
versions, observed dtype/quantization settings, audio variant and input hashes. Old manifests'
precision labels are requested/recorded adapter settings, not retroactive native observations.
Baseline V1 exposes only segment text/times and does not return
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

Phase 1 used original Qwen2.5-Omni-7B and 3B weights with experimental bitsandbytes NF4, rather than the
AWQ/GPTQ configuration behind the published memory tables. Visual/audio encoders are excluded
from quantization and audio output is disabled at load time. The measured results above and the
[Phase 1 report](phase1-report.md) supersede the earlier preparation-only status.
See the [native Omni API](https://huggingface.co/docs/transformers/v4.52.3/model_doc/qwen2_5_omni)
and [quantization documentation](https://huggingface.co/docs/transformers/v4.52.3/quantization/bitsandbytes).
Bulgarian support is undocumented in the inspected Omni 2.5 card/paper; Bulgarian quality remains
unverified. Do not substitute Qwen3-Omni's language list for Qwen2.5-Omni's evidence.
TranslateGemma follows its 2K native template without arbitrary system/structured-context prompts.
NLLB/Gemma context-only strategy is explicitly unsupported; joined blocks translate all their text.

Candidate image recipes pin direct dependencies and save complete resolved dependency state
after build; they are not completed transitive lockfiles. Qwen ASR has no native acoustic timing
or confidence without a separate aligner; Parakeet evidence is retained only when its native decoder
returns it. Decoded chunk coverage does not become acoustic timestamps.

The local assembled NLLB directory combines tokenizer/config `f8d333a098d19b4fd9a8b18f94170487ad3f821d`
with SafeTensors weights `a3e77be725cf30383f1faeb8d2f0b0ea98ac554e`. Offline execution works;
numerical equivalence to a single upstream checkpoint is unverified. Record file hashes and this
mixed provenance separately. Explicit SafeTensors loading is already restored in V1.

## Prepared local identities and next evidence

| Candidate | Recorded immutable revision | Current experimental decision |
| --- | --- | --- |
| TranslateGemma 4B | `10042cb0e6e7fdce748996a71dc3dc432a4e0c89` | Feasible with BF16; evaluate English/Bulgarian meaning against reviewed references. |
| EuroLLM 9B | `f7ae2bc3bcbb538c0b93fa6cfbf388d9898b1ace` | Feasible NF4 alternative; compare identical sources and plain-text context in a future experiment. |
| Parakeet V3 | `541d1f99c6b0c3cd0b11a95167540bb8edefd82b` | Feasible fast ASR candidate; test channel/chunk effects and supported languages. |
| Qwen3-ASR 1.7B | `7278e1e70fe206f11671096ffdd38061171dd6e5` | Feasible on documented languages; untimed overlap cannot be acoustically deduplicated. |
| Omni 3B | `f75b40e3da2003cdd6e1829b1f420ca70797c34e` | Deferred. Separate original and fixed auxiliary-asset directories are preserved. |
| Omni 7B | `ae9e1690543ffd5c0221dc27f79834d0294cba00` | Deferred after guarded loading failure. |

Prepared records retain each file's hash; per-run manifests fingerprint the actual mounted files.
New asset preparation accepts explicit Omni `--variant 3b` or `--variant 7b` and fetches required
`spk_dict.pt` separately from excluded weight formats. Existing cache records are not rewritten.
Writable HF/Hub/Xet caches are separate from read-only inference checkpoints.

Whisper's qualitative Italian advantage and the owner's translation impressions are not measured
accuracy rankings. There is no independent Italian reference. All dedicated ASR candidates and
translation candidates need the [local reference dataset](reference-dataset.md) before selection.
Embedded subtitle references begin unverified; lexical similarity, valid mappings and model
verification opinions cannot establish meaning preservation. Higher-capacity candidates, aligners,
Demucs and full independent-ASR reconciliation remain unrun research options.
