# Phase 1 implementation and feasibility review — 28 November 2026

Follow-up: the [Groundhog Day 02 overlap replay report](overlap-reconciliation.md) records the
subsequently completed English control/preprocessing experiments and the targeted reconciliation
iteration. The results below remain the earlier feasibility snapshot; its artifacts and scores
are preserved.

The later [expanded ASR preparation](expanded-asr-evaluation.md) supplies twelve development
scenes, reserves independent holdout titles and adds explicit reference review and batch workflows.
Its stopping point is review before the GPU matrix; it adds no cross-title accuracy conclusion.

Initial model feasibility is complete on the available Italian samples. Accuracy validation and final
model selection remain open. Whisper, Parakeet, Qwen ASR, TranslateGemma, EuroLLM and Omni now have
actual local inference results; earlier checkpoint-access and preparation blockers are historical.
Omni is deferred from the initial V2 pipeline after the measured failures below.

This iteration repairs benchmark infrastructure, adds isolated audio/chunking capabilities and
prepares a local English/Bulgarian reference dataset workflow. Its next review gate is the discovery
candidate report: select exact scenes before extracting real dataset samples or choosing models.
No new accuracy conclusion follows from passing tests, valid JSON or successful model execution.

## Scope, preservation and operational controls

The reviewed local artifact set contains **25 run manifests**: six Phase 0 runs, seven initial NLLB
experiments, five subsequent translation experiments, two alternative ASR experiments and five Omni
attempts. Tables below retain failed attempts and distinguish stage time from complete wall time.
All original artifacts remain in `data/benchmarks/`, outside Git.

Both original baselines were rechecked during this iteration: all **22** recorded metadata, log and
subtitle hashes match `phase1/baseline-integrity.json`; both audio SHA-256 hashes match their original
manifests. The 60-second clip hash is
`2e2080a0a84da20ab4aeb170cd82335ee4adb4ff585729f1762ba6e78f4e794a`; the full episode hash is
`bce8dcdd9518f091adae7de621d1a58676ae7f0d74b74d8df39918ab89c42f7d`.
The complete episode WAV is reused in place; experiments do not require another complete copy.

Production startup, scanner, scheduler, database, worker and model behavior are outside this change.
No original media or existing subtitle is modified or replaced. Benchmark outputs and temporary
files stay in application storage. No combined V2 episode, library processing, commit, push or
migration is performed.

The shared host is an RTX 3060 with 12 GiB VRAM, Ryzen 5 5600 and 32 GB RAM. Experimental defaults
retain **2,048 MiB free device memory** and **8 GiB available host RAM** reserves. Run heavyweight
models sequentially in isolated environments. The documented container cap remains 16 GiB without
extra swap and four CPUs. Process-tree RSS is a sampled sum that can double-count shared pages;
application GPU memory is separate from whole-device usage by other services. Missing telemetry
is null with a reason. A guard stop is a failed experiment, never evidence that inference succeeded.

The inventory contains 3,784 media files and 10,613,680.950723 seconds of known duration
(approximately 2,948 hours), with two unknown durations and one probe failure. The flexible
60-day objective retains a minimum 2.56x real-time engineering target, preferably 3x with operating
margin. Quality remains primary; one adaptive production pipeline is the eventual goal.

## V1 baseline and preserved NLLB evidence

| Original run | Input | Wall seconds | Relevant stages | Sampled application GPU MiB |
| --- | --- | ---: | --- | ---: |
| `20261127T160358-6ae632aa56a9` | Italian episode, source 180–240 seconds | 50.684 | Whisper 6.167 s; English MT 3.647 s; Bulgarian MT 3.183 s | 4,154 |
| `20261127T161316-2bcc31f6b2aa` | Complete 5,379.504-second Italian episode | 1,044.299 | Whisper 591.539 s; English MT 196.175 s; Bulgarian MT 214.363 s | 5,372 |

The complete episode achieved **5.15x real time**, with sampled process-tree RSS of
6,215,561,216 bytes. A projection from this one episode is conditional on representativeness;
it does not establish library throughput. Observed defects include fragmented sentences,
context-free per-segment translations, institutional text replacing names, NLLB repetition,
missing dialogue, excessive reading speeds and invalid cue durations. Italian corrections remain
hypotheses without an independent reference.

The seven original NLLB experiments use frozen ASR text. Their translation-only wall times include
loading and hashing and cannot be compared directly with full media-to-subtitle processing.

| Run under `phase1/runs/` | Input / strategy / route | Wall seconds | Application GPU MiB |
| --- | --- | ---: | ---: |
| `20261127T171804-49d8f2c8f460` | 60s clip; sentences, direct | 23.178 | 1,358 |
| `20261127T171910-4a79497e17ae` | Same clip; segments, direct | 25.955 | 1,348 |
| `20261127T171937-59dee1642a06` | Same clip; blocks, direct | 21.713 | 1,356 |
| `20261127T172000-7585cca05ac9` | Same clip; sentences, English pivot | 23.509 | 1,358 |
| `20261127T172153-c9036278406c` | Six frozen episode regression cues; segments, limit 512 | 49.727 | 1,372 |
| `20261127T172244-bacf44657cbe` | Same regression cues; segments, limit 64 | 24.235 | 1,350 |
| `20261127T173049-ba97dcaf81a5` | Final offline/provenance check; clip sentences, direct | 26.007 | 1,358 |

The segment experiment reproduces all 31 existing English and 31 Bulgarian texts exactly. The same
clip becomes six sentence units or two blocks using punctuation/pause heuristics. Joining can
retain Antonio in a longer phrase, while other blocks contract or omit dialogue. Pivoting also
changes or loses names. These examples establish neither a best grouping nor a best route.

The replayed English “Aspettare, aspettare.” produced 255 repetitions, 1,529 characters and exactly
512 decoder sequence tokens. Five Bulgarian cases similarly produced 1,020-character loops at 512
tokens. The saved replay reports no ending tokenizer EOS. At limit 64 the same defects repeat 31
times and reach 64 tokens: English 185 characters and Bulgarian 124. The token counts establish cap
hits for these replays; they do not establish why the model entered a loop. A shorter cap did not
repair meaning. Native token IDs from the original V1 run were unavailable.

Earlier Phase 0 repair attempts remain preserved: `20261127T133202-47edb0b8be5d` failed on an offline
asset DNS request; `20261127T133748-d204d235975a` and `20261127T134509-eb07cbd22bb0` failed on missing
local NLLB weights. `20261127T155953-6d94598454bf` then completed independent translation in 27.953 s.
These are setup evidence, separate from the two captured original baselines.

## Actual translation candidate experiments

These five runs are under `phase1/translate/runs/`. Each translates the same six frozen Italian
sentence units into English and Bulgarian, twelve outputs per run. Translation-stage time is the
sum of English and Bulgarian timers, including intermediate artifact serialization.

| Run | Backend / condition | Process result | Wall seconds | MT seconds | Application GPU MiB |
| --- | --- | --- | ---: | ---: | ---: |
| `20261128T055427-b6d8e3e490c1` | TranslateGemma 4B, recorded FP16 | Complete process; all twelve decoded outputs empty | 297.669 | 273.375 | 8,574 |
| `20261128T060741-6808d7cd5752` | TranslateGemma 4B, recorded BF16 | Complete; nonempty translations | 40.310 | 23.721 | 8,466 |
| `20261128T061542-4ad387d88a71` | EuroLLM 9B NF4, sentences | Complete | 79.242 | 36.386 | 6,386 |
| `20261128T061722-23f434eb6088` | EuroLLM 9B NF4, initial context JSON | Failed; twelve invalid mappings retained | 194.655 | 152.145 | 6,416 |
| `20261128T062702-8a8706698946` | EuroLLM 9B NF4, revised labeled context | Complete; strict mappings valid | 142.422 | 98.220 | 6,514 |

All twelve FP16 Gemma outputs contain 512 generated tokens yet decode to empty strings. The old
run status says complete because execution completed; those translations are unusable. Switching
to BF16 resolved this observed failure. **Retain BF16** for this CUDA experiment. The successful
run's sampled application GPU peak is 8.27 GiB. Its process-tree RSS peak was 5.25 GiB, compared
with 15.95 GiB for the FP16 attempt. These are different measured runs, not an isolated proof of
all precision effects.

The owner's qualitative review preferred Gemma's English output to NLLB on this scene. Bulgarian
still contains grammatical, terminology and semantic-reversal problems. No verified Italian source
or target reference supports an accuracy score or final model ranking. The older `precision` field
records the adapter setting; it is not a retrospective native dtype observation. Older EOS checks
used tokenizer EOS only and can miss model-specific end-of-turn identifiers. Future runs now record
the applicable configured EOS and actual loaded dtype separately.

The initial EuroLLM context run copied the input object, including `current_dialogue`, instead of
returning the required translation object. All twelve strict mappings failed; raw responses remain
saved. The successful manual prompt now labels previous/current/following dialogue separately and
provides a separate output example. Preserve that prompt. Valid structure did not consistently
improve meaning over direct sentence translation, and generated IDs/JSON consumed tokens and time.
EuroLLM remains a feasible alternative, particularly for Bulgarian; its role as a reviewer is untested.
Its sampled RSS sums were 17.48/17.70/16.56 GiB across these three runs, while host-available RAM
remained above 17.6 GiB. RSS sums and cgroup accounting measure different things.

## Actual dedicated ASR experiments

All three ASR candidates consumed the same original 60-second Italian WAV, source timeline
180–240 seconds. The new alternatives are under `phase1/asr/runs/`; Whisper's stage comes from
the unchanged V1 clip run above. Wall times include different setup paths and are not ASR accuracy.

| Candidate / run | Transcription seconds | Complete wall seconds | Application GPU MiB | Native evidence |
| --- | ---: | ---: | ---: | --- |
| Whisper Large V3 / original clip | 6.167 | 50.684 including MT | 4,154 across V1 stages | V1 segment text/times; native words/confidence unavailable through the adapter |
| Parakeet TDT V3 / `20261128T063945-d39ded302aa1` | 3.655 | 35.715 | 2,996 | Native word and segment timestamps, raw decoder scores; confidence null |
| Qwen3-ASR / `20261128T070143-1432ad6a4182` | 12.708 | 30.341 | 4,692 | Untimed text and decoded chunk coverage; no acoustic alignment/confidence |

Parakeet and Qwen both used 16 kHz mono 30-second chunks. Their saved chunk SHA-256 pairs match:
`18921de309acceb0a2e35a7764c486dfc46bf34fe7198430eeb5460b4c19a331` and
`e23e5fefe3b23b73d82df7dc774f455e629e5515d0ddf4d7b00ade8d8d4e0e9d`.
Both show errors at the boundary around the suspected word `provvedere`: Parakeet yields a
“provare. Vedere” split; Qwen repeats “provvedere. vedere”. Native zero-duration words and other
raw decoder evidence are retained rather than silently corrected.

Whisper appeared linguistically stronger on this scene in qualitative review. All models disagree
on names and phrases and may share errors. With no independent Italian reference, **WER and CER
remain unavailable**, and no definitive accuracy ordering follows. Parakeet declares 25 European
languages including English, German, Bulgarian and Italian; the Qwen checkpoint documents English,
German and Italian but not Bulgarian. Forced Qwen language is input configuration, not independent
language-detection evidence. Decoder scores are not calibrated probabilities.

## Actual Omni attempts and deferral

All attempts are under `phase1/av/runs/`. Successful comparisons use the identical 15-second source
interval 205–220 seconds and audio stream 1. The audio-only and audiovisual conditions preserve
that selected audio; bounded video has no substitute audio track.

| Run | Checkpoint / condition | Result | Wall seconds | Inference seconds | Application GPU MiB |
| --- | --- | --- | ---: | ---: | ---: |
| `20261128T134622-ea2c9a1a3a3e` | 7B NF4, audio | Failed during loading: reserve crossed | 62.418 | Unavailable | 8,892 |
| `20261128T135617-11a958efe78f` | 3B NF4, audio | Failed: missing `spk_dict.pt` | 42.367 | Unavailable | 5,268 |
| `20261128T135902-203d01d6048b` | 3B NF4, audio | Process complete; partially intelligible hypothesis | 64.748 | 19.524 | 5,904 |
| `20261128T140025-c17bcab8af22` | 3B NF4, audiovisual | Process complete; repeated `piace`, 512-token cap | 92.397 | 51.754 | 7,380 |
| `20261128T140541-ce9d8ef6d570` | 3B NF4, verification | Process complete; generic English feedback | 53.557 | 19.247 | 7,380 |

The 7B failure reached 1,973 MiB free whole-device memory, below the retained 2,048 MiB reserve.
Its sampled application GPU peak is not the complete device allocation, and the failed load does
not provide an inference runtime or fit result. The first 3B attempt exposed an offline asset bug;
the corrected cache adds the missing auxiliary file and remains separate from the failed cache.

The audio-only result is partly intelligible and does not establish improvement over Whisper.
Audiovisual recognition repeats `piace` until its output cap. Verification returned “The candidate's
response is not clear and lacks context” followed by a generic clarification request, without useful
audio-grounded corrections. No native acoustic timing, confidence or stop reason was exposed by
these saved runs. Verification output is model opinion, not independent evidence.

**Defer Omni from the initial V2 pipeline.** Preserve both variants, adapters and all failed/raw
results for later research. This iteration does not optimize or rerun multimodal inference. The 3B
checkpoint has Qwen Research terms; the 7B checkpoint lists Apache 2.0. They are distinct assets
and licence scopes, as recorded in the [model register](model-register.md).

## Revisions, environments and infrastructure repairs

The prepared identities and per-run manifests record file SHA-256 values. Successfully prepared
local checkpoints identify these immutable revisions:

| Checkpoint | Revision |
| --- | --- |
| TranslateGemma 4B | `10042cb0e6e7fdce748996a71dc3dc432a4e0c89` |
| EuroLLM 9B Instruct | `f7ae2bc3bcbb538c0b93fa6cfbf388d9898b1ace` |
| Parakeet TDT V3 | `541d1f99c6b0c3cd0b11a95167540bb8edefd82b` |
| Qwen3-ASR 1.7B | `7278e1e70fe206f11671096ffdd38061171dd6e5` |
| Omni 3B, original and fixed auxiliary asset directories | `f75b40e3da2003cdd6e1829b1f420ca70797c34e` |
| Omni 7B | `ae9e1690543ffd5c0221dc27f79834d0294cba00` |

The local NLLB directory remains an assembled snapshot: tokenizer/config
`f8d333a098d19b4fd9a8b18f94170487ad3f821d`, SafeTensors weights
`a3e77be725cf30383f1faeb8d2f0b0ea98ac554e`. Offline behavior works; numerical equivalence to one
upstream checkpoint remains unverified. V1 baseline runtime identity and conversion revisions are
retained as originally exposed; no missing revision is invented.

Each alternative has a separate Docker image. Built environments saved `pip freeze`, `pip inspect`
and `pip check` evidence under `phase1/preparation/`. Recipes pin direct dependencies, not complete
transitive locks. Preserve actual image identities and resolved records for reproduction. The
working V1 stack is Python 3.12.3, Torch 2.6.0+cu124 and cuDNN 9.1. Host Python and host GPU probing
are separate from the successful container runtime.

Historical runtime repairs remain separate from algorithm changes: NeMo 2.4 uses Transformers
4.51.3 with PEFT 0.15.2; PyArrow 20 avoids a NumPy compatibility failure; executable `/tmp` is needed
for Triton helpers; Omni uses a working PyAV 18 wheel. Initial gated Gemma preparation and other
failed setup logs remain preserved even though subsequent authorized preparation succeeded.

The focused repairs in this iteration are:

- `assets.py` supports explicit Omni `3b`/`7b` variants, resolves immutable commits and explicitly
  fetches required `spk_dict.pt` despite generic `.pt` exclusions. Existing destinations are refused;
  partial failed downloads remain available. Prepared files, variant and download policy are hashed
  and recorded without changing old cache records.
- Candidate images default HF, Hub and Xet caches to writable `/tmp` directories. The
  [environment guide](../benchmarks/environments/README.md) supplies explicit non-root cache options
  for existing images and a preparation command with no media/transcript mount. Models stay read-only
  during inference.
- Translation and Omni adapters expose loaded model dtype, parameter storage dtype counts and native
  quantization compute settings when available. Generated outputs record applicable EOS identifiers,
  final token, configured cap observations and available termination evidence. Native stop reasons
  remain null when the API does not expose them. Recorded/requested precision and actual observations
  are separate; old manifests are never retroactively rewritten.
- Benchmark assessment separates process completion, valid output structure and heuristic usability.
  Empty text, cap hits, repetition and unhelpful verification responses remain saved for review.
  Screening is not semantic accuracy, and usable-looking output is not verified dialogue.

## Audio, references and the next review gate

The isolated audio tools add explicit original-audio control, channel selection/downmix,
optional lightweight enhancement, silence-aware chunk proposals, five-second overlap and conservative
within-model deduplication using native timestamps where exposed. Preparation commands and provenance
are recorded. Signal activity/silence are heuristics, not proof of speech; possible speech loss must
be reviewed against the untouched control. Untimed hypotheses retain overlapping alternatives and
uncertainty rather than receiving fabricated word times. Full independent multi-ASR reconciliation
is a later experiment.

The local dataset workflow reuses inventory metadata and falls back to FFprobe where needed. It
ranks English-audio files containing English and Bulgarian embedded references, retaining exact
stream identities, subtitle roles, dispositions and codecs. Text references are preferred;
image tracks are reported separately without OCR. Known AI-generated references are excluded.
See [reference dataset discovery and preparation](reference-dataset.md) for the candidate report,
explicit selection contract, offline mounts and commands.

The actual [local discovery report](../data/benchmarks/datasets/discovery/candidates-20261128.md)
contains **113 text-pair candidates across 76 whole-title groups** (72 movies and 41 episodes),
plus **25 image pairs**. It considered 3,784 files, reused 3,755 inventory entries and re-probed
29 incomplete entries. One existing corrupt Black Mirror special remains a recorded probe failure.
Known generated external subtitle filenames were ignored; no embedded track was positively tagged
as AI generated in this snapshot. Unknown provenance remains unverified. No real samples were
extracted, and all title splits remain unassigned pending selection.

The immediate target is **twelve 60–120-second scenes from at least four independent titles**,
covering clear/noisy/overlapping/quiet speech, accents and terminology. Reserve different titles
for holdout evaluation before model selection. Embedded subtitles begin as unverified references;
human-reviewed subtitle references and manually verified verbatim transcriptions are distinct
quality levels. Original payloads/timestamps and new normalized/corrected versions remain separate.
English/Bulgarian temporal coverage supports many-to-many cue groups rather than forced one-to-one
translation pairs.

ASR-only and end-to-end inference mount audio without evaluation references. Translation-only
inference can receive a verified English source artifact and never the Bulgarian reference. WER/CER
against unverified subtitle text are explicitly approximate; verified verbatim speech supports the
stronger ASR claim. Lexical translation metrics, synchronization, readability, coverage and repetition
provide separate diagnostics, not definitive semantic accuracy. Local semantic metrics remain
separately prepared evaluator assets and must not enter the inference contract.

**Stop after discovery for sample selection and review.** No library-wide extraction or real selected
sample experiment is automatic. The existing initial multilingual objective remains: three scenes
in each of English, German, Bulgarian and Italian where reliable references are available, followed
by roughly forty scenes and independent held-out titles. The English/Bulgarian local dataset is the
next practical source of reference-backed evidence, not a replacement for later language coverage.

Future reconciliation interfaces must preserve alternative time/text hypotheses, disputes and native
evidence; majority agreement is not truth. Future translation experiments will compare direct and
English-pivot Bulgarian using identical frozen or explicitly corrected sources, separate dialogue
reconstruction from cue formatting, and test plain-text EuroLLM context output with Python-managed
IDs. Names, titles, speaker relationships, negation and completeness require independent checks.
Selective verification/retries remain hypotheses rather than assigned production roles.

Preserve the Italian regression cases: Antonio/Commission substitution, NLLB loops, invented `Sire`
dialogue, `provvedere` at the chunk boundary, competing `Conte Ristori` hypotheses, `alto` versus
`altro tradimento`, and king–subject reversals in translation. No suspected correction is promoted
to ground truth without independent review.

## Changed files and validation evidence

New modules are `audio.py`, `dataset.py`, `dataset_cli.py`, `model_telemetry.py`, `output_quality.py`
and `reference_evaluation.py`. Existing benchmark CLI, experimental ASR/MT/AV adapters, model asset
preparation, runner, comparison and evaluators are updated. V1 inference algorithms are unchanged.
New evaluation-only Docker/requirements files and four focused test modules accompany the changes;
the existing ASR test module also gains a wrapper dtype regression. Documentation updates cover this
report, `PLAN.md`, README, model register, environment/experiment guides and `reference-dataset.md`.
The user's successful BF16 and labeled-context prompt edits are retained.

The ordinary suite passes **178 tests on Python 3.12.16 and 178 on host Python 3.14**. These include
the existing V1 parity checks and new synthetic FFmpeg cases for multistream references, nonzero
container timestamps, center/channel extraction, overlap, signal loss, cleanup and reference
separation. Dataset tests cover human review, English-only export, evaluation identity and whole-title
split rejection before extraction. The GPU suite was checked separately: **one opt-in test skipped**;
no new GPU model measurement is claimed.

The isolated SacreBLEU 2.5.1 environment passes **nine evaluation tests**, including actual exact-match
BLEU/chrF++ and native signatures; `uv pip check` passes. Its resolved seven-package environment is
saved under local benchmark storage. Without this optional dependency the ordinary suite checks
explicit null metric behavior. Candidate model environments were not rebuilt this iteration.

Ruff passes all new/modified experimental modules and new tests, and the full benchmark package
passes the focused E4/E7/E9/F checks. Full-package default lint still reports twelve existing Phase 0
findings in `artifacts.py`, `baseline.py`, `inspection.py` and `runner.py`; these unrelated style/type
findings were left unchanged. `git diff --check` passes. The actual per-run consolidation is saved in
`data/benchmarks/phase1/consolidation-20261128.json`, without rewriting historical manifests.

All candidate measurements in this report come from existing saved experiments. This iteration's
infrastructure and synthetic tests do not claim a new GPU model run, a preprocessing quality gain,
a verified reference dataset or a combined V2 episode. Review the candidate discovery report next;
model selection remains blocked on suitable independently reviewed samples.
