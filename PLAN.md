# SimpleSubGen 2.0 implementation plan

## Goal and constraints

Establish the quality ceiling before adaptive execution. Run every relevant, language-compatible
candidate on identical samples; measure individual and combined results before deciding which
stages production can skip. The approximately 60-day processing objective is flexible.

Keep inference local and offline after asset preparation. Preserve original media and existing
subtitles. Model licences remain separate from the MIT application; initial use is personal and
noncommercial. Keep `TARGET_LANGUAGES=en,bg` and the existing audio-language preference setting.

Phase 0 is complete and reviewed, including offline GPU inference and the complete Italian episode.
Phase 1 isolated experiments are authorized. Stop for review before constructing a combined V2
episode or integrating models into production. Never commit, push, publish experimental subtitles
beside media, or start library migration automatically.

## Implementation order

| Phase | Deliverable and acceptance |
| --- | --- |
| 0 — Minimal baseline | Diagnostics, actual inventory, unchanged V1 execution, independent transcript/translation artifacts, quality/resource reports and tests. Report unavailable measurements honestly; stop for review. |
| 1 — Early feasibility | Sequential ASR, translation and audiovisual comparisons on identical samples; record quality evidence, unsupported languages, failures, runtime and memory. |
| 2 — First experimental episode | Combine the strongest feasible candidates experimentally; generate Italian transcript and English/Bulgarian subtitles, compared with V1 on the same episode. |
| 3 — Audio preprocessing | Compare original, layout-aware downmix, center channel and enhancement candidates; measure speech preservation and timestamp mapping. |
| 4 — Reconciliation and verification | Compare candidate combinations, retain disputes and provenance; measure quality cost before introducing selective model execution. |
| 5 — Context-aware translation | Evaluate conversation blocks, terminology and preceding dialogue with validated source mapping. |
| 6 — Alignment and formatting | Compare language-compatible source alignment, translated cue mapping, timing and readability. |
| 7 — Production orchestration | Introduce migrations, durable checkpoints, model lifecycle, independent retries, per-language completion and resource admission; test recovery and idempotency. |
| 8 — Full-series evaluation | Expand to approximately 40 scenes and a held-out set before final model selection; complete a series pilot and unattended recovery tests. |
| 9 — Controlled migration | Separate approval; staged library batches, atomic `Movie.ai.v2.en.srt`/`Movie.ai.v2.bg.srt` publication, monitoring and stop/rollback procedures. |

## Minimal Phase 0

Use the independent `python -m benchmarks` CLI: `doctor`, `inventory`, `run`, `transcribe`,
`translate`, `evaluate`, `compare`. Diagnostic and report commands must not import inference
frameworks. Run exactly one explicit input/sample per inference command.

The baseline adapter calls existing V1 components in worker order. Preserve audio selection,
metadata handling, Whisper settings, reading-duration adjustment, NLLB settings and SRT bytes.
Change only benchmark destinations, clip preparation, evidence recording and temporary ownership.
Do not invoke the production scanner, scheduler, queue or database. Defer existing algorithmic
correctness fixes until the baseline is captured.

Use lightweight versioned JSON files, unique run directories and atomic metadata finalization.
No benchmark database, migrations, generalized execution framework or comprehensive checkpoint
system is needed. Save source transcription and translations independently, including provenance.
V1 does not expose word/confidence/speaker evidence; record it as unavailable.

Measure observable stage/loading/total time, process-tree RAM, GPU/process telemetry and disk use.
Use null values with reasons for unavailable measurements. Keep failed runs. Resource controls
remain independent of quality; provisional production ceilings are not experimental exclusions.
Run one heavyweight model at a time and protect co-tenant services and host memory.

Later production defaults remain provisional: four logical CPUs, 12 GiB application RAM,
8 GiB host-available RAM reserve, at least 2 GiB free VRAM, 50 GiB scratch and a 10 GiB disk
floor. Measure candidate requirements before choosing production admission limits.

Keep evaluation references outside inference manifests and mounts. Explicit manually corrected
transcripts may enter translation experiments, but not ASR. Do not infer ground truth from
generated subtitles. All artifacts stay in application storage; original media is read-only.

## Dataset and experiments

Start with three English, three German, three Bulgarian and three Italian scenes, plus one full
Italian episode. Include clear and difficult speech. Record exact release, stream and time ranges.
The owner verifies English, German and Bulgarian; Italian without reliable references is
qualitative evidence only. Expand the dataset before final selection.

After Phase 0 review, compare Whisper Large V3, Parakeet TDT V3 and Qwen3-ASR on supported samples.
Compare NLLB, TranslateGemma 4B and quantized EuroLLM-9B on identical frozen ASR transcripts and
manually corrected transcripts separately. Evaluate direct Bulgarian translation versus English
pivoting, and feasible higher-capacity alternatives. Test audio-only recognition, direct audiovisual
recognition and audiovisual candidate verification early, in isolated environments as needed.

## Verification and review gate

Tests cover actual V1 worker/adapter order and writer-byte parity, FFmpeg stream selection and clip
offsets, inventory failures, reusable artifacts, known metrics, subtitle diagnostics, incompatible
comparisons, reference separation, failed extraction cleanup and unavailable telemetry. GPU tests
are explicitly enabled separately. Publish preparation instructions before expensive runs.

At the review gate, report changed files, decisions, actual tests, environment limitations, local
commands, reference preparation, next experiments and blockers. Infrastructure readiness does not
imply successful GPU inference or measured quality improvements.

See [preparation instructions](docs/benchmarking.md) and the [model register](docs/model-register.md).

## Authorized Phase 1

Prioritize NLLB sentence/block experiments, then TranslateGemma 4B, NF4 EuroLLM-9B,
Parakeet TDT V3, Qwen3-ASR 1.7B and bounded Omni audio/audiovisual/verification feasibility.
Compare every compatible candidate on identical frozen inputs; keep corrected translation inputs
separate. Compare direct Bulgarian with English pivoting. No confidence routing, candidate
reconciliation, production profiles or model promotion is authorized by these experiments.

The independent experimental CLI reuses Phase 0 artifacts read-only. It never duplicates the
complete episode WAV. Translation outputs retain stable source membership and raw failures;
source spans are not subtitle alignment. NLLB/Gemma use native translation formats; neighboring
instructions/structured mapping are an explicit EuroLLM experiment, with strict validation.
Quantization, chunking, decoding and grouping are recorded experiment variables.

Italian remains qualitative without independently verified references. Repetition, expansion,
length limits, script hints, names/negation hints and mapping diagnostics screen for review only.
Preserve bad outputs and record native stopping evidence before attributing the 255-repeat failures
to generation limits. Do not infer accuracy from model corrections or verification opinions.

Use separate candidate images, prepare assets with no media mounted, then disable networking for
inference. Preserve the working V1 dependency stack and mixed-snapshot NLLB provenance. Actual
candidate build/inference results and outstanding compatibility risks must be reported separately.

See [Phase 1 commands](docs/phase1-experiments.md) and [implementation report](docs/phase1-report.md).
