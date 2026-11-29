# Phase 3 translation benchmark preparation

This iteration prepares inputs and commands only. No translation model, Docker container or GPU
inference is launched. The five authorized development scenes are Groundhog Day 02, Severance 01
and 02, The Hateful Eight 03 and World War Z 03. Their English sources come from the explicitly
frozen [Phase 2.1 inventory](../data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/translation-preparation.json).
The original inventory, selection, English and Bulgarian references remain unchanged. Holdout
titles are outside this workflow.

Prepared outputs: [immutable plan](../data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/report.json),
[future commands](../data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/future-commands.txt)
and [artifact manifest](../data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/manifest.json).
All twenty unit exports pass the inference-only validator. Their five source transcripts preserve
every reviewed cue's text and timing. The manifest verifies twenty-eight prepared files.

| Scene | Source segments | Sentence units | Dialogue blocks | Context focus units |
| --- | ---: | ---: | ---: | ---: |
| Groundhog Day 02 | 31 | 44 | 1 | 44 |
| Severance 01 | 15 | 8 | 1 | 8 |
| Severance 02 | 16 | 17 | 1 | 17 |
| The Hateful Eight 03 | 40 | 39 | 1 | 39 |
| World War Z 03 | 32 | 31 | 1 | 31 |

Each scene currently fits one block's character bound. These reviewed subtitle sources have no
native word timing, so the 45-second acoustic duration bound is deliberately not inferred from
their display times; a block can span more than 45 seconds of source subtitle bounds. Sentence
counts can exceed cue counts because punctuation can split a source cue while retaining its
provenance and every character. None of these counts measures translation quality.

## Controlled design

| Condition | Model and working precision | Translation input |
| --- | --- | --- |
| `eurollm-segments` | EuroLLM 9B, NF4 double quantization | Original independent source segments |
| `eurollm-sentences` | EuroLLM 9B, NF4 double quantization | Deterministically reconstructed sentences |
| `eurollm-blocks` | EuroLLM 9B, NF4 double quantization | Bounded dialogue blocks |
| `eurollm-context` | EuroLLM 9B, NF4 double quantization | Current reconstructed sentence, separate neighboring English context |
| `nllb-sentences` | NLLB 600M, FP16 | The identical frozen sentence artifact |
| `translategemma-sentences` | TranslateGemma 4B, BF16 | The identical frozen sentence artifact |

Six conditions across five scenes propose thirty future runs. The four EuroLLM conditions examine
grouping and context at one model and precision. The three sentence conditions compare models
using the same bytes, including source ownership and bounds. EuroLLM is the anchor because its
instruction format supports all four strategies; this choice does not establish a quality winner.
The design does not claim grouping effects generalize to the two other models. Extend their
segment/block conditions only if the first comparisons justify the extra runs.

All routes are direct English to Bulgarian. An English pivot would reuse the existing source and
add no meaningful experimental route here. Decoding remains greedy with repetition penalty 1.0,
512 maximum new tokens for the causal models and NLLB's existing 512 total decoder-token limit.
There is no reference-derived glossary or protected-term prompt. Names, negation, repetitions,
relationships and terminology are judged against English during later review.

Reconstruction uses `max_chars=1200`, `max_seconds=45`, `gap_seconds=1.5` and one neighboring
sentence on each side where the character budget permits. The character budget applies to the
current unit and admitted context. A source subtitle display gap is not an acoustic pause.
Duration and pause evidence are used only where the representation contains mapped native words;
reviewed subtitle sources use deterministic punctuation, explicit turns and character bounds.
An indivisible oversized item remains intact and flagged. Each backend must check its actual
native token budget and fail rather than truncate. Any regrouping needs a new common export and
plan, retaining the original failed outputs.

## Python owns identity

The shared dialogue representation keeps recognition records, owned translation-unit character
spans and eventual subtitle cues distinct. Exact unit text is a slice of the unchanged canonical
English string. Context has separate unit identities and never contributes owned output text.
One source cue can contribute to several sentence units; disjoint character ownership, rather
than unique cue membership, prevents duplication. These bounds describe source evidence and do
not establish target subtitle alignment.

The existing Phase 1 adapters are reused. `--frozen-units` is an explicit opt-in input contract:
the worker verifies the payload hash, source transcript hash, reconstruction parameters, complete
character coverage, chronological context and neighboring source provenance before loading.
Generated commands also pass `--frozen-units-sha256` with the immutable plan's expected hash;
the CLI rejects changed exports before creating an inference run.
Historical commands without this option keep their existing unit builder.

EuroLLM's successful labeled PREVIOUS/CURRENT/FOLLOWING prompt is retained. The new
`--context-output plain` option asks only for the current translation; Python attaches the output
to its submitted unit. It removes generated JSON identifiers as an explicit experiment rather
than assuming a model must echo bookkeeping. The historical JSON prompt and strict parser remain
the defaults. A regression test verifies that the default prompt is byte-for-byte unchanged.
NLLB and TranslateGemma continue to reject neighboring-context instructions; block translation
remains feasible in their native formats but is outside the initial minimal matrix.

## Local model and runtime evidence

The [Phase 1 report](phase1-report.md) documents the working settings and failures. Preparation
reads saved small metadata and current file sizes; it does not open model weights, initialize a
tokenizer, query Docker or assert present GPU readiness. Historical file hashes and current
size/mtime observations have separate fields. The normal inference runner fingerprints all model
assets before loading. Commands pin saved immutable image IDs and use `--pull never`; missing
images fail without downloading.

| Model | Local cache | Recorded upstream revision | Saved image ID |
| --- | --- | --- | --- |
| NLLB 600M | `data/benchmarks/models/nllb-200-distilled-600M` | No single revision: assembled tokenizer/config and SafeTensors snapshots | `sha256:842c2a4ea134224e4daeb7478632a2ce1295d576c8b1d8eca97f56b8404f13ed` |
| TranslateGemma 4B | `data/benchmarks/models/translategemma-4b-authorized-v2` | `10042cb0e6e7fdce748996a71dc3dc432a4e0c89` | `sha256:42716c35ed61ed9a13ffbd3a0df93f80a4d64abfe0192b0e02ac0991997c8cdf` |
| EuroLLM 9B | `data/benchmarks/models/eurollm-9b` | `f7ae2bc3bcbb538c0b93fa6cfbf388d9898b1ace` | `sha256:e2b3107a9e8d81540ec2dcf63d12982cd1d249dfcfa243e26fd92902409096af` |

The older `translategemma-4b-authorized` directory is not the populated working cache. The working
BF16 run used model files matching the `-v2` preparation. Its sampled application GPU peak was
8,466 MiB and process-tree RSS 5.25 GiB. EuroLLM's sentence run sampled 6,386 MiB application GPU
memory. These are historical Italian-scene measurements, not predictions for the new English
scenes. RSS sums may count shared pages more than once and differ from cgroup accounting.
Gemma FP16 produced empty decoded outputs in Phase 1 and is deliberately excluded.

Saved dependency records are linked in each plan model entry. A host source SHA describes the
mounted benchmark code, not the image's baked implementation. Future manifests must record the
actual loaded dtype, quantization, native token counts, runtime packages, container limits and
measured process/device resource use. NLLB's assembled revision caveat remains explicit.

## Preparation and future commands

Run from the repository root in the existing Python 3.12 environment. This command is CPU-only:

```bash
.venv/bin/python -m benchmarks translation-prepare \
  --inventory data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/translation-preparation.json \
  --selection data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/selection.json \
  --output-root data/benchmarks/phase3-20261129
```

Preparation verifies the inventory and selection against their completed sibling registration
report, then verifies every selected English revision and audio identity. It produces a unique
`translation-preparation-<timestamp>-<id>/` directory containing:

- `report.json`: the proposed thirty jobs, exact source/unit identities, model evidence and guards.
- `inference-inputs/<sample>/transcript.json` and `units.<strategy>.json`: five source-only files
  per scene, with no Bulgarian content, reference file paths or correction exports.
- `future-commands.txt`: thirty individually usable shell commands, explicitly not executed.
- `evaluation-plan.json`: the evaluation-only design and human rubric.
- `manifest.json`: finalized output hashes and immutable input identities.

Each future command mounts only the selected English transcript, one frozen English unit artifact,
the benchmark package, one model directory and a separate writable execution output. It never
mounts the preparation parent, bilingual review directory, inventory, references, media or audio.
Only the two English files are bound at `/input`; models and source files are read-only. The plan
retains evaluation provenance outside these mounts. All outputs remain local and Git-ignored.

The commands preserve the established guards: one model process at a time; Docker `--network none`,
read-only root filesystem, executable 1 GiB `/tmp` tmpfs, 16 GiB memory with no swap growth, four
CPUs, 8 GiB available host RAM reserve, 10 GiB free disk reserve and 2,048 MiB whole-device VRAM
reserve. Whole-device reserves are distinct from sampled application GPU memory. Executable
tmpfs is required for bitsandbytes/Triton and is a documented runtime requirement. Explicit
`TARGET_LANGUAGES=en,bg` and `PREFERRED_AUDIO_LANGUAGE=en,fr,it,es,ja,de` preserve compatibility
with the pinned V1 image's configuration parser. HF offline flags supplement network isolation.

Do not execute the saved commands in Phase 3.0. After review, start with one explicitly selected
scene, inspect output completeness, token limits, loading and telemetry, then determine whether
to execute the rest sequentially. No prepared script automatically launches the matrix, and this
preparation does not claim a durable translation batch executor or resumable inference state.

## Evaluation and Bulgarian review

The local bilingual interface prepares independent Bulgarian corrections for the same five
scenes. Register a separate reviewed Bulgarian revision after the operator completes review.
The current embedded Bulgarian references remain unverified. Never promote their quality based
on English review, alignment, lexical similarity or model agreement. Retain Groundhog Day 02's
documented “ate fudge” versus “hate fudge” uncertainty in review and later judgments.

Later CPU evaluation will bind candidate output, frozen English source, configuration and exact
Bulgarian reference revision. Supplementary lexical metrics can use SacreBLEU chrF++
(`char_order=6`, `word_order=2`, `beta=2`, case preserved) and corpus BLEU (`tokenize=13a`, case
preserved, `effective_order=False`), recording the exact version and metric signature. They are
not computed during preparation. Scene-level concatenation avoids invented one-to-one cue
matching, but condensation, alternatives, omissions and boundary-crossing cues still limit
interpretation. Report paired scenes and corpus scores with quality tiers and reference-scope
limitations; do not average sentence BLEU or optimize toward one reference's wording.

Human review is the planned semantic assessment. Judge eight dimensions separately:

| Dimension | Review question |
| --- | --- |
| Semantic preservation | Are statements, intent, qualifications and causality retained? |
| Omissions | Is any current-unit dialogue or whole turn missing? |
| Unsupported additions | Has content been invented or translated from neighboring context? |
| Names and terminology | Are names, titles and domain terms correct and consistent? |
| Negation and relationships | Are polarity, speaker relationships and who acts on whom retained? |
| Natural Bulgarian | Is the translation grammatical and natural independently of reference phrasing? |
| Idiomatic language | Are idioms, humor and register handled appropriately? |
| Dialogue continuity | Do references, repeated terms and transitions make sense across turns? |

Use severity 0 (no observed issue), 1 (minor, meaning retained), 2 (major meaning/continuity issue),
or 3 (critical reversal, missing turn or unsupported claim). Record the sample, blinded condition,
unit ID, owned source span, English text, candidate text, dimension, severity, concrete evidence,
reviewer and uncertainty. Accept valid Bulgarian alternatives. Inspect additions and omissions
against owned English text; genuine repetitions must remain. Keep dimensions and critical errors
separate rather than inventing an aggregate score. No semantic model or external API is loaded
or downloaded; a later local semantic metric requires its own documented cached checkpoint and
feasibility review.

Translation faithfulness and naturalness remain separate from target timing, characters per
second, line lengths, line breaks and final cue readability. Translation-unit source envelopes
must never silently become published Bulgarian subtitle timing.
