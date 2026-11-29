# Phase 3.3 — Translation quality refinement

The completed thirty-job matrix has been evaluated against both Bulgarian reference
cohorts. Source-based review and expanded screening confirm serious failures despite
complete outputs, EOS termination and satisfied resource guards. A separate twenty-job
refinement plan is prepared and previewed; all twenty jobs remain pending. No new GPU
inference, model download, holdout access or production change occurred.

## Completed evaluation

The new [paired evaluation](../data/benchmarks/phase33-20261129/translation-cohort-evaluation-20261129T192723-4e11e8bab67d/report.json)
binds the exact completed execution state, original preparation and registered AI-assisted
Bulgarian cohort. It contains thirty candidates, sixty reference comparisons, per-scene
identities and twelve condition/cohort corpus summaries. All 150 exported inference
artifact hashes and 695 owned output correspondences were independently checked.
Earlier evaluation reports remain unchanged.

Corpus lexical metrics use five whole-scene pairs per condition, SacreBLEU 2.5.1,
chrF++ with character order 6, word order 2 and beta 2, and BLEU with tokenizer 13a and
`effective_order=False`. Native signatures are saved. Both Bulgarian cohorts remain
unverified; AI-assisted review is separate provenance, with no human/audio promotion.

| Condition | Embedded chrF++ | AI-assisted chrF++ | Embedded BLEU | AI-assisted BLEU |
| --- | ---: | ---: | ---: | ---: |
| EuroLLM segments | 50.9824 | 58.3604 | 24.4736 | 34.7873 |
| EuroLLM sentences | 50.3128 | 57.7092 | 22.9126 | 33.2621 |
| EuroLLM blocks | 50.6205 | 59.2749 | 23.7459 | 36.9531 |
| EuroLLM context | 50.4170 | 56.4975 | 22.3274 | 29.8419 |
| NLLB sentences | 52.2546 | 59.0066 | 26.7763 | 38.2948 |
| TranslateGemma sentences | 47.5290 | 52.8490 | 19.5630 | 27.7650 |

Lexical overlap does not measure semantic accuracy. Condensation, markup, clipped cues,
removed on-screen text and alternative natural renderings affect these values. No model
winner or semantic score is inferred from the table. The unchanged Groundhog Day ate/hate
ambiguity and World War Z clipped ending retain their existing evaluation limitations.

## Source-based semantic findings

The [concise semantic report](../data/benchmarks/phase33-20261129/semantic-errors-20261129T193201-8870cfe7b9a1/report.md)
and [structured evidence](../data/benchmarks/phase33-20261129/semantic-errors-20261129T193201-8870cfe7b9a1/report.json)
record 28 findings from purposive inspection of **271/695 outputs across all thirty
jobs**. Exact job/run IDs, source unit IDs, character ownership, English source,
raw candidate text, configuration, model identity and artifact hashes accompany findings.
The report records the exact inspected unit set for each job.

This is model-visible, unblinded AI text assessment. The assessor used English and saved
candidates without Bulgarian references, corrections, review notes, audio or video. It
is not exhaustive semantic adjudication, human approval or an external learned metric.
Its selected-unit coverage cannot estimate error rates or establish a model ranking.

Confirmed categories include instruction echoes for short fragments, neighboring-context
translation and duplication, incorrect fictional/domain terminology, changed temporal or
participant relationships, unsupported responses, omissions and malformed target language.
The report also accepts faithful wording alternatives and records uncertainty. It supplies
no corrected translations. All four EuroLLM conditions are correlated outputs of one model.

## Bounded dialogue grouping

`bounded-dialogue-v1` adds a fifth opt-in strategy. The four historical strategies retain
their exact outputs, including serialized frozen-unit parity tests. The new strategy uses
a flexible 350-character target, with a 250-character preferred minimum and 500-character
maximum. Sizes are explicit, versioned parameters rather than arbitrary substring limits.

A deterministic partition considers complete-sentence boundaries, target-size cost and
penalties for separating short responses or question/response exchanges. Ellipses retain
following continuations; comma-ended fragments remain attached until sentence completion.
An indivisible complete sentence/continuation may exceed the maximum and is flagged intact.
Short final groups may remain below the preferred minimum. These choices are text heuristics,
not inferred conversation turns or acoustic relationships. Parameters were not optimized
against Bulgarian references or lexical scores.

Every canonical character is owned exactly once in order. Original punctuation, repetitions,
source IDs, source spans and timing granularity survive. No speaker identity or word timestamp
is invented. Coarse subtitle envelopes remain coarse; subtitle gaps do not become acoustic
pauses. Native tokenizer limits still apply separately, and oversized input must fail without
truncation. All bounded text belongs to the current translation unit; no unowned neighboring
units or plain-context prompt are supplied.

## Screening evidence

`translation-review-signals-v1` is a separate, CPU-only experimental screening pass over
saved candidates. It preserves the original text, raw output, generation telemetry, source
ownership and legacy screening. The [all-output report](../data/benchmarks/phase33-20261129/translation-quality-20261129T193147-5ceacfa65cc0/report.json)
covers all thirty jobs and 695 owned outputs. It raises review signals for generic instruction
echoes, commentary, unexpected source-language text, extreme short-input expansion,
duplicate outputs across distinct source units, possible context leakage and source-term
recurrence/variation. It never deletes, rewrites, repairs or chooses an output.

Saved failure regressions include:

| Sample / condition | Run | Unit | Signals |
| --- | --- | --- | --- |
| Groundhog Day 02 / EuroLLM sentences | `20261129T182607-bf2046863150` | `u000032`, `u000034` | Instruction echo, extreme short-input expansion |
| The Hateful Eight 03 / EuroLLM sentences | `20261129T184308-814867f90a76` | `u000013` | Instruction echo, extreme short-input expansion |
| World War Z 03 / EuroLLM context | `20261129T185257-1a8c3cdfef87` | `u000023` | Expansion, near-duplicate output and declared-neighbor context contamination |

The actual pass records 4 instruction-echo signals, 6 short-input expansions, 1 possible
source-language retention, 2 duplicate-output signals, 2 possible context-contamination
signals and 7 possible terminology-variation signals. Counts overlap and are not error rates.
Generic metainstruction patterns and script/retention hints have false positives and false
negatives. Similar replies may be legitimate; duplicate evidence does not establish which
owner is correct. Source recurrence cannot identify a correct target term or detect every
consistently wrong translation. Semantic review remains necessary.

Run screening after a separately authorized future batch to create a new immutable report;
the historical worker's existing per-unit screening stays preserved.

## Twenty-job controlled preparation

The [new immutable plan](../data/benchmarks/phase33-20261129/translation-refinement-20261129T193252-a0c424f4e701/report.json)
contains four conditions for the same five development scenes:

- NLLB original independent segments (`nllb-segments-v1-like`).
- NLLB bounded groups.
- TranslateGemma BF16 bounded groups.
- EuroLLM NF4 double-quantized bounded groups, with FP16 compute.

| Scene | Independent segment units | Shared bounded groups | Bounded group characters |
| --- | ---: | ---: | --- |
| Groundhog Day 02 | 31 | 3 | 337, 360, 422 |
| Severance 01 | 15 | 2 | 253, 352 |
| Severance 02 | 16 | 2 | 369, 375 |
| The Hateful Eight 03 | 40 | 2 | 480, 412 |
| World War Z 03 | 32 | 2 | 479, 478 |

There are 134 segment units and 11 bounded units per model, proposing **167 total outputs**.
No prepared group is overlength or an isolated short fragment. All three bounded conditions
share the identical unit path and SHA256 for each scene. Each English transcript and original
segment export is a byte-for-byte copy of its parent preparation. The new manifest pins
fifteen inference input files, the report and future commands. Re-running preparation creates
a new directory and preserves the current one.

Models, full image SHA256 pins, asset identities and resource guards come from the existing
parent preparation. Commands retain network isolation, no pulls, read-only source/model/root
mounts, one writable output, 16 GiB memory with no swap growth, four CPUs, 8 GiB available-host
RAM reserve, 2 GiB free-device-VRAM reserve and 10 GiB free-disk reserve. No model is loaded
during preparation. Current cache file sizes are checked; asset hashes remain pinned evidence
for the inference worker to verify. Docker/CUDA availability and actual loaded dtype will
need observation when inference is separately authorized.

The NLLB segment control is distinct from the old sentence condition. It uses reviewed English
segments instead of actual V1 Whisper-generated segments, and canonical ownership retains join
separator whitespace. Both request forced target BOS and decoder `max_length=512`. The benchmark
disables tokenizer truncation and rejects inputs over 512 tokens; V1 requests truncation. The
benchmark explicitly sets greedy decoding and repetition penalty 1.0; V1 relies on generation
defaults for these settings. Model file hashes, runtime packages and baked image provenance
remain separate evidence. This is a V1-like control rather than asserted exact V1 parity.

## Commands and stopping point

The actual twenty-job state is initialized and all jobs are pending. Its CPU preview contains
twenty proposed jobs and zero completed/reused jobs; no Docker executor was called.

```bash
REFINEMENT="$PWD/data/benchmarks/phase33-20261129/translation-refinement-20261129T193252-a0c424f4e701/report.json"
REFINEMENT_STATE="$PWD/data/benchmarks/phase33-20261129/translation-execution-20261129T193302-76e19cb78dff/state.json"

# CPU-only preview; leave --execute absent.
.venv/bin/python -m benchmarks translation-batch \
  --plan "$REFINEMENT" --state "$REFINEMENT_STATE"

# Reproduce preparation as a separate new revision, without inference.
.venv/bin/python -m benchmarks translation-refinement-prepare \
  --plan data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/report.json \
  --min-chars 250 --target-chars 350 --max-chars 500 \
  --output-root data/benchmarks/phase33-20261129
```

For another immutable screening report of the completed matrix:

```bash
.venv/bin/python -m benchmarks translation-quality-report \
  --plan data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/report.json \
  --state data/benchmarks/phase31-20261129/translation-execution-20261129T171355-3d8bccafcee5/state.json \
  --output-root data/benchmarks/phase33-20261129
```

The existing sequential executor supports bounded new-job limits and resumption by explicit
job/run/input hashes. New GPU execution requires separate approval. Future reference evaluation
must explicitly bind the child preparation and its new grouping identities; this iteration does
not relax the cohort evaluator's exact-plan/path checks. Bulgarian references remain outside
the fifteen inference files, mounts and prompts.

The [terminology proposal](translation-terminology-proposal.md) keeps source-only term discovery,
identity preservation and any target-consistency enforcement as separate future conditions.
No Bulgarian reference glossary, scene-specific correction or terminology enforcement enters
this twenty-job matrix.

## Validation and preservation

The ordinary CPU suite passes **601 tests on Python 3.12.16** and **601 on Python 3.14.10**.
Ruff (`E4,E7,E9,F`) and `git diff --check` pass. New tests cover versioned bounded grouping,
complete sentence/fragment handling, repetitions, exact ownership and timing provenance,
historical export parity, strict frozen-unit validation, saved failure signals, false-positive
limits, twenty-job shared inputs, source-only exports, command round trips and zero-execution
state reuse. GPU tests were not run.

The [final verification record](../data/benchmarks/phase33-20261129/phase33-verification.json)
confirms all **428 preserved historical artifacts** retain their hashes. It revalidates all
thirty existing run bindings, 150 exported artifacts, 695 owned outputs and sixty paired
evaluations. New lexical scores equal the pre-existing completed evaluation's scores; both
reports remain intact. It also checks each new command and frozen-unit contract, exact shared
bounded bytes, original segment copies, isolated mounts, twenty pending jobs and no generated
new runs. Preparation, reports and references remain local and Git-ignored.

Changes are confined to benchmark modules, their tests, this documentation, the terminology
proposal and `PLAN.md`. Original media, references, translations and production behavior are
unchanged. Stop for review before new inference. No commits or pushes were made.
