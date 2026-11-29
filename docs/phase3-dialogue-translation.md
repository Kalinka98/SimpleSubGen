# Phase 3.0 — Dialogue reconstruction and translation preparation

Five local bilingual review scenes and a six-condition, thirty-job translation plan are prepared.
No translation inference was executed. Reviewed English source text is preserved exactly, and
Bulgarian references remain outside all future inference mounts. Production processing, historical
artifacts, original media and the independent holdout titles remain unchanged.

## Open the review interface

From the repository root:

```bash
xdg-open "$PWD/data/benchmarks/phase3-20261129/bilingual-reviews/20261129T110816-e2e42ac35a77/index.html"
```

The [local index](../data/benchmarks/phase3-20261129/bilingual-reviews/20261129T110816-e2e42ac35a77/index.html)
links to all five scenes. Each page provides the original selected sample audio decoded to PCM,
English/Bulgarian cue seeking, read-only reviewed English, editable Bulgarian text and cue times,
add/delete controls, neighboring dialogue and recalculated temporal many-to-many correspondence.
Unmatched and uncertain links remain visible. Groundhog Day 02 shows the unchanged disputed
English wording, “ate fudge” versus “hate fudge”.

| Scene | Reviewed English cues | Original Bulgarian cues | Temporal groups |
| --- | ---: | ---: | ---: |
| Groundhog Day 02 | 31 | 28 | 25 |
| Severance 01 | 15 | 17 | 15 |
| Severance 02 | 16 | 16 | 16 |
| The Hateful Eight 03 | 40 | 21 | 12 |
| World War Z 03 | 32 | 31 | 26 |

Temporal overlap proposes correspondence; it does not establish semantic equivalence or speech
coverage. All Bulgarian references remain `unverified_embedded`. Editing a draft does not promote
its quality. Download separate parent-bound correction JSON files after listening and review, then
record a new immutable reference revision with `dataset-review`. The original references, English
correction exports and earlier interfaces are preserved.

See the [bilingual review guide](bilingual-reference-review.md) for editing, correction downloads,
reference registration and exact identities. The
[preparation report](../data/benchmarks/phase3-20261129/bilingual-reviews/20261129T110816-e2e42ac35a77/report.json)
pins the inventory, selection, registration report, references, sample manifests, audio and editor.

## Dialogue representation and demonstrations

The experimental representation separates recognition evidence, owned translation units and final
subtitle cues. It preserves the authoritative canonical string and source records, native/token
evidence, chunk identities and ownership decisions. Each translation unit owns an exact character
span; concatenating current-unit texts reproduces every source character. Context has separate
neighboring unit IDs and owns no translated dialogue. Repetitions, names, punctuation, annotations
and boundary-crossing cue content are retained.

Deterministic grouping uses sentence punctuation, adjacent incomplete clauses, explicit speaker
evidence and character bounds. Only mapped native word timing can support acoustic pause/duration
boundaries. Reviewed subtitle intervals, Whisper reading-duration-adjusted segments and Qwen chunk
windows remain coarse evidence; no word timestamps or speaker identities are invented. Output
unit bounds support inspection, not target subtitle alignment. `final_subtitle_cues` is explicitly
`null` in the shared representation.

Full immutable Groundhog Day 02 demonstrations use the same implementation:

| Explicit source | Sentence units | Saved representation |
| --- | ---: | --- |
| Reviewed English | 44 | [dialogue.json](../data/benchmarks/phase3-20261129/dialogue/20261129T155144-fafdec42849d/dialogue.json) |
| Whisper V1 | 18 | [dialogue.json](../data/benchmarks/phase3-20261129/dialogue/20261129T110907-624036a48f05/dialogue.json) |
| Parakeet control | 48 | [dialogue.json](../data/benchmarks/phase3-20261129/dialogue/20261129T110907-13322aa790bf/dialogue.json) |
| Qwen3-ASR control | 49 | [dialogue.json](../data/benchmarks/phase3-20261129/dialogue/20261129T110907-5fec8b83f12f/dialogue.json) |

These counts describe grouping, not recognition or translation quality. ASR compatibility reads
only the explicitly supplied frozen hypothesis, without evaluation references or inference. The
reviewed-English source is an intentional translation-only input; it does not feed back into ASR
selection, ownership or cross-model alignment.

See [the representation and historical strategy comparison](dialogue-reconstruction.md). The
original `units.py` strategies remain unchanged. Use the CPU-only command to inspect another
explicit development artifact:

```bash
.venv/bin/python -m benchmarks dialogue-reconstruct \
  --source data/benchmarks/datasets/samples/groundhog-day-02/references/en.verbatim.v1.json \
  --strategy sentences --output-root data/benchmarks/phase3-20261129
```

Every invocation creates a new directory, retaining source and implementation hashes.

## Minimal translation matrix

The [immutable plan](../data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/report.json)
contains five English-only transcripts, twenty frozen grouping artifacts and thirty proposed jobs.
It contains no translation results. All three models share identical sentence-unit bytes.

| Conditions | Purpose |
| --- | --- |
| EuroLLM NF4: segments, sentences, blocks, context | Isolate grouping/context effects within one model and precision |
| NLLB 600M sentences; TranslateGemma 4B BF16 sentences | Compare models against the same frozen sentence source |

EuroLLM is the anchor because it supports the four input strategies. This is a capability choice,
not a reference-derived model winner. Grouping effects are not assumed to generalize to the other
models. All routes are direct English to Bulgarian; no reference-derived glossary is generated.

Each reviewed scene currently fits one block under the 1,200-character bound. Subtitle display
times do not justify acoustic pauses or the 45-second native-word duration bound, so those block
source envelopes can span longer than 45 seconds. Backends must still check actual token limits
and fail without truncation. Any regrouping requires new shared artifacts and a new plan.

The existing Phase 1 adapters retain NLLB's decoder limit, the working TranslateGemma BF16 loader
and EuroLLM NF4 double quantization. New `--frozen-units` inputs are validated and consumed without
regrouping; generated commands pin their expected SHA-256. Per-unit output mapping belongs to
Python. EuroLLM's `--context-output plain` is an opt-in experiment; historical JSON context prompts,
strict parsing and default behavior are preserved.

The [future commands file](../data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/future-commands.txt)
contains individual commands for later review, rather than an automatically executing batch.
Commands use saved immutable image IDs, `--pull never`, `--network none`, read-only source/model/code
mounts, dedicated per-job outputs, four CPUs, a 16 GiB memory/swap cap, and reserves of 8 GiB host
available RAM, 2,048 MiB free device VRAM and 10 GiB free disk. Run models sequentially when later
authorized. Current Docker image availability and CUDA readiness have not been asserted.

Only one English transcript and selected frozen-unit file enter each inference container.
Bulgarian references, review packs, corrections, inventories and evaluation reports are not mounted.
Source reference identities are opaque hashes in the inference export; complete reference lineage
stays in the preparation report. No model weights, tokenizer or container were loaded for preparation.

See [the detailed matrix, model/cache pins and future execution commands](phase3-translation-matrix.md).

## Evaluation and remaining review

The [evaluation design](../data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/evaluation-plan.json)
keeps semantic translation quality separate from synchronization, timing and final subtitle
readability. The human rubric records severity and evidence for semantic preservation, omissions,
unsupported additions, names/terminology, negation/relationships, natural Bulgarian, idiomatic
language and dialogue continuity. It accepts valid alternative wording and judges meaning against
the English source and audio context, rather than rewarding imitation of one Bulgarian subtitle.

chrF++ and corpus BLEU are planned supplementary lexical measurements with explicit implementation
signatures and reference tiers. `sacrebleu` is not installed in the current project environment;
no package was installed and no lexical or semantic translation score was produced. Human bilingual
review remains the planned semantic assessment. Register Bulgarian review revisions before stronger
accuracy claims, and retain uncertain mappings, subtitle condensation and source wording disputes.

## Reproduce preparation

These commands prepare new immutable outputs without inference:

```bash
.venv/bin/python -m benchmarks bilingual-review \
  --inventory data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/translation-preparation.json \
  --selection data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/selection.json \
  --output-root data/benchmarks/phase3-20261129

.venv/bin/python -m benchmarks translation-prepare \
  --inventory data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/translation-preparation.json \
  --selection data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/selection.json \
  --output-root data/benchmarks/phase3-20261129
```

## Validation

Both complete ordinary suites pass: **497 tests on Python 3.12** (30.140 seconds) and **497 on
Python 3.14** (29.851 seconds). The 63 added tests cover reconstruction/provenance, exact content
ownership, native/coarse timing, context separation, review editing/export, many-to-many links,
frozen identity/parameter checks, source isolation, CLI dispatch and unchanged legacy prompt bytes.
No real inference is used in these tests. Logs are retained in
[tests-python312.log](../data/benchmarks/phase3-20261129/tests-python312.log) and
[tests-python314.log](../data/benchmarks/phase3-20261129/tests-python314.log).

The generated editor JavaScript passes local interaction tests for seeking, text/time changes,
add/delete, invalid timing, correspondence recomputation and correction downloads accepted by
`dataset-review`. Actual local Chrome rendering was inspected at 1440×1100 and 390×1000, with
90-second audio metadata loaded; screenshots and observations are in
[UI verification](../data/benchmarks/phase3-20261129/ui-verification/report.json).
This verifies the interface, not a human semantic review of the references.

The [preservation audit](../data/benchmarks/phase3-20261129/verification.json) confirms 555 historical
file hashes, ten selected PCM/original-encoded audio hashes, 21 historical model-asset stat records
and 35 translation-cache file stat records unchanged. It verifies all twenty frozen English exports,
all thirty source-isolated command bindings, four complete dialogue demonstrations and every
prepared manifest hash. All execution output directories remain empty. Original media size/mtime
records also match; full movie files were not rehashed.

Ruff passes for all changed Python sources/tests, the benchmark/test tree passes `E4,E7,E9,F`, and
`git diff --check` passes. Reproduce checks with:

```bash
.venv/bin/python -m unittest discover -s tests
python -m unittest discover -s tests
.venv/bin/ruff check --select E4,E7,E9,F benchmarks tests
git diff --check
# Choose a fresh audit filename; existing audits are never overwritten.
.venv/bin/python data/benchmarks/phase3-20261129/verify.py \
  data/benchmarks/phase3-20261129/verification-repeat.json
```

Stop here for review and Bulgarian reference correction. No translation inference, automatic ASR
reconciliation, shared alignment lattice, holdout access, production changes, historical overwrites,
commit or push is included.
