# Phase 2.1 — Reviewed-reference evaluation

All sixty existing candidates were evaluated on CPU against twelve explicitly bound reference
revisions. Eleven new revisions are `human_reviewed_subtitle`; Groundhog Day 02 retains its existing
`verified_verbatim` revision byte-for-byte. Exactly 24 whitespace-only cue records were removed in
separate derived correction artifacts. Every nonempty correction, supplied export and historical
artifact is preserved. No inference, reconstruction, alignment tuning or translation was run.

## Immutable artifacts

The [registration report](../data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/report.json)
contains the parent/export/derived/reference hash chains and structural cleanup journal. Its
[selection](../data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/selection.json)
is an evaluation-only binding. It does not replace the original inference plan or completed state.
The [registration guide](reviewed-reference-registration.md) provides the quality declaration
checklist and translation preparation requirements.

The [new comparison report](../data/benchmarks/phase21-20261129/reports/20261129T104220-7e75767a1dd6/report.md)
and [machine-readable report](../data/benchmarks/phase21-20261129/reports/20261129T104220-7e75767a1dd6/report.json)
contain all per-scene raw/normalized WER/CER, substitutions/deletions/insertions, subtitle diagnostics,
reference and candidate identities, copied runtime/loading/resource/native timing evidence and
oracle choices. The separate
[evaluation binding](../data/benchmarks/phase21-20261129/reports/20261129T104220-7e75767a1dd6/evaluation-binding.json)
copies the original sixty run bindings exactly. A manifest hashes all sixty evaluation envelopes
and report artifacts.

Three score cohorts remain distinct:

| Cohort | Reference | Methodology |
| --- | --- | --- |
| `original-embedded-legacy-v1` | Original frozen revisions | Exact historical metric dictionaries |
| `embedded-dialogue-v1` | Original frozen revisions | Exact historical dialogue-normalized dictionaries |
| `reviewed-legacy-v1` | New reviewed revisions, plus unchanged Groundhog Day 02 | Existing lexical normalizer; no dialogue parser |

The first cohort's name describes its origin; Groundhog Day 02 already had a verified reference in
that cohort. Every table partitions quality tiers explicitly. The original reports are retained,
and reviewed-reference scores are separate measurements rather than historical score replacements.

## Preliminary reproduction

All fifteen preliminary normalized WER figures reproduce to two decimal places. Reference word
counts are 105 for Groundhog Day 01, 107 for Severance 01 and 112 for World War Z 01.

| Condition | Groundhog Day 01 | Severance 01 | World War Z 01 |
| --- | ---: | ---: | ---: |
| Whisper V1 | 77.14% | 6.54% | 25.00% |
| Parakeet control | 59.05% | 1.87% | 47.32% |
| Qwen control | 17.14% | 0.00% | 38.39% |
| Parakeet fixed midpoint | 62.86% | 1.87% | 48.21% |
| Parakeet silence midpoint | 62.86% | 1.87% | 48.21% |

Groundhog Day 01 retains a music annotation and incomplete lyric coverage. Its lexical insertions
cannot distinguish legitimate song recognition from hallucination. Groundhog Day 03 also retains
music annotations. Neither scene supports verified all-vocal-content WER. No candidate word or
interval was removed to improve a score. Boundary-crossing cues retain their complete supplied text.

## Weighted results

These are approximate comparisons against eleven human-reviewed subtitle references (1,842
normalized reference words). The separate verified tier contains only Groundhog Day 02 (240 words).
Corpus rates divide summed edit counts by summed reference units; they are not scene averages.

| Condition | Reviewed WER, 11 scenes | Reviewed CER, 11 scenes | WER excluding GH01/03, 9 scenes | Verified GH02 WER |
| --- | ---: | ---: | ---: | ---: |
| Whisper V1 | 13.7351% | 9.8309% | 9.1568% | 5.4167% |
| Parakeet control | 13.7351% | 8.7373% | 11.0672% | 5.8333% |
| Qwen control | 10.4777% | 7.1702% | 9.8814% | 6.6667% |
| Parakeet fixed midpoint | 13.6265% | 8.9741% | 10.5402% | 3.7500% |
| Parakeet silence midpoint | 13.6265% | 9.1319% | 10.7378% | 3.7500% |

On this reviewed set, midpoint reconstruction improves Parakeet control by only two normalized word
edits across eleven scenes (253 to 251), with regressions as well as improvements. The unchanged
Groundhog Day 02 result remains nine edits versus fourteen for the control. Fixed and silence-aware
midpoint have equal aggregate WER here but different scene results and CER. This does not establish
a universally better reconstruction or a production model selection.

## Retrospective oracle

The first oracle level chooses one existing model **and configuration** for the entire named
quality-tier/cohort partition. The second chooses one complete existing candidate per scene.
Both minimize normalized WER edit counts; raw WER and CER describe the same choices and are not
independently optimized. Stable condition ordering resolves ties, with every tied condition retained.
Only candidate identities are exported. No text is generated, reordered, spliced or rewritten.

| Human-reviewed scene cohort | Best fixed condition | Fixed WER | Scene oracle WER | Reduction pp | Relative reduction | Remaining word edits |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| All 11 | Qwen control | 10.4777% | 8.3062% | 2.1716 | 20.73% | 153 of 193 |
| Exclude GH01, 10 | Whisper V1 | 9.9021% | 7.7720% | 2.1301 | 21.51% | 135 of 172 |
| Exclude GH03, 10 | Qwen control | 10.3512% | 8.0715% | 2.2797 | 22.02% | 131 of 168 |
| Exclude GH01/03, 9 | Whisper V1 | 9.1568% | 7.4440% | 1.7128 | 18.71% | 113 of 139 |

The verified Groundhog Day 02 partition has one scene: fixed and scene oracles both reach 3.75%,
nine remaining edits, with fixed/silence midpoint tied. Its documented “ate fudge”/“hate fudge”
dispute remains unresolved. Tiers are never pooled for the headline oracle.

The sensitivity views exclude whole scenes diagnostically. They do not define a curated dialogue
subset or change any candidate. The best fixed condition changes when singing scenes are excluded,
so the all-scene ordering is sensitive to reference scope. Oracle improvements depend on knowing
the references retrospectively and are not achievable production performance claims.

The aligned-span oracle is explicitly unavailable. Frozen pairwise paths do not establish a common,
nonoverlapping, unambiguous alternative partition. Splicing them could duplicate words, overlap
coverage or force uncertain relationships. See [the reference-backed disagreement analysis](reference-oracle-analysis.md)
for strict correspondence checks, review queues and the evidence needed before attempting it.

The [new disagreement export](../data/benchmarks/phase21-20261129/disagreements/20261129T104643-a86648b6e6d6/report.json)
retains 12,231 frozen pair regions across twelve scenes. It accepts 922 directly cross-checked groups:
845 agree and match the reference, 11 agree but differ, 3 have exactly one matching model family,
7 have multiple matching families, and 56 remain ambiguous. No-family-match cases were not observed
in the classifiable subset; this does not establish an absence of shared errors. Coverage is sparse
for difficult passages: World War Z 01 has only two classifiable groups and Groundhog Day 03 has
none. Pairwise gaps, lexical deletion runs, repetitions and spelling review queues retain the rest
without forcing uncertain correspondences into groups. Both Parakeet conditions remain one family.

## Translation preparation

The [English/Bulgarian preparation inventory](../data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/translation-preparation.json)
binds all twelve English and original Bulgarian reference identities. Ten English scenes are
proposed for the next translation-only benchmark; Groundhog Day 01/03 await singing-scope review.
All Bulgarian references remain unverified and require manual review of meaning, names, idioms,
condensation, omissions, timing and revised many-to-many cue correspondence. The original bilingual
mapping is provenance, not a validated mapping for corrected English cues.

No translation input has been exported. A future dedicated inference directory must expose only
selected English source text and identity. Bulgarian references and evaluation/correction directories
remain outside its mounts. No translation model was loaded or run in this iteration.

## Commands

Run from the repository root. Every command creates a fresh immutable output directory. Keep using
the explicitly printed selection/report paths rather than selecting files by modification time.
The registration command and declaration checklist are in the [registration guide](reviewed-reference-registration.md).

```bash
.venv/bin/python -m benchmarks asr-reviewed-evaluate \
  --plan data/benchmarks/datasets/expanded-asr-20261128/batch-plan.v2.json \
  --state data/benchmarks/datasets/expanded-asr-20261128/batch-state.v2.json \
  --selection data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/selection.json \
  --embedded-report data/benchmarks/datasets/expanded-asr-20261128/evaluations/reports/20261129T034136-df8ac99a4d1f/report.json \
  --methodology-report data/benchmarks/datasets/methodology-20261129/reports/20261129T040757-a04d3a501dc2/report.json \
  --output-root data/benchmarks/phase21-20261129

.venv/bin/python -m benchmarks asr-reference-disagreements \
  --alignment-report data/benchmarks/cross-model-20261129/analyses/20261129T043635-59aa625846f2/report.json \
  --selection data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/selection.json \
  --output-root data/benchmarks/phase21-20261129
```

The reviewed-reference commands are separate from historical reproduction and GPU batch execution.
They never re-run a job when reference or host code hashes change. Missing or incompatible bindings
fail explicitly. No inference/download option is available on these commands.

## Validation and scope

The implementation adds three CPU-only CLI commands, reviewed-reference registration, revised
evaluation and retrospective whole-scene oracles, plus post-hoc evaluation of frozen alignments.
Tests cover provenance mismatches, structural cleanup, nonempty evidence preservation, explicit
quality tiers, exact historical metrics, revised score independence, oracle minima/ties/incomplete
matrices, ambiguity abstention, correlated families, source identity and CLI routing.

Both full ordinary test suites passed: **434 tests on Python 3.12.16** (29.864 seconds) and **434 on
Python 3.14.10** (29.573 seconds). Logs are retained in
[tests-python312.log](../data/benchmarks/phase21-20261129/tests-python312.log) and
[tests-python314.log](../data/benchmarks/phase21-20261129/tests-python314.log). Ruff passes on every
changed Python source/test, the benchmark/test tree passes `E4,E7,E9,F`, and `git diff --check` passes.

The [preservation verification](../data/benchmarks/phase21-20261129/verification.json) checks 420
historical file hashes and 21 model-asset size/mtime/ctime records unchanged, all 284 retained
nonempty correction records exactly preserved, 24 journaled blank removals, 60 exact historical
legacy/dialogue score pairs and runtime/native/chunk objects, original state bindings, output
hashes, 24 oracle partitions and 132 scene choices, reference/candidate provenance and disjoint
strict-group token coverage. A separate direct-sum audit confirms all 120 weighted corpus metric
objects and all 264 fixed/scene oracle choice identities. Model weights were not read or loaded.

The first disagreement invocation stopped during input validation because the frozen word-token
schema represents `$50` as `50`, while the historical lexical normalizer preserves the dollar sign.
The evaluation-only adapter now maps complete lexical units through original character spans and
journals that distinction. It preserves `$50` and leaves alignment tokens/paths untouched; ambiguous
partial-token coverage is rejected. Three additional regression tests cover this case. The failed
validation created no export directory; the successful report above pins the final implementation.

Re-run ordinary validation with:

```bash
.venv/bin/python -m unittest discover -s tests
python -m unittest discover -s tests
.venv/bin/ruff check benchmarks/__main__.py benchmarks/reviewed_references.py \
  benchmarks/reviewed_evaluation.py benchmarks/reference_disagreements.py \
  tests/test_benchmark_phase21_cli.py tests/test_benchmark_reviewed_references.py \
  tests/test_benchmark_reviewed_evaluation.py tests/test_benchmark_reference_disagreements.py
.venv/bin/ruff check --select E4,E7,E9,F benchmarks tests
git diff --check
# A fresh audit destination is required; existing audit files are never overwritten.
.venv/bin/python data/benchmarks/phase21-20261129/verify.py \
  data/benchmarks/phase21-20261129/verification-repeat.json
```

This iteration stops for review before automatic recognition selection or any new GPU inference.
Holdout content, production behavior, media, supplied corrections and previous reports remain
unchanged. All reference and report artifacts stay local under Git-ignored application storage;
no commit or push is made.
