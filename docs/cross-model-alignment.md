# Phase 2 — Reference-independent cross-model alignment

This layer establishes correspondence between existing recognition hypotheses. It produces no
preferred transcript, correctness score, consensus, reference correction or published subtitle.
It uses only CPU and the frozen development ASR artifacts. The operator's English corrections,
embedded references, evaluation reports and holdout artifacts are outside its inputs.

The final [development report](../data/benchmarks/cross-model-20261129/analyses/20261129T043635-59aa625846f2/report.md)
and [structured exports](../data/benchmarks/cross-model-20261129/analyses/20261129T043635-59aa625846f2/report.json)
contain **48 evidence bundles and 72 pair comparisons across all twelve development scenes**.
Every pair covers every input token exactly once, including explicit gaps and unresolved regions.
All 48 complete original documents and their raw source spans were independently checked.

| Final export measurement | Result |
| --- | ---: |
| Completed development scenes | 12 |
| Correlated Parakeet pair comparisons | 12 |
| Display correspondence regions | 12,231 |
| Weak/unresolved regions | 190 |
| Regions carrying multiple-path uncertainty | 3,546 |
| Tokenization correspondences | 20 |
| Maximum actual DP cells in one pair | 53,824 |
| Sum of per-scene process CPU time | 55.86 seconds |
| Sum of per-scene wall time | 56.35 seconds |

Counts are diagnostic, not recognition scores. A multiple-path flag can propagate through a
shared ambiguous prefix, so flagged regions are not independent ambiguities or counted errors.
Timing sums cover per-scene binding checks, evidence adaptation, alignment, raw tracing and
exports; CLI startup and final report/hash finalization are outside those timers.

## Evidence and algorithm

The [versioned evidence schema](cross-model-evidence.md) preserves the complete original ASR
document, canonical text, raw chunk text, native words/segments, character spans, source JSON
pointers, retained/rejected ownership evidence and model/configuration/runtime identities.
Every canonical token retains its original position; punctuation and repetitions remain intact.
Observed container provenance stays separate from planned image or host source identity.

The four conditions are Whisper V1, Parakeet control, Parakeet silence-aware midpoint and Qwen3-ASR
control. Their 48 saved artifacts form six pair comparisons per sample. The two Parakeet conditions
share a model family and are explicitly correlated; they are not two votes. The other twelve fixed
midpoint artifacts are outside this cross-model comparison, but participate in conflict equivalence
checks along with the other Parakeet development conditions.

The [algorithm specification](cross-model-algorithm.md) describes `monotonic-phrase-v1`: a bounded
integer-cost monotonic dynamic program with temporal pruning and transitions up to three tokens
on either side. It handles exact sequences, substitutions, tokenization/contraction alternatives,
one-to-many/many-to-many phrases and explicit gaps. Weak correspondence and equally optimal paths
remain uncertain. The deterministic display path selects relationships, never transcript text.

Defaults are fixed synthetic design choices: 250,000 cells, three tokens per phrase side, two
seconds of temporal tolerance, three exported alternative predecessor edges and a capped count
of optimal paths. No parameter was chosen from references or development WER/CER. Apostrophe
structure is retained: `we're`/`were`, `I'll`/`ill` and `he'll`/`hell` remain disagreements.
Contraction/tokenization aliases are explicitly not semantic equivalence.

Parakeet retains native estimated word times. Whisper retains enclosing reading-duration-adjusted
segment bounds, which may exceed the clip boundary. Qwen retains enclosing audio chunk windows.
Whisper and Qwen never acquire word timestamps, and no text is distributed evenly across time.
Each disagreement includes available clip-relative and source-relative seek bounds with uncertainty.
The exact local audio path is in the frozen input manifest; analysis does not open audio or media.

Raw alternatives are attached to disagreement regions separately from canonical correspondence.
`native-bounds-v1` searches exact lexical phrases in saved raw units. Complete matching native
coverage constrains that search using existing native estimates; otherwise coarse segment/chunk
bounds retain their uncertainty. It exports up to eight locations, their total count, native
coverage, source pointers and unchanged ownership decisions. Missing exact matches are not proof
of recognition failure; rejected native alternatives are not proof that ownership was wrong.

## Reference isolation and immutable commands

The preparation command reads the exact approved plan/state and selected bound ASR artifacts. It
projects only inference/job/model/run fields into a new `cross_model_inputs` manifest, with its own
content identity. It never follows the plan's evaluator section or any reference path. All sixty
matrix jobs are complete; only the four authorized conditions enter this manifest.

The actual manifest for this iteration is
[inputs.v1.json](../data/benchmarks/cross-model-20261129/inputs.v1.json). It freezes 48 explicit jobs.
To prepare another version, choose an unused output filename:

```bash
.venv/bin/python -m benchmarks asr-alignment-prepare \
  --plan data/benchmarks/datasets/expanded-asr-20261128/batch-plan.v2.json \
  --state data/benchmarks/datasets/expanded-asr-20261128/batch-state.v2.json \
  --output data/benchmarks/cross-model-20261129/inputs.v2.json
```

Analysis accepts that slim manifest. It opens only the manifest and the exact pinned ASR run
manifests/transcripts. It does not open the source plan/state, model assets, audio-origin files,
audio, reference revisions or evaluation reports. Unknown evaluator fields, holdout jobs, wrong
audio/media/stream/offset/configuration/model identities and changed input hashes are rejected.
Source code and input hashes are checked again before finalization. The report records its exact
read set; source-code hashes are recorded separately. There is no directory or “latest run” search.

```bash
.venv/bin/python -m benchmarks asr-align \
  --inputs data/benchmarks/cross-model-20261129/inputs.v1.json \
  --output-root data/benchmarks/cross-model-20261129
```

Every invocation creates a unique directory under `analyses/`, with a JSON/Markdown report,
hashed finalization manifest, four evidence bundles and six pair reports per selected sample.
Existing files are not overwritten. The first three scenes can be selected explicitly:

```bash
.venv/bin/python -m benchmarks asr-align \
  --inputs data/benchmarks/cross-model-20261129/inputs.v1.json \
  --sample-id groundhog-day-01 --sample-id severance-01 --sample-id world-war-z-01 \
  --output-root data/benchmarks/cross-model-20261129
```

An oversized pair returns a complete `bounded_unresolved` region rather than silently truncating
inputs. Its sample and finalization manifest remain visibly incomplete, and the CLI returns
nonzero. Individual weak/unresolved regions inside a completed scene are expected evidence,
rather than execution failures. Failed scene exports are preserved separately.

## Conflict optimization and CPU measurements

The former `_conflicts()` examined every preceding native record. It now sweeps strictly
overlapping chunk windows and clipped, temporally relevant native intervals. It preserves zero
duration point contacts, original text normalization, selected flags and output ordering by later
then earlier input index. Midpoint ownership and canonical ordering are unchanged.

The [conflict equivalence report](../data/benchmarks/cross-model-20261129/conflicts-20261129T042752-a8190f81655b/report.md)
confirms exact complete midpoint reconstruction equivalence on **36/36 saved Parakeet artifacts**
and exact disagreement-list equivalence for **24/24 saved midpoint outputs**. Synthetic tests also
cover unordered records, out-of-window native intervals, boundary points and Unicode text.

| Synthetic native records | Approximate audio span | Old CPU seconds | Indexed CPU seconds |
| ---: | ---: | ---: | ---: |
| 3,000 | 17 minutes | 1.179513 | 0.004863 |
| 10,800 | 1 hour | Not run: bounded oracle work | 0.021590 |
| 32,400 | 3 hours | Not run: bounded oracle work | 0.067533 |

At 32,400 records, the detector considers 10,775 temporally compatible pairs instead of
524,863,800 preceding pairs. Indexed timings are medians of three runs; the bounded old oracle
is measured through 3,000 records. Dense mutually overlapping chunks/native intervals can still
require quadratic output. These measurements establish indexing behavior, not inference speed.

Reproduce the reference-free equivalence/scaling check in a new immutable directory:

```bash
.venv/bin/python -m benchmarks.conflict_profile \
  --plan data/benchmarks/datasets/expanded-asr-20261128/batch-plan.v2.json \
  --state data/benchmarks/datasets/expanded-asr-20261128/batch-state.v2.json \
  --output-root data/benchmarks/cross-model-20261129
```

The [synthetic alignment measurements](../data/benchmarks/cross-model-20261129/alignment-runtime-20261129T043051-4a23ca4898f7.json)
record elapsed times of 0.707 seconds for 200 native-timed tokens, 2.391 seconds for 450 and
5.900 seconds for 200 untimed tokens. A 600-token pair and a 1,800-token pair abstain at the cell
limit before phrase comparison. These are single executions of synthetic ordered text. Their
source hash predates validation-only schema/uncertainty refinements, recorded in the algorithm
guide; costs, limits and alignment parameters are unchanged. Final development exports separately
record process CPU and wall time for the exact final implementation.

## Interpretation and deferred work

Groundhog Day 01, Severance 01 and World War Z 01 were inspected first. In Severance, the two
Parakeet conditions agree lexically across all 105 canonical tokens. Parakeet/Qwen expose `Heli` /
`Helly` and `Lumen's` / `Lumon's` spelling disagreements directly in raw recognition. Neither
spelling becomes the correct entity automatically. In World War Z, all nine native words in the
middle silence-overlap chunk survive ownership; the extra control phrase has no exact raw match
there. This distinguishes raw context differences from a claimed ownership failure. Groundhog's
later output differences remain unresolved; this layer cannot classify song transcription or
hallucination from text alone.

Pairwise region counts describe display correspondences, not error rates or model rankings.
They include ambiguous prefixes, broad Qwen windows and asymmetric gaps. Relationships are not
automatically merged into four-model equivalence classes: pairwise correspondence need not be
transitive. Character similarity can connect wrong names or unrelated phrases; compact tokenization
can connect semantically different text. Monotonic order cannot resolve crossing turns or speakers.

This is a scene-sized aligner, not a full-episode selection pipeline. Its accepted DP is quadratic
in token counts, bounded before allocation. A later design should propose temporal partitioning,
competing alignment lattices, confidence calibration and abstention. Any hypothesis selection needs
separate approval and independent acoustic evaluation; model agreement is insufficient. No winner
selection, majority voting, LLM correction, production integration or reference promotion is present.
The operator's independent reference work remains untouched and unavailable to these commands.

## Validation, preserved previews and stopping point

All **384 ordinary tests pass on Python 3.12.16 and 3.14.10**. They cover repetitions, shifted and
overlapping native estimates, phrase gaps, tokenization, contractions, entity spellings, untimed
inputs, tied/weak correspondences, deterministic output, schema/identity rejection, original raw
evidence and reference isolation. The isolation tests remove the synthetic source plan/state and
reference files before analysis, reject any attempted reference/review/manual file open, and check
the exact input read set. A distant repeated word is excluded when complete native timing is
available; coarse Qwen windows and partial native coverage retain uncertainty.

The [verification record](../data/benchmarks/cross-model-20261129/verification.json) confirms:

- All 122 snapshotted historical plan/state/run manifest/transcript hashes remain unchanged.
- All 48 original transcript documents, raw pointers and canonical character spans are preserved.
- All 72 pairs retain exact identities, monotonic full token coverage and compatible raw traces.
- All 72 alignment cores match the earlier full inspection export exactly; only raw alternative
  lookup precision changed. No costs, thresholds or parameters were tuned after inspection.
- The final analysis read set contains the slim manifest plus 96 bound ASR files, with no reference,
  correction, evaluation or holdout input. Model assets retain 21 size/mtime/ctime snapshots;
  model weights were not loaded or freshly rehashed.

The three-scene inspection export `20261129T043035-8b731756b815` and initial full export
`20261129T043241-dc989452769f` remain immutable previews. Review found the initial raw lookup could
return a distant same-chunk word despite available native times; `native-bounds-v1` corrects that
in the final export without changing pairwise alignments. The first preview also recorded elapsed
wall time under `cpu_analysis_seconds`; use the final export's separate CPU/wall measurements.
No existing artifact was replaced or reclassified as an official accuracy result.

Logs: [Python 3.12](../data/benchmarks/cross-model-20261129/tests-python312-final.log),
[Python 3.14](../data/benchmarks/cross-model-20261129/tests-python314-final.log),
[changed-file Ruff](../data/benchmarks/cross-model-20261129/lint-changed-final.log) and
[benchmark/test E4/E7/E9/F checks](../data/benchmarks/cross-model-20261129/lint-focused-final.log).
All checks pass with no skipped tests; `git diff --check` also passes.

```bash
.venv/bin/python -m unittest discover -s tests
python -m unittest discover -s tests
.venv/bin/ruff check --select E4,E7,E9,F benchmarks tests
```

Changed files are the benchmark CLI and conflict detector, four new benchmark modules, four new
test modules, three new guides and `PLAN.md`. Media, reference artifacts, model assets, prior
evaluation reports and production code are unchanged by this work. All analysis data remains
local under ignored benchmark storage. No GPU inference, holdout access, automatic transcript
selection, LLM correction, production integration, commit or push occurred. Stop here for review.
