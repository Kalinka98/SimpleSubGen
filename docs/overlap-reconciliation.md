# Groundhog Day 02: overlap reconciliation replay

This iteration compares reconstruction of existing native Parakeet words. It does not rerun
recognition, extract media, combine different ASR models or change production processing. New
replays and evaluator reports remain under ignored local benchmark storage. Source runs,
references and their original scores are preserved.

## Frozen inputs and observed failure

The sample is `data/benchmarks/datasets/samples/groundhog-day-02`: 90 seconds from source playback
3240–3330 seconds, English audio stream 2. The original media SHA256 is
`a90e7783f40fc66d720cfd46a1bc0fede6038b4ae7d4930d96240308366ae0b1`; the extracted control audio
SHA256 is `a10969178024cc178116a5c0abdeaf5546f080389e5b13c6b1ceb8da12a860d4`.

The unchanged reference is `references/en.verbatim.v1.json`, SHA256
`8422621c63f2fa01ad327f52d517f954b7d70a1a483b72ea4faf1b6ec4b9a417`. It records an explicit
human `verified_verbatim` declaration. Its text is identical to the original embedded English
reference. The disputed “ate fudge” versus “hate fudge” passage remains unchanged; model agreement
does not establish the correction. Scores below mean agreement with this frozen reference, whose
remaining disputes limit interpretation. No reference text enters reconstruction or seam selection.

| Existing condition | Run ID | Normalized WER | Substitutions / deletions / insertions |
| --- | --- | ---: | --- |
| Whisper control | `20261128T183529-07a5f1c6bd8f` | 5.4167% | 3 / 5 / 5 |
| Parakeet control | `20261128T183703-4ec86416323a` | 5.8333% | 2 / 3 / 9 |
| Qwen3-ASR control | `20261128T183810-05593fc5ae5b` | 6.6667% | 4 / 3 / 9 |
| Parakeet fixed overlap, timestamp IoU | `20261128T184821-d3d55e0145e4` | 11.6667% | 2 / 2 / 24 |
| Parakeet silence-aware overlap, timestamp IoU | `20261128T184907-af5ac06bfde6` | 15.4167% | 3 / 1 / 33 |
| Parakeet center-channel control | `20261128T184947-28ac2530de90` | 6.2500% | 2 / 3 / 10 |

All scores use the official evaluator's 240 normalized reference words. Native word record counts
are different from normalized token counts because punctuation and tokenization are normalized.
The three original controls live under `phase1/asr/runs/`; the three preprocessing conditions live
under `phase1/asr-groundhog-day-02-preprocessing/runs/`.

Both overlap conditions recover the white-chocolate passage around the original 60-second chunk
boundary. Existing IoU reconciliation retains words with shifted timestamp estimates and merges
some differing hypotheses into a single timeline. The fixed condition starts with 280 records,
removes 32 and retains 248; silence-aware starts with 282, removes 25 and retains 257. Its higher
insertion counts demonstrate a reconstruction failure on this scene, despite the recovered passage.

## Midpoint ownership

For neighboring overlapping chunks, the seam is `(earlier_end + later_start) / 2`. A native word
belongs to a chunk when its midpoint `(word_start + word_end) / 2` falls in that chunk's ownership
interval. Intervals include their left endpoint and exclude their right endpoint; the final interval
also includes its final endpoint. Zero-duration native words are valid point timestamps. Their
ownership is decided with the same rule, without inventing a duration.

| Chunk | Fixed-window ownership, seconds | Silence-aware ownership, seconds |
| --- | --- | --- |
| 0 | [0, 27.5) | [0, 26.6871) |
| 1 | [27.5, 52.5) | [26.6871, 51.1138) |
| 2 | [52.5, 77.5) | [51.1138, 74.3708) |
| 3 | [77.5, 90] | [74.3708, 90] |

The canonical transcript follows chunk order and each chunk's original recognition order. Native
timestamps do not reorder recognized words. Rejected word records, ownership decisions, raw native
hypotheses and seam conflicts remain diagnostic evidence, separate from canonical text. No global
word deduplication removes intentional repetitions inside an owned interval. The historical
timestamp-IoU strategy remains an independent experimental control and remains the default.

Reconstruction requires complete native word timing that covers each chunk's recognized text.
Untimed Qwen output, V1 Whisper's adjusted segment ends and partial word timing cannot support
this word-ownership strategy. Invalid/incomplete evidence produces an explicit replay failure,
rather than invented timings or a deceptively complete partial transcript.

Midpoint ownership is a geometric heuristic, not acoustic truth. Different timestamp estimates can
place the same word on opposite sides of the seam, causing an omission or duplication. A long word
or phrase may be split between hypotheses. Ownership does not prove a retained word is correct,
and one development scene cannot establish general accuracy or a final model choice.

## Replayed results

All four candidates below were created through the CPU-only CLI, followed by a separate invocation
of the existing `benchmark-evaluate --mode asr-only` evaluator. No evaluator changes were needed.

| Condition | New replay ID | Native records retained | Normalized WER | S / D / I | Reconstruction seconds |
| --- | --- | ---: | ---: | --- | ---: |
| Fixed midpoint | `20261128T190121-82f91e6260d9` | 228 | **3.7500%** | 1 / 3 / 5 | 0.017787 |
| Fixed timestamp IoU | `20261128T190122-6b2679a7d5af` | 248 | 11.6667% | 2 / 2 / 24 | 0.021140 |
| Silence-aware midpoint | `20261128T190122-81df262d31a8` | 230 | **3.7500%** | 1 / 2 / 6 | 0.018465 |
| Silence-aware timestamp IoU | `20261128T190122-57eb66a8ff2b` | 257 | 15.4167% | 3 / 1 / 33 | 0.022043 |

Both midpoint conditions reject 52 native alternatives by ownership. Each has nine normalized
word errors against the frozen 240-word reference, reproducing the exploratory result with the
official evaluator. Both historical-strategy replays reproduce their original canonical text
exactly. All raw chunk hypotheses are identical to the source artifacts. The white-chocolate
passage remains in both midpoint candidates. No reference was read until all candidates had been
finalized in separate processes.

Complete replay wall times are 0.051451 / 0.050342 / 0.053230 / 0.053830 seconds in table order;
these include snapshots, hashing and serialization and are **not inference throughput**. Replay RAM,
GPU and scratch telemetry were not sampled and remain null with reasons. Original model timings
and resources are retained separately as `historical_inference` provenance.

Artifacts:

- [Comparison and links to official scores](../data/benchmarks/phase1/reconciliation/groundhog-day-02-comparison-20261128.md),
  with [full JSON](../data/benchmarks/phase1/reconciliation/groundhog-day-02-comparison-20261128.json).
- [Fixed midpoint candidate](../data/benchmarks/phase1/reconciliation/runs/20261128T190121-82f91e6260d9/transcript.json)
  and [official evaluation](../data/benchmarks/datasets/evaluations/groundhog-day-02-replay-20261128T190121-82f91e6260d9.json).
- [Silence-aware midpoint candidate](../data/benchmarks/phase1/reconciliation/runs/20261128T190122-81df262d31a8/transcript.json)
  and [official evaluation](../data/benchmarks/datasets/evaluations/groundhog-day-02-replay-20261128T190122-81df262d31a8.json).
- The comparison JSON also identifies both timestamp-IoU replay candidates and their independent
  evaluator exports; existing scores have not been replaced.

## Offline replay and separate evaluation

From the repository root, run the existing JSON artifacts through the new command. It needs no
models, GPU, media file or model cache, even when the original manifest records container-only
paths. Each invocation creates a new run; historical sources are read only.

```bash
overlap_runs="$PWD/data/benchmarks/phase1/asr-groundhog-day-02-preprocessing/runs"
overlap_replays="$PWD/data/benchmarks/phase1/reconciliation"
.venv/bin/python -m benchmarks experiment-reconcile \
  --run "$overlap_runs/20261128T184821-d3d55e0145e4" \
  --strategy midpoint-ownership --output-root "$overlap_replays"
.venv/bin/python -m benchmarks experiment-reconcile \
  --run "$overlap_runs/20261128T184907-af5ac06bfde6" \
  --strategy midpoint-ownership --output-root "$overlap_replays"
.venv/bin/python -m benchmarks experiment-reconcile \
  --run "$overlap_runs/20261128T184821-d3d55e0145e4" \
  --strategy timestamp-iou --output-root "$overlap_replays"
.venv/bin/python -m benchmarks experiment-reconcile \
  --run "$overlap_runs/20261128T184907-af5ac06bfde6" \
  --strategy timestamp-iou --output-root "$overlap_replays"
```

The source run ID, exact manifest/transcript hashes, original audio/media identities, model revision
and file hashes, raw hypotheses, selected strategy and processing runtime remain recorded. Original
model inference timing and GPU/RAM measurements are provenance, not newly measured replay resource
use. A source copy allows inspection without modifying historical raw data. Replay has no reference
argument, never loads a recognition backend and never follows the model/media paths in provenance.

Use the printed new run path for the **separate official evaluator**. Select a fresh export name:

```bash
overlap_replay='/absolute/path/printed/by/experiment-reconcile'
overlap_reference="$PWD/data/benchmarks/datasets/samples/groundhog-day-02/references/en.verbatim.v1.json"
.venv/bin/python -m benchmarks benchmark-evaluate --mode asr-only \
  --candidate "$overlap_replay/transcript.json" --run "$overlap_replay" \
  --reference "$overlap_reference" \
  --output "data/benchmarks/datasets/evaluations/groundhog-day-02-replay-new.json"
```

For physical container isolation, mount only selected source run JSON files and benchmark code into
a network-disabled, CPU-only container for replay. Mount references in a separate evaluator process
only. Do not give replay the dataset's reference directory or a general dataset-root mount. Existing
comparison remains available through `experiment-compare`, which reads no reference and matches
the original audio SHA256. Reference-backed scores are the separate evaluator exports above.

For a future, separately approved raw ASR experiment, the existing Parakeet command accepts
`--reconciliation-strategy midpoint-ownership` alongside `--overlap-seconds 5`. Its default is
`timestamp-iou`; other current ASR backends reject midpoint ownership before loading because their
adapters do not expose the required native word evidence. Live experimental midpoint and offline
replay call the same pure reconstruction function. Existing Groundhog Day raw artifacts need only
the replay commands above, not a new GPU run.

## Production configuration findings

The original `DEFAULT_PREFERRED_AUDIO_LANGUAGE = "en"` is passed to `",".join(...)` in
`config/loader.py`, producing `e,n`. The working tree already contained the owner's change to
`["en"]` before this iteration; that edit is preserved and is not attributed to the reconciliation
implementation. Separately, `MEDIA_PATHS` incorrectly defaults to joined preferred language values,
giving `en` rather than the declared `/movies` and `/tvshows` paths. The loader bug is documented
and deferred under this iteration's explicit production-behavior restriction. Benchmark replay
does not import the configuration loader, scanner, scheduler or database. No further configuration
fix or production rollout is included.

## Subsequent seam strategy, pending review

The [expanded ASR preparation workflow](expanded-asr-evaluation.md) prepares independent development
scenes and reserves holdout titles before testing whether the Groundhog Day 02 result generalizes.
It reuses the completed midpoint replays instead of repeating their inference.

Before any full-length inference, `_conflicts()` in `benchmarks/reconciliation.py` requires an
optimization: it currently scans every preceding native word record, giving quadratic complexity.
Future comparisons must be limited to overlapping chunks and relevant temporal intervals while
preserving conflict evidence. No reconciliation redesign or parameter change is included in the
expanded preparation iteration.

Sequence-aware alignment can later compare suffix/prefix word sequences within the recorded overlap,
using native time only as supporting evidence. It should retain alignment alternatives, genuine
repetitions and uncertainty when edits are ambiguous. It must remain independent of reference text,
compare against both existing strategies and measure seam omissions/duplications on independent
scenes. Do not resolve different ASR models, use consensus as ground truth or add a generalized
alignment framework before midpoint ownership has been reviewed.

## Files and verification

Added `benchmarks/reconciliation.py`, `benchmarks/replay.py`,
`tests/test_benchmark_reconciliation.py`, `tests/test_benchmark_replay.py` and this guide. Updated
the benchmark CLI, experimental ASR adapter, experiment CLI, Phase 1 report, reference guide and
`PLAN.md`. The historical IoU implementation in `benchmarks/audio.py` is unchanged. The pre-existing
user edit in `config/defaults.py` remains intact; no production code was edited by this iteration.

The 20 reconstruction tests cover shifted words, conflicts, genuine repetition, crossing/equal seam
positions, zero-duration words, incomplete timing, first/final/short/variable chunks, raw preservation,
determinism, unavailable timing and live adapter integration. Ten replay tests cover unique immutable
outputs, source/model/input provenance, unavailable telemetry, preserved failures, corrected/reference
input rejection, path isolation, no reference reads, inference-free imports and compatibility with
the existing official evaluator and comparator.

Final ordinary-suite results: **208 tests passed on Python 3.12.16**, and **208 passed on Python
3.14.10**. Both complete suites include the 30 new regression tests above. Targeted Ruff checks for
all changed benchmark code and new tests pass, as do full-package E4/E7/E9/F and `git diff --check`.
Full default lint still reports twelve pre-existing Phase 0 findings, left unchanged. No GPU test or
model inference was run for this iteration. A final hash check confirms all 48 snapshotted original
run/reference/evaluation artifacts are unchanged. Local verification logs and hashes are saved in
`data/benchmarks/phase1/reconciliation/verification-20261128.json` and adjacent log files.

Stop for review here. Further reference corrections need their own human-reviewed versions;
sequence-aware seams, additional scenes, cross-model reconciliation and production changes remain
outside this iteration.
