# Expanded reference-backed ASR evaluation

Subsequent approved preflight: [one bounded Whisper batch smoke test](asr-batch-preflight.md)
completed with new immutable v2 plan/state files. The preparation snapshot below and its original
plans, references and measurements remain preserved; the full matrix still awaits review.

This iteration prepares development data and the execution workflow. It stops before the complete
GPU matrix. Groundhog Day 02 midpoint ownership scored 3.75% normalized WER against its frozen,
human-declared verbatim reference, versus 5.83% for the Parakeet control. That single scene does
not establish generalization. No new model selection or reconciliation tuning is included here.

## Local selection and preparation

The local [selection sheet](../data/benchmarks/datasets/expanded-asr-20261128/selection.md) and its
[machine-readable version](../data/benchmarks/datasets/expanded-asr-20261128/selection.json) record
exact paths, editions, stream indices, codecs, track titles/dispositions, intervals, split, intended
conditions and subtitle density. These contain private library information and stay excluded from
Git with all audio, references and evaluation artifacts.

Development contains three 90-second scenes from each of four titles:

| Sample | Source interval | Source |
| --- | --- | --- |
| `groundhog-day-01` | 05:00–06:30 | Existing sample, preserved |
| `groundhog-day-02` | 54:00–55:30 | Existing sample and verbatim revision, preserved |
| `groundhog-day-03` | 12:30–14:00 | Groundhog Day |
| `severance-01` | 30:00–31:30 | Season 1, episode 1 |
| `severance-02` | 45:00–46:30 | Season 1, episode 2 |
| `severance-03` | 25:00–26:30 | Season 1, episode 3 |
| `the-hateful-eight-01` | 10:00–11:30 | The Hateful Eight |
| `the-hateful-eight-02` | 50:00–51:30 | The Hateful Eight |
| `the-hateful-eight-03` | 80:00–81:30 | The Hateful Eight |
| `world-war-z-01` | 07:30–09:00 | World War Z |
| `world-war-z-02` | 38:30–40:00 | World War Z |
| `world-war-z-03` | 83:00–84:30 | World War Z |

The selection sheet reserves three scenes each from Black Mirror and Rick and Morty as holdout.
Their metadata and proposed intervals may be inspected for reservation, but their audio is not
prepared and their results are unavailable to this development batch. No holdout inference,
reference-based scoring or parameter choice occurs here.

The existing discovery report supplied candidates. Exact selected streams were re-probed before
preparation, and embedded English/Bulgarian text tracks were extracted locally for interval
inspection. Each new sample uses the existing `dataset-prepare` implementation: selected original
audio, full original subtitle backups with source timestamps, separate clip-relative references,
many-to-many temporal cue alignment, media/audio/subtitle hashes and extraction commands. The
original library is read only. Existing Groundhog Day 01/02 directories are not rewritten.
For later scenes from the same edition, optional `dataset-prepare --reference-cache /path/to/first-sample`
reuses hash-checked copies of its original full subtitle tracks, packet dumps and conversions. Media
hash, exact selected streams, container clock, split, extraction options and payload hashes must
match. Each scene still gets fresh audio, clip references and alignment; reviewed or clip-relative
references cannot supply this cache. The source sample and actual historical extraction commands
remain recorded. Omit the flag for the original extraction behavior.

Density counts all intersecting subtitle tokens, stripping display markup and retaining SDH text.
Cue coverage is the union of clipped cue spans divided by clip duration. These are selection
heuristics, not measurements of spoken words, quietness, accents, noise or speaker overlap.
Intended conditions require listening confirmation. Boundary-crossing cues need particular care:
intact subtitle text can include words outside the audible clip.

## Listening and reference revisions

Groundhog Day 01 and all ten newly prepared samples use `unverified_embedded` English references.
Groundhog Day 02 retains the already recorded `en.verbatim.v1.json` and its exact SHA256; its
documented disputed passage is not silently corrected. This iteration performs no new human
verification and does not infer reference quality from model agreement.

Use the generated local listening index at
`data/benchmarks/datasets/expanded-asr-20261128/reviews/index.html`. Each scene has an audio player,
cue playback buttons, editable text/times and a separate corrections download. It uses only local
files and does not write to the original reference. To create an additional sheet:

```bash
asr_sample="$PWD/data/benchmarks/datasets/samples/severance-01"
.venv/bin/python -m benchmarks asr-review \
  --sample "$asr_sample" \
  --reference "$asr_sample/references/clip.en.reference.json" \
  --output data/benchmarks/datasets/expanded-asr-20261128/reviews/severance-01-new
```

Open the printed HTML file locally. If the browser restricts local audio, listen separately with:

```bash
ffplay -nodisp -autoexit "$asr_sample/inference/asr/audio.wav"
```

Check all speech against audio, including repetitions, false starts, omissions and partial words at
clip boundaries. Remove non-dialogue SDH annotations from a verbatim transcription; preserve them
in the original subtitle reference. Add missing speech to the corrections JSON as separate segments
where appropriate. Mark genuinely unintelligible intervals as `[start,end]` pairs in clip-relative
seconds instead of guessing. The existing evaluator excludes whole intersecting timed segments;
it cannot provide word-accurate exclusion within a long segment. Untimed candidates with exclusions
are rejected rather than assigned invented timing, so resulting sample cohorts must be checked.

Download corrections to a local, Git-ignored directory, then record a **new** reference revision.
Set the reviewer and notes to actual review details. `--audio-checked` is an explicit human
declaration that every spoken word was checked; it must not be used merely because subtitles exist.

```bash
.venv/bin/python -m benchmarks dataset-review \
  --reference "$asr_sample/references/clip.en.reference.json" \
  --corrected data/benchmarks/datasets/expanded-asr-20261128/corrections/severance-01.json \
  --tier verified_verbatim --audio-checked --reviewer 'REVIEWER' \
  --notes 'Actual listening checks, corrections and remaining uncertainty' \
  --output "$asr_sample/references/en.verbatim.v1.json"
```

Use `human_reviewed_subtitle` without the verbatim declaration when review establishes subtitle
quality but does not establish a complete verbatim transcription. Choose a fresh versioned output
path on later corrections. Original embedded references and earlier reviewed versions remain intact.

Bind the explicit new revision in a **new selection file**, then create a new batch plan and state:

```bash
asr_work="$PWD/data/benchmarks/datasets/expanded-asr-20261128"
.venv/bin/python -m benchmarks asr-reference-bind \
  --selection "$asr_work/selection.json" --sample-id severance-01 \
  --reference "$asr_sample/references/en.verbatim.v1.json" \
  --output "$asr_work/selection.reviewed.v1.json"
```

Reference binding checks the selected audio hash and records the parent selection hash. The batch
keeps the exact reference path, file hash, revision and quality tier per sample. Changing a reference
does not require repeating compatible inference. Never substitute a latest reference or change an
existing selection/plan in place.

## Frozen batch and safe resume

The prepared configuration is local `batch-config.v2.json` in the same working directory. It records
absolute model/cache paths, inspected immutable Docker image IDs and resource guards. It uses
`simplesubgen:benchmark`, `simplesubgen-phase1:parakeet` and `simplesubgen-phase1:qwen-asr` assets
already present on this host; no image rebuild, download or new environment is needed for planning.
The earlier configuration file is retained; use the explicit v2 path below.

The five conditions are:

1. `whisper-v1`: Whisper Large V3 through the unchanged V1 adapter/settings.
2. `parakeet-control`: unchanged original-audio, fixed 30-second chunks without overlap.
3. `qwen-asr-control`: unchanged original-audio control without overlap.
4. `parakeet-fixed-midpoint`: fixed 30-second chunks, five-second overlap, midpoint ownership.
5. `parakeet-silence-midpoint`: silence-aware chunks, five-second overlap, midpoint ownership.

No enhancement, channel replacement, new decoding setting or reconciliation parameter search is
introduced. Model files, available repository/revision information, effective settings and audio,
original media, stream and timeline identities are recorded. Planning hashes model assets and reads
metadata; it does not load models or run GPU inference.

```bash
asr_work="$PWD/data/benchmarks/datasets/expanded-asr-20261128"
.venv/bin/python -m benchmarks asr-batch-plan \
  --selection "$asr_work/selection.json" --config "$asr_work/batch-config.v2.json" \
  --output "$asr_work/batch-plan.json"
.venv/bin/python -m benchmarks asr-batch-run \
  --plan "$asr_work/batch-plan.json" --state "$asr_work/batch-state.json"
```

Use a fresh plan/state name if these files already exist or code/configuration/reference revisions
have changed. The second command is a **preview**: it validates and binds exact compatible completed
runs and leaves missing jobs pending. It starts no containers, inference or CPU replay. Existing
Groundhog Day 02 controls and midpoint replays supply five completed cells; the remaining 55 cells
await review and execution. Repeating preview checks the same bindings without repeating successes.

Only after the review stopping point, the execution command is:

```bash
.venv/bin/python -m benchmarks asr-batch-run \
  --plan "$asr_work/batch-plan.json" --state "$asr_work/batch-state.json" --execute
```

This command is documented here and has **not** been run for this iteration. It runs sequentially
under one application-storage lock, validates immutable inputs/code/model assets and uses pinned
image IDs. Docker uses a private PID namespace, disabled networking, a read-only filesystem and read-only individual audio,
origin, model and code mounts. Whisper's symlinked HF weights are mounted from resolved asset files.
Only a dedicated output directory and temporary storage are writable. No reference, selection,
evaluation directory, parent dataset mount or original media mount enters inference. The scheduler,
production scanner and database are never started.

Guards retain at least 8 GiB host-available RAM, 2,048 MiB free VRAM and 10 GiB free output disk.
Each model container is capped at 16 GiB RAM, no additional swap and four CPUs. Missing compatible
midpoint candidates may be reconstructed from frozen raw Parakeet artifacts without GPU inference.
All failed attempts/logs remain available. Historical image IDs absent from old manifests stay null;
the current image tag is not evidence of a historical container identity.

Resume uses explicit job IDs, printed run IDs and manifest/transcript hashes. A failed attempt stops
the batch and is retained; invoking `--execute` again retries incomplete work and skips validated
successes. If the supervisor was interrupted, an exact completed printed run can be recovered.
An unresolved running attempt blocks automatic retry: inspect the named container and saved logs
before resolving it. No modification-time search or most-recent directory establishes a binding.

## Separate evaluation and evidence

The CPU evaluator runs after inference in its own process. Only this step reads English references:

```bash
.venv/bin/python -m benchmarks asr-batch-evaluate \
  --plan "$asr_work/batch-plan.json" --state "$asr_work/batch-state.json" \
  --output-root "$asr_work/evaluations"
```

Each invocation writes a new report directory and exact per-cell exports. Reports include raw and
normalized WER/CER, substitutions/deletions/insertions and reference unit counts; corpus rates are
summed edits divided by summed reference units. Aggregation separates all three reference tiers.
Only `verified_verbatim` supports verbatim ASR scores; distances against both other tiers are
explicitly approximate. Compare conditions on the same completed samples and reference revisions.
Per-sample deltas subtract the matching Parakeet control's rates; a displayed difference of
`-2.0833%` means a decrease of 2.0833 percentage points, not a relative percentage reduction.
Pending, failed and incompatible cells stay visible.

Runtime, model loading, process-tree RAM, process GPU memory and whole-device telemetry retain
their original measurement definitions. New batch containers leave process GPU memory null with
an explanation because GPU host process IDs cannot be matched reliably inside the private PID
namespace. Whole-device GPU memory measurements and reserve checks remain available. Historical process
GPU measurements are preserved. CPU replay time is separate from historical model inference;
missing measurements remain null with reasons. Native Parakeet words, V1 reading-adjusted Whisper
segments and Qwen's lack of acoustic word timing are distinguished explicitly. Chunk windows,
ownership rejections, duplicates and temporal conflicts aid seam inspection. Boundary **error scores**
remain unavailable without independently verified word timing: rejected hypotheses are not errors,
and subtitle cue timestamps do not establish word alignment.

The preparation validation report records actual checks and local artifact identities in
`data/benchmarks/datasets/expanded-asr-20261128/verification.json`. No new GPU measurements are
claimed. Re-scoring the five existing Groundhog Day 02 candidates validates integration, not
cross-title performance. Listening review and the 55 pending inference cells remain outstanding.

The [initial CPU-only batch report](../data/benchmarks/datasets/expanded-asr-20261128/evaluations/reports/20261128T203052-4bc99b490b18/report.md)
binds the five existing candidates to the frozen plan. Both midpoint reconstructions reproduce
3.75% normalized WER; Parakeet control is 5.8333%, Whisper 5.4167% and Qwen 6.6667%. All five use
the same existing Groundhog Day 02 reference revision. No other scene has an ASR score yet.

## Implementation verification

Added `benchmarks/asr_batch.py`, `asr_batch_reports.py`, `reference_review.py` and
`scene_selection.py`, with tests. Extended the benchmark CLI, dataset preparation/reference review
and benchmark-only telemetry; updated the plan and related guides. Production startup, processing,
configuration, media and subtitle publication are unchanged. Reconciliation itself is unchanged.

All **262 ordinary tests pass on Python 3.12.16 and Python 3.14.10**. Coverage includes exact batch
compatibility and resume, immutable reference revision binding, cached/fresh subtitle parity,
holdout rejection, reference-free container mounts, private-namespace telemetry and preserved
resource guards, weighted tier-separated scoring, missing evidence and failure exit status.
Changed source/tests pass Ruff, and full benchmark/test E4/E7/E9/F checks pass. Full default lint
retains 19 findings in unchanged earlier files (12 in benchmark code, seven in tests); exact results
and logs are recorded in the verification artifact.

All 31 files in the original Groundhog Day 01/02 sample directories and 48 earlier experiment,
reference and evaluation artifacts retain their hashes. All twelve prepared samples have exact
audio/reference identities and source-integrity checks. Preview was repeated: five successes stayed
bound, 55 remained pending and zero attempts ran. GPU execution of the newly prepared batch remains
deliberately untested at this stopping point.

## Full-length prerequisite

`benchmarks/reconciliation.py::_conflicts()` currently compares every native record with all
preceding records, giving quadratic complexity. **Before full-length inference**, restrict candidate
comparisons to overlapping chunks and relevant temporal intervals, preserving conflict semantics
and evidence. This is recorded as required work; no reconciliation redesign is made in this iteration.

Stop for selection/reference review before the GPU matrix. Holdout evaluation, production changes,
reference promotion by model consensus, commits and pushes are outside this iteration.
