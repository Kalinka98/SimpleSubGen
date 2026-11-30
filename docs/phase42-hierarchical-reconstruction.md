# Phase 4.2 — Hierarchical phrase correspondence and source timing

The new experimental policy substantially increases inspectable subtitle coverage
while preserving all saved English and Bulgarian text. Original source display
intervals time **3,939/4,432 target characters (88.88%)**; supplied-text acoustic
estimates time **3,605/4,432 (81.34%)**. Every scene remains partial. These figures
measure content accounting, not synchronization accuracy or translation quality.

The [paired comparison](../data/benchmarks/phase42-20261130/hierarchical-subtitle-pilot-20261130T061028-f27290a0e368/report.md)
and [complete index](../data/benchmarks/phase42-20261130/hierarchical-subtitle-pilot-20261130T061028-f27290a0e368/report.json)
bind all four conditions to the same eleven saved EuroLLM groups, five scenes,
frozen English sources, translation candidates and audio hashes. Baselines reuse
their historical artifacts. No new translation, ASR, embedding inference or
checkpoint acquisition occurred.

## Correspondence policy and preserved evidence

[The pure correspondence function](../benchmarks/hierarchical_alignment.py)
implements `hierarchical-phrase-correspondence-v1`. A bounded monotonic dynamic
program retains the best three complete paths over the existing orthographic
phrase partitions. Each transition owns at most three contiguous phrases per
side; explicit source-only and target-only transitions retain omissions and gaps.
Inputs are limited to 128 phrases and 512 saved whitespace words per side. Local
word-order changes can occur inside a supported span without changing target
order or pretending that every phrase pair has an identical lexical relationship.

Mutual ArgMax supplies primary anchors; IterMax-only evidence is supplementary
and weighted at 0.25. They share the same mBERT embeddings and are correlated.
Saved subword cosine values below 0.25 are ignored; values below 0.45 are
downweighted. Distant links are downweighted when both normalized distance exceeds
0.35 and scaled word distance exceeds four. Support requires a local nonweak
Mutual anchor and an anchor in every owned phrase. A fixed span penalty discourages
large mergers from isolated links. Original matrices and links are never edited.

The complete configuration is in each proposal, with SHA-256
`f87906d6e2d79ef7f804c856367632f0e407736653cc19e909db336d286c0d81`.
These engineering bounds were frozen before inspecting the independent judgments
or their evaluation. They have not been tuned against references or labels.

Each proposal retains exact original text, phrase IDs, unit-local and canonical
source character spans, target spans, original word/subword anchors, ignored or
downweighted links with reasons, local reorder evidence, unlinked words inside
supported phrases, competing paths, scores and ambiguity. Scores rank
correspondence hypotheses; they are not correctness probabilities.

Across the eleven groups, the selected paths contain 179 supported regions,
five source-only and five target-only regions. Supported correspondence covers
4,366 target characters before timing and ambiguity guards. Entire unsupported
phrases remain gaps; unlinked words inside supported enclosing phrases can receive
provisional enclosing timing. Neither case automatically changes translation text
or establishes whether source speech was actually omitted.

## Independent phrase assessment

A separate agent saw only the unchanged English/system-Bulgarian phrase packet,
without algorithms, scores, timings, prior judgments or Bulgarian reference
material. Its separately frozen [judgments](../data/benchmarks/phase42-20261130/phrase-judgments-20261130T055516Z-phrase_judgments42/report.md)
cover twenty regions across all eleven groups: 191 source and 204 target phrases,
210 sure and one additional possible edge. They include repetitions, local
reordering, differing phrase counts, grammatical realization, an uncertain fragment
and a clipped source-only tail. Intended correspondence can be labeled even where
the translation is semantically wrong; semantic correctness is a different task.

Generation completed and its configuration, source snapshots and predictions were
frozen before evaluation. A separate binding verifies exact equality of all
original phrase inputs before joining predictions to the evaluation packet.
[The evaluator](../benchmarks/phrase_evaluation.py) never participates in generation.

| Policy | Phrase precision | Sure-edge recall | F1 | False edges |
| --- | ---: | ---: | ---: | ---: |
| Existing Mutual reconstruction | 39.88% | 95.24% | 56.22% | 303 |
| Existing IterMax reconstruction | 17.64% | 99.05% | 29.94% | 976 |
| Hierarchical proposals | 92.96% | 94.29% | 93.62% | 15 |

The [evaluation report](../data/benchmarks/phase42-20261130/phrase-evaluation-20261130T061054Z-d0da8af4caf4/report.md)
and [full scores](../data/benchmarks/phase42-20261130/phrase-evaluation-20261130T061054Z-d0da8af4caf4/report.json)
include paired region deltas, explicit null decisions, excluded/cross-region edges,
ambiguity and exact identities. Supported many-to-many regions expand to their
Cartesian phrase edges; broad baseline components therefore incur many false
edges under this convention. These are **phrase-region scores**, not the earlier
Phase 4.1 word-link scores. All methods own the full phrase scope, including gaps;
that ownership coverage is not accuracy.

The additional strict variant drops ambiguous proposals: hierarchical precision
98.91%, recall 86.67%, F1 92.39%. Subtitle timing independently abstains on those
ambiguous regions. This sensitivity view does not replace the primary score.
The labels are selected AI text-only judgments, with possible same-family bias,
no human/audio validation and no independent rater replication. The result supports
further inspection rather than a calibrated accuracy or production claim.

## Separate display and acoustic timing conditions

[The new timing policy](../benchmarks/hierarchical_subtitles.py),
`hierarchical-subtitle-timing-v2`, consumes the same proposals in two conditions:

- **Source display:** whole provenance-validated reviewed English subtitle display
  intervals. They are coarse display edges, without source word measurements.
- **Source acoustic:** native Whisper forced-alignment word estimates for the exact
  frozen English and matching audio. Target word timestamps remain unavailable.

The authorized Groundhog Day 02 feasibility run passed runtime and resource checks.
The remaining four scenes then ran sequentially with the identical worker and
configuration. Actual runtime was CUDA FP16, stable-ts-whisperless 2.19.1,
faster-whisper 1.2.1 and the existing pinned Large V3 checkpoint. No transcription
or translation entry point was used. Read-only exact-file mounts, offline Docker,
16 GiB memory limits, CPU limits and live GPU/RAM/disk guards all passed.

[The acoustic report](phase42-source-acoustic-timing.md) provides exact image,
checkpoint and imported-library identities, all five actual runs, native word
records, token evidence and telemetry. All 3,520 nonwhitespace source characters
map to native word spans. Zero-duration, suspicious and disputed records remain
intact. This mapping does not prove that every supplied word was spoken. Low-level
token/frame paths and per-token posteriors were discarded upstream and were not
captured; the separate token ledger records explicit nulls rather than fabricated
token times. Original native token IDs and word probabilities remain available.

Exact lexical blocks compare the estimates with saved Parakeet native timings.
Median absolute start differences are 0.152–0.280 seconds and end differences
0.140–0.260 seconds across ten scene/condition comparisons. Repetitions and
suspicious intervals are excluded explicitly. This measures method agreement,
not independently verified acoustic accuracy; the Parakeet conditions are correlated.

Timing abstains on ambiguous paths, entire unsupported target phrases, clipped
source records, unavailable or suspicious lexical boundaries and conflicting
intervals. Interior unaligned words can remain inside an explicitly provisional
enclosing phrase interval, with all native uncertainty preserved. The `ate`/`hate`
dispute and World War Z's incomplete final `I have ` are unchanged.

## Readability and coverage comparison

Neighboring phrases sharing exact source evidence first display together. A
separate fixed readability pass considers at most three adjacent supported timing
cues inside one owned group. It joins only if complete text fits two 42-character
lines, the enclosing source interval is at most seven seconds, consecutive source
interval gaps are 0–250 ms, and measured short-duration, high-CPS or orthographic
fragment violations decrease without creating another violation. Already
satisfactory neighbors remain separate. The gap is not inferred silence.

Every join records parent cue IDs, original intervals and its enclosing interval.
Native word records are unchanged. Joins cannot bridge unresolved text, reverse
time, allocate durations proportionally, infer speakers, condense dialogue or
extend bounds beyond existing evidence. A phrase that cannot be defensibly split
keeps its full text and explicit line/speed/duration violations.

| Condition | Timed chars / 4,432 | Coverage | Change vs Mutual | Timed cues | Line overflows | >20 CPS | Duration violations |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Existing Mutual | 836 | 18.86% | 0 pp | 34 | 0 | 2 | 1 |
| Existing IterMax | 756 | 17.06% | -1.81 pp | 21 | 0 | 2 | 0 |
| Hierarchical + source display | 3,939 | 88.88% | +70.01 pp | 106 | 3 | 11 | 1 |
| Hierarchical + source acoustic | 3,605 | 81.34% | +62.48 pp | 108 | 2 | 13 | 20 |

Relative to IterMax, the new conditions add 71.82 and 64.28 percentage points.
The comparison index records each cue's CPS, line lengths, duration, unresolved
reasons and source provenance. All exported conditions have zero overlaps and
nonmonotonic intervals. Counts are descriptive: the new conditions display far
more content than the sparse baselines and retain genuine unsatisfied constraints.

| Scene | Total target chars | Display timed | Acoustic timed | Display / acoustic timed cues |
| --- | ---: | ---: | ---: | ---: |
| Groundhog Day 02 | 1,142 | 1,081 | 976 | 28 / 31 |
| Severance 01 | 599 | 506 | 438 | 9 / 8 |
| Severance 02 | 819 | 813 | 763 | 16 / 15 |
| The Hateful Eight 03 | 904 | 774 | 717 | 27 / 29 |
| World War Z 03 | 968 | 765 | 711 | 26 / 25 |

Display timing leaves 493 unresolved characters; acoustic timing leaves 827.
All 4,432 characters remain exactly once in each complete original-order ledger,
including every unresolved substring outside the SRT. The acoustic condition is
more granular but suffers short/zero/suspicious intervals. It does not supersede
the coarse display condition on accuracy grounds.

The preserved initial timing-v1 run had 59 acoustic duration violations and
31 cues above 20 CPS. The fixed v2 bounded joins reduce these to twenty and
thirteen without changing timed-character coverage. This was a label-free
readability refinement; neither phrase parameters nor translations changed.

Saved embedding inference is reused: its Phase 4.1 execution was 2.452 seconds
loading, 2.667 seconds pair work and 997 MB process peak RSS. No such work repeats
here. The new CPU comparison took 3.137 seconds before serialization/finalization,
including 0.584 seconds for all eleven DP proposals; process high-water RSS was
96,555,008 bytes. These are wall time and Linux process measurements, not GPU
allocation or process-tree memory. Acoustic loading was 2.31–2.46 seconds per
scene and alignment 1.63–1.88 seconds, with approximately 3.80 GB worker peak RSS.
Whole-device used/free GPU memory is sampled separately; application GPU allocation
is unavailable. Recorded host acoustic wall times exclude untimed fingerprinting.

## Playback, artifacts and reproduction

Ten new `.experimental.srt` files have mandatory `.coverage.json`, full scene JSON
and `.inspect.sh` companions in the comparison directory. The scripts play the
existing clip audio with a black video, Cyrillic subtitles and a visible partial
coverage banner. No original media or media-side subtitles are written.

```sh
drafts=data/benchmarks/phase42-20261130/hierarchical-subtitle-pilot-20261130T061028-f27290a0e368
sh "$drafts/groundhog-day-02.hierarchical_source_display.inspect.sh"
sh "$drafts/severance-01.hierarchical_source_display.inspect.sh"
sh "$drafts/severance-02.hierarchical_source_display.inspect.sh"
sh "$drafts/the-hateful-eight-03.hierarchical_source_display.inspect.sh"
sh "$drafts/world-war-z-03.hierarchical_source_display.inspect.sh"
# Replace source_display with source_acoustic for the separate timing condition.
```

[Playback validation](../data/benchmarks/phase42-20261130/draft-validation-20261130T061219-46061c16a09a/report.json)
confirms exact FFprobe cue counts and FFmpeg audio/video/subtitle decoding for all
ten new drafts. Actual supported Cyrillic cues and partial-coverage banners were
rendered and visually inspected in both conditions. This verifies playback
construction, not listening or synchronization quality. An earlier preview-selection
script failure is retained separately; it changed no inputs or subtitles.

Completed model work should be reused. Optional CPU-only reconstruction creates
a fresh immutable revision without consulting judgments or Bulgarian references:

```sh
phase41=data/benchmarks/phase41-20261129
phase42=data/benchmarks/phase42-20261130
.venv/bin/python -m benchmarks phrase-reconstruction \
  --alignment-report "$phase41/multilingual-alignment-20261129T221356-3993972bb684/report.json" \
  --baseline-report "$phase41/aligned-subtitle-drafts-20261129T221515-5b2d4ca6ac0c/report.json" \
  --acoustic-index "$phase42/forced-alignment-index-20261130T0601/report.json" \
  --output-root "$phase42"

# Evaluation is separate; this explicit binding names the already frozen predictions.
.venv/bin/python -m benchmarks phrase-evaluate \
  --input-packet "$phase42/phrase-judgment-inputs.json" \
  --judgments "$phase42/phrase-judgments-20261130T055516Z-phrase_judgments42/report.json" \
  --predictions "$phase42/phrase-evaluation-binding-20261130T061049-0b2f12d8c105/predictions.json" \
  --output-root "$phase42"
```

Source snapshots and manifests distinguish executed code from later host edits.
The acoustic span audit explicitly corrects a Severance 02 scalar count of 609
to 607 nonwhitespace characters; original records and reports remain immutable.
The original worker snapshots bind the code that ran, before that reporting fix.

## Validation and stopping point

Focused synthetic tests cover deterministic bounded paths, repetitions, reorder,
weak/distant evidence, gaps, ambiguity, exact hashes/spans/ownership, display and
acoustic provenance, zero/invalid/clipped intervals, readability joins, native
record preservation, evaluator scope/versioning, reference isolation, separate
outputs and lazy CLI contracts. Ordinary tests load no model or reference data.

Both `.venv/bin/python -m unittest discover -s tests` (Python 3.12) and
`python -m unittest discover -s tests` (Python 3.14) discover 872 cases:
**870 pass and two existing opt-in model parity cases are skipped**. The 95 new
tests all pass. Scoped Ruff E4/E7/E9/F and `git diff --check` also pass.
The [preservation audit](../data/benchmarks/phase42-20261130/preservation-after.json)
verifies all 926 protected historical files, all five sample-audio hashes, current
frozen judgments and the new run manifests. Preservation checks hash reference
bytes in a separate CPU process and supply no text to generation or inference.

Review the partial drafts and flagged source boundaries before considering a
larger pilot. Remaining work includes human/audio timing checks, better handling
of coarse or suspicious phrase bounds and defensible splits for long cues. Low-level
token/frame evidence would require a separately authorized capture experiment.
No additional model or automatic correction is justified by these metrics alone.

Stop for review before full episodes, new ASR/translation, terminology-conditioned
inference or production integration. No holdout access, downloads, reference edits,
historical overwrites, commits or pushes are included.
