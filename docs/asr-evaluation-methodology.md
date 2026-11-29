# Versioned ASR evaluation and error analysis

The development matrix contains 60 saved conditions across 12 samples. This iteration evaluates
those existing transcripts on CPU and inspects the original raw recognition evidence for Groundhog
Day 01, Severance 01 and World War Z 01. It does not run inference or reconciliation. Historical
reports remain independent evidence; the new scores do not replace the previous official scores.

The [new paired comparison report](../data/benchmarks/datasets/methodology-20261129/reports/20261129T040757-a04d3a501dc2/report.md)
and [complete JSON evidence](../data/benchmarks/datasets/methodology-20261129/reports/20261129T040757-a04d3a501dc2/report.json)
contain **60 successful CPU-only evaluations and 60 exact legacy metric matches**. Each match
includes raw/normalized WER/CER and edit counts, rather than rounded percentages alone.

## Observed comparisons

These are approximate normalized WER percentages against the three unchanged embedded references.
Each cell shows legacy → dialogue methodology; reference quality remains unverified.

| Condition | Groundhog Day 01 | Severance 01 | World War Z 01 |
| --- | ---: | ---: | ---: |
| Whisper V1 | 86.00 → 92.63 | 39.01 → 9.73 | 36.57 → 25.00 |
| Parakeet control | 64.00 → 67.37 | 36.88 → 7.08 | 55.22 → 47.32 |
| Qwen control | 19.00 → 21.05 | 35.46 → 5.31 | 48.51 → 38.39 |
| Parakeet fixed midpoint | 68.00 → 71.58 | 36.88 → 7.08 | 55.97 → 48.21 |
| Parakeet silence midpoint | 68.00 → 71.58 | 36.88 → 7.08 | 55.97 → 48.21 |

Normalized reference word counts change from 100→95, 141→113 and 134→112 respectively. The
Severance and World War Z results reproduce the exploratory figures at two decimal places using
the explicit conservative parser. Groundhog's higher distance follows a changed reference and
denominator; no recognition was rerun. Its singing coverage remains unresolved.

Weighted approximate corpus scores below include only `unverified_embedded` references. The
Groundhog exclusion is diagnostic: eleven approximate scenes become ten, while the independent
verified Groundhog Day 02 comparison stays in its own partition. Each WER/CER pair is normalized.

| Condition | Legacy, 11 scenes WER / CER | Dialogue, 11 scenes WER / CER | Dialogue without Groundhog 01, 10 scenes WER / CER |
| --- | ---: | ---: | ---: |
| Whisper V1 | 20.15 / 16.91 | 17.31 / 14.60 | 13.36 / 10.57 |
| Parakeet control | 20.31 / 16.21 | 17.31 / 13.49 | 14.69 / 11.64 |
| Qwen control | 17.25 / 14.73 | 14.17 / 11.89 | 13.80 / 11.53 |
| Parakeet fixed midpoint | 20.15 / 16.44 | 17.21 / 13.87 | 14.36 / 11.58 |
| Parakeet silence midpoint | 20.15 / 16.52 | 17.16 / 14.05 | 14.30 / 11.54 |

Whisper and Qwen's numerical WER ordering reverses when Groundhog 01 is excluded. This illustrates
sensitivity to reference coverage and cohort composition; it does not justify choosing a model.
The full report includes both methodologies, raw scores and edit counts for both diagnostic cohorts.

The sole verified-verbatim scene, Groundhog Day 02, is unchanged by normalization:

| Condition | Normalized WER | Normalized CER |
| --- | ---: | ---: |
| Whisper V1 | 5.42 | 3.69 |
| Parakeet control | 5.83 | 3.50 |
| Qwen control | 6.67 | 3.50 |
| Parakeet fixed midpoint | 3.75 | 2.46 |
| Parakeet silence midpoint | 3.75 | 2.37 |

These five comparisons do not establish generalization across titles. The eleven other scenes
need independent audio review before they support verified acoustic accuracy claims.

## Methodology contract

`legacy-v1` remains the default for `benchmark-evaluate` and the existing `asr-batch-evaluate`.
It passes the same evaluation text to the unchanged lexical scorer, including formatting and SDH
text. Existing unintelligible-interval exclusions retain their previous behavior. Raw metrics use
whitespace-separated words and original characters; normalized metrics use NFC, case folding,
punctuation-to-space and collapsed whitespace. The latter still splits contractions at punctuation.

`dialogue-v1` is separately selectable for ASR-only scoring. It applies the same rules to reference
and hypothesis before that lexical scorer:

- Remove recognized `i`, `b`, `u`, `s`, `strike` and bounded `font` formatting; convert `br` to a
  line break. Decode exactly recognized, terminated HTML entities once. Retain unknown markup and
  decoded tag-like text with uncertainty rather than interpreting arbitrary HTML recursively.
- Separate bracketed honorific names and an explicit speaker registry: `GERRY`, `KARIN`, `HELLY`,
  `MAN`, `WOMAN`, `BOY`, `GIRL`, `NARRATOR`, `ANNOUNCER`, `OFFICER`, `DISPATCHER`. Names were
  identified as subtitle labels during inspection; this registry does not verify speakers or audio.
  Unknown uppercase colon prefixes remain text and are flagged. It is not a generic name detector.
- Separate bounded recognized SDH events and explicit quoted music-playback descriptions. Each
  records acoustic uncertainty. Retain unknown, nested, unbalanced and oversized annotations for
  review. Remove music glyphs while retaining lyric text and flagging unknown singing coverage.
- Normalize line wrapping and whitespace. Preserve punctuation, apostrophes, repeated words and
  false starts before lexical scoring. Do not remove repeated words by model agreement.

Every transformation records original raw content and character span, replacement, rule,
uncertainty, cue ID, available clip/source timestamps and sequence number. Per-unit original and
transformed text remains in the audit. Candidate cue IDs/native times are null when absent; no
word timing is invented. Explicit document text takes precedence when timed segments do not
contain the complete text; segment transformations then remain diagnostic evidence.

Complete boundary-crossing cue text is retained and flagged. A subtitle interval cannot tell us
which words were spoken inside the selected audio. Normalization never promotes a reference tier
or infers speech, silence, lyric correctness, hallucinations or missing speech from captions alone.
For `dialogue-v1`, “raw” WER/CER means parser output before lexical normalization, rather than
the unprocessed subtitle. Subtitle timing/readability and repetition diagnostics continue to use
the original candidate segments/text; the report identifies that scope.

The methodology ID, ruleset version and implementation hashes freeze the scoring definition.
Further rule changes require a new methodology ID and a fresh report. This is a bounded English
subtitle convention parser; unknown conventions can remain as approximate scoring noise.

## CPU-only reproduction

Use the explicitly bound completed plan/state and full historical report. This command never calls
the batch inference executor, loads a model or starts Docker:

```bash
.venv/bin/python -m benchmarks asr-methodology-evaluate \
  --plan data/benchmarks/datasets/expanded-asr-20261128/batch-plan.v2.json \
  --state data/benchmarks/datasets/expanded-asr-20261128/batch-state.v2.json \
  --legacy-report data/benchmarks/datasets/expanded-asr-20261128/evaluations/reports/20261129T034136-df8ac99a4d1f/report.json \
  --output-root data/benchmarks/datasets/methodology-20261129
```

Every invocation creates a unique directory under `reports/`, containing `report.json`, `report.md`
and 60 paired per-job evaluation envelopes. It binds the exact plan/state/report hashes, transcript
and reference hashes, sample/job/model/configuration identities and evaluator source hashes. The
legacy metric dictionary must match both the old report and its hashed per-job envelope exactly;
a mismatch is preserved as a failed cell and yields a nonzero CLI exit. Output locations inside
historical report, reference or inference directories are rejected. No “latest run” lookup is used.

The JSON exports contain raw/normalized WER/CER, S/D/I counts, original/transformed reference and
hypothesis word counts, per-scene audits, paired deltas and weighted corpus metrics. Corpus rates
divide summed edit counts by summed reference units within each condition and reference tier.
Original inference loading/runtime, resource telemetry, native timing and chunk diagnostics are
copied from the explicitly matched historical evidence; CPU evaluation does not remeasure inference.

Groundhog Day 02 is the sole existing `verified_verbatim` reference. The other eleven scenes remain
`unverified_embedded`. Their approximate distances are reported separately. Including/excluding
Groundhog Day 01 is diagnostic sensitivity analysis, not a model selection cohort or tuning result.

## Error analysis and listening review

The [three-scene taxonomy and cross-model alignment proposal](asr-error-analysis.md) links exact
candidate/raw-chunk/reference evidence. It covers formatting, incomplete references, singing,
names, substitutions, phrase omissions, chunk-boundary recognition differences and reconciliation
failures. No confirmed reconciliation failure was found in these three scenes. World War Z's
middle overlapping chunk contains only nine raw native words and midpoint ownership retains all
nine: missing phrases there were absent before reconciliation.

The proposed cross-model analysis keeps every alternative, uncertainty and raw-to-canonical trace.
It uses compatible temporal bounds and many-to-many phrase alignment without references, automatic
selection or majority voting. Implementation remains deferred. The quadratic `_conflicts()` scan
remains a required optimization before full-length inference; reconciliation is unchanged here.

Open the new [local review index](../data/benchmarks/datasets/methodology-20261129/reviews/index.html).
Each page plays the existing local sample audio and supports editing, adding a cue at the playhead,
deleting a cue and downloading a separate corrections JSON. The download preserves the parent
reference hash, source cue identities/deletions and added cue identities. It does not write a
reference or declare a quality tier. Existing listening pages are unchanged.

After human listening, save the downloaded corrections inside a new local directory and explicitly
record a new reference version, for example:

```bash
.venv/bin/python -m benchmarks dataset-review \
  --reference data/benchmarks/datasets/samples/severance-01/references/clip.en.reference.json \
  --corrected data/benchmarks/datasets/methodology-20261129/manual/severance-01.corrections.v1.json \
  --tier verified_verbatim --audio-checked --reviewer 'Reviewer name' \
  --notes 'Every spoken word checked; boundary cues and unintelligible intervals reviewed' \
  --output data/benchmarks/datasets/methodology-20261129/manual/severance-01.verbatim.v1.json
```

Use `human_reviewed_subtitle` when only the subtitle has been reviewed. Declare `verified_verbatim`
only after checking every spoken word against audio, including songs or an explicitly documented
scope. The command refuses an existing output and mismatched parent hash. Keep downloaded
corrections themselves as provenance. Do not bind a new reference to the old immutable plan/state;
a later evaluation against reviewed text needs an explicit new selection/plan revision.

Audio/reference data, raw outputs and generated reports remain local under ignored `data/` storage.
References were available only to this CPU evaluation/review process; inference and reconciliation
were not invoked, and no inference mount or input contract was changed. Holdout data remains unused.

## Validation and stopping point

All **310 ordinary tests pass on Python 3.12.16 and 3.14.10**, including HTML/entities, explicit and
ambiguous labels, SDH, malformed annotations, contractions, repetitions, full boundary cue text,
methodology selection, immutable paired exports and exact legacy reproduction. The review test
executes the generated JavaScript under Node with a small DOM fixture to exercise add/delete,
sorted corrections export, parent/cue provenance and invalid timing validation. No test is skipped
in these runs. Changed-file Ruff and repository-wide benchmark/test E4/E7/E9/F checks pass;
`git diff --check` passes.

Local logs: [Python 3.12](../data/benchmarks/datasets/methodology-20261129/tests-python312-final.log),
[Python 3.14](../data/benchmarks/datasets/methodology-20261129/tests-python314-final.log),
[changed-file lint](../data/benchmarks/datasets/methodology-20261129/lint-changed-final.log) and
[focused lint](../data/benchmarks/datasets/methodology-20261129/lint-focused.log). Initial full-suite
logs are also retained: one fixture assumed arbitrary `MARK:` removal and was corrected to the
registered `ANNOUNCER:` label before the final successful runs. No parser rules changed after
matrix evaluation began.

The [preservation and report verification](../data/benchmarks/datasets/methodology-20261129/verification.json)
confirms all 862 snapshotted historical files retain their SHA256 hashes, all 60 new envelopes
retain their recorded hashes, all original timing/telemetry evidence matches and all reference
tiers remain unchanged. Twenty independently checked corpus groups use the correct summed
denominators and edit counts. The 21 model assets retain their size/mtime/ctime snapshots; weights
were not loaded or freshly rehashed. Their frozen expected hashes remain in the preservation
snapshot. Source media was not opened; review uses existing extracted sample audio.

Changed files are the benchmark CLI/evaluator/review modules; new dialogue normalization and paired
report modules; their five test files; this guide, the error-analysis document and `PLAN.md`.
No production modules, inference parameters or reconciliation algorithms changed. Stop here for
review; no GPU inference, holdout tuning, commit or push has been performed.
