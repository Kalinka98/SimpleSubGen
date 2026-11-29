# Bulgarian AI-assisted reference integration

The five supplied Bulgarian correction exports are registered as a separate evaluation
cohort. Their quality tier remains `unverified_embedded`; `evaluation_provenance.cohort`
records `ai_assisted_text_review`, with human review, audio verification and verbatim
verification explicitly false. The existing three-tier contract is unchanged. This
compatibility tier does not describe the new text as untouched embedded subtitles:
parent identity, corrections, source and review method are recorded separately.

The originals, supplied exports, detailed review report, frozen English inputs and
historical runs remain unchanged. No translation/ASR inference, model download, holdout
access or production change is part of this integration.

## Validation and registration

Validation binds each correction to its advertised SHA256, original Bulgarian parent,
original reviewed English source, immutable English translation export and frozen units.
The preparation, English registration, selection, inventory and sample manifests establish
the media hash, selected audio/subtitle streams, source offset and clip duration.
All five extracted audio files were also rehashed read-only; this verifies bytes and
lineage, not speech or translation correctness. Source media were not opened.

The correction journal must account for exactly the changed/deleted original cues in
order. Surviving original cue IDs, timestamps and order remain identical; original text,
deletion reasons and English cue mappings are retained. Cue mappings express text-review
evidence, not newly verified acoustic alignment.

| Scene | Original | Modified | Unchanged | Removed | Result |
| --- | ---: | ---: | ---: | ---: | ---: |
| Groundhog Day 02 | 28 | 17 | 11 | 0 | 28 |
| Severance 01 | 17 | 15 | 0 | 2 | 15 |
| Severance 02 | 16 | 13 | 3 | 0 | 16 |
| The Hateful Eight 03 | 21 | 16 | 5 | 0 | 21 |
| World War Z 03 | 31 | 19 | 12 | 0 | 31 |
| Total | 113 | 80 | 31 | 2 | 111 |

All five correction hashes and the detailed review report hash match the supplied
verification manifest. Its `input_archive_sha256` is retained as a declaration: no archive
was supplied in that directory, so archive bytes have not been verified.

Registered cohort:
[`ai-assisted-references-20261129T173018-e069ca66beb9/report.json`](../data/benchmarks/phase32-20261129/ai-assisted-references-20261129T173018-e069ca66beb9/report.json).
Its sibling manifest pins all five new reference artifacts and every registration input.
Original embedded reference identities remain alongside the proposed corrections.
The [audio lineage check](../data/benchmarks/phase32-20261129/audio-lineage-verification.json)
records the five actual audio hashes and unchanged source metadata.

## Unresolved source limits

Groundhog Day 02 cue `c000791` at 56.406–59.158 seconds remains disputed: frozen English
says **“And I ate fudge. Yuck!”**, while prior evidence raised **“hate fudge.”** The proposed
Bulgarian follows the supplied English reading. Neither this text review nor its lexical
score resolves the sound. Any listening-based resolution requires new English/Bulgarian
revisions and newly prepared dependent translation inputs; the existing inputs remain frozen.

World War Z 03 cue `c000936` at 89.625–90 seconds crosses the clip boundary. The frozen
English ends with **“I have ”**; its incomplete predicate does not establish the intended
meaning. The proposed Bulgarian continuation is provisional. Preserve the original cue,
clipping evidence and review note, and avoid definitive correctness grading of that fragment.
Do not complete the English sentence automatically or silently trim cue text.

Severance 01's two deleted Bulgarian cues are journaled scope proposals: on-screen welcome
text and a final clipped cue with no corresponding frozen English words. Deletion records
do not prove acoustic silence or that the original subtitle was wrong. All surviving display
times are preserved, but restored longer text has not been validated for final readability.

## Evaluation policy

Existing candidates receive separate lexical comparisons against the original embedded
and proposed AI-assisted cohorts. chrF++ and BLEU are supplementary overlap measurements,
not accuracy labels or model-selection rules. Original embedded markup, condensation,
on-screen text, clipped cues and correction scope changes can affect the difference between
cohorts. The report retains this confounding rather than treating improvement against a
new reference as proven translation improvement.

Per-scene measurements reuse the historical evaluator's whole-scene pair policy and
SacreBLEU signatures. Corpus summaries keep reference cohort and quality tier separate,
use one pair per scene, and never average sentence BLEU. The corpus BLEU configuration
uses `effective_order=False`; the historical per-scene evaluator retains
`effective_order=True`. No cue alignment is fabricated. Current candidates expose source
unit envelopes, not target subtitle timings, so target readability/synchronization scores
remain unavailable.

Source-based semantic review is a separately frozen, qualitative assessment. The assessor
read the eight English units and all three candidates without reading either Bulgarian
reference, correction notes or terminology lists. It covers all 24 candidate units and
binds their job/run/unit IDs, English/source ownership, raw output, candidate hashes and
configuration. Faithful natural alternatives are accepted despite lexical differences.

This assessment is explicitly a fallible current-assistant AI text judgment, with visible
model labels. It is neither human bilingual adjudication nor an audio check, calibrated
semantic score or independent learned metric. No semantic model was loaded. No numerical
overall quality score, corrected translation, winner or production model selection is
generated. The separate rubric examines fidelity, omissions/additions, negation, temporal
and participant relationships, entities/terminology, grammar/naturalness and uncertainty.

The [source-first semantic report](../data/benchmarks/phase32-20261129/semantic-assessment-20261129T172637-dd56ed9ebb1c/report.md)
finds meaning concerns beyond lexical overlap: a changed two-hour viewing relationship,
inappropriate context-sensitive senses of the procedure's name, subject/number shifts,
technical modifier problems and malformed basement descriptions. It also accepts alternative
wording for invitations and recognizes preserved negative constraints. Findings cover one
scene only and do not establish general model rankings.

## Existing candidate results

The [immutable paired report](../data/benchmarks/phase32-20261129/translation-cohort-evaluation-20261129T173401-11a674a525b4/report.json)
contains three candidates, six reference comparisons and the exact frozen semantic attachment.
The other twenty-seven planned jobs remain unexecuted. All results below are Severance 01
whole-scene lexical overlap, with both Bulgarian reference cohorts explicitly unverified:

| Condition | Embedded chrF++ | AI-assisted chrF++ | Embedded BLEU | AI-assisted BLEU |
| --- | ---: | ---: | ---: | ---: |
| NLLB sentences | 38.0736 | 50.7342 | 8.6230 | 20.5678 |
| TranslateGemma sentences | 37.1728 | 46.3929 | 4.5899 | 10.6962 |
| EuroLLM sentences | 37.8345 | 53.2073 | 6.1508 | 23.1861 |

These differences measure reference changes for identical saved candidates. Formatting,
removed on-screen/clipped cues, restored dialogue and lexical choices all affect them.
The source-based review documents actual meaning concerns separately. Neither this single
scene nor exact agreement with proposed wording establishes a model winner.

## CPU-only commands

From the repository root, registration creates a fresh immutable cohort directory:

```bash
PLAN="$PWD/data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/report.json"

.venv/bin/python -m benchmarks translation-register-ai-references \
  --plan "$PLAN" \
  --review-directory data/benchmarks/phase3-20261129/manual/ai-assisted \
  --output-root data/benchmarks/phase32-20261129
```

Use the existing cohort and execution state for reproducible evaluation. The existing
isolated evaluation environment already supplies SacreBLEU 2.5.1; no installation or
download was needed:

```bash
COHORT="$PWD/data/benchmarks/phase32-20261129/ai-assisted-references-20261129T173018-e069ca66beb9/report.json"
STATE="$PWD/data/benchmarks/phase31-20261129/translation-execution-20261129T171355-3d8bccafcee5/state.json"
SEMANTIC="$PWD/data/benchmarks/phase32-20261129/semantic-assessment-20261129T172637-dd56ed9ebb1c/report.json"

data/benchmarks/evaluation-env/bin/python -m benchmarks translation-cohort-evaluate \
  --plan "$PLAN" --state "$STATE" --cohort "$COHORT" \
  --semantic-assessment "$SEMANTIC" \
  --output-root data/benchmarks/phase32-20261129
```

The evaluator consumes exact completed state bindings and hashes, with no newest-run or
modification-time selection. It reports pending jobs without executing them or modifying
state. The optional semantic attachment must exactly cover the selected candidate/source
identities; an older assessment cannot silently attach to new outputs. Omit that option
for a later lexical-only report, then prepare a separately declared source-based assessment
for additional candidates. Every invocation writes a new report and output manifest.

## Reference isolation

All Bulgarian reference text, review notes, terminology decisions, correction exports and
semantic assessments remain in ignored local evaluation storage. No reference-derived
glossary or prompt is created. All thirty frozen translation commands still mount only
their exact English transcript and unit files, benchmark code, model cache and dedicated
output directory. They do not mount the preparation parent, manual review folder or Phase 3.2
evaluation storage. The compatibility/registration/evaluation modules are inert until their
explicit CPU-only commands are invoked.

The existing Gemma/EuroLLM daemon receipts confirm those mounts and offline networking;
NLLB retains its documented unavailable daemon observation and successful pinned-command/
worker evidence. This integration launches no container, including any additional smoke job.

## Validation results

The ordinary suite passes **565 tests on Python 3.12.16** and **565 on Python 3.14.10**.
Five paired-evaluation tests also pass in the existing isolated SacreBLEU environment.
Ruff (`E4,E7,E9,F`) and `git diff --check` pass. New regression coverage includes correction
and report tampering, parent/source/audio/media/stream/interval mismatches, cue timing and
deletion journals, unchanged quality tiers, preservation of original bytes, corrected
aggregate text, exact paired cohorts, unexecuted jobs, output isolation and complete
semantic unit identity/ownership. The semantic attachment rejects unrelated declared
inputs before opening them and rejects scores, corrected text or human/audio claims.

The [integration verification record](../data/benchmarks/phase32-20261129/integration-verification.json)
confirms **84 pre-existing artifacts remain byte-for-byte unchanged**, including supplied
review exports, original English/Bulgarian references, frozen inputs, historical run files,
execution state and prior reports. It pins the new cohort, evaluation, source-first
assessment, audio verification, test logs and all thirty unchanged inference mount contracts.
All new data remain excluded from Git. No commits or pushes were made.

The English source must remain the basis for semantic judgment. A lower lexical score for
a faithful, natural alternative is not an error; exact imitation of this AI-assisted
reference is not an optimization objective. Human bilingual/audio review remains outstanding.
