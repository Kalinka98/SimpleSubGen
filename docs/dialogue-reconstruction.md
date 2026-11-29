# Experimental dialogue reconstruction

`benchmarks/dialogue.py` groups an explicit English source without translating or
correcting it. Recognition evidence, translation ownership and final display cues
are separate objects. This is an experimental benchmark module; production and
the previous `benchmarks/units.py` implementation are unchanged.

The starting source is the frozen reviewed English reference for each selected
development scene. This isolates grouping from recognition errors. Saved
Whisper, Parakeet and Qwen transcripts or Phase 2 hypothesis exports can also be
adapted without loading a model or reading evaluation references alongside ASR.
The ASR adapters accept only media-derived `asr_v1` or `asr_experimental`
provenance. The loader opens exactly the supplied artifact, with no recursive
artifact, media, cache or reference lookup.

## Representation and ownership

`load_dialogue(Path(...))` returns a versioned `dialogue_document`. Its
`source_artifact` fingerprints the exact input bytes and path. `source_identity`
retains audio/media identities, candidate/run/model/configuration identities
where available, and the existing reference quality tier. `original_document`
and `recognition_evidence` preserve the original raw text, native records,
reconstruction decisions, token evidence and rejected alternatives. These are
provenance, not correctness judgments.

For ASR the canonical string is the artifact's unchanged authoritative text.
For reviewed references it is the original cue texts joined, in original order,
with one explicitly documented separator space. Original cue text, whitespace,
timestamps, spelling, repetitions, annotations and boundary-crossing text remain
available unchanged. No formatting normalization or dialogue-only filtering is
applied. A reference tier is never promoted.

`recognition_units` preserve exact source records, JSON pointers, mapped canonical
character spans, source chunk identities and original timing kinds. Unmappable
records are retained and marked unresolved. `ownership_tokens` are exact
whitespace-delimited canonical substrings with character spans; they are not
model tokenizer outputs. Saved native/model token evidence remains separate.
For Phase 2 hypotheses, exact saved canonical-token spans link to their existing
raw pointers, chunk indices and within-model ownership decisions. A surface-word
match never invents a missing raw link. The original transcript's segment view
is retained separately from its native word view for the explicit segment
baseline. If Qwen has no original source segments, this baseline retains one
whole canonical input rather than treating audio chunk windows as dialogue units.

`reconstruct_dialogue(document, strategy="sentences", max_chars=1200,
max_seconds=45.0, gap_seconds=1.5, context_units=1)` returns a
`dialogue_reconstruction`. `translation_units` have Python-owned deterministic
IDs, an `owned_char_span`, exact current text, source-record/token spans and
original temporal evidence. Joining current unit texts reproduces every
canonical character exactly, including separators and whitespace. The units
partition the canonical string with no gap or overlap. Original source records
can legitimately appear in multiple units with different owned character spans.

Every `start`/`end` is an envelope of available original evidence, explicitly
labelled `source_bounds_only`. It is suitable for seeking and inspection, not
translated subtitle alignment. Splitting a sentence within a coarse source
segment retains that parent's uncertain interval; it does not distribute time
across words. `final_subtitle_cues` is `null` with an explicit reason.

## Strategies and evidence limits

| Strategy | Existing `units.py` behavior | Experimental dialogue representation |
| --- | --- | --- |
| `segments` | One original cue per unit; source text stripped and joined | Explicit segment baseline; original cue text and separator ownership retained; no native-word default for the other strategies |
| `sentences` | Join whole cues until cue-final punctuation or a cue timing gap/bound | Sentence punctuation can split inside a cue; adjacent incomplete clauses join; exact source spans retain provenance |
| `blocks` | Join whole cues until cue timing gap or input bounds | Join dialogue until character bounds, genuine native-word pause/duration evidence or an explicit speaker turn |
| `context` | Sentence groups plus neighboring cues; model returns mapping IDs in JSON | Same owned sentence units as `sentences`; neighboring text has context-only unit IDs and no source ownership; Python associates per-unit output |

Sentence punctuation is a deterministic heuristic, with common English titles,
initials and decimal punctuation protected. It does not prove sentence meaning.
No name spelling, repeated phrase, contraction, negation or annotation is
corrected or removed. Existing `speaker_id`/`speaker` evidence can create a turn
barrier. Speaker names in subtitle text, alternating dashes, voices and model
agreement do not create speaker identities.

Only mapped native word records can support pause/duration boundaries. Parakeet
native estimates remain estimates. Whisper V1 timestamps are reading-duration-
adjusted segment intervals. Qwen text has ordered audio chunk windows without
word timing. Subtitle cue gaps, Whisper adjusted gaps and Qwen chunk gaps do not
become acoustic pauses. Coarse and untimed sources use character bounds rather
than a fabricated word-based duration limit.

The character limit splits at whitespace-token boundaries and retains an
indivisible oversized token intact with a diagnostic. The explicit original
segment baseline also retains oversized cues rather than changing its input
membership. It can therefore exceed the screening limit; adapter token-budget
checks must still reject an infeasible input rather than truncate it. Sentence
and block grouping do not automatically turn source segments or native words
into translation units.

Context is bounded independently: complete neighboring units are admitted
nearest first, alternating previous/following, until the character budget is
exhausted. Omitted neighbors and their IDs are recorded. `previous_text`,
`next_text` and `context_unit_ids` never change current `text` or its ownership.
The translation adapter must translate only current text once. No model-generated
JSON identifier is needed for this Python-owned per-unit association. Neighboring
context can still influence a translation incorrectly, which requires human
evaluation.

## Using the pure API

```python
from pathlib import Path
from benchmarks.dialogue import load_dialogue, reconstruct_dialogue

source = load_dialogue(Path("/absolute/path/to/frozen-English-source.json"))
sentences = reconstruct_dialogue(source, "sentences", max_chars=1200)
blocks = reconstruct_dialogue(source, "blocks", max_chars=1200)
context = reconstruct_dialogue(source, "context", max_chars=1200, context_units=1)
assert "".join(unit["text"] for unit in sentences["translation_units"]) == source["canonical_text"]
```

The integrated Phase 3 preparation command produces immutable demonstrations and
English-only inference projections. Keep full reference provenance and bilingual
review artifacts outside inference mounts. A projection includes current English
unit text and permitted English context, exact ownership IDs/spans and an opaque
source hash; it excludes Bulgarian text and reference/correction paths.

The actual Groundhog Day 02 compatibility demonstrations are:

| Saved hypothesis | Immutable dialogue artifact | Canonical characters | Sentence units | Original timing evidence |
| --- | --- | ---: | ---: | --- |
| Whisper V1 | [dialogue.json](../data/benchmarks/phase3-20261129/dialogue/20261129T110907-624036a48f05/dialogue.json) | 1,076 | 18 | Adjusted segments; no word timestamps |
| Parakeet control | [dialogue.json](../data/benchmarks/phase3-20261129/dialogue/20261129T110907-13322aa790bf/dialogue.json) | 1,136 | 48 | 231 existing native word records, native segments and chunk windows |
| Qwen control | [dialogue.json](../data/benchmarks/phase3-20261129/dialogue/20261129T110907-5fec8b83f12f/dialogue.json) | 1,133 | 49 | Chunk windows; no word timestamps |

Their manifest hashes, original source objects, canonical text, contiguous owned
character spans and exact provenance substrings were checked against the frozen
inputs. No new word timestamp appears in a translation unit. All three retain
`final_subtitle_cues: null`, `inference_performed: false` and
`subtitle_cues_produced: false`.

Reproduce a fresh immutable Whisper demonstration from the repository root:

```bash
.venv/bin/python -m benchmarks dialogue-reconstruct \
  --source data/benchmarks/cross-model-20261129/analyses/20261129T043635-59aa625846f2/samples/groundhog-day-02/whisper-v1.evidence.json \
  --strategy sentences \
  --max-chars 1200 --max-seconds 45 --gap-seconds 1.5 --context-units 1 \
  --output-root data/benchmarks/phase3-20261129
```

Use `parakeet-control.evidence.json` or `qwen-asr-control.evidence.json` in the
same explicit sample directory for the other saved hypotheses. The command
performs reconstruction only and creates a new output directory on each call.

The prepared reviewed-English projections are under
[inference-inputs](../data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/inference-inputs).
All twenty frozen grouping artifacts were checked for exact current-text
coverage, transcript SHA binding and context-only neighbor ownership.

| Scene | Canonical characters | Segment baseline units | Sentence units | Block units | Context focus units |
| --- | ---: | ---: | ---: | ---: | ---: |
| Groundhog Day 02 | 1,119 | 31 | 44 | 1 | 44 |
| Severance 01 | 605 | 15 | 8 | 1 | 8 |
| Severance 02 | 744 | 16 | 17 | 1 | 17 |
| The Hateful Eight 03 | 892 | 40 | 39 | 1 | 39 |
| World War Z 03 | 957 | 32 | 31 | 1 | 31 |

The reviewed sources have no native word pause evidence and each entire scene
fits the 1,200-character bound, so the block strategy produces one unit per
scene. The 45-second native-word duration limit is not applied to subtitle cue
display times. These broad dialogue blocks remain subject to the adapter's
native token budget, without truncation. No translation was executed.

## Validation and later work

Focused tests cover exact source identity, raw/native reconstruction evidence,
character/token provenance, cue-internal sentences, abbreviations/contractions,
repetitions, entity spelling, incomplete clauses, explicit speaker turns, native
pauses/duration bounds, coarse/untimed timing, context ownership, oversize tokens,
determinism, no source mutation and reference isolation.

All 48 frozen Phase 2 development hypothesis artifacts were additionally loaded
read-only, checked against their frozen report hashes and adapted with all four
strategies: 192 successful lossless adaptations, without reference lookup or
output writes. Groundhog Day 02 sentence grouping produces 18 Whisper units,
48 Parakeet control units, 48 Parakeet silence-midpoint units and 49 Qwen units.
These counts describe grouping differences, not translation quality or a model
ranking. The 23 focused tests pass on Python 3.12 and 3.14.

The implementation does not choose between ASR hypotheses, recover missing words,
solve overlapping speakers, infer acoustic silence, remove music or guarantee
semantic sentence boundaries. Grouping parameters are fixed engineering defaults,
not tuned against Bulgarian references. Translation quality, contextual effects,
model token limits and final display segmentation remain separate experiments.
