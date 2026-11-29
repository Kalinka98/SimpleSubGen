# Phase 4.0 — Subtitle reconstruction foundation

EuroLLM 9B NF4 bounded groups are adopted as the provisional English-to-Bulgarian primary
for the supervised development pilot. Production behavior is unchanged.

The three saved-output scenes now have inspectable English/source-timing ledgers, Bulgarian
phrase drafts, correspondence evidence and reversible display formatting. All **2,645 target
characters across seven groups and 134 phrase drafts** are preserved exactly once in their
original per-unit order. No translation was regenerated, corrected, shortened or selected.

The deterministic baseline is insufficient to time these real scenes: **all 134 cue times remain
unresolved**. Cross-script names and anchor-poor dialogue provide no decisive written anchors.
This is a practical limit, not a successful timing result. The drafts retain source audio seek
windows, and their reports expose the complete text for inspection. No group envelope becomes a
subtitle cue; reading speed, duration and inter-cue gap checks remain unavailable for these drafts.

## Saved-output pilot

The pilot uses this exact
[refinement preparation](../data/benchmarks/phase33-20261129/translation-refinement-20261129T193252-a0c424f4e701/report.json)
and [completed execution state](../data/benchmarks/phase33-20261129/translation-execution-20261129T193302-76e19cb78dff/state.json).
The runner validates the plan manifest, full state job set, each completed binding, candidate
hash, frozen English/unit identity, model/configuration and observed NF4/FP16 precision. It
reuses existing prepared-translation identity checks. No modification time or latest-run lookup
establishes a relationship. Saved image/receipt evidence remains distinct from host code hashes.

The final [pilot report](../data/benchmarks/phase40-20261129/subtitle-reconstruction-20261129T204820-573ed9e4bdbb/report.md)
and [structured index](../data/benchmarks/phase40-20261129/subtitle-reconstruction-20261129T204820-573ed9e4bdbb/report.json)
link all three scene JSON/Markdown pairs and pin their hashes:

| Scene | Exact saved EuroLLM run | Groups | Source / target phrases | Target characters | Line overflow drafts |
| --- | --- | ---: | ---: | ---: | ---: |
| [Groundhog Day 02](../data/benchmarks/phase40-20261129/subtitle-reconstruction-20261129T204820-573ed9e4bdbb/groundhog-day-02.md) | `20261129T200147-4dce3638a7a5` | 3 | 63 / 66 | 1142 | 1 |
| [Severance 01](../data/benchmarks/phase40-20261129/subtitle-reconstruction-20261129T204820-573ed9e4bdbb/severance-01.md) | `20261129T200459-386bb8ad7cad` | 2 | 15 / 17 | 599 | 0 |
| [The Hateful Eight 03](../data/benchmarks/phase40-20261129/subtitle-reconstruction-20261129T204820-573ed9e4bdbb/the-hateful-eight-03.md) | `20261129T200827-d9016a5cc619` | 2 | 51 / 51 | 904 | 0 |

The Hateful Eight's matching phrase counts do not produce semantic links. Punctuation counts
are structural observations only. Each group retains an explicit unresolved many-to-many
region containing the unlinked source/target phrases; it does not silently pair them by index.

The reports show English phrases, original recognition IDs/records, exact canonical spans,
typed timing, Bulgarian draft text, target spans, relationship status, uncertainty and line
lengths. JSON retains the complete original translation/frozen/source documents and raw outputs.
Display formatting lives in a separate `display` object referencing the unchanged core
`reconstruction_id`; its edit ledger restores every original substring, including whitespace.
Target offsets are half-open Python Unicode character offsets in the specified translation
unit's `/text` field. Independent translated units are never joined with invented separators.

## Correspondence and timing behavior

`benchmarks/subtitle_reconstruction.py` is a pure CPU function with explicitly supplied documents.
It performs no file access, inference, reference lookup or glossary lookup. The thin pilot loader
provides only saved system translations and their dedicated frozen English inputs. Original
reviewed English is consulted by the existing identity adapter for lineage validation; no Bulgarian
reference, correction or semantic review is an alignment input. A separate integrity audit hashes
historical files as bytes without decoding or passing reference/review content to either algorithm.

The baseline partitions exact text at candidate sentence/clause punctuation boundaries. Common
abbreviations, initials and digit syntax receive conservative boundary handling. These are
orthographic heuristics, not a syntactic parser, speaker detector or pause detector. Fragments and
repetitions are retained. Candidate phrase boundaries do not assert final subtitle suitability.

Unique exact written numbers and Unicode-normalized name-like spellings propose anchor edges.
No transliteration, bilingual dictionary or name identity is guessed. Connected anchor components
support one-to-one, one-to-many, many-to-one and many-to-many relations. Repeated anchors remain
ambiguous, crossings remain explicit, and unmatched/anchor-poor regions remain unresolved.
Monotonic order is used only when anchor evidence supports it. Every edge is correspondence
evidence requiring review, not proof of translation correctness. No count matching, majority
voting, automatic hypothesis choice or reference-derived phrase repair occurs.

Timing remains typed evidence:

| Type | Preserved meaning |
| --- | --- |
| `native_word` | Parakeet native estimated source word interval; not independently verified |
| `adjusted_segment` | Whisper reading-duration-adjusted source segment, not word timing |
| `subtitle_cue` | Reviewed source subtitle display bounds, not an acoustic speech boundary |
| `chunk_window` | Qwen ordered text inside a known audio chunk; seeking only |
| `future_forced_alignment` | Explicitly supplied future estimate with distinct provenance; no aligner executed here |

A draft time requires a unique noncrossing anchor relationship, sufficient consistent source
record scope and valid clip-relative temporal evidence. Multiple target phrases sharing a coarse
source interval remain untimed. Missing records, partial/clipped records, unsupported provenance,
nonmonotonic or overlapping intervals and ambiguous/crossing links block timing. Raw evidence is
preserved when a candidate time is withdrawn. No source/target word timestamps or character-weighted
proportional durations are manufactured. Audio lineage, source timeline offset and navigation bounds
remain separate from draft display timing. Publication eligibility is always false.

## Reversible formatting and inspection

`benchmarks/subtitle_formatting.py` normalizes display whitespace and chooses line breaks through
separate reversible operations. It preserves complete words, repetitions, punctuation and original
raw text. Adjacent capitalized names receive a spelling-based break penalty where alternatives
exist; this is not named-entity understanding. Unsatisfiable constraints produce complete overflowing
lines and diagnostics. They never delete text or invoke translation condensation.

| Configurable policy | Initial value | Status |
| --- | ---: | --- |
| Maximum lines | 2 | Experimental display policy |
| Preferred maximum line length | 42 characters | Overflow reported, complete text retained |
| Preferred reading speed | 17 characters/second | Only assessed with defensible draft duration |
| Reading speed warning | 20 characters/second | Only assessed with defensible draft duration |
| Minimum duration | 1 second | Provisional diagnostic, not a validated timing constraint |
| Maximum duration | 7 seconds | Provisional diagnostic, not a validated timing constraint |
| Minimum inter-cue gap | 0.08 seconds | Provisional diagnostic; no retiming or silence inference |

CPS uses normalized display text including spaces and punctuation. Unknown timing yields `null`
with a reason, not zero or a passing score. Line-length diagnostics are available independently.
The one Groundhog Day overflow remains intact. Passing content coverage and line checks does not
establish semantic fidelity, complete source dialogue coverage or subtitle synchronization.

Open a scene Markdown report in the IDE, compare its English and Bulgarian rows, and follow the
linked JSON for exact provenance. Each owned group supplies a quoted `ffplay` command for listening
to the original selected local audio. Commands seek within the existing sample; they are not run by
the reconstruction workflow. Source audio/media remain unchanged. The report navigation envelope
must not be copied into SRT timing. This iteration uses reports and the existing audio artifacts
rather than adding another editor or permitting translation edits.

## Alignment feasibility and next experiment

The [scoped local capability inventory](local-alignment-feasibility.md) inspected explicit model
cache roots, small configuration metadata, package metadata and checked-in environment recipes.
No dedicated multilingual embedding/alignment checkpoint was discovered in those locations.
Cached translation/ASR generators and installed Transformers do not establish alignment readiness.
No model was loaded, executed, downloaded or rehashed for that inventory.

The next focused experiment should first test a pinned multilingual sentence representation as a
coarse correspondence diagnostic with frozen English and saved generated Bulgarian, displaced-pair
controls, repetitions/omissions, native token-limit checks and explicit abstention. The inventory
proposes LaBSE as a candidate requiring separate acquisition/runtime approval; it is not available
for offline execution in the inspected caches. Word ownership then requires a separately evaluated
word aligner such as the documented SimAlign/awesome-align approaches, reversible subword/word-to-
character mapping and many-to-many links. Similarity scores cannot establish semantic truth or
word timing. Keep Bulgarian references, corrections, review notes and holdout data out of those
inputs. Do not tune thresholds to reproduce the known translation-error review.

Acoustic source alignment is another distinct future stage. Better source word timing alone will
not solve English-to-Bulgarian correspondence. Cross-language phrase evidence, source timing and
readability each need validation; none can substitute for the others.

## Separate source-only terminology prototype

The independent [terminology ledger](../data/benchmarks/phase40-20261129/source-terminology-5ab2e87b78a4109fc3d9/report.json)
uses all five frozen English development transcripts. It contains 134 source records, 133 distinct
normalized candidate keys, 219 scene/candidate rows and 461 exact occurrences. It preserves every
selected key's case variants and occurrences, exact character/record spans, surrounding English
context, selection evidence and uncertainty.

Generic capitalization, digit, acronym and recurrence heuristics produce broad candidates.
Recurrence requires at least four letters and two occurrences; familiarity is explicitly unknown.
Sentence initials and common words can be false positives, and multiword names can be fragmented.
No scene-specific error vocabulary or preferred Bulgarian forms are hardcoded. No model output,
Bulgarian reference, correction or prior error review is read by the ledger builder. It supplies
no translated glossary, modifies no prompt and is not an input to reconstruction. Its deterministic
content-addressed path rejects overwrites; use another output root to reproduce it.

## Commands and validation

The commands are CPU-only and consume exact saved identities. They do not launch Docker or models:

```bash
PLAN="data/benchmarks/phase33-20261129/translation-refinement-20261129T193252-a0c424f4e701/report.json"
STATE="data/benchmarks/phase33-20261129/translation-execution-20261129T193302-76e19cb78dff/state.json"

# Creates a new immutable three-scene report revision.
.venv/bin/python -m benchmarks subtitle-reconstruct-pilot \
  --plan "$PLAN" --state "$STATE" --output-root data/benchmarks/phase40-20261129

# Optional display policy overrides; no cue timing changes.
.venv/bin/python -m benchmarks subtitle-reconstruct-pilot \
  --plan "$PLAN" --state "$STATE" --sample-id severance-01 \
  --max-lines 2 --max-line-chars 42 --preferred-cps 17 --warning-cps 20 \
  --min-duration-seconds 1 --max-duration-seconds 7 --min-gap-seconds 0.08 \
  --output-root data/benchmarks/phase40-20261129

# Reproduce the source-only ledger in separate storage; existing ledger is retained.
.venv/bin/python -m benchmarks source-terminology-prepare \
  --plan "$PLAN" --output-root data/benchmarks/phase40-20261129/terminology-reproduction

.venv/bin/python -m unittest discover -s tests
python -m unittest discover -s tests
```

The full ordinary CPU suite passes **677 tests on Python 3.12 and Python 3.14**.
Focused cases cover Unicode/whitespace coverage, raw evidence, many-to-many/count-mismatched/
reordered/unmatched/repeated phrase relationships, missing/invalid/shared timing, overlap and
nonmonotonic intervals, long names/words, reversible line formatting, unsatisfiable constraints,
determinism, immutable run binding, source-only occurrence completeness and reference isolation.
Ruff (`E4,E7,E9,F`) and `git diff --check` pass. The final verification record separately checks
original hashes, new manifests, all pilot target spans/formatting restoration and terminology spans.
The [verification record](../data/benchmarks/phase40-20261129/phase40-verification.json) confirms
all **698 protected historical files** retain their hashes, the exact three saved runs and
candidate identities remain unchanged, all 134 phrase drafts restore the original target text,
and all 461 terminology occurrences have exact source/context spans. The first development
pilot revision is preserved separately; this document pins the final revision produced after
timing-provenance validation was strengthened.

Stop for review. No additional GPU inference, downloads, terminology-conditioned inference,
automatic correction, production integration, media-side subtitle publication, commits or pushes.
