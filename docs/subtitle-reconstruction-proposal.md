# Subtitle reconstruction after bounded translation

This is a design proposal, with no implementation, alignment inference or publication.
Translated dialogue groups remain semantic ownership units. Their source timing envelopes
provide coarse constraints and seek locations; they must not become published subtitle cues.

## Immutable inputs and timing evidence

Use each frozen English unit, exact owned character span, original source-record identities,
raw translated text and its original target character spans. Preserve the translation byte
identity and keep the correspondence graph, readability decisions and final cue artifacts as
separate revisions. Evaluation references and terminology corrections are not inputs to this
process. Every final character must trace to one saved target translation; reconstruction
does not repair omissions, add a response, paraphrase or remove repetitions.

Timing has an explicit evidence tier. Parakeet native word timestamps identify estimated
source-word intervals. Whisper reading-duration-adjusted segments and English subtitle cues
provide segment/display bounds. Qwen ordered text inside a chunk provides a coarse window.
These evidence types cannot be exchanged silently. The present bounded experiment has source
subtitle envelopes and no acoustic word alignment. No target word timestamps have been measured.

A future source-audio alignment stage can add word-level evidence if its language, audio
identity, transcript scope and failure behavior are validated. It must retain disputed,
unmatched and overlapping words rather than forcing every word into the timeline. Native
recognition times and forced-alignment estimates remain different provenance. No such model
execution is authorized by this proposal.

## Phrase correspondence graph

Represent correspondence as a graph of source phrases and target character spans. Edges
can connect several source words/cues to several target phrases, with method, confidence
limitations and explicit gaps. Retain named-entity changes, negation, clauses, discourse
particles, repetitions and source/target-only nodes as evidence. An absent counterpart is
an unresolved relationship, not permission to delete content or invent timing.

Initial correspondence should favor sentence/clause structure, lexical anchors and verified
source ownership. Any later bilingual aligner must be an independently measured component.
Text similarity can propose correspondence but does not prove meaning or timing. A single
source cue can contribute to multiple target cues, and a target clause can span several source
cues. The graph must support these many-to-many relations without duplicating owned text.

Target-language order is authoritative. Keep Bulgarian text in its generated order even when
the source/target graph contains local crossings. Merge neighboring target components when
crossing edges prevent a reliable chronological split; do not sort Bulgarian words by English
word time. Preserve noncontiguous source anchors and mark their uncertain temporal envelope.
Unanchored function words may attach to an adjacent phrase as a declared alignment hypothesis,
with review evidence. Their individual word times remain unavailable.

## Cue candidates and readability

Propose target splits at complete phrases, punctuation and syntactic boundaries. Build an
ordered partition of target character spans, retaining every character exactly once. Display
line breaks are a separate reversible view, with a lossless mapping back to the original
target string. Avoid splitting a name, compact noun phrase, contraction, negation or idiom
when alternatives exist. Do not infer speaker names or insert speaker changes without explicit
source evidence.

Candidate timing derives from source phrase anchors and their uncertainty intervals. Cues
must follow target reading order and fit the relevant speech interval without creating
unsupported word-level precision. Overlapping speech stays explicitly uncertain. Pauses can
influence a boundary only when measured acoustically; subtitle gaps alone do not establish
silence. Prevent a character-length allocator from assigning uniform durations across a group.

Reuse the existing evaluator's experimental readability diagnostics: two lines, a 42-character
line flag, characters-per-second checks at 17 and 20, nonpositive durations and overlaps.
These are initial local test thresholds, not a claim that one rule fits every scene or viewer.
Report the actual values and chosen configuration. Duration limits, minimum gaps and safe
time extensions should be calibrated separately against timing evidence and reading review.

If a faithful phrase is too long, first reconsider adjacent phrase grouping and the available
validated time. Preserve the complete text and report an unsatisfied readability constraint
when it cannot fit. Do not summarize, drop words, slow an unrelated cue or extend beyond
supported speech merely to obtain a passing score. Translation condensation requires a separate,
explicitly authorized experiment with its own semantic evaluation.

## Uncertainty and publication gate

Store possible start/end intervals and their evidence separately from any draft display time.
Missing word-level evidence can support an inspectable draft and audio seek controls, but it
cannot justify precise automatic publication. Unresolved crossings, large source/target gaps,
unmapped content, overlap or excessive reading speed require review or a new alignment stage.
Group start/end copied onto a long target paragraph must fail the publication gate.

Before any future publication, require separately reviewed semantic acceptability as well as
complete target-content accounting, immutable translation
identity, traceable source anchors, validated timing scope, readable cue boundaries and explicit
resolution of blocking uncertainties. Test cue monotonicity, valid durations and exact target
coverage independently of semantic correctness. Keep SRT serialization separate and publish only
after an approved timing/readability pilot. Until then, outputs remain local experimental
artifacts under application storage, with no media-side subtitle writes.

The next reconstruction experiment should use a few development scenes with dense dialogue,
long reordered clauses and short exchanges. Compare graph-based phrase mapping with manually
reviewed timing, report alignment gaps and reading constraints, and preserve all translated
content. Independent holdout evaluation remains reserved for a later authorized stage.
