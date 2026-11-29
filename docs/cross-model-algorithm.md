# Reference-independent phrase correspondence

`benchmarks.cross_model_alignment.align_pair()` compares two media-derived
`cross_model_hypothesis` objects. It reports where their ordered recognition text
can correspond. It does not identify spoken truth, repair either hypothesis or
choose a transcript. The module is pure Python, reads no files and imports no
reference evaluator, inference backend or model library.

The implemented methodology is `monotonic-phrase-v1`. Its fixed defaults were
chosen using synthetic examples, without embedded or corrected references:

| Setting | Default | Purpose |
| --- | ---: | --- |
| Maximum phrase length on each side | 3 tokens | Bounded one-to-many and many-to-many transitions |
| Maximum dynamic-programming cells | 250,000 | Abstain before allocating an oversized pair matrix |
| Temporal compatibility tolerance | 2 seconds | Permit modest disagreement between estimated interval bounds |
| Alternative incoming edges retained per selected state | 3 | Keep deterministic examples of equally optimal correspondences |
| Count of optimal paths | Capped at 1,000,000 | Signal ambiguity without enumerating the alignment lattice |

The algorithm requires exact equality of sample ID and input identity, including
audio hash, media hash, audio stream and source timeline offset. Different model
configurations may describe the same input. A pair records model families and
marks both Parakeet conditions as correlated hypotheses. It never counts votes.

## Text and evidence

Each token identifies an exact half-open character span in unchanged canonical
text. Token order remains recognition order. Punctuation, capitalization, original
text and raw-source links remain available; lexical comparison does not rewrite
the stored hypothesis. Every token must account for all lexical characters in
the canonical text, and every reported path covers every token exactly once.
The pair report retains the full canonical text on both sides, including opening
and closing punctuation outside lexical token spans.

Lexical keys use NFC and case folding, retain apostrophes and normalize curly
apostrophes to straight ones. Thus **we're / were**, **I'll / ill** and
**he'll / hell** are disagreements, rather than exact agreement. Compact keys
join adjacent token keys to propose tokenization correspondences such as
**notebook / note book**. A finite list of conventional contractions can establish
an alternative lexical representation, such as **can't / can not**. Expansion
requires an actual apostrophe, except the lexical form **cannot**. Ambiguous
apostrophe-s and apostrophe-d forms are not expanded. These aliases are explicitly flagged `lexical_alias_not_semantic_equivalence`
and establish possible correspondence; they do not verify recognition, grammar or meaning.

No subtitle annotation parser runs during alignment. No repetition is deleted.
No entity is corrected against another model, a vocabulary or a reference.

## Time remains evidence at its original precision

A transition is permitted when both supplied phrase bounds overlap within the
fixed tolerance, or when at least one side is genuinely unbounded. A phrase bound
is the union of its supplied token bounds; a partially untimed phrase cannot
constrain the unbounded portion. Temporal pruning precedes lexical edit work.

- Parakeet native words retain their estimated native word intervals.
- Whisper tokens retain the enclosing reading-duration-adjusted segment interval.
  That interval is coarse evidence, even when every token has the same bounds.
- Qwen tokens retain the enclosing audio chunk window. Their relative text order
  is available, but their positions inside that window are unknown.
- Unavailable timing remains unavailable.

The code never distributes words through an interval or generates word times.
Unions exported as audio seek intervals are explicitly uncertain review ranges.
Both clip-relative and original media offsets are included. Adjacent native intervals that
overlap or run backwards in recognition order are flagged. The original order
is retained, because reordering could destroy overlapping-speaker evidence.
Monotonic text alignment cannot resolve crossing turns.

## Deterministic bounded alignment

The dynamic program considers a left-only token, a right-only token, and every
permitted phrase-pair transition within the configured widths. Left-only and
right-only mean a gap relative to the other hypothesis; they do not establish
which model omitted speech or inserted an error.

Transition costs are fixed integers:

| Relationship | Cost |
| --- | --- |
| Exact lexical sequence agreement | `4 × (left length + right length − 2)` |
| Compact tokenization correspondence | `8 + grouping cost` |
| Conventional contraction correspondence | `12 + grouping cost` |
| Left-only or right-only token | `100` |
| Substitution candidate | `(70 + ceil(110 × character distance / maximum length)) × maximum token count + grouping cost` |

Character distance is ordinary Levenshtein distance on the compact lexical keys.
A multi-token substitution requires at least 0.6 character similarity and cannot
consume an exact first or last token anchor. It must also cost less than deleting
both phrases. Compact phrases over 120 characters are not subjected to character
edit work; exact and predefined equivalence checks remain possible. A one-token
substitution below 0.35 similarity is exported as unresolved, with its proposed
relationship recorded separately. These thresholds determine a review
correspondence, not transcript quality.

Equal-cost incoming edges are ordered by relationship, then total phrase width,
then left and right width. This gives reproducible display output. Optimal-path
counts and a bounded set of alternative incoming edges identify ambiguous
choices, including missing repeated occurrences. A selected display path is not
a selected transcript. Alternative edges are examples, rather than a complete
representation of every possible alignment. Regions reached through an ambiguous
prefix remain flagged, even where a later word agrees exactly.

The dynamic-programming cost is bounded by configured cells and squared phrase
width, with character work separately bounded by phrase length. The algorithm
still allocates a quadratic matrix for accepted pairs; it is not a streaming or
full-episode aligner. If the cell limit would be exceeded, it returns the complete
two inputs in one `bounded_unresolved` region, before phrase comparison or matrix
allocation. It does not silently truncate inputs, split at arbitrary boundaries or
produce a partial correspondence. A later full-episode design should introduce
reviewable time-window partitions with explicit boundary ambiguity.

## Region interpretation

Every region includes left and right token IDs, exact canonical character spans,
original text, raw evidence pointers, timing evidence, lexical similarity and the
relationship. Gaps are explicit. Weak or competing relationships carry uncertainty
and retained alternatives. Similarity always means correspondence evidence.

Canonical disagreement alone cannot distinguish recognition differences from
reconstruction effects. Raw records and ownership decisions are attached for
that review. A phrase found in rejected native records can be reported as an
available raw alternative; that observation does not prove that rejecting it was
wrong. A phrase absent from a model's raw records cannot be recovered merely by
changing ownership. Independent listening remains necessary to classify acoustic
correctness. No model agreement automatically changes a reference.

Potential later hypothesis selection requires a separate approved design,
reference-independent confidence calibration, explicit abstention and evaluation
against independently reviewed material. Nothing in this iteration implements
majority voting, an LLM correction step or production publication.

The saved synthetic runtime profile records the module hash at measurement time.
A subsequent validation-only refinement rejects unknown hypothesis schema
versions and labels lexical-alias uncertainty. Transition costs, bounds, temporal
tolerance and correspondence parameters remain identical. Runtime profiles and
analysis reports retain their respective exact source hashes.
