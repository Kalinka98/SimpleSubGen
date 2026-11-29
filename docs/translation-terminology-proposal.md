# Source-only terminology consistency proposal

Terminology handling should be a separate future experimental condition, with the existing
unglossed bounded-dialogue jobs as its control. This proposal does not change prompts, decoding,
frozen English, generated Bulgarian, or reference artifacts. It authorizes no model execution.

Build a small source-side term ledger from the frozen English dialogue only. Each candidate term
retains its exact spelling, capitalization, source spans, unit IDs, repeated occurrences and
surrounding English sentences. Mark why it is a candidate: repeated unusual noun, proper name,
title, technical expression, abbreviation or ambiguous common word. Capitalization and repetition
are clues, not proof that an item is a name or has one fixed sense. Record uncertainty and distinct
possible senses instead of selecting a meaning solely because it is familiar.

The ledger contains no Bulgarian reference wording, expected translations, AI-assisted
corrections, review notes or reference-derived glossary. Keep reference registration and semantic
assessment artifacts outside preparation and inference. A source-only ledger should be generated
by an explicit allowlist of English inputs, with hashes and an audited schema; do not give a
future extractor access to the bilingual dataset parent directory.

For unfamiliar names and fictional vocabulary, a future prompt condition can request stable
identification and preservation rather than confident replacement with a familiar ordinary word.
Allow a consistent transliteration or an unchanged source spelling when the meaning is unresolved.
This is a fallback to assess for naturalness, not a requirement that every name remain in Latin
script. Inflection, titles, grammatical agreement and context-dependent senses can legitimately
change surface form. Do not silently expand an abbreviation or invent a person's relationships,
profession or attributes. Source context can constrain a referent without establishing an
official Bulgarian terminology choice.

Keep three potential interventions distinct so their effects can be measured:

1. Source-only recurrence reminders: supply a bounded list of repeated English forms and their
   English contexts, with no preferred Bulgarian realization.
2. Explicit uncertainty/preservation instructions: ask that unknown names and terms retain
   identity instead of being replaced by a guessed familiar concept.
3. A target realization ledger produced from candidate output alone: record a proposed Bulgarian
   rendering after the first occurrence and review consistency at later occurrences. This creates
   propagation risk and therefore requires a separate condition and reset boundaries; it must not
   silently become part of the first two conditions.

None should be combined into the initial bounded-group control. Do not copy the observed
development-scene corrections into a prompt or use model agreement as a glossary truth source.
If a terminology condition is later approved, freeze its source ledger and prompt bytes before
execution, retain the unchanged English ownership and common units, record any native token-budget
impact, and use the same models, caches, images and resource guards as its control. Fail explicitly
if extra context exceeds a token budget; do not truncate owned dialogue.

Consistency screening can associate a repeated source term with nearby target phrases using a
reviewable alignment, retaining uncertain correspondences. Different Bulgarian forms produce a
review signal, not an error verdict: synonyms and morphology may be faithful, while a consistently
wrong term remains wrong. A lexical detector cannot reliably recover term translations or decide
their meanings. Reviewers should inspect source sense, entity identity, omitted qualifications,
unsupported substitutions and natural Bulgarian separately. Accept faithful alternatives rather
than maximizing similarity to either Bulgarian reference cohort.

Evaluate a future condition with source-based blinded bilingual review where feasible, plus
paired lexical diagnostics and explicit ambiguous-source notes. Measure consistency and semantic
faithfulness separately; do not create an aggregate score that rewards the same wrong term at
every occurrence. The small development set can expose failures but cannot establish broad
terminology accuracy. Holdout evaluation remains reserved for a later approved stage.
