# Phase 5.1 Italian correspondence review

This is an AI text-only diagnostic of the exact fresh pilot
`data/benchmarks/phase50-20261130/italian-fresh-whisper-20261130T105325-d1c8eceb967e/report.json`.
All four generated translation units and all thirteen unresolved primary regions were inspected against their frozen Italian source, all three retained paths per unit, and the saved native timing records. No audio was listened to, no human or verified Italian reference was available, and model identities were visible. No Bulgarian reference text, correction exports, holdout input, or new inference was used. This review establishes correspondence hypotheses; it does not establish spoken-word accuracy or translation correctness.

The machine-readable diagnostic supplied to the Phase 5.1 integration task contains exact input hashes, every retained region, native word IDs and flags, anchor diagnostics, and full source/target text. Its initial diagnostic file is `/tmp/phase51-correspondence-diagnosis.json`, SHA256 `4ab8ac170435e505f4a7f68aa799313e719d8e0ff20c241081036dabb04fe82f`; the integrating runner should preserve its contents in the new immutable experiment directory. The diagnostic script is a temporary analysis aid, not a new benchmark framework.

## What the retained paths establish

The coarse source partition is the central problem. Source phrase 4 of `u000001` contains 87 characters spanning `che stupido`, a farewell, a name, a greeting, `Sì`, `Grazie`, and `Tranquillissimo`. Its native envelope is 4.760–16.020 seconds. Source phrase 3 of `u000002` contains 280 characters from `non preoccupatevi` through `corona`, with native envelope 33.700–53.400 seconds. These intervals cannot serve as ordinary readable cues.

Every currently ambiguous primary region has a target-only gap in at least one retained path. There are no cases here where *all* retained paths contain only supported internal partitions of the same enclosing region. A permissive envelope that hides those gaps would change the evidence standard. When supported, the alternative paths use the same coarse source phrase, so there are no competing **non-null** native source envelopes with different start/end values in these thirteen regions. The disagreement is frequently correspondence versus no defensible correspondence, rather than two independently defensible temporal intervals.

A target-only path is an algorithmic absence of support, not proof of an invented translation. In particular, `Your loyalty ... crown`, `Да`, `благодаря`, `Много спокоен`, `какъв глупак`, and `don't worry` all have identifiable source wording inside a coarse adjacent source phrase. No source-only region occurs in any of the twelve retained complete paths. This does not prove complete semantic coverage: omissions inside a supported phrase remain possible.

## Counts, with overlaps retained

Characters count the exact target string, including owned trailing spaces. Each row below identifies a separate reason or diagnostic; rows must not be added together. Whole-envelope readability is a counterfactual check of the primary source region, not a proposed subtitle.

| Diagnostic | English target chars | Bulgarian target chars |
| --- | ---: | ---: |
| Total generated content | 816 | 786 |
| Distinct unresolved content in Phase 5.0 strict | 469 | 467 |
| Retained-path ambiguity, existing abstention | 421 | 437 |
| Primary target-only correspondence, existing abstention | 52 | 44 |
| Target-only in at least one retained path, union within unresolved content | 154 | 123 |
| Suspicious native boundary inside primary source region | 48 | 48 |
| Whole primary envelope longer than seven seconds | 283 | 304 |
| Whole primary text cannot fit two 42-character lines | 369 | 255 |
| Distant downweighted word link touches unresolved primary region | 86 | 71 |
| Weak-cosine downweighted link touches unresolved primary region | 0 | 0 |
| Different non-null supported native envelopes across retained paths | 0 | 0 |
| Source-only path gaps | 0 | 0 |

The existing generic `No valid source interval available` reason covers 421 English and all 467 Bulgarian unresolved characters. It often follows correspondence abstention and must not be counted as independent missing acoustic evidence. English has a separate actual invalid-boundary abstention covering 48 characters. Bulgarian has the same acoustic hazard beneath its 48-character ambiguous region, although that secondary reason was not reached by the strict policy.

The distant links are Italian `all'altezza` → English `couldn't` (target span 32–40 in `u000002`) and Italian `Ma,` → Bulgarian `Величество,` (target span 370–381). They are already excluded as primary anchors. The 86/71-character rows are affected **region** counts; only 8/11 target characters are the direct linked tokens. There are many stronger local primary anchors in the same regions. Lowering an ambiguity threshold would not repair these coarse ownership boundaries.

## Every unresolved primary region

Spans are half-open and unit-local; source spans in the native-envelope column are global canonical source spans. `h` is the exact suffix of the stored region ID, such as `u000001:h000005`. Native envelopes include unchanged flagged records and are evidence for inspection, not newly accepted timing. The full exact strings and every alternative are retained in the machine-readable diagnostic.

| Target / unit / region | Exact target span, chars | Source span; native envelope | Retained evidence and outcome |
| --- | --- | --- | --- |
| EN / u000001 / h000005 | [113,198), 85 | [99,186); 4.760–16.020s | `what a stupid one. Later, Antonio ... Very calm,`. Primary S[4,5)→T[4,7); rank 2 makes `what a stupid one.` target-only; rank 3 also makes `Later,` target-only. Common envelope is 11.260s and formatted lines 40/43 characters. Several exchanges need separate source evidence; whole-envelope release is unsafe. |
| EN / u000001 / h000009 | [225,273), 48 | [212,254); 17.940–20.600s | `I'd say He's come too Do you know what's there?`. All paths agree S[8,9)→T[10,11). Native words 44 (`c`, [249,250)) and 45 (`'è?`, [250,253)) have zero duration at 20.600s. This is an acoustic-boundary failure, not retained-path ambiguity. Valid earlier material may be recoverable only with a supported internal cut; do not fabricate the final word interval. |
| EN / u000002 / h000003 | [25,111), 86 | [357,440); 29.040–32.860s | `that I couldn't ... The church is small, but don't worry,`. Rank 3 makes `but don't worry,` target-only. Its Italian `non preoccupatevi` begins in the following coarse source phrase, so the primary cue would attach a response to the preceding interval. Whole formatting 47/37 chars, 22.25 CPS. A correct local boundary requires re-partitioning with source evidence, not broader timing of the existing phrase. |
| EN / u000002 / h000004 | [111,309), 198 | [440,720); 33.700–53.400s | `it's a pleasure ... absurd conspiracy.` Primary S[3,4)→T[5,8). Rank 2 makes the opening 59-character pleasure/subject sentence target-only, and assigns T[6,9) to S[3,4). Whole interval is 19.700s and lines 98/98 chars. It contains several events and the unowned loyalty sentence in the source envelope. No common readable cue exists at this granularity. |
| EN / u000002 / h000005 | [309,361), 52 | None in primary | `Your loyalty and stubbornness have saved the crown,`. Target-only in ranks 1 and 3, supported inside S[3,4) in rank 2. Italian `La vostra lealtà ... corona` is visibly present. This is coarse correspondence failure, not demonstrated target invention. Merging with h000004 would retain the 19.700s, 250-character enclosing region and unresolved gaps. |
| BG / u000001 / h000005 | [91,105), 14 | None in primary | `какъв глупак.`. Target-only in ranks 1 and 3; rank 2 includes it in S[4,5)→T[6,9). Italian `che stupido` is present. Whole enclosing S[4,5) still includes several later exchanges. |
| BG / u000001 / h000006 | [105,154), 49 | [99,186); 4.760–16.020s | `По-късно, Антонио. Ще те намеря в чудесна форма.`. Primary/rank 3 use T[7,10); rank 2 uses T[6,9), leaving the greeting/future sentence target-only. Common enclosing T[6,10) still spans an 11.260s multi-exchange source phrase and path gaps. The future tense is a separate translation issue. |
| BG / u000001 / h000007 | [154,158), 4 | None in every path | `Да,`. Target-only in every retained path although Italian `Sì` occurs inside source phrase 4. A new defensible finer source correspondence is needed; temporal borrowing from the next `eh?` would be wrong. |
| BG / u000001 / h000008 | [158,169), 11 | None in every path | `благодаря.`. Target-only in every path although Italian `Grazie` is inside source phrase 4. Native source word timing exists; coarse phrase ownership prevents local allocation. |
| BG / u000001 / h000009 | [169,184), 15 | None in every path | `Много спокоен,`. Target-only in every path although Italian `Tranquillissimo` is inside source phrase 4. Joining it to `нали?` requires a local source cut backed by evidence, not arbitrary duration allocation. |
| BG / u000001 / h000013 | [215,263), 48 | [212,254); 17.940–20.600s | `бих казал. Той също дойде. Знаете ли какво има?`. Rank 3 makes `бих казал.` target-only and maps the remaining two sentences to S[8,9). All paths retain the same coarse enclosing source region; two zero-duration final native words remain an additional hazard. |
| BG / u000002 / h000004 | [87,342), 255 | [440,720); 33.700–53.400s | `но не се безпокойте, ... спасиха короната,`. Rank 2 makes `но не се безпокойте,` target-only; other paths support T[3,5). Long target phrase 4 alone is 234 chars. Common envelope has 19.700s and 130/123-character lines; it contains multiple sentences and needs finer evidence-supported cuts. |
| BG / u000002 / h000006 | [365,436), 71 | [743,815); 54.980–59.480s | `Ваше Величество, вярно, но не винаги е лесно да се справим с нашия дълг`. Rank 3 makes `Ваше Величество,` target-only; other paths support T[6,9). The whole 4.500s envelope is readable at 15.78 CPS, lines 36/34, but contains an unresolved target-only alternative. Readability alone does not justify accepting the correspondence. |

None of the original strict exported cues overlaps or reverses chronological order. Withdrawal due to overlap is not an original abstention reason for these thirteen regions. Each optimized target retains one short-duration violation and remaining fast cues; these are separate readability issues already reported by Phase 5.0. Accepting additional envelopes must not hide them.

## Source-based inspection of all four translation units

For EN `u000001`, church invitation, assent, farewell/name, greeting, gratitude, calm/mood, arrival, question, observation of a person, royal address and readiness/name are recognizably in source order. Sparse punctuation collapses multiple turns in both source and generated output; no speaker identity is inferred. `what a stupid one` is awkward but has the `che stupido` source expression. The opening `Adesso non posso che ci sono maestà che...` is already ill-formed; literal English does not establish the intended spoken meaning. `con Teristori?` could contain an uncertain name/title boundary; the translation's surface name agreement cannot verify it.

For BG `u000001`, the same broad exchange order is visible, including the short `Да`, `благодаря`, `Много спокоен` items that the DP calls target-only. `Ti trovo in splendida forma` is present assessment, whereas `Ще те намеря в чудесна форма` changes it to a future finding; this is semantic error despite identifiable correspondence. The opening omits or transforms the source `maestà` expression into `имам да...`; because the source is itself uncertain, neither fluent meaning nor acoustic accuracy is established. The royal address in `видяхме го отблизо, Ваше Величество` groups with the preceding observation, while the source recognition records separate them; a cue envelope can preserve both without proving speaker attribution.

For EN `u000002`, apology/accommodation/church/reassurance, pleasure at being beside a subject, the future execution/conspiracy narrative, loyalty/crown, and duty exchange all have source text. The top path includes `don't worry` with the preceding source phrase instead of its following `non preoccupatevi`; that is a local timing correspondence problem. `accanto ad un suddito come voi` becomes `by your side as your subject`, reversing the participant relationship. It still corresponds to that source passage; rejecting all lexical links would not repair semantics. `per altro tradimento` is a suspicious media-derived source legal expression and should not be silently replaced with an expected phrase. No new missing sentence or unsupported addition is confidently established from text alone.

For BG `u000002`, the royal apology, accommodation, reassurance, subject relationship, future execution, conspiracy, loyalty and duty exchange remain recognizable in order. `на абсурдното си заговор` has incorrect adjective/possessive agreement and is unnatural. `ще рецитира` closely transfers the existing source verb but may be stylistically poor; no audio claim follows. `квартира` is a potentially narrow rendering of accommodation, and `да се справим с нашия дълг` can lose the idiomatic being equal to one's duty. These are semantic/naturalness concerns, separate from whether source and target passages correspond. No automatic replacement is proposed.

These observations are consistent with the prior source-based Phase 5.0 semantic review, which was inspected only after this direct artifact review for provenance comparison. Both reviews are AI-based, text-only, unblinded and lack independent Italian transcription or human listening; agreement between them is not independent validation. Translation errors must remain visible even if a new timing policy recovers their correspondence.

## Minimal recovery after the CPU policy

First use saved matrices, exact existing source records and native-word spans to investigate small local phrase partitions around the source phrase 4/3 bottlenecks. Any accepted cut must preserve exact frozen text and all existing native estimates, remain supported by retained local alternatives, and pass chronology/readability checks. Retain target-only uncertainty rather than reclassifying it as semantic invention or resolving it through a lower score margin. This is CPU reconstruction of saved evidence, not a new translation grouping or translation run.

If evidence remains insufficient, the smallest next experiment is an independent local correspondence/alignment condition for only the residual owned passage, with complete hashes and no reference access. A tiny source-only boundary/timing check of the question around 20.600s is preferable to retranscribing the clip; no new ASR is currently authorized. The translation-role error, Bulgarian future-tense error, and grammar error need separate semantic review and should not cause full-clip regeneration. Any later selective translation should use a separately approved exact owned source span plus source-only context, preserve the old candidate, and measure its effect independently. Do not run that inference in Phase 5.1.

A 95% timed-coverage claim cannot be defended simply by releasing these saved coarse envelopes. The new policy must report its measured support, remaining uncertainty and losses honestly, even if conservative acceptance remains below the engineering target.
