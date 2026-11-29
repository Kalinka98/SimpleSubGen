# Reference-backed disagreement and oracle analysis

This Phase 2.1 analysis compares existing recognition alternatives with explicitly registered English reference revisions. It runs on CPU after alignment and never supplies reference text to ASR, reconstruction or the Phase 2 aligner. The result describes lexical relationships to a reference revision; it does not decide the correct transcript or certify acoustic correctness.

The eleven new revisions have the `human_reviewed_subtitle` tier. Audio review has been reported, but complete verbatim coverage remains unconfirmed. Groundhog Day 02 retains its existing `verified_verbatim` declaration and documented wording dispute. Groundhog Day 01 and 03 retain music annotations and unresolved lyric coverage. Candidate intervals remain intact, including singing; words absent from a reference are not automatically hallucinations.

## Reproduce the disagreement review

Use the finalized Phase 2 report and an explicit reviewed selection:

```bash
.venv/bin/python -m benchmarks asr-reference-disagreements \
  --alignment-report data/benchmarks/cross-model-20261129/analyses/20261129T043635-59aa625846f2/report.json \
  --selection data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/selection.json \
  --output-root data/benchmarks/phase21-20261129
```

Each invocation creates a new `disagreements/<unique-id>/` directory containing `report.json`, `report.md`, one detailed file per scene and `manifest.json`. The manifest hashes every result file and records the evaluator and unchanged lexical normalizer identities. Original alignment/evidence hashes, candidate run/manifest/transcript hashes, selected audio/media/stream/timeline identities and revised reference hashes remain explicit. All accessed input hashes are rechecked after analysis. No selection uses file modification times or the latest directory.

The command reads saved evidence bundles and saved pair files. It does not recompute alignment, change parameters, perform inference, rerun midpoint ownership, or read reserved holdout references. Selection reservations remain metadata; only the exact development cohort is opened.

## Completed development review

The immutable [disagreement report](../data/benchmarks/phase21-20261129/disagreements/20261129T104643-a86648b6e6d6/report.json) covers all twelve scenes and 12,231 saved pair regions. It contains 922 strict groups, of which 866 have a classifiable lexical relationship to a common reference span and 56 remain ambiguous. These groups cover 866 canonical tokens per condition after classification; the original conditions contain 1,917–2,065 canonical tokens each. The classified portion is a restricted subset, not a corpus-wide error estimate.

| Sample | Saved pair regions | Strict groups | Lexically classified groups |
| --- | ---: | ---: | ---: |
| Groundhog Day 01 | 921 | 80 | 73 |
| Severance 01 | 636 | 103 | 102 |
| World War Z 01 | 600 | 7 | 2 |
| Groundhog Day 02 | 1,387 | 102 | 96 |
| Groundhog Day 03 | 1,274 | 0 | 0 |
| Severance 02 | 840 | 80 | 80 |
| Severance 03 | 864 | 137 | 126 |
| The Hateful Eight 01 | 1,380 | 113 | 110 |
| The Hateful Eight 02 | 1,092 | 44 | 39 |
| The Hateful Eight 03 | 956 | 101 | 97 |
| World War Z 02 | 1,232 | 66 | 53 |
| World War Z 03 | 1,049 | 89 | 88 |

| Lexical category | Human-reviewed subtitle groups | Existing verified-verbatim groups |
| --- | ---: | ---: |
| All agree and reference matches | 749 | 96 |
| All agree and reference differs | 11 | 0 |
| Exactly one family matches | 3 | 0 |
| Multiple families match | 7 | 0 |
| No family matches | 0 | 0 |
| Ambiguous or insufficient | 50 | 6 |

Zero in this table means **not observed in the classifiable subset**. It does not establish an absence of omissions, shared errors or disagreement elsewhere. Groundhog Day 03 has no accepted groups because its 192 nongap anchor regions carry discrete saved alignment ambiguity; another 30 anchor regions are gaps or unresolved. World War Z 01 has only two classified groups. Its difficult remaining material stays in pairwise queues and must not be presented as successful recognition or as a finding of no shared errors.

The exported review queues contain 753 one-sided pair regions, 190 unresolved pair regions and 157 capitalized-spelling review entries. These are overlapping pairwise observations. Whole-phrase gap runs and complete-text repetition records are exported separately rather than counted as independent errors. A post-export audit verified disjoint canonical token coverage within each of the 48 hypotheses, disjoint reference positions across the 866 classified groups, and every artifact hash in the 14-file export manifest.

### Inspected scenes

[Severance 01](../data/benchmarks/phase21-20261129/disagreements/20261129T104643-a86648b6e6d6/samples/severance-01.json) group `g000015` maps all alternatives to reviewed segment `revision-segment-000003`: Qwen has `Helly`; Whisper and both Parakeet conditions have `Heli`. This is one matching family, not one vote against three. The separate saved Whisper/Qwen region `r000094` contains `lumens` versus `Lumon's`; the former has a tied reference mapping, so this spelling/tokenization difference remains ambiguous rather than being forced into a matching group.

[Groundhog Day 01](../data/benchmarks/phase21-20261129/disagreements/20261129T104643-a86648b6e6d6/samples/groundhog-day-01.json) retains the Whisper/Parakeet-control gap across regions `r000069`–`r000076`, `and there he looks at his little shadow`, mapped to reviewed reference words 74–81. Parakeet control's lexical trace has that deletion run. Larger Whisper/Qwen gaps contain song-like text and tied reference mappings. These remain unresolved singing-scope observations, with no candidate intervals removed. The adjacent `you you` repetition is preserved as a listening-review item. Initial boundary-crossing reference words also retain uncertainty.

[World War Z 01](../data/benchmarks/phase21-20261129/disagreements/20261129T104643-a86648b6e6d6/samples/world-war-z-01.json) contains the Whisper phrase `We should get out` in its saved gaps against the other three hypotheses; its posthoc mapping is reviewed reference words 62–65. Those same reference words form lexical deletion runs for Parakeet control, Parakeet silence midpoint and Qwen. Other phrases, including the Qwen city/door passage, retain tied mappings and cannot support confident four-way grouping. Whisper's adjacent `Rachel Rachel` and `you okay you okay` are retained repetition-review records. The saved raw/ownership evidence remains linked; the previous raw-artifact inspection found recognition omissions before ownership, so this report does not relabel them as midpoint reconstruction failures.

Other scenes illustrate categories without implying acoustic certainty. In Severance 02 group `g000033`, every hypothesis says `Audi` while the reviewed reference says `outie`; model agreement does not make the reference relationship a match. In Severance 03 group `g000002`, Whisper and Qwen have reviewed `Petey`, while both Parakeet conditions have `Pete`: two model families match. These records show why agreement, disagreement and correctness must remain separate.

## Correspondence and reference evidence

The four hypotheses are Whisper V1, Parakeet control, Parakeet silence midpoint and Qwen3-ASR control. Parakeet's two conditions constitute one correlated model family. A Parakeet family match means at least one of its existing conditions matches a reference phrase. It supplies no extra vote.

The evaluator retains every region in all six frozen pair comparisons. Pair review records point to the original pair file hash and exact JSON region pointer, carry text/token ranges, uncertain audio seek intervals, and retain saved raw-recognition and ownership evidence. Reference comparison adds a separate evaluation trace and never changes that evidence.

A strict four-hypothesis group is accepted only when all six saved pairs directly identify precisely the same four nonempty token ranges. The evaluator does not infer transitive equivalence from a chain of pairwise matches. Grouping differences, missing relationships and unresolved regions reject a proposed group. Saved optimal-path ties, alternative predecessor edges, weak correspondences, uncertain raw mappings and native timing overlap/nonmonotonicity also reject it, even if the displayed paths happen to agree across all six pairs. Coarse segment/chunk timing and lexical-alias uncertainty remain visible; an accepted group is still lexical correspondence, not word alignment.

Reference comparison uses the existing lexical normalizer without `dialogue-v1` preprocessing. Contractions retain its established token splitting. The evaluator computes forward/backward unit-cost edit distances and retains every edge belonging to any optimal lexical path. It reports all possible local mappings rather than choosing a convenient tied path. A remote tie does not erase a unique local relationship. A fixed cell bound produces an explicit unavailable trace rather than truncation.

Legacy lexical units and frozen alignment word tokens have different symbol rules. For example, The Hateful Eight 01 Whisper and Parakeet control contain `$50` in original text, while their frozen word token is `50`. Evaluation retains the complete `$50` lexical unit and records its original character span and overlapping word-token ID in `lexical_mapping_audit`; it does not remove the currency symbol or modify alignment. Standalone symbols also remain in full-document traces. A lexical unit crossing multiple word tokens cannot be classified through a partial token span, preventing duplicated partial coverage.

Classification additionally requires each candidate span to map uniquely and contiguously to the same reference word range. Insertions without a reference location, internal reference gaps, different mapped ranges and tied relationships remain ambiguous. Reference text is never copied into a hypothesis. Boundary-crossing cues and annotation-bearing reference spans retain provisional lexical observations under the ambiguous category.

Categories are:

- All four hypotheses agree lexically and match the reference.
- All four agree lexically and differ from the reference.
- Exactly one model family has an existing matching alternative.
- Multiple model families have existing matching alternatives.
- No model family has a matching alternative.
- Ambiguous correspondence or insufficient reference evidence.

Absent categories are explicitly marked as not observed in the strict subset. Counts describe groups, not words, acoustic events, confidence, model votes or selection accuracy. Per-condition token denominators show how much canonical text belongs to strict and lexically classified groups. Category counts are also separated by reference tier. Rejected anchor counts explain the omitted portion of the four-way classification; all pair regions remain available for review.

## Review queues

The scene exports include separate queues to avoid forcing difficult cases into four-way groups:

- Contiguous one-sided pair regions become whole-phrase gap records, with original text spans, member region IDs and any defensible posthoc reference mapping. A pairwise gap does not establish omitted acoustic speech.
- Uniquely deleted reference words form lexical deletion runs per candidate. An incomplete subtitle or music annotation can produce such a run; its acoustic cause requires listening.
- Adjacent repeated words and phrases are identified in complete canonical text, including repetitions crossing small pair-region boundaries. Repetition is preserved and may be intentional speech.
- Capitalized spelling differences are a named-entity review heuristic. Sentence capitalization and ordinary words can enter this queue. No name is corrected automatically.
- Unresolved pair relationships retain their ambiguity and their raw recognition/ownership source links.

Pair queues overlap across six comparisons and must not be added as distinct error counts. The raw links can distinguish a phrase absent from saved recognition from an alternative discarded during within-model ownership. A reference match alone establishes neither acoustic truth nor a reconstruction failure. The earlier three-scene raw-evidence investigation remains in [ASR error analysis](asr-error-analysis.md).

## Oracle interpretation and boundary

The matrix evaluation supplies two retrospective benchmarks: the best globally fixed existing condition and the best existing candidate per scene, evaluated on identical scene/reference cohorts and separated by reference tier. They select among complete saved candidates, preserve source identity and order, generate no new words and expose their remaining edit counts. Absolute and relative WER gains describe reference-dependent hindsight, not an attainable production selector. Singing sensitivity is diagnostic and cannot establish which recognizer handles vocals correctly.

Exact matrix scores and oracle gains are documented in [Phase 2.1 reviewed-reference evaluation](phase21-reviewed-evaluation.md). The immutable matrix report is [available locally](../data/benchmarks/phase21-20261129/reports/20261129T104220-7e75767a1dd6/report.json).

The region-level oracle is explicitly **unavailable** in this iteration. The finalized representation contains six pairwise paths rather than a complete common nonoverlapping four-way lattice, including insertion slots and alternative tied paths. Qwen supplies chunk windows rather than word timestamps, and the strict directly checked subset leaves gaps. Selecting only the classifiable subset would discard unresolved or missing material and could artificially improve WER. No region-selected transcript or region-oracle WER is emitted.

A later evaluation-only region oracle would require a separately validated shared coverage lattice, explicit insertion/omission slots, chronological ordering, nonoverlap/duplicate-coverage checks, provenance-preserving candidate slices and a declared policy for every unresolved span. Reference words must never become output words. That work would remain distinct from a reference-independent production selector and needs a separate implementation review. No automatic reconciliation, LLM correction, majority voting or winner selection is introduced here.
