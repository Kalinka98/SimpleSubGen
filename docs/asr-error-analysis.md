# Three-scene ASR error analysis

This audit inspects the existing outputs for Groundhog Day 01, Severance 01 and World War Z 01. It localizes discrepancies to reference formatting, raw recognition, clipping or reconciliation evidence. It does not establish acoustic truth or select a model. All three references remain `unverified_embedded`; no listening or independent verbatim review was performed during this artifact audit.

The immutable source is the [completed 60-condition report](../data/benchmarks/datasets/expanded-asr-20261128/evaluations/reports/20261129T034136-df8ac99a4d1f/report.json), bound to `batch-plan.v2.json` and `batch-state.v2.json`. The new local [structured analysis](../data/benchmarks/datasets/methodology-20261129/error-analysis.json) records 15 inspected candidates and 14 examples in all eight requested categories. Each example carries sample/job/run identity, exact candidate and reference hashes, JSON evidence pointers, original cue identity and timing, and raw chunk offsets where available. Every candidate, run manifest, reference, plan and state hash was checked against its recorded binding.

The [paired methodology report](../data/benchmarks/datasets/methodology-20261129/reports/20261129T040757-a04d3a501dc2/report.md)
reproduces all 60 historical metric dictionaries and presents new dialogue-normalized distances,
tier-separated corpus metrics and the diagnostic Groundhog 01 exclusion. See the
[methodology guide](asr-evaluation-methodology.md) for interpretation and reference review controls.

No inference, model artifact changes, reference edits or holdout access occurred. The old official report remains unchanged. The parent evaluation task produces separate paired methodology reports; scores here identify the historical baseline rather than replace it.

## What the historical scores measure

These are the existing normalized lexical WER percentages against embedded references, including their original markup and annotations:

| Condition | Groundhog Day 01 | Severance 01 | World War Z 01 |
| --- | ---: | ---: | ---: |
| Whisper V1 | 86.00 | 39.01 | 36.57 |
| Parakeet control | 64.00 | 36.88 | 55.22 |
| Qwen control | 19.00 | 35.46 | 48.51 |
| Parakeet fixed midpoint | 68.00 | 36.88 | 55.97 |
| Parakeet silence midpoint | 68.00 | 36.88 | 55.97 |

The normalized reference lengths are 100, 141 and 134 words respectively. Severance italics tags and bracketed speaker names enter the old token stream; World War Z includes SDH descriptions and colon speaker labels. Removing recognized formatting changes the measurement denominator as well as its errors. The separately selectable dialogue methodology must preserve each transformation, leave uncertain annotations visible, and keep raw references immutable.

Groundhog Day 01 has only 12 reference cues, ending with a music-playback annotation at 32.207–35.751 seconds. Later candidate words encounter no corresponding lyric transcript. Its 86% Whisper WER includes 80 insertions, which cannot be interpreted as 80 hallucinated words. Qwen's much shorter output also cannot establish that it captured more legitimate dialogue. Any corpus exclusion of this scene is diagnostic sensitivity analysis, not a newly chosen official cohort.

## Error taxonomy and observed evidence

| Category | Observed example | What the evidence establishes |
| --- | --- | --- |
| Reference formatting artifacts | Severance cue `c000346` combines `[Mr. Milchick]` with italicized dialogue; World War Z cue `c000151` is an SDH description, while `c000154` contains a speaker label. | Literal formatting and identified metadata enter the historical reference score. Separating them is evaluation processing, not correcting the spoken transcript. |
| Missing or condensed reference dialogue | Groundhog cue `c000074` ends with an ellipsis; several hypotheses continue with mutually different text. | A candidate/reference coverage discrepancy exists. It may contain omitted caption speech, recognition errors or both. Listening is required. |
| Singing and non-dialogue ambiguity | Groundhog cue `c000076` identifies music playback; later Whisper and Parakeet raw outputs contain more text than Qwen. | The subtitle does not provide a complete vocal reference. Text-only scoring cannot decide whether the additional output is valid singing or hallucination. |
| Named entity errors | Severance captions use **Helly** and **Lumon**; Whisper/Parakeet have spelling variants. World War Z captions name **Subway Sam**, while Parakeet recognizes another phrase. | These reference-dependent discrepancies already occur in raw recognition. Qwen's matching spelling does not verify the audio or caption. |
| Substitutions | Groundhog's captioned “groundhog thing” becomes “ground talking thing” in Parakeet control and fixed raw chunk zero. | The discrepancy predates overlap reconciliation. Its final acoustic classification remains unverified. |
| Whole-phrase omissions | World War Z midpoint raw chunk one lacks phrases that appear in control chunk one and in the captions. City/door dialogue is absent from every Parakeet raw chunk but appears in Qwen. | The missing text was not available to ownership selection. Reference and cross-model disagreement identify review targets, not truth. |
| Chunk-boundary recognition errors | Near Groundhog's 30-second seam, control chunk one recognizes “I like bugs, that's it”; the overlapping chunk recognizes “I like blood sausage.” | Changing the recognition window changes the raw hypothesis. A caption-matching result is retained by ownership; it was not restored from the old control's raw evidence. Boundary causation still needs audio review. |
| Within-model reconciliation failures | No confirmed example was identified in these three scenes. | Rejected overlap records and temporal disagreements alone are not semantic failures. A defensible case needs correct raw content, a traced selection decision, a resulting canonical defect and independent audio verification. |

These categories are review labels, not a counted confusion matrix. A single example can involve clipping, incomplete reference coverage and a recognition discrepancy. No category was forced to contain a confirmed error.

## Recognition versus reconciliation

World War Z provides the clearest localization. The unchanged control's chunk one covers 30–60 seconds and contains extra words around the family exchange at 35–41 seconds. Both midpoint conditions use a chunk covering 25–55 seconds whose raw output contains only nine native words. **All nine survive midpoint ownership.** The reduced phrase coverage therefore originates before reconciliation, from the raw recognition context. Changing the ownership rule cannot recover words absent from that candidate's raw evidence.

The fixed and silence World War Z canonical transcripts are identical, as are their recorded chunk windows. Their ending overlap rejects six native records while retaining alternate occurrences of the ending phrases. This is deduplication evidence, not six counted recognition errors. Their canonical regression against the control cannot be attributed to rejected words merely because those counts exist.

Groundhog's control chunks start at 0, 30 and 60 seconds; fixed overlapping chunks start at 0, 25, 50 and 75 seconds. The blood-sausage phrase differs in the raw control window at 30.24–31.68 seconds and the overlapping window at 30.44–31.96 seconds. The latter benefits from different input context before ownership runs. Groundhog's malformed phrases around 24–27 seconds are likewise visible in raw hypotheses; the captions alone do not identify a confirmed reconciliation failure.

Severance's spelling variants occur before reconciliation. Its fixed and silence canonical dialogue matches the control apart from presentation, while ownership removes redundant overlap material. Conflicting timestamp pairs reflect estimated timing and alternate tokenization; they do not establish wrong speech selection.

## Boundary and reference limitations

Complete boundary-crossing cue text is preserved:

| Scene | Original cue | Original media timing | Clip timing | Consequence |
| --- | --- | --- | --- | --- |
| Groundhog Day 01 | `c000065` | 298.256–301.050 | 0–1.050 | Words beginning before the 300-second audio start can appear as candidate deletions. |
| Severance 01 | `c000359` | 1889.932–1893.185 | 89.932–90.000 | A complete six-word phrase is retained although only 68 milliseconds of its cue intersects the clip. Its omission from every candidate is not a confirmed six-word ASR failure. |
| World War Z 01 | `c000148` | 449.783–450.867 | 0–0.867 | The first cue starts before the selected 450-second audio interval. Its initial word needs listening review. |

Subtitle timing is not word alignment: the amount of cue overlap cannot identify which words fall inside the audio. This audit does not drop or proportionally trim any cue text.

Whisper also emits a closing gratitude phrase absent from the captions in Groundhog and Severance. That is unsupported-by-caption output, not a verified hallucination. Groundhog's last Whisper segment extends to 90.34 seconds because V1 uses reading-duration-adjusted segments. Those segments must not become precise native word times.

## Proposed reference-independent disagreement analysis

This is a proposal only. It must consume media-derived ASR artifacts, without references, automatic hypothesis selection or majority voting.

1. Freeze each sample's audio identity, source offset, model/configuration identity and candidate hash. Preserve canonical output and all original raw chunks as distinct evidence layers.
2. Build token and phrase records with source chunk indices, raw character spans, native indices and ownership decisions. Preserve punctuation, contractions, intentional repetitions and rejected alternatives. Formatting comparisons may use the selectable versioned normalizer, but its transformations must retain their provenance.
3. Use Parakeet native word times as estimated anchors. Use Whisper's adjusted segments as coarse spans with explicit timing uncertainty. Qwen supplies ordered text inside known chunk windows; do not fabricate word times by distributing words across a chunk.
4. Generate temporally compatible candidate relationships, then align variable-length token spans monotonically. Support one-to-many, many-to-one and many-to-many relationships, explicit gaps, repetitions and abstention. Text similarity may propose a relationship; it cannot prove two uncertain spans describe the same speech. Keep competing alignments where evidence is weak, especially for untimed Qwen text, overlapping speakers and songs.
5. Report disagreements as differing lexical spans, missing candidate spans, repetition counts, entity spellings or changes introduced by within-model ownership. Trace each canonical span back to raw recognition. An omission present in every raw chunk belongs to a different review path from native words discarded during reconciliation.
6. Export a local review queue with audio seek ranges, every alternative and uncertainty. Human reviewers can produce a new versioned reference separately. No candidate is selected because two models agree, and no reference is automatically edited from their outputs.

Before implementation, decide how to represent uncertain temporal bounds and competing alignments, and test the correspondence logic on synthetic repeated/overlapping phrases. Validate disagreement localization on the development titles without using holdout results to select alignment parameters. Acoustic correctness remains a separate, independently reviewed evaluation.

The existing quadratic `_conflicts()` scan remains a required optimization before full-length inference. This audit makes no reconciliation changes.
