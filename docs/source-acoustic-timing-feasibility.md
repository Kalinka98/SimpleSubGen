# Source acoustic timing feasibility

The existing cached Whisper Large V3 model is a plausible first forced-alignment
experiment. A separate acoustic checkpoint is **not yet justified**. The cached
stable-ts/faster-whisper implementation accepts supplied English text and computes
word alignment using the existing model. This is a static feasibility finding;
no acoustic model was loaded and no alignment accuracy or runtime was measured.

The immutable [metadata report](../data/benchmarks/phase41-20261129/source-acoustic-feasibility-20261129T221018-66c9c3b5ede3/report.json)
and [summary](../data/benchmarks/phase41-20261129/source-acoustic-feasibility-20261129T221018-66c9c3b5ede3/report.md)
inspect exactly fifteen existing runs: Whisper V1, Parakeet control and Parakeet
silence-aware midpoint for the five authorized development scenes. The report
pins the batch plan/state, run manifests/transcripts, frozen English input,
audio/origin identities, recorded media/stream/clip lineage and inspected source
files. It contains no copied reference or correction text.

## Saved acoustic evidence

| Scene | Parakeet control native words | Silence-aware raw words | Silence-aware retained / rejected | Whisper saved segments |
| --- | ---: | ---: | ---: | ---: |
| Groundhog Day 02 | 231 | 282 | 230 / 52 | 35 |
| Severance 01 | 105 | 119 | 105 / 14 | 16 |
| Severance 02 | 136 | 160 | 136 / 24 | 28 |
| The Hateful Eight 03 | 159 | 183 | 158 / 25 | 38 |
| World War Z 03 | 173 | 192 | 173 / 19 | 38 |

All ten Parakeet artifacts retain raw native word records, per-chunk audio hashes,
window offsets and durations. Their normalized native word joins cover the text
recognized in each chunk. This checks internal representation completeness; it
does not establish that all speech was recognized. For the controls, adding each
chunk offset reproduces the saved global native word records exactly. For the
five midpoint artifacts, rebuilding raw native records reproduces the saved
`source_records`; applying the recorded selection decisions reproduces canonical
word records, segments and text exactly. No ownership decision was rerun or changed.

The time conversions are explicit:

```text
clip-relative word time = raw chunk-native word time + chunk offset
original-media word time = clip-relative word time + source media offset
```

All audited native word intervals remain within their own chunk windows. The
Groundhog midpoint raw evidence contains four zero-duration word records; those
records remain evidence, without a manufactured positive duration. Neither an
in-bounds interval nor deterministic ownership makes a timestamp accurate.
Overlapping chunks can disagree about wording and timing, and rejected records
are alternatives rather than counted acoustic mistakes.

These are estimated timestamps for **Parakeet's recognized words**. They cannot
be assigned wholesale to the separately reviewed English transcript. Corrected
names, omitted phrases, contraction differences and repeated words need explicit
text correspondence; unmatched or ambiguous source words retain unresolved times.
A unique written match can support a provisional anchor, not independently verify
its acoustic boundary. No such corrected-text mapping was executed in this audit.

All five Whisper artifacts have `native_evidence.word_timestamps = null`. Their
saved `raw.segments` equal the canonical segments after the V1 reading-duration
adjustment. Pre-adjustment decoder ends and internal word records were not saved,
so they cannot be recovered from these JSON files. Severance 02 ends at 90.213 s
for a 90 s clip, illustrating why those adjusted segments are coarse evidence.

The installed stable-ts wrapper's transcription method defaults to word timing,
but V1 serializes only segment start/end/text after its own adjustment. An
internal library capability is therefore distinct from available historical
evidence. Changing V1 serialization or repeating ASR would create a new condition;
neither occurred here.

## Existing model capability

The host contains `stable-ts-whisperless 2.19.1`, `faster-whisper 1.2.1` and
`CTranslate2 4.8.1`, matching the package versions recorded by the existing pinned
Whisper image preflight. Source inspection found these concrete paths:

- `stable_whisper/whisper_word_level/faster_whisper.py` attaches `align` and
  `align_words` to the loaded faster-whisper model.
- `stable_whisper/alignment.py` accepts supplied text and dispatches its faster
  model branch to `model.add_word_timestamps` using encoded audio features.
- `faster_whisper/transcribe.py` implements `find_alignment` through the existing
  CTranslate2 model's `align` method and reconstructs word intervals from its
  token/frame alignment.

The cached `Systran/faster-whisper-large-v3` snapshot is revision
`edaa852ec7e145841d8ffdb056a99866b5f0a478`. Its configuration contains ten alignment
heads; its current configuration SHA matches the recorded model identity. The
existing checkpoint/tokenizer files and Parakeet checkpoint are present with the
recorded sizes. Large checkpoint bytes were not read or rehashed in this audit;
the report distinguishes recorded checkpoint hashes from current small JSON
hashes and file-presence observations.

The upstream [stable-ts alignment documentation](https://github.com/jianfch/stable-ts#alignment)
describes supplied-text acoustic alignment. The pinned
[faster-whisper 1.2.1 implementation](https://github.com/SYSTRAN/faster-whisper/blob/v1.2.1/faster_whisper/transcribe.py)
shows the underlying alignment call. The current
[CTranslate2 Whisper alignment API](https://opennmt.net/CTranslate2/python/ctranslate2.models.Whisper.html#ctranslate2.models.Whisper.align)
also exposes text-to-audio alignment, although that live documentation is version
4.9 rather than the cached 4.8.1. Version-specific conclusions here rely on the
inspected installed code and recorded runtime metadata.

Host library source hashes do not attest the actual baked container files. A later
pilot must inspect the imported library paths/hashes inside the pinned image and
verify those methods before loading the checkpoint. The three reused Groundhog
Day 02 runs lack an actual historical image ID; their compatible model/source
evidence cannot retroactively supply it. The report preserves that limitation.

## Proposed bounded next experiment

After separate execution authorization, start with one bounded development window
and the existing cached Whisper checkpoint. Supply the exact frozen English and
matched original clip audio to `align`, rather than asking the model to transcribe
or translate. Keep source text, punctuation, repetitions, original character spans
and hashes fixed. Preserve native token/word outputs, probabilities, zero-duration
records, alignment failures and all unmatched text. No reference quality tier is
promoted because alignment returned a result.

Use `align_words` only as a separate condition when independently justified local
source intervals are available: subtitle cue boundaries or V1 reading-adjusted
segment ends are uncertain constraints. Preserve a plain alignment condition
before comparing silence suppression or other postprocessing. Do not select
settings using Bulgarian references or multilingual alignment labels.

Compare the resulting estimated source times with already saved Parakeet anchors
where recognized text corresponds explicitly. Review repeated phrases, quiet
speech, overlaps, missing words, longer gaps and clip edges by listening and
independent boundary annotation. Forced alignment can assign plausible intervals
to nonspoken words; it must expose failure and uncertainty. In particular, a
clipped final sentence must not be completed or stretched to force apparent
coverage. Measure wall time, loading, alignment, process memory and GPU memory
separately under the established sequential resource guards.

Use read-only exact audio, frozen English, model/cache and benchmark mounts, with
networking disabled. Exclude Bulgarian references/corrections, review material,
holdout data and the media library. Source acoustic alignment is a separate stage
from English-to-Bulgarian correspondence; it supplies no Bulgarian word audio
timestamps. Only if this existing-checkpoint pilot demonstrates a documented
failure should a dedicated forced-alignment checkpoint be proposed for separate
approval. No acoustic execution or additional checkpoint acquisition occurred in
this iteration.
