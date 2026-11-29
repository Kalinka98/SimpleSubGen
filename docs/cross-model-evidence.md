# Cross-model evidence schema

`benchmarks.cross_model_evidence.build_hypothesis(document, manifest, job, binding)` creates a
version 1 `cross_model_hypothesis` from one explicitly bound, media-derived ASR artifact. It is a
pure CPU function with no file access, inference imports, reference reader or evaluation imports.
The batch loader verifies original manifest/transcript bytes against their frozen hashes first.
The adapter then checks transcript kind/provenance, complete run identity, audio hash, source-media
hash, selected stream, source timeline offset, origin identity, effective configuration and model
checkpoint/tokenizer identities. It rejects holdout jobs and conditions outside the four authorized
inputs. It does not read a reference or infer the spoken transcript.

The four conditions are Whisper V1, Parakeet control, Parakeet silence midpoint and Qwen3-ASR control.
Both Parakeet conditions have `model_family` and `correlation_group` equal to `parakeet`.
They are correlated recognitions from the same model, never independent votes.

## Record layout

| Field | Meaning |
| --- | --- |
| `schema_version`, `kind` | `1`, `cross_model_hypothesis`; incompatible versions require explicit handling. |
| `hypothesis_id`, `sample_id`, `condition` | Exact frozen batch job and development sample identities. |
| `input_identity` | Audio SHA256, source media SHA256, exact selected audio stream and original source offset. |
| `source_identity` | Bound run ID/directory and original manifest/transcript SHA256. |
| `model_identity` | Planned asset identity and separately recorded runtime model identity. Missing observed revisions stay missing. |
| `configuration`, `configuration_evidence` | Planned effective configuration, original observed configuration and explicit historical defaults where the stored manifest omitted them. |
| `runtime_identity` | Actual recorded image identity, its unavailability reason, planned image identity and original observed runtime. A planned host hash or image tag does not establish what ran inside a container. |
| `canonical_text` | Complete original document `text`, including punctuation and repetitions. |
| `canonical_tokens` | Ordered lexical tokens with original character spans, comparison keys, source mappings and temporal evidence. |
| `canonical_units` | Original canonical timed units, with exact source pointers, original text and canonical spans where directly located. |
| `raw_units` | Full chunk text, every raw native word and segment, or the saved V1 adjusted segments. Rejected native records remain present. |
| `original_document` | A deep copy of the complete original transcript, including raw hypotheses, character evidence and all original settings/diagnostics. |
| `reconstruction` | Saved ownership diagnostics, retained/rejected counts, explicit mapping completeness and unresolved correspondence. These are not correctness judgments. |

Character spans are zero-based half-open Python Unicode string indices, `[start, end]`, in the exact
string selected by the JSON pointer. They are not byte offsets or audio times. Token IDs `t000000`,
raw unit IDs `r000000` and canonical unit IDs `c000000` are deterministic within each hypothesis.
Cross-artifact consumers always qualify them with `hypothesis_id` and the bound source hashes.

## Text and provenance

`unicode-word-apostrophe-v1` recognizes Unicode letters/digits with internal straight or curly
apostrophes. A comparison key applies NFC and case folding and normalizes curly apostrophes to
straight ones; it preserves apostrophe structure. `we're` and `were`, and `he'll` and `hell`, remain
different. Contraction expansion belongs to the separately versioned alignment algorithm. No
speaker registry, subtitle annotation parser, model correction or evaluation normalizer is used.
Punctuation outside lexical tokens remains in `canonical_text`, raw strings and original spans.

Each canonical token has `token_id`, `index`, `text`, `char_span`, `comparison_key`, `sources` and
`timing`. The canonical `/text` span is always an exact source. A raw recognition source carries
`raw_unit_id`, `json_pointer`, `char_span`, `chunk_index`, `native_record_index`, the unchanged
`ownership_decision` where available, `status` and `match_basis`. `status: exact` means the located
source token has identical characters. `status: uncertain` means only the complete ordered
comparison-key sequence establishes correspondence, for example after case differences.
Neither status claims that the source text was spoken.

Mapping is deliberately conservative. The selected raw token sequence must match the complete
canonical lexical sequence before positional raw correspondence is assigned. Repetitions retain
their separate ordered occurrences. If the stored views differ, canonical document text remains
authoritative: `canonical_mapping_complete` is false, unresolved canonical IDs and unrepresented
selected raw units are exported, and no silent repair or local repeated-word guess occurs. Existing
Parakeet canonical native timing may still be retained under an explicitly unresolved raw mapping.

A raw unit contains:

```json
{
  "unit_id": "r000001",
  "kind": "native_word",
  "text": "Hello,",
  "json_pointer": "/raw/chunks/0/result/timestamp/word/0/word",
  "raw_char_span": [0, 6],
  "chunk_text_char_span": [0, 6],
  "chunk_index": 0,
  "native_record_index": 0,
  "selected": true,
  "ownership_decision": null,
  "canonical_token_ids": ["t000000"],
  "mapping_status": "exact",
  "timing": {
    "kind": "native_word",
    "start_seconds": 0.24,
    "end_seconds": 0.48,
    "word_timestamps": [0.24, 0.48],
    "uncertainty": ["Native timestamp estimates are not independently verified word alignment"]
  }
}
```

`selected: false` records an existing rejected native word. `selected: null` means selection is
unavailable or inapplicable, including complete chunk text and native segment diagnostic views.
`chunk_text_char_span: null` explicitly means that exact native spelling could not be located in
its chunk text; its separate native string and pointer still survive. Complete `chunk_text` units
retain phrase alternatives without composing a new transcript from them. Alignment reports add
explicit pairwise gaps, competing phrase hypotheses and unresolved relationships using these IDs.

## Timing distinctions

All exported times are relative to the sample audio. The original media timeline is obtained by
adding the separately recorded `source_offset_seconds`; no boundary text or timing is silently
trimmed.

| Timing kind | Available evidence | Constraint |
| --- | --- | --- |
| `native_word` | Parakeet native estimated word start/end, shifted by the recorded chunk offset. | Native estimates can drift or disagree, especially near seams. |
| `native_segment` | Raw Parakeet native segment bounds retained as a diagnostic view. | Segment bounds do not locate its individual words. |
| `adjusted_segment` | Whisper V1 saved reading-duration-adjusted segment bounds. | Every word in that segment retains the same coarse span; `word_timestamps` is null. |
| `chunk_window` | Qwen ordered text within the exact source audio chunk interval. | Every word retains the whole chunk's uncertain bounds; `word_timestamps` is null. |
| `unavailable` | No supported correspondence to a timed source. | Start/end and word timestamps are null with an explanation. |

Whisper's adjusted final segment may extend beyond the 90-second audio duration. The schema keeps
that evidence instead of clipping it or portraying it as native timing. Qwen words are never
spread evenly across chunks. A seek interval is an approximate listening aid, not forced alignment,
a speech/silence classification or proof of overlapping speakers.

## Reconstruction evidence and later work

`reconstruction.original_diagnostics` preserves every saved ownership interval, decision and
conflict unchanged. Canonical mappings trace selected native records; rejected alternatives stay in
`raw_units` and `original_document`. A phrase absent from canonical output but present in rejected
raw text can be localized to reconstruction evidence. A phrase lacking an exact raw match does not
prove an acoustic omission: tokenization, paraphrase, recognition context and incomplete timing can
prevent an exact match.

The adapter neither reruns ownership nor selects cross-model text. A later selection study needs
separate authorization and independently reviewed acoustic evidence. Current output supports
correspondence inspection and review queues only. References, operator corrections, model votes,
LLM rewrites and production integration remain outside its input contract.
