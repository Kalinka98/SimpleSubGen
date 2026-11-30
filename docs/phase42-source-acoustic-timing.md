# Phase 4.2 supplied-text acoustic timing

The cached Whisper Large V3 runtime successfully aligned the exact frozen English
text to all five matching 90-second development audio artifacts. This was forced
alignment, without a new transcription or translation. Operational success means
the runtime, exact source mapping and resource guards passed; it does not establish
the accuracy of the returned acoustic boundaries.

The immutable [run index and span audit](../data/benchmarks/phase42-20261130/forced-alignment-index-20261130T0601/report.json)
binds every source, audio, native result, execution record, worker snapshot and
manifest by SHA256. All 3,520 nonwhitespace source characters are represented by
native word spans. No missing text was fabricated, wording corrected or reference
quality tier promoted.

| Scene | Native records | Source characters | Zero-duration records | Other suspicious records | Model loading | Alignment | Worker wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Groundhog Day 02 | 226 | 894 | 12 | 1 | 2.455 s | 1.879 s | 8.488 s |
| Severance 01 | 105 | 501 | 3 | 3 | 2.437 s | 1.713 s | 8.250 s |
| Severance 02 | 136 | 607 | 1 | 1 | 2.311 s | 1.633 s | 8.011 s |
| The Hateful Eight 03 | 156 | 737 | 3 | 0 | 2.339 s | 1.718 s | 8.123 s |
| World War Z 03 | 176 | 781 | 4 | 1 | 2.338 s | 1.745 s | 8.167 s |

Unmatched lexical text is empty in every scene. Matching supplied characters to
native records is an accounting check, not evidence that every supplied word was
spoken. Native probabilities, token IDs and all word/segment records are preserved
in each `output/native-result.json`; `output/report.json` adds exact scene-global
`canonical_char_span`, original text and diagnostic flags without replacing the
native records. Both `start`/`end` and `start_seconds`/`end_seconds` are available.
Token IDs remain native evidence; individual token acoustic boundaries are not
invented.

The [derived native token ledger](../data/benchmarks/phase42-20261130/native-token-ledger-20261130T060954/report.json)
records all 1,091 saved token-ID occurrences and their enclosing native word IDs.
Individual token character spans, token timestamps, raw token/frame alignment
paths and per-token probabilities are explicitly null with an unavailable reason.
Static inspection of source files matching the actual container hashes confirms
that CTranslate2 exposes `result.alignments` and `result.text_token_probs`
internally, but `faster-whisper.find_alignment` reduces them to word intervals
and mean word probabilities. The public stable-ts result received and serialized
word records, not those low-level arrays. They were not captured in these runs
and cannot be recovered from the saved JSON. Word probability is a mean over
underlying token probabilities, not a per-token posterior. Ledger ordinals describe
saved list order and do not claim decoder positions. This CPU-only ledger leaves
all five original runs untouched and performs no new alignment.

The first Groundhog Day word, `Rocky`, receives 0.00–3.56 s rather than a clean
speech boundary. Several words in the repeated `stay for a while longer` passage
collapse to zero-duration intervals near 28.66 s. Other scenes also have zero and
long intervals. Consumers must retain these flags and abstain from claiming valid
word timing where they matter. The frozen Groundhog `ate` wording remains unchanged
despite the documented ate/hate dispute. World War Z's final clipped `I have `
remains incomplete; alignment does not fill in speech beyond the clip.

One scalar reporting defect is explicitly corrected by the separate CPU-only
span audit: the immutable Severance 02 run reports 609 mapped nonwhitespace
characters because two multiword native records include internal separator
spaces. Its exact spans and native records are correct; true coverage is 607/607.
The current helper fixes this scalar and has a regression test. The original
reports are preserved; their actual worker SHA is
`099b9edb325a7de6110bb5fb6bb2f0ed933b55fad9f14fda5127b0dd50da7b78`,
with byte-identical `worker-source.py` snapshots in every run. Current host code
must not be described as the exact code executed before this accounting fix.

## Actual runtime and fixed configuration

The import-only [container preflight](../data/benchmarks/phase42-20261130/forced-alignment-runtime-preflight.json)
inspected the actual pinned image before model loading:

- Image `sha256:842c2a4ea134224e4daeb7478632a2ce1295d576c8b1d8eca97f56b8404f13ed`.
- Python 3.12.3; Torch 2.6.0+cu124; stable-ts-whisperless 2.19.1;
  faster-whisper 1.2.1; CTranslate2 4.8.1.
- Cached `Systran/faster-whisper-large-v3`, revision
  `edaa852ec7e145841d8ffdb056a99866b5f0a478`; all cached model files rehashed
  against the prior pinned identity before each invocation.
- Actual loaded device `cuda`, compute type `float16`; cached configuration has
  ten alignment heads. Imported library source files, actual bound method
  signatures and the worker SHA are recorded inside each container run.

Every scene used the same frozen worker and configuration:

```python
model = stable_whisper.load_faster_whisper(
    "/model", device="cuda", compute_type="float16",
    cpu_threads=4, num_workers=1, local_files_only=True,
)
model.align(
    audio, exact_frozen_canonical_text, language="en", token_step=100,
    remove_instant_words=False, original_split=False,
    word_dur_factor=None, max_word_dur=None, nonspeech_skip=None,
    fast_mode=False, suppress_silence=False, vad=False,
    regroup=False, stream=False, verbose=None,
)
```

No silence suppression, VAD, regrouping, duration repair or parameter tuning was
applied. The model's `transcribe`, `transcribe_original` and `transcribe_stable`
entry points were replaced by functions that raise before alignment began.
Stable-ts internally replaces whitespace with one ASCII space and can prepend a
separator; original English bytes and offsets remain authoritative. Source
correspondence uses exact text after this documented whitespace transformation,
never spelling repair or a search across omitted lexical text.

Execution was sequential under the established ASR lock. Docker used
`--network none --read-only --memory=16g --memory-swap=16g --cpus=4`, GPU access
and a 1 GiB temporary filesystem. Only the exact English transcript, audio,
contract, cached model files, Torch Hub cache and worker entered read-only mounts;
one new output directory was writable. No dataset/reference parent directory,
Bulgarian text, corrections, judgments, holdout media or original media library
was mounted. Inputs were not modified and no checkpoint was downloaded.

All live guards passed: at least 8 GiB host available RAM, 2 GiB GPU free memory
and 10 GiB disk reserve. The minimum observed available RAM was approximately
15.59 GB and minimum GPU free memory 7,102 MiB. Worker peak RSS was 3.80 GB.
Whole-device GPU used/free memory is separately recorded and includes other services.
Per-process GPU allocation is null: the host Docker client tree does not identify
the worker's GPU PID reliably. Container worker high-water RSS is the application
memory measurement; the host Docker client's RSS is not substituted for it.
Recorded host wall time excludes input/model fingerprinting, which was not timed.

## Comparison with existing Parakeet timing

The CPU-only [comparison report](../data/benchmarks/phase42-20261130/source-timing-comparison-20261130T0559/report.md)
and [complete evidence](../data/benchmarks/phase42-20261130/source-timing-comparison-20261130T0559/report.json)
compare these estimates with both saved Parakeet controls and silence-aware
midpoint words on exactly matching audio hashes. No new Parakeet inference or
ownership reconstruction occurred.

Timing correspondence requires a monotonic exact lexical block of at least three
words, unique in both sequences. Short or repeated blocks and suspicious native
intervals are excluded from aggregate differences and retained in an exclusion
ledger. Text normalization for correspondence preserves contractions and does
not change either hypothesis. Records include the source character spans,
Parakeet native indices, both literal texts, both intervals and signed deltas.

Across the ten paired scene/condition comparisons, median absolute start
differences are 0.152–0.280 s and end differences 0.140–0.260 s. These values show
agreement between estimated timing methods on selected defensible textual
correspondences. They do not measure independently verified acoustic accuracy,
and the two Parakeet conditions are correlated. Repetitions can still make local
text correspondence uncertain. No method's boundaries were used to overwrite
the other.

## Reproduction and immutable outputs

Do not repeat the completed inference to continue subtitle reconstruction. Read
the explicit report identities in the index instead of choosing a recent folder.
The five run directory names are:

```text
forced-alignment-groundhog-day-02-20261130T055538-97cff819a3
forced-alignment-severance-01-20261130T055741-ab23dd75b4
forced-alignment-severance-02-20261130T055753-b569e7fd37
forced-alignment-the-hateful-eight-03-20261130T055804-7d65210d63
forced-alignment-world-war-z-03-20261130T055815-5cfd17968e
```

They reside under ignored `data/benchmarks/phase42-20261130/`. Each has
`command.json`, `contract.json`, `execution.json`, durable logs, `worker-source.py`,
`output/report.json`, `output/native-result.json` and a complete hash manifest.
The exact Docker argv is in its own `command.json`.

For a separately authorized repetition, the focused launcher command is:

```bash
.venv/bin/python -m benchmarks.forced_alignment \
  --sample-id groundhog-day-02 \
  --output-root data/benchmarks/phase42-20261130
```

It creates a fresh directory and refuses unknown/holdout scene IDs. This command
is documented for reproducibility; no additional inference is needed or proposed
here. Ordinary validation is CPU-only:

```bash
.venv/bin/python -m unittest tests.test_benchmark_forced_alignment -v
.venv/bin/ruff check benchmarks/forced_alignment.py tests/test_benchmark_forced_alignment.py
```

All thirteen focused tests pass. They cover exact offsets, repetitions,
contractions, multiword native records, the ate/hate mismatch, missing phrases,
zero/invalid/overlapping intervals, immutable image and isolated mounts, fixed
configuration, holdout rejection and preserved failed-run metadata.
