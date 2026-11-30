# Phase 5.0 — Integrated Italian subtitle pilot

The development runner now produces English and Bulgarian subtitle drafts from
the original Italian audio using cached Whisper Large V3, EuroLLM 9B NF4 and CPU
mBERT/SimAlign. The fresh-recognition pipeline completed successfully, but its
drafts remain **partial**: 347/816 English characters (42.52%) and 319/786 Bulgarian
characters (40.59%) receive provisional timing. All generated content remains
recoverable in the complete ledgers and unresolved-content sidecars.

This first Italian integration does not reproduce Phase 4.2's English-source
coverage. Correspondence ambiguity is the largest timing blocker. Successful
execution, EOS and readable exported subsets do not establish recognition,
translation or synchronization accuracy.

## Exact input and immutable executions

The named historical run is actually stored under
`data/benchmarks/runs/20261127T160358-6ae632aa56a9/`, rather than directly under
`data/benchmarks/`. Its manifest, transcript and selected original media bind:

- `/srv/media/tvshows/TV Shows/Elisa di Rivombrosa/Season 2/Elisa di Rivombrosa - S02E01.avi`.
- Audio stream **1**, MP3, 48 kHz stereo, title `Original Audio`.
- Original media SHA-256 `705a585bfef2c021233692ea58b3a2adb5fad3221d6a15cd76f32cfd16bd9724`.
- Clip **180–240 seconds**; reused PCM audio SHA-256
  `2e2080a0a84da20ab4aeb170cd82335ee4adb4ff585729f1762ba6e78f4e794a`.

The pipeline hashes the original file and audio, checks exact historical stream,
clip and ASR identities, and probes current stream metadata. It never selects a
recent run or starts a library scan. Only this 60-second clip was processed.

The [paired comparison](../data/benchmarks/phase50-20261130/comparison-20261130T105956-f7c609a5f373/report.md)
and [complete structured report](../data/benchmarks/phase50-20261130/comparison-20261130T105956-f7c609a5f373/report.json)
bind these explicit executions:

1. The initial saved-recognition pass completed supplied-text alignment and both
   translations. Its CPU launcher then resolved the virtual-environment Python
   symlink to the base interpreter, which lacked the pinned packages. The failed
   execution and actual source snapshots remain unchanged in
   `italian-saved-v1-20261130T063123-2470a328a6e1/`.
2. After fixing the launcher, [the saved-recognition continuation](../data/benchmarks/phase50-20261130/italian-saved-v1-20261130T105154-eed1b1e3a36a/report.json)
   reused both successful GPU stages by explicit report, source, frozen-unit,
   audio and manifest hashes. It performed no repeated GPU inference.
3. [The fresh-recognition pilot](../data/benchmarks/phase50-20261130/italian-fresh-whisper-20261130T105325-d1c8eceb967e/report.json)
   ran the single authorized Whisper recognition, both direct translations and
   CPU correspondence. A durable exclusive claim prevents another fresh ASR
   invocation. No full episode or additional recognition was run.

All directories above live under ignored `data/benchmarks/phase50-20261130/`.
The exact sources executed are preserved in each bundle, with separate worker
dependency snapshots, native results, commands, runtime reports and manifests.

## Multilingual contracts and pipeline

[The thin runner](../benchmarks/integrated_pilot.py) reuses existing components.
There is no new benchmark database, generalized stage engine, production scheduler
or automatic transcript/translation selection.

The explicit `multilingual-v2` contract generalizes dialogue loading, frozen
translation inputs, reconstruction and timing while preserving legacy default
behavior. It accepts media-derived Italian ASR with English/Bulgarian targets;
the reusable contract also declares supported English/Bulgarian routes. Unsupported
routes, extra reference payloads, mismatched source hashes and incomplete ownership
fail validation. Language aliases normalize explicitly; inference uses `it`, `en`
and `bg`. Italian apostrophes/accents and language-specific abbreviation/initial
heuristics retain exact source character spans. Existing English-only contracts
and their reviewed translation-only inputs remain separate.

The inference source contains only its unchanged canonical text, source segments,
ASR provenance, original recognition hash and hash-only media/audio/clip lineage.
Its quality is `media_derived_asr_unverified`, never human-reviewed or verbatim.
Canonical text joins unchanged stripped ASR segment texts with explicit spaces;
untouched native JSON retains original whitespace, punctuation and token evidence.

The ordered pipeline is:

1. Validate and reuse the exact original extracted PCM.
2. Reuse saved Italian recognition, or execute the one explicitly selected fresh
   Whisper control with beam size five, VAD and supplied Italian language.
3. Capture native words/segments before V1 reading-duration adjustment. Preserve
   a separate adjusted-segment view and the actual baked V1 source hash.
4. When necessary, use the same cached Whisper checkpoint for supplied-text
   alignment, with distinct provenance and no recognition call.
5. Freeze bounded Italian dialogue groups: minimum 250, target 375, maximum 500
   characters, preserving full lexical ownership and continuations. This clip
   produces two groups of **338 and 477 characters**, totaling 815. No context
   prompt, speaker inference, proportional timing or text correction is added.
6. Load EuroLLM once; translate the exact shared units directly Italian→English
   and Italian→Bulgarian. Preserve every raw output and native generation telemetry.
7. Rebind every source/target pair to its frozen units and actual candidate hashes;
   run pinned mBERT/SimAlign on CPU. Mutual supplies primary anchors and correlated
   IterMax supplementary evidence under the unchanged hierarchical policy.
8. Export strict acoustic drafts and a separate bounded display condition.

[The runtime helper](../benchmarks/integrated_runtime.py) uses existing immutable
images `842c2a4…f13ed` for Whisper and `e2b3107…096af` for EuroLLM. Cached model
files are rehashed before loading. Actual observed loading is CUDA FP16 for
Whisper and NF4 double quantization with FP16 compute for EuroLLM, including
quantized parameter inventory. CPU correspondence remains the pinned cased mBERT
revision `3f076fdb1ab68d5b2880cb87a0886f315b8146f8`, CPU FP32, four threads.

GPU models execute sequentially, release before the next stage and retain the
established GPU locks. Docker uses network none, a read-only filesystem, exact
read-only input/model/code mounts, 16 GiB memory/swap limits, four CPUs and a 1 GiB
temporary filesystem. Only new stage outputs are writable. The pinned Whisper
configuration receives `TARGET_LANGUAGES=en,bg` and
`PREFERRED_AUDIO_LANGUAGE=en,fr,it,es,ja,de` explicitly.

Bulgarian references, corrections, semantic review notes and terminology choices
enter neither mounts nor prompts. CPU model work uses local-only loaders, offline
settings and the existing Python network/file-input guard in the isolated environment;
this guard is not kernel isolation of arbitrary native code. No model or package
was downloaded and no production dependency changed.

## Recognition and timing evidence

Fresh Whisper produced exactly the same **815-character** Italian canonical text
and 31 segment texts as historical V1. Segment starts match; fourteen native ends
differ from V1's adjusted ends, by at most 0.826 seconds. Native recognition retains
143 word records and two flagged intervals. The saved-source forced alignment
retains 139 word records and two flagged intervals. Both keep exact source spans,
native token IDs, word probabilities and suspicious records without repair.

The fixed fallback rule requires exact text mapping and at least 95% reliable
nonwhitespace source-character coverage. Fresh native evidence reaches **99.41%**;
no second supplied-text alignment was needed. Individual flagged boundaries still
abstain. This operational threshold is not a calibrated acoustic accuracy score.
If timing is absent or unsuitable, the runner preserves native evidence and records
the separately authorized existing-checkpoint forced-alignment fallback.

Low-level token/frame paths and per-token probabilities are not exposed by the
saved stable-ts result; they remain unavailable rather than being synthesized.
No Italian reference was verified. Text agreement between recognizers and user
viewing comprehension cannot establish Italian transcription accuracy.

## Strict and adjusted display comparison

[Display optimization](../benchmarks/display_timing.py) copies strict results and
adds at most 0.25 seconds before / 0.5 seconds after an already-supported cue.
Configuration accepts bounded 0–1 second overrides. Known clip edges, neighboring
source-word estimates, existing cue order and the readability profile cap changes.
Even flagged foreign finite intervals constrain extension. Existing unowned
overlapping estimates prevent extension. Gaps are never declared silence.

Each adjustment records original acoustic bounds, display bounds, amounts,
neighbor evidence, uncertainty and remaining constraints. All native words remain
unchanged. Unsupported phrases, ambiguous paths and unresolved text acquire no
invented timing. The strict condition remains separately inspectable.

| Recognition / timing | Language | Timed chars / total | Cues | >20 CPS | Duration violations | Line overflows |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Saved + forced, strict | English | 395 / 816 | 9 | 2 | 1 | 0 |
| Saved + forced, display | English | 395 / 816 | 9 | 1 | 1 | 0 |
| Saved + forced, strict | Bulgarian | 260 / 786 | 8 | 3 | 1 | 0 |
| Saved + forced, display | Bulgarian | 260 / 786 | 8 | 0 | 1 | 0 |
| Fresh native, strict | English | 347 / 816 | 10 | 4 | 4 | 0 |
| Fresh native, display | English | 347 / 816 | 10 | 2 | 1 | 0 |
| Fresh native, strict | Bulgarian | 319 / 786 | 9 | 3 | 3 | 0 |
| Fresh native, display | Bulgarian | 319 / 786 | 9 | 1 | 1 | 0 |

All exported V2 cues are chronological and nonoverlapping. Fresh optimized English
median/max CPS is 16.20/28.90; Bulgarian 15.71/20.48. One overlong source-supported
cue remains per output; it is not shortened by arbitrary allocation. English has
469 unresolved target characters and Bulgarian 467. Retained-path ambiguity affects
421 English and 437 Bulgarian characters; unsupported/boundary reasons can overlap
these counts. The comparison JSON preserves exact reason ledgers, per-cue durations,
line lengths, CPS, alternative paths and original source evidence.

Display adjustment changes neither target-character coverage nor source estimates.
The difference between forced and native subsets demonstrates sensitivity to timing
evidence, not superiority of either method. The Phase 4.2 parameters were not tuned
to this clip or relaxed to hide unresolved content.

## Source-based semantic review

Both runs generate identical target strings: 816 English and 786 Bulgarian
characters. All four unique bounded outputs, eight instances, were inspected.
The [semantic review](../data/benchmarks/phase50-20261130/semantic-review-20261130T110202-13e2e1723eac/report.md)
and [exact candidate/unit/source evidence](../data/benchmarks/phase50-20261130/semantic-review-20261130T110202-13e2e1723eac/report.json)
record an AI source-text-only assessment by the integrating assistant. Identities
were visible; there was no independent human, audio or blinded assessment.

V1 English turns `Antonio` into a Commission implementing-acts sentence and adds
an unsupported question to `Sire`. Grouping avoids these specific additions and
improves the continuity of the apology. Important errors remain: V2 English
reverses the participant relationship in “as your subject,” Bulgarian changes a
present assessment into a future event, and Bulgarian has a conspicuous grammatical
agreement error. Long groups flatten conversational responses and punctuation.

The opening Italian, unfamiliar `Teristori` form and legal phrase remain uncertain
ASR evidence. No intended wording is reconstructed, no name is silently corrected,
and no glossary is generated. There are no observed instruction echoes, empty
outputs or generation caps in the eight bounded instances; every output ends with
configured EOS. These execution facts do not certify semantic fidelity.

No WER, translation-accuracy score or lexical imitation score is claimed against
unverified Italian or generated V1 output. Missing SRT cues are separately reported
as unresolved reconstruction, rather than automatically called translation omissions.

## Performance and resource scope

| Fresh pipeline stage | Asset hashing | Loading | Model work | Recorded complete stage |
| --- | ---: | ---: | ---: | ---: |
| Whisper recognition | 2.748 s | 5.903 s | 8.915 s | 24.710 s |
| EuroLLM, both targets | 24.584 s | 35.514 s | 39.060 s | 103.321 s |
| CPU correspondence | 0.797 s | 4.528 s | 1.089 s | 7.367 s |

Grouping takes 0.013 seconds. The fresh pipeline records **144.490 seconds** through
reconstruction and **147.132 seconds** including local playback preparation, ending
before final metadata/snapshot serialization. These scopes include input and model
fingerprinting. A separate outer CLI stopwatch was not captured, so full process
wall including finalization is explicitly null in the comparison report.

The saved initial attempt took 102.302 seconds before its CPU-launch failure;
the continuation took 19.964 seconds with GPU reuse. These are separate execution
scopes, not a continuous end-to-end latency. Historical V1 records 50.684 seconds,
with a different translation model and cache/contention conditions; this is not a
controlled throughput ranking. No expensive stage was rerun to repair the launcher.

The preserved V1 manifest separately records 9.499 seconds media fingerprinting,
3.443 seconds Whisper loading, 5.109 seconds language detection and 6.167 seconds
recognition. NLLB loading takes 9.187 seconds, with 3.647/3.183 seconds English/
Bulgarian translation. It also performs extraction, while V2 reuses PCM and prepares
a video preview. Historical V1 native generation-token/termination details are
unavailable; they are not reconstructed from its translated strings.

Actual fresh worker peak RSS is 3.804 GB for Whisper, 13.413 GB for EuroLLM and
0.870 GB for CPU correspondence. Host Docker client RSS is recorded separately
and is not application memory. Whole-device GPU used memory peaked at 9,103 MiB
and includes existing services; minimum free memory was 2,826 MiB. Per-process GPU
allocation is null because a reliable Docker host-PID mapping is unavailable.
All live guards passed: 8 GiB available host RAM, 2 GiB GPU free and 10 GiB disk.
Minimum observed host available RAM was 12.210 GB. Measurements cover this clip,
not full-episode capacity or unattended recovery.

## Play the original clip and compare

The local Matroska playback clip contains source video decoded from exactly
180 seconds and re-encoded for inspection, plus the exact saved PCM copied without
audio re-encoding. Decoded PCM hashes match for both local clips. The source file
is unchanged. Twelve comparison playback graphs and all SRT cue counts validate.
Actual English/Bulgarian cues, video and visible partial-coverage banners were
rendered and inspected; no human listening/synchronization verification is claimed.

```sh
pilot=data/benchmarks/phase50-20261130/italian-fresh-whisper-20261130T105325-d1c8eceb967e
sh "$pilot/playback/v1.en.sh"
sh "$pilot/playback/v1.bg.sh"
sh "$pilot/playback/v2.en.display.sh"
sh "$pilot/playback/v2.bg.display.sh"
# Replace display with strict for the native-interval comparison.
```

Each V2 `.clip-relative.srt` has a mandatory `.coverage.json` and complete scene
ledger. Separate `.media-relative.srt` views add 180 seconds exactly once. Playback
scripts use the clip-relative view with the extracted video, without another
offset. Do not combine the media-relative view with that local clip. V1 copies
remain byte-identical; separate comparison provenance sidecars retain the historical
last-cue extension to 60.193 seconds without silently trimming it.

The integrated command is runnable, but the authorized jobs are already complete:

```sh
# A new downstream experiment; would execute existing cached GPU models.
.venv/bin/python -m benchmarks integrated-pilot --recognition saved-v1 \
  --output-root data/benchmarks/phase50-20261130

# Focused CPU continuation using explicitly bound completed GPU stages.
.venv/bin/python -m benchmarks integrated-pilot --recognition saved-v1 \
  --reuse-stages data/benchmarks/phase50-20261130/italian-saved-v1-20261130T063123-2470a328a6e1/report.json \
  --output-root data/benchmarks/phase50-20261130
```

The single `fresh-whisper` mode requires `--previous-pilot` naming a successful
saved-recognition report; its durable claim is already consumed. No additional
inference is needed to inspect the delivered results.

## Validation and next review

Both Python 3.12 and 3.14 ordinary suites discover 953 cases: **951 pass, two existing
opt-in model tests skip**. The 81 new tests cover multilingual validation/routes,
language boundaries, frozen ownership, identity tampering, reference isolation,
native capture before adjustment, model release, fixed images/mounts/guards,
strict/display invariants, clip offsets, continuation and the one-recognition claim.
Scoped Ruff and `git diff --check` pass. Legacy controlled outputs and IDs also
match the committed historical implementation exactly.

The [preservation audit](../data/benchmarks/phase50-20261130/preservation-after.json)
checks all 1,193 protected historical files, the original media/audio identities,
new manifests and pinned model assets. Reference preservation is a separate byte-hash
check, not a reference-text input to development or inference.

The next review should inspect Italian source wording and timing, the English role
reversal, Bulgarian errors and the large ambiguous correspondence regions. The
current partial coverage is the main reconstruction blocker. A separately reviewed
Italian correspondence experiment and independent listening are needed before a
full-episode pilot. Do not infer production readiness from the successful execution.

Stop before full episodes, new model acquisition, terminology-conditioned inference,
automatic correction, holdout use or production integration. No original media,
references or historical artifacts were overwritten; no commit or push was made.
