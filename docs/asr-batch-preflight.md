# ASR batch execution preflight — 28 November 2026

The actual batch runner completed exactly one pending Whisper inference for `groundhog-day-01`.
The new ledger has six completed jobs (five historical reuses and this smoke job), 54 pending,
zero failed and zero running. No remaining matrix job was executed.

## Configuration, cache and runtime evidence

The supplied environment additions in `benchmarks/asr_batch.py` are preserved and covered by
regression tests. The generated Docker command explicitly sets:

```text
TARGET_LANGUAGES=en,bg
PREFERRED_AUDIO_LANGUAGE=en,fr,it,es,ja,de
```

The pinned image is
`sha256:842c2a4ea134224e4daeb7478632a2ce1295d576c8b1d8eca97f56b8404f13ed`.
Its baked preferred-language default is still the string `"en"`. Both preflight and the actual
loaded Whisper wrapper confirm the effective targets `en,bg` and preferences `en,fr,it,es,ja,de`.
The production configuration package and image were not changed.

The exact baked stable Whisper Silero loader loaded a CPU `RecursiveScriptModule` in 2.77 seconds
with `/torch-cache` mounted read-only, networking disabled and Python socket connections additionally
blocked. All 124 cache file hashes were unchanged before/after loading and after the GPU smoke.
The inference also completed offline with that same read-only cache. See the immutable
[image/cache evidence](../data/benchmarks/datasets/expanded-asr-20261128/preflight-20261128/preflight-report.md).

There are three separate source identities:

- Plan `code_sha256`: orchestrator host files, including host configuration. Only the benchmark
  package is mounted into inference; these hashes do not attest baked application code.
- Manifest `runtime.adapter_sha256`: benchmark files observed by the worker in its mounted package.
- Manifest `runtime.v1_runtime`: actual imported V1 module paths/hashes and effective loaded wrapper
  configuration. These are captured inside the inference worker after Whisper loads.

The smoke's baked `transcription/model.py` hash is
`b6404929a370615d9f5738b6a04919f4c5ebfccef4ffd10ee8c1cfd90f8b8e39`, matching the recorded
Phase 0 V1 source and the host algorithm. The transcriber and core/config-loader hashes also match.
Checkpoint files and effective control settings match the intended historical control: float16,
beam size five, VAD enabled, supplied English language and original reading-duration adjustment.
The baked configuration default differs from the host and is handled by the explicit environment.
The image's different translation implementation is unused by this ASR job.

Groundhog Day 02's historical manifest did not record an image ID or baked V1 source hashes.
Compatibility is supported by source/settings/assets and the recorded runtime fields; exact
historical container identity cannot be reconstructed. New smoke evidence records the pinned image
in the batch binding and actual imported V1 sources in the manifest.

Observed smoke packages include Torch 2.6.0+cu124, faster-whisper 1.2.1,
stable-ts-whisperless 2.19.1 and CTranslate2 4.8.1. Full versions are in the manifest.

## Bounded execution and immutable plans

`--max-new-jobs N` accepts a positive integer and bounds newly started inference or CPU replay
attempts per invocation. A failed attempt consumes one slot. Reused, already completed and recovered
jobs consume none. Later compatible historical runs still bind after the limit or a failure;
failure stops further new work. Preview remains the default without `--execute`.

Created [batch-plan.v2.json](../data/benchmarks/datasets/expanded-asr-20261128/batch-plan.v2.json)
and [batch-state.v2.json](../data/benchmarks/datasets/expanded-asr-20261128/batch-state.v2.json).
Original `batch-plan.json` and `batch-state.json` retain their exact hashes. The v2 plan ID is
`63049fe45c095615b3a4dd500b84afedc3a6b9e44fabfa9aa5a92198c0aa8243`.

Executed once through the real runner:

```bash
asr_work="$PWD/data/benchmarks/datasets/expanded-asr-20261128"
.venv/bin/python -m benchmarks asr-batch-run \
  --plan "$asr_work/batch-plan.v2.json" --state "$asr_work/batch-state.v2.json" \
  --execute --max-new-jobs 1
```

Job `cab18d81877d17e5c39678b0` produced run `20261128T205230-7a8fc2e06e1c`. Its exact directory,
command, logs and manifest/transcript hashes are in the v2 ledger and
[smoke verification](../data/benchmarks/datasets/expanded-asr-20261128/preflight-20261128/smoke-report.json).
There was exactly one new attempt, one complete manifest and worker exit code zero.

Preview resume validated that completed binding without changing ledger bytes, creating another
attempt or changing the manifest/transcript. Execution-resume behavior is also covered by unit tests.
Repeating the command with `--execute --max-new-jobs 1` advances to the next pending job; the
completed Whisper job is skipped. That second execution has not been run.

## Smoke result and limitations

The transcript is English with 36 nonempty segments and 167 whitespace-delimited words. Structural
validation and output screening passed; semantic accuracy remains unverified. V1's reading-duration
extension puts the final cue end at 90.34 seconds for the 90-second audio; it is preserved unchanged.
Native word timestamps remain unavailable, and cue ends are reading-adjusted segment times.

| Measurement | Observed |
| --- | ---: |
| Complete run wall time | 27.598 s |
| Model loading | 11.203 s |
| Transcription | 12.940 s |
| Peak process-tree RSS | 3.637 GiB |
| Minimum host-available RAM | 15.522 GiB |
| Peak whole-device GPU memory used | 6,095 MiB |
| Minimum device free VRAM | 5,834 MiB |
| Application process GPU memory | Unavailable: private PID namespace prevents reliable host PID mapping |
| Guard violations | None |

Actual cgroup ceilings were 16 GiB RAM, zero extra swap and four CPUs. The 8 GiB host RAM reserve,
2,048 MiB free VRAM reserve and 10 GiB disk floor remained enforced. Inference had only loopback
networking, a private PID namespace, read-only individual audio/origin/model/cache/code mounts and
dedicated writable output/temporary storage. No references, parent dataset or original media were
mounted. Evaluation ran afterward in a separate CPU process.

The [CPU evaluator report](../data/benchmarks/datasets/expanded-asr-20261128/preflight-20261128/evaluations/reports/20261128T205334-2e347927fd96/report.md)
successfully scored the new candidate, retaining the five older scores in a separate verified tier.
The new result uses an **unverified embedded reference** and is approximate:

| Metric | Raw | Normalized |
| --- | ---: | ---: |
| WER | 93.7500% | 86.0000% |
| CER | 81.5939% | 77.9559% |
| Word substitutions / deletions / insertions | 13 / 3 / 74 | 3 / 3 / 80 |

The reference includes a music annotation; its cue spans cover 34.85% of the clip. Those facts do
not establish whether the additional ASR words are correct. Listening and verbatim reference review
are required before treating this distance as ASR accuracy. No reference was promoted, corrected or
exposed during inference, and the smoke result supports no new model ranking.

## Continuing after review

For one further pending attempt, use the bounded execution command above. The next pending job is
Groundhog Day 01 Parakeet control. For the remaining matrix after review, omit the bound:

```bash
.venv/bin/python -m benchmarks asr-batch-run \
  --plan "$asr_work/batch-plan.v2.json" --state "$asr_work/batch-state.v2.json" --execute
```

For a safe resume preview, omit `--execute`. Evaluate separately after execution:

```bash
.venv/bin/python -m benchmarks asr-batch-evaluate \
  --plan "$asr_work/batch-plan.v2.json" --state "$asr_work/batch-state.v2.json" \
  --output-root "$asr_work/preflight-20261128/evaluations"
```

Each evaluation creates a unique report directory; use its printed path. Do not select results by
modification time. Source/code/reference changes require a new immutable plan and matching state.

## Verification and stopping point

All **275 ordinary tests pass on Python 3.12.16 and Python 3.14.10**. Tests cover required Docker
environment, positive bounded execution, reuse/recovery/replay accounting, failure handling, resume
and actual runtime provenance. Changed files pass Ruff; full E4/E7/E9/F checks and diff checks pass.
Logs and exact checks are in the local preflight directory and smoke verification export.

All 352 files snapshotted before execution retain their hashes, including original plans/states,
prepared samples, references and historical inference/evaluation artifacts. Source media and
production behavior remain unchanged. Holdout samples were not prepared, inferred or evaluated.

Stop for review here. Fifty-four inference jobs remain pending. No commit or push was made.
