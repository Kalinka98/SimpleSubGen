# Phase 3.1 — Translation execution preflight

The three authorized `severance-01` sentence jobs completed successfully on 29 November
2026. Each produced eight nonempty outputs for the same eight frozen English units. All
24 outputs ended with a configured EOS token, with no generation-cap, repetition,
truncation, structured-output or surrounding-commentary flags. Semantic translation
quality remains unevaluated. The remaining twenty-seven jobs have not run.

## Compatibility and identity

The new evaluation-side adapter verifies the immutable preparation manifest, exact job,
English export, frozen units, original reviewed English source and registration/audio
lineage before projecting `source_quality_tier` and `source_identity` into the historical
evaluator's contract. The projection exists only in evaluation memory. The prepared
English inputs and historical evaluator calls are unchanged.

All three actual outputs passed `translation-bind`, which has no Bulgarian reference
argument. A guarded file-open/stat audit also verified the three bindings without opening
or inspecting Bulgarian reference, correction or review files. Synthetic Bulgarian
fixtures exercise the later reference-backed evaluation path, including identity rejection;
no operator Bulgarian material was used. See [the compatibility contract](prepared-translation-evaluation.md).

Exact shared identities:

| Artifact | SHA256 |
| --- | --- |
| Thirty-job preparation report | `bbff3adf11b755dd53fac65cad36e29597c4646048bbdbc5e4c1936db8c27b00` |
| Prepared English transcript | `11db3b119a4b6ee12902fdbb438ae43108f482c327a7446e08268c1b655c543b` |
| Frozen sentence units | `49c416ad4ef7b468538d80ebf1edb53f343dd0308756533233d01c41a3ac2090` |
| Original reviewed English source | `bd5d006e8fbfb7d2be3e69a22fe88079d2401555a5e0734cce31af3acff8eecf` |
| Audio lineage from sample manifest | `19d00dc48ab69402368d7a3b9b900b70d63a6e466b086e5e4275764fb98ecc30` |

Audio lineage identifies stream 1, original offset 1800 seconds and duration 90 seconds.
The adapter verifies the exact sample-manifest hash and those stored audio/media identities;
it does not reopen media or audio. It validates every output's source IDs, text, character
ownership, order and timing. No grouping or source edits occurred.

## Local runtime and results

All three pinned images and existing caches were available locally. Execution used no
downloads, with Docker `--pull never` and `--network none`. The worker fingerprinted actual
model assets against the immutable preparation before loading them.

| Backend | Pinned image ID | Local model revision |
| --- | --- | --- |
| NLLB 600M | `sha256:842c2a4ea134224e4daeb7478632a2ce1295d576c8b1d8eca97f56b8404f13ed` | Mixed recorded upstream asset snapshots; no single revision claimed |
| TranslateGemma 4B | `sha256:42716c35ed61ed9a13ffbd3a0df93f80a4d64abfe0192b0e02ac0991997c8cdf` | `10042cb0e6e7fdce748996a71dc3dc432a4e0c89` |
| EuroLLM 9B | `sha256:e2b3107a9e8d81540ec2dcf63d12982cd1d249dfcfa243e26fd92902409096af` | `f7ae2bc3bcbb538c0b93fa6cfbf388d9898b1ace` |

Image IDs above were checked for local availability and pinned in successful launch commands.
Actual daemon observations independently confirm the Gemma and EuroLLM IDs. NLLB's daemon
observation is unavailable, as detailed below. Worker benchmark source hashes identify mounted
code separately from image identity; they do not identify baked application modules.

| Condition | Exact run ID | Observed loaded precision | Outputs |
| --- | --- | --- | --- |
| NLLB sentences | `20261129T171416-57d2c14e74b5` | FP16 parameters; no quantization exposed | 8/8 |
| TranslateGemma sentences | `20261129T171814-d6e6fa1a2b4e` | BF16 parameters; no quantization exposed | 8/8 |
| EuroLLM sentences | `20261129T171854-ee2da0aa1acc` | NF4, double quantization, FP16 compute; uint8 quantized storage and FP16 remaining parameters | 8/8 |

| Condition | Asset hashing | Model load | Translation | Worker total | Run wall total |
| --- | ---: | ---: | ---: | ---: | ---: |
| NLLB | 2.36 s | 20.38 s | 2.50 s | 25.45 s | 26.76 s |
| TranslateGemma | 8.91 s | 15.83 s | 10.96 s | 36.09 s | 37.38 s |
| EuroLLM | 22.69 s | 33.74 s | 15.60 s | 72.22 s | 73.49 s |

Wall time covers the saved benchmark run, including its worker setup; it excludes separate
host preflight and post-run binding. Model unloading is recorded separately in each manifest.

| Condition | Peak process-tree RSS | Peak process GPU | Peak whole-device GPU | Minimum free device GPU |
| --- | ---: | ---: | ---: | ---: |
| NLLB | 4,508,811,264 B | 1,350 MiB | 2,202 MiB | 9,727 MiB |
| TranslateGemma | 5,735,473,152 B | 8,416 MiB | 9,309 MiB | 2,620 MiB |
| EuroLLM | 16,218,345,472 B | 6,346 MiB | 7,250 MiB | 4,678 MiB |

Process-tree RSS is sampled and can count shared pages more than once; it is not a cgroup
peak. Whole-device GPU usage includes other applications. All guards remained satisfied:
minimum host available RAM was 16,614,477,824 / 17,761,550,336 / 17,092,513,792 bytes for
NLLB/Gemma/EuroLLM respectively. Each run reported 2,355 bytes of peak scratch usage. Full
resource observations and unavailable-metric explanations remain in the manifests and report.

| Condition | Native input tokens | Input bound | Native output tokens | Output bound |
| --- | ---: | ---: | ---: | --- |
| NLLB | 6–38 | 512 | 5–45 | 512 total decoder tokens |
| TranslateGemma | 78–102 | 2,048 | 4–54 | 512 new tokens |
| EuroLLM | 42–69 | 3,584 | 4–47 | 512 new tokens |

Input truncation was disabled. Counts follow each native tokenizer and include its special
tokens as documented in the output metadata; NLLB output count excludes the decoder start.
Native `generate` stop reasons are not exposed. Final-token EOS observations and generation
limit checks supply termination evidence without inventing a native stop reason. Raw decoded
output is preserved alongside every unit. Heuristic screening cannot establish translation
faithfulness, fluency, terminology accuracy or missing meaning.

## Isolation and receipt recovery

Execution was sequential on the existing RTX 3060. Prepared limits remained: 16 GiB container
memory with no swap growth, four CPUs, 8 GiB available-host-RAM reserve, 2 GiB free-device-VRAM
reserve and 10 GiB free-disk reserve. Worker observations confirm `memory.max=17179869184`,
`memory.swap.max=0`, `cpu.max=400000 100000` and loopback-only network interfaces for all three.

The Gemma/EuroLLM daemon receipts also confirm the pinned images, read-only root filesystem,
network isolation, GPU request and exact five bind mounts. Models, benchmark code and the two
English input files were read-only; only the dedicated output directory was writable. No
Bulgarian reference, correction, inventory, registration, media or audio mount was present.

NLLB's inference completed successfully, but the launcher's initial Docker inspection raced
container creation. Its original failed launcher attempt, unavailable receipt and complete
inference run remain byte-for-byte unchanged. The receipt loop now retries within the same
bounded ten-second startup window. A separate explicit CPU-only adoption validated NLLB's
exact successful command/run, frozen inputs, model hashes, observed precision, complete outputs,
worker limits and isolated network before binding the result. It did not repeat inference.

NLLB's actual daemon image/mount/root-filesystem observations remain unavailable. Its successful
recorded command pins the image and mount arguments; worker evidence confirms runtime limits,
offline operation and loaded precision. These evidence types remain distinct. See the
[recovery record and exact command](translation-continuation.md#recorded-nllb-receipt-recovery).

## Reports, preservation and tests

Local machine-readable results are in
[`smoke-report.json`](../data/benchmarks/phase31-20261129/smoke-report.json). It pins every run,
six inference artifacts per run, attempt, receipt, stdout/stderr and evaluation binding. It also
records the immutable plan, current state snapshot, test logs and resume checks. These files
remain under ignored application storage.

Preservation checks confirm 37 original preparation/English/registration files retain their
SHA256 hashes, 35 cached model assets retain size/mtime/ctime, and all ten NLLB run/failed-attempt
files retain their pre-adoption hashes. Each worker independently verified loaded model asset
hashes. Actual Bulgarian references were deliberately excluded from open/hash/stat checks;
media/audio were identified from existing manifest lineage and never mounted. No production,
holdout, original-media or reference changes were made.

The ordinary CPU suite passes **536 tests on Python 3.12.16** and **536 on Python 3.14.10**.
Coverage includes synthetic Bulgarian compatibility, exact identity mismatches, old evaluator
behavior, input preservation, owned-unit accounting, actual precision rejection, offline
commands, resource receipts, bounded execution, successful reuse, changed-artifact rejection,
receipt-race handling and explicit adoption. Ruff (`E4,E7,E9,F`) and `git diff --check` pass.
GPU inference is not part of ordinary tests; only the three authorized real jobs ran.

## Continuing after review

Use the existing state, which contains three completed jobs and twenty-seven pending jobs:

```bash
PLAN="$PWD/data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/report.json"
STATE="$PWD/data/benchmarks/phase31-20261129/translation-execution-20261129T171355-3d8bccafcee5/state.json"

# CPU-only preview: three reuses and twenty-seven proposed jobs.
.venv/bin/python -m benchmarks translation-batch --plan "$PLAN" --state "$STATE"

# After review: run one pending job, preserving the existing completions.
.venv/bin/python -m benchmarks translation-batch \
  --plan "$PLAN" --state "$STATE" --execute --max-new-jobs 1

# After approval for the remaining matrix: run up to twenty-seven new jobs sequentially.
.venv/bin/python -m benchmarks translation-batch \
  --plan "$PLAN" --state "$STATE" --execute --max-new-jobs 27
```

The recorded full-plan preview reused three jobs and proposed twenty-seven; its `new_job_count`
is a preview count. A second invocation selected only the three completed jobs with
`--execute --max-new-jobs 0` and reused all three with zero Docker executions. Resumption checks
exact saved job/run/input/artifact identities rather than modification times or directory order.
See [continuation details](translation-continuation.md) for failed-attempt handling and the
distinction between automatic inference-artifact checks and separately preserved receipt evidence.

NLLB sentence translation is a historical-model control, not an exact V1 segment-translation
baseline. The additional V1-style segment control remains deferred until the initial matrix
has been evaluated. Stop here for review: no remaining matrix jobs or semantic evaluation
against Bulgarian references have been launched. No commits or pushes were made.
