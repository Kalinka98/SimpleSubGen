# Translation execution and continuation

The Phase 3.1 launcher executes the existing immutable thirty-job preparation one job at a
time. Its default is a CPU-only preview. A separate execution state records completed jobs by
their exact planned job ID, run ID, frozen input hashes and output artifact hashes. It never
selects a run by directory ordering or modification time.

The authorized smoke test contains only `severance-01--nllb-sentences`,
`severance-01--translategemma-sentences` and `severance-01--eurollm-sentences`. The remaining
twenty-seven jobs require a subsequent review before execution. This document provides their
continuation commands; it does not authorize or launch them.

## Preparation and state

Use the original preparation without regenerating or editing it:

```bash
PLAN="$PWD/data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/report.json"

.venv/bin/python -m benchmarks translation-execution-init \
  --plan "$PLAN" \
  --output-root data/benchmarks/phase31-20261129
```

Initialization prints the newly created `state.json` path. Record that exact path for every
subsequent invocation. Do not initialize another state when resuming this batch. The
[Phase 3.1 report](phase31-translation-preflight.md) records the actual smoke-test state and
its successful run identities.

The actual Phase 3.1 state is:

```bash
STATE="$PWD/data/benchmarks/phase31-20261129/translation-execution-20261129T171355-3d8bccafcee5/state.json"
```

Initialization validates all prepared English transcript and unit hashes and their source-only
schemas. It checks every prepared Docker argument against the unchanged offline execution
recipe. It opens no Bulgarian reference, operator correction, registration or inventory file.
The original English reviewed source is identified by hash in the preparation; the evaluation
adapter separately validates its full registration and audio lineage outside inference.

## Bounded smoke test

The three conditions share the same eight owned sentence units, transcript hash
`11db3b119a4b6ee12902fdbb438ae43108f482c327a7446e08268c1b655c543b` and frozen-unit hash
`49c416ad4ef7b468538d80ebf1edb53f343dd0308756533233d01c41a3ac2090`.

Preview the three jobs in their intended execution order:

```bash
.venv/bin/python -m benchmarks translation-batch \
  --plan "$PLAN" --state "$STATE" \
  --job-id severance-01--nllb-sentences \
  --job-id severance-01--translategemma-sentences \
  --job-id severance-01--eurollm-sentences \
  --max-new-jobs 3
```

Adding `--execute` executes those exact three jobs sequentially. Repeating the command after
success validates and reuses the three bindings, with zero new inference jobs. Completed jobs
do not consume `--max-new-jobs`. To perform only one pending job, use `--max-new-jobs 1`.

The launcher preserves the prepared image IDs, model paths, model hashes, request settings,
English input bytes, unit ownership and output roots. Its only operational Docker argument
addition is an attempt-specific `--cidfile`. It replaces the prepared UID/GID placeholder with
the current user's numeric identity, without shell execution. While the container is alive,
the launcher saves a filtered daemon receipt containing its actual image ID, memory and swap
limits, CPU limit, network mode, root filesystem mode, GPU request and bind mounts. It does
not save the container environment. The source, unit, model and benchmark-code mounts must
be read-only; `/output` is the sole writable bind mount.

The existing runner retains its 8 GiB available-RAM reserve, 10 GiB disk reserve, 2 GiB free
GPU-memory reserve, 16 GiB container memory/swap ceiling, four CPUs, offline flags and
`--network none`. Only one model runs at a time. No model is downloaded.

## Continuing after review

Preview the entire existing state:

```bash
.venv/bin/python -m benchmarks translation-batch \
  --plan "$PLAN" --state "$STATE"
```

After approval, execute one additional pending job and inspect its immutable invocation report:

```bash
.venv/bin/python -m benchmarks translation-batch \
  --plan "$PLAN" --state "$STATE" --execute --max-new-jobs 1
```

After approval to run all remaining jobs:

```bash
.venv/bin/python -m benchmarks translation-batch \
  --plan "$PLAN" --state "$STATE" --execute --max-new-jobs 27
```

The launcher follows the preparation's job order unless explicit repeated `--job-id` arguments
provide another sequence. It reuses the three successful smoke-test jobs wherever they appear
in that order. It stops at the first failed or interrupted job. A failed attempt, partial raw
outputs, stdout and stderr remain available; retrying creates a separate attempt and run:

```bash
.venv/bin/python -m benchmarks translation-batch \
  --plan "$PLAN" --state "$STATE" \
  --job-id 'EXACT_FAILED_JOB_ID_FROM_STATE' \
  --execute --retry-failed --max-new-jobs 1
```

Inspect an interrupted attempt before retrying it. An ordinary Python interruption stops only
the container named in that attempt's CID file and its Docker CLI process. A hard host/process
termination can leave an attempt marked `running`; the explicit retry flag is required. The
launcher does not infer that an unbound run in an output directory is successful or adopt it
automatically. If a previously bound artifact changes or the preparation differs, resumption
fails rather than silently replacing its binding.

Automatic resumption checks the six saved inference artifacts: `manifest.json`, `request.json`,
`translation.bg.json`, `units.json`, `source-transcript.json` and `worker.log`. For ordinary
successful jobs, daemon receipts are hash-bound through the immutable invocation-to-attempt
chain and the final smoke-test report; automatic resumption does not separately revalidate
those receipts. The NLLB adoption binding additionally rechecks its recorded execution evidence,
including the original failed attempt, stdout, stderr and unavailable receipt.

## Recorded NLLB receipt recovery

The initial NLLB command completed all eight translations successfully, but the launcher's first
Docker-inspect query raced container creation: Docker had written the CID file while its object
was not yet available to `inspect`. The original attempt remains marked failed, with its
unavailable receipt, successful command exit, exact run ID and raw outputs preserved. The
launcher now retries receipt observation within the same bounded ten-second startup window.

An explicit CPU-only adoption command can bind that particular completed run without repeating
inference. It requires an exact match among the plan, state, failed attempt, successful CLI
output, run ID, English input hashes, frozen units, model hashes, loaded precision and complete
outputs. Worker observations must independently confirm the memory/swap/CPU ceilings and
loopback-only network namespace. It refuses observed conflicting Docker configurations or
ordinary inference failures. Adoption writes a new immutable record and updates state; it
does not edit the original attempt or inference run.

The command used for this recovery is shown for audit and reproduction of the procedure; after
successful adoption, use normal batch resumption rather than repeating adoption:

```bash
.venv/bin/python -m benchmarks translation-execution-adopt \
  --plan "$PLAN" --state "$STATE" \
  --job-id severance-01--nllb-sentences \
  --attempt "$PWD/data/benchmarks/phase31-20261129/translation-execution-20261129T171355-3d8bccafcee5/attempts/severance-01--nllb-sentences/20261129T171414-58b59f94ee9c/attempt.json" \
  --run "$PWD/data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/execution-output/nllb-sentences/severance-01/runs/20261129T171416-57d2c14e74b5"
```

The NLLB daemon image, mounts and root filesystem observations remain unavailable for this
original run. Its successful recorded command fixes the immutable image SHA256 and read-only
source/model mounts; those command arguments are distinct from observed daemon evidence.
The adoption record retains that limitation. The subsequent two smoke-test jobs use the
corrected receipt-observation loop.

## Results and limits

Each immutable invocation report separates execution success, complete nonempty unit coverage,
plain-output structural screening and semantic quality. A successful execution must preserve
the exact copied transcript and unit bytes, source IDs, owned character spans, source text and
timing; actual model files and loaded FP16/BF16/NF4 configuration must match the preparation.
Every raw response remains in `translation.bg.json`. Native input/output token counts, input
limits, truncation policy, final EOS evidence, generation caps and repetition signals are
recorded per unit. Flags remain review evidence; they do not repair text or establish meaning.

No Bulgarian reference is mounted or read by this workflow, and no semantic evaluation occurs.
Evaluation-side compatibility checks use an explicit prepared job and frozen lineage; synthetic
Bulgarian fixtures test that contract separately. Actual Bulgarian reference review and semantic
scoring remain a later step.

NLLB sentence translation is a historical-model control. Its frozen sentence units differ from
V1's segment translation, so it is not an exact V1 segment-translation baseline. Add the
separate V1-style segment control only after evaluating the initial matrix.
