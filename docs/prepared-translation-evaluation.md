# Prepared translation evaluation compatibility

Phase 3 English exports deliberately contain `source_quality_tier` and an opaque
`source_identity` hash. The older translation-only evaluator accepts
`reference_quality_tier` and `input_identity`. The compatibility path validates the
immutable preparation and source lineage before projecting these fields in memory.
It never changes a frozen input, candidate, reference or historical evaluation.

Use `translation-bind` for the Phase 3.1 inference smoke tests. It does not require,
open, hash or stat a Bulgarian reference or correction. It verifies identity and
output completeness; it produces no semantic translation judgment or lexical score.

```bash
.venv/bin/python -m benchmarks translation-bind \
  --plan data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/report.json \
  --job-id severance-01--nllb-sentences \
  --run /absolute/path/to/the/explicit/completed/run \
  --output data/benchmarks/phase31-20261129/nllb-binding.new.json
```

Choose a fresh output filename. A job ID is mandatory; no modification-time or
latest-run lookup is used. The analogous sentence job IDs are
`severance-01--translategemma-sentences` and `severance-01--eurollm-sentences`.

The adapter checks:

- The preparation report's hash against its immutable manifest and the exact
  prepared job, scene, English transcript and frozen-unit hashes.
- Inventory, selection and completed registration identities, and membership of
  the original reviewed English source in all three records.
- Reviewed English language, unchanged quality tier, text, cue order and timing.
  Newly registered revisions retain their parent binding. An existing preserved
  revision, including Groundhog Day 02, retains its historical parent unchanged.
- The exact sample-manifest hash and its extracted-audio hash, media hash, selected
  audio stream, clip start, duration and timeline offset. Audio/media files are
  not reopened by this evaluation-side check.
- The saved request and manifest configuration against the frozen command's
  grouping, route, decoding and model settings; the source and unit copies;
  explicit no-regrouping evidence; and the model's fingerprinted asset hashes,
  repository and revision against the prepared model identity.
- Exactly one nonempty, successful output per owned source unit, in order, with
  identical IDs, source text, spans and provenance, and preserved raw output.

The model fingerprint proves the saved model-asset identity. The worker's observed
settings remain distinct from requested precision. The historical worker does not
independently prove its Docker image ID; the binding records the planned image and
requires the separate execution receipt for actual container provenance. Successful
binding does not prove that a translation is faithful, natural or free of omissions.

The library API is:

```python
from benchmarks.prepared_translation_evaluation import bind_prepared_translation

binding = bind_prepared_translation(plan_path, job_id, run_dir)
```

For a later explicitly authorized reference evaluation, the wrapper
`evaluate_prepared_translation(plan_path, job_id, run_dir, reference_path)` uses the
same binding internally. `benchmark-evaluate` also accepts `--prepared-plan` and
`--prepared-job-id` together with translation-only mode, the exact candidate,
English source and run. The source may be the original prepared English file or
its exact saved inference copy. Reference artifacts are read only in that separate
CPU evaluation process and remain outside inference mounts.

Calls without these explicit compatibility arguments retain the original evaluator
behavior. Unchecked field aliases are rejected; identity validation against the
Bulgarian reference still applies after projection. Phase 3.1 does not invoke this
reference-backed path on operator material.

The later [AI-assisted Bulgarian integration](bulgarian-ai-reference-integration.md)
uses this path only in a separate CPU evaluator. Its proposed references retain
`unverified_embedded` and add explicit evaluation provenance. Original embedded and
AI-assisted cohorts are scored separately, with source-based semantic judgments
kept distinct from lexical overlap. The three-tier quality contract remains unchanged;
AI assistance cannot declare human or audio verification.

Tests use a fully synthetic preparation/registration/audio-lineage chain, mocked
translation outputs and synthetic Bulgarian references. They cover source/unit
hashes, original-source membership, model and configuration tampering, missing or
repeated units, ownership drift, the preserved verified revision, old evaluator
behavior, unchanged input bytes and reference isolation. Run:

```bash
.venv/bin/python -m unittest \
  tests.test_benchmark_prepared_translation_evaluation \
  tests.test_benchmark_reference_evaluation \
  tests.test_benchmark_translation_preparation
```
