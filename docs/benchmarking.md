# Phase 0 benchmarking

Phase 0 is complete. For new candidate work use the [Phase 1 guide](phase1-experiments.md),
which separates preparation from offline inference and uses task-specific output mounts. Keep
corrected translation sources and evaluation references unavailable to ASR containers.

These commands are independent of the production service. They never start `main.py`, the scanner,
scheduler or production database. Run from the repository root. Finish environment preparation
and select the sample before expensive execution; stop after Phase 0 for review.

## Runtime preparation

Install uv using its [official instructions](https://docs.astral.sh/uv/getting-started/installation/),
then prepare the checked-in environment:

```bash
uv python install 3.12
uv sync --frozen --python 3.12
uv run --frozen python --version
```

The host inspected during implementation has a Python 3.14 virtual environment, rather than the
required Python 3.12 environment. `uv sync --python 3.12` may recreate that environment. Preserve
anything unrelated you installed there before preparing the project.

Do not silently upgrade the lock to repair a failure. Capture the installation error first.
The application metadata says 1.0.1 while the lock says 0.1.0; diagnostics flag this difference.
The lock selects Torch/Torchaudio 2.6 CUDA 12.4, while the production Docker base specifies CUDA
13.3. This needs verification, not an assumed failure or an automatic host-driver change.

Lightweight commands run with standard-library Python, without Torch or uv:

```bash
python3 -m benchmarks --help
python3 -m benchmarks doctor --output /tmp/simplesubgen-doctor.json
```

After setup, explicitly test GPU execution:

```bash
nvidia-smi
uv run --frozen python -m benchmarks doctor --gpu-smoke \
  --output /tmp/simplesubgen-gpu.json
```

Check the JSON findings: `doctor` itself returns success even when it reports missing components.
A smoke test exercises a tiny CUDA tensor, not Whisper or NLLB. Initially `nvidia-smi` could not
communicate with the driver. No model performance can be inferred from that environment.

If imports or CUDA fail, record Python, package versions, driver, `torch.version.cuda`, cuDNN,
library loader errors and container identity. In particular, verify CUDA 12 cuBLAS/cuDNN 9
visibility for CTranslate2; see the [faster-whisper requirements](https://github.com/SYSTRAN/faster-whisper#requirements).
Diagnose missing library paths before changing frameworks. Do not change host drivers or the
production Dockerfile automatically. Record any runtime repair separately from algorithm changes.

## Model assets and offline operation

During explicit online setup, download the V1 assets:

```bash
uv run --frozen hf download Systran/faster-whisper-large-v3
uv run --frozen hf download facebook/nllb-200-distilled-600M
```

Each command prints a local snapshot path. For reproducibility, set `WHISPER_MODEL` and `NLLB_MODEL`
to those absolute immutable snapshot paths; the benchmark recognizes a commit-named directory.
Otherwise V1 does not expose its exact loaded revision, and the report states that limitation.
Retain model notices and asset checksums when preparing a comparison. Never record access tokens.

Set the existing environment variables explicitly (including preferred languages, whose V1
missing-variable default is broken):

```bash
export TARGET_LANGUAGES=en,bg
export PREFERRED_AUDIO_LANGUAGE=en,fr,it,es,ja,de
export WHISPER_DEVICE=cuda
export MEDIA_PATHS="/srv/media/movies/Movies","/srv/media/series/TV Shows"
```

Supply absolute model paths through the shell or your local `.env`. Paths in `.env` and other
effective model/configuration settings are used by the unchanged V1 components. Keep secrets out
of reports. Cache inspection reads only filenames; it cannot certify complete or valid assets:

```bash
uv run --frozen python -m benchmarks doctor --model-path /absolute/model/snapshot \
  --output /tmp/simplesubgen-cache.json
```

VAD and tokenizer resources may require additional caches. A deliberately online short preparation
run can populate them **after selecting media**:

```bash
uv run --frozen python -m benchmarks run --file /media/Example.mkv \
  --start 60 --duration 15 --allow-download --output-root ./data/benchmarks
```

That command performs real inference. All other inference commands request offline operation
through Hugging Face/Transformers flags and disable their telemetry. These flags do not sandbox
third-party libraries or the operating system. Validate strict offline operation using a container
with `--network none`; mount model caches read-only and keep evaluation references unmounted.
No inference command sends media or transcripts to a provider.

For example, after successfully building and testing the repository image:

```bash
docker build -t simplesubgen-benchmark .
mkdir -p ./data/benchmarks
docker run --rm --gpus all --network none \
  --mount type=bind,src=/absolute/path/episode.mkv,dst=/input/episode.mkv,readonly \
  --mount type=bind,src=/absolute/path/model-cache,dst=/models,readonly \
  --mount type=bind,src="$PWD/data/benchmarks",dst=/benchmark \
  -e HF_HOME=/models -e TARGET_LANGUAGES=en,bg \
  -e PREFERRED_AUDIO_LANGUAGE=en,fr,it,es,ja,de \
  --entrypoint /app/.venv/bin/python simplesubgen-benchmark \
  -m benchmarks run --file /input/episode.mkv --start 60 --duration 30 \
  --output-root /benchmark
```

Replace host paths and ensure the cache includes auxiliary assets. This command overrides the
image's production entrypoint and mounts exactly one media file, no evaluation reference files.
The existing image's CUDA compatibility still needs verification; a Docker build is not evidence
that GPU inference works.

## Dataset and references

Copy [the 13-sample manifest](../benchmarks/examples/manifest.json) outside the repository or into
ignored benchmark storage. Replace all placeholder paths, editions and clip bounds. It contains
three scenes each in English, German, Bulgarian and Italian, plus one full Italian episode.
There is no automatic sweep: `run --manifest` always requires one explicit `--sample`.

Include clean speech, quiet dialogue, effects/music, rapid/overlapping speech, phone speech and
names/slang. Suggested audition material: Omaha Beach dialogue in *Saving Private Ryan*, masked
dialogue in *Tenet*, German original *Dark*, and rapid exchanges in *Под прикритие*. These are
selection suggestions, not measured hard cases. Include silence and straightforward controls.

`source_language`, `edition` and `tags` are dataset annotations. They never force V1 recognition.
Check the selected stream and detected/result language in the report; Phase 0 preserves V1's
known metadata and selection weaknesses. To explicitly test a different language setting on saved
audio, use `transcribe --language` and label the experiment accordingly.

Create verbatim references from [the reference template](../benchmarks/examples/reference.json).
Verify the actual audible words independently of ASR. Use clip-relative seconds. Mark genuinely
unintelligible intervals and annotate speech/silence where possible. Evaluation conservatively
excludes whole cues overlapping unintelligible intervals and reports the excluded counts; inspect
them so exclusion cannot conceal errors.

Existing subtitles may be condensed, translated, incomplete or for another release. Do not treat
them as verbatim references until checked. The owner can verify English, German and Bulgarian.
Italian without reliable references supports qualitative acceptance only, not WER/accuracy claims.

Keep references in a separate evaluation directory **outside inference mounts**. Local CLI input
separation is a code contract, not a filesystem security boundary; use the container mounts above
when filesystem-level isolation is required. Do not include reference paths/text in inference
manifests. A separately prepared [corrected transcript](../benchmarks/examples/corrected-transcript.json)
is intentionally allowed as a translation input, retaining `manually_corrected` provenance. Do not
present that experiment as unassisted ASR.

## Baseline commands

Choose a benchmark root outside the input media's directory. Every invocation creates
`ROOT/runs/UNIQUE_ID/`, prints its path, and saves a manifest, log and evaluation report.
Inventory is read-only and measures actual library durations without queueing inference:

```bash
python3 -m benchmarks inventory /media/movies /media/series \
  --output /tmp/simplesubgen-inventory.json
```

Unknown durations and failures remain explicit; complete totals are null if the inventory is
incomplete. External subtitle inspection records filenames, not text. Reports must be outside
inventory roots, and explicit report exports refuse existing filenames.

```bash
uv run --frozen python -m benchmarks run --file /media/ItalianEpisode.mkv
uv run --frozen python -m benchmarks run --file /media/EnglishFilm.mkv --start 60 --duration 45
uv run --frozen python -m benchmarks run --manifest /absolute/samples.json --sample en-clear
uv run --frozen python -m benchmarks transcribe --audio /absolute/prior-run/audio.wav --language it
uv run --frozen python -m benchmarks translate --transcript /absolute/prior-run/transcript.json \
  --targets en,bg
```

Full-file extraction uses the original V1 extractor. Clip extraction retains native channels and
sample rate with the same PCM s16le codec, accurate output seeking and an explicit original offset.
No enhancement is applied. Clip recognition has bounded context and is not equivalent to slicing
a full-file transcript. Full input hashing is timed separately and can add I/O cost.

Source transcript JSON is persisted before translation. Same-language targets reuse it. Source
and translation artifacts keep V1's segment start/end/text representation; native word/confidence
evidence is explicitly unavailable. SRT serialization remains V1's, even when diagnostics find
formatting problems. All SRTs stay in run storage; no command publishes them beside original media.

Sequential execution is the default. Telemetry samples process-tree RSS (shared pages can count
twice), per-process GPU memory where supported, whole-device use and disk. These are sampled
high-water marks, not exact allocator peaks. Whole-device GPU use includes other services.
Unavailable values have nulls and reasons. Runs default to best-effort reserves of 2 GiB available
host RAM and 2 GiB filesystem free space; configurable flags are `--min-available-ram-mib` and
`--min-free-disk-gib`. These emergency guards are not production model-fit ceilings or quality
profiles; polling cannot guarantee that an abrupt allocation never reaches the host OOM killer.
Use appropriate container/cgroup limits on a shared host when needed. Only the benchmark's own
process group is terminated by its supervisor.

## Evaluate, compare and verify

Replace `RUN_A` and `RUN_B` with the actual printed run directories:

```bash
python3 -m benchmarks evaluate --run RUN_A --reference /evaluation/en-clear.json \
  --output /tmp/simplesubgen-evaluation.json
python3 -m benchmarks compare RUN_A RUN_B --output /tmp/simplesubgen-comparison.json
python3 -m unittest discover -s tests -v
```

`evaluate` refreshes the run's own `evaluation.json`/Markdown and optionally exports a copy.
Comparison recomputes evaluation from saved reference paths, so run it in the evaluation
environment. It groups identical media/stream/clip inputs or identical translation-input hashes
and refuses to rank incompatible groups. Compare common output languages and review settings.

WER/CER include raw and normalized forms with edit counts. Normalization uses Unicode NFC,
casefolding, punctuation-to-space and collapsed whitespace. Empty-reference rates are undefined;
insertions and candidate utterance counts remain visible. Timing uses exact normalized segment
text matches, leaving unmatched speech unscored. Cue-span overlap with speech/silence annotations
is a screening signal, not proof of acoustic coverage or hallucination. Human translation review
must assess faithfulness and naturalness separately. Pay attention to negation, names, omissions,
invented information, profanity and terminology.

Use the [manual review form](../benchmarks/examples/review.md) to preserve those observations.
Matching acoustic inputs and matching evaluation references are separate compatibility checks;
comparison marks quality scores incomparable when reference fingerprints differ or common scores
are unavailable. Runtime manifests also hash V1/adapter source and lock files so uncommitted code
changes remain distinguishable without making a commit.

GPU smoke tests are opt-in and separate:

```bash
SIMPLESUBGEN_GPU_TESTS=1 uv run --frozen python -m unittest discover -s tests/gpu -v
```

Short clips cannot establish library throughput. Measure complete files and forecast using the
actual inventory, loading overhead, failures and resource waits. No quality improvement is claimed
by Phase 0. Review its report before ASR/translation/Omni experiments and the first V2 episode.
