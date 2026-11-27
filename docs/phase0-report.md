# Phase 0 implementation report — 27 November 2026

Historical implementation snapshot: subsequent owner-run GPU/clip/full-episode results completed
Phase 0. See the [Phase 1 report](phase1-report.md) for current runtime evidence and authorization.

The minimal benchmark tooling is implemented. Real V1 GPU quality/runtime measurements and the
actual library inventory remain outstanding. No claim of improved subtitle quality or model
feasibility is made. Work stops here for review before Phase 1.

## Files created and modified

Created:

- `PLAN.md`: revised, quality-ceiling-first roadmap and Phase 0 review gate.
- `benchmarks/__init__.py`, `__main__.py`, `_worker.py`: independent CLI and single-run subprocess.
- `benchmarks/artifacts.py`: lightweight schema-versioned JSON, identities and atomic metadata.
- `benchmarks/baseline.py`: V1 stage adapter, clip extraction and reusable transcript/translation.
- `benchmarks/inspection.py`: runtime diagnostics, cache inspection and read-only library inventory.
- `benchmarks/runner.py`, `telemetry.py`: explicit-run supervision, resources and emergency reserves.
- `benchmarks/evaluation.py`: text/timing/annotation/SRT diagnostics, comparison and Markdown reports.
- `benchmarks/examples/manifest.json`: 12 scenes plus one complete Italian episode, all placeholders.
- `benchmarks/examples/reference.json`, `corrected-transcript.json`, `review.md`: preparation forms.
- `docs/benchmarking.md`, `docs/model-register.md`, `docs/phase0-report.md`.
- Five ordinary test modules under `tests/` and opt-in `tests/gpu/test_smoke.py`.

Modified:

- `README.md`: benchmark entrypoint and preparation links.
- `.gitignore`: excludes default local benchmark derivatives and private artifacts.
- `.dockerignore`: excludes default benchmark artifacts from image build contexts.

Production entrypoints, worker, scanner, queue, database, media/transcription/translation/writer
modules, configuration, dependency manifest/lock and deployment files are unchanged. No runtime
dependencies were added. No commit, push or library processing occurred.

## Architecture decisions

Use a standard-library CLI and versioned JSON instead of a benchmark database, migration system
or generalized stage framework. Heavy imports happen only in an explicitly requested child worker.
Inventory and reporting do not start inference or production services.

The adapter retains the existing V1 component calls, language/selection rules, decoding settings,
timing adjustments, NLLB settings and SRT bytes. It changes destination and temporary ownership,
adds bounded clip preparation and records evidence. Source transcripts persist before translation;
each target output records the exact source-transcript hash and input provenance. Same-language
outputs reuse source text. No new quality routing or alternative models are integrated.

Each run owns a unique application directory. Metadata finalizes atomically, SRT writing is staged
inside that directory, failed runs remain inspectable, and scratch cleanup covers failures before
an extractor returns a path. Original media and existing subtitles are never publication targets.
Input/configuration identity, available model revision, package versions and source-file hashes
identify a run without requiring a commit. Model revisions unavailable from V1 are explicitly null;
use immutable local snapshots for reproducible measurements.

References are accepted only by evaluation. A deliberately supplied, provenance-marked corrected
transcript is allowed for translation experiments. Local input separation is not an OS sandbox:
the guide provides a network-disabled Docker invocation with no evaluation-reference mounts.

Resource readings are sampled, with nulls/reasons when unavailable. Process GPU memory and total
device memory are separate. Configurable host-RAM/disk reserves are emergency protections, not
quality profiles or fixed experimental model-fit criteria. Polling is best effort; strict host
limits require suitable container/cgroup setup.

## Tests and actual results

| Check | Actual result |
| --- | --- |
| `python3 -m unittest discover -s tests -v` | 50 passed; final run 1.966 seconds on host Python 3.14.10 |
| Actual V1 worker/adapter call order and writer parity | Passed with controlled ASR/MT backends and actual production worker/writer class bodies; no model-quality claim |
| FFmpeg clip integration | Passed: selected second stream, preserved 48 kHz mono PCM s16le and exact decoded sample offset; source bytes unchanged |
| Failure cleanup, artifact reuse, metrics, reference separation and compatibility | Passed in the ordinary suite |
| `python3 -m unittest discover -s tests/gpu -v` | One skipped by default; GPU tests require explicit opt-in |
| `doctor --gpu-smoke` | Diagnostic ran; CUDA execution unavailable because Torch is absent, with NVIDIA driver communication also failing |
| CLI inventory → worker failure → evaluation → compare | Passed on a synthetic 0.5-second fixture; worker correctly recorded missing `dotenv`, exited unsuccessfully, retained reports and cleaned scratch |
| Python 3.12 grammar inspection; `compileall` | Passed; this is not a full Python 3.12 runtime test |
| `git diff --check`; production-source/dependency/deployment diff check | Passed |
| Ruff | Not run: executable absent; attempted temporary install of locked 0.16.0 could not resolve PyPI DNS |
| Docker build / real model inference / real library inventory | Not run; prerequisites and owner media are unavailable |

The synthetic fixture's 0.5-second duration verifies probing only. It is not the library duration.
No model weights or inference dependencies were installed, and no expensive benchmarks ran.

## Environment limitations and blockers

- Host Python is 3.14.10; the existing virtual environment is also Python 3.14. Prepare Python 3.12.
- uv, Torch, Torchaudio, Transformers, faster-whisper, stable-ts, dotenv and other runtime packages
  are absent from the tested interpreter.
- `nvidia-smi` cannot communicate with the driver. GPU availability and shared-service headroom
  need verification on the intended production host; no host driver changes were attempted.
- FFmpeg and FFprobe 8.1.3 work for synthetic fixtures.
- The default Hugging Face model cache is absent. Complete caches, VAD assets and offline loading
  still need preparation.
- Application version 1.0.1 differs from locked project version 0.1.0. The CUDA 13.3 Docker base
  and CUDA 12.4 Torch lock need runtime validation. Neither mismatch was silently repaired.
- The actual media roots, selected scene intervals and verified references were not provided.
- Process-shell network access could not resolve PyPI, so the optional Ruff installation failed.

## Commands to run locally

Follow [the full guide](benchmarking.md) before expensive execution. The short preparation path is:

```bash
python3 -m benchmarks doctor --output /tmp/ssg-doctor-local.json
uv python install 3.12
uv sync --frozen --python 3.12
uv run --frozen python -m benchmarks doctor --gpu-smoke --output /tmp/ssg-gpu-local.json
uv run --frozen hf download Systran/faster-whisper-large-v3
uv run --frozen hf download facebook/nllb-200-distilled-600M
```

Install uv first if necessary, using the official link in the guide. Keep the printed model
snapshot paths; configure them explicitly. Set the existing language settings:

```bash
export TARGET_LANGUAGES=en,bg
export PREFERRED_AUDIO_LANGUAGE=en,fr,it,es,ja,de
export WHISPER_DEVICE=cuda
export MEDIA_PATHS=/media/movies,/media/series
```

Replace media paths and prepare the model/VAD caches as described in the guide, then run explicit
inventory and samples:

```bash
python3 -m benchmarks inventory /media/movies /media/series --output /tmp/ssg-library.json
uv run --frozen python -m benchmarks run --manifest /absolute/samples.json --sample en-clear
uv run --frozen python -m benchmarks run --manifest /absolute/samples.json --sample it-full-episode
uv run --frozen python -m benchmarks translate --transcript /absolute/run/transcript.json --targets en,bg
python3 -m benchmarks evaluate --run /absolute/run --reference /evaluation/en-clear.json
python3 -m benchmarks compare /absolute/run-a /absolute/run-b --output /tmp/ssg-comparison.json
python3 -m unittest discover -s tests -v
uv run --frozen ruff check benchmarks tests
```

CLI commands print their actual run directory. Output defaults to `./data/benchmarks/runs/ID`.
Choose output storage outside the media directory. Explicit report exports refuse existing names.
Use a network-disabled runtime and separate mounts to verify strict offline/reference isolation.
Record dependency/CUDA repairs independently from algorithm changes.

## Reference preparation and next experiments

Replace placeholders in the 13-item manifest. Verify release, selected audio stream and exact clip
bounds. Prepare verbatim English/German/Bulgarian transcripts using clip-relative seconds, marking
unintelligible intervals. Keep references outside inference manifests/mounts. Use the manual review
form for separate faithfulness/naturalness observations. Italian without reliable references is
qualitative only. Corrected translation inputs retain their explicit provenance.

After review, the next phase compares every compatible Whisper/Parakeet/Qwen ASR candidate and
NLLB/TranslateGemma/quantized EuroLLM translation candidate on identical samples. Translation uses
both frozen ASR and corrected source text; compare direct Bulgarian and English-pivot routes.
Investigate small Omni audio/audiovisual/verification configurations in isolated environments early.
Only after feasibility results should the first experimental complete Italian episode combine the
strongest candidates. Adaptive routing and production orchestration remain later work.

Real GPU baseline measurements, measured library duration and owner-reviewed data remain blockers
to experimental conclusions, not to reviewing the implemented Phase 0 tooling.
