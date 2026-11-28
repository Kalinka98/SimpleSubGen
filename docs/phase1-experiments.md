# Phase 1 preparation and experiments

Initial feasibility runs are complete; see the [consolidated measured report](phase1-report.md).
The commands below remain reproducible individual experiment recipes. The immediate next step is
[local dataset discovery review and audio experiments](reference-dataset.md): select scenes before
real extraction or further model selection. Omni is deferred from initial V2; its recipes are retained
for future research and are not the next experimental priority. Retain the successful Gemma BF16
loader and EuroLLM labeled-context prompt.

Use the existing V1 image for NLLB first. All commands below run one candidate at a time.
Experimental inference requires a loopback-only network namespace and records observed interfaces;
host execution with external network interfaces fails before loading. Use Docker `--network none`.
The new commands write JSON translation units, not formatted subtitles. Sentence reconstruction
joins frozen source cues using punctuation, pauses and explicit bounds; it does not correct ASR.
Conversation blocks retain source membership. Their times are source spans, not translated alignment.

## Working baseline

The production-host measurements in the review are supported by the local artifacts:
`data/benchmarks/runs/20261127T160358-6ae632aa56a9` (60 seconds) and
`data/benchmarks/runs/20261127T161316-2bcc31f6b2aa` (5,379.504 seconds).
The full episode took 1,044.299 seconds wall time, approximately 5.15x real time, with sampled
application GPU memory 5,372 MiB and process-tree RSS 6,215,561,216 bytes. At the measured library
duration, extrapolation gives 23.85 continuous days if this episode is representative; additional
languages and shared workloads still need measurement. Preserve both runs unchanged.

Python 3.12.3, Torch 2.6.0+cu124, cuDNN 9.1 and the CUDA 13.3.1 application container already work
together on the RTX 3060. Do not replace this stack to make version labels match. The application
project/lock version mismatch remains documented separately. `translation/model.py` already
requires SafeTensors. The assembled NLLB directory uses configuration/tokenizer revision
`f8d333a098d19b4fd9a8b18f94170487ad3f821d` and weights revision
`a3e77be725cf30383f1faeb8d2f0b0ea98ac554e`; offline loading succeeded, but numerical equivalence to
a single upstream snapshot is unverified. Experiments hash every local model file and retain an
unknown upstream revision unless an immutable preparation record exists. Never relabel this mixed
directory as one revision.

## Environment and model preparation

Keep Python 3.12 environments independent of the application's working environment. The
[candidate Docker recipes](../benchmarks/environments/README.md) provide exact build commands for
TranslateGemma, EuroLLM, Parakeet, Qwen ASR and Omni. Builds copy code and direct dependency pins,
with no media. After a successful build, preserve the image ID and complete resolved dependency
records; these recipes do not claim to be transitive lockfiles. Do not run `uv sync` in V1 to
install experimental dependencies. If a candidate image fails, retain the build log and repair only
that image. GPU compatibility and real model execution remain separate from dependency resolution.

For example, prepare TranslateGemma after accepting its terms on Hugging Face:

```bash
docker build -f benchmarks/environments/Dockerfile --build-arg CANDIDATE=translategemma \
  -t simplesubgen-phase1:translategemma .
mkdir -p data/benchmarks/models data/benchmarks/phase1
docker image inspect simplesubgen-phase1:translategemma --format '{{.Id}}'
docker run --rm --network none --entrypoint cat simplesubgen-phase1:translategemma \
  /opt/requirements/resolved.freeze.txt
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -e HF_TOKEN \
  --mount type=bind,src="$PWD/data/benchmarks/models",dst=/models \
  --entrypoint python simplesubgen-phase1:translategemma -m benchmarks.assets \
  --backend translategemma --revision main --destination /models/translategemma-4b-authorized
```

Set `HF_TOKEN` in the shell if gated access requires it; do not put its value in scripts or logs.
Preparation allows network access and mounts only model storage. No library, transcript or reference
is mounted. `main` is resolved to an immutable commit before download and recorded with file hashes
in `benchmark-model.json`. Reruns refuse existing destinations; incomplete preparations remain
available for inspection. Use a new directory to retry. `--backend` selects the official repository:

| Backend | Image tag suffix | Suggested destination | Preparation access |
| --- | --- | --- | --- |
| translategemma | translategemma | translategemma-4b-authorized | Gemma terms/account acceptance |
| eurollm | eurollm | eurollm-9b | Account-gated files; Apache 2.0 weights |
| parakeet | parakeet | parakeet-v3 | Downloads native `.nemo` checkpoint |
| qwen-asr | qwen-asr | qwen3-asr-1.7b | Separate Transformers 4.57.6 stack |
| omni | omni | qwen2.5-omni-7b | Original checkpoint for experimental NF4 loading |

Repeat the preparation command with the matching image/backend/destination, sequentially.
Whisper/Silero assets stay in their existing caches. Silero uses Torch Hub, so `TORCH_HOME` and the
cached Hub repository must also be mounted for offline Whisper; HF offline flags alone do not
prevent Torch Hub downloads. New ASR adapters accept local paths only.

## First translation experiment, offline

These Bash variables and array define reusable mounts without copying the 1.03 GB episode WAV.
Run from the repository root. Fedora SELinux can require `--security-opt label=disable`; do not
relabel original library files. The code mount updates benchmark code inside the existing image,
without rebuilding its working environment. No original media or evaluation reference is mounted.
Use separate `translate`, `asr` and `av` output mounts as shown. Never mount their parent into ASR:
translation output can contain copied manually corrected sources. Keep evaluation references and
exports outside every inference mount. The CLI defaults to these task-specific output roots.

```bash
phase1_clip="$PWD/data/benchmarks/runs/20261127T160358-6ae632aa56a9"
mkdir -p data/benchmarks/phase1/translate data/benchmarks/phase1/asr data/benchmarks/phase1/av
phase1_mounts=(--rm --gpus all --network none --pid=host --read-only
  --tmpfs /tmp:rw,exec,size=1g --memory=16g --memory-swap=16g --cpus=4
  --security-opt label=disable --user "$(id -u):$(id -g)"
  -e HOME=/tmp -e PYTHONDONTWRITEBYTECODE=1
  --mount "type=bind,src=$PWD/benchmarks,dst=/app/benchmarks,readonly"
  --mount "type=bind,src=$phase1_clip/transcript.json,dst=/input/transcript.json,readonly"
  --mount "type=bind,src=$PWD/data/benchmarks/phase1/translate,dst=/output")
docker run "${phase1_mounts[@]}" \
  --mount "type=bind,src=$PWD/data/benchmarks/models/nllb-200-distilled-600M,dst=/model,readonly" \
  --entrypoint /app/.venv/bin/python simplesubgen:benchmark -m benchmarks experiment-translate \
  --backend nllb --model-path /model --transcript /input/transcript.json \
  --strategy sentences --route direct --targets en,bg --output-root /output
```

Repeat with `--strategy segments`, `--strategy blocks`, then `--route via-en`. Keep grouping bounds
identical across candidates (`--max-chars 1200 --block-seconds 45 --gap-seconds 1.5` defaults).
NLLB and TranslateGemma reject `--strategy context`: their native formats cannot promise
center-only translation with arbitrary neighbor instructions or JSON. Their blocks translate the
entire block and map it to all contributing IDs. EuroLLM supports an explicit experimental
`--strategy context --context-units 1` prompt. Its output must return exactly the focus unit ID,
source IDs and text. Invalid/duplicate/missing mappings fail visibly and preserve raw output.

For TranslateGemma/EuroLLM, replace the model mount with the prepared candidate directory, image
with `simplesubgen-phase1:translategemma` / `:eurollm`, and entrypoint with `python`; use the matching
`--backend`. Keep all other inputs and grouping parameters unchanged. TranslateGemma uses its
specialized source/target language template with source text only. EuroLLM uses NF4 double
quantization. Record that precision when comparing quality. Models reject oversized native token
inputs rather than silently truncating. Explicitly regroup all compared candidates if necessary.

`--route via-en` saves the English intermediate before Bulgarian generation, retains the original
source IDs and hashes the pivot artifact. Compare direct Bulgarian and English-pivot Bulgarian
separately. Corrected transcripts are separate explicit `input_provenance=manually_corrected`
inputs, never ASR references or substitutes for Italian ground truth. Repeat the whole matrix on
the same corrected transcript; report it separately from the frozen ASR matrix.

All outputs, including malformed and repetitive outputs, remain in the run. `--max-new-tokens`,
`--nllb-max-length` and `--repetition-penalty` define separately recorded decoding experiments.
The default NLLB limit remains V1's 512 total decoder tokens; repetition penalty defaults to 1.
Use a new run for regeneration. Do not change a bad output by trimming or deleting it.
Optional `--protected-terms '{"Antonio":["Antonio","Антонио"]}'` checks explicitly supplied
spellings after generation; it does not add names to model prompts or establish correct transliteration.
Record the assembled NLLB caveat with `--model-note 'Mixed tokenizer/config and SafeTensors snapshots; see model register'`.

## ASR reuse, offline

Use the same original clip `audio.wav` for every compatible ASR. The alternatives derive only one
temporary mono 16 kHz PCM chunk at a time (maximum 30 seconds), retaining hashes/offsets; this
conversion and chunking can affect quality and is explicit in the result. Whisper uses V1 unchanged
on the original audio. Raw Qwen text has no invented acoustic segment/word timings. Chunk coverage
may be used as a source translation unit, explicitly labeled as coverage rather than alignment.

```bash
docker run --rm --gpus all --network none --pid=host --read-only \
  --tmpfs /tmp:rw,exec,size=1g --memory=16g --memory-swap=16g --cpus=4 \
  --security-opt label=disable --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --mount "type=bind,src=$PWD/benchmarks,dst=/app/benchmarks,readonly" \
  --mount "type=bind,src=$phase1_clip/audio.wav,dst=/input/audio.wav,readonly" \
  --mount "type=bind,src=$phase1_clip/manifest.json,dst=/input/origin-manifest.json,readonly" \
  --mount "type=bind,src=$PWD/data/benchmarks/models/parakeet-v3,dst=/model,readonly" \
  --mount "type=bind,src=$PWD/data/benchmarks/phase1/asr,dst=/output" \
  simplesubgen-phase1:parakeet experiment-asr --backend parakeet --model-path /model \
  --audio /input/audio.wav --language it --source-offset 180 \
  --origin-manifest /input/origin-manifest.json --output-root /output
```

For Qwen, use image `:qwen-asr`, backend `qwen-asr` and its model mount. Bulgarian is unsupported
and fails before loading. For a Whisper rerun, use the existing image plus benchmark code mount,
`--entrypoint /app/.venv/bin/python`, `-m benchmarks experiment-asr --backend whisper`, local
converted Whisper model mount, and cached `TORCH_HOME=/torch-cache` mount. Existing V1 runs already
supply the baseline and do not need rerunning. For full-episode ASR, change only the read-only audio
mount and `--source-offset 0`; keep the existing WAV in place. Never mount all of `/srv/media`.
The optional origin manifest must hash-match the exact WAV and declared source offset. It carries
original-media/stream identity into alternative ASR artifacts for later AV verification, without reading
the originating transcript or references. Mount that single metadata file, rather than its whole run.

## Audiovisual feasibility, offline

Omni uses experimental original-checkpoint NF4, disabled talker, at most 15 seconds of source,
one video frame per second and a bounded 448-pixel frame. It keeps the same explicitly selected
audio stream for both conditions; video has no embedded audio. This is distinct from the official
AWQ memory results. Build/load failures, OOM and resource stops are valid feasibility findings.
Bulgarian support is undocumented in the inspected Omni 2.5 sources; any Bulgarian trial remains
an explicitly unsupported/unverified language feasibility probe, without a quality claim.

```bash
phase1_video='/srv/media/tvshows/TV Shows/Elisa di Rivombrosa/Season 2/Elisa di Rivombrosa - S02E01.avi'
docker run --rm --gpus all --network none --pid=host --read-only \
  --tmpfs /tmp:rw,exec,size=1g --memory=16g --memory-swap=16g --cpus=4 \
  --security-opt label=disable --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --mount "type=bind,src=$PWD/benchmarks,dst=/app/benchmarks,readonly" \
  --mount "type=bind,src=$phase1_video,dst=/input/episode.avi,readonly" \
  --mount "type=bind,src=$PWD/data/benchmarks/models/qwen2.5-omni-7b,dst=/model,readonly" \
  --mount "type=bind,src=$PWD/data/benchmarks/phase1/av,dst=/output" \
  simplesubgen-phase1:omni experiment-av --backend omni --model-path /model \
  --file /input/episode.avi --stream-index 1 --start 180 --duration 15 --language it \
  --av-mode recognize-audio --output-root /output
```

Repeat with `--av-mode recognize-av`. For `--av-mode verify-av`, additionally mount the existing
V1 transcript at `/input/candidate.json` read-only and pass `--candidate /input/candidate.json`.
Verification requires matching original-media hash/stream lineage and uses only overlapping native
segments for the interval. Untimed text is accepted only for the exact whole bounded clip with
verified media/stream lineage; it cannot select a 15-second passage from a 60-second Qwen transcript.
Use a pre-existing baseline scene of at most 15 seconds for that paired experiment. Unrelated
candidates are rejected. Recognition accepts no
candidate; manually corrected candidates and reference artifacts are rejected. Verification results
remain model hypotheses, never independent accuracy evidence. No forced selection or reconciliation
is implemented. Larger models/official AWQ are deferred until this measured path justifies them.

RAM/disk/GPU reserve guards stop only the benchmark child. Defaults are 8 GiB available host RAM,
10 GiB free disk and 2,048 MiB free GPU memory; Docker also caps host memory with no swap growth.
VRAM reserves use whole-device telemetry, while application memory is reported separately. `--pid=host`
allows NVIDIA process IDs to match the supervised process tree. Do not run models concurrently.
Observable cgroup memory/swap/CPU ceilings are recorded separately from process measurements.
Changing reserve values is a recorded feasibility experiment, not a quality-profile decision.
The executable `/tmp` tmpfs is required for Triton/bitsandbytes JIT loading; an initial noexec
EuroLLM smoke test failed to map its generated shared object. Keep this runtime repair separate
from decoding or model-quality experiments.

## Review and references

```bash
python3 -m unittest discover -s tests -v
python3 -m benchmarks experiment-compare "$phase1_clip" NEW_RUN_DIRECTORY \
  --output data/benchmarks/phase1/comparison-unique.json
python3 -m benchmarks experiment-evaluate --run NEW_RUN_DIRECTORY \
  --output data/benchmarks/phase1/evaluation-unique.json
python3 -m benchmarks experiment-evaluate --run NEW_RUN_DIRECTORY \
  --reference /separate-evaluation/en-verified.json \
  --output data/benchmarks/phase1/referenced-evaluation-unique.json
```

Comparison matches translation by exact frozen transcript SHA and ASR by original extracted audio
SHA. Strategies/routes may differ and remain visible; corrected sources and different clips form
separate groups. Comparisons never read evaluation references or mutate old runs. Full defective
outputs remain in JSON; Markdown excerpts are labeled. Evaluation is a separate command and may
read references. In strict isolation, run it in a different container that mounts outputs and
references, with no model/media inference process. Reference JSON needs `schema_version:1`,
`kind:"reference"`, `language`, and `segments` or `text`; optional `input_identity` is checked when
present. Use independently verified English/German/Bulgarian references with exact edition/stream,
clip-relative times and unintelligible intervals. Raw untimed ASR cannot exclude time intervals and
gets no score when those exclusions are required. Translation block times never become target timing
scores. Italian without reliable independent references stays qualitative: no WER/CER or claimed
accuracy improvement. Model-generated corrections are not references.

Review faithfulness and naturalness separately. Inspect names, titles, negation, humor, additions,
missing speech, fragmented sentences and consistency across neighboring turns. Repetition, expansion,
token-limit hits, script checks and mapping failures only screen for review; absence of flags does
not prove quality. Preserve the Antonio/Sire/Commission and 255-repeat examples as regressions,
with observed token counts before claiming why generation stopped. Suspicious Musica/Martesina/name
segments require source-audio verification and remain unconfirmed ASR errors.

The initial model feasibility sequence has run. Review the discovered local English/Bulgarian
dataset first, then compare isolated audio and chunking variants on approved scenes. Later extend
to German, Bulgarian and Italian source speech with independently reviewed references. Record exact
editions and time ranges instead of assuming named film releases match. Stop before full multi-ASR
reconciliation, a combined V2 episode or production integration.
