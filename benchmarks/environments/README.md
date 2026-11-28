# Isolated Phase 1 images

These candidate images leave the existing V1 image, `pyproject.toml` and `uv.lock`
unchanged. Direct dependencies are pinned. The recipes alone are not fully
resolved dependency locks or evidence of successful model execution.

Build from the repository root, with no media mounted:

```bash
docker build -f benchmarks/environments/Dockerfile \
  --build-arg CANDIDATE=translategemma -t simplesubgen-phase1:translategemma .
docker build -f benchmarks/environments/Dockerfile \
  --build-arg CANDIDATE=eurollm -t simplesubgen-phase1:eurollm .
docker build -f benchmarks/environments/Dockerfile \
  --build-arg CANDIDATE=parakeet -t simplesubgen-phase1:parakeet .
docker build -f benchmarks/environments/Dockerfile \
  --build-arg CANDIDATE=qwen-asr -t simplesubgen-phase1:qwen-asr .
docker build -f benchmarks/environments/Dockerfile \
  --build-arg CANDIDATE=omni -t simplesubgen-phase1:omni .
```

The Python image plus CUDA-enabled PyTorch wheels supplies the candidate runtime;
the host NVIDIA Container Toolkit supplies GPU access. This does not require
changing the working production container's CUDA version. Build success, GPU
access and actual model inference are separate checks. A tiny CUDA smoke test
does not establish that a checkpoint fits in the available RTX 3060 memory.

Each successful build runs `pip check` and records its complete dependency state
under `/opt/requirements/resolved.freeze.txt` and `resolved.inspect.json`. Record
the image ID/digest with results, and reuse that exact image for comparisons.
Rebuilding a recipe can resolve different transitive dependencies. Preserve the
resolved files and built image before calling an environment reproduced.

Use a read-only model mount and input artifact mount, a writable benchmark output
mount, the host UID/GID, `HOME=/tmp` and `--network none` for inference. The CLI
does not run a production scanner. These images contain experimental tooling and
the lightweight language definitions; use the existing V1 image for the Whisper
and NLLB baseline adapters.

Run an offline native API and tiny CUDA smoke test after building each image:

```bash
candidate=eurollm
docker run --rm --gpus all --network none --read-only \
  --tmpfs /tmp:rw,exec,size=512m \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  --mount "type=bind,src=$(pwd)/benchmarks/environments/smoke.py,dst=/smoke.py,readonly" \
  --entrypoint python "simplesubgen-phase1:$candidate" /smoke.py "$candidate"
```

Use each of `translategemma`, `eurollm`, `parakeet`, `qwen-asr`, and `omni`.
Only the smoke script is mounted; no model assets, media or transcripts are
available to it. NF4 tests also exercise a tiny randomly initialized 64 by 64
layer. Executable temporary storage is required for Triton's compiled CUDA
helpers; a `noexec` temporary mount caused a verified shared-object mapping
failure. Keep smoke results separate from checkpoint inference measurements.

The Qwen ASR package explicitly pins Transformers 4.57.6 and Accelerate 1.12.0 in
its [dependency declaration](https://github.com/QwenLM/Qwen3-ASR/blob/main/pyproject.toml).
NeMo 2.4 has additional compatibility pins for the older ASR stack; its
[requirements](https://github.com/NVIDIA/NeMo/tree/v2.4.0/requirements) are broader
than the V1 application's and are deliberately kept separate.
Its ASR extra requires Transformers 4.51.0 through 4.52.0; this image uses
4.51.3 with PEFT 0.15.2. PyArrow 20.0.0 avoids a verified import failure from
newer Arrow wheels requiring NumPy 2 despite permissive package metadata.

Omni uses native Transformers 4.52.3 and experimental bitsandbytes NF4 loading of
the original checkpoint. The generic
[bitsandbytes integration](https://huggingface.co/docs/transformers/v4.52.3/quantization/bitsandbytes)
supports Accelerate-compatible models with linear layers across modalities, and
the [Omni API](https://huggingface.co/docs/transformers/v4.52.3/model_doc/qwen2_5_omni)
supports disabling audio output at load time. This combination still needs real
runtime validation. It is distinct from Qwen's official custom low-VRAM
[AWQ/GPTQ examples](https://github.com/QwenLM/Qwen2.5-Omni/tree/main/low-VRAM-mode)
and their published memory measurements. Do not apply NF4 again to AWQ weights.

Model preparation is an explicit network-enabled step without any media or
transcript mounted. Record the immutable model commit and all auxiliary assets;
the `hf download --revision` option is documented in the
[Hub CLI guide](https://huggingface.co/docs/huggingface_hub/guides/cli). Gemma's
terms require account acceptance, and EuroLLM currently gates access to its
files. These restrictions do not change the application's MIT licence.

Use a writable cache separate from the read-only checkpoint mount. The image
defaults `HF_HOME`, `HF_HUB_CACHE` and `HF_XET_CACHE` to directories under `/tmp`;
override all three explicitly when reusing older images. Do not point `HF_HOME`
at a read-only `/models` mount. `local_files_only=True` still applies to inference.
For a host-UID process, `/tmp` must be writable or a bind-mounted cache directory
must already belong to that UID/GID. Do not repair ownership by changing model files.

Prepare an explicit Omni variant with no media or transcripts mounted:

```bash
mkdir -p data/benchmarks/preparation-cache data/benchmarks/models
docker run --rm --network bridge --read-only \
  --tmpfs /tmp:rw,exec,size=1g \
  --security-opt label=disable \
  --user "$(id -u):$(id -g)" -e HOME=/tmp \
  -e HF_HOME=/cache -e HF_HUB_CACHE=/cache/hub -e HF_XET_CACHE=/cache/xet \
  --mount "type=bind,src=$(pwd)/benchmarks,dst=/app/benchmarks,readonly" \
  --mount "type=bind,src=$(pwd)/data/benchmarks/preparation-cache,dst=/cache" \
  --mount "type=bind,src=$(pwd)/data/benchmarks/models,dst=/models" \
  --entrypoint python simplesubgen-phase1:omni -m benchmarks.assets \
  --backend omni --variant 3b --revision main --destination /models/omni-3b-prepared
```

Choose a new destination for each preparation. `main` is resolved to an immutable
commit and recorded with the explicit variant and all file hashes; use that
recorded commit for reproduction. The named required `spk_dict.pt` auxiliary asset
is fetched explicitly despite broad `.pt` weight exclusions. Partial directories
are retained on failure. This command only prepares assets; Omni remains deferred
from the first V2 pipeline and this iteration does not rerun its inference.

For older inference images, add the following environment options alongside the
existing offline command and executable `/tmp` mount:

```bash
-e HF_HOME=/tmp/huggingface \
-e HF_HUB_CACHE=/tmp/huggingface/hub \
-e HF_XET_CACHE=/tmp/huggingface/xet
```
