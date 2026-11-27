# Phase 1 implementation review — 28 November 2026

The isolated experimental tooling is implemented. Initial NLLB experiments ran successfully on the
RTX 3060 with Docker networking disabled. V1 segment translations were reproduced exactly, and
the reported repetitive outputs were shown to reach their configured decoder limits. Sentence/block
joining alone does not establish improved quality. Italian remains qualitative, with no WER/CER
or quantitative accuracy claim. Full candidate inference and independently referenced evaluation
remain separate outstanding experiments.

## Files and boundaries

New benchmark modules: `experiment_cli.py`, `experiments.py`, `translation_backends.py`,
`asr_backends.py`, `av_backend.py`, `assets.py`, `units.py`, `screening.py`, `phase1_reports.py`
and `phase1_evaluation.py`. New environment files: `benchmarks/environments/Dockerfile`, six
requirements files (common plus five candidates), smoke helper and preparation README.
New tests: `tests/test_benchmark_phase1_{asr,evaluation,execution,reports,units}.py`.
New documentation: this report, [exact preparation/execution commands](phase1-experiments.md),
and [independent review form](../benchmarks/examples/phase1-review.md).

Modified: benchmark CLI/worker/runner/telemetry/artifact guard, `PLAN.md`, `README.md`, model register and a historical
status note in the Phase 0 report. Production worker, scanner, scheduler, database, translation model,
application dependencies, lockfile and compose configuration are unchanged. The reference example
now includes its explicit kind, and the baseline guide points to Phase 1 isolation. SafeTensors loading was
already restored in the reviewed checkout. No commits, pushes, subtitle publication or migration ran.

The original two runs remain unchanged: 22 metadata/log/subtitle file hashes match the pre-experiment
record, and both WAV hashes match their original manifests. No full-episode WAV was copied into
Phase 1 storage. Inputs/models are read-only; outputs and temporary derivatives are application-owned.
Future defaults and documented mounts separate `translate`, `asr` and `av` storage so corrected
translation-source copies remain unavailable to ASR. References/evaluation exports stay outside
all inference mounts. The initial seven MT-only runs retain their explicit original Phase 1 root.

## Adapters, capabilities and licences

| Adapter | Implementation and initial-language applicability | Model terms |
| --- | --- | --- |
| NLLB-200 600M | Native seq2seq; segments/sentences/blocks; Italian, English, German, Bulgarian | CC BY-NC 4.0 |
| TranslateGemma 4B | Native one-item source/target template; segments/sentences/blocks; all four initial languages | Gemma terms; account-gated access |
| EuroLLM-9B-Instruct | Native chat template; NF4 double quantization; all four initial languages; strict contextual source-ID JSON experiment | Apache 2.0; account-gated files |
| Whisper Large V3 | Existing V1 components/settings on the original extracted audio | Converted Systran checkpoint lists MIT |
| Parakeet TDT 0.6B V3 | Native local NeMo checkpoint; 25 documented European languages including all four initial languages; native word/segment evidence when returned | CC BY 4.0 |
| Qwen3-ASR 1.7B | Native package; Italian/English/German supported, Bulgarian unsupported; raw text without invented acoustic timing | Apache 2.0 |
| Qwen2.5-Omni 7B | Original weights plus experimental NF4; bounded audio-only, AV recognition and AV verification; Bulgarian support undocumented | Apache 2.0 |

The [model register](model-register.md) links official cards and API sources. Application MIT terms
do not relicense model weights. No larger checkpoint was selected: first establish native compatibility,
quantization effects and actual fit before adding 12B/22B or the custom AWQ alternative.

NLLB/Gemma reject arbitrary neighboring-context/structured-output strategy D. Strategy C translates
the whole block; external mapping retains every contributing source ID. Strategy D is an explicitly
fallible EuroLLM instruction experiment with exact ID validation. Invalid mappings retain raw output
and fail visibly. Source spans never become target word alignment or production SRT cues.

Alternative ASR reads the existing WAV directly and derives/deletes one bounded 16 kHz mono chunk
at a time. Chunk conversion/boundaries are recorded quality variables. Parakeet confidence remains
null when its decoder does not expose it. Qwen language is explicitly supplied; its reported language
is not independent detection evidence. Untimed raw ASR can enter translation using recorded decoded
chunk coverage, with no claim of acoustic timing. AV verification requires matching media hash,
audio stream and covered interval. Alternative ASR can carry original-media identity through a
hash-checked optional origin manifest, without reading another transcript. AV uses overlapping native
candidate segments, or untimed text only when it covers the exact whole bounded clip. Untimed
subinterval selection is rejected; no acoustic timing is synthesized.

## Dependency isolation and preparation

Each alternative has a separate Docker image. The working V1 image remains unchanged. Recipes pin
direct dependencies; successful images record full `pip freeze`/`pip inspect` and pass `pip check`.
They are immutable built environments, not claimed transitive lockfiles. Rebuilding may resolve
different transitive versions; preserve image identity and resolved records with each experiment.

Use the [five exact build commands](../benchmarks/environments/README.md) and
[model preparation commands](phase1-experiments.md). Preparation mounts only model storage and
allows networking. `benchmarks.assets` resolves the requested revision to an immutable commit,
downloads SafeTensors/native assets and records hashes; existing destinations are never overwritten.
Inference imports remain lazy and require local paths. The runner verifies a loopback-only network
namespace before loading a candidate; use the documented `--network none` containers.

The successful V1 stack remains Python 3.12.3 / Torch 2.6.0+cu124 / cuDNN 9.1 despite the CUDA 13.3.1
container label. IDE-host Python is still 3.14 and its direct NVIDIA command fails; container GPU
access succeeds. Do not upgrade the verified application dependencies to reconcile these labels.
The project/lock version mismatch is documented rather than changed in this phase.

Runtime repairs are separate from algorithm experiments. Candidate builds/smokes found that NeMo
2.4 requires Transformers 4.51–4.52 rather than the initial 4.53.2 recipe; the isolated recipe uses
4.51.3 plus PEFT 0.15.2. PyArrow 26 also failed with NumPy 1.26 despite dependency resolution;
the Parakeet image pins PyArrow 20. Triton/bitsandbytes JIT loading requires executable temporary
storage; the offline commands now set `--tmpfs /tmp:rw,exec,size=1g`. Initial failures are retained.
Omni's initial PyAV 14.4 source build required an unavailable FFmpeg toolchain; its isolated recipe
now uses the available PyAV 18.0 wheel. These repairs do not change the V1 environment or algorithms.

All five candidate images built and passed `pip check`. Their native class/API imports and tiny
CUDA operations succeeded offline on the RTX 3060. EuroLLM and Omni also executed a 64×64 NF4
linear operation. No candidate model weights were loaded by these smoke checks.

| Image | Offline preparation proof | Full candidate inference |
| --- | --- | --- |
| `simplesubgen-phase1:translategemma` | Native Gemma/model/processor imports and CUDA | Blocked by gated checkpoint authentication |
| `simplesubgen-phase1:eurollm` | Native model imports, CUDA and NF4 | Not executed; checkpoint access/preparation still required |
| `simplesubgen-phase1:parakeet` | Repaired NeMo native imports and CUDA | Not executed; weights still required |
| `simplesubgen-phase1:qwen-asr` | Native Qwen ASR imports and CUDA | Not executed; weights still required |
| `simplesubgen-phase1:omni` | Native Omni imports, CUDA and NF4 | Not executed; weights and bounded AV measurement still required |

Image identities, resolved environments, initial failures and successful smoke records are under
`data/benchmarks/phase1/preparation/`. The final Parakeet image/environment records use
`.attempt3`; its successful offline smoke is `smoke-parakeet.attempt2.json`.

TranslateGemma checkpoint preparation was attempted with no media/transcript mounted and failed
with Hugging Face HTTP 401 gated-repository access. Accept the model terms with the owner's account
and supply `HF_TOKEN` to the preparation container, then use a fresh destination. The incomplete
directory and log are preserved. The attempted immutable revision was
`10042cb0e6e7fdce748996a71dc3dc432a4e0c89`; no Gemma inference or memory-fit result is claimed.

The assembled NLLB files still combine config/tokenizer revision
`f8d333a098d19b4fd9a8b18f94170487ad3f821d` and SafeTensors weights
`a3e77be725cf30383f1faeb8d2f0b0ea98ac554e`. Each run hashes the local files; the final verification
run also records the mixed-snapshot caveat explicitly. Numerical equivalence to one upstream
checkpoint remains unverified.

## Actual NLLB experiments

All runs below use frozen ASR text, not reference corrections. Paths are under
`data/benchmarks/phase1/runs/`. Measurements include loading and file hashing; these translation-only
times must not be compared as end-to-end speed improvements over the 50.684-second V1 clip run.
Translation timers include intermediate artifact serialization; stages are independently reusable.

| Run | Input / strategy / route | Wall seconds | Sampled application GPU MiB |
| --- | --- | ---: | ---: |
| `20261127T171804-49d8f2c8f460` | Existing 60s clip; sentences, direct | 23.178 | 1,358 |
| `20261127T171910-4a79497e17ae` | Same clip; segments, direct | 25.955 | 1,348 |
| `20261127T171937-59dee1642a06` | Same clip; blocks, direct | 21.713 | 1,356 |
| `20261127T172000-7585cca05ac9` | Same clip; sentences, English pivot | 23.509 | 1,358 |
| `20261127T172153-c9036278406c` | Six frozen episode regression cues; segments, limit 512 | 49.727 | 1,372 |
| `20261127T172244-bacf44657cbe` | Same regression cues; segments, limit 64 | 24.235 | 1,350 |
| `20261127T173049-ba97dcaf81a5` | Final enforced-offline/provenance check; clip sentences, direct | 26.007 | 1,358 |

The segment experiment reproduces all 31 existing English texts and all 31 Bulgarian texts exactly.
The same clip becomes six reconstructed sentence units or two conversation blocks. These are
punctuation/pause heuristics; many original cues have no sentence punctuation or speaker boundaries.
Joined output retains Antonio in a larger phrase instead of the isolated Commission sentence, but
some longer blocks visibly contract or omit source material. The pivot also changes or loses names
and dialogue in examples. No grouping strategy or route is promoted as more accurate.

For the replayed English “Aspettare, aspettare.”, the default run produced 255 repetitions,
1,529 characters, exactly 512 decoder sequence tokens, and no ending EOS. The Bulgarian “mia ospite.”
and four other supplied source cases similarly produced 1,020-character repetitive outputs ending
at 512 tokens without EOS. At limit 64, the same defective outputs repeat 31 times and reach exactly
64 tokens (English 185 characters; Bulgarian 124). This verifies limit termination for these replays;
it does not establish why the model entered the loop. A shorter cap does not repair translation.
The original V1 token IDs were unavailable; the new replay supplies the missing native evidence.

The original episode remains the V1 comparison input: 5,379.504 seconds audio, 1,044.299 wall seconds,
5.15x real time, 5,372 MiB sampled application GPU, and 6,215,561,216-byte sampled RSS. Known library
duration is 10,613,680.950723 seconds across 3,784 files, with two durations unknown. The 23.85-day
projection is conditional on representativeness, not a guaranteed library result. No V2 episode ran.

## Actual validation and memory limits

`python3 -m unittest discover -s tests -q`: **128 passed** on host Python 3.14 (3.310 seconds)
and in the offline Python 3.12 container (2.608 seconds). Tests cover V1 call/settings/text parity,
real synthetic stream/clip/AV extraction, immutable audio reuse, grouping and pivots, invalid JSON
mapping preservation, native token overflow, reference separation/scoring, failed runs and unavailable
telemetry, network isolation, private per-task defaults, verified audio-to-video lineage, exact-clip
untimed verification and VRAM guard process-group isolation.
The separately invoked GPU unit suite reports one skipped test without its explicit opt-in flag;
actual CUDA operations and seven NLLB inference runs were executed separately as documented above.

`git diff --check` passes. Ruff's full benchmark/test check reports **17 existing Phase 0 findings**
(including exception-type/style suggestions and the intentional AST test `exec`), with no findings in
new Phase 1 files. The focused correctness lint check passed. Existing baseline files were not
rewritten to resolve unrelated lint findings.

The final NLLB run sampled 4,408,885,248 bytes process-tree RSS, 1,358 MiB application GPU memory,
at least 9,808 MiB whole-device free GPU memory and 20,113,141,760 bytes available host RAM;
no resource guard fired. Process RSS can double-count shared pages and all peaks are sampled.
Candidate images' tiny CUDA/NF4 checks establish kernels/imports only. Full TranslateGemma,
EuroLLM, Parakeet, Qwen and Omni model RAM/VRAM requirements remain unmeasured.

Published quantized Omni 7B figures around 11.6–11.8 GB for some 15-second examples are for a
different AWQ/GPTQ implementation. They do not prove safe fit on this shared 12 GiB GPU or predict
this NF4 path. Full model loading, precision effects, multimodal generation, chunk boundary effects
and offline auxiliary assets still require real candidate inference. Defaults reserve 8 GiB host RAM,
2,048 MiB free VRAM and 10 GiB free disk; documented containers cap RAM at 16 GiB without extra
swap and use four CPUs. Observable cgroup ceilings are recorded in future run execution metadata.
Limits can be changed as explicit recorded feasibility experiments, without introducing quality profiles.

## Evaluation, comparisons and remaining experiments

Open `data/benchmarks/phase1/italian-clip-comparison-final.{json,md}` for V1 alongside A/B/C/pivot/final
verification. Open `episode-repetition-limit-comparison.{json,md}` for decoder-limit evidence.
Complete raw outputs remain in JSON; Markdown excerpts are labeled and do not replace them.
Use `experiment-compare BASELINE_RUN CANDIDATE_RUN --output NEW.json` for each future candidate.
Translation matches the exact frozen transcript hash, ASR matches the original extracted audio hash,
and AV verification remains distinct from recognition. Different clips/corrected sources form separate
groups. Comparisons never read references or rewrite old run/evaluation files.

Use `experiment-evaluate` with a separately supplied `kind:reference` artifact for English, German
or Bulgarian. Optional identity fields are checked. Missing/mismatched references, failed units and
unexcludable unintelligible intervals leave scores null. Translation-unit times receive no target
timing score. AV verification is model opinion and never scored as independent proof. Script,
negation, explicit protected-name spellings, expansion, repetition, emptiness, output limits and
mapping flags are review signals only. The review form separates faithfulness from naturalness.

Next execute TranslateGemma after authorized model access, then EuroLLM A/B/C/D, Parakeet,
Qwen on documented languages, and Omni audio-only/AV/verification on identical bounded scenes.
Keep direct Bulgarian and English-pivot results separate. Repeat the matrix with explicitly corrected
translation inputs when provided, without exposing them to ASR. Add the three English/German/
Bulgarian/Italian scenes and independently verified references before claiming accuracy improvements.
Larger alternatives need a documented rationale after these feasibility measurements.

Stop here for review before integrating production models or constructing the combined V2 episode.
