# Local multilingual alignment feasibility

Inspected on 2026-11-29. This is a capability inventory and a proposed experiment;
no embedding model, multilingual aligner, translation model, or GPU workload was
loaded or executed. No package or checkpoint was downloaded or installed.

Machine-readable evidence is in
[`local-alignment-capability-20261129/report.json`](../data/benchmarks/phase40-20261129/local-alignment-capability-20261129/report.json),
with a sibling SHA256 manifest. Inspection used directory names, small model
configuration files, weight file sizes, Python distribution metadata, and
checked-in environment recipes. Weight contents were not read or rehashed.

## Inspected locations and assets

The search was limited to these explicit locations. It does not establish the
absence of other caches elsewhere on the host or inside container images.

| Location | Observed scope |
| --- | --- |
| `/home/kalinka/dev/SimpleSubGen/data/benchmarks/models` | 11 immediate model directories: 8 contain recognizable weight files; 3 have metadata/cache material without top-level weights |
| `/home/kalinka/.cache/huggingface/hub` | 2 model directories, each with 1 snapshot: Faster Whisper large-v3 and NLLB distilled 600M |
| `/home/kalinka/dev/SimpleSubGen/models` | Absent |
| `/home/kalinka/.cache/torch` | Absent |

The 11 benchmark directories contain these families:

| Family | Directories | Metadata evidence and suitability |
| --- | ---: | --- |
| EuroLLM | 1 | `LlamaForCausalLM`: generative language model, no dedicated alignment head or embedding pooling metadata discovered |
| NLLB | 1 | `M2M100ForConditionalGeneration`: translation generation checkpoint |
| TranslateGemma | 3 | 1 weight-bearing `Gemma3ForConditionalGeneration` directory and 2 metadata-only directories; translation generation assets |
| Qwen2.5 Omni | 3 | `Qwen2_5OmniModel`: multimodal generation assets, including separate fixed/retry cache material |
| Qwen3 ASR | 1 | `Qwen3ASRForConditionalGeneration`: speech recognition checkpoint |
| Parakeet | 2 | 1 `.nemo` weight-bearing directory and 1 metadata-only directory; speech recognition assets |

These are directory counts, not counts of distinct upstream models or complete,
verified usable checkpoints. Configurations were not treated as proof that their
weights load successfully. None of the inspected locations contains a discovered
LaBSE, multilingual BERT, XLM-R, SimAlign-specific, awesome-align-specific, LASER,
or other dedicated multilingual embedding/alignment checkpoint. No
`modules.json`/`sentence_bert_config.json` sentence-embedding pipeline metadata was
discovered in the inspected model/snapshot roots. A generative model may expose
hidden states; that alone does not establish useful cross-language alignment.

## Python and image evidence

Only `importlib.metadata` was used to query distributions. Torch, Transformers,
tokenizers, and model code were not imported. Installed package metadata is not a
runtime compatibility or accelerator check.

| Distribution | `/usr/bin/python` | Project `.venv/bin/python` |
| --- | --- | --- |
| torch | Absent | `2.6.0+cu124` |
| transformers | Absent | `5.14.1` |
| numpy | Absent | `2.5.1` |
| tokenizers | Absent | `0.22.2` |
| sentencepiece | Absent | `0.2.2` |
| safetensors | Absent | `0.8.0` |
| huggingface-hub | Absent | `1.26.0` |
| ctranslate2 | Absent | `4.8.1` |
| sentence-transformers, simalign, awesome-align, laser-encoders, faiss-cpu, fasttext | Absent | Absent |
| scipy, scikit-learn, sacrebleu | Absent | Absent |

The inventory also checked the `sim-align` distribution spelling; it is absent in
both environments. The seven checked-in benchmark requirements files declare
generation/recognition stacks and an isolated SacreBLEU evaluation environment.
They do not declare the dedicated embedding/alignment libraries above. Candidate
recipes declare NumPy `1.26.4`, while the host project environment reports
`2.5.1`; these are different evidence scopes. Dockerfiles and requirement pins do
not prove installed image contents. No Docker image, saved resolved freeze, image
availability, or GPU capability was inspected for this inventory.

The existing `benchmarks/cross_model_alignment.py` implements bounded lexical and
timing correspondence between recognition hypotheses. It supplies no learned
English-to-Bulgarian semantic representation and is not evidence that a local
multilingual aligner is available.

## Focused next experiment

The inspected environment is **not ready to run a dedicated multilingual
embedding/alignment experiment offline**: a suitable discovered checkpoint and
its dedicated runtime are missing. No quality result is available.

The companion lexical-anchor pilot reports 7 groups, 134 target phrase drafts,
and 2,645 target characters, with zero defensible anchored links or times across
its three real scenes. Those counts were supplied as pilot metadata; no candidate
output text was read for this inventory. Its unresolved timing and navigation-only
source envelopes motivate testing cross-language representations, while providing
no evidence yet that such representations will recover defensible links.

A narrowly scoped follow-up could test **LaBSE sentence embeddings as a coarse
English/system-output correspondence diagnostic** on the same five development
scenes. Its official model card describes a shared multilingual sentence space
and a 256-token Sentence Transformers pipeline with CLS pooling, a dense layer,
and normalization. Preserve that complete pipeline; raw mean-pooled NLLB or
EuroLLM hidden states would be a different, unvalidated experiment.
[LaBSE model card](https://huggingface.co/sentence-transformers/LaBSE).

1. Acquire and fingerprint one explicitly pinned checkpoint and a separate,
   pinned CPU environment in a later task. Verify its documented English and
   Bulgarian coverage and dependency compatibility before execution. Keep the
   production environment and existing inference images unchanged.
2. Use only the five frozen English documents and explicitly identified existing
   system-generated outputs. Hash those inputs. Keep references, corrections,
   semantic review notes, holdout scenes, and this terminology ledger out of the
   embedding inputs. Do not generate or revise translations in the experiment.
3. Start with sentence boundaries and exact character ownership derived from the
   frozen text. Record native token counts and reject overlength inputs without
   silent truncation. Normalize embeddings and record cosine similarities for
   current, neighboring, and deliberately displaced output units. Treat scores
   as correspondence evidence requiring bilingual review.
4. Predeclare a small diagnostic set: unchanged pairs, displaced neighbor pairs,
   and synthetic omissions/repetitions. Measure whether the diagnostic ranks
   those controls sensibly, record false matches, CPU time, RSS, and input hashes.
   Do not fit thresholds against reviewed translation errors or declare a model
   winner from similarity scores.
5. Stop at coarse unit correspondence. Sentence embeddings cannot establish word
   ownership, semantic correctness, or subtitle timestamps. If token ownership
   is the actual requirement, evaluate one word aligner as a separate experiment.

For that separate word-level experiment, SimAlign exposes word-index links from
multilingual contextual representations; those indices would need a reversible
mapping to exact original source/output character spans. Its documented tested
runtime is much older than this project's Transformers version, so compatibility
needs an isolated check. [SimAlign upstream documentation](https://github.com/cisnlp/simalign).
Awesome-align is another mBERT-based extraction option, with optional training;
its word links/probabilities are not translation correctness or timing evidence.
No training is proposed here.
[Awesome-align upstream documentation](https://github.com/neulab/awesome-align).

## Separate source-only terminology deliverable

`prepare_source_terminology(plan_path: Path, output_root: Path) -> Path` in
`benchmarks/source_terminology.py` validates the supplied refinement plan and its
adjacent manifest. It accepts exactly the five declared development scene IDs and
opens only their exact frozen `inference-inputs/<scene>/transcript.json` paths.
Original English reference paths are identity metadata only and are never
opened. No other-language reference, review document, model output, or media file
is an input.

The deterministic immutable artifact is
[`source-terminology-5ab2e87b78a4109fc3d9/report.json`](../data/benchmarks/phase40-20261129/source-terminology-5ab2e87b78a4109fc3d9/report.json),
bound to plan SHA256
`76384506e273a9e738b46875374a639e86f0ade58cf777a550aaf58a51ac97bb`.
It contains five per-scene ledgers and a SHA256 manifest: 134 source records,
133 distinct normalized candidate keys, 219 scene/candidate rows, and 461 exact
occurrences. The implementation includes category heuristics for capitalization,
digit-bearing tokens, acronyms, and recurring lexical tokens. A recurring token
has at least four letters and two corpus occurrences; familiarity remains unknown.

Each ledger retains original English record text, half-open Unicode character
spans, every casefolded occurrence of each selected key, nearby English context,
and per-occurrence category evidence. Broad false positives, sentence initials,
and fragmented multiword names are intentional limitations. This is a candidate
inventory rather than a verified glossary. It contains no translated forms,
preferred translations, or inference instructions and is not wired into any
translation condition. Repeated preparation into the same content-addressed
output path fails instead of rewriting the artifact.
