# SimpleSubGen 2.0 implementation plan

## Goal and constraints

Establish the quality ceiling before adaptive execution. Run every relevant, language-compatible
candidate on identical samples; measure individual and combined results before deciding which
stages production can skip. The approximately 60-day processing objective is flexible.

Keep inference local and offline after asset preparation. Preserve original media and existing
subtitles. Model licences remain separate from the MIT application; initial use is personal and
noncommercial. Keep `TARGET_LANGUAGES=en,bg` and the existing audio-language preference setting.

Phase 0 is complete and reviewed, including offline GPU inference and the complete Italian episode.
Initial Phase 1 model feasibility and the Groundhog Day 02 overlap experiment are complete;
reference-backed generalization and final model selection remain open. The development matrix
now contains 60 completed conditions. Versioned CPU-only evaluation and three-scene error analysis
are complete and reviewed. Phase 2 reference-independent hypothesis correspondence and conflict
indexing are complete and reviewed. Phase 2.1 reviewed-reference evaluation and retrospective
oracles are complete and approved. Phase 3.0 dialogue reconstruction and translation preparation
are reviewed and approved in principle. Phase 3.1 adds evaluation compatibility, local runtime
preflight and exactly three Severance 01 sentence smoke jobs. Bulgarian reference integration
registers a separately labeled AI-assisted cohort. The original thirty translation jobs have now
completed, with 150 exported inference artifacts and 695 owned outputs checked. Phase 3.3 completes
paired lexical evaluation, source-based semantic error analysis, bounded grouping and expanded
screening, and prepares a separate twenty-job refinement matrix. **Stop before new GPU inference,
automatic hypothesis selection, LLM correction or production integration.** Defer the
shared alignment lattice and multi-model selection until after translation and subtitle reconstruction
experiments. Reserve Black Mirror and Rick
and Morty as independent holdout titles. Stop before full independent-ASR reconciliation, a combined
V2 episode or production integration. Never commit, push, publish experimental subtitles beside
media, or start library migration automatically.

## Implementation order

| Phase | Deliverable and acceptance |
| --- | --- |
| 0 — Minimal baseline | Diagnostics, actual inventory, unchanged V1 execution, independent transcript/translation artifacts, quality/resource reports and tests. Report unavailable measurements honestly; stop for review. |
| 1 — Early feasibility | Completed on bounded Italian inputs: all implemented candidates exercised, failures and runtime/native evidence retained. Accuracy is unverified. |
| 1 follow-up — References and isolated audio | Repair model assets/variants/cache/telemetry; implement audio/chunking capabilities and read-only local reference discovery. Produce candidates and stop before selected real sample extraction. |
| 3, brought forward — Audio preprocessing | After sample review, compare original, layout-aware downmix, center/channel selection and optional lightweight enhancement; assess speech preservation, silence-aware boundaries and five-second overlap. |
| 2 — First experimental episode, deferred | After a separate review, combine reference-supported candidates experimentally; generate Italian transcript and English/Bulgarian subtitles, compared with V1 on the same episode. |
| 4 — Reconciliation and verification | Compare candidate combinations, retain disputes and provenance; measure quality cost before introducing selective model execution. |
| 5 — Context-aware translation | Evaluate conversation blocks, terminology and preceding dialogue with validated source mapping. |
| 6 — Alignment and formatting | Compare language-compatible source alignment, translated cue mapping, timing and readability. |
| 7 — Production orchestration | Introduce migrations, durable checkpoints, model lifecycle, independent retries, per-language completion and resource admission; test recovery and idempotency. |
| 8 — Full-series evaluation | Expand to approximately 40 scenes and a held-out set before final model selection; complete a series pilot and unattended recovery tests. |
| 9 — Controlled migration | Separate approval; staged library batches, atomic `Movie.ai.v2.en.srt`/`Movie.ai.v2.bg.srt` publication, monitoring and stop/rollback procedures. |

## Minimal Phase 0

Use the independent `python -m benchmarks` CLI: `doctor`, `inventory`, `run`, `transcribe`,
`translate`, `evaluate`, `compare`. Diagnostic and report commands must not import inference
frameworks. Run exactly one explicit input/sample per inference command.

The baseline adapter calls existing V1 components in worker order. Preserve audio selection,
metadata handling, Whisper settings, reading-duration adjustment, NLLB settings and SRT bytes.
Change only benchmark destinations, clip preparation, evidence recording and temporary ownership.
Do not invoke the production scanner, scheduler, queue or database. Defer existing algorithmic
correctness fixes until the baseline is captured.

Use lightweight versioned JSON files, unique run directories and atomic metadata finalization.
No benchmark database, migrations, generalized execution framework or comprehensive checkpoint
system is needed. Save source transcription and translations independently, including provenance.
V1 does not expose word/confidence/speaker evidence; record it as unavailable.

Measure observable stage/loading/total time, process-tree RAM, GPU/process telemetry and disk use.
Use null values with reasons for unavailable measurements. Keep failed runs. Resource controls
remain independent of quality; provisional production ceilings are not experimental exclusions.
Run one heavyweight model at a time and protect co-tenant services and host memory.

Later production defaults remain provisional: four logical CPUs, 12 GiB application RAM,
8 GiB host-available RAM reserve, at least 2 GiB free VRAM, 50 GiB scratch and a 10 GiB disk
floor. Measure candidate requirements before choosing production admission limits.

Keep evaluation references outside inference manifests and mounts. Explicit manually corrected
transcripts may enter translation experiments, but not ASR. Do not infer ground truth from
generated subtitles. All artifacts stay in application storage; original media is read-only.

## Dataset and experiments

The immediate dataset target is twelve English-audio scenes of approximately 60–120 seconds from
at least four titles containing both English and Bulgarian embedded subtitles. Reuse inventory
metadata and FFprobe only where necessary. Normalize English/Bulgarian language tags and retain
exact indices, codec, title, disposition and track-role evidence. Prefer full-dialogue text tracks;
report image tracks separately without OCR and exclude known AI-generated references. Rank
reference suitability, not assumed accuracy. Discovery reads metadata only; no automatic library
extraction is authorized.

After reviewing the candidate report, explicitly select media, audio/subtitle streams, interval,
edition and challenge labels. Cover clear speech, background noise, overlapping dialogue, quiet
speech, accents and difficult terminology. Reserve independent titles for holdout evaluation before
model selection. Extraction must preserve source media and original reference payload/timestamps,
create separate clip-relative derivatives and align English/Bulgarian coverage many-to-many.
Retain hashes, stream identities, extraction commands and provenance. Everything remains local and
excluded from Git.

References have three distinct quality levels: unverified embedded subtitle, human-reviewed
subtitle and manually verified verbatim transcription. SDH/CC can help ASR review but may omit speech
or include non-dialogue annotations. Preserve originals when normalizing or correcting. WER/CER
against unverified subtitle references are approximate; only verified verbatim speech supports the
stronger ASR comparison. chrF++/BLEU and locally feasible semantic metrics complement synchronization,
readability, coverage and repetition checks; lexical similarity is not definitive meaning accuracy.

Separate ASR-only English recognition, English-to-Bulgarian translation-only and end-to-end Bulgarian
evaluation. ASR/end-to-end inference mounts audio without any references. Translation-only receives
only the explicitly verified English source, never the Bulgarian reference. Evaluation runs after
inference in a different reference-bearing context.

The earlier multilingual objective remains three English, three German, three Bulgarian and three
Italian scenes, plus one full Italian episode. The local English/Bulgarian dataset is the next
practical expansion rather than a replacement for those languages. The owner verifies English,
German and Bulgarian; Italian without reliable references remains qualitative. Later expand to
approximately forty scenes and held-out titles before final selection.

After Phase 0 review, compare Whisper Large V3, Parakeet TDT V3 and Qwen3-ASR on supported samples.
Compare NLLB, TranslateGemma 4B and quantized EuroLLM-9B on identical frozen ASR transcripts and
manually corrected transcripts separately. Evaluate direct Bulgarian translation versus English
pivoting, and feasible higher-capacity alternatives. Test audio-only recognition, direct audiovisual
recognition and audiovisual candidate verification early, in isolated environments as needed.

## Verification and review gate

Tests cover actual V1 worker/adapter order and writer-byte parity, FFmpeg stream selection and clip
offsets, inventory failures, reusable artifacts, known metrics, subtitle diagnostics, incompatible
comparisons, reference separation, failed extraction cleanup and unavailable telemetry. GPU tests
are explicitly enabled separately. Publish preparation instructions before expensive runs.

At the review gate, report changed files, decisions, actual tests, environment limitations, local
commands, reference preparation, next experiments and blockers. Infrastructure readiness does not
imply successful GPU inference or measured quality improvements.

See [preparation instructions](docs/benchmarking.md) and the [model register](docs/model-register.md).

## Authorized Phase 1

NLLB sentence/block experiments, TranslateGemma 4B, NF4 EuroLLM-9B, Parakeet TDT V3,
Qwen3-ASR 1.7B and bounded Omni feasibility have actual local results. The full V1 episode achieved
5.15x real time; no combined V2 episode has run. TranslateGemma's FP16 attempt returned twelve empty
cap-hit outputs; the successful manual BF16 change is retained. EuroLLM's revised labeled context
prompt fixed mapping failures but did not establish better meaning. Parakeet and Qwen share a
30-second boundary error on identical chunk hashes. No independent Italian reference supports WER,
CER or definitive model ranking. Omni 7B crossed the GPU reserve; 3B AV degenerated and verification
returned generic feedback. **Defer Omni from initial V2**, preserving its adapters/checkpoints/results.

Maintain one eventual adaptive pipeline, not configurable quality profiles. Model roles and
selective execution are hypotheses until reference-backed comparisons measure their quality cost.
Keep direct Bulgarian and English-pivot comparisons separate, using identical source artifacts for
both translation candidates. Corrected translation inputs never enter ASR.

The independent experimental CLI reuses Phase 0 artifacts read-only. It never duplicates the
complete episode WAV. Translation outputs retain stable source membership and raw failures;
source spans are not subtitle alignment. NLLB/Gemma use native translation formats; neighboring
instructions/structured mapping are an explicit EuroLLM experiment, with strict validation.
Quantization, chunking, decoding and grouping are recorded experiment variables.

Italian remains qualitative without independently verified references. Repetition, expansion,
length limits, script hints, names/negation hints and mapping diagnostics screen for review only.
Preserve bad outputs and record native stopping evidence before attributing the 255-repeat failures
to generation limits. Do not infer accuracy from model corrections or verification opinions.

Use separate candidate images, prepare assets with no media mounted, then disable networking for
inference. Preserve the working V1 dependency stack and mixed-snapshot NLLB provenance. Actual
candidate build/inference results and outstanding compatibility risks must be reported separately.

The current isolated follow-up implements an untouched original-audio control, explicit channel
selection/downmix, optional lightweight enhancement and silence-aware bounded chunks with an
initial five-second overlap. Record actual derived audio identity, preparation commands, runtime,
resource use and potential speech-loss indicators. Silence/activity measurements are heuristics;
quiet speech is retained and preprocessing benefit must be measured against the control. Expensive
enhancement/vocal-isolation dependencies require a defined later experiment.

Within-model overlapping chunks may conservatively deduplicate matching native timed words or
segments while preserving conflicts. Untimed text retains alternatives without invented acoustic
times. This is not full multi-ASR reconciliation. Subsequent independent-ASR interfaces must align
time/text, retain disputes and native evidence, support language-aware applicability, avoid treating
majority agreement as truth and preserve uncertainty about names or incomplete speech.

Future translation interface experiments separate reconstructed dialogue from subtitle cues, test
plain-text EuroLLM context output with Python-managed source IDs, and assess names, titles,
relationships, negation and completeness. Selective translation verification/retries remain research
hypotheses. Preserve the Italian regression set, including institutional name substitutions, loops,
invented `Sire` dialogue, `provvedere` boundaries, `Conte Ristori`, `alto`/`altro tradimento` and
king–subject reversals; suspected corrections remain unverified.

Infrastructure must record explicit model variants, required auxiliary assets, immutable revisions
and file hashes; keep HF/Hub/Xet caches writable for a non-root process without changing model
mounts. Record actual loaded dtype and applicable EOS/termination evidence with null reasons where
unavailable. Distinguish process completion, structural validity and heuristic output usability;
preserve every empty, repetitive, capped or invalid response. Do not rewrite old measurements.

Use the 2,048 MiB free GPU and 8 GiB available host RAM reserves. No new GPU inference or real media
sample extraction is required to prove the isolated implementation before candidate review.

See [Phase 1 commands](docs/phase1-experiments.md), [reference dataset workflow](docs/reference-dataset.md)
and [implementation report](docs/phase1-report.md). Review the discovery candidates and implemented
audio/chunking changes before sample extraction, full multi-ASR reconciliation or a combined episode.

## Groundhog Day 02 overlap follow-up

The owner subsequently prepared the 90-second English sample and ran original ASR controls and
Parakeet fixed-overlap, silence-aware-overlap and center-channel conditions. Both overlap runs
recover a chunk-boundary passage but the historical timestamp-IoU reconstruction adds words and
interleaves hypotheses. This authorizes a targeted, within-model reconstruction experiment only.

Add native-word midpoint ownership as an explicit alternative; keep the existing strategy and
defaults. Replay existing raw ASR JSON without models, CUDA, media extraction or reference access.
Write new immutable candidates with original identities/provenance, rejected words, ownership
decisions and conflicts preserved separately. Evaluate afterward against the frozen verified
reference, retaining its disputed passages and all prior scores. Do not derive seam choices from
reference text. No cross-model reconciliation or production processing is included.

Review [the overlap report and exact commands](docs/overlap-reconciliation.md) before subsequent
experiments. Sequence-aware seam alignment remains a later proposal. That iteration did not rerun
GPU inference, correct references from model consensus or process additional library media.
The production media-path fallback bug is documented and deferred; preserve the owner's existing
preferred-language default edit without making further production changes.

## Expanded reference-backed ASR preparation

Prepare three 90-second scenes each from Groundhog Day, Severance, The Hateful Eight and World
War Z. Preserve the existing Groundhog Day 01/02 artifacts and use 12:30–14:00 for Groundhog Day 03.
Record exact media, streams, edition, interval, subtitle density, intended acoustic condition and
split in a local selection sheet. Acoustic labels remain proposals until listening review. Reserve
three scenes each from Black Mirror and Rick and Morty; do not extract, infer or evaluate holdout
audio in this development iteration. Keep original subtitle payloads and clip-relative derivatives
separate, version all corrections explicitly and leave new embedded references unverified.

The five conditions are unchanged Whisper Large V3, unchanged Parakeet V3, unchanged Qwen3-ASR
1.7B, fixed 30-second/five-second-overlap Parakeet with midpoint ownership, and silence-aware
Parakeet with five-second overlap and midpoint ownership. Reuse compatible historical inference
and CPU replay artifacts by explicit input/model/configuration hashes. Freeze reference revisions
separately from inference inputs. Resume successful jobs without repeating them; run missing
models sequentially only after review, with existing offline Docker images, caches and reserves.

Reports separate raw/normalized WER/CER and edit counts by reference tier; corpus rates divide
summed edits by summed reference units. Preserve per-sample regressions, missing cells, original
inference loading/runtime/resource evidence, native timing availability and chunk diagnostics.
Seam error counts remain unavailable without independently verified word timing.

**Original prerequisite, completed in Phase 2 below:** optimize
`benchmarks/reconciliation.py::_conflicts()`. Its all-preceding-record scan was quadratic. The
replacement restricts comparisons to overlapping chunks and relevant temporal intervals while
preserving conflict semantics, deterministic ordering and midpoint ownership.

See [the expanded preparation, listening and batch workflow](docs/expanded-asr-evaluation.md).
Preparation and CPU-only reuse/evaluation do not establish generalization. Stop before the GPU
matrix for review; do not commit, push or change production behavior.

## ASR batch execution preflight

The expanded preparation was approved in principle. Confirm pinned Whisper configuration and
offline cache compatibility, preserve explicit target/preferred-language environment values, record
actual worker-side V1 provenance separately from host source hashes and add bounded execution.
Freeze new immutable plan/state files and run exactly one pending Whisper job through the actual
batch runner. Check transcript, manifest, guards, separate evaluation and preview resume; preserve
all existing references/media/history. Stop before the remaining matrix, without committing or
pushing. See [the completed preflight report and continuation commands](docs/asr-batch-preflight.md).

## ASR evaluation methodology correction

Preserve the completed plan/state, all 60 transcripts, references, model assets and historical
evaluation reports. Retain `legacy-v1` as the default methodology and reproduce every historical
metric dictionary exactly. Add separately selectable `dialogue-v1` with symmetric reference and
hypothesis formatting rules, bounded speaker/SDH recognition, raw-span and cue/timing audits, and
retained ambiguous text. Preserve repetitions, punctuation evidence, complete boundary-crossing
cue text and reference quality tiers; subtitle text does not establish acoustic truth.

Export new immutable paired evaluations, reference word counts, per-scene diagnostics and weighted
WER/CER by quality tier. Include Groundhog Day 01 inclusion/exclusion only as diagnostic sensitivity
analysis because singing and incomplete reference coverage remain unresolved. Inspect the original
raw hypotheses for Groundhog Day 01, Severance 01 and World War Z 01 to distinguish recognition
discrepancies from reconciliation defects. Propose reference-independent cross-model alignment
without automatic selection or majority voting. Add focused local cue editing controls; corrections
remain separate human-reviewed versions. See [the methodology report](docs/asr-evaluation-methodology.md)
and [the structured error analysis and alignment proposal](docs/asr-error-analysis.md).

No new inference, holdout evaluation, reconciliation redesign, production change, reference
correction by model consensus, commit or push is authorized in this iteration. Stop for review.

## Phase 2 — Reference-independent cross-model alignment

Build a CPU-only evidence and pairwise correspondence layer over the completed development
artifacts. Freeze a reference-free input manifest from exact batch job/run bindings. Compare
Whisper V1, Parakeet control, Parakeet silence midpoint and Qwen3-ASR control across twelve scenes;
inspect Groundhog Day 01, Severance 01 and World War Z 01 first. Preserve all canonical/raw text,
native records, ownership decisions, source pointers and model/configuration/runtime identities.
Both Parakeet conditions are correlated recognitions, never independent votes.

Keep native Parakeet word estimates, Whisper adjusted segment spans and Qwen ordered chunk text
distinct. Bounded deterministic monotonic phrase alignment may propose exact, substituted,
tokenization/contraction and many-to-many correspondences, explicit gaps or unresolved regions.
Retain competing paths and all original punctuation; similarity does not establish correctness.
Export source evidence and uncertain audio seek intervals. Trace raw alternatives and original
ownership separately, without calling an absent exact match a verified recognition omission.

Optimize the conflict scan with overlapping chunk/native interval indexing; verify exact old
semantics on synthetic cases and saved development artifacts, and measure synthetic full-length
sizes. Do not change midpoint selection. The cross-model aligner remains bounded to scene-sized
inputs and abstains on oversized dynamic-programming matrices.

The operator's independent English reference corrections are outside development inputs and must
not be accessed. Do not use embedded references, evaluation scores, holdout data, majority voting,
model corrections or automatic winner selection. All exports are new immutable local artifacts.
No GPU inference, original media/reference changes, production behavior changes, commit or push.
See [the Phase 2 report and commands](docs/cross-model-alignment.md),
[the evidence schema](docs/cross-model-evidence.md) and
[the bounded correspondence algorithm](docs/cross-model-algorithm.md). Stop for review.

## Phase 2.1 — Reviewed references and retrospective oracle analysis

The Phase 2 reference-access prohibition above applied to alignment development. Its frozen
parameters, hypotheses and pairwise paths remain unchanged. The separate Phase 2.1 evaluation
process may read the eleven operator correction exports, register new immutable reference revisions
and compare those references with the existing sixty candidates and finalized Phase 2 evidence.
It must never feed corrected references back into inference, reconstruction or alignment.

Validate exact parent hashes and preserve every supplied export byte-for-byte. Separate derived
corrections remove only the twenty-four whitespace-only cue records, journaling each removal.
Preserve every nonempty text, timestamp and relative cue order. Use human-reviewed subtitle quality
until complete verbatim coverage is explicitly confirmed. Keep Groundhog Day 02's existing verified
revision and disputed wording unchanged. Groundhog Day 01/03 retain music annotations and unresolved
singing coverage; whole-scene exclusions are diagnostic only, with no candidate interval trimming.

Create a new evaluation selection and binding independently of the original inference plan/state.
Copy original and dialogue-normalized metrics and historical runtime/resource evidence exactly;
score new references separately with legacy lexical normalization. Report raw/normalized WER/CER,
S/D/I and weighted metrics by reference tier, exact identities and singing sensitivity. Evaluate
frozen pairwise disagreements conservatively, treating Parakeet variants as one correlated family.
Never force ambiguous pairwise paths into common regions.

Report reference-dependent retrospective fixed-condition and whole-scene candidate oracles. A span
oracle requires a defensible nonoverlapping correspondence partition; otherwise retain an explicit
unavailable result. Export identities only, without new words or reference-derived transcript text.
Prepare English/Bulgarian translation reference inventory and manual review requirements without
running translation or exposing Bulgarian references to future inference inputs.

See [the Phase 2.1 comparison and commands](docs/phase21-reviewed-evaluation.md),
[reference registration and declaration checklist](docs/reviewed-reference-registration.md) and
[reference-backed disagreement analysis](docs/reference-oracle-analysis.md). Stop for review without
GPU inference, holdout access, production changes, historical artifact overwrites, commits or pushes.

## Phase 3.0 — Dialogue reconstruction and translation preparation

Use the explicitly frozen Phase 2.1 translation inventory and reviewed English selection. Prepare
Bulgarian review for Groundhog Day 02, Severance 01/02, The Hateful Eight 03 and World War Z 03.
Reviewed English is a deliberate translation-only source; ASR reconstruction and alignment remain
reference-independent and unchanged.
Preserve the original English/Bulgarian references and prior interfaces. A separate local editor
provides original sample audio playback, read-only reviewed English, editable Bulgarian text and
times, add/delete controls, neighboring dialogue and uncertain temporal many-to-many links that
are recalculated after edits. Downloads are separate parent-bound corrections; no automatic
translation, text correction or quality promotion occurs. Expose the Groundhog Day 02 wording dispute.

Implement an experimental shared representation that separates recognition evidence, owned
translation units and deferred final subtitle cues. Reconstruct reviewed English first, then
demonstrate compatibility with saved Whisper, Parakeet and Qwen evidence. Keep exact canonical
text, punctuation, repetitions, names, character/token/segment provenance and explicit context
ownership. Sentence punctuation, adjacent incomplete clauses, explicit speaker evidence and
bounded length are deterministic grouping hints. Only genuine mapped native timing can support
acoustic pause decisions; subtitle times, Whisper adjusted segments and Qwen chunk windows remain
coarse evidence with no invented word timing or speaker identity.

Prepare six conditions across five scenes: EuroLLM NF4 segments/sentences/blocks/context, plus
NLLB 600M sentences and TranslateGemma 4B BF16 sentences. This isolates grouping within one model
and model effects on identical frozen sentence inputs, without claiming every strategy generalizes
to every model. Reuse cached assets and saved working image identities; do not download or load
models during preparation. Future jobs run sequentially with existing offline/resource guards.

Export dedicated English-only transcript/unit inputs with exact hashes, character-span ownership
and Python-owned IDs. The optional frozen-unit runner consumes these bytes without regrouping.
EuroLLM plain current-unit output is an explicit experimental opt-in; preserve historical JSON
context prompts and all historical defaults. Bulgarian references, reviews, inventories and reports
remain outside future inference mounts, prompts, glossaries and model selection logic.

Plan chrF++/corpus BLEU as supplementary lexical evidence and a human rubric for semantics,
omissions, additions, names/terminology, negation/relationships, natural Bulgarian, idioms and
continuity. Keep semantic translation quality separate from cue timing and readability. Do not
optimize candidates to imitate one reference wording. See [the Phase 3.0 report](docs/phase3-dialogue-translation.md),
[bilingual review](docs/bilingual-reference-review.md), [dialogue representation](docs/dialogue-reconstruction.md)
and [translation matrix](docs/phase3-translation-matrix.md).

Stop for review before executing translation inference. No automatic ASR reconciliation, shared
alignment lattice, holdout access, production changes, reference/history overwrites, commits or pushes.

## Phase 3.1 — Translation execution preflight

Preserve the immutable thirty-job preparation and English inference inputs. Add an explicit
evaluation-side adapter that verifies exact transcript/unit hashes and original reviewed English
identity/audio lineage through the preparation and registration metadata before projecting the
new source schema into the historical evaluator. Test with synthetic Bulgarian references only;
never read the operator's Bulgarian corrections or reference text in this iteration.

Verify the three pinned local images and caches without downloads. Execute only Severance 01
NLLB, TranslateGemma and EuroLLM sentence jobs on the same frozen eight-unit English source.
Retain original source ownership, resource reserves, offline networking, read-only mounts,
actual loaded dtype/quantization, native token/EOS/cap evidence and raw outputs. Distinguish
execution, structural completeness/screening and unmeasured semantic quality.

Reuse the existing prepared commands through a small sequential, preview-by-default launcher.
Bind successful jobs to exact run/artifact identities, resume without repeating them, and bound
new work explicitly. Keep state and new receipts/reports outside immutable preparation files.
Record actual Docker image/resource/mount configuration separately from host source hashes.
NLLB sentence translation is a historical-model control, not an exact V1 segment baseline;
defer the additional V1-style segment control until the initial matrix has been evaluated.

See [the Phase 3.1 results and continuation commands](docs/phase31-translation-preflight.md),
[evaluation compatibility](docs/prepared-translation-evaluation.md) and
[the resumable workflow](docs/translation-continuation.md). Stop before the remaining twenty-seven
jobs or real Bulgarian reference evaluation. No production changes, holdout access, downloads,
historical overwrites, commits or pushes.

Phase 3.1 is complete: three real sentence jobs produced 24/24 nonempty owned outputs with
observed FP16/BF16/NF4 precision, EOS termination and no structural/cap screening flags.
Evaluation-side binding passed without Bulgarian reference access. Resume reused all three
and left twenty-seven pending. The NLLB daemon-observation race was repaired; its complete
run was explicitly adopted with the original missing-receipt limitation preserved. Semantic
translation quality remains unevaluated. Stop for review before continuing.

## Bulgarian AI-assisted reference integration

Register the five independently supplied AI-assisted text-review exports as a separate evaluation
cohort. Retain `unverified_embedded` under the existing quality-tier contract and record explicit
AI-assisted, non-human, non-audio-verified provenance. Validate correction/report hashes, original
Bulgarian parent, reviewed English source, frozen units and sample/audio/media lineage. Preserve
original exports, embedded references, English inputs and every historical run/report.

Retain both reference cohorts for lexical comparison. Evaluate only the three completed Severance
01 candidates; report the other twenty-seven jobs as unexecuted. Source-based qualitative review
uses existing English/candidate text before seeing Bulgarian references, accepts faithful natural
alternatives, and supplies no scalar quality score, model ranking or automatic corrections.
Keep all Bulgarian text, review notes, terminology and corrections outside inference mounts/prompts.
No additional inference is authorized.

Groundhog Day 02's ate/hate ambiguity and World War Z 03's clipped final sentence remain unresolved.
See [the registration, limits and evaluation workflow](docs/bulgarian-ai-reference-integration.md).

Completed: five new AI-assisted references (113 original cues, 80 modified, 31 unchanged,
two deleted, 111 surviving); six lexical comparisons for the three existing candidates;
24 source-based qualitative unit assessments; all eighty-four preserved input/history
artifacts unchanged. Both reference cohorts remain unverified. The other twenty-seven
translation jobs were not executed, and frozen English inputs remain unchanged.

## Phase 3.3 — Translation quality refinement

Complete paired lexical evaluation of the thirty completed translation jobs using the exact
execution state and registered Bulgarian cohort. Keep original embedded and AI-assisted scores
separate from semantic assessment. Source-only, model-visible AI review records exact candidate,
run, configuration, source-unit and ownership evidence; selected coverage does not imply an
exhaustive semantic error rate. Execution success and EOS do not establish translation accuracy.

Add opt-in `bounded-dialogue-v1` grouping with a flexible 350-character target, preferred
250-character minimum and 500-character maximum. Preserve complete sentences, continuations,
short exchanges and exact canonical ownership, punctuation, repetitions and timing provenance.
Retain indivisible overruns with review evidence. Preserve all four historical strategies and
exports; infer neither speakers nor word timestamps.

Add separate versioned CPU screening for instruction echoes, commentary, unexpected source-language
retention, short-input expansion, cross-unit duplicates, possible context contamination and
source-term variation. Preserve raw outputs and legacy signals. Flags neither repair text nor
establish correct terminology. Test saved failures without inference.

Prepare four conditions on the same five development scenes: NLLB independent segments,
NLLB bounded groups, TranslateGemma BF16 bounded groups and EuroLLM NF4 bounded groups. All
three bounded conditions share one exact frozen unit file per scene. The independent-segment
condition is V1-like; document source, truncation and explicit/default decoding differences.
Reuse pinned local assets, isolated mounts and existing resource guards. Exclude the failed
plain-context prompt and reference-derived terminology from the new matrix.

Completed: thirty candidates and sixty paired lexical evaluations; 271 selected outputs
inspected across all thirty jobs with 28 semantic findings; all 695 outputs screened; twenty
new jobs prepared, initialized and previewed with zero execution. Eleven shared bounded groups
contain 253–480 characters; the matrix proposes 167 outputs including the 134 segment controls.
All 601 ordinary tests pass on Python 3.12 and 3.14. Preserve historical artifacts and stop
before new GPU inference, holdout access, production changes, downloads, commits or pushes.

See [Phase 3.3 results and commands](docs/phase33-translation-refinement.md) and the separate
[source-only terminology proposal](docs/translation-terminology-proposal.md). Terminology
enforcement remains a future experimental condition, with no hardcoded scene corrections.

## Phase 3.4 — Bounded translation evaluation and architectural decision

Completed CPU-only evaluation of the existing twenty-job refinement, explicitly inheriting the
original Bulgarian cohort through its exact parent preparation. Validate unchanged English bytes,
reviewed source identity, audio/media lineage, complete child ownership and actual run/configuration/
model identities. Original reference paths/hashes and historical exact-plan evaluator behavior remain
unchanged; no reference text is copied into child inputs or inference.

The combined fifty-job comparison contains 100 paired scene evaluations, twenty native corpus
chrF++/BLEU summaries and all 862 owned outputs. Preserve per-run translation/loading/fingerprinting
and recorded wall times, native token/EOS/cap telemetry, observed precision, sampled application/device
resources and separate legacy/expanded screening. All outputs have EOS and no caps, which does not
establish semantic correctness. Complete launch wall time outside recorded worker scope is unavailable.

All thirty-three bounded outputs were reviewed against owned English under anonymous labels before
identity unblinding. Frozen judgments are separately bound to exact job/run/unit hashes. A sixteen-case
source-only follow-up compares earlier failures using exact source spans. No automatic corrections,
winner selection or reference-derived terminology are introduced. Both Bulgarian cohorts remain
unverified, including the explicitly AI-assisted cohort.

Recommend EuroLLM NF4 bounded groups as the initial primary candidate for a supervised English-to-
Bulgarian pilot. Selective TranslateGemma comparison remains a future review experiment, with no
automatic fallback or selection. NLLB bounded omissions prevent choosing it for the quality-first
path despite high assigned-source throughput. A focused source-only terminology experiment is needed
before unattended use; relationship, idiom and omission errors require separate assessment.

Prepare a lossless many-to-many subtitle reconstruction design with typed timing uncertainty,
target-order preservation and independent semantic/timing/readability gates. Group timing envelopes
must not become published cues. No reconstruction or production integration is implemented here.

See [Phase 3.4 results, identities and CPU commands](docs/phase34-bounded-evaluation.md),
[the provisional architecture](docs/translation-architecture-recommendation.md) and
[subtitle reconstruction design](docs/subtitle-reconstruction-proposal.md).
All 621 ordinary tests pass on Python 3.12 and Python 3.14. Stop for review before additional GPU
inference, terminology-conditioned translation, automatic corrections or production integration.
No holdout access, downloads, historical overwrites, commits or pushes.

## Phase 4.0 — Subtitle reconstruction foundation

Adopt EuroLLM 9B NF4 bounded groups as the provisional primary English-to-Bulgarian
configuration for the supervised development pilot. Production approval is not granted.

Implement a small saved-artifact reconstruction path with lossless target/source phrase
ledgers, exact target character ownership, explicit many-to-many correspondence, typed
source timing and separate reversible display formatting. Unique written number/name-like
anchors propose relationships; repeated, crossing, unmatched and anchor-poor evidence remains
unresolved. Punctuation/count agreement does not establish semantics. No reference-based
alignment, generated correction, fabricated word timestamp or proportional timing is used.

Validate timing against exact original source records and optional audio/clip lineage. Negative,
out-of-clip, inconsistent, overlapping and nonmonotonic evidence cannot supply draft cue times.
Retain raw bounds and explicit reasons; source navigation envelopes are separate from display
intervals. Configurable two-line/42-character/17-CPS/20-CPS diagnostics retain complete content.
One-/seven-second duration and 80-ms gap policies remain provisional diagnostics without retiming.

The three saved EuroLLM runs for Groundhog Day 02, Severance 01 and The Hateful Eight 03 produce
134 inspectable phrase drafts across seven groups, preserving all 2,645 target characters.
All 134 display times remain unresolved: no decisive cross-script written anchors were found.
Line diagnostics report one overflow without removing content; CPS is unavailable. This is
content/inspection readiness, not timing readiness or publishable subtitles.

A separate source-only terminology prototype covers all five frozen English development
transcripts: 134 records, 133 distinct uncertain candidate keys and 461 exact occurrences.
It includes English context and generic selection evidence, with no preferred target forms,
reference-derived glossary, prompt changes or connection to reconstruction.

The scoped local inventory found no dedicated multilingual embedding/alignment checkpoint in
inspected caches. Propose a separately authorized pinned representation/word-alignment experiment
with frozen English/system-output inputs and controlled mismatches, followed by independent
source timing/readability validation. No new model is downloaded, loaded or executed here.

All 677 ordinary tests pass on Python 3.12 and Python 3.14; all 698 protected historical files
retain their hashes. See [Phase 4.0 artifacts, commands and validation](docs/phase40-subtitle-reconstruction.md) and
[local alignment feasibility](docs/local-alignment-feasibility.md). Stop for review before GPU
inference, model downloads, terminology-conditioned translation, automatic correction, production
integration or media-side subtitle publication. No holdout access, historical overwrites, commits
or pushes.

## Phase 4.1 — Multilingual alignment and partial timed drafts

Acquired only the authorized cased multilingual BERT checkpoint at revision
`3f076fdb1ab68d5b2880cb87a0886f315b8146f8`, verified its Apache 2.0 metadata and
English/Bulgarian coverage, and fingerprinted six files plus thirty resolved
packages in a separate Python 3.12 CPU environment. Production environments,
existing images and cached checkpoints are unchanged.

Offline CPU mutual ArgMax and IterMax now align all eleven saved EuroLLM bounded
groups across the five development scenes. Exact source/target offsets, subwords,
similarity matrices, many-to-many links, gaps, crossings and ambiguity remain
evidence rather than corrections or semantic verification. Actual CPU FP32
execution took 2.452 s loading plus 2.667 s pair processing; complete process wall
time was 6.701 s and peak process RSS 997,105,664 bytes. A guarded replay reproduced
all original non-telemetry evidence exactly; runtime code snapshots preserve
executed-source provenance.

Independent blinded AI text judgments cover twelve regions, 95 sure and six possible
links. Mutual precision/recall is 83.00%/85.26%; IterMax is 76.86%/94.74% under
that frozen convention. The small selected AI-only set has no human/audio
verification. Judgments were independently generated in parallel with initial
alignment, frozen before final replay/evaluation, and never used to tune parameters.
No Bulgarian evaluation reference, correction or terminology review is an input.

Ten local SRTs provide inspectable partial drafts using original reviewed English
subtitle cue display intervals, with no fabricated word times or proportional
allocation. Mutual times 836/4,432 target characters and IterMax 756/4,432. Both
retain every target character exactly once in complete ledgers and export unresolved
text separately. All drafts remain partial and publication-ineligible. FFprobe
validates all cue counts; all ten audio/video/subtitle preview graphs decode and an
actual Cyrillic cue/partial-coverage banner was visually inspected. No original
media or subtitle is changed.

Whole-group alignment is insufficient for complete timing. Propose a separately
measured coarse clause/cue correspondence stage using this same checkpoint before
considering LaBSE/awesome-align or relaxing abstention. A fifteen-run timing audit
finds existing native Parakeet words, adjusted Whisper segments without saved word
times, and a plausible cached Whisper/stable-ts forced-alignment capability. A later
bounded supplied-English acoustic alignment experiment should test those existing
assets before requesting a dedicated checkpoint. None was executed here.

A separate label-free CPU sensitivity comparison covers 33 smaller link-supported
regions, preserving exact original indices, gaps, repetitions and uncertain bounds.
Mutual links change in eight regions and IterMax in seven; these changes are not
assessed as improvements and are not selected into existing subtitle drafts. The
same checkpoint uses 2.488 s loading plus 1.148 s regional processing, with
882,216,960-byte peak process RSS. No additional checkpoint or acoustic model runs.

All 775 ordinary tests pass on Python 3.12 and 3.14; two installed-model parity tests
pass separately. All 730 protected historical files and five sample-audio hashes
remain unchanged. See [Phase 4.1 results and exact commands](docs/phase41-multilingual-alignment.md)
and [source acoustic timing feasibility](docs/source-acoustic-timing-feasibility.md).
Stop for review before new ASR/translation, acoustic model execution, terminology-
conditioned inference, full episodes or production integration. No holdout access,
historical overwrites, additional checkpoints, commits or pushes.

## Phase 4.2 — Hierarchical correspondence and acoustic source timing

Implemented a separate bounded phrase DP over saved mBERT evidence, with Mutual
primary anchors, correlated supplementary IterMax evidence, complete ownership,
explicit gaps, competing paths and ignored/downweighted-link provenance. The
configuration was frozen before inspecting independent evaluation judgments;
no embedding inference or additional checkpoint was needed.

Twenty independently annotated AI text-only regions cover all eleven groups.
Under the new Cartesian phrase-edge convention, hierarchical precision/recall
is 92.96%/94.29%, versus 39.88%/95.24% for existing Mutual reconstruction and
17.64%/99.05% for IterMax. These are selected phrase judgments, not the Phase 4.1
word-link metric, semantic verification or acoustic accuracy. Labels remain
evaluation-only; broad-region Cartesian expansion and AI reviewer bias limit
interpretation. No parameters were tuned against these scores.

The authorized Groundhog Day 02 supplied-English Whisper alignment passed its
actual pinned-runtime and resource checks. The remaining four 90-second scenes
then completed with the same worker/configuration, sequential offline CUDA FP16,
read-only exact inputs and passing RAM/GPU/disk guards. Native words, probabilities,
token IDs, exact source spans and suspicious intervals remain intact. All 3,520
source nonwhitespace characters map to native records, without establishing that
every supplied word was spoken. Low-level token/frame paths were discarded upstream
and are explicitly unavailable. The frozen ate/hate dispute and clipped tail remain.

New display/acoustic timing conditions preserve all 4,432 target characters.
Display timing provisionally covers 3,939 (88.88%; +70.01 percentage points over
Mutual), acoustic timing 3,605 (81.34%; +62.48 points). All ten new SRTs remain
partial, with mandatory coverage/provenance sidecars and unresolved substrings.
Bounded readability joins preserve original/native intervals and complete text;
they reduce short/fast fragments without proportional timing or correction.
Remaining display/acoustic constraints include 3/2 line overflows, 11/13 cues
above 20 CPS and 1/20 duration violations. Exports contain no overlaps or temporal
reversals. Timing agreement with saved Parakeet estimates is not verified accuracy.

All 870 ordinary tests pass on Python 3.12 and 3.14; two opt-in model cases are
skipped in each run. FFprobe validates all ten cue counts, FFmpeg decodes all ten
playback graphs, and Cyrillic cues/partial banners were rendered and inspected.
All 926 protected historical files and five sample-audio hashes remain unchanged.
Actual runtime source snapshots distinguish the executed acoustic worker from
the later scalar-only reporting correction. See [Phase 4.2 results, artifacts and
playback commands](docs/phase42-hierarchical-reconstruction.md) and
[acoustic timing evidence](docs/phase42-source-acoustic-timing.md).

Stop for review before full episodes, new ASR/translation, terminology-conditioned
inference or production integration. No holdout access, downloads, reference edits,
historical overwrites, commits or pushes.


## Phase 5.0 — First integrated Italian V2 subtitle pilot

Implemented a thin development runner with explicit multilingual-v2 ASR-source,
frozen-unit and audio/media lineage contracts. Historical English defaults and
reviewed translation-only contracts retain their previous behavior. Italian
language boundaries and direct Italian→English/Bulgarian routing preserve exact
ownership and reject reference payloads, mismatched identities and unsupported
routes. No production startup or dependency changes.

Verified the exact original Elisa S02E01 media hash and stream 1, reusing the
180–240 second PCM artifact with SHA256 2e2080a0a84da20ab4aeb170cd82335ee4adb4ff585729f1762ba6e78f4e794a.
The saved-recognition downstream pass completed with cached Whisper supplied-text
alignment, direct EuroLLM NF4 translation and CPU mBERT/SimAlign. Its successful
GPU artifacts were reused after correcting a CPU virtual-environment launch bug;
the failed execution and source snapshots remain intact.

The single authorized fresh Whisper run then completed the full pipeline. It
produces the same 815-character Italian text and two bounded groups (338/477
characters), with 143 native word estimates captured before reading adjustment.
Native timing met the fixed operational suitability rule, so no fallback alignment
was needed. A durable exclusive claim prevents additional fresh recognition.
All GPU work was sequential, offline and guarded; no model was acquired.

Fresh English/Bulgarian targets retain 816/786 characters exactly. Strict native
reconstruction times 347/319 (42.52%/40.59%); display extension preserves those
coverage totals while reducing >20 CPS cues from 4/3 to 2/1 and duration violations
from 4/3 to 1/1. All exports remain partial, with zero overlaps/temporal reversals
and mandatory unresolved/provenance sidecars. Correspondence ambiguity remains
the main blocker; Phase 4.2 coverage does not generalize to this Italian clip.

The source-based AI review finds fewer obvious short-input additions than V1,
but retains an English participant reversal and Bulgarian tense/grammar failures.
Italian ASR accuracy remains unknown without an independently verified reference.
No output, name or terminology was corrected automatically.

The fresh pipeline records 147.132 seconds through local playback preparation,
before final metadata serialization. Actual worker peak RAM and whole-device GPU
memory are separated; per-process GPU allocation remains unavailable. All resource
guards passed. Original-video playback clips preserve exact saved PCM, all twelve
comparison graphs/cue counts validate, and English/Bulgarian frames were inspected.

All 951 ordinary tests pass on Python 3.12 and 3.14, with two existing opt-in
model cases skipped. Preservation checks cover 1,193 historical files, original
media/audio, new manifests and pinned model assets. See [Phase 5.0 artifacts,
measurements and playback](docs/phase50-integrated-pilot.md).

Stop for review before full episodes, further inference, model acquisition,
terminology-conditioned translation, automatic correction, holdout use or production
integration. No historical overwrites, reference edits, commits or pushes.


## Phase 5.1 — Ambiguity-aware subtitle reconstruction

Implemented separate, versioned CPU common-envelope and saved-anchor refinement
conditions over the exact fresh Italian Phase 5.0 artifacts. All retained paths,
native words, raw translations, immutable inputs and historical strict/display
controls are preserved. No models were loaded and no inference was repeated.

The complete diagnosis covers all thirteen unresolved primary Italian regions.
Every ambiguous envelope has an algorithmic support gap in at least one retained
path; several target-only phrases visibly have source wording in coarse phrases.
Whole enclosing regions span up to 19.70 seconds and cannot be released simply
by lowering the ambiguity margin. The conservative common policy recovers no
Italian characters. Local refinement uses saved primary links, original phrase
or recognition-record edges, native source-word envelopes and bounded display
extensions, retaining conflicting links and all rejected text.

English timed coverage improves from 347/816 (42.52%) to 542/816 (66.42%);
Bulgarian improves from 319/786 (40.59%) to 711/786 (90.46%). Neither reaches the
95% engineering target. All target characters remain owned exactly once; partial
SRTs have complete unresolved/provenance sidecars. New drafts have no overlap,
order reversal or timed line overflow, while inherited short/fast constraints
remain. All eleven newly timed cues were inspected against source text; unlinked
source-edge words expose remaining synchronization uncertainty and existing
translation semantic errors remain unchanged. Production acceptance is pending.

Five English scenes improve from 3,605/4,432 (81.34%) strict timed characters to
3,729/4,432 (84.14%), without coverage or chronology regressions. Frozen independent
AI phrase evaluation preserves fine DP precision/recall/F1 at 92.96/94.29/93.62%;
coarse accepted-cue diagnostics and unscorable local subphrases are reported
separately. No parameters were tuned against judgments or references.

New immutable Italian/English results, direct V1/V2 playback commands, selective
recovery and model-lifecycle/batching proposals are documented in
[Phase 5.1 results](docs/phase51-ambiguity-reconstruction.md),
[original-region diagnosis](docs/phase51-correspondence-review.md) and
[new-cue inspection](docs/phase51-reconstruction-inspection.md).

All 1,015 ordinary tests pass on Python 3.12 and 3.14, with two existing opt-in
model cases skipped. Ruff and diff checks pass. The 267 explicitly snapshotted
historical Phase 5.0/Phase 4.2 files remain unchanged; new manifests, runtime
snapshots and reused audio/video identities are checked. New SRT cue counts and
playback graphs validate, and English/Bulgarian preview frames were inspected.

Stop for review before additional ASR/translation, checkpoint acquisition,
full episodes, terminology-conditioned inference or production integration.
No holdout access, reference changes, historical overwrites, commits or pushes.
