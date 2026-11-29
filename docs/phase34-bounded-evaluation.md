# Phase 3.4 — Bounded translation evaluation and decision

The completed twenty-job refinement is now evaluated against the original registered Bulgarian
cohorts and compared with the previous thirty jobs. All 33 bounded outputs received a frozen,
blinded source-based AI review. The provisional recommendation is EuroLLM NF4 bounded groups for
the next supervised pilot, with a focused source-only terminology experiment before unattended
use. [Architecture and decision limits](translation-architecture-recommendation.md) give the
reasoning; no production selection or integration occurred.

This iteration is CPU-only. No successful inference was repeated. No GPU inference, downloads,
holdout access, reference edits, automatic corrections, commits or pushes occurred.

## Exact inputs and new artifacts

These paths are explicit identities, not a latest-directory or modification-time convention:

| Role | Artifact |
| --- | --- |
| Original thirty-job preparation | [report.json](../data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/report.json) |
| Original completed state | [state.json](../data/benchmarks/phase31-20261129/translation-execution-20261129T171355-3d8bccafcee5/state.json) |
| Existing thirty-job evaluation | [report.json](../data/benchmarks/phase33-20261129/translation-cohort-evaluation-20261129T192723-4e11e8bab67d/report.json) |
| Refinement child preparation | [report.json](../data/benchmarks/phase33-20261129/translation-refinement-20261129T193252-a0c424f4e701/report.json) |
| Refinement completed state | [state.json](../data/benchmarks/phase33-20261129/translation-execution-20261129T193302-76e19cb78dff/state.json) |
| Original and AI-assisted BG cohort | [registration report](../data/benchmarks/phase32-20261129/ai-assisted-references-20261129T173018-e069ca66beb9/report.json) |
| New twenty-job paired evaluation | [JSON](../data/benchmarks/phase34-20261129/translation-cohort-evaluation-20261129T201825-f24d8c589e2f/report.json), [readable report](../data/benchmarks/phase34-20261129/translation-cohort-evaluation-20261129T201825-f24d8c589e2f/report.md) |
| Combined fifty-job comparison | [JSON](../data/benchmarks/phase34-20261129/translation-comparison-20261129T202044-998a6e7bbf9e/report.json), [readable report](../data/benchmarks/phase34-20261129/translation-comparison-20261129T202044-998a6e7bbf9e/report.md) |
| Complete frozen blinded semantic review | [JSON](../data/benchmarks/phase34-20261129/blinded-bounded-review-20261129T201447-5ab428d0c492/report.json), [all judgments](../data/benchmarks/phase34-20261129/blinded-bounded-review-20261129T201447-5ab428d0c492/report.md) |
| Semantic judgments bound to actual runs | [JSON](../data/benchmarks/phase34-20261129/bound-semantic-review-20261129T202454-794cddfe8ceb/report.json), [identity index](../data/benchmarks/phase34-20261129/bound-semantic-review-20261129T202454-794cddfe8ceb/report.md) |
| Earlier failures compared with bounded outputs | [JSON](../data/benchmarks/phase34-20261129/prior-failure-followup-20261129T202707-03d073313f5d/report.json), [sixteen findings](../data/benchmarks/phase34-20261129/prior-failure-followup-20261129T202707-03d073313f5d/report.md) |
| Refinement expanded screening | [report.json](../data/benchmarks/phase34-20261129/translation-quality-20261129T201716-ea0afbabd72f/report.json) |

## Explicit child-plan compatibility

`translation-cohort-evaluate --parent-plan` enables an evaluation-only inheritance path for
this declared child design. Omitting it retains the historical exact-plan/path behavior.
Arbitrary strategy changes, same-byte path aliases or reference mismatches are rejected.

The adapter validates both preparation manifests, the child's exact parent path/SHA and the
cohort's original parent identity. It verifies all five development scenes and the complete
six-condition parent/four-condition child matrices. Distinct manifest-bound English transcript
paths must have identical bytes, original reviewed-source identity and quality declarations.
The registration, selection, source sample manifest, audio/media hashes, stream, clip offset
and duration must agree. Media/audio are not reopened; this is validated immutable lineage.

All child frozen unit hashes, order and complete ownership are checked. Original independent
segments must retain their parent hash. Only the declared segment/bounded child strategies
are accepted. Candidate binding still validates the actual completed run, exact prepared
configuration, frozen units, model asset hashes and image identities. The comparator also
validates available actual Docker receipts and observed precision. Host worker-code hashes
are not substituted for container runtime provenance; the adopted historical NLLB smoke run
retains its explicitly unavailable daemon receipt.

The evaluator reads both Bulgarian references at their original registered paths. Their exact
paths and hashes are identical in the old and new comparisons. No duplicate reference text
files, quality promotion or inference-input changes are created. Both cohorts remain
`unverified_embedded`; the second has explicit AI-assisted, non-human, non-audio provenance.
Evaluation runs separately from inference, with no new mounts, prompts or model execution.

## Paired corpus lexical results

Each condition has the same five complete scene pairs and 4,317 owned English characters.
The comparison contains 50 candidates, 100 paired scene evaluations and 20 native corpus
summaries. SacreBLEU 2.5.1 signatures are retained: chrF++ character order 6, word order 2,
beta 2; BLEU tokenizer 13a, `effective_order=False`. Corpus BLEU is never an arithmetic
mean of sentence or scene BLEU. Per-scene metrics and exact reference identities are in
both comparison formats.

| Condition | Embedded chrF++ | AI-assisted chrF++ | Embedded BLEU | AI-assisted BLEU |
| --- | ---: | ---: | ---: | ---: |
| EuroLLM segments | 50.982 | 58.360 | 24.474 | 34.787 |
| EuroLLM sentences | 50.313 | 57.709 | 22.913 | 33.262 |
| EuroLLM blocks | 50.620 | 59.275 | 23.746 | 36.953 |
| EuroLLM context | 50.417 | 56.498 | 22.327 | 29.842 |
| NLLB sentences | 52.255 | 59.007 | 26.776 | 38.295 |
| TranslateGemma sentences | 47.529 | 52.849 | 19.563 | 27.765 |
| NLLB segments V1-like | 49.910 | 54.839 | 23.998 | 31.835 |
| NLLB bounded | 36.220 | 37.484 | 12.715 | 15.404 |
| TranslateGemma bounded | 47.829 | 53.406 | 20.693 | 29.646 |
| EuroLLM bounded | 51.348 | 60.316 | 25.292 | 38.136 |

Lexical similarity is separate from semantic accuracy. Condensed/marked-up embedded references
and AI-chosen wording affect scores; natural faithful alternatives may score lower. For example,
NLLB sentences have higher AI-assisted BLEU than EuroLLM bounded, while the source-based review
still documents important semantic failures. No lexical metric alone determines the recommendation.

## Runtime, resources and structural evidence

All 862 saved owned outputs have one nonempty output per frozen unit, complete source accounting,
native EOS observations and no generation cap. All saved execution guards passed. These are
execution/structure facts; semantic omissions can still occur inside a nonempty output.

The table sums five saved runs per condition. `Translation` is `translation_bg` stage elapsed
time, including decoding/screening, excluding loading/fingerprinting/unloading. `Wall` is complete
**recorded benchmark-run** wall time; Docker startup and scheduler gaps were not measured and
remain unavailable. Full stage/component times, all ten conditions and native per-unit token
limits/stop reasons are retained in JSON.

| Condition | Translation s | Recorded wall s | Loading s | Native input/output tokens | App GPU peak MiB | Process-tree RSS peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NLLB sentences | 20.398 | 138.107 | 98.214 | 1601 / 1652 | 1350 | 4.20 |
| NLLB segments V1-like | 19.279 | 135.036 | 96.331 | 1586 / 1562 | 1348 | 4.13 |
| NLLB bounded | 9.431 | 112.614 | 87.377 | 1217 / 763 | 1358 | 4.09 |
| TranslateGemma sentences | 88.651 | 220.736 | 75.875 | 11565 / 1783 | 8416 | 5.56 |
| TranslateGemma bounded | 77.092 | 204.594 | 72.208 | 1974 / 1610 | 8486 | 5.59 |
| EuroLLM sentences | 142.634 | 400.398 | 152.104 | 6634 / 1801 | 6346 | 15.90 |
| EuroLLM bounded | 110.778 | 398.740 | 159.690 | 1636 / 1535 | 6412 | 16.23 |

Observed precision matches the prepared conditions: NLLB FP16; TranslateGemma BF16; EuroLLM
NF4 double quantization with FP16 compute and uint8 quantized storage. Model/parameter dtype
inventories and per-run quantization are preserved. Tokenizers and special-token conventions
differ, so native counts are not a common linguistic unit. Resource peaks are sampled;
process-tree RSS sums can double-count shared memory and are not cgroup peaks. Whole-device
GPU memory includes other applications and is separately recorded. No fresh GPU measurements
were taken in this iteration.

Legacy persisted screening, current baseline screening and expanded versioned screening remain
separate fields. The 167 refinement outputs have zero expanded signals, while baseline signals
still include possible negation loss and incomplete-output flags. Across the original thirty,
expanded screening retains four instruction-echo, six short-expansion, one possible source-language,
two duplicate, two context-contamination and seven terminology-variation signals. Signals overlap
and are review hints, not error rates. The unflagged NLLB omissions show that this screening is
not an adequate semantic acceptance gate.

## Complete bounded-output semantic assessment

A separate AI assessor read all five frozen English dialogues and all 33 candidate outputs,
using only anonymous conditions A/B/C. No model identities, lexical scores, previous error reports,
Bulgarian references, corrections or review notes were supplied. Every source/candidate/raw-output
UTF-8 hash, exact owned span and case ID was checked. Judgments and their manifest were frozen
before root opened the identity mapping: A=NLLB, B=EuroLLM, C=TranslateGemma. The separate binding
artifact then verified all 33 judgments against actual candidate/run/unit/configuration/model
identities without changing them. There are eleven reviewed groups per model, not a subset.

The complete assessment covers omissions/additions, echoes, participant relations, negation/time,
terminology, natural Bulgarian/idioms, repetitions and continuity. It accepts faithful alternatives
and does not require a particular Bulgarian reference wording. It provides qualitative findings,
not a calibrated semantic score or automatic corrections.

| Scene | NLLB bounded | EuroLLM bounded | TranslateGemma bounded |
| --- | --- | --- | --- |
| Groundhog Day 02, 3 groups/model | Substantial omitted exchanges and questions; deception idiom changes sense | Questions/replies and repetitions retained; food/deception senses, address and final causal relation wrong | Dialogue largely retained; invented surprise, food-sense drift and final causal relation wrong |
| Severance 01, 2 groups/model | Seating, consent and memory restrictions omitted; singular/plural participant shift | Main consent/restrictions retained; basement/procedure terminology wrong | Main content retained; two-hour chronology wrong and timing/location generalized |
| Severance 02, 2 groups/model | Much content retained; point deduction lost; term/register drift | Repetitions and deduction retained; `outie` changes from physical adjective to transliteration | `outie` becomes unsupported son/daughter; records become playback machines |
| The Hateful Eight 03, 2 groups/model | Most question/answer and final pen-pal argument omitted | Main sequence retained; invented insult/action and first-person salutation attribution | Changed letter recipient, apparent surname, missing pen-pal distinction/reply and weakened register |
| World War Z 03, 2 groups/model | Disease request and central biological explanation/target contrast omitted | Main exchange retained; clarification question and disease label wrong; trailing fragment absent | Worst-disease sense retained; malformed disease label, merged clarification reply and participant-number changes |

This is text-only AI assessment by one Codex assessor, without audio, human adjudication or
independent rater replication. Anonymous labels reduce direct model-identity bias but writing
style may reveal a model family. Root's architectural interpretation is unblinded and separate
from the frozen judgments. Counts establish review coverage, not semantic accuracy or an error rate.
Groundhog Day's frozen `And I ate fudge` cannot settle the audio ate/hate ambiguity; World War Z's
final ` I have ` is clipped, and no continuation is invented. English does not establish every
speaker's gender or appropriate address register; only supported inconsistencies are assessed.

The separate unblinded follow-up revisits sixteen specific earlier failures using exact
unchanged English span intersections, not invented target phrase alignment. It records old/new
job, run and unit identities, raw hypotheses, candidate hashes and 41 source-span correspondences:

| Earlier evidence | Corresponding bounded evidence | Finding |
| --- | --- | --- |
| EuroLLM GH02 sentences `20261129T182607-bf2046863150`, `u000032/u000034` | `20261129T200147-4dce3638a7a5`, `u000003` | Both negative replies retained; instruction paragraphs absent |
| EuroLLM Hateful03 sentences `20261129T184308-814867f90a76`, `u000013` | `20261129T200827-d9016a5cc619`, `u000001` | Repeated Lincoln questions retained; instructions/invented Sofia dialogue absent |
| EuroLLM WWZ03 context `20261129T185257-1a8c3cdfef87`, `u000023` | `20261129T201121-7cff2e4523ad`, `u000002` | Circulatory-system sentence present after the now-owned host explanation |
| TranslateGemma WWZ03 sentences `20261129T185456-4bafa242aeb1`, `u000008` | `20261129T201040-ba66f599eb40`, `u000001` | Disease request no longer becomes weakness; disease-label errors remain |
| NLLB GH02 negative replies and WWZ03 medical sentences | Same spans owned by new bounded groups | Several prior errors disappear because dialogue is omitted; this is a different failure, not a fix |
| EuroLLM Severance02/Hateful03 whole-scene blocks | New bounded groups in those scenes | Inspected swimming predicate and pen-pal/friend progression restored; other errors remain |

The full follow-up also covers every model's recurring `outie`, preserved repeated apologies,
TranslateGemma's records-to-gramophones substitution and the clipped final English fragment.
These are local comparisons, not a complete old-matrix semantic error rate. Grouping and prompt
ownership differ across conditions; the saved outputs cannot isolate a causal mechanism.
No translation or frozen English was corrected.

## Subtitle reconstruction and next decision

The [subtitle reconstruction proposal](subtitle-reconstruction-proposal.md) requires a lossless
translated-content ledger, source-to-target many-to-many phrase correspondence, target-order
preservation, typed/uncertain timing evidence and separate readability checks. Coarse group
envelopes are not publishable cues. Missing word-level evidence and unresolved relationships
must remain explicit; reconstruction cannot repair omitted translations or discard content.

The [architecture recommendation](translation-architecture-recommendation.md) proposes EuroLLM
bounded as primary for the next supervised pilot, selective secondary translation as an experiment
with review rather than automatic selection, and source-only terminology as a focused prerequisite.
No terminology-conditioned prompts, new inference, corrections or production integration occur.

## CPU reproduction commands

These commands create new immutable reports and perform no inference. Run from the repository
root with the already installed local environments; no dependency installation is needed.

```bash
PARENT="data/benchmarks/phase3-20261129/translation-preparation-20261129T110907-24b6a6ae9cc4/report.json"
CHILD="data/benchmarks/phase33-20261129/translation-refinement-20261129T193252-a0c424f4e701/report.json"
CHILD_STATE="data/benchmarks/phase33-20261129/translation-execution-20261129T193302-76e19cb78dff/state.json"
COHORT="data/benchmarks/phase32-20261129/ai-assisted-references-20261129T173018-e069ca66beb9/report.json"

# Explicit evaluation-only inheritance; references never enter inference.
data/benchmarks/evaluation-env/bin/python -m benchmarks translation-cohort-evaluate \
  --plan "$CHILD" --parent-plan "$PARENT" --state "$CHILD_STATE" \
  --cohort "$COHORT" --output-root data/benchmarks/phase34-20261129

# Reproduce the saved fifty-job comparison with exact existing report identities.
.venv/bin/python -m benchmarks translation-matrix-compare \
  --parent-report data/benchmarks/phase33-20261129/translation-cohort-evaluation-20261129T192723-4e11e8bab67d/report.json \
  --child-report data/benchmarks/phase34-20261129/translation-cohort-evaluation-20261129T201825-f24d8c589e2f/report.json \
  --output-root data/benchmarks/phase34-20261129

.venv/bin/python -m unittest discover -s tests
python -m unittest discover -s tests
```

## Validation and preservation

The ordinary CPU suite passes **621 tests on Python 3.12 and 621 on Python 3.14**. The twenty
new tests cover explicit inheritance, parent/source/audio/unit/cohort/configuration tampering,
unauthorized path aliases/strategies, historical evaluator behavior, candidate bindings,
corpus metrics, timing/token/resource accounting and inference-free CLI dispatch. Ruff
(`E4,E7,E9,F`) passes. Final artifact verification and diff checks are recorded separately below.

The [final verification record](../data/benchmarks/phase34-20261129/phase34-verification.json)
confirms **672 pre-existing files retain their hashes**, both completed states are unchanged,
all 250 exported inference artifacts (300 including worker logs) match their saved identities,
and all 862 outputs retain EOS/no-cap evidence. It checks the ten original registered reference
identities across all ten conditions, shared bounded bytes, all 33 semantic bindings, new report
manifests, isolated saved mounts and passing diff/Ruff checks. Forty-nine Docker receipts include
actual daemon observations; the original adopted NLLB smoke receipt remains explicitly unavailable.
Recorded input/state hashes, rather than modification times, establish these relationships.

All reports and reference/candidate content remain in ignored local benchmark storage. Changes
are confined to benchmark evaluation/report code, tests, these proposals and `PLAN.md`.
Stop for review before additional inference or implementation of the proposed architecture.
