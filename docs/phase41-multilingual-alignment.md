# Phase 4.1 — Multilingual alignment and experimental subtitle drafts

The saved EuroLLM bounded translations now have real multilingual correspondence
evidence and inspectable **partial** timed SRTs for all five development scenes.
The complete unchanged translation remains in each scene ledger. No complete timed
scene or production-ready subtitle has been established.

## Model and isolated runtime

The only acquired checkpoint is
[`google-bert/bert-base-multilingual-cased`](https://huggingface.co/google-bert/bert-base-multilingual-cased),
revision `3f076fdb1ab68d5b2880cb87a0886f315b8146f8`. Its model card declares
Apache 2.0; Google's [upstream license](https://github.com/google-research/bert/blob/master/LICENSE)
and [multilingual documentation](https://github.com/google-research/bert/blob/master/multilingual.md)
identify the cased model and include both English and Bulgarian. This coverage
supports testing; it does not establish alignment quality for film dialogue.

Acquisition used a fresh local directory, leaving existing caches intact:
`data/benchmarks/models/bert-base-multilingual-cased-phase41-3f076fdb/`.
`acquisition.json` records exact revision URLs, sizes and SHA-256 for six files,
plus the captured upstream API metadata identity. The 714,290,682-byte
`model.safetensors` has SHA-256
`876f584f15ebf14887dec17539c114bb99a032e96b9e72507a51c41e205337fc`,
matching the upstream LFS digest. No second checkpoint was downloaded.

The separate Python 3.12.16 environment lives under
`data/benchmarks/phase41-20261129/alignment-env/`. The experiment pins Torch
2.6.0+cpu, Transformers 4.46.3 and SimAlign 0.4, independently of production.
[The requirements file](../benchmarks/environments/alignment.requirements.txt)
pins the complete resolved package set except the separately installed CPU Torch
wheel. `runtime/resolved-v2.requirements.txt` records all thirty installed versions;
`runtime/environment-v2.json` also fingerprints package METADATA and RECORD files.
Earlier failed setup logs and the incomplete first environment capture are
preserved; only these explicitly named **v2** records bind the successful run.

Network use ended after checkpoint/package acquisition. Model work uses CPU FP32,
four Torch threads, one interop thread, local files only and offline HF settings.
Execution is bounded to 8 GiB virtual address space and 600 CPU seconds. The
Python guard rejects unrelated benchmark opens, directory-relative native opens,
connect calls and UDP sends; the non-escalated sandbox also restricts networking.
This is a controlled local process, not a claim of kernel isolation of arbitrary
native code. Evaluation labels, Bulgarian references, corrections and terminology
reviews are absent from the model input contract.

## Frozen input and alignment evidence

The packet `data/benchmarks/phase41-20261129/alignment-inputs.json` has SHA-256
`4c4b6814b3bd9dd549b31966d0d2fb749ccdf430f9135cdefc217edc682f6043`.
It binds eleven owned groups from the exact completed refinement plan/state:
Groundhog Day 02, Severance 01/02, The Hateful Eight 03 and World War Z 03.
There are 4,317 English and **4,432 Bulgarian characters**. The loader revalidates
each explicit job/run, candidate bytes, original reviewed English lineage, frozen
unit ownership and audio/media identity. It never chooses a latest directory.
The reviewed English is the established translation source; no Bulgarian
evaluation reference is used in correspondence generation.

[The adapter](../benchmarks/multilingual_alignment.py) applies unchanged
[SimAlign](https://github.com/cisnlp/simalign) mutual ArgMax and IterMax to the
same layer-eight BERT embeddings. IterMax uses the upstream defaults of two
iterations and alpha 0.9; no distortion is applied. Parameters were fixed before
evaluation. Whitespace words retain exact Unicode character spans. Fast tokenizer
subword offsets are checked against the upstream slow tokenizer IDs on every
pair. Inputs above the native 512-token limit fail without truncation; these
groups use 69–207 tokens including special tokens.

JSON retains original source/target text, exact word/subword offsets, token IDs,
cosine and scaled similarity matrices, subword and word links, connected phrase
components, unmatched words, crossings and repeated-word ambiguity. One-to-many
and many-to-many edges are correspondence hypotheses. Neither similarity nor
agreement between the two correlated algorithms proves semantic correctness.

The initial run was preserved. A final run after input-guard hardening reproduced
every non-telemetry alignment field exactly. Runtime source snapshots and the
execution receipt distinguish the actual executed code from subsequent host
changes. No ASR or translation was executed.

## Independent correspondence assessment

A separate AI agent, blinded to alignment code/results and all Bulgarian reference
material, inspected only the frozen English/system-output packet. Twelve regions
cover all eleven groups, including short replies, technical language, repetitions,
reordering, omissions and mistranslations. Judgments were independently generated
in parallel and then frozen separately; they were not used to fit parameters.

The frozen labels live in
`alignment-judgments-20261129T220652Z-3abc7899/` under the Phase 4.1 root.
They contain 95 sure and six additional possible links, explicit nulls, uncertain
exclusions and exact pair-global word/character identities. Only the declared
scored word windows are evaluated. Cross-window and uncertain predictions are
reported as unscored, rather than counted as false links. Corpus aggregation
deduplicates `(pair_id, source_word_index, target_word_index)`.

Precision uses sure-or-possible links; recall uses sure links. Coverage means
word linkage within the scored scope, not recognition, translation or timing
accuracy. Explicit null-word links and unsupported predicted links remain
inspectable. These selected, text-only, single-agent AI judgments have no human
or audio validation and no independent rater replication. Their scores are
diagnostic rather than calibrated alignment accuracy.

| Method | Scored links | Precision | Sure-link recall | False links under the frozen convention |
| --- | ---: | ---: | ---: | ---: |
| Mutual ArgMax | 100 | 83.00% | 85.26% | 17 |
| IterMax | 121 | 76.86% | 94.74% | 28 |

The scored scope covers 118/800 source words and 111/768 target words, with
1,341 eligible pairs. Another 577 mutual and 718 IterMax predictions are
unscored. Full-packet word linkage is 78.25% source / 79.82% target for mutual,
and 92.50% / 88.80% for IterMax; those coverage numbers imply no accuracy.
The exact false-edge evidence and per-region counts are retained. For example,
Groundhog Day 02 `u000001` links English `road?` to Bulgarian `камък?`; the
frozen convention treats this literal semantic mismatch as a null/false link.
An intended but mistranslated syntactic counterpart is a different relationship
that a future annotation scheme could record separately. Grammar realization
and idiomatic phrase boundaries also make word-level judgments uncertain.
These results establish a coverage/precision tradeoff, not a winning algorithm.

## Smaller-region context comparison

A separate bounded sensitivity experiment proposes local regions from the saved
whole-group link components, without consulting evaluation labels. Components
must be contiguous on both word axes and internally noncrossing. Adjacent complete
components may join in increasing source/target order, up to twelve whitespace
words per side, with at least two lexical words per side. Each window is strictly
smaller than its owned dialogue group. A fixed first/middle/last rule selects at
most three deduplicated candidates per pair. This tests local context without
replacing the original groups, inventing missing counterparts or choosing better
translations.

The proposal ledger preserves rejected scopes, exact original word/character
indices, substring hashes, unmatched words, boundary-crossing links and repeated
surfaces. The same CPU model and both unchanged methods are rerun on each selected
substring. Returned local token spans must map exactly to the original global
word spans. Comparison records retain both link sets and added/removed links;
no result is automatically selected or attached to subtitle timing. These windows
are themselves uncertain correspondence hypotheses from correlated algorithms.
Differences measure context sensitivity, not semantic improvement.

The [regional comparison](../data/benchmarks/phase41-20261129/alignment-region-comparison-20261129T222712-4bb31c06a23b/report.md)
and [full evidence](../data/benchmarks/phase41-20261129/alignment-region-comparison-20261129T222712-4bb31c06a23b/report.json)
cover **33 regions across all eleven groups**, with at most 27 native tokens per
side. Mutual link sets change in 8/33 regions; IterMax changes in 7/33. Across
these region observations, mutual retains/removes/adds 142/5/5 links and IterMax
152/4/5. Overlapping windows can repeat a global link, so these are observation
counts, not deduplicated corpus scores. Twenty-five windows contain repeated
surface forms flagged as uncertain. No evaluation labels were opened by this run.

Loading took 2.488 s and regional pair work 1.148 s; recorded function wall time
was 4.629 s and complete process time 5.175 s. Peak process RSS was 882,216,960
bytes. These are workload-dependent CPU observations, not a matched throughput
comparison with full groups. The local results demonstrate context sensitivity
and preserve uncertain boundaries; they do not establish better accuracy or
justify automatically replacing whole-group links. Existing SRTs are unchanged.

## Provisional timing and complete content accounting

[Reconstruction](../benchmarks/aligned_subtitles.py) consumes the existing lossless
core plus exact word links. Adjacent target phrases sharing source cue support,
or locally reordered support, are merged while preserving Bulgarian reading order.
Every original target character is owned exactly once. Original translations,
raw outputs, source records, phrase links and reversible display maps remain in
the JSON. Display whitespace changes never rewrite the saved translation.

Timing uses whole, provenance-validated **reviewed English subtitle cue display
intervals**. These are not acoustic word times. All lexical target words in a
component must have supplied links; source word coverage may remain partial and
is reported explicitly. Unlinked content, ambiguous repetitions, nonlocal
support, components spanning more than four source cues, clipped source records,
and conflicting bounds abstain. Those fixed conservative guards were not fitted
to evaluation labels. No proportional timing, word timestamps, content deletion,
translation correction or fabricated speaker identity is introduced.

| Scene | Target characters | Mutual timed / unresolved cues | Mutual timed characters | IterMax timed / unresolved cues | IterMax timed characters |
| --- | ---: | ---: | ---: | ---: | ---: |
| Groundhog Day 02 | 1,142 | 4 / 20 | 132 | 5 / 8 | 201 |
| Severance 01 | 599 | 3 / 9 | 60 | 2 / 5 | 41 |
| Severance 02 | 819 | 5 / 12 | 173 | 6 / 10 | 277 |
| The Hateful Eight 03 | 904 | 11 / 16 | 205 | 4 / 9 | 90 |
| World War Z 03 | 968 | 11 / 16 | 266 | 4 / 6 | 147 |

Mutual ArgMax times 836/4,432 characters (18.86%); IterMax times 756/4,432
(17.06%). Each method accounts for all 4,432 characters independently. More
IterMax links do not necessarily produce more safe timing: diffuse or repeated
support merges regions that then abstain. **All ten SRTs are partial** and all
publication eligibility flags are false. A fully linked but incorrect expression
can still receive provisional cue bounds; these are drafts for inspection.

Each `.experimental.srt` has mandatory `.coverage.json` and scene JSON companions,
including every unresolved substring, exact ownership spans and abstention reasons.
Readability diagnostics include durations, CPS, line overflow and inter-cue gaps.
Overlapping/nonmonotonic proposed bounds are retained but withdrawn from SRT output.
No automatic retiming or condensation repairs a failed constraint.

The exported subsets contain 34 mutual and 21 IterMax cues, with no overlapping
or nonmonotonic exported intervals and no line overflows. Seven mutual and six
IterMax cues exceed the provisional 17 CPS preference; two per method exceed
20 CPS. One mutual cue is shorter than one second. The complete ledgers also
contain eight mutual and eleven IterMax overflowing **unresolved** drafts, retained
without cutting text. Adjacent assessable gaps produce no sub-80-ms flags; gaps
beside unresolved cues remain unassessed. These diagnostics do not verify sync.

Each `.inspect.sh` plays the existing clip audio with a temporary black video and
the partial SRT via FFplay/libass. An on-screen banner gives timed/total character
coverage. No media file is created and source media/subtitles are untouched.
Example, from the exact draft directory linked in the results below:

```sh
sh groundhog-day-02.mutual_argmax.inspect.sh
```

## Remaining synchronization work

Whole-group word alignment is useful correspondence evidence but insufficient
for complete subtitle reconstruction here. Unmatched lexical content is the main
abstention reason; repeated and diffuse links also block timing. A separate coarse
clause/cue correspondence experiment is justified before relaxing those guards.
It should compare complete groups with independently bounded local regions using
the **same** checkpoint first, preserve gaps and reordering, and keep evaluation
labels excluded from parameter selection. No LaBSE or awesome-align acquisition
is justified by this iteration.

Source acoustic alignment remains a separate prerequisite for an end-to-end
pilot. The [fifteen-run timing audit](source-acoustic-timing-feasibility.md) finds
usable native Parakeet evidence for its recognized words, but no saved Whisper
word times. The cached stable-ts/faster-whisper stack plausibly supports supplied-
text forced alignment with the existing Whisper checkpoint. Test that capability
in a separately authorized bounded experiment before requesting another acoustic
model. Neither source forced alignment nor target acoustic timing was executed.

## Results, reproducible commands and validation

The final [alignment evidence](../data/benchmarks/phase41-20261129/multilingual-alignment-20261129T221356-3993972bb684/report.json)
and [readable summary](../data/benchmarks/phase41-20261129/multilingual-alignment-20261129T221356-3993972bb684/report.md)
bind the actual CPU run. Loading took **2.452 s**, the eleven alignment pairs
**2.667 s**, and the recorded function scope **5.661 s**, including validation and
loading but ending before report serialization/finalization. The outer
[execution receipt](../data/benchmarks/phase41-20261129/runtime/final-execution-receipt.json)
records **6.701 s** for the complete process. These are elapsed wall times on CPU,
not summed processor time. Linux process high-water RSS was **997,105,664 bytes**
(950.91 MiB), including imports/loading/work. It is not process-tree or device
memory. Observed parameters were all CPU/FP32, with 177,853,440 parameters.

The [evaluation report](../data/benchmarks/phase41-20261129/alignment-evaluation-20261129T221829-91da6aba334a/report.md)
and [structured scores](../data/benchmarks/phase41-20261129/alignment-evaluation-20261129T221829-91da6aba334a/report.json)
bind exact alignment and judgment identities. Labels were frozen before the final
guarded replay/evaluation, but the initial blinded alignment preceded their freeze;
the report states this chronology explicitly. No parameters or drafts used labels.

The final [draft coverage index](../data/benchmarks/phase41-20261129/aligned-subtitle-drafts-20261129T221515-5b2d4ca6ac0c/report.md)
and [machine-readable index](../data/benchmarks/phase41-20261129/aligned-subtitle-drafts-20261129T221515-5b2d4ca6ac0c/report.json)
link all ten SRTs, scene ledgers, coverage sidecars and inspection scripts.
[Validation](../data/benchmarks/phase41-20261129/draft-validation-20261129T221608-016a317620d2/report.json)
confirms that FFprobe reads the exact exported cue count for each SRT and that
all ten audio/video/subtitle graphs decode. An actual supported Cyrillic cue
and coverage banner were rendered and visually inspected in
[this preview](../data/benchmarks/phase41-20261129/draft-validation-20261129T221608-016a317620d2/partial-draft-preview.png).
This checks playback construction, not human listening or synchronization accuracy.

Existing reports are complete; these commands are optional reproducibility steps
and create separate new output revisions:

```sh
phase41=data/benchmarks/phase41-20261129
alignment="$phase41/multilingual-alignment-20261129T221356-3993972bb684/report.json"
judgments="$phase41/alignment-judgments-20261129T220652Z-3abc7899/report.json"

# CPU-only reporting/reconstruction; no model is loaded.
.venv/bin/python -m benchmarks alignment-evaluate \
  --alignment-report "$alignment" --judgments "$judgments" --output-root "$phase41"
.venv/bin/python -m benchmarks aligned-subtitle-drafts \
  --alignment-report "$alignment" --output-root "$phase41"

# Inspect one existing partial draft. No file is written by playback.
sh "$phase41/aligned-subtitle-drafts-20261129T221515-5b2d4ca6ac0c/groundhog-day-02.mutual_argmax.inspect.sh"

# Optional repeat of the approved offline CPU alignment, using existing local assets.
prlimit --as=8589934592 --cpu=600 -- "$phase41/alignment-env/bin/python" \
  -m benchmarks multilingual-align --inputs "$phase41/alignment-inputs.json" \
  --model data/benchmarks/models/bert-base-multilingual-cased-phase41-3f076fdb \
  --environment "$phase41/runtime/environment-v2.json" --output-root "$phase41"

# Optional local-region sensitivity replay with the same model and fixed rules.
prlimit --as=8589934592 --cpu=600 -- "$phase41/alignment-env/bin/python" \
  -m benchmarks.alignment_region_pilot --alignment-report "$alignment" \
  --output-root "$phase41"
```

The ordinary test command is `python -m unittest discover -s tests`; run it with
`.venv/bin/python` for Python 3.12 and system `python` for Python 3.14. The two
installed-runtime integration tests are opt-in and use the isolated environment:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES='' \
HF_HOME="$PWD/data/benchmarks/phase41-20261129/runtime/integration-hf-state" \
SIMPLESUBGEN_ALIGNMENT_INTEGRATION=1 \
SIMPLESUBGEN_ALIGNMENT_MODEL="$PWD/data/benchmarks/models/bert-base-multilingual-cased-phase41-3f076fdb" \
data/benchmarks/phase41-20261129/alignment-env/bin/python -m unittest \
  tests.test_benchmark_multilingual_alignment.InstalledSimAlignParityTests -v
```

Both Python 3.12 and Python 3.14 runs discovered 777 tests: **775 passed and two
opt-in runtime cases were skipped**. Both runtime cases then passed separately
inside the pinned CPU environment, checking actual upstream SimAlign parity,
deterministic model replay and 77 synthetic matrix cases. Ruff E4/E7/E9/F and
`git diff --check` pass. New focused tests cover tokenizer offsets/token limits,
matching semantics, ambiguity/reordering, exact text ownership, conservative timing,
SRT sidecars, input identities, forbidden reference opens/networking, evaluator
scope/metrics/deduplication, and immutable output revisions.

The separate [preservation audit](../data/benchmarks/phase41-20261129/preservation-after.json)
verifies **all 730 protected historical files unchanged**, all five original
sample-audio hashes, all six downloaded model files, 92 distribution metadata
fingerprints and unchanged frozen judgment hashes. The reference integrity audit
hashes bytes in a separate non-inference process; it supplies no text to alignment
or reconstruction. Media, model weights, extracted audio, references, labels and
all generated evidence remain under ignored benchmark storage. Production
dependencies, existing inference images and previous model caches are unchanged.

No GPU inference, new ASR/translation, reference edits, holdout use, production
integration, commits or pushes are included. Stop for review before further work.
