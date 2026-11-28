# Local reference dataset and next audio experiments

For the subsequently authorized twelve-scene development preparation, explicit reference revisions,
local listening sheets and resumable five-condition batch, see
[expanded reference-backed ASR evaluation](expanded-asr-evaluation.md). Black Mirror and Rick and
Morty remain independent holdout titles; new embedded references remain unverified.

For the subsequently prepared Groundhog Day 02 sample, see the
[targeted overlap replay workflow](overlap-reconciliation.md). Existing raw hypotheses can be
reconciled and evaluated without further GPU inference or media extraction.

Discovery is implemented and runs without loading any model. The current stopping point is the
candidate report: select scenes and reserve holdout titles before extracting real samples or
making further model decisions. The commands below describe the subsequent explicit workflow;
they do not authorize a library sweep. All derivatives, references and local reports belong under
`data/benchmarks/`, which Git and the Docker build context exclude.

The [current discovery report](../data/benchmarks/datasets/discovery/candidates-20261128.md)
contains **113 text-pair candidates across 76 title groups**, plus **25 image pairs**, from 3,784
files. It reused 3,755 inventory entries and re-probed 29 incomplete entries. One existing corrupt
Black Mirror special remains a recorded probe failure. No real samples were extracted.

The leading metadata candidates include Addams Family Values, Barbie, Black Mirror and Groundhog
Day. Tetris, Severance and The Hateful Eight also have text pairs. These are a starting pool for
listening and range selection, not verified references or a proposed accuracy ranking. The report
records all stream choices; holdout title assignments remain unassigned pending review.

## Discover and select

From the repository root, reuse the existing inventory:

```bash
.venv/bin/python -m benchmarks dataset-discover \
  --inventory data/benchmarks/inventory.json \
  --output data/benchmarks/datasets/discovery/candidates-new.json
```

Choose a new report filename on each run. Complete inventory stream metadata is reused; incomplete
entries are probed again. Use `--file '/exact/media.mkv'` or `--root '/exact/library/root'` when
additional probing is necessary. These options inspect metadata, never extract audio or subtitles.
An inventory report remains a snapshot: selected media is re-probed and hashed during preparation.

Each ranked candidate records absolute stream indices, codec, original language tag, normalized
language, title, all dispositions and tags. English `en`/`eng` and Bulgarian `bg`/`bul` are normalized,
including regional variants. Full-dialogue status is an inference from metadata. Forced, commentary
and recognized AI tracks are excluded; SDH/CC is labeled separately. SDH may better preserve spoken
words but can still omit speech or contain sound descriptions. Text pairs are ranked first; image
pairs and unknown codecs remain separate. No OCR is performed. Language/title conflicts require
review; unknown or absent tags are not guessed.

Add known generated tracks that metadata cannot reveal through a separate local file:

```json
{"schema_version":1,"known_ai":[{"media_path":"/exact/media.mkv","stream_index":4}]}
```

Pass that file with `--known-ai /local/known-ai.json`. Generated external subtitles are not embedded
references and are never imported. Metadata screening cannot prove that every unknown track has
human provenance; inspect release notes and subtitle credits during review.

Select **12 scenes of 60–120 seconds across at least four titles**. Use a local selection sheet with
these fields for each scene:

| Field | Required evidence |
| --- | --- |
| Media / edition | Exact path and release/edition; avoid relying on a film title alone |
| Streams | Absolute English audio, English subtitle and Bulgarian subtitle indices from the report |
| Range | Original media start in seconds and duration |
| Conditions | Clear speech, noise, overlapping dialogue, quiet speech, accents, terminology |
| Split | Development or holdout, assigned by whole title |
| Review | Dialogue completeness, timing, SDH annotations, translation source and provenance |

Use three scenes per development title as a starting allocation, distributing all six conditions.
Reserve independent titles before viewing model results on them. Different episodes of the same
series share a title group and should not be split across development and holdout. Difficulty cannot
be inferred from stream metadata: listen to candidate scenes before assigning those labels.

## Prepare one approved selection

Set the values from the reviewed selection sheet, then run exactly one extraction:

```bash
dataset_media='/exact/selected/file.mkv'
dataset_id='title-scene-01'
dataset_audio_index=1
dataset_english_index=2
dataset_bulgarian_index=3
dataset_start=300
dataset_duration=90
.venv/bin/python -m benchmarks dataset-prepare --file "$dataset_media" \
  --audio-stream "$dataset_audio_index" --english-stream "$dataset_english_index" \
  --bulgarian-stream "$dataset_bulgarian_index" --start "$dataset_start" \
  --duration "$dataset_duration" --edition 'Exact edition/release description' \
  --sample-id "$dataset_id" --split development --tag clear_speech \
  --output-root data/benchmarks/datasets/samples
```

The example indices and range are placeholders; replace them with reviewed selections. The command
refuses an existing sample directory and source-adjacent output storage. It never modifies media.
Choose `--split development` or `--split holdout`; the same title cannot be assigned to both within
the same sample storage root. Keep one shared root for this dataset's split check.
It preserves native-channel/rate PCM for the accurate selected interval, an encoded audio stream
copy with its packet-boundary caveat, full selected subtitle tracks, original subtitle packet
payloads/PTS/DTS and codec extradata, and a separate SRT conversion for parsing. Original text and
timestamps stay in the backups; clip-relative references are separate derivatives. Boundary-crossing
cue text is preserved intact and flagged for review. Neither conversion nor clipping verifies text.

Temporal alignment uses a bipartite cue-overlap graph with connected many-to-many groups. It reports
unmatched cues and union-based dialogue-span coverage. Temporal overlap does not establish semantic
equivalence or acoustic speech coverage. No forced one-to-one translation mapping is invented.

The sample manifest records media SHA256, stream identities, exact extraction commands, hashes,
timeline offset, source-integrity verification and failures. Failed preparations remain inspectable.
Only explicitly chosen media is hashed and extracted; discovery does not hash the library.

## Review references without overwriting originals

References start as `quality_tier=unverified_embedded`. Create a new version after review:

```bash
dataset_sample="$PWD/data/benchmarks/datasets/samples/$dataset_id"
.venv/bin/python -m benchmarks dataset-review \
  --reference "$dataset_sample/references/clip.en.reference.json" \
  --tier human_reviewed_subtitle --reviewer 'Reviewer name' \
  --notes 'Edition, dialogue completeness and subtitle synchronization checked' \
  --output "$dataset_sample/references/en.reviewed.v1.json"
```

For ASR ground truth, check **every spoken word against the selected audio**, preserving repetitions,
false starts and intelligible fragments. Remove or label non-dialogue annotations explicitly. Mark
genuinely unintelligible passages; do not invent words. Save corrections as a separate JSON object
with `schema_version:1`, `segments` and optional `unintelligible_intervals`, then create a new version:

```bash
.venv/bin/python -m benchmarks dataset-review \
  --reference "$dataset_sample/references/clip.en.reference.json" \
  --corrected /local/en-verbatim-corrections.json --tier verified_verbatim \
  --audio-checked --reviewer 'Reviewer name' --notes 'Every spoken word checked against audio' \
  --output "$dataset_sample/references/en.verbatim.v1.json"
```

These tiers record an explicit human declaration; software cannot certify that review was performed.
Review Bulgarian translation independently and create its own new reference version. Never replace
the original track, conversion, reference JSON or an older correction. Parent-reference and correction
hashes retain provenance. Suspected Italian corrections remain unverified hypotheses.

For translation-only inference, export just reviewed English source text into a dedicated directory:

```bash
.venv/bin/python -m benchmarks dataset-source \
  --reference "$dataset_sample/references/en.reviewed.v1.json" \
  --output-root "data/benchmarks/datasets/translation-inputs/$dataset_id"
```

This export requires a reviewed tier and recorded review, retains the English source-reference hash,
and contains no Bulgarian text or reference path. ASR receives only `inference/asr`; translation-only
inference receives only this exported English source directory. Do not mount sample roots, reference
directories, discovery reports, selection sheets or evaluator outputs into inference containers.

## Offline ASR and audio comparisons after scene review

Use the already prepared local Parakeet image/checkpoint. This Bash helper accepts experiment flags
while keeping identical original audio, model and resource limits for every run:

```bash
mkdir -p data/benchmarks/phase1/asr
dataset_asr() {
  docker run --rm --gpus all --network none --pid=host --read-only \
    --tmpfs /tmp:rw,exec,size=1g --memory=16g --memory-swap=16g --cpus=4 \
    --security-opt label=disable --user "$(id -u):$(id -g)" \
    -e HOME=/tmp -e HF_HOME=/tmp/huggingface -e HF_XET_CACHE=/tmp/huggingface/xet \
    --mount "type=bind,src=$PWD/benchmarks,dst=/app/benchmarks,readonly" \
    --mount "type=bind,src=$dataset_sample/inference/asr,dst=/input,readonly" \
    --mount "type=bind,src=$PWD/data/benchmarks/models/parakeet-v3-retry,dst=/model,readonly" \
    --mount "type=bind,src=$PWD/data/benchmarks/phase1/asr,dst=/output" \
    simplesubgen-phase1:parakeet experiment-asr --backend parakeet --model-path /model \
    --audio /input/audio.wav --language en --source-offset "$dataset_start" \
    --origin-manifest /input/audio-origin.json --output-root /output \
    --min-available-ram-mib 8192 --min-free-vram-mib 2048 "$@"
}
dataset_asr
dataset_asr --overlap-seconds 5
dataset_asr --chunk-strategy silence --overlap-seconds 5
dataset_asr --audio-mode mono
dataset_asr --audio-mode channel --audio-channel 0
dataset_asr --audio-mode center
dataset_asr --enhancement highpass
```

Run sequentially. Center extraction requires an explicitly labeled FC channel and rejects unlabeled
audio. Channel selection is zero-based within the chosen audio stream. Mono uses FFmpeg's layout-aware
mix; the historical adapter control still decodes mono 16 kHz PCM chunks. Original Whisper uses the
unchanged V1 path unless new transform/chunk options are explicitly requested. Five-second overlap
and signal-silence boundaries are experimental variables, not new defaults. Silence detection is an
energy heuristic and retains every interval, including quiet audio. High-pass filtering at 80 Hz is
a deliberately small optional enhancement experiment; no vocal-isolation model is installed.

Within-model overlap dedup removes only matching text with coincident native timestamps and preserves
raw alternatives and disputes. It does not combine independent ASR models or treat agreement as truth.
Qwen's untimed output and V1's reading-adjusted Whisper ends cannot support acoustic overlap dedup;
those results preserve overlap and explicitly report possible duplicate speech. Partial native timing
cannot replace complete recognized text. No confidence, speaker identity or word timing is invented.
Signal attenuation and clipping diagnostics require audio review; they cannot prove speech retention.
Measure reference error changes, omissions, runtime and resource use against the unchanged control.

For Qwen, substitute image `simplesubgen-phase1:qwen-asr`, backend `qwen-asr` and model directory
`qwen3-asr-1.7b`; its documented language list excludes Bulgarian. Whisper uses the existing V1 image,
local converted model and cached Torch Hub assets as shown in [Phase 1 commands](phase1-experiments.md).
No new GPU experiment has been run as part of dataset discovery.

## Three evaluator-only modes

Use a separate local evaluation environment. Small lexical metrics need no GPU or model download:

```bash
uv venv --python .venv/bin/python data/benchmarks/evaluation-env
uv pip install --python data/benchmarks/evaluation-env/bin/python \
  -r benchmarks/environments/evaluation.requirements.txt
dataset_evaluator="$PWD/data/benchmarks/evaluation-env/bin/python"
"$dataset_evaluator" -m benchmarks benchmark-evaluate --mode asr-only \
  --candidate /local/asr-run/transcript.json \
  --reference "$dataset_sample/references/en.verbatim.v1.json" \
  --output data/benchmarks/datasets/evaluations/asr-new.json
"$dataset_evaluator" -m benchmarks benchmark-evaluate --mode translation-only \
  --candidate /local/translation-run/translation.bg.json \
  --source /local/translation-run/source-transcript.json \
  --reference "$dataset_sample/references/bg.reviewed.v1.json" \
  --output data/benchmarks/datasets/evaluations/translation-new.json
"$dataset_evaluator" -m benchmarks benchmark-evaluate --mode end-to-end \
  --candidate /local/end-to-end-translation-run/translation.bg.json \
  --source /local/end-to-end-translation-run/source-transcript.json \
  --reference "$dataset_sample/references/bg.reviewed.v1.json" \
  --output data/benchmarks/datasets/evaluations/end-to-end-new.json
```

ASR-only requires English transcript/reference. WER/CER is labeled verbatim only with
`verified_verbatim`; subtitle references produce explicitly approximate scores. Translation-only
requires the exact frozen, reviewed English source hash. End-to-end requires the exact generated
English ASR source and rejects a manually corrected/reference source. Declared input identities
must match. Untimed text cannot safely exclude annotated unintelligible intervals and remains unscored
when exclusions are needed. Optional `--run` verifies that the candidate belongs to that run.

chrF++ and BLEU use pinned SacreBLEU, native signatures and one whole-scene text pair. This avoids
inventing one-to-one cue alignment, but whole-scene BLEU is sensitive to length and is not a standard
aligned test-corpus score. Preserve the signature and aggregate aligned dialogue groups separately
in a later evaluated mapping experiment. Without SacreBLEU, scores are null with an explanation.
These lexical measures cannot establish meaning preservation, name correctness or naturalness.
[SacreBLEU documents chrF++ word-order=2 and reproducibility signatures](https://github.com/mjpost/sacrebleu).

Readability reports line limits, reading speed, overlaps and invalid durations. Synchronization uses
exact normalized text matches only; unmatched cues remain unscored. Coverage compares unions of
subtitle spans, separately from any manually annotated speech intervals. Repetition is a review
signal. Translation unit source times are never reused as target subtitle timing. End-to-end JSON
with actual generated target cues can receive timing/readability diagnostics; current MT-only units
cannot, so these measurements remain unavailable until alignment is implemented.

COMET is a feasible candidate for later isolated local semantic scoring: its reference-based model
uses source, hypothesis and reference, and XLM-R supports Bulgarian. It still needs a separately
prepared checkpoint, pinned runtime and host-memory measurement. Do not load it alongside inference
models or download it while media is mounted. BERTScore with a local multilingual encoder is another
possible diagnostic; contextual similarity does not guarantee negation, relationships or omissions
are correct. Neither semantic metric was executed or used for model selection here.
See the [COMET model documentation](https://unbabel.github.io/COMET/html/models.html) and
[published implementation](https://github.com/Unbabel/COMET), and the
[BERTScore implementation and model choices](https://github.com/Tiiiger/bert_score).

An optional minimal Docker evaluator is provided in `benchmarks/environments/Dockerfile.evaluation`.
Build with `docker build -f benchmarks/environments/Dockerfile.evaluation -t simplesubgen-phase1:evaluation .`
without media; run with `--network none`, read-only candidates/references and a dedicated writable
report directory. Evaluator reference access must never be reused as an inference mount template.

## Subsequent interfaces, pending evidence

Future independent-ASR reconciliation should consume audio hashes, native words/segments or untimed
chunk coverage, language applicability and raw alternatives. It should align time and text while
retaining disputed hypotheses; majority agreement cannot prove the correct word or character name.
Character dictionaries may flag inconsistencies but must never silently rewrite plausible dialogue.

Future translation reconstruction should emit dialogue text plus Python-managed source membership,
separate from final subtitle cues. Compare direct and English-pivot Bulgarian using identical frozen
ASR sources, and repeat on reviewed sources as a separate experiment. Test EuroLLM contextual
plain-text output with IDs managed outside generation; retain the successful structured prompt as
an independent control. Names, titles, negation, relationships and completeness need bilingual review.
Selective verification/retries remain hypotheses until reference-backed comparisons establish their
benefit and cost. No model role or routing policy has been selected.
