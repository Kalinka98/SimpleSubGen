# Phase 5.1 — Ambiguity-aware reconstruction

CPU reconstruction improves the existing 60-second Italian pilot to **542/816
English characters (66.42%) and 711/786 Bulgarian characters (90.46%)**. All
generated text remains owned exactly once, in order, including unresolved text
in mandatory sidecars. Neither target reaches the 95% engineering target. These
are partial experimental subtitles; correspondence, translation correctness and
audio synchronization remain separate assessments.

No recognition, translation, embedding inference, checkpoint acquisition,
reference modification, holdout access or production change was performed.
The existing original-video/audio clip is reused without extraction or copying.

## Exact inputs and immutable results

The only Italian input is
`data/benchmarks/phase50-20261130/italian-fresh-whisper-20261130T105325-d1c8eceb967e/report.json`.
Its manifest, frozen source/unit bytes, saved candidate identities, audio identity
and saved mBERT input contract are checked. Strict controls are rebuilt from the
saved similarity evidence; paths, text, native timing and cue output must match.
DP performance measurements are excluded from that path comparison because
replay necessarily records new CPU measurements. No alternative run is selected
by directory age or modification time.

New Italian results:
`data/benchmarks/phase51-20261130/italian-ambiguity-20261130T113047-bcd1b2b0cdc1/report.json`.
Each `v2.{en,bg}.{common,anchors}` has a reconstruction JSON, clip-relative SRT,
separate media-relative SRT and complete coverage/provenance sidecar. Native
records, all competing paths, original target strings, reversible formatting,
rejected passages and exact input identities remain inspectable. Finalized
directories are read-only. The media-relative view adds 180 seconds once; playback
of the local clip always uses the clip-relative view.

The complete original-region diagnosis is in
[the correspondence review](phase51-correspondence-review.md) and the new run's
`original-unresolved-diagnosis.json`. It covers all thirteen originally unresolved
primary regions, including overlapping reason counts. The direct final-cue
inspection is recorded separately in
[the reconstruction inspection](phase51-reconstruction-inspection.md).

## Separate frozen policies

`benchmarks/ambiguity_timing.py` implements
`ambiguity-aware-subtitle-timing-v1`. It validates every retained complete path,
including alternative identities, original phrase ownership, primary anchors and
native evidence. Minimal common envelopes lie between source/target grid cuts
shared by **all** saved paths. A new common cue requires all-path support, at most
three phrases per side, at most seven seconds, no suspicious native intervals or
gap above one second, chronology and readability after the existing bounded
display extension. Internal uncertainty is retained. Score margins are unchanged.

Every ambiguous Italian envelope contains a support gap in at least one retained
path. This conservative condition therefore recovers **zero Italian characters**.
A gap means the saved alignment failed to support that local correspondence;
it does not establish a semantic addition. In several cases the source wording
is visibly present inside an excessively coarse phrase.

`benchmarks/anchor_refinement.py` adds a separate
`saved-anchor-refinement-v1` condition. Its configuration SHA256 is
`cf0f25c1e1e2d2274c6f56d33386ac97efb5589d721bd1e85d9abf9641c8af39`.
It refines rejected common enclosures using the already saved, qualifying primary
word links. It preserves outward/conflicting links instead of pruning them for
convenient cuts. A cut must be uncrossed by those links and coincide with an
original target phrase boundary or an existing source recognition-record edge
inside the uncertain source-boundary range. Every intersected original target
phrase needs a primary anchor. Source-only gaps cannot be bridged.

Each new cue has at most 84 target characters and an actual native source-word
envelope of at most seven seconds. Flagged native evidence, invalid lexical
boundaries, long internal gaps, line overflow and chronological conflicts reject
the candidate. A bounded segmentation maximizes eligible character ownership,
then favors fewer cues; it selects display regions, not a recognition or
translation winner. Cues that fail actual neighbor-limited display readability
are withdrawn to the unresolved ledger. No target-word timestamps or proportional
allocation are created. No text is shortened or repaired.

An early CPU development prototype exposed isolated `Very`→`Grazie` timing and
an arbitrary cut between a title and a name. Before independent phrase judgments
were opened, cuts were restricted to original phrase/recognition-record evidence
and outward links retained. The final configuration was frozen before scoring;
there was no fitting against judgments or references. This conservative repair
reduced the prototype's apparent English coverage rather than hiding weak cuts.

The historical strict reconstruction and display optimizer are unchanged. The
new adapter invokes the numerical display extension on an explicitly identified
internal copy, then restores the separate experimental identity. Native source
estimates stay unchanged. Attempted extensions and final active extensions are
distinguished after readability withdrawal.

## Italian comparison

Counts include original owned whitespace. Timed content alone is emitted to SRT;
the JSON/coverage sidecars preserve all remaining text.

| Target / condition | Timed / total | Unresolved | Timed cues | >20 CPS | Duration violations | Timed line overflow |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| EN Phase 5 strict | 347/816 (42.52%) | 469 | 10 | 4 | 4 | 0 |
| EN Phase 5 display | 347/816 (42.52%) | 469 | 10 | 2 | 1 | 0 |
| EN common + display | 347/816 (42.52%) | 469 | 10 | 2 | 1 | 0 |
| EN saved anchors + display | 542/816 (66.42%) | 274 | 13 | 2 | 1 | 0 |
| BG Phase 5 strict | 319/786 (40.59%) | 467 | 9 | 3 | 3 | 0 |
| BG Phase 5 display | 319/786 (40.59%) | 467 | 9 | 1 | 1 | 0 |
| BG common + display | 319/786 (40.59%) | 467 | 9 | 1 | 1 | 0 |
| BG saved anchors + display | 711/786 (90.46%) | 75 | 17 | 1 | 1 | 0 |

All conditions have zero missing/duplicated target characters, exported overlaps
and chronological reversals. New local timed cues pass their readability screen;
existing controls retain short/fast limitations. English maximum/median CPS is
28.90/16.00 after refinement; Bulgarian is 21.28/15.34. Bulgarian maximum CPS
increases from 20.48 despite the same one-warning count: adding a neighboring cue
can constrain an existing cue's bounded extension. Cue durations, individual line
lengths, native intervals, attempted extensions and remaining constraints are in
each comparison row, not inferred from aggregate coverage.

All three newly timed English and eight newly timed Bulgarian cues were inspected
against the frozen Italian source and their exact saved anchors. The review is
AI text-only, unblinded and has no independent Italian transcript or listening.
The English participant reversal, Bulgarian present-to-future error and Bulgarian
agreement error persist unchanged. A timed correspondence is not endorsement of
those translations.

The source timing is an **anchor envelope**, not complete measured speech timing.
For example, one Bulgarian execution cue ends at 42.720s while the unlinked source
`tradimento` continues to 43.280s; another starts after unlinked `E`. These source
edge omissions are preserved and explicitly reviewed, not repaired using invented
target word times. Native word estimates themselves are also unverified.

## Remaining text and smallest recovery

The Italian sidecars list six residual substrings per language, with exact unit
spans and all abstention evidence. Major residuals are:

| Target | Owned unit-local region | Why it remains unresolved |
| --- | --- | --- |
| EN | u1 [113,198), 85 chars | Several exchanges in one coarse phrase; crossing primary links prevent safe smaller ownership. |
| EN | u1 [225,273), 48 chars | Question ends in two zero-duration native records; attempted earlier fragment fails display readability. |
| EN | u2 [94,111), 17 chars | Reassurance crosses the original coarse source phrase boundary. |
| EN | u2 [185,309), 124 chars | Execution narrative contains conflicting links and an unreadable attempted fragment. |
| BG | u1 [154,184), 30 chars | Yes/thanks/calm are all-path target-only gaps although source wording exists in the preceding coarse phrase. |
| BG | u1 [242,263), 21 chars | Question's final native word estimates have zero duration. |
| BG | u2 [365,389), 24 chars | Short royal-address/assent candidates fail local display/support constraints. |

The smallest next experiment should operate on those owned passages, preserving
the clip, source and current translations. First compare an independently bounded
local correspondence condition using the cached multilingual aligner and explicit
source-record/native edges; include the unlinked edge words in the review packet.
The question near 20.600s needs an independent acoustic-boundary check, not a new
transcript of the whole clip. If selective cached EuroLLM translation is later
approved, use only the problematic owned source passage with source-only context,
retain the original candidate and measure semantic and timing effects separately.
Do not use Bulgarian references or review notes as prompts. **No such inference
was run; approval is required before any new translation or ASR.**

## Five English development regressions

Exact Phase 4.2 controls and acoustic index:

- `phase42-20261130/hierarchical-subtitle-pilot-20261130T061028-f27290a0e368/report.json`
- `phase42-20261130/forced-alignment-index-20261130T0601/report.json`

Paths above are under `data/benchmarks/`. Final metadata-corrected new regression:
`phase51-20261130/ambiguity-english-regression-20261130T113025-60139a596a12/report.json`.

| Condition | Timed / 4,432 | Coverage | >20 CPS | Duration violations | Line overflow |
| --- | ---: | ---: | ---: | ---: | ---: |
| Strict acoustic control | 3,605 | 81.34% | 13 | 20 | 2 |
| Common envelope | 3,683 | 83.10% | 13 | 20 | 2 |
| Saved anchors + display | 3,729 | 84.14% | 6 | 14 | 2 |

| Scene | Strict timed chars | Common | Refined |
| --- | ---: | ---: | ---: |
| Groundhog Day 02 | 976 | 976 | 976 |
| Severance 01 | 438 | 438 | 438 |
| Severance 02 | 763 | 763 | 788 |
| The Hateful Eight 03 | 717 | 717 | 717 |
| World War Z 03 | 711 | 789 | 810 |

No overlap, order or target-content regression occurs. The refined condition also
uses bounded display extensions, so readability improvements cannot all be
attributed to new correspondence. Existing suspicious source intervals, disputed
wording and clipped source text remain unchanged.

The initial regression revision is retained. Its inherited historical exporter
timing label was corrected in a second immutable revision, with **all ten SRTs and
all ten new reconstruction dictionaries identical**. The adapter now explicitly
reports acoustic timing and preserves the old label only as historical context.

Independent phrase judgments were opened only after generation with frozen
policies. Final evaluation:
`phase51-20261130/phrase-evaluation-20261130T113049Z-40ef604bb1e4/report.json`.
The unchanged fine DP paths retain precision/recall/F1 **92.96/94.29/93.62%**.
Coarse accepted-cue Cartesian diagnostics change from **61.51/77.62/68.63%** to
**61.23/80.48/69.55%**. These latter scores penalize membership in merged envelopes;
they do not establish a loss or gain in fine word correspondence accuracy. Two
new subphrase cues cannot be scored against frozen whole-phrase labels and are
explicitly excluded (Severance 02 u2 [349,374), World War Z 03 u2 [231,252)).
The judgments are separately produced AI text assessments, not human/audio ground
truth. No new claim of independently verified local-boundary precision is made.

## CPU cost and performance proposal

The Italian run records 0.535s for input validation/control replay, 0.229/0.268s
for EN/BG common-policy calls and 0.445/0.517s for full EN/BG refinement calls.
Refinement includes common-policy validation and bounded display work; these are
inclusive condition timings and should not be added as disjoint stages. The
function records 4.085s through playback validation before final serialization,
with 83,402,752-byte process peak RSS. The English runner records 5.030s through
pre-finalization, 0.862s total common-policy calls and 2.331s total refinement calls,
with 85,458,944-byte peak RSS. RSS includes JSON loading/copying and prior work in
each process; it is not isolated stage allocation. No model loads or GPU work.

For a later integrated pilot:

1. Load each pinned model once per bounded stage and reuse it across approved
   clips/languages sequentially. Keep resource admission and explicit unloads.
2. Hash immutable checkpoint assets once at stage/session admission and bind the
   verified asset manifest to every operation. Revalidate at a new session or any
   detected asset change; do not replace cryptographic identity with timestamps.
3. Batch small frozen translation/alignment units within measured token/memory
   bounds. Preserve exact ownership, raw outputs, per-unit caps and identities.
4. Recover only residual windows and failed units, with parent/child artifact
   bindings. Do not retranscribe/retranslate successful whole clips.
5. Reuse parsed evidence within a CPU invocation and avoid repeated deep copies
   of the same retained paths in each cue; retain exact external immutable hashes.

This is a proposal. No production cache, lifecycle service or concurrent GPU
execution was introduced.

## Reproduction and playback

These commands use saved artifacts and run no models:

```sh
.venv/bin/python -m benchmarks ambiguity-reconstruction
.venv/bin/python -m benchmarks.ambiguity_regression reconstruct \
  --strict-report data/benchmarks/phase42-20261130/hierarchical-subtitle-pilot-20261130T061028-f27290a0e368/report.json \
  --acoustic-index data/benchmarks/phase42-20261130/forced-alignment-index-20261130T0601/report.json \
  --output-root data/benchmarks/phase51-20261130
```

Each invocation creates a new revision. Frozen phrase evaluation is a separate
evaluation-only command; neither reconstruction runner accepts judgment inputs.

Direct original V1 versus new V2 playback:

```sh
sh data/benchmarks/phase50-20261130/italian-fresh-whisper-20261130T105325-d1c8eceb967e/playback/v1.en.sh
sh data/benchmarks/phase51-20261130/italian-ambiguity-20261130T113047-bcd1b2b0cdc1/playback/v2.en.anchors.sh
sh data/benchmarks/phase50-20261130/italian-fresh-whisper-20261130T105325-d1c8eceb967e/playback/v1.bg.sh
sh data/benchmarks/phase51-20261130/italian-ambiguity-20261130T113047-bcd1b2b0cdc1/playback/v2.bg.anchors.sh
```

The new scripts show an experimental partial-coverage banner. FFprobe counts all
four new SRTs; FFmpeg decodes all four subtitle/video graphs. Automated playback
validation is not human listening or synchronization acceptance.

## Validation and stopping point

Focused tests cover every retained path, exact identity matching, native evidence,
gaps, conflicting/outward anchors, source-record cuts, repetitions, global offsets,
determinism, actual bounded-display withdrawal, lossless ownership, output isolation,
reference isolation and clip reuse. Python 3.12 and 3.14 each discover 1,017 tests:
**1,015 pass and two existing opt-in model tests are skipped** (40.059/38.964s).
All 64 new focused tests are included. Ruff E4/E7/E9/F and `git diff --check`
pass. All 267 explicitly snapshotted Phase 5.0/Phase 4.2 control/index files remain
byte-identical; new manifests, runtime source snapshots, audio identities and
the reused playback clip are checked separately. English and Bulgarian preview
frames were rendered and visually inspected; no human listening is claimed.
Detailed evidence is saved in the completion artifact.

Stop for review. Full episodes, new inference, reference correction, automatic
translation repair, terminology-conditioned generation and production integration
remain outside this iteration. No commits or pushes.
