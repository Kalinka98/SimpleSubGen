# Local bilingual reference review

`bilingual-review` prepares a separate local editor for five development scenes: Groundhog Day 02,
Severance 01/02, The Hateful Eight 03 and World War Z 03. It uses the explicitly frozen Phase 2.1
translation inventory and reviewed selection, verified against their registration report's exact
paths and SHA-256 pins. Every selected English/Bulgarian reference and sample audio SHA is checked.
The original media is not opened, decoded again or modified.

Run from the repository root:

```bash
.venv/bin/python -m benchmarks bilingual-review \
  --inventory data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/translation-preparation.json \
  --selection data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/selection.json \
  --output-root data/benchmarks/phase3-20261129
```

Each invocation prints a new immutable directory under `bilingual-reviews/`. Open that directory's
`index.html` locally, or serve the repository root for consistent browser audio support:

```bash
.venv/bin/python -m http.server 8765 --bind 127.0.0.1 --directory .
```

Then open `http://127.0.0.1:8765/` followed by the exact printed directory's repository-relative path
and `/index.html`. The final Phase 3.0 report records the exact generated opening URL. The server
binds only to the local machine; it is a review tool, never an inference mount.

## Prepared five-scene pack

The generated [review index](../data/benchmarks/phase3-20261129/bilingual-reviews/20261129T110816-e2e42ac35a77/index.html)
and [identity report](../data/benchmarks/phase3-20261129/bilingual-reviews/20261129T110816-e2e42ac35a77/report.json)
are ready. With the local server above running, open this exact URL in another terminal:

```bash
xdg-open 'http://127.0.0.1:8765/data/benchmarks/phase3-20261129/bilingual-reviews/20261129T110816-e2e42ac35a77/index.html'
```

| Scene | English cues | Bulgarian cues | Temporal groups | Groups with several cues in either language | Unmatched English / Bulgarian |
| --- | ---: | ---: | ---: | ---: | ---: |
| Groundhog Day 02 | 31 | 28 | 25 | 3 | 0 / 0 |
| Severance 01 | 15 | 17 | 15 | 0 | 0 / 2 |
| Severance 02 | 16 | 16 | 16 | 0 | 0 / 0 |
| The Hateful Eight 03 | 40 | 21 | 12 | 11 | 1 / 0 |
| World War Z 03 | 32 | 31 | 26 | 7 | 0 / 0 |

These are temporal review aids. For example, The Hateful Eight 03 has several connected English
cues for most Bulgarian groups; Severance 01 retains two unmatched Bulgarian cues. Neither case
proves an omission or a translation error. All groups remain semantically unverified.

The generated pack's recorded source, implementation and page/reference hashes were checked.
The five reference pairs identify their selected audio exactly, and their rendered cue text and
times match their original reference artifacts. An independent CPU check reproduced every
positive-overlap edge, connected component and temporal overlap total. Desktop and narrow-screen
Chrome checks rendered the actual pack, and the linked audio metadata loaded as 90 seconds.

## Reviewing a scene

The linked selected audio is the existing PCM decode of the original audio stream with its native
channels/rate and no enhancement. Clip-relative cue seeking plays a small amount of surrounding
audio. Original media identity, stream metadata, clip offset, audio hash, reference paths/hashes and
quality tiers remain available under **Original reference and source identities**.

English text is read-only. Bulgarian text, cue start/end seconds and cue additions/deletions are
editable. **Review cue** or focusing an editable field shows neighboring Bulgarian and English
text. **Add Bulgarian cue at playhead** creates a draft cue inside the selected clip. Each cue has
an independent playback control. Correct invalid or empty timing fields before downloading.

Groundhog Day 02 explicitly displays the documented “ate fudge” versus “hate fudge” English
wording dispute. Its reference text is unchanged, and the dispute also accompanies corrections.
Review the ambiguity against audio; the editor does not decide it.

Correspondence is recomputed after every Bulgarian edit, time change, addition or deletion from
the revised English cues and the current Bulgarian timing. Positive temporal overlap forms a
bipartite graph and connected many-to-many groups. Cues with no positive overlap remain unmatched;
the nearest English cue is displayed as context only. Every group is marked uncertain because
neither overlap nor subtitle span coverage proves semantic correspondence or audible speech.
Boundary-crossing cue text remains complete. No forced one-to-one matching, automatic translation,
correction, speaker inference or quality promotion takes place.

Displayed `en-segment-*` and `bg-segment-*` identifiers belong to the exact reference revision.
Available original embedded cue IDs are retained separately; they are not guessed for corrected
English revisions whose original cue records no longer match. The original English/Bulgarian
alignment is not reused as if it applied unchanged to the reviewed English cues.

## Saving separate revisions

Drafts are held in the page until downloaded. Record semantic, omission, terminology, idiom,
timing and unresolved-uncertainty notes, then choose **Download separate Bulgarian corrections
JSON**. A sample-specific timestamped filename avoids replacing previous exports. Keep every
export locally as a separate file and version; refreshing the editor discards unsaved edits.
Original references and previous review interfaces remain unchanged.

The downloaded `schema_version=1`, `kind=reference_corrections` record contains:

- The exact original Bulgarian `parent_reference_sha256` and the draft `segments`.
- Original cue IDs, per-draft cue IDs, explicit additions and deleted source cue IDs.
- Unchanged original unintelligible interval declarations, if any.
- English source/audio/sample identities, review notes and the disputed wording.
- Recomputed temporal correspondence and its explicit semantic uncertainty.

It is compatible with the existing `dataset-review` command. After completing human review,
create a new reference revision; use a new output path for each revision. For example, substitute
the downloaded file and actual reviewer/notes below:

```bash
.venv/bin/python -m benchmarks dataset-review \
  --reference data/benchmarks/datasets/samples/groundhog-day-02/references/clip.bg.reference.json \
  --corrected data/benchmarks/phase3-20261129/manual/groundhog-day-02.bg.corrections.v1.json \
  --tier human_reviewed_subtitle \
  --reviewer 'Local operator' \
  --notes 'Reviewed Bulgarian meaning against English and audio; record timing, omissions and unresolved exceptions here' \
  --output data/benchmarks/phase3-20261129/references/groundhog-day-02.bg.reviewed.v1.json
```

The command is an operator step after review, not an automatic declaration. A Bulgarian translation
reference need not be verbatim speech, and this workflow does not promote it to a verified English
ASR reference. Bulgarian references, review packs, notes and corrections remain evaluation-only;
translation inference receives only the separate reviewed English source export. Keep all local
media, references and generated reviews under ignored benchmark storage.

## Validation

Focused tests exercise frozen identity matching, holdout rejection without opening holdout paths,
source/output isolation, immutable exports, HTML/JSON escaping, the disputed wording, many-to-many
and unmatched correspondence, original boundary evidence, and generated editor JavaScript. The
Node DOM harness edits text/timing, checks audio seeking, adds/deletes cues, blocks invalid timing,
recomputes correspondence, downloads the real correction payload and registers it through the
existing `dataset-review` implementation with synthetic references. No audio is semantically
reviewed and no inference runs in these tests.

```bash
.venv/bin/python -m unittest tests.test_benchmark_bilingual_review -v
```
