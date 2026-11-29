# Reviewed reference registration

Phase 2.1 registers the operator's eleven supplied English correction exports against the exact original references frozen into `batch-plan.v2.json` and its bound `selection.json`. Groundhog Day 02 keeps its existing verbatim reference byte-for-byte, including the existing declaration. Its documented “ate fudge” versus “hate fudge” dispute remains unresolved; see [overlap reconciliation](overlap-reconciliation.md).

Registration creates a unique `registration-<timestamp>-<id>` directory. It never edits an export or a prior reference. `normalized-corrections/` holds derived exports with whitespace-only cue records removed, retaining every nonempty text, punctuation mark, spelling, repetition, timestamp and list position relative to other nonempty cues. `report.json` journals each removal's original index, available cue IDs, exact timing and removed text. Duplicate `cue_edits` or `cues` views have separately linked structural effects, rather than being counted twice. Derived exports link back to the original correction SHA-256; reviewed reference revisions link to the derived export and exact parent reference.

All new revisions use `human_reviewed_subtitle`. The operator reviewed the exports against audio, but has not declared complete verbatim coverage. The existing review infrastructure records this declaration and validates timing. An invalid nonempty cue blocks registration and is reported; the tool does not repair it. Numeric JSON timestamps may be serialized as floats by that infrastructure, with unchanged numeric values; the derived corrections preserve the original values and all additional fields.

`selection.json` is a new evaluation binding to the same twelve development samples. The original inference plan, completed job identities and measurements remain independent and unchanged. Holdout reservations are preserved as metadata; no holdout artifact is opened. Registration does not call inference, reconciliation, alignment, or reference-dependent text correction.

Run from the project directory:

```bash
.venv/bin/python -m benchmarks asr-register-reviewed \
  --plan data/benchmarks/datasets/expanded-asr-20261128/batch-plan.v2.json \
  --selection data/benchmarks/datasets/expanded-asr-20261128/selection.json \
  --corrections-root data/benchmarks/datasets/methodology-20261129/manual \
  --output-root data/benchmarks/phase21-20261129
```

The command prints the exact new report path. Pass its sibling `selection.json` explicitly to the reviewed-reference evaluation command; do not substitute a new reference in the historical reproduction command. Registration is repeatable into a new unique directory and preserves every earlier result.

The Phase 2.1 registration is [report.json](../data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/report.json), with its [new selection](../data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/selection.json) and [translation preparation](../data/benchmarks/phase21-20261129/registration-20261129T104045-c9e643aaeb55/translation-preparation.json). It registered eleven human-reviewed subtitle revisions, retained the existing Groundhog Day 02 verbatim revision, and removed exactly 24 whitespace-only records. All 24 removals have an original cue ID established by unchanged original index and exact timestamps. Each supplied correction SHA-256 and parent reference SHA-256 still matched after registration.

| Scene | Structural cue removals |
| --- | ---: |
| Severance 01 | 1 |
| The Hateful Eight 01 | 8 |
| The Hateful Eight 02 | 1 |
| The Hateful Eight 03 | 2 |
| World War Z 01 | 9 |
| World War Z 03 | 3 |

The remaining five supplied exports needed no structural cleanup. No nonempty cue text or timing was changed.

## Final declaration checklist

Before any promotion to `verified_verbatim`, the operator should explicitly confirm each applicable item and record exceptions in a new revision:

- Every audible spoken word in the selected audio was checked, including quiet, overlapping, distant and partially intelligible speech; omissions and genuinely unintelligible intervals are documented.
- Contractions, repetitions, names, spelling and punctuation reflect the intended transcription policy, rather than subtitle condensation or model agreement.
- Boundary cues match the audio that is actually inside the clip. Partial words or cue text outside the clip are declared, without silently trimming whole cue text.
- Groundhog Day 01 and 03 have an explicit scope: dialogue only, or all vocal content including singing. Existing music annotations remain unchanged. Complete lyric coverage and language/intelligibility limits require separate confirmation; candidate song transcription is not automatically a hallucination.
- Cue additions/deletions and timing changes in the supplied export were intentional. Removing whitespace-only records expresses a structural cleanup, not a new claim that the corresponding audio is silent.
- Groundhog Day 02's existing disputed wording remains documented until independently resolved by the operator.

Until these declarations are complete, reviewed subtitle scores remain approximate transcript comparisons. No candidate interval is excluded to improve them.

## Translation-only preparation

`translation-preparation.json` lists the twelve reviewed English source identities and matching original Bulgarian embedded reference identities. English quality-tier eligibility is separate from readiness: ten scenes are proposed; Groundhog Day 01 and 03 require singing/scope confirmation first. Bulgarian references remain `unverified_embedded` and need manual semantic and listening review, including omissions, condensation, contractions, names, terminology, idioms, timing and many-to-many correspondence.

The old English/Bulgarian alignment is retained as provenance only. Revised English cues may have been changed, added or deleted, so the old mapping is not validated for the revised source. Review any proposed pairing against both revised English and original Bulgarian cues before translation evaluation.

This inventory exports no translation inputs and runs no translation. A future inference export must contain only the chosen reviewed English source and its identity in a dedicated directory. Bulgarian references, correction directories, evaluation reports and reference parent directories stay outside inference mounts. Human-reviewed English source text is an authorized translation input; Bulgarian reference text remains evaluation-only.
