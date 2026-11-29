# Initial English-to-Bulgarian translation architecture

Use **EuroLLM-9B-Instruct NF4 with bounded owned dialogue groups** as the initial primary
candidate for the next supervised development pilot. This is a provisional architecture
recommendation, not a production model selection or approval to run it. Preserve raw output,
source ownership and review evidence. Do not publish group timing envelopes as subtitles.

This recommendation combines the [fifty-job comparison](phase34-bounded-evaluation.md),
the complete source-only assessment of all 33 bounded outputs and the specific earlier-failure
follow-up. It does not follow from the largest BLEU or chrF++ value. None of the tested
conditions is reliable enough for unattended semantic acceptance.

## Why this condition

EuroLLM bounded output broadly retains the question/answer sequences, consent restrictions,
medical explanation and deliberate repetitions in these five scenes. The earlier translated
instructions for isolated `No.` and `The...` do not recur in their owned bounded contexts.
The letter dialogue and medical explanation remain inspectable within two groups per scene.
Source ownership is explicit; unowned neighboring dialogue is not placed in the prompt.

Important errors remain: a food name is translated as an unrelated expression, deception
idioms lose their sense, an already caused feeling becomes a prospective purpose, `outie`
changes meaning across groups, a basement storey becomes a physically cut floor, and a
salutation gains an unsupported first-person attribution. The recommendation does not
accept these errors. It favors a useful starting point for controlled refinement over the
other tested bounded candidates, within this narrow English-to-Bulgarian setting.

TranslateGemma BF16 also retains much of the dialogue and its bounded translation stage is
faster: 77.092 seconds versus EuroLLM's 110.778 across the same 4,317 owned English characters.
However, the frozen blind review finds an invented surprise, an unsupported son/daughter
relationship, a changed letter recipient, temporal distortion and malformed disease terminology.
It improves the earlier `Your worst disease` sense but is not a uniformly safer substitute.
Its sampled application GPU peak is 8,486 MiB versus EuroLLM's 6,412 MiB in these bounded runs.
Model size, quantization and compute differ, so this is a comparison of the actual tested
conditions, not a claim about all precisions or deployments of either model.

NLLB bounded is much faster, at 9.431 seconds, but omits substantial dialogue: the Groundhog
Day accusation, Severance consent/access restrictions, the Lincoln-letter questions and the
World War Z disease request or explanation. All eleven outputs reached EOS. No expanded
screening flag identified these omissions. Its throughput cannot be treated as throughput of
faithfully translated content. Retain NLLB sentence and independent-segment conditions as
cheap controls; do not choose bounded NLLB for the quality-first path from this evidence.
The independent-segment condition is V1-like rather than exact V1 parity, as documented in
[Phase 3.3](phase33-translation-refinement.md).

Whole-scene EuroLLM blocks take 105.809 translation seconds, slightly less than bounded groups,
but earlier review observed omitted content. The bounded result restores the inspected swimming
and pen-pal distinctions. Eleven groups give smaller, traceable review/retry scopes than five
whole scenes. This does not prove that the present grouping sizes are optimal, that all block
omissions are fixed, or that all bounded dialogue is preserved.

## Throughput and lifecycle

Compared with the existing sentence conditions, bounded groups reduce recorded translation-stage
elapsed time by 22.3% for EuroLLM and 13.0% for TranslateGemma. Assigned-source-character throughput
increases by 1.29 and 1.15 times respectively. These are sequential, saved-run observations,
not repeated latency trials or a full-episode capacity estimate. The grouping change is an
observed condition effect; GPU scheduling and cold-start variability remain possible factors.

The complete recorded EuroLLM wall sums are nearly equal: 398.740 seconds bounded and 400.398
sentences, with five cold model loads in each condition. Loading totals alone are 159.690 and
152.104 seconds. Fingerprinting, loading, unloading and recorded overhead remain visible rather
than folded into translation throughput. Docker startup/scheduler gaps were not recorded by
those workers, so complete end-to-end launch wall time is unavailable. A later resident-worker
pilot could measure amortization; no saving is assumed here.

Keep sequential model execution and existing memory/VRAM/disk reserves. Do not assume the primary
and secondary models can coexist. Sampled process-tree RSS can count shared mappings repeatedly;
EuroLLM's 16.23 GiB sum is not a measured cgroup peak. Application GPU memory and whole-device
memory are separate observations. Retain actual quantization/dtype and asset/image identities.

## Selective secondary translation

A **selective TranslateGemma comparison is justified as a future supervised experiment** for
unfamiliar terms, uncertain relations and potentially missing dialogue. It is not yet justified
as an automatic quality gate, fallback winner or correction mechanism. Current screening misses
substantial NLLB omissions, and these models share several errors. No-flag status, model agreement
or majority voting cannot establish correctness. Correlated strategies from one model provide
no independent votes.

A later pilot should freeze source-only routing signals before evaluating results: recurring
unfamiliar source terms, inconsistent target renderings, unstable entities/pronouns, explicit
negative/temporal relationships and suspicious source/target coverage are possible review
triggers. Signals must carry source spans and uncertainty. A secondary output is another
immutable candidate shown against the same owned English, with adjudication deferred to an
operator or separately validated process. Do not splice, merge or select text automatically.
Measure additional cost, missed errors and false alarms; compare with full secondary execution
on authorized development material before claiming a selective policy is safe.

## Terminology prerequisite

A focused **reference-independent terminology experiment is required before an unattended
series pilot**, though terminology alone cannot resolve omissions, idioms or participant errors.
The bounded runs still mishandle unfamiliar person-like vocabulary, food/domain expressions,
proper names and medical labels. Consistent wrong terminology is also a failure.

Use the [source-only terminology proposal](translation-terminology-proposal.md): construct a
provenance-bound recurring-source-term ledger from English dialogue and permitted source context,
record uncertainty and identity preservation options, and test any enforcement as a separately
versioned condition against the unchanged unconditioned primary. Freeze its extraction/routing
rules before scoring. Do not derive a glossary from Bulgarian references, correction exports,
review notes, this error list or hardcoded development-scene expected translations. Do not promote
an uncertain inferred meaning to a factual glossary entry. Holdout data stays reserved.

This iteration only proposes that experiment. It neither prepares conditioned prompts nor runs
translation or terminology generation. Any future experiment needs its own bounded authorization.

## Subtitle path and decision limits

The next subtitle-design step is a lossless target-content ledger and many-to-many phrase
correspondence with typed source timing evidence, as described in the
[reconstruction proposal](subtitle-reconstruction-proposal.md). Semantic acceptance, timing
acceptance and readability acceptance are distinct gates. None is granted by EOS or group ownership.

The evidence comprises five English development scenes, eleven source groups and one complete
blinded AI review of thirty-three candidates. No independent human/audio adjudication, rater
replication, other-language comparison or holdout result is available. The assessor used anonymous
labels; linguistic style may still disclose a model family. Root unblinded only after judgment
hashes were frozen. Bulgarian references remain unverified, including the explicitly AI-assisted
cohort. Faithful natural alternatives need not imitate either reference. Frozen `ate/hate` and
clipped-ending ambiguities remain unresolved. This evidence supports a practical initial pilot
architecture, not a general model ranking or production-readiness claim.
