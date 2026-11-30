# Phase 5.1 direct reconstruction inspection

This source-based AI inspection covers **all eleven newly timed local cues** in
the final Italian saved-anchor drafts: three English and eight Bulgarian cues.
It assesses the available correspondence and boundary evidence separately from
translation semantics. It does not establish acoustic accuracy or verified
Italian wording. No audio listening, new inference, Bulgarian evaluation
references, frozen phrase judgments or holdout material was used.

The reviewer saw language, source text, generated target text, saved primary
anchors and native source-word estimates. Conditions were visible; this is not
a blinded independent human review. Review findings are evaluation evidence,
not inference inputs, automatic corrections or policy parameter changes.

## Exact inspected artifacts

Directory:
`data/benchmarks/phase51-20261130/italian-ambiguity-20261130T113047-bcd1b2b0cdc1/`.

| Artifact | SHA-256 |
| --- | --- |
| `report.json` | `ff260e8720fbdaab5c108b6ca81d3348067d04ff4eda50735277597a771da70e` |
| `v2.en.anchors.json` | `87c4b6650e29986c86aa01350b6787f41b410e4552950b8eb15d82f877c6a783` |
| `v2.bg.anchors.json` | `11051b3d340a43818c31452a69f19297468fe167a0cbdef2365ded8bd0fefd16` |

The native evidence is the unchanged
`source-timing.json` in the exact fresh Phase 5.0 pilot
`italian-fresh-whisper-20261130T105325-d1c8eceb967e`.
Cue IDs below are exact; their final integer ranges are half-open character
spans within the saved target unit. Times are clip-relative seconds. The
English draft has 542/816 provisionally timed characters (66.42%); Bulgarian
has 711/786 (90.46%). Neither meets the 95% engineering target. Every target
character remains in its timed cue or unresolved-content ledger.

## Newly timed English cues

| Exact cue ID | Owned target text | Native envelope / final display | Correspondence and semantic assessment |
| --- | --- | --- | --- |
| `u000002:local:25-94` | `that I couldn't arrange a better accommodation. The church is small, ` | 29.040–32.500 / unchanged | Corresponds to `di non aver potuto provvedere ad una sistemazione migliore La chiesa è piccola`. The native envelope includes unlinked interior `aver` and `ad`; neither receives invented target timing. The clause and following sentence are represented, without an evident addition in this span. At 19.65 CPS the cue exceeds preferred 17 CPS while remaining below the 20 CPS warning. |
| `u000002:local:111-185` | `it's a pleasure for me to be by your side as your subject. In a few days, ` | 35.264–40.020 / unchanged | Intended correspondence is `È un piacere per me essere accanto ad un suddito come voi Tra pochi giorni il`. **Translation semantics remain wrong:** the English makes the speaker the addressee's subject, whereas the saved source places the speaker beside a subject like the addressee. Boundary evidence is incomplete: source `È` is 34.740–35.240, before the envelope, while `it's` remains in this cue. The envelope includes `il` at 39.960–40.020, which belongs to the following Duke noun phrase; the cue ends after `In a few days,`. This is not exact phrase-to-acoustic alignment. |
| `u000002:local:309-361` | `Your loyalty and stubbornness have saved the crown, ` | 48.980–53.400 / unchanged | The intended relation to `La vostra lealtà e la vostra testardaggine hanno salvato la corona,` is clear. `testardaggine` has no selected primary anchor, but its native estimate 50.520–51.300 is retained inside the enclosing interval, along with unlinked `la vostra`. The 0.940-second gap before `hanno` is an estimate gap, not established silence. Leading source article `La` at 48.880–48.980 is outside this envelope; English folds the possessive construction into `Your`. No invented content is apparent within this cue. |

The first English cue's preceding native words are `Mi dispiace, Sire,`
(27.240–29.000); its following `Ma,` begins at 32.500. The second cue's
following `Duca` begins at 40.020. The third cue's following `Conte` is
53.680–54.160. These neighboring estimates constrain display extensions; they
do not prove speaker turns or silence.

## Newly timed Bulgarian cues

| Exact cue ID | Owned target text | Native envelope / final display | Correspondence and semantic assessment |
| --- | --- | --- | --- |
| `u000001:local:91-124` | `какъв глупак. По-късно, Антонио. ` | 4.760–7.340 / unchanged | Corresponds to `che stupido A più tardi Antonio`. The short remark and farewell remain together. Unlinked `A` is nevertheless inside the native envelope at 5.840–5.940. The preceding `Certo che venite,` ends at 4.720; following `Ti` starts at 9.240. The participant implied by the elliptical `che stupido` is not independently established by the text. |
| `u000001:local:124-154` | `Ще те намеря в чудесна форма. ` | 9.240–11.960 / unchanged | Clearly corresponds to `Ti trovo in splendida forma`, but **the translation changes present assessment to future action**. Saved primary link `Ti`→`Ще` is itself linguistically wrong; an embedding anchor is correspondence evidence, not a validated word translation. All five native source words are retained, and `Sì` starts at 11.960. Improved timing does not repair this semantic error. |
| `u000001:local:215-242` | `бих казал. Той също дойде. ` | 17.940–19.960 / unchanged | Encloses `direi È venuto anche lui`. The two clauses correspond reasonably at this scale. The saved links include an erroneous extra `venuto`→`казал.` relationship as well as the appropriate `venuto`→`дойде.`; the enclosing relation accommodates the clauses without validating either link individually. Unlinked `È` is 18.590–19.240 inside the envelope. Preceding `umore,` ends at 17.940; following `Sapeste` starts at 20.040. |
| `u000002:local:87-157` | `но не се безпокойте, за мен е удоволствие да бъда до поданик като Вас ` | 33.700–38.220 / unchanged | Corresponds to `Ma, non preoccupatevi È un piacere per me essere accanto ad un suddito come voi`. The participant relationship is retained more faithfully here than in the English output. **The target conjunction `но` is outside the anchor envelope's spoken-source coverage:** native `Ma,` is 32.500–32.860, but display begins at 33.700. Thus it appears 1.200 seconds after that estimate starts. Unlinked interior `un`, `accanto` and `un` remain inside the full native record envelope. This cue is provisionally associated, not fully synchronized. |
| `u000002:local:157-240` | `След няколко дни херцог Раниери ще бъде отведен на бесилката за друго предателство ` | 38.450–42.720 / 38.375–42.720 | The full target corresponds to `Tra pochi giorni il Duca Ranieri sarà condotto al patibolo per altro tradimento`. Duke/Ranieri identity and the future construction are retained. Unlinked `il` and `patibolo` lie inside the envelope. **The final semantic head is outside it:** native `tradimento` is 42.720–43.280, while the cue containing `предателство` ends at 42.720, 0.560 seconds before that estimate ends. The 0.075-second pre-extension does not fix this missing end coverage. The source `altro tradimento` is retained as saved; this review does not replace it with an expected legal phrase. At 18.87 CPS the cue exceeds preferred speed. |
| `u000002:local:240-296` | `и ще рецитира последната глава на абсурдното си заговор ` | 43.936–47.380 / unchanged | Intended correspondence is `E reciterà l'ultimo capitolo della sua assurda congiura`. The source conjunction `E` at 43.280–43.920 is excluded even though target `и` is included; the cue begins 0.656 seconds after that estimate starts. `l'ultimo` is represented by two unchanged native pieces. The Bulgarian `абсурдното си заговор` has grammatical agreement problems. `рецитира` is literal but potentially unnatural in this metaphor; no automatic replacement is warranted. |
| `u000002:local:296-342` | `Вашата лоялност и упоритост спасиха короната, ` | 48.880–53.400 / unchanged | Broad correspondence is faithful. As in English, `la vostra testardaggine` is unlinked interior material but included in the native envelope, including the 0.940-second estimate gap before `hanno`. Unlike the English envelope, this one includes leading `La`. The absence of a selected `testardaggine` anchor is not proof of an omission: `упоритост` is present in the target. |
| `u000002:local:389-436` | `но не винаги е лесно да се справим с нашия дълг` | 56.560–59.480 / unchanged | Corresponds to `Ma non è sempre facile essere all'altezza del proprio dovere`. Unlinked native pieces `all` and `'altezza` (58.000–58.660) remain inside the envelope, while the Bulgarian paraphrases the idiom. The target explicitly introduces inclusive first-person plural (`справим`, `нашия`) where the saved Italian is more impersonal; this is a semantic perspective uncertainty, not a correspondence failure. The preceding `vero` ends at 56.560, and the final `dovere` ends at 59.480. |

## Rejected local attempts

The final ledgers also preserve three proposed local cues that remain
unresolved. They are excluded from the eleven newly timed cues above:

- English `u000001:local:225-250`, `I'd say He's come too Do `: the selected
  envelope is only `venuto anche lui` (19.360–19.960). It includes target
  material belonging to both neighboring source clauses. The unresolved status
  is appropriate; the target text remains intact.
- English `u000002:local:185-206`, `Duke Ranieri will be `: a correct intended
  local entity/future correspondence is too short and incomplete as a readable
  cue under the available bounded evidence. No additional duration is invented.
- Bulgarian `u000002:local:365-382`, `Ваше Величество, `: `Sire` has only
  54.980–55.160 of native evidence. This is a legitimate multiword translation
  with insufficient defensible display duration in its current partition, not
  proof of an unsupported addition.

## Interpretation and smallest next experiment

The new drafts improve inspectable correspondence coverage while preserving
unresolved material. They do **not** establish complete source-word coverage of
each translated cue: the final Bulgarian betrayal cue is a concrete
counterexample. Character coverage, readable display, intended correspondence,
translation fidelity and acoustic synchronization must remain separate measures.
Neither source omissions nor target additions can be inferred merely from a
DP gap or a missing primary lexical link.

The smallest next timing experiment is a **saved-evidence CPU boundary audit**
of the four explicit edge cases (`È`, `Ma,`, `tradimento`, `E`) and their
neighboring owned target spans. It should compare alternative complete-source
envelopes, preserve both alternatives and report display conflicts; it must not
infer target-word times or silently amend the current draft. No model call is
needed to expose these cases.

If that audit cannot resolve ownership, propose one separately approved cached
local alignment experiment over the smallest contiguous source/target passages,
with frozen exact bytes and the existing pinned multilingual alignment model.
Its purpose would be to test independent local phrase correspondence and
boundary coverage, not regenerate or correct the transcript or translation.
Any ASR or translation recovery still requires separate approval and should
target only the remaining passages. The unchanged generated translations
already contain semantic failures that a timing-only experiment cannot repair.
