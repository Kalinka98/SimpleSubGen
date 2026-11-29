"""Conservative, audited subtitle text normalization, independent of inference.

This parser recognizes text conventions, not sounds. Unknown annotations stay in
the scoring text. Its version is part of the evaluation contract; extending the
rules requires a new methodology version rather than rewriting historical scores.
"""

from __future__ import annotations

import copy
import html
import re
from collections import Counter

METHODOLOGY = "dialogue-v1"
RULESET_VERSION = 1

# These tags carry formatting only. Unknown tags, including script/ruby/rt,
# remain visible and are flagged rather than interpreted or silently discarded.
_TAG = re.compile(r"<[^<>]*>")
_SIMPLE_TAG = re.compile(r"</?(?:i|b|u|s|strike)\s*>", re.IGNORECASE)
_FONT_TAG = re.compile(
    r"<font(?:\s+(?:color|face|size)\s*=\s*(?:\"[^\"]*\"|'[^']*'|[^\s>]+))*\s*>|</font\s*>",
    re.IGNORECASE,
)
_BREAK_TAG = re.compile(r"<br\s*/?>", re.IGNORECASE)
_ENTITY = re.compile(r"&(?:#[0-9]+|#x[0-9A-Fa-f]+|[A-Za-z][A-Za-z0-9]+);")
_HONORIFIC_NAME = re.compile(
    r"(?:Mr|Mrs|Ms|Miss|Dr|Prof|Sir|Dame)\.?\s+"
    r"[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*(?:\s+[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*){0,2}"
)
_ROLES = frozenset(
    {"MAN", "WOMAN", "BOY", "GIRL", "NARRATOR", "ANNOUNCER", "OFFICER", "DISPATCHER"}
)
# This is an explicit methodology registry, not a guess that every capitalized
# word before a colon names a person. Named identities were inspected as subtitle
# speaker labels. Unknown identities stay literal until a later ruleset revision.
_SPEAKER_LABELS = _ROLES | frozenset({"GERRY", "KARIN", "HELLY"})
_COLON_LABEL = re.compile(
    r"(?m)^(?P<prefix>[ \t]*(?:[-–—][ \t]*)?)"
    r"(?P<label>[A-Z][A-Z .'-]{1,38}:)(?=[ \t\n]|[A-Z])"
)
_SDH_EVENTS = (
    "CLAMORING",
    "GRUNTING",
    "WHINING",
    "GASPING",
    "SCREAMING",
    "LAUGHING",
    "CHUCKLING",
    "SOBBING",
    "CRYING",
    "COUGHING",
    "SIGHING",
    "GROANING",
    "SNORING",
    "BREATHING",
    "PANTING",
    "CHEERING",
    "APPLAUDING",
    "GUNFIRE",
    "EXPLOSION",
    "EXPLOSIONS",
    "THUNDER",
    "RINGING",
    "BARKING",
    "BUZZING",
    "MUSIC",
    "SINGING",
    "SILENCE",
    "INAUDIBLE",
    "INDISTINCT CHATTER",
)
_SDH = re.compile(
    r"(?:(?:ALL|PEOPLE|CROWD|MAN|WOMAN|MEN|WOMEN|CHILDREN|MUFFLED|DISTANT|"
    r"FAINT|LOUD|HIGH-PITCHED|SOFT)\s+){0,2}(?:"
    + "|".join(re.escape(event) for event in _SDH_EVENTS)
    + r")|(?:SIREN|SIRENS)\s+(?:WAILING|BLARING)|"
    r"(?:PHONE|TELEPHONE|DOORBELL)\s+RINGING"
)
_MUSIC_TRACK = re.compile(r".{1,180}[\"“][^\"”]{1,100}[\"”]\s+PLAYING", re.DOTALL)


def _annotation_spans(text: str) -> list[tuple[int, int, str | None]]:
    """Scan complete outer spans, protecting malformed content from inner rules."""
    spans = []
    index = 0
    while index < len(text):
        if text[index] in "])":
            spans.append((index, index + 1, "Unmatched closing delimiter retained"))
            index += 1
            continue
        if text[index] not in "[(":
            index += 1
            continue
        start = index
        stack = [text[index]]
        nested = mismatched = False
        index += 1
        while index < len(text) and stack:
            char = text[index]
            if char in "[(":
                nested = True
                stack.append(char)
            elif char in "])":
                if (stack[-1], char) in (("[", "]"), ("(", ")")):
                    stack.pop()
                else:
                    mismatched = True
            index += 1
        reason = None
        if stack:
            reason = "Unclosed annotation retained through end of text; inner annotations are not interpreted"
        elif nested:
            reason = "Nested annotation retained as a complete ambiguous span"
        elif mismatched:
            reason = "Mismatched delimiters retained as a complete ambiguous span"
        elif index - start > 242:
            reason = "Oversize annotation retained as a complete ambiguous span"
        spans.append((start, index, reason))
    return spans


def _normalize_unit(text: str, metadata: dict) -> dict:
    original = text
    # Every transformed character maps to its original half-open source span.
    mapping = [(index, index + 1) for index in range(len(text))]
    transformations = []
    uncertainties = []
    protected_raw_spans = [(start, end) for start, end, reason in _annotation_spans(text) if reason]

    def evidence(start: int, end: int) -> dict:
        raw_start = mapping[start][0] if start < len(mapping) else len(original)
        raw_end = mapping[end - 1][1] if end > start else raw_start
        return {
            **metadata,
            "raw_span": [raw_start, raw_end],
            "raw_text": original[raw_start:raw_end],
        }

    def flag(start: int, end: int, rule: str, reason: str) -> None:
        uncertainties.append({**evidence(start, end), "rule": rule, "reason": reason})

    def protected(start: int, end: int) -> bool:
        raw_start, raw_end = evidence(start, end)["raw_span"]
        return any(raw_start < right and raw_end > left for left, right in protected_raw_spans)

    def apply(edits: list[tuple[int, int, str, str, str | None]]) -> None:
        nonlocal text, mapping
        for start, end, replacement, rule, uncertainty in sorted(edits, reverse=True):
            item = evidence(start, end)
            transformations.append(
                {
                    **item,
                    "rule": rule,
                    "content": text[start:end],
                    "replacement": replacement,
                    "uncertainty": uncertainty,
                    "step": len(transformations) + 1,
                }
            )
            raw_span = tuple(item["raw_span"])
            mapping[start:end] = [raw_span] * len(replacement)
            text = text[:start] + replacement + text[end:]

    edits = []
    for match in _TAG.finditer(text):
        if protected(*match.span()):
            continue
        token = match.group()
        if _SIMPLE_TAG.fullmatch(token) or _FONT_TAG.fullmatch(token):
            edits.append((*match.span(), "", "formatting.html_tag", None))
        elif _BREAK_TAG.fullmatch(token):
            edits.append((*match.span(), "\n", "formatting.html_break", None))
        else:
            flag(*match.span(), "ambiguous.html_tag", "Unrecognized markup retained literally")
            protected_raw_spans.append(tuple(evidence(*match.span())["raw_span"]))
    apply(edits)

    edits = []
    for match in _ENTITY.finditer(text):
        if protected(*match.span()):
            continue
        token = match.group()
        # html.unescape accepts partial legacy entity names (for example
        # '&notanentity;' becomes '\u00acanentity;'). An exact, terminated entity
        # must be recognized before changing subtitle content.
        if not token.startswith("&#") and token[1:] not in html.entities.html5:
            flag(*match.span(), "ambiguous.html_entity", "Unknown entity retained literally")
            continue
        if token.startswith("&#"):
            number = token[2:-1]
            hexadecimal = number.startswith("x")
            digits = number[1:] if hexadecimal else number
            significant = digits.lstrip("0") or "0"
            codepoint = (
                int(significant, 16 if hexadecimal else 10) if len(significant) <= 8 else 0x110000
            )
            if codepoint == 0 or codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
                flag(*match.span(), "ambiguous.html_entity", "Invalid entity retained literally")
                continue
        decoded = html.unescape(token)
        if decoded != match.group():
            edits.append((*match.span(), decoded, "formatting.html_entity", None))
        else:
            flag(*match.span(), "ambiguous.html_entity", "Unknown entity retained literally")
    apply(edits)

    # Decode entities exactly once. Encoded angle brackets can deliberately mean
    # literal markup, so newly formed tags are retained and flagged, not fed back
    # into the formatting pass. Protect their attributes from annotation rules.
    for match in _TAG.finditer(text):
        if any(
            text[position] in "<>"
            and original[mapping[position][0] : mapping[position][1]] != text[position]
            for position in range(*match.span())
        ):
            flag(
                *match.span(),
                "ambiguous.decoded_markup",
                "Entity-decoded markup retained literally; recursive markup interpretation is intentionally disabled",
            )
            protected_raw_spans.append(tuple(evidence(*match.span())["raw_span"]))

    edits = []
    for start, end, reason in _annotation_spans(text):
        if reason:
            flag(start, end, "ambiguous.annotation_structure", reason)
            protected_raw_spans.append(tuple(evidence(start, end)["raw_span"]))
            continue
        if protected(start, end):
            flag(
                start,
                end,
                "ambiguous.annotation",
                "Annotation-like text inside literal markup retained",
            )
            continue
        content = " ".join(text[start + 1 : end - 1].split())
        prefix = text[text.rfind("\n", 0, start) + 1 : start]
        at_line_start = not prefix.strip(" \t-–—")
        bracketed = text[start] == "["
        if (
            bracketed
            and at_line_start
            and (_HONORIFIC_NAME.fullmatch(content) or content in _SPEAKER_LABELS)
        ):
            edits.append((start, end, "", "annotation.speaker_bracket", None))
        elif _SDH.fullmatch(content.upper()) or _MUSIC_TRACK.fullmatch(content):
            reason = "Annotation convention only; no acoustic speech or silence is inferred"
            edits.append((start, end, " ", "annotation.sdh_description", reason))
            flag(start, end, "annotation.acoustic_uncertainty", reason)
            if any(word in content.upper() for word in ("SING", "MUSIC", "PLAYING")):
                flag(
                    start,
                    end,
                    "annotation.singing_coverage_unknown",
                    "Music description does not identify sung words or verify lyric completeness",
                )
        else:
            flag(
                start,
                end,
                "ambiguous.annotation",
                "Unrecognized bracketed or parenthetical content retained as possible spoken text",
            )
    apply(edits)

    edits = []
    for match in _COLON_LABEL.finditer(text):
        if protected(*match.span("label")):
            continue
        label = match.group("label")[:-1].strip()
        if label not in _SPEAKER_LABELS:
            flag(
                *match.span("label"),
                "ambiguous.speaker_label",
                "Prefix is absent from the bounded speaker-label registry; retained as possible spoken language",
            )
        else:
            edits.append((*match.span("label"), "", "annotation.speaker_colon", None))
    apply(edits)

    edits = []
    for match in re.finditer(r"[♪♫♬]+", text):
        if protected(*match.span()):
            continue
        reason = "Singing marker removed; lyric text retained, acoustic coverage remains unknown"
        edits.append((*match.span(), " ", "annotation.music_marker", reason))
        flag(*match.span(), "annotation.singing_coverage_unknown", reason)
    apply(edits)

    # Line wrapping and spacing are formatting. Case, punctuation, contractions
    # and repeated spoken words remain untouched for subsequent lexical scoring.
    edits = [
        (*match.span(), " ", "formatting.whitespace", None)
        for match in re.finditer(r"\s+", text)
        if match.group() != " " and not protected(*match.span())
    ]
    apply(edits)
    edits = []
    if text.startswith(" "):
        edits.append((0, 1, "", "formatting.edge_whitespace", None))
    if text.endswith(" ") and len(text) > 1:
        edits.append((len(text) - 1, len(text), "", "formatting.edge_whitespace", None))
    apply(edits)
    return {
        **metadata,
        "original_text": original,
        "text": text,
        "transformations": transformations,
        "uncertainties": uncertainties,
    }


def normalize_dialogue(
    text: str,
    *,
    segments: list[dict] | None = None,
    cues: list[dict] | None = None,
    clip_duration_seconds: float | None = None,
) -> dict:
    """Return transformed text and complete audits without mutating inputs.

    Timing is carried as evidence only. Boundary-crossing cues are flagged and
    their entire text is retained. If explicit document text differs from timed
    segments, the complete explicit text wins; segment-only scoring would lose
    potentially legitimate output, including untimed recognition.
    """
    if not isinstance(text, str):
        raise TypeError("Dialogue normalization requires text")
    originals = copy.deepcopy(segments or [])
    originals_cues = copy.deepcopy(cues or [])
    units = originals or originals_cues
    if any(not isinstance(unit, dict) or not isinstance(unit.get("text"), str) for unit in units):
        raise TypeError("Dialogue normalization units need string text")
    audits = []
    transformed = []
    used_cues = set()
    for index, unit in enumerate(units):
        cue = unit
        if originals and originals_cues:
            for cue_index, candidate in enumerate(originals_cues):
                if cue_index not in used_cues and all(
                    candidate.get(key) == unit.get(key) for key in ("start", "end", "text")
                ):
                    cue = candidate
                    used_cues.add(cue_index)
                    break
        metadata = {
            "unit_index": index,
            "cue_id": cue.get("cue_id"),
            "start": cue.get("start"),
            "end": cue.get("end"),
            "source_start_seconds": cue.get("source_start_seconds"),
            "source_end_seconds": cue.get("source_end_seconds"),
            "boundary_clipped": bool(cue.get("boundary_clipped", False)),
        }
        audit = _normalize_unit(unit["text"], metadata)
        crosses = bool(metadata["boundary_clipped"])
        if isinstance(metadata["start"], (int, float)) and metadata["start"] < 0:
            crosses = True
        if (
            clip_duration_seconds is not None
            and isinstance(metadata["end"], (int, float))
            and metadata["end"] > clip_duration_seconds
        ):
            crosses = True
        if crosses:
            audit["uncertainties"].append(
                {
                    **metadata,
                    "raw_span": [0, len(unit["text"])],
                    "raw_text": unit["text"],
                    "rule": "timing.boundary_crossing_cue",
                    "reason": "Entire cue text retained; subtitle timing cannot identify which words are audible in clip",
                }
            )
        audits.append(audit)
        transformed.append({**unit, "text": audit["text"]})

    joined = " ".join(unit["text"] for unit in units)
    matches_units = bool(units) and " ".join(text.split()) == " ".join(joined.split())
    scoring_source = "timed_units" if matches_units else "document_text"
    if matches_units:
        transformed_text = " ".join(unit["text"] for unit in transformed if unit["text"])
    else:
        whole = _normalize_unit(
            text, {"unit_index": None, "cue_id": None, "start": None, "end": None}
        )
        if units:
            whole["uncertainties"].append(
                {
                    "rule": "input.document_segment_text_mismatch",
                    "reason": "Explicit document text differs from timed units; complete document text is authoritative",
                    "raw_span": [0, len(text)],
                    "raw_text": text,
                    "cue_id": None,
                    "start": None,
                    "end": None,
                }
            )
        audits.append(whole)
        transformed_text = whole["text"]

    transformations = [item for audit in audits for item in audit["transformations"]]
    uncertainties = [item for audit in audits for item in audit["uncertainties"]]
    return {
        "methodology": METHODOLOGY,
        "ruleset_version": RULESET_VERSION,
        "policy": {
            "registered_speaker_labels": sorted(_SPEAKER_LABELS),
            "unknown_speaker_labels": "Retained and flagged; uppercase colon syntax alone is insufficient",
            "malformed_annotations": "Complete unbalanced, nested, mismatched or oversize spans retained and flagged",
            "encoded_markup": "Entities decoded once; resulting markup retained literally and flagged without recursive interpretation",
        },
        "text": transformed_text,
        "segments": transformed if originals else [],
        "cues": audits,
        "transformations": transformations,
        "uncertainties": uncertainties,
        "summary": {
            "scoring_text_source": scoring_source,
            "unit_count": len(units),
            "original_whitespace_word_count": len(text.split()),
            "transformed_whitespace_word_count": len(transformed_text.split()),
            "transformation_count": len(transformations),
            "uncertainty_count": len(uncertainties),
            "transformations_by_rule": dict(Counter(item["rule"] for item in transformations)),
            "uncertainties_by_rule": dict(Counter(item["rule"] for item in uncertainties)),
        },
        "limitations": [
            "Text conventions do not prove acoustic speech, silence, or lyric completeness",
            "Unknown annotations and markup are retained and flagged; the rule allowlist is intentionally bounded",
            "Cue text crossing clip boundaries is preserved in full; reference quality is never promoted",
        ],
    }
