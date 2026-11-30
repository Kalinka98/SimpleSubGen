"""Lossless, reference-independent subtitle reconstruction candidates.

This pure CPU baseline proposes correspondence; it does not establish bilingual
equivalence, select a translation, manufacture word times or publish subtitles.
The caller must bind the supplied documents to immutable run artifacts first.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
import unicodedata
from collections import defaultdict

VERSION = "subtitle-reconstruction-v1"
MULTILINGUAL_VERSION = "subtitle-reconstruction-multilingual-v2"
_NUMBER = re.compile(r"(?<!\w)\d+(?:[.,:/-]\d+)*(?!\w)")
_WORD = re.compile(r"[^\W\d_]+(?:[-'’][^\W\d_]+)*", re.UNICODE)
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.$", re.I)
_BOUNDARY = re.compile(r"[.!?…]+[\"'’”»\)\]]*(?=\s|$)|[,;:](?=\s)|[—–](?=\s)")
_SUPPORTED_TIMING = {
    "native_word", "adjusted_segment", "subtitle_cue", "chunk_window",
    "future_forced_alignment",
}
_TIMING_NOTES = {
    "native_word": "Native estimated source-word timing; no independent acoustic verification",
    "adjusted_segment": "Whisper reading-duration-adjusted segment; not word timing",
    "subtitle_cue": "Source subtitle display bounds; not acoustic word or pause evidence",
    "chunk_window": "Known audio chunk window only; no within-chunk word alignment",
    "future_forced_alignment": "Supplied forced-alignment estimate; not native recognition timing",
}


def _digest(value: object) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, allow_nan=False,
    ).encode()).hexdigest()


def _number(value: object) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value)
    )


def _span(value: object, length: int) -> list[int]:
    if (
        not isinstance(value, list) or len(value) != 2
        or any(isinstance(n, bool) or not isinstance(n, int) for n in value)
        or not 0 <= value[0] < value[1] <= length
    ):
        raise ValueError("Reconstruction requires nonempty exact character spans")
    return list(value)


def _content_span(text: str, span: list[int]) -> list[int]:
    start, end = span
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return [start, end]


def segment_target_phrases(
    text: str, *, split_clauses: bool = True, language: str | None = None,
) -> list[dict]:
    """Partition exact text, retaining whitespace with the preceding phrase.

    Boundaries are punctuation hypotheses, not syntax, speaker or pause claims.
    Numbers, common English abbreviations and initials do not authorize a split.
    """
    if not isinstance(text, str):
        raise TypeError("Phrase segmentation requires an unchanged string")
    if language is not None:
        from .multilingual_contract import normalize_language

        language = normalize_language(language)
    boundaries = {}
    for match in _BOUNDARY.finditer(text):
        punctuation = match.group()
        terminal = punctuation[0] in ".!?…"
        if not terminal and not split_clauses:
            continue
        prefix = text[:match.end()].rstrip("\"'’”»)]")
        if terminal and punctuation[0] == ".":
            if language is None:
                abbreviation = _ABBREVIATION.search(prefix) or re.search(r"\b[A-Z]\.$", prefix)
            else:
                from .multilingual_contract import is_abbreviation

                abbreviation = is_abbreviation(prefix, language)
            if abbreviation:
                continue
        position = match.end()
        while position < len(text) and text[position].isspace():
            position += 1
        if position < len(text):
            boundaries[position] = "sentence_punctuation" if terminal else "clause_punctuation"
    result, cursor = [], 0
    for end in [*sorted(boundaries), len(text)]:
        if end <= cursor:
            continue
        result.append({
            "char_span": [cursor, end], "text": text[cursor:end],
            "content_char_span": _content_span(text, [cursor, end]),
            "boundary_reason": boundaries.get(end, "end_of_owned_text"),
        })
        cursor = end
    return result


def _anchors(phrases: list[dict], full_text: str) -> list[dict]:
    result = []
    sentence_starts = {0}
    sentence_starts.update(match.end() for match in re.finditer(r"[.!?…]\s+", full_text))
    for phrase in phrases:
        start = phrase["char_span"][0]
        for match in _NUMBER.finditer(phrase["text"]):
            token = match.group()
            result.append({
                "kind": "exact_number", "key": unicodedata.normalize("NFC", token),
                "text": token, "phrase_id": phrase["phrase_id"],
                "char_span": [start + match.start(), start + match.end()],
                "limitations": ["Matching written digits do not establish semantic equivalence"],
            })
        for match in _WORD.finditer(phrase["text"]):
            token, absolute = match.group(), start + match.start()
            if len(token) < 2 or not token[0].isupper():
                continue
            # A capital at an ordinary sentence start is insufficient name evidence.
            # No transliteration, named-entity model or reference dictionary is used.
            if absolute in sentence_starts and not token.isupper():
                continue
            result.append({
                "kind": "exact_proper_name_like", "key": unicodedata.normalize("NFC", token).casefold(),
                "text": token, "phrase_id": phrase["phrase_id"],
                "char_span": [absolute, absolute + len(token)],
                "limitations": [
                    "Capitalization is name-like evidence only; entity identity is unverified",
                    "Cross-script names and spelling variants are not guessed",
                ],
            })
    return sorted(result, key=lambda a: (a["char_span"], a["kind"], a["key"]))


def _structure(phrase: dict) -> dict:
    return {
        "terminal_marks": re.findall(r"[.!?…]+", phrase["text"]),
        "clause_marks": re.findall(r"[,;:]", phrase["text"]),
        "line_breaks": phrase["text"].count("\n"),
        "explicit_dialogue_dash": bool(re.match(r"\s*[-—–]\s+", phrase["text"])),
        "interpretation": "Punctuation/display structure only; no inferred speaker or acoustic pause",
    }


def _relationship(source_ids: list[str], target_ids: list[str]) -> str:
    if not source_ids:
        return "target_unmatched"
    if not target_ids:
        return "source_unmatched"
    return (
        "one_to_one" if len(source_ids) == len(target_ids) == 1
        else "one_to_many" if len(source_ids) == 1
        else "many_to_one" if len(target_ids) == 1
        else "many_to_many"
    )


def _correspond(source: list[dict], target: list[dict], source_text: str, target_text: str) -> dict:
    source_anchors, target_anchors = _anchors(source, source_text), _anchors(target, target_text)
    by_source, by_target = defaultdict(list), defaultdict(list)
    for anchor in source_anchors:
        by_source[(anchor["kind"], anchor["key"])].append(anchor)
    for anchor in target_anchors:
        by_target[(anchor["kind"], anchor["key"])].append(anchor)
    edges, ambiguous, unmatched = [], [], []
    for key in sorted(set(by_source) | set(by_target)):
        left, right = by_source[key], by_target[key]
        evidence = {
            "anchor_kind": key[0], "anchor_key": key[1],
            "source_occurrences": copy.deepcopy(left), "target_occurrences": copy.deepcopy(right),
        }
        if len(left) == len(right) == 1:
            edges.append({
                "source_phrase_id": left[0]["phrase_id"],
                "target_phrase_id": right[0]["phrase_id"],
                "source_char_span": left[0]["char_span"], "target_char_span": right[0]["char_span"],
                "evidence": evidence, "crossing": False,
            })
        elif left and right:
            ambiguous.append({**evidence, "reason": "Repeated anchor occurrences are not paired by count"})
        else:
            unmatched.append({**evidence, "reason": "No matching written anchor in the other hypothesis"})
    for index, edge in enumerate(edges):
        for other in edges[index + 1:]:
            if (
                (edge["source_char_span"][0] - other["source_char_span"][0])
                * (edge["target_char_span"][0] - other["target_char_span"][0]) < 0
            ):
                edge["crossing"] = other["crossing"] = True

    # Connected components retain genuine one-to-many/many-to-many anchor graphs.
    # They are evidence graphs, never automatic translation correctness decisions.
    components = []
    remaining = list(range(len(edges)))
    while remaining:
        selected, source_ids, target_ids = [], set(), set()
        frontier = [remaining.pop(0)]
        while frontier:
            position = frontier.pop(0)
            edge = edges[position]
            selected.append(position)
            source_ids.add(edge["source_phrase_id"])
            target_ids.add(edge["target_phrase_id"])
            connected = [
                i for i in remaining
                if edges[i]["source_phrase_id"] in source_ids or edges[i]["target_phrase_id"] in target_ids
            ]
            for i in connected:
                remaining.remove(i)
            frontier.extend(connected)
        source_order = [p["phrase_id"] for p in source if p["phrase_id"] in source_ids]
        target_order = [p["phrase_id"] for p in target if p["phrase_id"] in target_ids]
        crossing = any(edges[i]["crossing"] for i in selected)
        components.append({
            "source_phrase_ids": source_order, "target_phrase_ids": target_order,
            "relationship": _relationship(source_order, target_order),
            "status": "crossing" if crossing else "anchored_candidate",
            "evidence": [copy.deepcopy(edges[i]) for i in sorted(selected)],
            "uncertainty": [
                "Lexical anchors propose correspondence, not recognition or translation correctness",
                *(["Source and target anchor order crosses; no automatic timing split"] if crossing else []),
            ],
        })
    covered_source = {i for c in components for i in c["source_phrase_ids"]}
    covered_target = {i for c in components for i in c["target_phrase_ids"]}
    for evidence in ambiguous:
        left = [p["phrase_id"] for p in source if any(a["phrase_id"] == p["phrase_id"] for a in evidence["source_occurrences"])]
        right = [p["phrase_id"] for p in target if any(a["phrase_id"] == p["phrase_id"] for a in evidence["target_occurrences"])]
        components.append({
            "source_phrase_ids": left, "target_phrase_ids": right,
            "relationship": _relationship(left, right), "status": "ambiguous",
            "evidence": [evidence], "uncertainty": [evidence["reason"]],
        })
        covered_source.update(left)
        covered_target.update(right)
    unlinked_source = [p["phrase_id"] for p in source if p["phrase_id"] not in covered_source]
    unlinked_target = [p["phrase_id"] for p in target if p["phrase_id"] not in covered_target]
    if unlinked_source or unlinked_target:
        relation = _relationship(unlinked_source, unlinked_target)
        components.append({
            "source_phrase_ids": unlinked_source, "target_phrase_ids": unlinked_target,
            "relationship": relation,
            "status": relation if relation.endswith("unmatched") else "unresolved",
            "evidence": [],
            "uncertainty": [
                "All listed phrases are an inspectable unresolved region, not paired phrases",
                "Punctuation and equal phrase counts do not establish semantic correspondence",
            ],
        })
    for index, component in enumerate(components):
        component["correspondence_id"] = f"c{index + 1:06d}"
    return {
        "correspondences": components,
        "anchor_evidence": {"source": source_anchors, "target": target_anchors, "unmatched": unmatched},
        "structural_evidence": {
            "source_phrase_count": len(source), "target_phrase_count": len(target),
            "matching_counts_establish_correspondence": False,
            "source": [{"phrase_id": p["phrase_id"], **_structure(p)} for p in source],
            "target": [{"phrase_id": p["phrase_id"], **_structure(p)} for p in target],
        },
    }


def _original_record(source: dict, pointer: object) -> object:
    """Resolve only an in-memory JSON pointer; never dereference an artifact path."""
    if not isinstance(pointer, str) or not pointer.startswith("/"):
        return None
    value = source
    try:
        for part in pointer[1:].split("/"):
            part = part.replace("~1", "/").replace("~0", "~")
            value = value[int(part)] if isinstance(value, list) else value[part]
    except (KeyError, IndexError, TypeError, ValueError):
        return None
    return copy.deepcopy(value)


def _source_provenance(record: dict, source_document: dict, original: object, audio_identity: dict | None) -> dict:
    """Validate saved times against their typed in-memory original evidence."""
    timing = record.get("timing") or {}
    kind = timing.get("kind", "unavailable")
    reasons, provenance = [], None
    original_text = original.get("text") if isinstance(original, dict) else None
    original_timing = original.get("timing") or {} if isinstance(original, dict) else {}
    expected_start = expected_end = None
    pointer = record.get("json_pointer")
    if kind == "chunk_window":
        chunk = original
        if isinstance(pointer, str) and pointer.endswith("/result/text"):
            chunk = _original_record(source_document, pointer[:-len("/result/text")])
        if isinstance(chunk, dict):
            original_text = chunk.get("text", (chunk.get("result") or {}).get("text"))
            offset, duration = chunk.get("offset_seconds"), chunk.get("duration_seconds")
            if _number(offset) and _number(duration) and duration > 0:
                expected_start, expected_end = offset, offset + duration
                provenance = {"kind": "original_chunk_offset_and_duration", "chunk": copy.deepcopy(chunk)}
        if provenance is None:
            reasons.append("Chunk window lacks original finite offset/duration derivation")
    elif isinstance(original, dict):
        if original_timing:
            if original_timing.get("kind") != kind:
                reasons.append("Saved timing kind differs from explicitly typed original evidence")
            expected_start = original_timing.get("start_seconds")
            expected_end = original_timing.get("end_seconds")
        else:
            expected_start, expected_end = original.get("start"), original.get("end")
        if kind == "future_forced_alignment":
            declared = original.get("alignment_provenance", original_timing.get("provenance"))
            if (
                not isinstance(declared, dict) or not isinstance(declared.get("method"), str)
                or not declared["method"]
                or not re.fullmatch(r"[0-9a-f]{64}", str(declared.get("audio_sha256", "")))
                or original_timing.get("kind") != "future_forced_alignment"
            ):
                reasons.append("Forced-alignment estimates require explicit typed method/audio provenance")
            elif audio_identity and audio_identity.get("audio_sha256") != declared["audio_sha256"]:
                reasons.append("Forced-alignment audio identity differs from supplied audio lineage")
            else:
                provenance = copy.deepcopy(declared)
        else:
            provenance = {"kind": "original_record_bounds", "json_pointer": pointer}
    else:
        reasons.append("Original source record JSON pointer is missing or unresolved")
    if not isinstance(original_text, str):
        reasons.append("Original source text is unavailable at the supplied JSON pointer")
    else:
        recognition_span = record.get("recognition_char_span")
        if recognition_span is None:
            if original_text != record["text"]:
                reasons.append("Original source text differs and no exact original character span is supplied")
        else:
            try:
                recognition_span = _span(recognition_span, len(original_text))
            except ValueError:
                reasons.append("Original recognition character span is invalid")
            else:
                if original_text[slice(*recognition_span)] != record["text"]:
                    reasons.append("Original recognition character span differs from saved source text")
    if not (
        _number(expected_start) and _number(expected_end)
        and expected_start == timing.get("start_seconds") and expected_end == timing.get("end_seconds")
    ):
        reasons.append("Saved timing bounds do not match original typed temporal evidence")
    return {
        "valid": not reasons, "reasons": list(dict.fromkeys(reasons)),
        "original_text": original_text, "evidence": provenance,
        "expected_original_bounds": {"start_seconds": expected_start, "end_seconds": expected_end},
    }


def _source_records(unit: dict, canonical: str, source_document: dict, audio_identity: dict | None) -> list[dict]:
    result = []
    for index, record in enumerate(unit.get("source_spans") or []):
        span = _span(record.get("canonical_char_span"), len(canonical))
        if record.get("text") != canonical[slice(*span)]:
            raise ValueError("Source evidence character span differs from unchanged English text")
        if span[0] < unit["owned_char_span"][0] or span[1] > unit["owned_char_span"][1]:
            raise ValueError("Source evidence lies outside exact frozen source ownership")
        timing = copy.deepcopy(record.get("timing") or {})
        kind = timing.get("kind", "unavailable")
        start, end = timing.get("start_seconds"), timing.get("end_seconds")
        duration = (audio_identity or {}).get("clip_duration_seconds")
        bounds_reasons = []
        if not (_number(start) and _number(end) and 0 <= start < end):
            bounds_reasons.append("Source bounds must be finite, nonnegative and strictly increasing")
        elif duration is not None and end > duration:
            bounds_reasons.append("Source bounds extend beyond the supplied clip duration; not trimmed")
        valid = not bounds_reasons
        original = _original_record(source_document, record.get("json_pointer"))
        provenance = _source_provenance(record, source_document, original, audio_identity)
        original_text = provenance["original_text"]
        record_span = record.get("recognition_char_span")
        clipped = (
            isinstance(original_text, str) and isinstance(record_span, list)
            and record_span != [0, len(original_text)]
        )
        result.append({
            "record_id": f"{unit['unit_id']}:r{index + 1:06d}",
            "recognition_id": record.get("recognition_id"),
            "canonical_char_span": span, "text": record["text"],
            "timing": timing, "timing_kind": kind,
            "supported_timing_kind": kind in _SUPPORTED_TIMING,
            "valid_temporal_bounds": valid,
            "temporal_bounds_validation": {"valid": valid, "reasons": bounds_reasons, "clip_duration_seconds": duration},
            "source_provenance_validation": provenance,
            "navigation_eligible": valid and provenance["valid"] and kind in _SUPPORTED_TIMING,
            "clipped_source_record": clipped,
            "original_record": original,
            "saved_source_span": copy.deepcopy(record),
            "source_chunk_indices": copy.deepcopy(record.get("source_chunk_indices")),
            "ownership_decision": copy.deepcopy(record.get("ownership_decision")),
            "uncertainty": [
                _TIMING_NOTES.get(kind, "Unclassified or unavailable source timing"),
                *bounds_reasons, *provenance["reasons"],
            ],
        })
    return result


def _seek(records: list[dict]) -> dict:
    valid = [record for record in records if record["navigation_eligible"]]
    return {
        "start_seconds": min((r["timing"]["start_seconds"] for r in valid), default=None),
        "end_seconds": max((r["timing"]["end_seconds"] for r in valid), default=None),
        "record_ids": [r["record_id"] for r in valid],
        "status": "available" if len(valid) == len(records) and valid else "partial" if valid else "unavailable",
        "excluded_record_ids": [r["record_id"] for r in records if not r["navigation_eligible"]],
        "uncertainty": list(dict.fromkeys(
            reason for r in records if not r["navigation_eligible"]
            for reason in [*r["temporal_bounds_validation"]["reasons"], *r["source_provenance_validation"]["reasons"]]
        )) or ([] if valid else ["No provenance-consistent, nonnegative, in-clip source interval is available"]),
        "purpose": "Navigation only; this envelope is not a target cue or word alignment",
    }


def _timing_for(phrase: dict, unit: dict) -> dict:
    relations = [r for r in unit["correspondences"] if phrase["phrase_id"] in r["target_phrase_ids"]]
    eligible = [r for r in relations if r["status"] == "anchored_candidate"]
    uncertainty = []
    if len(eligible) != 1 or len(relations) != 1:
        uncertainty.append("No unique, noncrossing anchor correspondence")
    relation = eligible[0] if len(eligible) == 1 else None
    source_ids = relation["source_phrase_ids"] if relation else [
        p for r in relations for p in r["source_phrase_ids"]
    ]
    source_phrases = [p for p in unit["source_phrases"] if p["phrase_id"] in source_ids]
    spans = [p["canonical_char_span"] for p in source_phrases]
    records = [
        r for r in unit["source_records"]
        if any(r["canonical_char_span"][0] < b and r["canonical_char_span"][1] > a for a, b in spans)
    ]
    if relation and len(relation["target_phrase_ids"]) != 1:
        uncertainty.append("Several target phrases share source anchors; no target timing split is known")
    if not records:
        uncertainty.append("No source temporal records for the proposed correspondence")
    if any(not r["supported_timing_kind"] or not r["valid_temporal_bounds"] for r in records):
        uncertainty.append("Source timing is unavailable, invalid or unclassified")
    if any(not r["source_provenance_validation"]["valid"] for r in records):
        uncertainty.append("Source record text/timing provenance is missing or inconsistent")
    if any(r["timing_kind"] == "chunk_window" for r in records):
        uncertainty.append("Chunk windows support seeking only, not within-chunk cue timing")
    if any(r["clipped_source_record"] for r in records):
        uncertainty.append("Boundary-crossing source record retains unsplit temporal bounds")
    if spans:
        lower, upper = min(a for a, _ in spans), max(b for _, b in spans)
        # Selecting disjoint source phrases does not authorize timing intervening content.
        all_between = [p for p in unit["source_phrases"] if p["canonical_char_span"][0] < upper and p["canonical_char_span"][1] > lower]
        if any(p["phrase_id"] not in source_ids for p in all_between):
            uncertainty.append("Selected source phrases are noncontiguous")
        for record in records:
            a, b = record["canonical_char_span"]
            if unit["source_canonical_text"][a:min(b, lower)].strip() or unit["source_canonical_text"][max(a, upper):b].strip():
                uncertainty.append("A coarse source record extends beyond the linked phrase scope")
                break
        for match in re.finditer(r"\w", unit["source_canonical_text"][lower:upper], re.UNICODE):
            position = lower + match.start()
            if not any(a <= position < b for a, b in (r["canonical_char_span"] for r in records)):
                uncertainty.append("Source temporal records do not cover all linked lexical content")
                break
    ordered = sorted(records, key=lambda r: (r["canonical_char_span"], r["record_id"]))
    for left, right in zip(ordered, ordered[1:]):
        if left["valid_temporal_bounds"] and right["valid_temporal_bounds"]:
            if right["timing"]["start_seconds"] < left["timing"]["start_seconds"]:
                uncertainty.append("Source intervals are nonmonotonic")
            if right["timing"]["start_seconds"] < left["timing"]["end_seconds"]:
                uncertainty.append("Source intervals overlap; no safe chronological split is established")
    # Another phrase component may use the same subtitle/segment interval. Keep
    # those candidates unresolved rather than cloning the interval onto both.
    for other in unit["correspondences"]:
        if other is relation or not other["target_phrase_ids"]:
            continue
        other_spans = [p["canonical_char_span"] for p in unit["source_phrases"] if p["phrase_id"] in other["source_phrase_ids"]]
        if any(
            r["canonical_char_span"][0] < b and r["canonical_char_span"][1] > a
            for r in records for a, b in other_spans
        ):
            uncertainty.append("Source temporal evidence is shared with another target correspondence")
            break
    seek = _seek(records) if records else copy.deepcopy(unit["audio_seek_window"])
    uncertainty = list(dict.fromkeys(uncertainty))
    available = not uncertainty and bool(records)
    return {
        "status": "draft_source_anchor" if available else "unresolved",
        "start_seconds": seek["start_seconds"] if available else None,
        "end_seconds": seek["end_seconds"] if available else None,
        "target_word_timestamps": None,
        "source_record_ids": [r["record_id"] for r in records],
        "source_phrase_ids": source_ids,
        "evidence_kinds": sorted({r["timing_kind"] for r in records}),
        "audio_seek_window": seek,
        "uncertainty": uncertainty or [
            "Draft interval uses existing source anchors; bilingual correspondence and timing require review",
            *list(dict.fromkeys(note for r in records for note in r["uncertainty"])),
        ],
        "publication_eligible": False,
    }


def _invalidate_unsafe_intervals(units: list[dict]) -> None:
    """Retain evidence but withdraw conflicting candidates without retiming.

    Check across unit boundaries as well as within a unit. Linear prefix/suffix
    scans mark every nonmonotonic participant; a sorted sweep marks all overlap
    participants without comparing every pair of draft intervals.
    """
    candidates = [
        cue for unit in units for cue in unit["draft_cues"]
        if cue["timing"]["status"] == "draft_source_anchor"
    ]
    reasons = defaultdict(list)
    starts = [cue["timing"]["start_seconds"] for cue in candidates]
    suffix_minimum = [math.inf] * len(starts)
    minimum = math.inf
    for index in range(len(starts) - 1, -1, -1):
        suffix_minimum[index] = minimum
        minimum = min(minimum, starts[index])
    maximum = -math.inf
    for index, start in enumerate(starts):
        if start < maximum or start > suffix_minimum[index]:
            reasons[index].append("Draft source anchors are nonmonotonic in preserved target reading order")
        maximum = max(maximum, start)
    maximum_end, maximum_index = -math.inf, None
    for index in sorted(range(len(candidates)), key=lambda i: (starts[i], i)):
        end = candidates[index]["timing"]["end_seconds"]
        if starts[index] < maximum_end:
            reason = "Draft source-anchor intervals overlap another target cue; no winner or retiming is chosen"
            reasons[index].append(reason)
            reasons[maximum_index].append(reason)
        if end > maximum_end:
            maximum_end, maximum_index = end, index
    for index, messages in reasons.items():
        timing = candidates[index]["timing"]
        timing["proposed_source_anchor_bounds"] = {
            "start_seconds": timing["start_seconds"], "end_seconds": timing["end_seconds"],
            "status": "withdrawn_conflicting_candidate",
        }
        timing.update(status="unresolved", start_seconds=None, end_seconds=None)
        timing["uncertainty"].extend(dict.fromkeys(messages))


def reconstruct_translation(
    document: dict, frozen_units_document: dict, source_document: dict, *,
    translation_identity: dict, configuration: dict | None = None,
    audio_identity: dict | None = None,
    contract_version: str | None = None,
) -> dict:
    """Reconstruct inspectable candidates from explicitly supplied artifacts only.

    ``translation_identity`` is the caller's verified file identity. This function
    cannot validate on-disk bytes and deliberately performs no filesystem I/O.
    Every target phrase owns a disjoint exact substring of one generated unit.
    """
    from .multilingual_contract import CONTRACT_VERSION, validate_route, validate_source

    if contract_version not in {None, CONTRACT_VERSION}:
        raise ValueError("Unknown explicit subtitle reconstruction contract version")
    multilingual = contract_version == CONTRACT_VERSION
    source_language, target_language = "en", document.get("language")
    if multilingual:
        source_language = validate_source(source_document)
        source_language, target_language = validate_route(source_language, document.get("language"))
        if (document.get("contract_version") != CONTRACT_VERSION
                or document.get("schema_version") != 1
                or frozen_units_document.get("schema_version") != 1
                or frozen_units_document.get("contract_version") != CONTRACT_VERSION
                or document.get("source_language") != source_language
                or frozen_units_document.get("language") != source_language
                or frozen_units_document.get("audio_lineage") != source_document["audio_lineage"]
                or frozen_units_document.get("source_sha256") != source_document["source_identity"]["sha256"]):
            raise ValueError("Multilingual reconstruction needs matching source identity, language and audio lineage")
        if not re.fullmatch(r"[0-9a-f]{64}", str(frozen_units_document.get("transcript_sha256", ""))):
            raise ValueError("Multilingual reconstruction requires the exact prepared ASR transcript hash")
        lineage = source_document["audio_lineage"]
        if (not isinstance(audio_identity, dict)
                or audio_identity.get("audio_sha256", audio_identity.get("sha256")) != lineage["audio_sha256"]
                or audio_identity.get("clip_duration_seconds") != lineage["clip_duration_seconds"]):
            raise ValueError("Multilingual reconstruction requires the exact audio identity and clip bounds")
        for key in ("media_sha256", "audio_stream_index", "source_offset_seconds"):
            if key in audio_identity and audio_identity[key] != lineage[key]:
                raise ValueError("Multilingual reconstruction audio lineage differs from source media")
    elif any(value.get("contract_version") is not None
             for value in (document, frozen_units_document, source_document)):
        raise ValueError("Multilingual artifacts require the explicit reconstruction contract")
    config = {"split_clauses": True, **(configuration or {})}
    if audio_identity is not None and not isinstance(audio_identity, dict):
        raise ValueError("Audio lineage must be an explicit identity object or null")
    if audio_identity is not None and "clip_duration_seconds" in audio_identity:
        duration = audio_identity["clip_duration_seconds"]
        if not _number(duration) or duration <= 0:
            raise ValueError("Supplied clip duration must be finite and positive")
    if set(config) != {"split_clauses"} or not isinstance(config["split_clauses"], bool):
        raise ValueError("Only the explicit boolean split_clauses configuration is supported")
    if (
        document.get("kind") != "translation" or (not multilingual and document.get("source_language") not in {"en", "eng"})
        or frozen_units_document.get("kind") != "frozen_translation_units"
        or (not multilingual and frozen_units_document.get("language") not in {"en", "eng"})
        or (not multilingual and source_document.get("language") not in {"en", "eng"})
    ):
        raise ValueError("Reconstruction requires saved translation and explicit English-only source units")
    if not isinstance(translation_identity, dict) or not re.fullmatch(r"[0-9a-f]{64}", str(translation_identity.get("sha256", ""))):
        raise ValueError("Translation artifact needs an exact caller-verified SHA256 identity")
    canonical = frozen_units_document.get("canonical_text")
    if not isinstance(canonical, str) or canonical != source_document.get("canonical_text", source_document.get("text")):
        raise ValueError("Frozen source text differs from the exact supplied English document")
    source_hash = frozen_units_document.get("transcript_sha256")
    if document.get("source_transcript_sha256") != source_hash:
        raise ValueError("Translation identifies a different frozen English transcript")
    frozen_units, translated_units = frozen_units_document.get("units"), document.get("units")
    if not isinstance(frozen_units, list) or not isinstance(translated_units, list):
        raise ValueError("Saved units must be explicit ordered lists")
    expected_ids = [u.get("unit_id") for u in frozen_units]
    if any(not isinstance(i, str) or not i for i in expected_ids) or len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Frozen source unit identities must be unique")
    if [u.get("unit_id") for u in translated_units] != expected_ids:
        raise ValueError("Translation must retain exactly one output per frozen source unit in order")
    result_units, source_cursor, total_characters = [], 0, 0
    for frozen, translated in zip(frozen_units, translated_units):
        span = _span(frozen.get("owned_char_span"), len(canonical))
        if span[0] != source_cursor or frozen.get("text") != canonical[slice(*span)]:
            raise ValueError("Frozen units must partition unchanged English content in order")
        source_cursor = span[1]
        if translated.get("source_text", frozen["text"]) != frozen["text"]:
            raise ValueError("Translation source text differs from its exact owned source")
        ownership = translated.get("source_ownership")
        if ownership is not None and (
            ownership.get("owned_char_span") != span
            or ownership.get("source_spans", []) != frozen.get("source_spans", [])
        ):
            raise ValueError("Translation source ownership differs from frozen evidence")
        target = translated.get("text")
        if not isinstance(target, str) or not target.strip() or translated.get("error"):
            raise ValueError("Reconstruction requires nonempty successful saved target outputs")
        source_phrases = segment_target_phrases(
            frozen["text"], **config, **({"language": source_language} if multilingual else {}),
        )
        target_phrases = segment_target_phrases(
            target, **config, **({"language": target_language} if multilingual else {}),
        )
        for side, phrases in (("s", source_phrases), ("t", target_phrases)):
            for index, phrase in enumerate(phrases):
                phrase["phrase_id"] = f"{frozen['unit_id']}:{side}{index + 1:06d}"
                if side == "s":
                    phrase["canonical_char_span"] = [p + span[0] for p in phrase["char_span"]]
                else:
                    phrase["translation_char_span"] = list(phrase["char_span"])
                    phrase["translation_json_pointer"] = f"/units/{len(result_units)}/text"
        unit = {
            "unit_id": frozen["unit_id"], "owned_source_char_span": span,
            "source_text": frozen["text"], "target_text": target,
            "raw_output": copy.deepcopy(translated.get("raw_output")),
            "original_translation_unit": copy.deepcopy(translated),
            "original_frozen_unit": copy.deepcopy(frozen),
            "source_records": _source_records(frozen, canonical, source_document, audio_identity),
            "source_phrases": source_phrases, "target_phrases": target_phrases,
            "target_text_sha256": hashlib.sha256(target.encode()).hexdigest(),
            **_correspond(source_phrases, target_phrases, frozen["text"], target),
        }
        unit["audio_seek_window"] = _seek(unit["source_records"])
        # Temporary in-memory canonical input is removed from the public unit;
        # the original document is retained once in the top-level ledger.
        unit["source_canonical_text"] = canonical
        unit["draft_cues"] = [
            {
                "cue_id": f"{frozen['unit_id']}:draft{index + 1:06d}",
                "target_phrase_ids": [phrase["phrase_id"]],
                "translation_char_span": list(phrase["translation_char_span"]),
                "text": phrase["text"], "display": None,
                "correspondence_ids": [r["correspondence_id"] for r in unit["correspondences"] if phrase["phrase_id"] in r["target_phrase_ids"]],
                "timing": _timing_for(phrase, unit),
                "status": "experimental_draft_requires_review",
            }
            for index, phrase in enumerate(target_phrases)
        ]
        del unit["source_canonical_text"]
        recovered = "".join(p["text"] for p in target_phrases)
        cursor = 0
        for phrase in target_phrases:
            a, b = phrase["translation_char_span"]
            if a != cursor or phrase["text"] != target[a:b]:
                raise AssertionError("Target partition violated exact character ownership")
            cursor = b
        unit["content_coverage"] = {
            "target_characters": len(target), "accounted_characters": cursor,
            "exactly_once_in_original_order": recovered == target and cursor == len(target),
            "recovered_text_sha256": hashlib.sha256(recovered.encode()).hexdigest(),
            "missing_characters": 0, "duplicated_characters": 0,
        }
        total_characters += len(target)
        result_units.append(unit)
    if source_cursor != len(canonical):
        raise ValueError("Frozen source units leave English text uncovered")
    _invalidate_unsafe_intervals(result_units)
    result = {
        "schema_version": 1, "kind": "subtitle_reconstruction",
        "reconstruction_version": MULTILINGUAL_VERSION if multilingual else VERSION, "configuration": config,
        **({"contract_version": CONTRACT_VERSION} if multilingual else {}),
        "translation_identity": copy.deepcopy(translation_identity),
        "audio_identity": copy.deepcopy(audio_identity),
        "translation_document": copy.deepcopy(document),
        "frozen_units_document": copy.deepcopy(frozen_units_document),
        "source_document": copy.deepcopy(source_document),
        "language": target_language, "source_language": source_language,
        "units": result_units,
        "content_coverage": {
            "owned_source_characters": source_cursor,
            "generated_target_characters": total_characters,
            "exactly_once_in_original_order": all(u["content_coverage"]["exactly_once_in_original_order"] for u in result_units),
            "scope": "Per exact translation unit; no invented separator between independent target outputs",
        },
        "publication_eligible": False,
        "limitations": [
            "Written anchors and punctuation propose correspondence, not semantic correctness",
            "Anchor-poor regions, transliterated names and repeated anchors remain unresolved",
            "No equal-count sentence pairing, bilingual reference, embedding or model execution",
            "Source timestamps remain at their recorded granularity; no target word times or proportional durations",
            "Seek envelopes are navigation only; draft timing and formatting require independent review",
            "Full generated target content is retained, including any original translation errors",
        ],
    }
    result["reconstruction_id"] = _digest(result)
    return result
