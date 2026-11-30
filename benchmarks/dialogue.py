"""Experimental, lossless dialogue grouping independent of inference and evaluation.

Ownership refers to Python character offsets in the unchanged canonical string.
Temporal evidence is retained at its original granularity; grouping creates no
alignment, speaker identity, corrected words or final subtitle cues.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from itertools import pairwise
from pathlib import Path

from benchmarks.artifacts import file_identity, read_json

VERSION = "dialogue-reconstruction-v1"
BOUNDED_VERSION = "bounded-dialogue-v1"
MULTILINGUAL_VERSION = "dialogue-reconstruction-multilingual-v2"
MULTILINGUAL_BOUNDED_VERSION = "bounded-dialogue-multilingual-v2"
STRATEGIES = ("segments", "sentences", "blocks", "context", "bounded")
_ABBREVIATION = re.compile(r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e)\.$", re.IGNORECASE)
_TERMINAL = re.compile(r"[.!?…]+[\"'’”»\)\]]*(?=\s|$)")


def _digest(value: dict) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _number(value) -> bool:
    return not isinstance(value, bool) and isinstance(value, (int, float)) and math.isfinite(value)


def _timing(kind: str, record: dict, offset: float = 0.0) -> dict:
    start, end = record.get("start"), record.get("end")
    available = _number(start) and _number(end) and end >= start
    if not available:
        return {
            "kind": "unavailable",
            "start_seconds": None,
            "end_seconds": None,
            "word_timestamps": None,
            "uncertainty": ["No valid supported temporal evidence; source record preserved"],
        }
    start, end = start + offset, end + offset
    notes = {
        "native_word": "Native timestamp estimate; not independently verified word alignment",
        "native_segment": "Native segment bounds do not locate individual words",
        "adjusted_segment": "Whisper V1 reading-duration-adjusted segment, not native word timing",
        "chunk_window": "Ordered recognition within an audio chunk window; no word timing",
        "subtitle_cue": "Subtitle cue display interval, not acoustic word or pause evidence",
    }
    return {
        "kind": kind,
        "start_seconds": start,
        "end_seconds": end,
        "word_timestamps": [start, end] if kind == "native_word" else None,
        "uncertainty": [notes.get(kind, "Coarse source timing only")],
    }


def _records(document: dict, source_kind: str, canonical: str) -> list[dict]:
    """Keep all recognition views, including unmappable original records."""
    records = []

    def add(record, pointer, kind, *, span=None, cursor=None, baseline=False):
        if not isinstance(record, dict) or not isinstance(record.get("text"), str):
            raise TypeError("Recognition records require unchanged text strings")
        text = record["text"]
        if span is None and text:
            position = canonical.find(text, cursor or 0)
            span = [position, position + len(text)] if position >= 0 else None
        timing = (
            copy.deepcopy(record.get("timing")) if "timing" in record else _timing(kind, record)
        )
        if not isinstance(timing, dict):
            raise TypeError("Recognition timing must be an object")
        result = {
            "recognition_id": f"r{len(records) + 1:06d}",
            "kind": kind,
            "text": text,
            "canonical_char_span": span,
            "mapping_status": "exact_text" if span is not None else "unresolved",
            "json_pointer": pointer,
            "timing": timing,
            "speaker": copy.deepcopy(record.get("speaker_id", record.get("speaker"))),
            "source_chunk_index": record.get("chunk_index"),
            "ownership_decision": copy.deepcopy(record.get("ownership_decision")),
            "baseline_segment": baseline,
            "original_record": copy.deepcopy(record),
        }
        if span is not None and canonical[span[0] : span[1]] != text:
            raise ValueError("Recognition character span must identify exact source text")
        records.append(result)
        return span[1] if span is not None else cursor or 0

    if source_kind == "cross_model_hypothesis":
        cursor = 0
        family = document.get("model_family")
        for index, record in enumerate(
            (document.get("original_document") or {}).get("segments") or []
        ):
            cursor = add(
                record,
                f"/original_document/segments/{index}",
                "adjusted_segment"
                if family == "whisper"
                else "native_segment"
                if family == "parakeet"
                else "unavailable",
                cursor=cursor,
                baseline=True,
            )
        for record in document.get("canonical_units", []):
            add(
                record,
                record.get("json_pointer"),
                (record.get("timing") or {}).get("kind", "unavailable"),
                span=record.get("canonical_char_span"),
                baseline=False,
            )
        # Qwen canonical units may be absent. Exact chunk strings retain coarse
        # windows and all raw records remain available in original_document.
        cursor = 0
        for record in document.get("raw_units", []):
            if record.get("kind") == "chunk_text":
                cursor = add(record, record.get("json_pointer"), "chunk_window", cursor=cursor)
        return records

    cursor = 0
    for index, record in enumerate(document.get("segments") or []):
        kind = (
            "subtitle_cue"
            if source_kind == "reference"
            else "adjusted_segment"
            if document.get("input_provenance") == "asr_v1"
            or (document.get("settings") or {}).get("backend") == "whisper"
            else "native_segment"
            if (document.get("native_evidence") or {}).get("word_timestamps")
            else "unavailable"
        )
        cursor = add(record, f"/segments/{index}", kind, cursor=cursor, baseline=True)
    if source_kind == "reference":
        return records
    cursor = 0
    for index, record in enumerate(
        (document.get("native_evidence") or {}).get("word_timestamps") or []
    ):
        cursor = add(
            record, f"/native_evidence/word_timestamps/{index}", "native_word", cursor=cursor
        )
    cursor = 0
    for index, chunk in enumerate((document.get("raw") or {}).get("chunks") or []):
        result = chunk.get("result") or {}
        if not isinstance(result.get("text"), str):
            continue
        offset, duration = chunk.get("offset_seconds"), chunk.get("duration_seconds")
        record = {
            "text": result["text"],
            "chunk_index": chunk.get("index"),
            "start": offset,
            "end": offset + duration if _number(offset) and _number(duration) else None,
        }
        cursor = add(record, f"/raw/chunks/{index}/result/text", "chunk_window", cursor=cursor)
    return records


def load_dialogue(path: Path, *, contract_version: str | None = None) -> dict:
    """Read exactly one explicit English source artifact and fingerprint its bytes.

    References are accepted only as the explicit translation source kind. ASR
    adapters inspect only their supplied document; no evaluation paths, model
    files, media or referenced artifacts are opened.
    """
    identity = file_identity(path)
    original = read_json(path)
    if file_identity(path)["sha256"] != identity["sha256"]:
        raise ValueError("Dialogue input changed during loading")
    from .multilingual_contract import CONTRACT_VERSION, validate_source

    if contract_version not in {None, CONTRACT_VERSION}:
        raise ValueError("Unknown explicit dialogue contract version")
    multilingual = contract_version == CONTRACT_VERSION
    normalized_language = validate_source(original) if multilingual else "en"
    kind = original.get("kind")
    if kind not in {"reference", "transcript", "cross_model_hypothesis"}:
        raise ValueError("Expected an explicit reference, transcript or cross-model hypothesis")
    language = original.get("language", (original.get("original_document") or {}).get("language"))
    if not multilingual and language not in {"en", "eng"}:
        raise ValueError("This initial dialogue experiment accepts English sources only")
    if not multilingual and original.get("contract_version") is not None:
        raise ValueError("A multilingual source requires its explicit opt-in dialogue contract")
    split = (original.get("provenance") or {}).get("dataset_split")
    if split is not None and split != "development":
        raise ValueError("Only development source artifacts are supported")
    if kind == "transcript" and original.get("input_provenance") not in {
        "asr_v1",
        "asr_experimental",
    }:
        raise ValueError("ASR compatibility requires media-derived ASR provenance")
    if kind == "cross_model_hypothesis" and (original.get("original_document") or {}).get(
        "input_provenance"
    ) not in {"asr_v1", "asr_experimental"}:
        raise ValueError("Cross-model compatibility requires media-derived ASR provenance")
    if kind == "reference":
        segments = original.get("segments")
        if not isinstance(segments, list) or not all(
            isinstance(segment, dict) and isinstance(segment.get("text"), str)
            for segment in segments
        ):
            raise ValueError("Reference source requires original cue text strings")
        canonical = " ".join(segment["text"] for segment in segments)
        derivation = (
            "Unmodified cue texts joined in original order with one explicit space separator"
        )
    else:
        canonical = original.get("canonical_text" if kind == "cross_model_hypothesis" else "text")
        if not isinstance(canonical, str):
            raise ValueError("ASR source requires its authoritative canonical text string")
        derivation = "Exact authoritative canonical source string; no text normalization"
    records = _records(original, kind, canonical)
    saved_tokens = original.get("canonical_tokens") if kind == "cross_model_hypothesis" else []
    for record in records:
        record["source_canonical_unit_id"] = record["original_record"].get("unit_id")
        span = record["canonical_char_span"]
        links = []
        for token in saved_tokens or []:
            token_span = token.get("char_span")
            if (
                span is not None
                and isinstance(token_span, list)
                and len(token_span) == 2
                and span[0] <= token_span[0]
                and token_span[1] <= span[1]
                and canonical[token_span[0] : token_span[1]] == token.get("text")
            ):
                links.append(
                    {
                        "canonical_token_id": token.get("token_id"),
                        "canonical_char_span": list(token_span),
                        "text": token["text"],
                        "saved_sources": copy.deepcopy(token.get("sources")),
                    }
                )
        record["saved_token_links"] = links
        record["source_chunk_indices"] = sorted(
            {
                source["chunk_index"]
                for link in links
                for source in link["saved_sources"] or []
                if isinstance(source.get("chunk_index"), int)
                and not isinstance(source["chunk_index"], bool)
            }
        )
    tokens = [
        {
            "token_id": f"ot{index + 1:06d}",
            "text": match.group(),
            "char_span": [match.start(), match.end()],
            "provenance": "Exact whitespace-delimited canonical substring; not model tokenizer output",
        }
        for index, match in enumerate(re.finditer(r"\S+", canonical))
    ]
    return {
        "schema_version": 1,
        "kind": "dialogue_document",
        "representation_version": MULTILINGUAL_VERSION if multilingual else VERSION,
        **({"contract_version": CONTRACT_VERSION,
            "audio_lineage": copy.deepcopy(original["audio_lineage"]),
            "source_quality_tier": original["source_quality_tier"],
            "source_provenance": "media_derived_asr"} if multilingual else {}),
        "source_artifact": identity,
        "source_kind": kind,
        "source_identity": {
            "artifact_sha256": identity["sha256"],
            "input_identity": copy.deepcopy(original.get("input_identity")),
            "media_identity": copy.deepcopy(original.get("media_identity")),
            "source_offset_seconds": original.get("source_offset_seconds"),
            "candidate_identity": copy.deepcopy(original.get("source_identity")),
            "model_identity": copy.deepcopy(original.get("model_identity")),
            "configuration": copy.deepcopy(original.get("configuration", original.get("settings"))),
            "quality_tier": original["source_quality_tier"] if multilingual else original.get("quality_tier"),
        },
        "language": normalized_language,
        "canonical_text": canonical,
        "canonical_text_derivation": derivation,
        "recognition_units": records,
        "ownership_tokens": tokens,
        "ownership_tokenization": "canonical-whitespace-substrings-v1",
        "recognition_evidence": {
            key: copy.deepcopy(original.get(key))
            for key in ("raw", "native_evidence", "canonical_tokens", "raw_units", "reconstruction")
        },
        "original_document": copy.deepcopy(original),
        "final_subtitle_cues": None,
        "final_subtitle_cues_reason": "Translation ownership is separate from final display segmentation",
        "limitations": [
            "No dialogue correction, speaker inference, acoustic validation or hypothesis selection",
            "Source subtitle cues and adjusted segments are not acoustic pause evidence",
            "Unmappable source records remain explicit; no approximate character mapping is invented",
            "Reference quality tiers and boundary-crossing cue content remain unchanged",
        ],
    }


def _after_space(text: str, position: int) -> int:
    while position < len(text) and text[position].isspace():
        position += 1
    return position


def _sentence_boundaries(text: str, language: str | None = None) -> dict[int, str]:
    result = {}
    for match in _TERMINAL.finditer(text):
        fragment = text[: match.end()].rstrip("\"'’”») ]")
        if language is None:
            abbreviation = _ABBREVIATION.search(fragment) or re.search(r"\b[A-Z]\.$", fragment)
        else:
            from .multilingual_contract import is_abbreviation

            abbreviation = is_abbreviation(fragment, language)
        if abbreviation:
            continue
        result[_after_space(text, match.end())] = "sentence_punctuation"
    return result


def _hard_boundaries(document: dict, gap_seconds: float) -> dict[int, str]:
    text, result = document["canonical_text"], {}
    records = document["recognition_units"]
    native = [
        r for r in records if r["kind"] == "native_word" and r["canonical_char_span"] is not None
    ]
    native.sort(key=lambda record: record["canonical_char_span"])
    for left, right in pairwise(native):
        position, next_start = left["canonical_char_span"][1], right["canonical_char_span"][0]
        if next_start < position or text[position:next_start].strip():
            continue
        if (
            0 < next_start < len(text)
            and not text[next_start - 1].isspace()
            and not text[next_start].isspace()
        ):
            # Different native tokenization inside one canonical lexical token
            # does not authorize splitting a contraction or name.
            continue
        lt, rt = left["timing"], right["timing"]
        if (
            lt.get("kind") == rt.get("kind") == "native_word"
            and _number(lt.get("end_seconds"))
            and _number(rt.get("start_seconds"))
            and rt["start_seconds"] - lt["end_seconds"] > gap_seconds
        ):
            result[next_start] = "native_word_pause"
    explicit = [
        r for r in records if r["speaker"] is not None and r["canonical_char_span"] is not None
    ]
    explicit.sort(key=lambda record: record["canonical_char_span"])
    for left, right in pairwise(explicit):
        if (
            left["speaker"] != right["speaker"]
            and left["canonical_char_span"][1] <= right["canonical_char_span"][0]
        ):
            result[right["canonical_char_span"][0]] = "explicit_speaker_turn"
    return result


def _source_spans(document: dict, start: int, end: int) -> list[dict]:
    spans = []
    for index, record in enumerate(document["recognition_units"]):
        span = record["canonical_char_span"]
        if span is None or span[0] >= end or span[1] <= start:
            continue
        left, right = max(start, span[0]), min(end, span[1])
        spans.append(
            {
                "recognition_id": record["recognition_id"],
                "recognition_index": index,
                "json_pointer": record["json_pointer"],
                "canonical_char_span": [left, right],
                "recognition_char_span": [left - span[0], right - span[0]],
                "text": document["canonical_text"][left:right],
                "source_chunk_index": record["source_chunk_index"],
                "ownership_decision": copy.deepcopy(record["ownership_decision"]),
                "saved_token_links": [
                    copy.deepcopy(link)
                    for link in record["saved_token_links"]
                    if link["canonical_char_span"][0] < right
                    and link["canonical_char_span"][1] > left
                ],
                "source_chunk_indices": list(record["source_chunk_indices"]),
                "timing": copy.deepcopy(record["timing"]),
                "speaker": copy.deepcopy(record["speaker"]),
            }
        )
    return spans


def _unit(document: dict, start: int, end: int, reason: str, max_chars: int) -> dict:
    spans = _source_spans(document, start, end)
    available = [
        s["timing"]
        for s in spans
        if _number(s["timing"].get("start_seconds")) and _number(s["timing"].get("end_seconds"))
    ]
    start_time = min((t["start_seconds"] for t in available), default=None)
    end_time = max((t["end_seconds"] for t in available), default=None)
    text = document["canonical_text"][start:end]
    notes = []
    if len(text) > max_chars:
        notes.append(
            "Indivisible lexical token or explicit baseline segment retained beyond character bound"
        )
    return {
        "text": text,
        "owned_char_span": [start, end],
        "owned_token_spans": [
            {
                **copy.deepcopy(token),
                "original_token_char_span": list(token["char_span"]),
                "char_span": [max(start, token["char_span"][0]), min(end, token["char_span"][1])],
                "text": document["canonical_text"][
                    max(start, token["char_span"][0]) : min(end, token["char_span"][1])
                ],
                "complete_token": start <= token["char_span"][0] and token["char_span"][1] <= end,
            }
            for token in document["ownership_tokens"]
            if token["char_span"][0] < end and token["char_span"][1] > start
        ],
        "source_ids": [s["recognition_id"] for s in spans],
        "source_indices": [s["recognition_index"] for s in spans],
        "source_spans": spans,
        "start": start_time,
        "end": end_time,
        "timing": {
            "kind": "source_bounds_only" if available else "unavailable",
            "start_seconds": start_time,
            "end_seconds": end_time,
            "word_timestamps": None,
            "source_kinds": sorted({t["kind"] for t in available}),
            "uncertainty": [
                "Envelope of overlapping original records; no inferred word or subtitle alignment"
            ],
        },
        "boundary_reason": reason,
        "oversize": len(text) > max_chars,
        "screening_notes": notes,
    }


def _bounded_units(
    document: dict, min_chars: int, target_chars: int, max_chars: int,
) -> tuple[list[dict], dict[int, str]]:
    """Choose complete-sentence groups, retaining continuations and short exchanges.

    Character limits are grouping targets rather than permission to split words
    or sentences. Ellipses remain attached to subsequent dialogue. Text-only
    short-response evidence discourages a boundary, without assigning speakers
    or claiming an acoustic relationship. Oversized indivisible sentences remain
    intact and are explicitly marked.
    """
    text = document["canonical_text"]
    boundaries = {
        position: "complete_sentence_candidate"
        for position in _sentence_boundaries(
            text, document["language"] if document.get("representation_version") == MULTILINGUAL_VERSION else None,
        )
        if not text[:position].rstrip().rstrip("\"'’”»)]").endswith(("...", "…"))
    }
    boundaries[len(text)] = "end_of_input"
    positions = [0, *sorted(position for position in boundaries if position > 0)]
    if not text:
        return [], boundaries
    # Each atom is a whole sentence or an incomplete-clause continuation.
    # A boundary after a question and before a short response has an additional
    # cost, so an available adjacent exchange is less likely to be separated.
    atoms = [text[left:right] for left, right in pairwise(positions)]

    def short(fragment: str) -> bool:
        return len(re.findall(r"\w+(?:['’]\w+)*", fragment)) <= 3

    costs: list[tuple[float, int, tuple[int, ...]] | None] = [None] * len(positions)
    costs[0] = (0.0, 0, ())
    for right in range(1, len(positions)):
        best = None
        for left in range(right - 1, -1, -1):
            length = positions[right] - positions[left]
            # The only permitted overrun is one indivisible atom. Do not merge
            # more text into it or silently split it at a lexical boundary.
            if length > max_chars and left != right - 1:
                break
            prior = costs[left]
            if prior is None:
                continue
            cost = ((length - target_chars) / target_chars) ** 2
            if length < min_chars:
                cost += 4 * ((min_chars - length) / min_chars) ** 2
            if right < len(atoms):
                if short(atoms[right]):
                    cost += 0.8
                    if atoms[right - 1].rstrip().rstrip("\"'’”»)]").endswith("?"):
                        cost += 1.2
                if short(atoms[right - 1]):
                    cost += 0.3
            candidate = (prior[0] + cost, prior[1] + 1, (*prior[2], right))
            if best is None or candidate < best:
                best = candidate
            if length > max_chars:
                break
        costs[right] = best
    selected = costs[-1]
    if selected is None:
        raise AssertionError("No complete-sentence bounded dialogue partition")
    units, start = [], 0
    for right in selected[2]:
        end = positions[right]
        unit = _unit(
            document, start, end,
            "end_of_input" if end == len(text) else "bounded_complete_sentence_group",
            max_chars,
        )
        if unit["oversize"]:
            unit["screening_notes"] = [
                "Indivisible complete sentence or unfinished-clause continuation retained beyond "
                "the bounded character maximum; no arbitrary text split"
            ]
        elif len(unit["text"]) < min_chars:
            unit["screening_notes"].append(
                "Below the flexible minimum after preserving complete source sentences"
            )
        units.append(unit)
        start = end
    return units, boundaries


def reconstruct_dialogue(
    document: dict,
    strategy: str = "sentences",
    *,
    max_chars: int | None = None,
    max_seconds: float = 45.0,
    gap_seconds: float = 1.5,
    context_units: int = 1,
    min_chars: int = 250,
    target_chars: int = 350,
) -> dict:
    """Partition the unchanged source string; neighboring context has no ownership.

    Sentences can split inside original segments at punctuation or whitespace
    token boundaries. Only genuine mapped native words support acoustic pause
    and duration limits. The explicit segments baseline retains original cues.
    """
    from .multilingual_contract import CONTRACT_VERSION, normalize_language

    multilingual = document.get("representation_version") == MULTILINGUAL_VERSION
    if (document.get("kind") != "dialogue_document"
            or document.get("representation_version") not in {VERSION, MULTILINGUAL_VERSION}):
        raise ValueError("Use a versioned dialogue_document produced by load_dialogue")
    if multilingual and (document.get("contract_version") != CONTRACT_VERSION
            or normalize_language(document.get("language")) != document["language"]):
        raise ValueError("Multilingual reconstruction requires its explicit normalized source contract")
    if strategy not in STRATEGIES:
        raise ValueError("Unknown dialogue reconstruction strategy")
    if max_chars is None:
        max_chars = 500 if strategy == "bounded" else 1200
    for name, value, minimum in (("max_chars", max_chars, 1), ("context_units", context_units, 0)):
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not _number(max_seconds) or max_seconds <= 0 or not _number(gap_seconds) or gap_seconds < 0:
        raise ValueError("Duration must be positive and pause bound nonnegative and finite")
    if strategy == "bounded":
        if any(isinstance(value, bool) or not isinstance(value, int) for value in (min_chars, target_chars)):
            raise ValueError("Bounded minimum and target must be integers")
        if not 1 <= min_chars <= target_chars <= max_chars:
            raise ValueError("Bounded sizes require 1 <= min_chars <= target_chars <= max_chars")
    source = copy.deepcopy(document)
    text, units = source["canonical_text"], []
    boundaries = {} if strategy == "bounded" else _hard_boundaries(source, gap_seconds)
    if strategy == "bounded":
        units, boundaries = _bounded_units(source, min_chars, target_chars, max_chars)
    if strategy in {"sentences", "context"}:
        for position, reason in _sentence_boundaries(text, source["language"] if multilingual else None).items():
            boundaries.setdefault(position, reason)
    elif strategy == "segments":
        for record in source["recognition_units"]:
            if record["baseline_segment"] and record["canonical_char_span"] is not None:
                boundaries.setdefault(
                    _after_space(text, record["canonical_char_span"][1]), "source_segment_baseline"
                )
    boundaries[len(text)] = "end_of_input"
    # Every token retains its exact trailing whitespace. No arbitrary character
    # truncation splits a name, contraction, punctuation sequence or lexical token.
    token_ends = [match.end() for match in re.finditer(r"\S+\s*", text)]
    if text and not token_ends:
        token_ends = [len(text)]
    positions = sorted(set(token_ends) | set(boundaries))
    start, previous = 0, 0
    native = [
        r
        for r in source["recognition_units"]
        if r["kind"] == "native_word" and r["canonical_char_span"] is not None
    ]
    for position in positions if strategy != "bounded" else ():
        if position <= start:
            continue
        reason = None
        if strategy != "segments" and previous > start and position - start > max_chars:
            reason = "input_character_bound"
        # A duration split uses only actual native-word bounds, never a display
        # timestamp or a Qwen window interpreted as a pause or word timestamp.
        if strategy != "segments" and previous > start and reason is None:
            timed = [
                r
                for r in native
                if start <= r["canonical_char_span"][0] and r["canonical_char_span"][1] <= position
            ]
            if (
                timed
                and all(
                    _number(r["timing"].get("start_seconds"))
                    and _number(r["timing"].get("end_seconds"))
                    for r in timed
                )
                and max(r["timing"]["end_seconds"] for r in timed)
                - min(r["timing"]["start_seconds"] for r in timed)
                > max_seconds
            ):
                reason = "native_word_duration_bound"
        if reason:
            units.append(_unit(source, start, previous, reason, max_chars))
            start = previous
        previous = position
        if position in boundaries and position > start:
            units.append(_unit(source, start, position, boundaries[position], max_chars))
            start = position
    for index, unit in enumerate(units):
        unit.update(
            unit_id=f"u{index + 1:06d}", strategy=strategy, input_characters=len(unit["text"])
        )
        unit["ownership_id"] = unit["unit_id"]
    if "".join(unit["text"] for unit in units) != text:
        raise AssertionError("Dialogue reconstruction failed exact character coverage")
    if strategy == "context":
        for index, unit in enumerate(units):
            selected = {"previous": [], "next": []}
            omitted, used = [], len(unit["text"])
            for distance in range(1, context_units + 1):
                for neighbor_index in (index - distance, index + distance):
                    if not 0 <= neighbor_index < len(units):
                        continue
                    neighbor = units[neighbor_index]
                    cost = len(neighbor["text"]) + 1
                    if used + cost > max_chars:
                        omitted.append(
                            {"unit_id": neighbor["unit_id"], "reason": "input_character_bound"}
                        )
                        continue
                    used += cost
                    selected["previous" if neighbor_index < index else "next"].append(
                        (neighbor_index, neighbor)
                    )
            for neighbors in selected.values():
                neighbors.sort(key=lambda item: item[0])
            unit["previous_text"] = " ".join(item[1]["text"] for item in selected["previous"])
            unit["next_text"] = " ".join(item[1]["text"] for item in selected["next"])
            unit["context_unit_ids"] = {
                key: [item[1]["unit_id"] for item in value] for key, value in selected.items()
            }
            unit["context_source_ids"] = {
                key: [source_id for _, neighbor in value for source_id in neighbor["source_ids"]]
                for key, value in selected.items()
            }
            unit["context_omissions"] = omitted
            unit["input_characters"] = used
            unit["context_ownership"] = (
                "Context-only; translate owned current text exactly once, never neighboring units"
            )
    config = {
        "strategy": strategy,
        "max_chars": max_chars,
        "max_seconds": max_seconds,
        "gap_seconds": gap_seconds,
        "context_units": context_units,
    }
    if strategy == "bounded":
        config.update(min_chars=min_chars, target_chars=target_chars)
    return {
        **source,
        "kind": "dialogue_reconstruction",
        "configuration": config,
        "reconstruction_id": _digest(
            {"source_sha256": source["source_artifact"]["sha256"],
             "version": (MULTILINGUAL_BOUNDED_VERSION if strategy == "bounded" else MULTILINGUAL_VERSION)
             if multilingual else BOUNDED_VERSION if strategy == "bounded" else VERSION, **config}
        ),
        "translation_units": units,
        "ownership": {
            "basis": "canonical Python character offsets",
            "exact_character_coverage": True,
            "canonical_characters": len(text),
            "owned_characters": sum(len(u["text"]) for u in units),
            "context_has_ownership": False,
        },
        "boundary_evidence": [
            {"char_offset": p, "reason": r} for p, r in sorted(boundaries.items())
        ],
        "unmapped_recognition_ids": [
            r["recognition_id"]
            for r in source["recognition_units"]
            if r["canonical_char_span"] is None
        ],
        "duration_limit_scope": (
            "Bounded grouping uses complete source sentences and character targets only; "
            "original temporal evidence is retained without acoustic boundary inference"
            if strategy == "bounded" else
            "Mapped native words only; coarse/untimed sources use character bounds"
        ),
        **({"grouping_version": MULTILINGUAL_BOUNDED_VERSION if multilingual else BOUNDED_VERSION}
           if strategy == "bounded" else {}),
    }
