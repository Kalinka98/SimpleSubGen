"""Validate English-only, Python-owned translation units before model loading.

This optional contract consumes a prepared reconstruction exactly. It does not
group text, read evaluation references, or infer target subtitle timing.
"""

from __future__ import annotations

import copy
import math
import re
from pathlib import Path

from .artifacts import read_json, sha256_file

_DOCUMENT_FIELDS = {
    "schema_version", "kind", "language", "input_provenance", "segments", "text",
    "canonical_text", "source_quality_tier", "source_identity",
    "sample_id",
}
_FROZEN_FIELDS = {
    "schema_version", "kind", "transcript_sha256", "configuration", "source_sha256",
    "reconstruction_version", "canonical_text", "units", "strategy",
    "language",
}
_UNIT_FIELDS = {
    "unit_id", "source_ids", "source_indices", "start", "end", "text",
    "owned_char_span", "source_spans", "recognition_unit_ids", "timing", "timing_kind",
    "context_unit_ids", "context_source_ids", "previous_text", "next_text",
    "context_omissions", "boundary_reason", "oversize", "screening_notes",
    "input_characters", "strategy",
}
_MULTILINGUAL_FROZEN_FIELDS = _FROZEN_FIELDS | {"contract_version", "audio_lineage"}
_SOURCE_SPAN_FIELDS = {
    "recognition_id", "recognition_index", "json_pointer", "canonical_char_span",
    "recognition_char_span", "text", "source_chunk_index", "ownership_decision",
    "saved_token_links", "source_chunk_indices", "timing", "speaker",
}
_TIMING_FIELDS = {
    "kind", "start_seconds", "end_seconds", "word_timestamps", "uncertainty", "source_kinds",
}


def _span(value: object, length: int) -> tuple[int, int]:
    if (
        not isinstance(value, list) or len(value) != 2
        or any(isinstance(n, bool) or not isinstance(n, int) for n in value)
        or not 0 <= value[0] < value[1] <= length
    ):
        raise ValueError("Frozen ownership needs nonempty bounded character spans")
    return value[0], value[1]


def read_frozen_units(path: Path, transcript_path: Path, spec: dict) -> list[dict]:
    """Fail closed on changed inputs, missing coverage, or context ownership drift."""
    digest = sha256_file(path)
    if not spec.get("frozen_units_sha256") or digest != spec["frozen_units_sha256"]:
        raise ValueError("Frozen unit SHA256 differs from the explicit experiment request")
    frozen, transcript = read_json(path), read_json(transcript_path)
    from .multilingual_contract import CONTRACT_VERSION, validate_route, validate_source

    if spec.get("contract_version") not in {None, CONTRACT_VERSION}:
        raise ValueError("Unknown explicit frozen translation contract version")
    multilingual = spec.get("contract_version") == CONTRACT_VERSION
    if multilingual:
        from .dialogue import MULTILINGUAL_VERSION, STRATEGIES

        language = validate_source(transcript)
        if (set(frozen) - _MULTILINGUAL_FROZEN_FIELDS
                or frozen.get("kind") != "frozen_translation_units"
                or frozen.get("schema_version") != 1
                or frozen.get("contract_version") != CONTRACT_VERSION
                or frozen.get("language") != language
                or frozen.get("audio_lineage") != transcript["audio_lineage"]):
            raise ValueError("Frozen multilingual inputs must preserve the explicit source language and audio lineage")
        targets = spec.get("targets")
        if (not isinstance(targets, list) or not targets
                or any(not isinstance(target, str) for target in targets)
                or len(set(targets)) != len(targets)):
            raise ValueError("Multilingual frozen inference requires explicit unique target languages")
        routes = [validate_route(language, target) for target in targets]
        if len(set(routes)) != len(routes):
            raise ValueError("Multilingual targets must not repeat normalized language aliases")
        if spec.get("strategy") not in STRATEGIES:
            raise ValueError("Unknown explicit multilingual grouping strategy")
        if (spec["strategy"] != "bounded"
                and frozen.get("reconstruction_version") != MULTILINGUAL_VERSION):
            raise ValueError("Multilingual frozen units require the exact grouping version")
    if (
        not multilingual and (set(frozen) - _FROZEN_FIELDS or set(transcript) - _DOCUMENT_FIELDS
        or frozen.get("kind") != "frozen_translation_units"
        or frozen.get("schema_version") != 1
        or frozen.get("language") != "en"
        or transcript.get("kind") != "transcript" or transcript.get("language") != "en"
        or transcript.get("schema_version") != 1
        or transcript.get("input_provenance") not in {"manually_corrected", "asr_v1", "asr_experimental"})
    ):
        raise ValueError("Frozen inference inputs must use the dedicated English-only schema")
    source_identity = transcript.get("source_identity")
    if not isinstance(source_identity, dict) or set(source_identity) - {"sha256", "size_bytes", "sample_id"}:
        raise ValueError("Source identity must contain hashes and identity only, without reference payloads")
    if not isinstance(source_identity.get("sha256"), str) or not re.fullmatch(r"[0-9a-f]{64}", source_identity["sha256"]):
        raise ValueError("Original ASR source needs an exact SHA256 identity" if multilingual
                         else "Original English source needs an exact SHA256 identity")
    if not isinstance(frozen.get("reconstruction_version"), str) or not frozen["reconstruction_version"]:
        raise ValueError("Frozen units need an explicit reconstruction version")
    if frozen.get("transcript_sha256") != sha256_file(transcript_path):
        raise ValueError("Frozen units identify a different prepared ASR transcript" if multilingual
                         else "Frozen units identify a different English transcript")
    if frozen.get("source_sha256") != source_identity.get("sha256"):
        raise ValueError("Frozen units identify a different original ASR source" if multilingual
                         else "Frozen units identify a different original English source")
    if frozen.get("strategy") != spec["strategy"]:
        raise ValueError("Frozen grouping strategy differs from the experiment request")
    if spec.get("route", "direct") != "direct":
        raise ValueError("Multilingual frozen units currently support the direct translation route" if multilingual
                         else "Frozen English-only units currently support the direct translation route")
    expected = {
        "max_chars": spec["max_chars"], "max_seconds": spec["block_seconds"],
        "gap_seconds": spec["gap_seconds"], "context_units": spec["context_units"],
    }
    if spec["strategy"] == "bounded":
        from .dialogue import BOUNDED_VERSION, MULTILINGUAL_BOUNDED_VERSION

        minimum, target, maximum = spec.get("min_chars"), spec.get("target_chars"), spec["max_chars"]
        if (
            any(isinstance(value, bool) or not isinstance(value, int) for value in (minimum, target, maximum))
            or not 1 <= minimum <= target <= maximum
        ):
            raise ValueError("Frozen bounded sizes require explicit minimum, target and maximum")
        if frozen["reconstruction_version"] != (MULTILINGUAL_BOUNDED_VERSION if multilingual else BOUNDED_VERSION):
            raise ValueError("Frozen bounded units require the exact bounded grouping version")
        expected.update(min_chars=minimum, target_chars=target)
    if frozen.get("configuration") != expected:
        raise ValueError("Frozen reconstruction parameters differ from the experiment request")
    canonical = frozen.get("canonical_text")
    if not isinstance(canonical, str) or canonical != transcript.get("canonical_text") or canonical != transcript.get("text"):
        raise ValueError("Frozen canonical text differs from the original-language ASR document" if multilingual
                         else "Frozen canonical text differs from the English source document")
    segments = transcript.get("segments")
    if not isinstance(segments, list) or any(
        not isinstance(s, dict) or set(s) != {"start", "end", "text"} or not isinstance(s.get("text"), str)
        for s in segments
    ):
        raise ValueError("Dedicated multilingual ASR source needs unchanged source segments only" if multilingual
                         else "Dedicated English source needs unchanged source segments only")
    if not multilingual and canonical != " ".join(s["text"] for s in segments):
        raise ValueError("English canonical text must preserve every source segment in order")
    units = frozen.get("units")
    if not isinstance(units, list):
        raise ValueError("Frozen units must be a list")  # noqa: TRY004 - Invalid artifact schema.
    unit_ids = [unit.get("unit_id") for unit in units if isinstance(unit, dict)]
    if len(unit_ids) != len(units) or any(not isinstance(i, str) or not i for i in unit_ids) or len(set(unit_ids)) != len(unit_ids):
        raise ValueError("Python-owned unit identities must be unique nonempty strings")
    by_id = {unit["unit_id"]: (index, unit) for index, unit in enumerate(units)}
    cursor = 0
    for index, unit in enumerate(units):
        if set(unit) - _UNIT_FIELDS:
            raise ValueError("Frozen units contain fields outside the inference-only schema")
        start, end = _span(unit.get("owned_char_span"), len(canonical))
        if start != cursor or unit.get("text") != canonical[start:end]:
            raise ValueError("Frozen units must partition the complete source exactly once in order")
        cursor = end
        if multilingual:
            _validate_multilingual_source_spans(unit, canonical)
        ids = unit.get("source_ids")
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise ValueError("Every frozen unit needs explicit source ownership identities")
        for key in ("start", "end"):
            value = unit.get(key)
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)):
                raise ValueError("Timing bounds must be native/coarse finite values or null")
        if spec["strategy"] != "context":
            if any(unit.get(key) for key in ("previous_text", "next_text", "context_unit_ids", "context_source_ids")):
                raise ValueError("Neighbor context requires the explicit context strategy")
            continue
        context_ids = unit.get("context_unit_ids")
        if not isinstance(context_ids, dict) or set(context_ids) != {"previous", "next"}:
            raise ValueError("Context must identify neighboring units separately from owned text")
        seen = set()
        for side, text_key in (("previous", "previous_text"), ("next", "next_text")):
            selected = context_ids[side]
            if not isinstance(selected, list):
                raise ValueError("Context unit IDs must be lists")  # noqa: TRY004 - Invalid artifact schema.
            neighbors, indices = [], []
            for neighbor in selected:
                if neighbor not in by_id or neighbor == unit["unit_id"] or neighbor in seen:
                    raise ValueError("Context must not repeat or own the current dialogue")
                seen.add(neighbor)
                position, record = by_id[neighbor]
                if (side == "previous" and position >= index) or (side == "next" and position <= index):
                    raise ValueError("Context chronology differs from source ownership")
                neighbors.append(record)
                indices.append(position)
            if indices != sorted(indices) or len(indices) > spec["context_units"]:
                raise ValueError("Context must retain chronological order and configured bounds")
            if unit.get(text_key, "") != " ".join(n["text"] for n in neighbors):
                raise ValueError("Context text differs from the frozen neighboring source units")
            source_ids = [source_id for neighbor in neighbors for source_id in neighbor["source_ids"]]
            if unit.get("context_source_ids", {}).get(side) != source_ids:
                raise ValueError("Context provenance differs from the frozen neighboring units")
    if cursor != len(canonical):
        raise ValueError("Frozen units leave source content uncovered")
    return units


def _validate_multilingual_source_spans(unit: dict, canonical: str) -> None:
    """Keep nested provenance inference-only too; native/raw evidence stays external."""
    spans = unit.get("source_spans", [])
    if not isinstance(spans, list):
        raise ValueError("Multilingual source spans must be explicit inference-only records")
    for span in spans:
        if not isinstance(span, dict) or set(span) - _SOURCE_SPAN_FIELDS:
            raise ValueError("Multilingual source spans contain fields outside the inference-only schema")
        left, right = _span(span.get("canonical_char_span"), len(canonical))
        if (span.get("text") != canonical[left:right]
                or left < unit["owned_char_span"][0] or right > unit["owned_char_span"][1]):
            raise ValueError("Multilingual source span differs from owned source text")
        timing = span.get("timing")
        if not isinstance(timing, dict) or set(timing) - _TIMING_FIELDS:
            raise ValueError("Multilingual source timing must contain typed temporal evidence only")
        if (span.get("saved_token_links") or span.get("ownership_decision") is not None
                or span.get("speaker") is not None or span.get("source_chunk_indices")
                or span.get("source_chunk_index") is not None):
            raise ValueError("This media-derived multilingual contract has no reconstructed model or speaker payloads")


def freeze_multilingual_units(reconstruction: dict, transcript_path: Path) -> dict:
    """Build the small opt-in inference document without copying raw/reference data.

    The caller writes this return value once and supplies that exact file's hash
    in the inference request. No evaluation artifact or native evidence is read.
    """
    from .artifacts import file_identity
    from .dialogue import MULTILINGUAL_BOUNDED_VERSION, MULTILINGUAL_VERSION, STRATEGIES
    from .multilingual_contract import CONTRACT_VERSION, validate_source

    identity = file_identity(transcript_path)
    transcript = read_json(transcript_path)
    if file_identity(transcript_path)["sha256"] != identity["sha256"]:
        raise ValueError("Multilingual transcript changed during frozen preparation")
    language = validate_source(transcript)
    if (reconstruction.get("kind") != "dialogue_reconstruction"
            or reconstruction.get("representation_version") != MULTILINGUAL_VERSION
            or reconstruction.get("contract_version") != CONTRACT_VERSION
            or reconstruction.get("source_artifact", {}).get("sha256") != identity["sha256"]
            or reconstruction.get("canonical_text") != transcript["canonical_text"]
            or reconstruction.get("language") != language
            or reconstruction.get("audio_lineage") != transcript["audio_lineage"]):
        raise ValueError("Frozen preparation needs the exact loaded multilingual source reconstruction")
    config = copy.deepcopy(reconstruction["configuration"])
    strategy = config.pop("strategy")
    if (strategy not in STRATEGIES or (strategy == "bounded"
            and reconstruction.get("grouping_version") != MULTILINGUAL_BOUNDED_VERSION)):
        raise ValueError("Multilingual frozen preparation requires the exact grouping version")
    units = [{key: copy.deepcopy(value) for key, value in unit.items() if key in _UNIT_FIELDS}
             for unit in reconstruction["translation_units"]]
    cursor = 0
    for unit in units:
        left, right = _span(unit.get("owned_char_span"), len(transcript["canonical_text"]))
        if left != cursor or unit.get("text") != transcript["canonical_text"][left:right]:
            raise ValueError("Multilingual frozen preparation requires complete exact source ownership")
        _validate_multilingual_source_spans(unit, transcript["canonical_text"])
        cursor = right
    if cursor != len(transcript["canonical_text"]):
        raise ValueError("Multilingual frozen preparation leaves source text uncovered")
    return {
        "schema_version": 1, "kind": "frozen_translation_units",
        "contract_version": CONTRACT_VERSION, "language": language,
        "strategy": strategy, "transcript_sha256": identity["sha256"],
        "source_sha256": transcript["source_identity"]["sha256"],
        "audio_lineage": copy.deepcopy(transcript["audio_lineage"]),
        "configuration": config,
        "reconstruction_version": MULTILINGUAL_BOUNDED_VERSION if strategy == "bounded" else MULTILINGUAL_VERSION,
        "canonical_text": transcript["canonical_text"], "units": units,
    }
