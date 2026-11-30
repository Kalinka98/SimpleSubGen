"""Explicit inference-only multilingual development contract.

Legacy English benchmark contracts deliberately do not call these validators.
The opt-in contract accepts media-derived ASR, never reviewed reference text.
"""

from __future__ import annotations

import math
import re

CONTRACT_VERSION = "multilingual-v2"
_LANGUAGES = {"en": "en", "eng": "en", "it": "it", "ita": "it", "bg": "bg", "bul": "bg"}
SUPPORTED_ROUTES = frozenset({("it", "en"), ("it", "bg"), ("en", "bg"), ("bg", "en")})
SOURCE_FIELDS = {
    "schema_version", "kind", "language", "input_provenance", "segments", "text",
    "canonical_text", "source_quality_tier", "source_identity", "sample_id",
    "contract_version", "audio_lineage",
}
_LINEAGE_FIELDS = {
    "audio_sha256", "media_sha256", "audio_stream_index", "source_offset_seconds",
    "clip_duration_seconds", "timeline",
}
_ABBREVIATIONS = {
    "en": r"Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|vs|etc|e\.g|i\.e",
    "it": r"sig|sigg|sig\.ra|sig\.na|dott|dott\.ssa|dr|prof|prof\.ssa|avv|ing|on|ecc|es|p\.es|art|pag|n",
    "bg": r"г|г-н|г-жа|д-р|проф|доц|инж|ул|бул|гр|с|стр|чл|т|др|напр|т\.е|т\.н",
}


def normalize_language(value: object) -> str:
    if not isinstance(value, str) or value.casefold() not in _LANGUAGES:
        raise ValueError("Multilingual contract supports explicit en/eng, it/ita and bg/bul codes")
    return _LANGUAGES[value.casefold()]


def validate_route(source: object, target: object) -> tuple[str, str]:
    route = normalize_language(source), normalize_language(target)
    if route not in SUPPORTED_ROUTES:
        raise ValueError("Unsupported explicit multilingual translation route")
    return route


def is_abbreviation(prefix: str, language: str) -> bool:
    """A text boundary heuristic only; this does not infer spoken sentences."""
    normalized = normalize_language(language)
    return bool(re.search(r"\b(?:" + _ABBREVIATIONS[normalized] + r")\.$", prefix, re.I)
                or re.search(r"\b[^\W\d_]\.$", prefix, re.UNICODE))


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def validate_audio_lineage(value: object) -> None:
    if not isinstance(value, dict) or set(value) != _LINEAGE_FIELDS:
        raise ValueError("Multilingual audio lineage requires exact hash-only media/clip fields")
    for key in ("audio_sha256", "media_sha256"):
        if not isinstance(value[key], str) or not re.fullmatch(r"[0-9a-f]{64}", value[key]):
            raise ValueError("Multilingual audio/media lineage requires exact SHA256 hashes")
    index = value["audio_stream_index"]
    if isinstance(index, bool) or not isinstance(index, int) or index < 0:
        raise ValueError("Audio stream identity must be a nonnegative original stream index")
    if (not _number(value["source_offset_seconds"]) or value["source_offset_seconds"] < 0
            or not _number(value["clip_duration_seconds"]) or value["clip_duration_seconds"] <= 0
            or value["timeline"] != "clip_relative"):
        raise ValueError("Multilingual source uses finite clip-relative bounds and one source offset")


def validate_source(document: dict) -> str:
    if (not isinstance(document, dict) or set(document) - SOURCE_FIELDS
            or document.get("contract_version") != CONTRACT_VERSION
            or document.get("schema_version") != 1 or document.get("kind") != "transcript"
            or document.get("input_provenance") not in {"asr_v1", "asr_experimental"}
            or document.get("source_quality_tier") != "media_derived_asr_unverified"):
        raise ValueError("Multilingual inference source requires the dedicated media-derived ASR schema")
    language = normalize_language(document.get("language"))
    identity = document.get("source_identity")
    if (not isinstance(identity, dict) or set(identity) - {"sha256", "size_bytes", "sample_id"}
            or not isinstance(identity.get("sha256"), str)
            or not re.fullmatch(r"[0-9a-f]{64}", identity["sha256"])):
        raise ValueError("Multilingual ASR source identity contains hashes only, without reference payloads")
    if "size_bytes" in identity and (isinstance(identity["size_bytes"], bool)
            or not isinstance(identity["size_bytes"], int) or identity["size_bytes"] < 0):
        raise ValueError("ASR source size must be a nonnegative integer")
    for item in (identity.get("sample_id"), document.get("sample_id")):
        if item is not None and (not isinstance(item, str) or not item):
            raise ValueError("Optional sample identities must be nonempty strings")
    validate_audio_lineage(document.get("audio_lineage"))
    canonical = document.get("canonical_text")
    if not isinstance(canonical, str) or not canonical.strip() or canonical != document.get("text"):
        raise ValueError("Multilingual source must preserve its exact nonempty canonical ASR text")
    segments = document.get("segments")
    if not isinstance(segments, list) or not segments:
        raise ValueError("Multilingual source requires original ASR segments")
    for segment in segments:
        if (not isinstance(segment, dict) or set(segment) != {"start", "end", "text"}
                or not isinstance(segment["text"], str)):
            raise ValueError("Multilingual source segments contain only unchanged text and temporal bounds")
        for key in ("start", "end"):
            if segment[key] is not None and not _number(segment[key]):
                raise ValueError("Source temporal bounds must be finite values or null")
    return language
