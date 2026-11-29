"""Pure, reference-independent views of immutable media-derived ASR evidence.

These views describe correspondence evidence, never acoustic correctness. This
module performs no file access and imports no inference or evaluation machinery.
"""

from __future__ import annotations

import copy
import math
import re
import unicodedata

SCHEMA_VERSION = 1
TOKENIZATION_VERSION = "unicode-word-apostrophe-v1"
_TOKEN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*", re.UNICODE)
_CONDITIONS = {
    "whisper-v1": "whisper",
    "parakeet-control": "parakeet",
    "parakeet-silence-midpoint": "parakeet",
    "qwen-asr-control": "qwen-asr",
}


def comparison_key(text: str) -> str:
    """Comparison only: retain original spelling and punctuation elsewhere."""
    return "".join(
        "'" if c == "’" else c
        for c in unicodedata.normalize("NFC", text).casefold()
        if c.isalnum() or c in "'’"
    )


def _tokens(text: str) -> list[dict]:
    return [
        {
            "text": match.group(),
            "char_span": [match.start(), match.end()],
            "comparison_key": comparison_key(match.group()),
        }
        for match in _TOKEN.finditer(text)
    ]


def _number(value, name: str, *, nonnegative: bool = True) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if nonnegative and value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return float(value)


def _timing(kind: str, record: dict | None = None, offset: float = 0.0) -> dict:
    if kind == "unavailable":
        return {
            "kind": kind,
            "start_seconds": None,
            "end_seconds": None,
            "word_timestamps": None,
            "uncertainty": ["No supported temporal evidence"],
        }
    record = record or {}
    start = _number(record.get("start"), "Evidence start") + offset
    end = _number(record.get("end"), "Evidence end") + offset
    if end < start:
        raise ValueError("Evidence timing must satisfy start <= end")
    notes = {
        "native_word": ["Native timestamp estimates are not independently verified word alignment"],
        "native_segment": ["Native segment bounds do not locate individual words"],
        "adjusted_segment": ["V1 reading-duration-adjusted segment; not native word timing"],
        "chunk_window": ["Ordered recognition text within an audio window; no word timing"],
    }
    return {
        "kind": kind,
        "start_seconds": start,
        "end_seconds": end,
        "word_timestamps": [start, end] if kind == "native_word" else None,
        "uncertainty": notes[kind],
    }


def _same_keys(left: list[dict], right: list[dict]) -> bool:
    return [token["comparison_key"] for token in left] == [
        token["comparison_key"] for token in right
    ]


def _validate(document: dict, manifest: dict, job: dict, binding: dict) -> str:
    """Check the complete media/model/config contract without opening any path."""
    if document.get("kind") != "transcript" or document.get("input_provenance") not in {
        "asr_v1",
        "asr_experimental",
    }:
        raise ValueError("Cross-model evidence accepts media-derived ASR transcripts only")
    condition = job.get("condition")
    if condition not in _CONDITIONS or job.get("split") != "development":
        raise ValueError("Only the four explicit development conditions are supported")
    title = re.sub(r"[^a-z0-9]", "", str(job.get("title", "")).casefold())
    if "blackmirror" in title or "rickandmorty" in title:
        raise ValueError("Holdout titles cannot enter alignment development")
    if not isinstance(document.get("text"), str):
        raise TypeError("A complete canonical transcript text string is required")
    if not all(isinstance(job.get(key), str) and job[key] for key in ("job_id", "sample_id")):
        raise ValueError("Exact sample and job identities are required")
    if (
        manifest.get("kind") != "run"
        or manifest.get("mode") != "experiment-asr"
        or manifest.get("status") != "complete"
        or binding.get("status") != "complete"
        or not binding.get("run_id")
        or binding["run_id"] != manifest.get("run_id")
    ):
        raise ValueError("A complete bound ASR run identity is required")
    for key in ("manifest_sha256", "transcript_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", str(binding.get(key, ""))):
            raise ValueError(f"Exact bound {key} is required; caller verifies artifact bytes")
    inference, config = job.get("inference") or {}, job.get("configuration") or {}
    audio_sha = inference.get("audio_sha256")
    if not re.fullmatch(r"[0-9a-f]{64}", str(audio_sha or "")):
        raise ValueError("Exact inference audio SHA256 is required")
    if (
        document.get("input_identity", {}).get("sha256") != audio_sha
        or manifest.get("input", {}).get("sha256") != audio_sha
    ):
        raise ValueError("Transcript/run audio identity differs from the job")
    expected_media = inference.get("media_identity") or {}
    if (
        not re.fullmatch(r"[0-9a-f]{64}", str(expected_media.get("sha256", "")))
        or isinstance(expected_media.get("selected_stream_index"), bool)
        or not isinstance(expected_media.get("selected_stream_index"), int)
        or expected_media["selected_stream_index"] < 0
    ):
        raise ValueError("Exact source-media SHA256 and stream index are required")
    actual_media = document.get("media_identity") or {}
    origin = manifest.get("origin") or {}
    for key, value in expected_media.items():
        if actual_media.get(key) != value or (origin.get("media_identity") or {}).get(key) != value:
            raise ValueError("Transcript/run original media or stream identity differs")
    source_offset = _number(inference.get("source_offset_seconds"), "Source offset")
    if document.get("source_offset_seconds") != source_offset:
        raise ValueError("Transcript source timeline offset differs")
    if any(
        media.get("clip_start_seconds", source_offset) != source_offset
        for media in (actual_media, origin.get("media_identity") or {})
    ):
        raise ValueError("Media clip boundary differs from the source timeline offset")
    if (
        inference.get("origin_sha256")
        and origin.get("manifest_sha256") != inference["origin_sha256"]
    ):
        raise ValueError("Audio-origin identity differs")
    actual_config = {**(manifest.get("experiment") or {}), **(manifest.get("configuration") or {})}
    # The existing batch compatibility contract supplies this historical default.
    # Record its absence as runtime uncertainty instead of claiming it was observed.
    actual_config.setdefault("reconciliation_strategy", "timestamp-iou")
    if (
        config.get("backend") != _CONDITIONS[condition]
        or config.get("source_offset") != source_offset
        or any(actual_config.get(key) != value for key, value in config.items())
    ):
        raise ValueError("Run model configuration differs from the planned condition")
    backend = config["backend"]
    expected_model = (job.get("model") or {}).get("identity") or {}
    actual_model = (manifest.get("models") or {}).get(backend) or {}

    def runtime_files(files):
        return {
            name: identity
            for name, identity in files.items()
            if not name.lower().endswith(".md")
            and name.rsplit("/", 1)[-1] != ".gitattributes"
            and not name.rsplit("/", 1)[-1].upper().startswith(("README", "LICENSE", "NOTICE"))
        }

    if not expected_model.get("files") or runtime_files(
        actual_model.get("files") or {}
    ) != runtime_files(expected_model["files"]):
        raise ValueError("Run checkpoint/tokenizer identity differs from the job")
    for key in ("repository", "revision"):
        if (
            actual_model.get(key)
            and expected_model.get(key)
            and actual_model[key] != expected_model[key]
        ):
            raise ValueError("Run model repository/revision differs")
    return backend


def _unit(
    units: list[dict],
    kind: str,
    text: str,
    pointer: str,
    timing: dict,
    *,
    chunk_index: int | None = None,
    native_index: int | None = None,
    selected: bool | None = None,
    decision: dict | None = None,
    chunk_span: list[int] | None = None,
) -> dict:
    if not isinstance(text, str):
        raise TypeError("Recognition evidence text must be a string")
    result = {
        "unit_id": f"r{len(units):06d}",
        "kind": kind,
        "text": text,
        "json_pointer": pointer,
        "chunk_index": chunk_index,
        "native_record_index": native_index,
        "raw_char_span": [0, len(text)],
        "chunk_text_char_span": chunk_span,
        "timing": timing,
        "ownership_decision": copy.deepcopy(decision),
        "selected": selected,
        "canonical_token_ids": [],
        "mapping_status": "diagnostic_view",
    }
    units.append(result)
    return result


def _raw_units(document: dict, backend: str) -> tuple[list[dict], list[dict]]:
    raw, units, pool = document.get("raw") or {}, [], []
    reconciliation = (document.get("native_evidence") or {}).get("overlap_reconciliation") or {}
    decisions = {}
    for decision in reconciliation.get("ownership_decisions", []):
        key = (decision.get("chunk_index"), decision.get("native_record_index"))
        if key in decisions:
            raise ValueError("Duplicate native ownership decision")
        decisions[key] = decision
    if backend == "whisper":
        for index, record in enumerate(raw.get("segments") or []):
            unit = _unit(
                units,
                "adjusted_segment",
                record.get("text"),
                f"/raw/segments/{index}/text",
                _timing("adjusted_segment", record),
                selected=True,
            )
            pool.append(unit)
        return units, pool
    seen_chunks = set()
    for position, chunk in enumerate(raw.get("chunks") or []):
        index = chunk.get("index")
        if (
            isinstance(index, bool)
            or not isinstance(index, int)
            or index < 0
            or index in seen_chunks
        ):
            raise ValueError("Raw chunks require unique nonnegative indices")
        seen_chunks.add(index)
        offset = _number(chunk.get("offset_seconds"), "Chunk offset")
        duration = _number(chunk.get("duration_seconds"), "Chunk duration")
        if duration <= 0:
            raise ValueError("Raw chunks require a positive duration")
        result = chunk.get("result") or {}
        text = result.get("text")
        pointer = f"/raw/chunks/{position}/result"
        whole = _unit(
            units,
            "chunk_text",
            text,
            pointer + "/text",
            _timing("chunk_window", {"start": offset, "end": offset + duration}),
            chunk_index=index,
            selected=True if backend == "qwen-asr" else None,
        )
        if backend == "qwen-asr":
            pool.append(whole)
        stamps = result.get("timestamp") or {}
        for level in ("word", "segment"):
            cursor = 0
            for native_index, record in enumerate(stamps.get(level) or []):
                native_text = record.get(level)
                if not isinstance(native_text, str):
                    raise TypeError("Native record text must be a string")
                match = text.find(native_text, cursor)
                span = [match, match + len(native_text)] if match >= 0 else None
                if match >= 0:
                    cursor = span[1]
                decision = decisions.get((index, native_index)) if level == "word" else None
                selected = (
                    decision.get("selected")
                    if decision is not None
                    else True
                    if not decisions and level == "word"
                    else None
                )
                unit = _unit(
                    units,
                    "native_" + level,
                    native_text,
                    f"{pointer}/timestamp/{level}/{native_index}/{level}",
                    _timing("native_" + level, record, offset),
                    chunk_index=index,
                    native_index=native_index,
                    selected=selected,
                    decision=decision,
                    chunk_span=span,
                )
                if level == "word" and selected is True:
                    pool.append(unit)
    return units, pool


def _expanded_pool(pool: list[dict]) -> list[dict]:
    return [{**token, "unit": unit} for unit in pool for token in _tokens(unit["text"])]


def _canonical_units(document: dict, backend: str) -> list[dict]:
    result, cursor = [], 0
    canonical = document["text"]
    native = (document.get("native_evidence") or {}).get("word_timestamps")
    records = (
        native
        if backend == "parakeet" and isinstance(native, list)
        else document.get("segments") or []
    )
    base = "/native_evidence/word_timestamps" if records is native else "/segments"
    for index, record in enumerate(records):
        text = record.get("text")
        if not isinstance(text, str):
            raise TypeError("Canonical timed record text must be a string")
        position = canonical.find(text, cursor)
        span = [position, position + len(text)] if position >= 0 else None
        if position >= 0:
            cursor = span[1]
        kind = (
            "native_word"
            if records is native
            else "adjusted_segment"
            if backend == "whisper"
            else "unavailable"
        )
        result.append(
            {
                "unit_id": f"c{index:06d}",
                "text": text,
                "json_pointer": f"{base}/{index}/text",
                "canonical_char_span": span,
                "timing": _timing(kind, record),
                "mapping_status": "exact_text" if span else "unmapped",
            }
        )
    return result


def build_hypothesis(document: dict, manifest: dict, job: dict, binding: dict) -> dict:
    """Adapt an exact, already hash-verified ASR binding without reference access.

    The caller verifies original file bytes against the bound hashes before this
    pure function. Document text is authoritative when stored views disagree;
    failed correspondence is explicit and never silently repaired.
    """
    backend = _validate(document, manifest, job, binding)
    tokens = _tokens(document["text"])
    units, pool = _raw_units(document, backend)
    raw_tokens = _expanded_pool(pool)
    complete = _same_keys(tokens, raw_tokens)
    canonical_units = _canonical_units(document, backend)
    canonical_native = []
    if backend == "parakeet":
        for unit in canonical_units:
            for token in _tokens(unit["text"]):
                canonical_native.append({**token, "unit": unit})
    canonical_native_complete = _same_keys(tokens, canonical_native)
    for index, token in enumerate(tokens):
        token.update(
            {
                "token_id": f"t{index:06d}",
                "index": index,
                "sources": [],
                "timing": _timing("unavailable"),
            }
        )
        token["sources"].append(
            {
                "json_pointer": "/text",
                "char_span": list(token["char_span"]),
                "status": "exact",
                "layer": "canonical_document",
            }
        )
        if complete:
            source, raw_token = raw_tokens[index]["unit"], raw_tokens[index]
            same = token["text"] == raw_token["text"]
            source["canonical_token_ids"].append(token["token_id"])
            source["mapping_status"] = "exact" if same else "comparison_equal"
            token["timing"] = copy.deepcopy(source["timing"])
            token["sources"].append(
                {
                    "raw_unit_id": source["unit_id"],
                    "json_pointer": source["json_pointer"],
                    "char_span": raw_token["char_span"],
                    "chunk_index": source["chunk_index"],
                    "native_record_index": source["native_record_index"],
                    "ownership_decision": copy.deepcopy(source["ownership_decision"]),
                    "status": "exact" if same else "uncertain",
                    "layer": "raw_recognition",
                    "match_basis": "complete_ordered_comparison_key_sequence",
                }
            )
        elif canonical_native_complete:
            source, native_token = canonical_native[index]["unit"], canonical_native[index]
            token["timing"] = copy.deepcopy(source["timing"])
            token["sources"].append(
                {
                    "json_pointer": source["json_pointer"],
                    "char_span": native_token["char_span"],
                    "status": "exact" if token["text"] == native_token["text"] else "uncertain",
                    "layer": "canonical_native_evidence",
                    "raw_mapping": "unresolved",
                }
            )
    for unit in pool:
        if not unit["canonical_token_ids"]:
            unit["mapping_status"] = "unmapped"
    native_words = [unit for unit in units if unit["kind"] == "native_word"]
    inference = job["inference"]
    return {
        "schema_version": SCHEMA_VERSION,
        "kind": "cross_model_hypothesis",
        "hypothesis_id": job["job_id"],
        "sample_id": job["sample_id"],
        "condition": job["condition"],
        "model_family": backend,
        "correlation_group": backend,
        "input_identity": {
            "audio_sha256": inference["audio_sha256"],
            "media_sha256": inference["media_identity"]["sha256"],
            "selected_stream_index": inference["media_identity"]["selected_stream_index"],
            "source_offset_seconds": inference["source_offset_seconds"],
        },
        "source_identity": {
            "run_id": binding["run_id"],
            "run_dir": binding.get("run_dir"),
            "manifest_sha256": binding["manifest_sha256"],
            "transcript_sha256": binding["transcript_sha256"],
        },
        "model_identity": {
            "planned": copy.deepcopy(job["model"]["identity"]),
            "observed": copy.deepcopy(manifest["models"][backend]),
        },
        "configuration": copy.deepcopy(job["configuration"]),
        "configuration_evidence": {
            "observed": copy.deepcopy(manifest.get("configuration")),
            "historical_defaults": {"reconciliation_strategy": "timestamp-iou"}
            if "reconciliation_strategy" not in (manifest.get("configuration") or {})
            else {},
        },
        "runtime_identity": {
            "actual_image_id": binding.get("actual_image_id"),
            "actual_image_id_reason": binding.get("actual_image_id_reason"),
            "planned_image_id": job["model"].get("image_id"),
            "observed_runtime": copy.deepcopy(manifest.get("runtime")),
            "note": "Planned host hashes and image tags do not establish observed container provenance",
        },
        "tokenization_version": TOKENIZATION_VERSION,
        "canonical_text": document["text"],
        "canonical_tokens": tokens,
        "canonical_units": canonical_units,
        "raw_units": units,
        "original_document": copy.deepcopy(document),
        "reconstruction": {
            "original_diagnostics": copy.deepcopy(
                (document.get("native_evidence") or {}).get("overlap_reconciliation")
            ),
            "raw_native_word_count": len(native_words),
            "selected_native_word_count": sum(unit["selected"] is True for unit in native_words),
            "rejected_native_word_count": sum(unit["selected"] is False for unit in native_words),
            "canonical_mapping_complete": complete,
            "unmapped_canonical_token_ids": []
            if complete
            else [token["token_id"] for token in tokens],
            "unrepresented_selected_raw_unit_ids": [
                unit["unit_id"] for unit in pool if not unit["canonical_token_ids"]
            ],
            "decisions_not_checked_for_correctness": True,
            "warning": None
            if complete
            else "Canonical and selected raw lexical sequences differ; correspondence unresolved, document text preserved",
        },
        "limitations": [
            "No reference text, acoustic verification, correctness score or winner selection",
            "Whisper adjusted segments and Qwen chunk bounds are coarse; no word timestamps fabricated",
            "Comparison keys are correspondence evidence; punctuation and original text remain preserved",
            "Parakeet conditions share a model family and are correlated hypotheses",
        ],
    }
