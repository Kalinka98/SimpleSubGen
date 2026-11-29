"""Deterministic English-only terminology candidates from frozen development inputs.

This is a broad candidate ledger, not a glossary or an inference input.  It never
opens the original reference paths carried by preparation metadata.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

from .artifacts import file_identity, read_json, sha256_file, write_json

VERSION = "source-terminology-candidates-v1"
SCENES = (
    "groundhog-day-02",
    "severance-01",
    "severance-02",
    "the-hateful-eight-03",
    "world-war-z-03",
)
CONTEXT_CHARACTERS = 60
_TOKEN = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)*(?:-[^\W\d_]+)*|\d+(?:[.,:/-]\d+)*(?:%|[A-Za-z]+)?")
_TRANSCRIPT_FIELDS = {
    "schema_version", "kind", "language", "input_provenance", "sample_id", "source_identity",
    "source_quality_tier", "text", "canonical_text", "segments",
}


def _key(text: str) -> str:
    return unicodedata.normalize("NFC", text).casefold().replace("’", "'")


def _digest(value: dict) -> str:
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _source(scene: dict, plan_path: Path, manifest: dict) -> dict:
    sample_id = scene["sample_id"]
    expected = plan_path.parent / "inference-inputs" / sample_id / "transcript.json"
    declared = scene.get("transcript", {})
    # Resolve before reading: even a declared symlink may not escape frozen inputs.
    path = Path(declared.get("path", "")).resolve(strict=True)
    if path != expected or expected.resolve(strict=True) != expected:
        raise ValueError("Only the declared frozen inference-input transcript path is allowed")
    identity = file_identity(path)
    relative = path.relative_to(plan_path.parent).as_posix()
    if (
        declared.get("sha256") != identity["sha256"]
        or declared.get("size_bytes") != identity["size_bytes"]
        or manifest.get("files", {}).get(relative) != identity["sha256"]
    ):
        raise ValueError("Frozen English transcript identity differs from preparation")
    document = read_json(path)
    if (
        set(document) - _TRANSCRIPT_FIELDS
        or document.get("kind") != "transcript"
        or document.get("language") != "en"
        or document.get("sample_id") != sample_id
        or document.get("source_identity", {}).get("sha256")
        != scene.get("english_source", {}).get("sha256")
    ):
        raise ValueError("Expected an English-only frozen transcript with matching identity")
    text, segments = document.get("canonical_text"), document.get("segments")
    if (
        not isinstance(text, str)
        or not isinstance(segments, list)
        or not segments
        or any(not isinstance(s, dict) or not isinstance(s.get("text"), str) for s in segments)
        or text != " ".join(s["text"] for s in segments)
        or document.get("text") != text
    ):
        raise ValueError("Canonical English must exactly preserve frozen record text and joins")
    records, offset = [], 0
    for index, segment in enumerate(segments):
        end = offset + len(segment["text"])
        records.append({
            "record_id": f"{sample_id}:record-{index:04d}", "record_index": index,
            "char_span": [offset, end], "text": segment["text"],
        })
        offset = end + 1
    return {
        "sample_id": sample_id, "split": "development", "language": "en",
        "document": identity, "upstream_english_sha256": document["source_identity"]["sha256"],
        "canonical_text": text, "source_records": records,
    }


def _categories(surface: str, counts: Counter) -> list[str]:
    letters = "".join(char for char in surface if char.isalpha())
    categories = []
    if any(char.isdigit() for char in surface):
        categories.append("number_candidate")
    if len(letters) >= 2 and letters.isupper():
        categories.append("acronym_candidate")
    if len(letters) >= 2 and surface[0].isupper() and any(c.islower() for c in surface):
        categories.append("proper_name_candidate")
    if len(letters) >= 4 and counts[_key(surface)] >= 2:
        categories.append("recurring_lexical_candidate")
    return categories


def _ledger(source: dict, counts: Counter, selected: dict[str, list[str]]) -> dict:
    text = source["canonical_text"]
    matches = list(_TOKEN.finditer(text))
    candidates = {}
    for match in matches:
        surface, start, end = match.group(), match.start(), match.end()
        categories = _categories(surface, counts)
        if _key(surface) not in selected:
            continue
        key = _key(surface)
        candidate = candidates.setdefault(key, {
            "candidate_id": "term-" + hashlib.sha256(key.encode("utf-8")).hexdigest()[:16],
            "normalized_english": key, "surface_forms": [], "categories": selected[key],
            "corpus_occurrence_count": counts[key], "occurrences": [],
            "uncertainty": "Unverified lexical candidate; familiarity is unknown and category rules can produce false positives.",
        })
        if surface not in candidate["surface_forms"]:
            candidate["surface_forms"].append(surface)
        context_start = max(0, start - CONTEXT_CHARACTERS)
        context_end = min(len(text), end + CONTEXT_CHARACTERS)
        records = [r for r in source["source_records"] if r["char_span"][0] < end
                   and r["char_span"][1] > start]
        candidate["occurrences"].append({
            "char_span": [start, end], "surface": surface,
            "category_evidence": categories,
            "selection_basis": "local_category_rule" if categories else "corpus_normalized_spelling",
            "source_records": [{
                "record_id": record["record_id"],
                "record_char_span": [max(start, record["char_span"][0]) - record["char_span"][0],
                                     min(end, record["char_span"][1]) - record["char_span"][0]],
            } for record in records],
            "english_context": {
                "char_span": [context_start, context_end], "text": text[context_start:context_end],
            },
        })
    return {
        "schema_version": 1, "kind": "source_terminology_ledger", "version": VERSION,
        **source, "candidates": list(candidates.values()),
    }


def prepare_source_terminology(plan_path: Path, output_root: Path) -> Path:
    """Write one new immutable ledger from five declared frozen English documents.

    Reads are limited to the supplied plan, its adjacent manifest, these exact
    inference-input transcript paths, and this implementation's own fingerprint.
    """
    plan_path = plan_path.resolve(strict=True)
    plan_identity = file_identity(plan_path)
    plan = read_json(plan_path)
    manifest_path = plan_path.parent / "manifest.json"
    manifest = read_json(manifest_path)
    if (
        plan.get("kind") != "translation_benchmark_preparation"
        or plan.get("preparation_version") != "translation-quality-refinement-v1"
        or plan.get("status") != "prepared_no_inference"
        or manifest.get("kind") != "translation_preparation_manifest"
        or manifest.get("files", {}).get(plan_path.name) != plan_identity["sha256"]
    ):
        raise ValueError("Expected an immutable completed refinement preparation and manifest")
    scenes = plan.get("scenes")
    if (
        not isinstance(scenes, list)
        or len(scenes) != len(SCENES)
        or any(not isinstance(scene, dict) for scene in scenes)
        or {scene.get("sample_id") for scene in scenes} != set(SCENES)
        or any(scene.get("split") != "development" for scene in scenes)
    ):
        raise ValueError("Only the five declared development scenes are allowed")
    output_root = output_root.resolve()
    if output_root.is_relative_to(plan_path.parent):
        raise ValueError("Use output storage outside the immutable preparation")
    sources = [_source(next(s for s in scenes if s["sample_id"] == sample), plan_path, manifest)
               for sample in SCENES]
    counts = Counter(_key(match.group()) for source in sources
                     for match in _TOKEN.finditer(source["canonical_text"]))
    selected = {}
    for source in sources:
        for match in _TOKEN.finditer(source["canonical_text"]):
            categories = _categories(match.group(), counts)
            if categories:
                key = _key(match.group())
                selected[key] = sorted(set(selected.get(key, [])) | set(categories))
    ledgers = [_ledger(source, counts, selected) for source in sources]
    implementation_sha256 = sha256_file(Path(__file__))
    report = {
        "schema_version": 1, "kind": "source_terminology_preparation", "version": VERSION,
        "status": "prepared_source_candidates_only", "language": "en",
        "plan": plan_identity, "preparation_manifest": file_identity(manifest_path),
        "implementation_sha256": implementation_sha256,
        "span_convention": "Zero-based half-open Python Unicode character offsets; never bytes.",
        "rules": {
            "proper_name_candidate": "Capitalized token with at least two letters and a lowercase letter; sentence initials are retained.",
            "number_candidate": "Token containing a digit; spelled numbers are not recognized.",
            "acronym_candidate": "Token with at least two letters, all uppercase.",
            "recurring_lexical_candidate": "At least four letters and at least two occurrences across these five documents; familiarity remains unknown.",
            "selection_scope": "Five development documents; all casefolded spelling occurrences of each selected key are retained.",
            "context_characters_each_side": CONTEXT_CHARACTERS,
        },
        "limitations": [
            "Candidates are neither verified entities nor a correctness glossary.",
            "Capitalization and length/frequency are broad proxies with intentional false positives.",
            "No named-entity model, dictionary, external knowledge, or semantic inference is used.",
            "No source wording is repaired or acoustically verified; source ambiguity is retained.",
            "Candidates are single lexical tokens, so multiword names and some initials are fragmented.",
        ],
        "scenes": [{
            "sample_id": ledger["sample_id"], "document": ledger["document"],
            "ledger": f"ledgers/{ledger['sample_id']}.json",
            "source_record_count": len(ledger["source_records"]),
            "candidate_count": len(ledger["candidates"]),
            "candidate_occurrence_count": sum(len(c["occurrences"]) for c in ledger["candidates"]),
            "category_candidate_counts": dict(sorted(Counter(
                category for c in ledger["candidates"] for category in c["categories"]
            ).items())),
        } for ledger in ledgers],
    }
    destination = output_root / ("source-terminology-" + _digest(report)[:20])
    destination.mkdir(parents=True, exist_ok=False)
    for ledger in ledgers:
        write_json(destination / "ledgers" / f"{ledger['sample_id']}.json", ledger)
    write_json(destination / "report.json", report)
    write_json(destination / "manifest.json", {
        "schema_version": 1, "kind": "source_terminology_manifest", "version": VERSION,
        "plan": plan_identity,
        "files": {p.relative_to(destination).as_posix(): sha256_file(p)
                  for p in sorted(destination.rglob("*.json"))},
    })
    return destination
