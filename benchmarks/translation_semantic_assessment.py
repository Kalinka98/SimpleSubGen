"""Bind an existing source-only AI assessment to exact evaluated candidates.

This evaluation helper reads existing English inputs, candidate outputs and their
metadata. It never executes a model or derives a numerical semantic score.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .artifacts import file_identity, read_json
from .frozen_translation import read_frozen_units

_RUBRIC = {
    "fidelity", "omission_and_addition", "negation_temporal_and_participant_relationships",
    "entities_and_terminology", "register_grammar_and_naturalness", "uncertainty",
}
_FILES = {"request.json", "manifest.json", "translation.bg.json", "source-transcript.json", "units.json"}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _identity_key(identity: dict) -> tuple:
    return str(Path(identity["path"]).resolve()), identity["sha256"], identity["size_bytes"]


def _verified(identity: dict, label: str) -> dict:
    actual = file_identity(identity["path"])
    _require(
        actual["sha256"] == identity.get("sha256")
        and actual["size_bytes"] == identity.get("size_bytes"),
        f"{label} identity mismatch",
    )
    return actual


def _strings(values: object, label: str) -> None:
    _require(
        isinstance(values, list) and bool(values)
        and all(isinstance(value, str) and value.strip() for value in values),
        f"{label} must be explicit nonempty text statements",
    )


def _methodology(report: dict, manifest: dict) -> None:
    method = report["methodology"]
    _require(
        method.get("methodology_id") == "current-agent-source-only-text-review-v1"
        and "AI text-based qualitative assessment" in method.get("assessor", "")
        and "not an independent human review" in method.get("independence_scope", "")
        and "No Bulgarian reference" in method.get("reference_blinding", "")
        and "No new translation or ASR model execution" in method.get("assessment_inputs", ""),
        "Semantic assessment must declare its source-only AI review provenance",
    )
    for key in ("quality_tier_promotion", "audio_listened_to", "automatic_winner_selection", "model_ranking"):
        _require(method.get(key) is False, f"Unsupported semantic methodology: {key}")
    _require(method.get("numeric_semantic_score") is None, "Semantic review cannot supply a scalar score")
    _require(set(method.get("rubric", [])) == _RUBRIC, "Semantic rubric mismatch")
    for container in (report, method, manifest):
        for key in ("human_reviewed", "audio_verified", "inference_executed"):
            _require(container.get(key, False) is False, f"Unsupported semantic provenance: {key}")
    for key in ("bulgarian_reference_accessed", "inference_executed"):
        _require(manifest.get(key) is False, f"Semantic manifest must declare {key}=false")
    _require(manifest.get("input_hashes_rechecked_unchanged") is True, "Semantic input preservation not declared")


def _assess_unit(assessment: dict, candidate: dict, source: dict, index: int, row: dict) -> None:
    for key in ("job_id", "run_id", "sample_id"):
        _require(assessment.get(key) == row[key], f"Assessment {key} mismatch")
    _require(assessment.get("backend") == row["configuration"]["backend"], "Assessment backend mismatch")
    _require(
        assessment.get("unit_id") == source["unit_id"] == candidate.get("unit_id")
        and assessment.get("candidate_json_pointer") == f"/units/{index}"
        and assessment.get("source_json_pointer") == f"/units/{index}",
        "Assessment unit identity or JSON pointer mismatch",
    )
    _require(
        assessment.get("owned_char_span") == source["owned_char_span"]
        == candidate.get("source_ownership", {}).get("owned_char_span")
        and assessment.get("source_ids") == source["source_ids"] == candidate.get("source_ids"),
        "Assessment source ownership mismatch",
    )
    _require(
        candidate.get("source_ownership", {}).get("source_spans") == source.get("source_spans")
        and candidate.get("source_ownership", {}).get("timing") == source.get("timing")
        and candidate.get("source_text") == source["text"]
        and candidate.get("start") == source["start"] and candidate.get("end") == source["end"],
        "Candidate source evidence mismatch",
    )
    _require(
        assessment.get("source_seek_seconds") == {
            "start": source["start"], "end": source["end"],
            "kind": "subtitle_source_bounds_not_verified_acoustic_alignment",
        },
        "Assessment source seek bounds mismatch",
    )
    for text_key, hash_key, actual in (
        ("english_source_text", "english_source_text_utf8_sha256", source["text"]),
        ("bulgarian_candidate_text", "candidate_text_utf8_sha256", candidate.get("text")),
        ("bulgarian_raw_output", "raw_output_utf8_sha256", candidate.get("raw_output")),
    ):
        _require(
            isinstance(actual, str) and assessment.get(text_key) == actual
            and assessment.get(hash_key) == _text_hash(actual),
            f"Assessment {text_key} text/hash mismatch",
        )
    _require(
        assessment.get("numeric_semantic_score") is None
        and assessment.get("corrected_translation") is None
        and assessment.get("reference_comparison_performed") is False,
        "Assessment must remain qualitative, source-only and correction-free",
    )
    dimensions = assessment.get("dimensions", {})
    _require(set(dimensions) == _RUBRIC, "Assessment dimensions mismatch")
    _strings(list(dimensions.values()), "Assessment dimensions")


def validate_semantic_assessment(path: str | Path, rows: list[dict]) -> dict:
    """Validate a frozen assessment without reading evaluation reference payloads."""
    path = Path(path).resolve(strict=True)
    manifest_path = path.parent / "manifest.json"
    report, manifest = read_json(path), read_json(manifest_path)
    _require(
        report.get("kind") == "source_based_translation_semantic_assessment"
        and report.get("status") == "complete"
        and manifest.get("kind") == "immutable_semantic_assessment_manifest",
        "Expected a completed immutable source-based semantic assessment",
    )
    _methodology(report, manifest)
    artifacts = manifest.get("artifact_files", {})
    _require(set(artifacts) == {"report.json", "report.md"}, "Semantic manifest artifact set mismatch")
    for name, identity in artifacts.items():
        _require(Path(identity["path"]).resolve() == path.parent / name, "Semantic artifact path mismatch")
        _verified(identity, f"Semantic {name}")
    _require(Path(artifacts["report.json"]["path"]).resolve() == path, "Semantic report identity mismatch")
    inputs = manifest.get("input_files", [])
    input_keys = [_identity_key(identity) for identity in inputs]
    declared_keys = [_identity_key(identity) for identity in report.get("input_identities", [])]
    _require(
        len(input_keys) == len(set(key[0] for key in input_keys))
        and len(declared_keys) == len(set(key[0] for key in declared_keys))
        and set(input_keys) == set(declared_keys),
        "Semantic declared input identity set mismatch or duplicate",
    )
    _require(bool(rows), "Semantic assessment needs explicitly evaluated candidates")
    expected_paths = set()
    for row in rows:
        for key in ("candidate", "transcript", "frozen_units", "prepared_plan"):
            identity = row[key]
            matching = [item for item in inputs if Path(item["path"]).resolve() == Path(identity["path"]).resolve()]
            _require(
                len(matching) == 1 and matching[0]["sha256"] == identity["sha256"],
                "Semantic evaluated candidate/source/plan identity mismatch",
            )
            expected_paths.add(str(Path(identity["path"]).resolve()))
        run_directory = Path(row["candidate"]["path"]).resolve().parent
        expected_paths.update(str(run_directory / name) for name in _FILES)
    _require(
        {key[0] for key in input_keys} == expected_paths,
        "Semantic input paths must contain only the explicit plan, English sources and candidate files",
    )
    for identity in inputs:
        _verified(identity, "Semantic input")
    input_set = set(input_keys)
    source = report["source"]
    for name in ("transcript", "units"):
        _require(_identity_key(source[name]) in input_set, f"Semantic source {name} not pinned")
    transcript = read_json(source["transcript"]["path"])
    _require(
        source.get("sample_id") == transcript.get("sample_id")
        and source.get("source_quality_tier") == transcript.get("source_quality_tier")
        and source.get("original_reviewed_english_source_identity") == transcript.get("source_identity"),
        "Semantic original English source identity/quality mismatch",
    )
    row_pairs = [(row["job_id"], row["run_id"]) for row in rows]
    candidates = report.get("candidates", [])
    candidate_pairs = [(c["job_id"], c["run_id"]) for c in candidates]
    _require(
        bool(rows) and len(row_pairs) == len(set(row_pairs))
        and len({row["job_id"] for row in rows}) == len(rows)
        and len(candidate_pairs) == len(set(candidate_pairs))
        and set(row_pairs) == set(candidate_pairs),
        "Semantic candidate job/run set mismatch or duplicate",
    )
    assessments = report.get("assessments", [])
    assessment_keys = [(a["job_id"], a["run_id"], a["unit_id"]) for a in assessments]
    assessment_ids = [a.get("assessment_id") for a in assessments]
    _require(
        len(assessment_keys) == len(set(assessment_keys))
        and len(assessment_ids) == len(set(assessment_ids))
        and all(isinstance(value, str) and value for value in assessment_ids),
        "Duplicate or missing semantic assessment identity",
    )
    by_unit = dict(zip(assessment_keys, assessments))
    by_candidate = dict(zip(candidate_pairs, candidates))
    expected_keys = set()
    source_count = source.get("unit_count")
    for row in rows:
        c = by_candidate[(row["job_id"], row["run_id"])]
        files = c.get("files", {})
        _require(set(files) == _FILES, "Semantic candidate file set mismatch")
        run_dir = Path(c["run_directory"]).resolve()
        _require(run_dir.name == row["run_id"], "Semantic run directory identity mismatch")
        for name, identity in files.items():
            _require(
                Path(identity["path"]).resolve() == run_dir / name
                and _identity_key(identity) in input_set,
                "Semantic candidate file identity mismatch",
            )
        for left, right in ((files["translation.bg.json"], row["candidate"]),
                            (source["transcript"], row["transcript"]),
                            (source["units"], row["frozen_units"])):
            _require(
                Path(left["path"]).resolve() == Path(right["path"]).resolve()
                and left["sha256"] == right["sha256"],
                "Semantic evaluated candidate/source identity mismatch",
            )
        _require(
            files["source-transcript.json"]["sha256"] == source["transcript"]["sha256"]
            and files["units.json"]["sha256"] == source["units"]["sha256"],
            "Semantic run source copy mismatch",
        )
        configuration = c["configuration"]
        _require(
            configuration == row["configuration"]
            and c.get("backend") == configuration.get("backend")
            and c.get("configuration_canonical_json_sha256") == _text_hash(
                json.dumps(configuration, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            ),
            "Semantic configuration identity mismatch",
        )
        run_manifest = read_json(files["manifest.json"]["path"])
        request = read_json(files["request.json"]["path"])
        _require(
            run_manifest.get("run_id") == row["run_id"]
            and run_manifest.get("status") == "complete"
            and run_manifest.get("configuration") == configuration == request.get("experiment")
            and run_manifest.get("models", {}).get(c["backend"]) == c.get("model_identity_from_manifest"),
            "Semantic runtime/model identity mismatch",
        )
        units = read_frozen_units(Path(source["units"]["path"]), Path(source["transcript"]["path"]), configuration)
        candidate = read_json(files["translation.bg.json"]["path"])
        _require(
            row["sample_id"] == source["sample_id"]
            and candidate.get("source_transcript_sha256") == source["transcript"]["sha256"]
            and candidate.get("language") == "bg" and candidate.get("source_language") == "en"
            and row["unit_count"] == source_count == len(units) == len(candidate.get("units", [])),
            "Semantic source/candidate unit coverage mismatch",
        )
        for index, (unit, output) in enumerate(zip(units, candidate["units"])):
            key = row["job_id"], row["run_id"], unit["unit_id"]
            expected_keys.add(key)
            _require(key in by_unit, "Missing semantic unit assessment")
            _assess_unit(by_unit[key], output, unit, index, row)
    _require(set(by_unit) == expected_keys, "Unexpected semantic unit assessment")
    _require(report.get("coverage") == {
        "candidate_conditions": len(rows), "frozen_source_units": source_count,
        "assessed_candidate_units": len(expected_keys), "missing_units": [],
        "duplicate_assessment_ids": [],
    }, "Semantic declared coverage mismatch")
    _strings(report.get("source_based_findings"), "Source-based findings")
    _strings(report.get("limitations"), "Semantic limitations")
    return {
        "identity": file_identity(path), "manifest": file_identity(manifest_path),
        "methodology": report["methodology"], "assessed_unit_count": len(expected_keys),
        "source_based_findings": report["source_based_findings"], "limitations": report["limitations"],
    }
