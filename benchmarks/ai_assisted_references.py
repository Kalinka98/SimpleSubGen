"""Evaluation-only registration of independently supplied AI-assisted references.

This module never executes inference, changes quality declarations or edits inputs.
AI-assisted references remain unverified under the existing quality-tier contract;
separate provenance records the text review and its limits.
"""
from __future__ import annotations

import copy
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .artifacts import artifact_path, file_identity, read_json, sha256_file, utc_now, write_json
from .prepared_translation_evaluation import _english_lineage, _one, _same_identity, _verified

COHORT = "ai_assisted_text_review"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _projection(cue: dict) -> dict:
    return {key: cue[key] for key in ("start", "end", "text")}


def _validate_changes(parent: dict, correction: dict, english: dict) -> tuple[list, dict, list]:
    original = parent["cues"]
    ids = [cue["cue_id"] for cue in original]
    _require(len(ids) == len(set(ids)), "Original cue IDs must be unique")
    _require(parent["segments"] == [_projection(cue) for cue in original],
             "Original cue/segment disagreement")
    edits, deleted = correction["cue_edits"], correction["deleted_source_cue_ids"]
    surviving_ids = [cue["source_cue_id"] for cue in edits]
    _require(len(deleted) == len(set(deleted)) and set(deleted).issubset(ids),
             "Unknown or duplicate deleted cue IDs")
    _require(surviving_ids == [identifier for identifier in ids if identifier not in deleted],
             "Corrections must preserve surviving cue identity and order")
    _require(correction["segments"] == [_projection(cue) for cue in edits],
             "Correction cue/segment disagreement")
    _require(correction.get("unintelligible_intervals") == [],
             "Text-only review cannot introduce acoustic unintelligibility declarations")
    journal = correction["change_journal"]
    journal_ids = [entry["source_cue_id"] for entry in journal]
    _require(len(journal_ids) == len(set(journal_ids)), "Duplicate change journal cue")
    by_edit = {cue["source_cue_id"]: cue for cue in edits}
    by_journal = {entry["source_cue_id"]: entry for entry in journal}
    result, expected_journal, removed = [], [], []
    modified = 0
    for index, cue in enumerate(original):
        identifier = cue["cue_id"]
        edit = by_edit.get(identifier)
        if edit is not None:
            _require((edit["start"], edit["end"]) == (cue["start"], cue["end"]),
                     "Surviving cue timestamps changed")
            _require(edit.get("review_id") == f"original-{index}",
                     "Correction original review index mismatch")
            _require(isinstance(edit.get("text"), str) and bool(edit["text"].strip()),
                     "Correction text must be nonempty")
            result.append({**copy.deepcopy(cue), "text": edit["text"]})
        changed = edit is None or edit["text"] != cue["text"]
        if not changed:
            continue
        expected_journal.append(identifier)
        entry = by_journal.get(identifier, {})
        _require(
            entry.get("original_index") == index
            and entry.get("original_text") == cue["text"]
            and (entry.get("start"), entry.get("end")) == (cue["start"], cue["end"])
            and entry.get("operation") == ("delete" if edit is None else "replace")
            and entry.get("corrected_text") == (None if edit is None else edit["text"])
            and isinstance(entry.get("reason"), str) and bool(entry["reason"].strip()),
            "Change journal differs from original/corrected cue evidence",
        )
        indices = entry.get("english_segment_indices")
        _require(isinstance(indices, list) and all(
            isinstance(value, int) and not isinstance(value, bool)
            and 0 <= value < len(english["segments"]) for value in indices
        ), "Invalid English source segment indices")
        _require(entry.get("english_text") == [english["segments"][i]["text"] for i in indices],
                 "Change journal identifies different frozen English text")
        if edit is None:
            removed.append(copy.deepcopy(entry))
        else:
            modified += 1
    _require(journal_ids == expected_journal, "Change journal must describe exactly changed cues in order")
    counts = {
        "original_cues": len(original), "corrected_cues": len(result),
        "modified_cues": modified, "deleted_cues": len(removed),
        "unchanged_cues": len(result) - modified,
    }
    return result, counts, removed


def _manifest_input(plan_path: Path, identity: dict, files: dict) -> Path:
    path = _verified(identity, "Frozen English input")
    _require(path.is_relative_to(plan_path.parent)
             and files.get(str(path.relative_to(plan_path.parent))) == identity["sha256"],
             "Frozen input differs from immutable preparation manifest")
    return path


def register_ai_assisted(plan_path: Path, review_directory: Path, output_root: Path) -> Path:
    """Validate all proposed corrections and write a new, isolated immutable cohort.

    The returned directory contains report.json and manifest.json. No original
    reference, correction, frozen English input, audio or media is modified.
    Audio/media identity is bound through immutable manifests, not re-decoded.
    """
    plan_path, review_directory = plan_path.resolve(strict=True), review_directory.resolve(strict=True)
    output_root = output_root.resolve()
    plan = read_json(plan_path)
    preparation_manifest_path = plan_path.parent / "manifest.json"
    prepared = read_json(preparation_manifest_path)
    _require(plan.get("kind") == "translation_benchmark_preparation"
             and plan.get("status") == "prepared_no_inference"
             and prepared.get("kind") == "translation_preparation_manifest"
             and prepared.get("files", {}).get(plan_path.name) == sha256_file(plan_path),
             "Immutable translation preparation report/manifest mismatch")
    manifest_path = review_directory / "review-manifest.json"
    review = read_json(manifest_path)
    review_report = review_directory / "bulgarian-translation-review.md"
    _require(review.get("kind") == "ai_assisted_bulgarian_reference_review",
             "Expected explicitly AI-assisted review manifest")
    _require(sha256_file(review_report) == review.get("report_sha256"), "Review report SHA256 mismatch")
    scene_ids = [scene["sample_id"] for scene in plan["scenes"]]
    _require(len(scene_ids) == len(set(scene_ids))
             and sorted(record["sample_id"] for record in review["scenes"]) == sorted(scene_ids),
             "Review scene set differs from immutable prepared scene set")
    protected = [review_directory, plan_path.parent]
    inputs = {path: file_identity(path) for path in (plan_path, preparation_manifest_path, manifest_path, review_report)}
    for key in ("inventory", "selection", "registration"):
        path = _verified(plan[key], key)
        inputs[path] = file_identity(path)
    inventory = read_json(Path(plan["inventory"]["path"]))
    selection = read_json(Path(plan["selection"]["path"]))
    references, totals = [], {key: 0 for key in (
        "original_cues", "corrected_cues", "modified_cues", "deleted_cues", "unchanged_cues"
    )}
    documents = {}
    for scene in plan["scenes"]:
        sample_id = scene["sample_id"]
        _require(sample_id not in {".", ".."} and Path(sample_id).name == sample_id,
                 "Invalid sample ID")
        proposed = _one(review["scenes"], "sample_id", sample_id)
        transcript_path = _manifest_input(plan_path, scene["transcript"], prepared["files"])
        for identity in scene["frozen_units"].values():
            path = _manifest_input(plan_path, identity, prepared["files"])
            inputs[path] = file_identity(path)
        inputs[transcript_path] = file_identity(transcript_path)
        transcript = read_json(transcript_path)
        lineage = _english_lineage(plan, {"sample_id": sample_id}, transcript)
        english_path = _verified(scene["english_source"], "Reviewed English source")
        inputs[english_path] = file_identity(english_path)
        sample = _one(selection["samples"], "sample_id", sample_id)
        sample_path = _verified(lineage["sample_manifest"], "Source sample manifest")
        inputs[sample_path] = file_identity(sample_path)
        source_manifest = read_json(sample_path)
        protected.append(sample_path.parent)
        original = _one(inventory["scenes"], "sample_id", sample_id)["bulgarian_evaluation_reference"]
        parent_path = _verified(original, "Original Bulgarian reference")
        inputs[parent_path] = file_identity(parent_path)
        parent = read_json(parent_path)
        recorded = source_manifest["artifacts"]["reference_bg"]
        _same_identity(original, {
            "path": str(artifact_path(sample_path.parent, recorded["path"])),
            "sha256": recorded["sha256"],
        }, "Embedded Bulgarian sample reference")
        identity = lineage["input_identity"]
        _require(parent.get("kind") == "reference" and parent.get("language") == "bg"
                 and parent.get("quality_tier") == "unverified_embedded"
                 and original.get("quality_tier") == "unverified_embedded"
                 and recorded.get("quality_tier") == "unverified_embedded"
                 and parent.get("timeline") == "clip_relative"
                 and parent.get("input_identity", {}).get("audio_sha256") == identity["audio_sha256"]
                 and parent.get("source_offset_seconds") == identity["source_offset_seconds"]
                 and parent.get("clip_duration_seconds") == identity["clip_duration_seconds"]
                 and parent.get("provenance", {}).get("source_media_sha256") == identity["media_sha256"]
                 and parent["provenance"]["stream"] == source_manifest["streams"]["bg"]
                 and original["stream"] == source_manifest["streams"]["bg"]
                 and sample["audio_sha256"] == scene["audio_sha256"],
                 "Original Bulgarian quality/audio/media/stream/interval lineage mismatch")
        correction_path = review_directory / f"{sample_id}.bg.corrections.v1.json"
        _require(correction_path.resolve().parent == review_directory,
                 "Correction export escapes review directory")
        _require(sha256_file(correction_path) == proposed.get("corrections_sha256"),
                 "Correction export SHA256 mismatch")
        inputs[correction_path] = file_identity(correction_path)
        correction = read_json(correction_path)
        expected = {
            "parent_reference_sha256": original["sha256"],
            "english_source_sha256": scene["english_source"]["sha256"],
            "audio_sha256": identity["audio_sha256"],
        }
        _require(correction.get("kind") == "reference_corrections"
                 and correction.get("sample_id") == sample_id and correction.get("language") == "bg"
                 and all(proposed.get(key) == value and correction.get(key) == value
                         for key, value in expected.items()),
                 "Correction parent/English/audio identity mismatch")
        cues, counts, deleted = _validate_changes(parent, correction, read_json(english_path))
        _require(all(proposed.get(key) == value for key, value in counts.items()),
                 "Review manifest scene counts differ from validated edits")
        for key, value in counts.items():
            totals[key] += value
        limitations = list(parent.get("limitations", [])) + list(correction.get("review_notes", [])) + [
            "AI-assisted text review is not human approval, audio verification or verified-verbatim ground truth.",
            "Lexical overlap with this proposed translation is not definitive semantic accuracy.",
        ]
        provenance = {
            "cohort": COHORT, "review_method": correction.get("review_method"),
            "human_reviewed": False, "audio_verified": False, "verified_verbatim": False,
            "reference_status": "proposed_ai_assisted_corrections",
            "parent_reference": inputs[parent_path], "corrections": inputs[correction_path],
            "english_source": inputs[english_path], "frozen_transcript": inputs[transcript_path],
            "review_manifest": inputs[manifest_path], "review_report": inputs[review_report],
            "timing_policy": correction.get("timing_policy"),
            "source_stream_identity": copy.deepcopy(parent["provenance"]["stream"]),
            "input_identity": identity,
        }
        reference = {
            **copy.deepcopy(parent), "sample_id": sample_id,
            "quality_tier": "unverified_embedded", "parent_reference_sha256": original["sha256"],
            "evaluation_provenance": provenance, "input_identity": identity,
            "segments": [_projection(cue) for cue in cues], "cues": cues,
            "change_journal": copy.deepcopy(correction["change_journal"]),
            "deleted_source_cue_ids": copy.deepcopy(correction["deleted_source_cue_ids"]),
            "deletion_journal": deleted, "limitations": limitations,
        }
        # References may have a separately supplied aggregate text. Its original
        # contents belong to the parent; evaluation must derive corrected text
        # from the surviving segments instead of inheriting that stale aggregate.
        reference.pop("text", None)
        filename = f"references/{sample_id}.bg.ai-assisted.v1.json"
        documents[filename] = reference
        references.append({
            "sample_id": sample_id, "split": "development", "quality_tier": "unverified_embedded",
            "evaluation_provenance": provenance, "original_reference": inputs[parent_path],
            "corrections": inputs[correction_path], "english_source": inputs[english_path],
            "transcript": inputs[transcript_path], "frozen_units": scene["frozen_units"],
            "input_identity": identity, "counts": counts, "deletion_journal": deleted,
            "reference_relative_path": filename, "limitations": limitations,
        })
    _require(totals == review.get("summary"), "Review manifest total counts differ from validated edits")
    _require(not any(output_root.is_relative_to(directory) for directory in protected),
             "Choose evaluation storage outside prepared inference, review and sample directories")
    cohort_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    directory = output_root / f"ai-assisted-references-{cohort_id}"
    directory.mkdir(parents=True, exist_ok=False)
    for filename, document in documents.items():
        write_json(directory / filename, document)
    for entry in references:
        entry["reference"] = file_identity(directory / entry["reference_relative_path"])
    report = {
        "schema_version": 1, "kind": "ai_assisted_reference_registration", "status": "complete",
        "created_at": utc_now(), "cohort_id": cohort_id, "cohort": COHORT,
        "plan": inputs[plan_path], "review_manifest": inputs[manifest_path],
        "review_report": inputs[review_report], "summary": totals, "references": references,
        "quality_policy": "Existing unverified_embedded tier retained; AI assistance is evaluation-side provenance, never human/audio verification.",
        "input_archive": {"sha256": review.get("input_archive_sha256"), "verification": "Declared in supplied manifest; source archive not supplied or reopened"},
        "inference_policy": "Evaluation artifacts only; never add cohort, corrections, Bulgarian text or review notes to inference mounts or prompts.",
        "audio_lineage_verification": "Hash-pinned immutable English registration and sample manifests; audio/media not reopened",
    }
    write_json(directory / "report.json", report)
    for path, identity in inputs.items():
        _require(sha256_file(path) == identity["sha256"], "Input changed during registration")
    write_json(directory / "manifest.json", {
        "schema_version": 1, "kind": "ai_assisted_reference_manifest", "cohort_id": cohort_id,
        "files": {str(path.relative_to(directory)): sha256_file(path)
                  for path in sorted(directory.rglob("*.json"))},
        "inputs": list(inputs.values()),
    })
    return directory


def read_ai_assisted_cohort(report_path: Path) -> dict:
    """Validate exact cohort outputs and original input hashes before evaluation."""
    report_path = report_path.resolve(strict=True)
    report, manifest = read_json(report_path), read_json(report_path.parent / "manifest.json")
    _require(report.get("kind") == "ai_assisted_reference_registration"
             and report.get("status") == "complete" and report.get("cohort") == COHORT
             and manifest.get("kind") == "ai_assisted_reference_manifest"
             and manifest.get("cohort_id") == report.get("cohort_id")
             and manifest.get("files", {}).get(report_path.name) == sha256_file(report_path),
             "AI-assisted cohort report/manifest mismatch")
    for filename, digest in manifest["files"].items():
        _require(sha256_file(artifact_path(report_path.parent, filename)) == digest,
                 "AI-assisted cohort artifact SHA256 mismatch")
    for identity in manifest["inputs"]:
        _verified(identity, "Immutable reference cohort input")
    for entry in report["references"]:
        reference_path = _verified(entry["reference"], "AI-assisted evaluation reference")
        _require(reference_path == artifact_path(report_path.parent, entry["reference_relative_path"])
                 and manifest["files"].get(entry["reference_relative_path"]) == entry["reference"]["sha256"],
                 "Registered reference differs from cohort manifest")
        reference = read_json(reference_path)
        _require(reference.get("quality_tier") == entry.get("quality_tier") == "unverified_embedded"
                 and reference.get("evaluation_provenance") == entry["evaluation_provenance"]
                 and entry["evaluation_provenance"].get("cohort") == COHORT
                 and all(entry["evaluation_provenance"].get(key) is False for key in (
                     "human_reviewed", "audio_verified", "verified_verbatim"
                 )), "AI-assisted cohort quality/provenance mismatch")
    return report
