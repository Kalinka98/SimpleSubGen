"""Register operator exports as immutable, explicitly scoped reference revisions.

This is CPU-only evaluation preparation. It never exports inference inputs or
opens source media, candidate transcripts, model weights, or holdout artifacts.
"""

from __future__ import annotations

import copy
import math
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import read_json, sha256_file, utc_now, write_json
from .asr_batch import validate_plan
from .dataset import review_reference


def _identity(path: Path) -> dict:
    return {"path": str(path.resolve(strict=True)), "sha256": sha256_file(path)}


def _checked_identity(identity: dict, label: str) -> Path:
    path = Path(identity["path"]).resolve(strict=True)
    if sha256_file(path) != identity.get("sha256"):
        raise ValueError(f"{label} identity changed")
    return path


def _new_json(path: Path, document: dict) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"Refusing to replace reference registration artifact: {path}")
    write_json(path, document)


def _cue_identity(segment: dict, index: int, reference: dict, correction: dict) -> dict:
    """Prefer explicit export IDs, retaining index-only provenance when unavailable."""
    result = {
        "segment_index": index,
        "cue_id": segment.get("cue_id"),
        "source_cue_id": segment.get("source_cue_id"),
        "review_id": segment.get("review_id"),
    }
    matches = [
        item
        for item in correction.get("cue_edits", [])
        if all(item.get(key) == segment.get(key) for key in ("start", "end", "text"))
    ]
    if len(matches) == 1:
        result.update({key: matches[0].get(key) for key in ("source_cue_id", "review_id")})
    original = reference.get("cues", [])
    if index < len(original) and all(
        original[index].get(key) == segment.get(key) for key in ("start", "end")
    ):
        result["original_cue_id"] = original[index].get("cue_id")
        result["original_cue_identity_basis"] = "same index and exact start/end"
    return result


def derive_corrections(correction: dict, reference: dict) -> tuple[dict, list[dict]]:
    """Remove only whitespace-only records, preserving all nonempty values exactly."""
    if correction.get("kind") != "reference_corrections":
        raise ValueError("Expected kind=reference_corrections")
    segments = correction.get("segments")
    if not isinstance(segments, list):
        raise TypeError("Correction segments must be a list")
    derived = copy.deepcopy(correction)
    retained, cleanup = [], []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict) or not isinstance(segment.get("text"), str):
            raise TypeError("Each correction segment requires a string text")
        if segment["text"].strip():
            retained.append(copy.deepcopy(segment))
        else:
            cleanup.append(
                {
                    **_cue_identity(segment, index, reference, correction),
                    "start": segment.get("start"),
                    "end": segment.get("end"),
                    "text": segment["text"],
                    "original_record": copy.deepcopy(segment),
                    "rule": "remove_whitespace_only_cue_record",
                    "classification": "structural_cleanup_only",
                }
            )
    derived["segments"] = retained
    effects = []
    # Newer review exports include a duplicate cue-edit view of the same cues.
    # Its removals are linked effects, never additional primary cue removals.
    for field in ("cue_edits", "cues"):
        if field not in correction:
            continue
        if not isinstance(correction[field], list):
            raise TypeError(f"Correction {field} must be a list")
        kept = []
        for index, cue in enumerate(correction[field]):
            if not isinstance(cue, dict) or not isinstance(cue.get("text"), str):
                raise TypeError(f"Correction {field} record requires string text")
            if cue["text"].strip():
                kept.append(copy.deepcopy(cue))
            else:
                linked = [
                    item["segment_index"]
                    for item in cleanup
                    if all(item.get(key) == cue.get(key) for key in ("start", "end", "text"))
                ]
                effects.append(
                    {
                        "field": field,
                        "index": index,
                        "original_record": copy.deepcopy(cue),
                        "linked_removed_segment_indices": linked,
                        "rule": "remove_whitespace_only_duplicate_cue_view",
                    }
                )
        derived[field] = kept
    derived["structural_cleanup"] = {
        "rule_version": 1,
        "removed_segment_count": len(cleanup),
        "removed_segments": cleanup,
        "duplicate_view_effects": effects,
        "nonempty_content_policy": "Text, spelling, punctuation, repetitions, timing and order unchanged",
    }
    return derived, cleanup


def _validate_retained(derived: dict, reference: dict) -> None:
    duration = reference.get("clip_duration_seconds")
    for segment in derived["segments"]:
        start, end = segment.get("start"), segment.get("end")
        if any(isinstance(t, bool) or not isinstance(t, (int, float)) for t in (start, end)):
            raise ValueError("Nonempty corrected cue times must be numeric; no automatic repair")
        if not all(math.isfinite(t) for t in (start, end)) or start < 0 or end <= start:
            raise ValueError("Nonempty corrected cue times are invalid; no automatic repair")
        if duration is not None and end > duration + 0.001:
            raise ValueError("Nonempty corrected cue exceeds clip; no automatic repair")


def _scope(sample_id: str) -> dict:
    singing = sample_id in {"groundhog-day-01", "groundhog-day-03"}
    return {
        "audio_review_basis": "Operator independently reviewed the supplied correction export against audio",
        "verbatim_completeness_confirmed": False,
        "scope": "human-reviewed subtitle dialogue; complete verbatim coverage unconfirmed",
        "singing_coverage": "unresolved" if singing else "not independently certified",
        "music_annotation_policy": "Retained exactly; no candidate interval exclusion or hallucination classification",
        "all_vocal_content_wer_verified": False,
    }


def _translation_preparation(samples: list[dict], rows: list[dict]) -> dict:
    by_id = {row["sample_id"]: row for row in rows}
    scenes = []
    for sample in samples:
        source = by_id[sample["sample_id"]]["reference"]
        manifest_path = _checked_identity(
            {"path": sample["sample_manifest"], "sha256": sample["sample_manifest_sha256"]},
            "Sample manifest",
        )
        manifest = read_json(manifest_path)
        if manifest.get("split") != "development":
            raise ValueError("Translation preparation refuses holdout artifacts")
        sample_dir = Path(sample["sample_directory"]).resolve(strict=True)
        bg = manifest.get("artifacts", {}).get("reference_bg")
        if not isinstance(bg, dict):
            raise TypeError("Expected explicitly recorded Bulgarian reference artifact")
        bg_path = (sample_dir / bg["path"]).resolve(strict=True)
        if not bg_path.is_relative_to(sample_dir):
            raise ValueError("Bulgarian reference path escapes its sample directory")
        _checked_identity({"path": str(bg_path), "sha256": bg["sha256"]}, "Bulgarian reference")
        bg_reference = read_json(bg_path)
        if bg_reference.get("kind") != "reference" or bg_reference.get("language") != "bg":
            raise ValueError("Expected Bulgarian evaluation reference")
        original_alignment = manifest.get("artifacts", {}).get("alignment")
        alignment_identity = None
        if isinstance(original_alignment, dict):
            alignment_path = (sample_dir / original_alignment["path"]).resolve(strict=True)
            if not alignment_path.is_relative_to(sample_dir):
                raise ValueError("Original subtitle alignment path escapes its sample directory")
            _checked_identity(
                {"path": str(alignment_path), "sha256": original_alignment["sha256"]},
                "Original subtitle alignment",
            )
            alignment_identity = _identity(alignment_path)
        scenes.append(
            {
                "sample_id": sample["sample_id"],
                "split": "development",
                "english_source": source,
                "english_source_eligible": source["quality_tier"]
                in {"human_reviewed_subtitle", "verified_verbatim"},
                "eligibility_note": "Quality-tier eligibility only; scene readiness also requires scope confirmation",
                "proposed_translation_scene": sample["sample_id"]
                not in {"groundhog-day-01", "groundhog-day-03"},
                "scope_confirmation_required": sample["sample_id"]
                in {"groundhog-day-01", "groundhog-day-03"},
                "bulgarian_evaluation_reference": {
                    **_identity(bg_path),
                    "quality_tier": bg_reference["quality_tier"],
                    "stream": bg_reference.get("provenance", {}).get("stream"),
                },
                "manual_bulgarian_review_required": [
                    "Listen and check translation meaning, contractions, names, terminology, idioms, omissions and subtitle condensation against reviewed English and audio context",
                    "Check cue timing, boundary coverage and many-to-many English/Bulgarian correspondence",
                    "Record corrections and quality declaration in a separate immutable reference revision",
                ],
                "original_subtitle_alignment": alignment_identity,
                "original_alignment_status": "Embedded English/Bulgarian provenance only; not validated correspondence for revised English cues",
                "scope": _scope(sample["sample_id"])
                if sample["sample_id"] != "groundhog-day-02"
                else {
                    "scope": "Preserved existing verified-verbatim declaration and disputed wording"
                },
            }
        )
    return {
        "schema_version": 1,
        "kind": "translation_evaluation_preparation",
        "scenes": scenes,
        "status": "prepared_inventory_only_no_inference_inputs_exported",
        "inference_input_contract": {
            "allowed": "A future dedicated export containing only the selected reviewed English source text and its identity",
            "forbidden": "Bulgarian references, evaluation reports, correction-export directories and reference parent mounts",
        },
        "evaluation_contract": "Bulgarian references are evaluation-only and require independent manual review before strong accuracy claims",
        "execution": "No translation, model loading or inference input export performed",
    }


def register_references(
    plan_path: Path, selection_path: Path, manual_root: Path, output_root: Path
) -> Path:
    """Create one new registration directory; no existing artifact is replaced."""
    plan = validate_plan(plan_path)
    frozen_selection = _checked_identity(plan["selection"], "Frozen selection")
    if selection_path.resolve(strict=True) != frozen_selection:
        raise ValueError("Use the exact selection bound by the original inference plan")
    selection = read_json(selection_path)
    if selection.get("kind") != "asr_selection":
        raise ValueError("Expected original ASR selection")
    samples = [sample for sample in selection["samples"] if sample.get("split") == "development"]
    ids = [sample["sample_id"] for sample in samples]
    if len(ids) != len(set(ids)) or set(ids) != {job["sample_id"] for job in plan["jobs"]}:
        raise ValueError("Development selection must exactly match frozen inference-plan samples")
    manual_root = manual_root.resolve(strict=True)
    expected_exports = {
        f"{sample['sample_id']}.corrections.v1.json"
        for sample in samples
        if sample.get("reference_quality_tier") != "verified_verbatim"
    }
    supplied = {path.name for path in manual_root.glob("*.corrections.v1.json")}
    if supplied != expected_exports:
        raise ValueError(
            "Correction exports must exactly match previously unverified development references"
        )
    run_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    output = output_root.resolve() / f"registration-{run_id}"
    if output.is_relative_to(manual_root):
        raise ValueError("Registration outputs must stay outside supplied correction storage")
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "schema_version": 1,
        "kind": "reviewed_reference_registration",
        "created_at": utc_now(),
        "status": "blocked",
        "inference_plan": {**_identity(plan_path), "plan_id": plan["plan_id"]},
        "original_selection": _identity(selection_path),
        "registration_implementation": _identity(Path(__file__)),
        "review_implementation": _identity(Path(__file__).with_name("dataset.py")),
        "references": [],
        "issues": [],
        "limitations": [
            "Human review against audio does not establish complete verbatim coverage",
            "Groundhog Day 01/03 singing and all-vocal-content coverage remain unresolved",
            "Existing Groundhog Day 02 verbatim declaration and documented wording dispute remain unchanged",
        ],
        "preserved_groundhog_day_02_dispute": {
            "wording": "'ate fudge' versus 'hate fudge'",
            "status": "Preserved documented dispute; no text or quality declaration changed",
            "documentation": "docs/overlap-reconciliation.md",
        },
    }
    try:
        prepared = []
        for sample in samples:
            parent_path = _checked_identity(
                {"path": sample["reference_path"], "sha256": sample["reference_sha256"]},
                f"{sample['sample_id']} parent reference",
            )
            reference = read_json(parent_path)
            if reference.get("kind") != "reference" or reference.get("language") != "en":
                raise ValueError("Expected an English reference")
            if (reference.get("input_identity") or {}).get("audio_sha256") != sample[
                "audio_sha256"
            ]:
                raise ValueError("Parent reference audio identity differs from frozen selection")
            if reference.get("quality_tier") != sample.get("reference_quality_tier"):
                raise ValueError("Parent reference quality tier differs from frozen selection")
            row = {
                "sample_id": sample["sample_id"],
                "original_reference": {
                    **_identity(parent_path),
                    "quality_tier": reference["quality_tier"],
                },
            }
            if reference["quality_tier"] == "verified_verbatim":
                row.update(
                    reference=copy.deepcopy(row["original_reference"]),
                    status="preserved_existing_verbatim",
                )
                prepared.append((sample, row, None, None))
                continue
            correction_path = manual_root / f"{sample['sample_id']}.corrections.v1.json"
            correction = read_json(correction_path)
            if correction.get("parent_reference_sha256") != sample["reference_sha256"]:
                raise ValueError(
                    f"{sample['sample_id']} correction parent SHA does not match exact frozen reference"
                )
            derived, cleanup = derive_corrections(correction, reference)
            _validate_retained(derived, reference)
            source_identity = _identity(correction_path)
            derived["source_correction"] = source_identity
            row.update(
                source_correction=source_identity,
                cleanup={
                    "removed_segment_count": len(cleanup),
                    "removed_segments": cleanup,
                    "duplicate_view_effects": derived["structural_cleanup"][
                        "duplicate_view_effects"
                    ],
                },
                status="registered_human_reviewed_subtitle",
                scope=_scope(sample["sample_id"]),
            )
            prepared.append((sample, row, parent_path, derived))
        # All nonempty timings and exact parent identities are validated before
        # publishing any derived reference or selection.
        revised_selection = copy.deepcopy(selection)
        revised_by_id = {sample["sample_id"]: sample for sample in revised_selection["samples"]}
        for sample, row, parent_path, derived in prepared:
            if derived is not None:
                derived_path = (
                    output
                    / "normalized-corrections"
                    / f"{sample['sample_id']}.corrections.derived.v1.json"
                )
                _new_json(derived_path, derived)
                reference_path = (
                    output / "references" / f"{sample['sample_id']}.en.reviewed.v1.json"
                )
                notes = (
                    "Operator independently reviewed this correction export against audio. "
                    "Complete verbatim coverage is unconfirmed; declare human-reviewed subtitle only. "
                    "Only whitespace-only cue records were removed as documented structural cleanup. "
                    "Nonempty text, punctuation, spelling, repetitions, times and order were retained. "
                    + (
                        "Music annotations retained; singing coverage and all-vocal-content WER remain unresolved."
                        if sample["sample_id"] in {"groundhog-day-01", "groundhog-day-03"}
                        else ""
                    )
                )
                review_reference(
                    parent_path,
                    reference_path,
                    "human_reviewed_subtitle",
                    "Operator (Phase2.1 supplied exports)",
                    notes,
                    derived_path,
                    audio_checked=True,
                )
                reviewed = read_json(reference_path)
                # Existing review infrastructure validates the same values and
                # stores float timestamps. Python numeric equality proves no
                # temporal/text/order change; derived exports retain exact JSON values.
                expected = [
                    {key: segment[key] for key in ("start", "end", "text")}
                    for segment in derived["segments"]
                ]
                if reviewed["segments"] != expected:
                    raise ValueError("Review infrastructure changed nonempty segment values")
                row.update(
                    derived_correction=_identity(derived_path),
                    reference={
                        **_identity(reference_path),
                        "quality_tier": "human_reviewed_subtitle",
                    },
                )
            updated = revised_by_id[sample["sample_id"]]
            updated.update(
                original_reference_path=sample["reference_path"],
                original_reference_sha256=sample["reference_sha256"],
                original_reference_quality_tier=sample["reference_quality_tier"],
                reference_path=row["reference"]["path"],
                reference_sha256=row["reference"]["sha256"],
                reference_revision_sha256=row["reference"]["sha256"],
                reference_revision=Path(row["reference"]["path"]).name,
                reference_quality_tier=row["reference"]["quality_tier"],
            )
            report["references"].append(row)
        revised_selection.update(
            parent_selection_path=str(selection_path.resolve()),
            parent_selection_sha256=sha256_file(selection_path),
            inference_plan=report["inference_plan"],
            revised_at=utc_now(),
            selection_id=f"{selection.get('selection_id', 'asr-selection')}-reviewed-{run_id}",
            status="registered_human_reviewed_pending_final_declaration",
            reference_binding_policy="Evaluation-only revision; original inference job bindings remain unchanged",
        )
        selection_output = output / "selection.json"
        _new_json(selection_output, revised_selection)
        report["selection"] = _identity(selection_output)
        translation = _translation_preparation(samples, report["references"])
        translation_path = output / "translation-preparation.json"
        _new_json(translation_path, translation)
        report["translation_preparation"] = _identity(translation_path)
        report.update(
            status="complete",
            summary={
                "development_references": len(report["references"]),
                "new_human_reviewed_subtitles": len(expected_exports),
                "preserved_verified_verbatim": len(samples) - len(expected_exports),
                "removed_whitespace_only_segment_records": sum(
                    row.get("cleanup", {}).get("removed_segment_count", 0)
                    for row in report["references"]
                ),
            },
        )
    except (ValueError, OSError, KeyError, TypeError) as error:
        report["issues"].append({"type": type(error).__name__, "message": str(error)})
    report_path = output / "report.json"
    _new_json(report_path, report)
    return report_path
