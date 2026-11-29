"""Evaluation-only identity binding for immutable English translation preparation.

The bind-only path opens English artifacts and metadata, never Bulgarian references,
corrections, model assets, audio or media. It does not execute or regroup anything.
"""

from __future__ import annotations

import copy
from pathlib import Path

from .artifacts import artifact_path, file_identity, read_json, sha256_file
from .frozen_translation import read_frozen_units
from .phase1_evaluation import _check_identity

_REVIEWED_TIERS = {"human_reviewed_subtitle", "verified_verbatim"}


def _one(records: list, key: str, value: str) -> dict:
    matches = [record for record in records if record.get(key) == value]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {key}={value}")
    return matches[0]


def _verified(identity: dict, label: str) -> Path:
    path = Path(identity["path"]).resolve(strict=True)
    if not identity.get("sha256") or sha256_file(path) != identity["sha256"]:
        raise ValueError(f"{label} SHA256 mismatch")
    return path


def _same_identity(first: dict, second: dict, label: str) -> None:
    if (
        first.get("sha256") != second.get("sha256")
        or Path(first.get("path", "")).resolve() != Path(second.get("path", "")).resolve()
    ):
        raise ValueError(f"{label} identity mismatch")


def _flag(command: list[str], name: str) -> str:
    if command.count(name) != 1:
        raise ValueError(f"Prepared command must identify one {name}")
    return command[command.index(name) + 1]


def _expected_spec(job: dict) -> dict:
    """Read frozen command values, rather than today's parser defaults."""
    command = job["future_command_argv"]
    spec = {
        "backend": _flag(command, "--backend"),
        "model_path": _flag(command, "--model-path"),
        "device": "cuda",
        "model_note": _flag(command, "--model-note"),
        "min_free_vram_mib": int(_flag(command, "--min-free-vram-mib")),
        "frozen_units": _flag(command, "--frozen-units"),
        "frozen_units_sha256": _flag(command, "--frozen-units-sha256"),
        "targets": _flag(command, "--targets").split(","),
        "strategy": _flag(command, "--strategy"),
        "route": _flag(command, "--route"),
        "max_chars": int(_flag(command, "--max-chars")),
        "block_seconds": float(_flag(command, "--block-seconds")),
        "gap_seconds": float(_flag(command, "--gap-seconds")),
        "context_units": int(_flag(command, "--context-units")),
        "max_new_tokens": int(_flag(command, "--max-new-tokens")),
        "nllb_max_length": int(_flag(command, "--nllb-max-length")),
        "repetition_penalty": float(_flag(command, "--repetition-penalty")),
        "protected_terms": None,
        "task": "translate",
    }
    if "--context-output" in command:
        spec["context_output"] = _flag(command, "--context-output")
    if job.get("strategy") == "bounded":
        spec.update(min_chars=int(_flag(command, "--min-chars")),
                    target_chars=int(_flag(command, "--target-chars")))
    for key in ("backend", "strategy", "route"):
        if job.get(key) != spec[key]:
            raise ValueError(f"Prepared job and command disagree: {key}")
    if spec["targets"] != [job["target_language"]]:
        raise ValueError("Prepared target identity mismatch")
    if spec["frozen_units_sha256"] != job["frozen_units"]["sha256"]:
        raise ValueError("Prepared command identifies different frozen units")
    return spec


def _english_lineage(plan: dict, job: dict, transcript: dict) -> dict:
    inventory_path = _verified(plan["inventory"], "Translation inventory")
    selection_path = _verified(plan["selection"], "Reviewed selection")
    registration_path = _verified(plan["registration"], "English registration")
    inventory, selection, registration = (
        read_json(inventory_path),
        read_json(selection_path),
        read_json(registration_path),
    )
    if (
        registration.get("kind") != "reviewed_reference_registration"
        or registration.get("status") != "complete"
        or inventory.get("kind") != "translation_evaluation_preparation"
        or selection.get("kind") != "asr_selection"
    ):
        raise ValueError("Expected completed English registration and registered metadata")
    _same_identity(registration["selection"], plan["selection"], "Registered selection")
    _same_identity(
        registration["translation_preparation"], plan["inventory"], "Registered inventory"
    )
    scene = _one(plan["scenes"], "sample_id", job["sample_id"])
    sample = _one(selection["samples"], "sample_id", job["sample_id"])
    original = _one(inventory["scenes"], "sample_id", job["sample_id"])
    registered = _one(registration["references"], "sample_id", job["sample_id"])
    if any(record.get("split") != "development" for record in (scene, sample, original)):
        raise ValueError("Only explicitly prepared development samples may be bound")
    if not original.get("english_source_eligible") or original.get("scope_confirmation_required"):
        raise ValueError("English source scope is not eligible")
    source_identity = scene["english_source"]
    selected_reference = {"path": sample["reference_path"], "sha256": sample["reference_sha256"]}
    for identity in (selected_reference, original["english_source"], registered["reference"]):
        _same_identity(source_identity, identity, "Original reviewed English source")
    source_path = _verified(source_identity, "Original reviewed English source")
    reference = read_json(source_path)
    tier = reference.get("quality_tier")
    if (
        reference.get("kind") != "reference"
        or reference.get("language") != "en"
        or tier not in _REVIEWED_TIERS
        or any(
            value != tier
            for value in (
                transcript.get("source_quality_tier"),
                scene.get("quality_tier"),
                sample.get("reference_quality_tier"),
                original["english_source"].get("quality_tier"),
                registered["reference"].get("quality_tier"),
            )
        )
    ):
        raise ValueError("English reviewed source language/quality declaration mismatch")
    if transcript.get("source_identity", {}).get("sha256") != source_identity["sha256"]:
        raise ValueError("Prepared transcript identifies a different reviewed English source")
    expected_segments = [
        {key: copy.deepcopy(segment[key]) for key in ("start", "end", "text")}
        for segment in reference["segments"]
    ]
    if transcript.get("segments") != expected_segments or transcript.get("text") != " ".join(
        segment["text"] for segment in expected_segments
    ):
        raise ValueError("Prepared English text/timing differs from its reviewed source")
    new_revision = registered["reference"]["sha256"] != registered["original_reference"]["sha256"]
    if (
        new_revision
        and reference.get("parent_reference_sha256") != registered["original_reference"]["sha256"]
    ):
        raise ValueError("Reviewed English parent differs from registration")
    sample_manifest_identity = {
        "path": sample["sample_manifest"],
        "sha256": sample["sample_manifest_sha256"],
    }
    sample_path = _verified(sample_manifest_identity, "Source sample manifest")
    manifest = read_json(sample_path)
    if (
        manifest.get("kind") != "dataset_sample"
        or manifest.get("status") != "complete"
        or manifest.get("sample_id") != job["sample_id"]
        or manifest.get("split") != "development"
    ):
        raise ValueError("English source has incompatible sample lineage")
    audio = manifest["artifacts"]["audio"]
    selected = manifest["selection"]
    if (
        sample["audio_sha256"] != scene["audio_sha256"]
        or sample["audio_sha256"] != audio["sha256"]
        or sample["media_identity"]["sha256"] != manifest["media"]["sha256"]
        or sample["audio_stream"] != manifest["streams"]["audio"]["index"]
        or sample["start_seconds"] != selected["start_seconds"]
        or sample["duration_seconds"] != selected["duration_seconds"]
        or audio["source_offset_seconds"] != selected["start_seconds"]
    ):
        raise ValueError("Reviewed English audio/media/stream/interval lineage mismatch")
    identity = {
        "audio_sha256": audio["sha256"],
        "media_sha256": manifest["media"]["sha256"],
        "selected_stream_index": manifest["streams"]["audio"]["index"],
        "clip_start_seconds": selected["start_seconds"],
        "clip_duration_seconds": selected["duration_seconds"],
        "source_offset_seconds": audio["source_offset_seconds"],
    }
    if not reference.get("input_identity", {}).get("audio_sha256"):
        raise ValueError("Reviewed English reference must identify its extracted audio")
    _check_identity(reference, identity)
    return {
        "inventory": plan["inventory"],
        "selection": plan["selection"],
        "registration": plan["registration"],
        "reviewed_english_source": source_identity,
        "sample_manifest": sample_manifest_identity,
        "input_identity": identity,
        "reference_quality_tier": tier,
        "audio_verification": "Immutable sample-manifest lineage; media/audio not reopened",
    }


def _validate_outputs(document: dict, units: list[dict], job: dict) -> None:
    if (
        document.get("kind") != "translation"
        or document.get("language") != "bg"
        or document.get("source_language") != "en"
        or document.get("source_transcript_sha256") != job["transcript"]["sha256"]
        or document.get("input_provenance") != "manually_corrected"
        or any(document.get(key) != job[key] for key in ("strategy", "route"))
        or document.get("method") != job["backend"]
    ):
        raise ValueError("Candidate translation source/model/strategy identity mismatch")
    outputs = document.get("units")
    if not isinstance(outputs, list) or len(outputs) != len(units):
        raise ValueError("Candidate must contain exactly one output per frozen source unit")
    for output, unit in zip(outputs, units, strict=True):
        expected = {
            "unit_id": unit["unit_id"],
            "source_ids": unit["source_ids"],
            "start": unit["start"],
            "end": unit["end"],
            "source_text": unit["text"],
            "source_ownership": {
                key: unit[key]
                for key in ("owned_char_span", "source_spans", "recognition_unit_ids", "timing")
                if key in unit
            },
        }
        if any(output.get(key) != value for key, value in expected.items()):
            raise ValueError("Candidate source-unit order or ownership differs from frozen input")
        if (
            output.get("error")
            or not isinstance(output.get("text"), str)
            or not output["text"].strip()
        ):
            raise ValueError("Missing, failed or empty translation unit")
        if not isinstance(output.get("raw_output"), str):
            raise TypeError("Candidate must preserve original raw output text")


def bind_prepared_translation(plan_path: Path, job_id: str, run_dir: Path) -> dict:
    """Verify an explicitly named saved run without reading Bulgarian references.

    Invalid or incomplete identities raise. Returned projection metadata is for
    evaluation only and must never be copied into inference inputs.
    """
    plan_path, run_dir = plan_path.resolve(strict=True), run_dir.resolve(strict=True)
    plan, prepared_manifest = read_json(plan_path), read_json(plan_path.parent / "manifest.json")
    if (
        plan.get("kind") != "translation_benchmark_preparation"
        or plan.get("status") != "prepared_no_inference"
        or prepared_manifest.get("kind") != "translation_preparation_manifest"
        or prepared_manifest.get("files", {}).get(plan_path.name) != sha256_file(plan_path)
    ):
        raise ValueError("Immutable translation preparation report/manifest mismatch")
    job = _one(plan["jobs"], "job_id", job_id)
    scene = _one(plan["scenes"], "sample_id", job["sample_id"])
    _same_identity(job["transcript"], scene["transcript"], "Prepared transcript")
    _same_identity(job["frozen_units"], scene["frozen_units"][job["strategy"]], "Frozen units")
    for label, identity in (
        ("Prepared transcript", job["transcript"]),
        ("Frozen units", job["frozen_units"]),
    ):
        path = _verified(identity, label)
        if not path.is_relative_to(plan_path.parent):
            raise ValueError("Prepared English input must remain in its immutable preparation")
        relative = str(path.relative_to(plan_path.parent))
        if prepared_manifest["files"].get(relative) != identity["sha256"]:
            raise ValueError(f"{label} differs from preparation manifest")
    transcript_path, frozen_path = (
        Path(job["transcript"]["path"]),
        Path(job["frozen_units"]["path"]),
    )
    spec = _expected_spec(job)
    units = read_frozen_units(frozen_path, transcript_path, spec)
    if len(units) != scene["unit_counts"][job["strategy"]]:
        raise ValueError("Frozen unit count differs from prepared scene")
    transcript = read_json(transcript_path)
    if transcript.get("sample_id") != job["sample_id"]:
        raise ValueError("Prepared English transcript sample identity mismatch")
    lineage = _english_lineage(plan, job, transcript)
    request, manifest = read_json(run_dir / "request.json"), read_json(run_dir / "manifest.json")
    if (
        manifest.get("kind") != "run"
        or manifest.get("mode") != "experiment-translate"
        or manifest.get("status") != "complete"
        or manifest.get("error")
        or manifest.get("run_id") != run_dir.name
        or request.get("mode") != "experiment-translate"
        or request.get("allow_download") is not False
        or request.get("experiment") != spec
        or manifest.get("configuration") != spec
        or request.get("source") != _flag(job["future_command_argv"], "--transcript")
        or manifest.get("input", {}).get("sha256") != job["transcript"]["sha256"]
        or manifest.get("input", {}).get("path") != request.get("source")
    ):
        raise ValueError("Run request/configuration/source identity differs from the prepared job")
    artifact = manifest["artifacts"]
    copied_source = artifact_path(run_dir, artifact["translation_input"])
    copied_units = artifact_path(run_dir, artifact["units"])
    if (
        sha256_file(copied_source) != job["transcript"]["sha256"]
        or sha256_file(copied_units) != job["frozen_units"]["sha256"]
    ):
        raise ValueError("Saved inference source/unit copies differ from prepared inputs")
    frozen_identity = manifest.get("frozen_translation_units", {})
    if (
        frozen_identity.get("sha256") != job["frozen_units"]["sha256"]
        or frozen_identity.get("path") != spec["frozen_units"]
        or frozen_identity.get("regrouped") is not False
        or artifact_path(run_dir, frozen_identity["copied_artifact"]) != copied_units
    ):
        raise ValueError("Run frozen-unit identity or no-regrouping evidence mismatch")
    model, expected_model = manifest["models"][job["backend"]], plan["models"][job["backend"]]
    historical_model = expected_model["historical_model_identity"]
    if any(
        model.get(key) != historical_model.get(key)
        for key in ("backend", "files", "repository", "revision")
    ):
        raise ValueError("Runtime model fingerprint differs from the prepared model identity")
    if model.get("local_path") != spec["model_path"]:
        raise ValueError("Runtime model path differs from the prepared mount")
    if set(artifact["translations"]) != {job["target_language"]}:
        raise ValueError("Run translations differ from the prepared target set")
    candidate_path = artifact_path(run_dir, artifact["translations"][job["target_language"]])
    _validate_outputs(read_json(candidate_path), units, job)
    return {
        "schema_version": 1,
        "kind": "prepared_translation_evaluation_binding",
        "status": "complete",
        "plan": file_identity(plan_path),
        "preparation_manifest": file_identity(plan_path.parent / "manifest.json"),
        "job_id": job_id,
        "sample_id": job["sample_id"],
        "condition": job["condition"],
        "run_id": manifest["run_id"],
        "run_manifest": file_identity(run_dir / "manifest.json"),
        "request": file_identity(run_dir / "request.json"),
        "candidate": file_identity(candidate_path),
        "transcript": job["transcript"],
        "frozen_units": job["frozen_units"],
        "copied_transcript": file_identity(copied_source),
        "copied_units": file_identity(copied_units),
        "unit_count": len(units),
        "configuration": copy.deepcopy(spec),
        "english_lineage": lineage,
        "model": {
            "backend": job["backend"],
            "files": copy.deepcopy(model["files"]),
            "repository": model.get("repository"),
            "revision": model.get("revision"),
            "observed_settings": copy.deepcopy(model.get("observed_settings")),
            "planned_image_id": expected_model["image_id"],
            "actual_image_id": None,
            "actual_image_reason": "Worker artifacts do not prove Docker image identity; use the separate execution receipt",
        },
        "reference_access": "No Bulgarian reference/correction files opened, hashed, statted or mounted",
        "semantic_evaluation": "Not performed; identity and output completeness only",
        "adapter_sha256": sha256_file(Path(__file__)),
    }


def evaluate_prepared_translation(
    plan_path: Path, job_id: str, run_dir: Path, reference_path: Path
) -> dict:
    """Later, explicitly reference-backed CPU scoring outside inference containers."""
    from .reference_evaluation import evaluate_candidate

    binding = bind_prepared_translation(plan_path, job_id, run_dir)
    return evaluate_candidate(
        Path(binding["candidate"]["path"]),
        reference_path,
        "translation-only",
        source_path=Path(binding["transcript"]["path"]),
        run_dir=run_dir,
        prepared_plan_path=plan_path,
        prepared_job_id=job_id,
    )
