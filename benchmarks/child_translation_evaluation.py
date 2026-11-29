"""Explicit evaluation-only inheritance of a registered Bulgarian reference cohort.

Only the declared refinement child may reuse its parent's references. English
copies are compared by bytes after their distinct paths and manifests are checked;
this never relaxes the normal exact-path binding of candidates or reference files.
"""

from __future__ import annotations

from pathlib import Path

from .artifacts import file_identity, read_json, sha256_file
from .prepared_translation_evaluation import _english_lineage, _same_identity, _verified
from .translation_execution import _plan, _prepared_job
from .translation_preparation import CONDITIONS as PARENT_CONDITIONS
from .translation_preparation import SCENES
from .translation_refinement import CONDITIONS, VERSION


def _indexed(records: list[dict], label: str) -> dict[str, dict]:
    result = {row["sample_id"]: row for row in records}
    if len(result) != len(records) or set(result) != set(SCENES):
        raise ValueError(f"{label} must identify the exact five development scenes")
    return result


def _manifest_input(plan_path: Path, identity: dict, label: str) -> Path:
    path = _verified(identity, label)
    if not path.is_relative_to(plan_path.parent):
        raise ValueError(f"{label} must stay within its immutable preparation")
    manifest = read_json(plan_path.parent / "manifest.json")
    if manifest["files"].get(str(path.relative_to(plan_path.parent))) != identity["sha256"]:
        raise ValueError(f"{label} differs from its preparation manifest")
    return path


def _matrix(plan: dict, conditions: tuple, label: str) -> None:
    expected = {(sample, condition, backend, strategy)
                for sample in SCENES for condition, backend, strategy in conditions}
    actual = {(job["sample_id"], job["condition"], job["backend"], job["strategy"])
              for job in plan["jobs"]}
    if len(plan["jobs"]) != len(expected) or actual != expected:
        raise ValueError(f"{label} condition/model/strategy matrix differs from the declared design")
    for job in plan["jobs"]:
        if job["job_id"] != f"{job['sample_id']}--{job['condition']}":
            raise ValueError(f"{label} job identity differs from its scene and condition")
        _prepared_job(plan, job)


def bind_child_reference_cohort(
    plan_path: Path, parent_plan_path: Path, cohort_path: Path, cohort: dict,
) -> dict:
    """Verify the full parent/child/cohort chain before scoring any child candidate.

    ``cohort`` must be the validated result of ``read_ai_assisted_cohort``; its
    exact document identity is checked here as well. No reference text is copied.
    Actual completed run/model/config binding remains mandatory in the evaluator.
    """
    plan_path, parent_plan_path, cohort_path = (
        path.resolve(strict=True) for path in (plan_path, parent_plan_path, cohort_path)
    )
    child, child_identity = _plan(plan_path)
    parent, parent_identity = _plan(parent_plan_path)
    if cohort != read_json(cohort_path):
        raise ValueError("Reference cohort document differs from its exact saved identity")
    if child.get("preparation_version") != VERSION or parent.get("preparation_version"):
        raise ValueError("Only the declared refinement child of the original preparation is supported")
    _same_identity(child["parent_preparation"], parent_identity, "Exact parent preparation")
    _same_identity(cohort["plan"], parent_identity, "Original Bulgarian reference cohort preparation")
    child_manifest = read_json(plan_path.parent / "manifest.json")
    _same_identity(child_manifest["parent_preparation"], parent_identity, "Child manifest parent")
    for key in ("inventory", "selection", "registration"):
        _same_identity(child[key], parent[key], f"Parent/child English {key}")
    if child.get("guards") != parent.get("guards"):
        raise ValueError("Child resource/reference isolation guards differ from the parent")
    if child.get("design", {}).get("conditions") != [
        {"condition": condition, "backend": backend, "strategy": strategy}
        for condition, backend, strategy in CONDITIONS
    ]:
        raise ValueError("Child declared condition design mismatch")
    _matrix(parent, PARENT_CONDITIONS, "Parent")
    _matrix(child, CONDITIONS, "Child")
    originals = _indexed(parent["scenes"], "Parent")
    scenes = _indexed(child["scenes"], "Child")
    references = _indexed(cohort["references"], "Reference cohort")
    bindings = []
    for sample_id in SCENES:
        original, scene, reference = originals[sample_id], scenes[sample_id], references[sample_id]
        if any(row.get("split") != "development" for row in (original, scene, reference)):
            raise ValueError("Child reference inheritance is restricted to development samples")
        _same_identity(reference["transcript"], original["transcript"], "Cohort parent English transcript")
        _same_identity(reference["english_source"], original["english_source"], "Cohort reviewed English source")
        _same_identity(scene["english_source"], original["english_source"], "Child reviewed English source")
        parent_source = _manifest_input(parent_plan_path, original["transcript"], "Parent English transcript")
        child_source = _manifest_input(plan_path, scene["transcript"], "Child English transcript")
        if (scene["transcript"]["sha256"] != original["transcript"]["sha256"]
                or child_source.read_bytes() != parent_source.read_bytes()):
            raise ValueError("Child English transcript bytes differ from the parent")
        parent_lineage = _english_lineage(parent, {"sample_id": sample_id}, read_json(parent_source))
        child_lineage = _english_lineage(child, {"sample_id": sample_id}, read_json(child_source))
        if child_lineage != parent_lineage or reference["input_identity"] != child_lineage["input_identity"]:
            raise ValueError("Child/parent/cohort audio/media/stream/interval lineage mismatch")
        if scene.get("quality_tier") != original.get("quality_tier"):
            raise ValueError("Child English quality tier differs from the parent")
        if set(reference["frozen_units"]) != set(original["frozen_units"]):
            raise ValueError("Cohort parent frozen strategy identities differ")
        for strategy, identity in original["frozen_units"].items():
            _same_identity(reference["frozen_units"][strategy], identity, "Cohort parent frozen units")
            _manifest_input(parent_plan_path, identity, "Parent frozen units")
        if set(scene["frozen_units"]) != {"segments", "bounded"}:
            raise ValueError("Child frozen strategy set differs from the refinement design")
        for identity in scene["frozen_units"].values():
            _manifest_input(plan_path, identity, "Child frozen units")
        if scene["frozen_units"]["segments"]["sha256"] != original["frozen_units"]["segments"]["sha256"]:
            raise ValueError("Child independent segments differ from the original frozen segments")
        # The reference objects remain at their registered paths. Their text is
        # neither projected into English inputs nor replicated for the child.
        for key in ("original_reference", "reference"):
            _verified(reference[key], "Original registered Bulgarian reference")
        bindings.append({
            "sample_id": sample_id, "parent_transcript": original["transcript"],
            "child_transcript": scene["transcript"], "english_lineage": child_lineage,
            "child_frozen_units": scene["frozen_units"],
            "original_reference": reference["original_reference"],
            "ai_assisted_reference": reference["reference"],
            "copy_policy": "Distinct manifest-bound English paths; identical original transcript bytes only",
        })
    for backend, model in child["models"].items():
        original_model = parent["models"][backend]
        for key in ("image_id", "entrypoint", "model_path", "historical_model_identity"):
            if model.get(key) != original_model.get(key):
                raise ValueError(f"Child model/image identity differs from the parent: {backend}/{key}")
    return {
        "schema_version": 1, "kind": "child_translation_reference_binding", "status": "complete",
        "child_preparation": child_identity, "parent_preparation": parent_identity,
        "child_manifest": file_identity(plan_path.parent / "manifest.json"),
        "parent_manifest": file_identity(parent_plan_path.parent / "manifest.json"),
        "reference_cohort": file_identity(cohort_path),
        "reference_cohort_manifest": file_identity(cohort_path.parent / "manifest.json"),
        "scenes": bindings, "references_copied": False,
        "inference_performed": False, "implementation_sha256": sha256_file(Path(__file__)),
        "candidate_validation": "Every completed candidate still requires exact prepared-run/configuration/model binding",
    }
