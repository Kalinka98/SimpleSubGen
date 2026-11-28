"""Separate execution, format and review eligibility without claiming accuracy."""

from __future__ import annotations

from .artifacts import artifact_path, read_json
from .screening import screen_output


def assess_output(document: dict, *, task: str, source: str = "") -> dict:
    units = document.get("units") if task == "translate" else None
    rows = units if isinstance(units, list) else [document]
    findings, structural = [], True
    for index, row in enumerate(rows):
        if not isinstance(row, dict):
            structural = False
            findings.append({"unit": index, "code": "invalid_unit"})
            continue
        text = row.get("text")
        if text is None and isinstance(row.get("segments"), list):
            text = " ".join(s.get("text", "") for s in row["segments"])
        if not isinstance(text, str) or row.get("error"):
            structural = False
            findings.append({"unit": index, "code": "invalid_or_failed_output"})
            continue
        screening = screen_output(
            row.get("source_text", source), text, generation=row.get("generation")
        )
        for flag in screening["signals"]:
            if flag["code"] in {
                "empty_output",
                "repeated_word",
                "repeated_phrase",
                "output_token_limit",
                "invalid_structured_output",
            }:
                findings.append({"unit": index, **flag})
        if not text.strip():
            findings.append(
                {
                    "unit": index,
                    "code": "empty_candidate",
                    "note": "Silence can legitimately have no transcript; review audio",
                }
            )
    if task == "translate" and not rows:
        structural = False
        findings.append({"code": "missing_translation_units"})
    verification = document.get("mode") == "verify-av"
    blocked = not structural or bool(findings) or verification
    return {
        "structurally_valid": structural,
        "functionally_usable": False if blocked else None,
        "functional_status": "blocked_for_automatic_use" if blocked else "requires_review",
        "findings": findings,
        "reason": (
            "Verification prose has no validated correction mapping; independent review required"
            if verification
            else "Observed format/generation defects require review"
            if blocked
            else "No blocking screen detected; functional quality remains unverified"
        ),
        "semantic_accuracy": None,
        "semantic_accuracy_reason": "Heuristic screening is not independent accuracy evidence",
    }


def assess_run(directory, manifest: dict) -> dict:
    """Read saved outputs, including legacy runs, without rewriting any artifact."""
    task = (manifest.get("experiment") or {}).get("task")
    artifacts = manifest.get("artifacts") or {}
    paths = (
        dict(artifacts.get("translations") or {})
        if task == "translate"
        else {key: artifacts[key] for key in ("transcript", "audiovisual") if artifacts.get(key)}
    )
    outputs = {}
    for name, relative in paths.items():
        try:
            outputs[name] = assess_output(read_json(artifact_path(directory, relative)), task=task)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            outputs[name] = {
                "structurally_valid": False,
                "functionally_usable": False,
                "reason": str(exc),
            }
    exit_code = manifest.get("worker_exit_code")
    return {
        "process_success": exit_code == 0 if exit_code is not None else None,
        "process_success_reason": None if exit_code is not None else "No worker exit code recorded",
        "execution_status": manifest.get("status"),
        "outputs": outputs,
        "note": "Execution completion, output structure and functional quality are separate",
    }
