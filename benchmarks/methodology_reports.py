"""Paired, versioned evaluation of saved development ASR candidates on CPU.

This module never invokes inference or reconciliation. Existing scores remain
historical evidence; each export independently checks their reproducibility and
records both methodologies in a new directory.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import artifact_path, read_json, sha256_file, utc_now, write_json, write_text
from .asr_batch import validate_binding, validate_plan
from .asr_batch_reports import _reference_binding, aggregate_cells
from .reference_evaluation import evaluate_candidate

METHODOLOGIES = ("legacy-v1", "dialogue-v1")
LIMITATIONS = [
    "Dialogue normalization changes evaluation text, not recognition or reference quality.",
    "Subtitle text cannot establish acoustic speech, silence, or the completeness of dialogue.",
    "Singing may be legitimate transcription; lexical distance cannot distinguish it from hallucination.",
    "Boundary-crossing cue text is retained whole; clipped audio and incomplete references can distort scores.",
    "Ambiguous annotations remain in the dialogue text and are flagged for review.",
    "Verified verbatim and approximate subtitle distances remain in separate quality partitions.",
    "The Groundhog Day 01 exclusion is diagnostic sensitivity analysis, not a model selection criterion.",
    "No GPU inference, reconciliation, reference correction, or holdout evaluation is performed.",
]


def _is_holdout(job: dict) -> bool:
    title = "".join(character for character in job["title"].casefold() if character.isalnum())
    return job["split"] != "development" or "blackmirror" in title or "rickandmorty" in title


def _legacy_cells(legacy: dict, plan: dict, plan_sha: str, state_sha: str) -> dict:
    if legacy.get("kind") != "asr_batch_report":
        raise ValueError("Legacy evidence must be an asr_batch_report")
    if (
        legacy.get("plan_id") != plan["plan_id"]
        or (legacy.get("plan") or {}).get("sha256") != plan_sha
        or (legacy.get("state") or {}).get("sha256") != state_sha
    ):
        raise ValueError("Legacy report does not bind this exact plan and completed state")
    cells = legacy.get("cells")
    if not isinstance(cells, list) or len({cell["job_id"] for cell in cells}) != len(cells):
        raise ValueError("Legacy report cells must have unique job IDs")
    return {cell["job_id"]: cell for cell in cells}


def _check_legacy(
    historical: dict, legacy_path: Path, job: dict, binding: dict, evaluated: dict
) -> dict:
    if historical.get("status") != "complete":
        raise ValueError("No completed legacy result exists for this job")
    for name in ("sample_id", "condition", "title", "split"):
        if historical.get(name) != job[name]:
            raise ValueError(f"Legacy job {name} does not match the plan")
    if historical.get("candidate_sha256") != binding["transcript_sha256"]:
        raise ValueError("Legacy candidate identity differs from the frozen state")
    if historical.get("reference_sha256") != evaluated["reference_sha256"]:
        raise ValueError("Legacy reference revision differs from the frozen plan")
    if historical.get("reference_quality_tier") != evaluated["reference_quality"]["tier"]:
        raise ValueError("Legacy reference quality tier differs")
    if historical.get("metrics") != evaluated["metrics"]:
        raise ValueError("Legacy metric dictionary is not exactly reproducible")
    historical_path = artifact_path(legacy_path.parent, historical["evaluation_artifact"])
    if sha256_file(historical_path) != historical["evaluation_sha256"]:
        raise ValueError("Historical per-cell evaluation artifact SHA256 changed")
    envelope = read_json(historical_path)
    if (
        (envelope.get("candidate") or {}).get("sha256") != evaluated["candidate_sha256"]
        or (envelope.get("reference") or {}).get("reference_sha256")
        != evaluated["reference_sha256"]
        or (envelope.get("evaluation") or {}).get("metrics") != evaluated["metrics"]
    ):
        raise ValueError("Historical per-cell envelope does not corroborate the legacy score")
    return {
        "exact_metrics_match": True,
        "candidate_identity_match": True,
        "reference_identity_match": True,
        "historical_evaluation": {
            "path": str(historical_path),
            "sha256": historical["evaluation_sha256"],
        },
    }


def _pair(evaluations: dict) -> dict:
    before = evaluations["legacy-v1"]["metrics"]
    after = evaluations["dialogue-v1"]["metrics"]
    deltas = {}
    for metric in ("wer", "cer"):
        deltas[metric] = {}
        for variant in ("raw", "normalized"):
            previous, current = before[metric][variant]["rate"], after[metric][variant]["rate"]
            deltas[metric][variant] = (
                current - previous if current is not None and previous is not None else None
            )
    return {
        "reference_word_counts": {
            "original": {
                variant: before["wer"][variant]["reference_units"]
                for variant in ("raw", "normalized")
            },
            "transformed": {
                variant: after["wer"][variant]["reference_units"]
                for variant in ("raw", "normalized")
            },
        },
        "hypothesis_word_counts": {
            "original": {
                variant: before["wer"][variant]["hypothesis_units"]
                for variant in ("raw", "normalized")
            },
            "transformed": {
                variant: after["wer"][variant]["hypothesis_units"]
                for variant in ("raw", "normalized")
            },
        },
        "rate_delta_dialogue_minus_legacy": deltas,
        "interpretation": "Negative values mean lower lexical distance after evaluation normalization, not improved recognition.",
    }


def _corpus(cells: list[dict]) -> dict:
    return {
        method: aggregate_cells(
            [
                {**cell, "metrics": cell["methodologies"][method]["metrics"]}
                for cell in cells
                if cell.get("status") == "complete"
            ]
        )
        for method in METHODOLOGIES
    }


def _reference_audit(evaluation: dict):
    normalization = evaluation.get("normalization") or {}
    return normalization.get("reference")


def _scene_diagnostics(cells: list[dict]) -> list[dict]:
    scenes = {}
    for cell in cells:
        if cell["status"] != "complete":
            continue
        key = (cell["sample_id"], cell["reference_sha256"], cell["reference_quality_tier"])
        scene = scenes.setdefault(
            key,
            {
                "sample_id": key[0],
                "reference_sha256": key[1],
                "reference_quality_tier": key[2],
                "reference_revision": cell.get("reference_revision"),
                "reference_word_counts": cell["paired"]["reference_word_counts"],
                "reference_normalization": _reference_audit(cell["methodologies"]["dialogue-v1"]),
                "conditions": [],
            },
        )
        scene["conditions"].append(
            {
                "condition": cell["condition"],
                "job_id": cell["job_id"],
                "candidate_sha256": cell["candidate_sha256"],
                "evaluation_artifact": cell["evaluation_artifact"],
                "paired": cell["paired"],
            }
        )
    return [scenes[key] for key in sorted(scenes)]


def _rate(value: float | None) -> str:
    return "unavailable" if value is None else f"{value * 100:.4f}%"


def _points(value: float | None) -> str:
    return "unavailable" if value is None else f"{value * 100:+.4f}"


def render_report(report: dict) -> str:
    summary = report["summary"]
    lines = [
        "# Paired ASR evaluation methodologies",
        "",
        (
            f"{summary['complete']} of {summary['expected_jobs']} cells scored on CPU. "
            f"{summary['legacy_exact_matches']} legacy metric dictionaries match historical scores exactly."
        ),
        "",
        (
            "Legacy scores remain official historical evidence. Dialogue normalization is a separate, "
            "versioned lexical methodology; it does not correct references or improve recognition."
        ),
        "",
        "## Weighted corpus scores by reference quality",
        "",
        "Total edits divided by total reference units; compare only identical scene cohorts and tiers.",
        "",
        "| Methodology | Condition | Reference tier | Scenes | Normalized WER | Raw WER | Normalized CER | Raw CER |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, groups in report["corpus"].items():
        for group in groups:
            metrics = group["metrics"]
            lines.append(
                f"| {method} | {group['condition']} | {group['reference_quality_tier']} | {group['sample_count']} | "
                f"{_rate(metrics['wer']['normalized']['rate'])} | {_rate(metrics['wer']['raw']['rate'])} | "
                f"{_rate(metrics['cer']['normalized']['rate'])} | {_rate(metrics['cer']['raw']['rate'])} |"
            )
    lines += [
        "",
        "## Paired scene comparisons",
        "",
        "Counts use the existing lexical normalization. Deltas are dialogue minus legacy percentage points.",
        "",
        "| Sample | Condition | Reference tier | Reference words original → transformed | Legacy normalized WER | Dialogue normalized WER | WER delta pp | Legacy normalized CER | Dialogue normalized CER | CER delta pp |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in report["cells"]:
        if cell["status"] != "complete":
            lines.append(
                f"| {cell['sample_id']} | {cell['condition']} | {cell['status']} | — | — | — | — | — | — | — |"
            )
            continue
        old, new = [cell["methodologies"][method]["metrics"] for method in METHODOLOGIES]
        pair = cell["paired"]
        counts = pair["reference_word_counts"]
        deltas = pair["rate_delta_dialogue_minus_legacy"]
        lines.append(
            f"| {cell['sample_id']} | {cell['condition']} | {cell['reference_quality_tier']} | "
            f"{counts['original']['normalized']} → {counts['transformed']['normalized']} | "
            f"{_rate(old['wer']['normalized']['rate'])} | {_rate(new['wer']['normalized']['rate'])} | "
            f"{_points(deltas['wer']['normalized'])} | {_rate(old['cer']['normalized']['rate'])} | "
            f"{_rate(new['cer']['normalized']['rate'])} | {_points(deltas['cer']['normalized'])} |"
        )
    lines += [
        "",
        "## Groundhog Day 01 sensitivity analysis (diagnostic)",
        "",
        (
            "Singing and incomplete subtitle coverage can dominate lexical distance. This exclusion is "
            "a diagnostic view, not a corrected benchmark, tuning signal, or model selection result."
        ),
        "",
        "| Cohort | Methodology | Condition | Reference tier | Scenes | Normalized WER | Normalized CER |",
        "| --- | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for sensitivity in report["sensitivity"]:
        for method, groups in sensitivity["corpus"].items():
            for group in groups:
                metrics = group["metrics"]
                lines.append(
                    f"| {sensitivity['cohort']} | {method} | {group['condition']} | "
                    f"{group['reference_quality_tier']} | {group['sample_count']} | "
                    f"{_rate(metrics['wer']['normalized']['rate'])} | {_rate(metrics['cer']['normalized']['rate'])} |"
                )
    lines += ["", "## Transformation audits and exact evidence", ""]
    for scene in report["scene_diagnostics"]:
        lines.append(
            f"- `{scene['sample_id']}`: reference `{scene['reference_sha256']}`, "
            f"tier `{scene['reference_quality_tier']}`. Full cue IDs, timestamps, removed content, "
            "rules and uncertainties are in `report.json` and the per-cell exports."
        )
    for cell in report["cells"]:
        if cell.get("evaluation_artifact"):
            lines.append(
                f"- [{cell['sample_id']} / {cell['condition']}]({cell['evaluation_artifact']})"
            )
        if cell.get("issues"):
            lines.append(f"- `{cell['job_id']}`: {'; '.join(cell['issues'])}")
    lines += ["", "## Limitations", ""]
    lines += [f"- {limitation}" for limitation in report["limitations"]]
    return "\n".join(lines) + "\n"


def evaluate_methodologies(
    plan_path: Path, state_path: Path, legacy_report_path: Path, output_root: Path
) -> Path:
    """Re-score exact completed artifacts twice and preserve failures in a new export."""
    plan_path, state_path, legacy_report_path = [
        path.expanduser().resolve(strict=True)
        for path in (plan_path, state_path, legacy_report_path)
    ]
    plan, state, legacy = (
        validate_plan(plan_path),
        read_json(state_path),
        read_json(legacy_report_path),
    )
    plan_sha, state_sha, legacy_sha = [
        sha256_file(path) for path in (plan_path, state_path, legacy_report_path)
    ]
    if state.get("kind") != "asr_batch_state" or (
        state.get("plan_id") != plan["plan_id"] or state.get("plan_sha256") != plan_sha
    ):
        raise ValueError("Batch state does not bind this exact frozen plan")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Batch plan needs explicitly enumerated jobs")
    if len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("Duplicate job ID")
    if len({(job["sample_id"], job["condition"]) for job in jobs}) != len(jobs):
        raise ValueError("Duplicate sample/condition would double-count corpus scores")
    historical_cells = _legacy_cells(legacy, plan, plan_sha, state_sha)
    output_root = output_root.expanduser().resolve()
    input_paths = [legacy_report_path]
    for item in (plan.get("evaluation") or {}).get("samples", {}).values():
        input_paths += [
            Path(item[name]).expanduser().resolve()
            for name in ("reference_path", "sample_manifest_path")
            if item.get(name)
        ]
    input_paths += [
        Path(binding["run_dir"]).expanduser().resolve() / "manifest.json"
        for binding in (state.get("jobs") or {}).values()
        if binding.get("run_dir")
    ]
    if any(output_root.is_relative_to(path.parent) for path in input_paths):
        raise ValueError(
            "Methodology output must be outside historical report, reference and inference directories"
        )
    identifier = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    destination = output_root / "reports" / identifier
    destination.mkdir(parents=True, exist_ok=False)
    module_names = (
        "methodology_reports.py",
        "reference_evaluation.py",
        "evaluation.py",
        "phase1_evaluation.py",
        "asr_batch.py",
        "asr_batch_reports.py",
        "artifacts.py",
        "screening.py",
    )
    code_files = [Path(__file__).parent / name for name in module_names]
    code_files += sorted(Path(__file__).parent.glob("*normalization*.py"))
    evaluator_identity = {path.name: sha256_file(path) for path in code_files}
    cells = []
    for job in jobs:
        cell = {key: job[key] for key in ("job_id", "sample_id", "title", "split", "condition")}
        cell.update(status="pending", issues=[], methodologies={})
        cells.append(cell)
        if _is_holdout(job):
            cell.update(
                status="excluded_holdout", issues=["Holdout cannot enter development evaluation"]
            )
            continue
        binding = (state.get("jobs") or {}).get(job["job_id"])
        if not binding or binding.get("status") != "complete":
            cell.update(status="incomplete", issues=["No completed frozen inference binding"])
            continue
        envelope = {
            "schema_version": 1,
            "kind": "asr_methodology_evaluation",
            "created_at": utc_now(),
            "job": job,
            "binding": binding,
            "plan_sha256": plan_sha,
            "state_sha256": state_sha,
            "legacy_report_sha256": legacy_sha,
            "evaluator_adapter_sha256": evaluator_identity,
            "methodologies": cell["methodologies"],
        }
        try:
            manifest = validate_binding(job, binding)
            run_dir = Path(binding["run_dir"]).expanduser().resolve(strict=True)
            candidate_path = artifact_path(run_dir, manifest["artifacts"]["transcript"])
            if sha256_file(candidate_path) != binding["transcript_sha256"]:
                raise ValueError("Candidate differs from the frozen state")
            reference_path, reference, reference_binding = _reference_binding(plan, job)
            envelope.update(
                candidate={"path": str(candidate_path), "sha256": binding["transcript_sha256"]},
                reference=reference_binding,
                model_identity=manifest.get("models") or {},
                effective_configuration=manifest.get("configuration") or {},
                reference_sample_identity=reference.get("input_identity"),
            )
            for method in METHODOLOGIES:
                evaluated = evaluate_candidate(
                    candidate_path, reference_path, "asr-only", run_dir=run_dir, methodology=method
                )
                cell["methodologies"][method] = evaluated
                if evaluated["issues"] or evaluated["metrics"] is None:
                    raise ValueError(
                        f"{method}: " + ("; ".join(evaluated["issues"]) or "No metrics")
                    )
            historical = historical_cells.get(job["job_id"])
            if historical is None:
                raise ValueError("Job is absent from the selected historical report")
            legacy_check = _check_legacy(
                historical, legacy_report_path, job, binding, cell["methodologies"]["legacy-v1"]
            )
            if (
                sha256_file(candidate_path) != binding["transcript_sha256"]
                or sha256_file(run_dir / "manifest.json") != binding["manifest_sha256"]
                or sha256_file(reference_path) != reference_binding["reference_sha256"]
            ):
                raise ValueError("Frozen evaluation input changed while scoring")
            cell.update(
                status="complete",
                legacy_reproducibility=legacy_check,
                reference_sha256=reference_binding["reference_sha256"],
                reference_quality_tier=cell["methodologies"]["legacy-v1"]["reference_quality"][
                    "tier"
                ],
                reference_revision=reference_binding.get("reference_revision"),
                candidate_sha256=binding["transcript_sha256"],
                paired=_pair(cell["methodologies"]),
                inference_measurements=historical.get("inference_measurements"),
                native_timing=historical.get("native_timing"),
                chunk_boundary=historical.get("chunk_boundary"),
            )
            envelope.update(paired=cell["paired"], legacy_reproducibility=legacy_check)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            cell.update(status="evaluation_failed", issues=[str(exc)])
        envelope.update(status=cell["status"], issues=cell["issues"])
        evaluation_path = destination / "evaluations" / f"{job['job_id']}.json"
        if evaluation_path.parent != destination / "evaluations":
            raise ValueError("Job ID cannot contain path components")
        write_json(evaluation_path, envelope)
        cell.update(
            evaluation_artifact=str(evaluation_path.relative_to(destination)),
            evaluation_sha256=sha256_file(evaluation_path),
        )
    if any(
        sha256_file(path) != expected
        for path, expected in (
            (plan_path, plan_sha),
            (state_path, state_sha),
            (legacy_report_path, legacy_sha),
        )
    ):
        raise ValueError("Plan, state or historical report changed while evaluating")
    if any(sha256_file(path) != evaluator_identity[path.name] for path in code_files):
        raise ValueError("Evaluator code changed while evaluating")
    counts = Counter(cell["status"] for cell in cells)
    report = {
        "schema_version": 1,
        "kind": "asr_methodology_report",
        "created_at": utc_now(),
        "plan_id": plan["plan_id"],
        "plan": {"path": str(plan_path), "sha256": plan_sha},
        "state": {"path": str(state_path), "sha256": state_sha},
        "legacy_report": {"path": str(legacy_report_path), "sha256": legacy_sha},
        "evaluator_adapter_sha256": evaluator_identity,
        "methodologies": list(METHODOLOGIES),
        "summary": {
            "expected_jobs": len(cells),
            "complete": counts["complete"],
            "statuses": dict(counts),
            "legacy_exact_matches": sum(
                bool(cell.get("legacy_reproducibility", {}).get("exact_metrics_match"))
                for cell in cells
            ),
        },
        "cells": cells,
        "corpus": _corpus(cells),
        "scene_diagnostics": _scene_diagnostics(cells),
        "sensitivity": [
            {
                "cohort": "all-development",
                "diagnostic_only": True,
                "excluded_sample_ids": [],
                "corpus": _corpus(cells),
            },
            {
                "cohort": "without-groundhog-day-01",
                "diagnostic_only": True,
                "excluded_sample_ids": ["groundhog-day-01"],
                "corpus": _corpus(
                    [cell for cell in cells if cell["sample_id"] != "groundhog-day-01"]
                ),
            },
        ],
        "limitations": LIMITATIONS,
    }
    write_json(destination / "report.json", report)
    write_text(destination / "report.md", render_report(report))
    write_json(
        destination / "manifest.json",
        {
            "schema_version": 1,
            "kind": "asr_methodology_report_manifest",
            "created_at": utc_now(),
            "status": "complete" if counts["complete"] == len(cells) else "incomplete",
            "plan_id": plan["plan_id"],
            "plan_sha256": plan_sha,
            "state_sha256": state_sha,
            "legacy_report_sha256": legacy_sha,
            "report_sha256": sha256_file(destination / "report.json"),
            "markdown_sha256": sha256_file(destination / "report.md"),
            "evaluator_adapter_sha256": evaluator_identity,
        },
    )
    return destination
