"""CPU-only evaluation revisions and retrospective scene oracles.

The inference plan and its completed run bindings remain unchanged. New reviewed
references are an evaluator-only selection; historical scores are corroborated
against their original envelopes before being copied into a new report.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import artifact_path, read_json, sha256_file, utc_now, write_json, write_text
from .asr_batch import CONDITIONS, validate_binding, validate_plan
from .asr_batch_reports import _reference_binding, aggregate_cells
from .methodology_reports import _is_holdout, _legacy_cells
from .reference_evaluation import evaluate_candidate, reference_quality

COHORTS = (
    "original-embedded-legacy-v1", "embedded-dialogue-v1", "reviewed-legacy-v1",
)
SENSITIVITIES = (
    ("all-development", ()),
    ("without-groundhog-day-01", ("groundhog-day-01",)),
    ("without-groundhog-day-03", ("groundhog-day-03",)),
    ("without-groundhog-day-01-and-03", ("groundhog-day-01", "groundhog-day-03")),
)
LIMITATIONS = [
    "Human-reviewed subtitles remain approximate references unless verbatim completeness is explicitly declared.",
    "Groundhog Day 01 and 03 have unresolved singing coverage; no candidate intervals are excluded.",
    "Raw scores use the complete supplied nonempty correction text before unchanged lexical normalization, without dialogue-v1 preprocessing.",
    "Boundary-crossing cues retain their complete text; subtitle timing does not establish acoustic word timing.",
    "All oracle choices depend on evaluation references and are retrospective measurements, not production performance.",
    "Parakeet conditions are correlated variants of one model family, not independent votes.",
    "A span oracle is not implemented: uncertain pairwise correspondences do not establish nonoverlapping, transitive alternative regions.",
    "No inference, reconciliation, reference correction, holdout evaluation or automatic transcript selection is performed.",
]


def _identity(path: Path) -> dict:
    return {"path": str(path), "sha256": sha256_file(path)}


def _indexed_cells(report: dict, expected_ids: set[str]) -> dict:
    cells = report.get("cells") or []
    indexed = {cell["job_id"]: cell for cell in cells}
    if len(indexed) != len(cells) or set(indexed) != expected_ids:
        raise ValueError("Historical report must contain exactly the frozen unique job IDs")
    return indexed


def _checked_envelope(report_path: Path, cell: dict) -> tuple[dict, dict]:
    path = artifact_path(report_path.parent, cell["evaluation_artifact"])
    identity = _identity(path)
    if identity["sha256"] != cell["evaluation_sha256"]:
        raise ValueError("Historical evaluation envelope SHA256 changed")
    envelope = read_json(path)
    if envelope.get("status", "complete") != "complete":
        raise ValueError("Historical evaluation envelope is not complete")
    return envelope, identity


def _historical_scores(
    job: dict, binding: dict, original: dict, legacy_cell: dict, method_cell: dict,
    legacy_path: Path, method_path: Path,
) -> tuple[dict, dict]:
    for cell in (legacy_cell, method_cell):
        if cell.get("status") != "complete":
            raise ValueError("Historical evaluation cell is incomplete")
        for name in ("sample_id", "condition", "title", "split"):
            if cell.get(name) != job[name]:
                raise ValueError(f"Historical {name} differs from the frozen job")
        if cell.get("candidate_sha256") != binding["transcript_sha256"]:
            raise ValueError("Historical candidate differs from the frozen binding")
        if cell.get("reference_sha256") != original["reference_sha256"]:
            raise ValueError("Historical scores do not identify the original reference")
        if cell.get("reference_quality_tier") != original["reference_quality_tier"]:
            raise ValueError("Historical reference tier differs from the original")
    legacy_envelope, legacy_identity = _checked_envelope(legacy_path, legacy_cell)
    method_envelope, method_identity = _checked_envelope(method_path, method_cell)
    if (
        legacy_envelope["candidate"]["sha256"] != binding["transcript_sha256"]
        or legacy_envelope["reference"]["reference_sha256"] != original["reference_sha256"]
        or legacy_envelope["evaluation"]["metrics"] != legacy_cell["metrics"]
        or method_envelope["candidate"]["sha256"] != binding["transcript_sha256"]
        or method_envelope["reference"]["reference_sha256"] != original["reference_sha256"]
    ):
        raise ValueError("Historical envelope does not corroborate exact input identities and scores")
    methods = method_cell["methodologies"]
    if methods["legacy-v1"]["metrics"] != legacy_cell["metrics"]:
        raise ValueError("Historical legacy methodology metrics differ from original scores")
    for method in ("legacy-v1", "dialogue-v1"):
        evaluated = methods[method]
        if (
            evaluated.get("candidate_sha256") != binding["transcript_sha256"]
            or evaluated.get("reference_sha256") != original["reference_sha256"]
            or evaluated.get("reference_quality", {}).get("tier") != original["reference_quality_tier"]
            or method_envelope["methodologies"][method] != evaluated
        ):
            raise ValueError("Historical methodology envelope or identity differs")
    cohorts = {
        COHORTS[0]: deepcopy(methods["legacy-v1"]),
        COHORTS[1]: deepcopy(methods["dialogue-v1"]),
    }
    return cohorts, {
        "legacy_evaluation": legacy_identity,
        "methodology_evaluation": method_identity,
        "original_inference": deepcopy(legacy_envelope.get("inference")),
        "original_metrics_copied_exactly": True,
        "dialogue_metrics_copied_exactly": True,
    }


def _cohort_cells(cells: list[dict], cohort: str) -> list[dict]:
    return [
        {**cell, "metrics": cell["cohorts"][cohort]["metrics"],
         "reference_quality_tier": cell["cohorts"][cohort]["reference_quality"]["tier"]}
        for cell in cells if cell.get("status") == "complete"
    ]


def corpus(cells: list[dict]) -> dict:
    return {cohort: aggregate_cells(_cohort_cells(cells, cohort)) for cohort in COHORTS}


def _errors(metrics: dict) -> int:
    return sum(metrics["wer"]["normalized"][key] for key in ("substitutions", "deletions", "insertions"))


def _condition_order(condition: str) -> tuple[int, str]:
    order = list(CONDITIONS)
    return (order.index(condition) if condition in CONDITIONS else len(order), condition)


def _oracle_aggregate(cells: list[dict]) -> dict:
    rows = [{**cell, "condition": "retrospective-selection"} for cell in cells]
    groups = aggregate_cells(rows)
    if len(groups) != 1:
        raise ValueError("Oracle aggregation requires exactly one reference quality tier")
    return groups[0]["metrics"]


def _choice(cell: dict, *, tied_conditions: list[str]) -> dict:
    return {
        name: cell[name] for name in (
            "sample_id", "condition", "job_id", "candidate_sha256", "run_id",
            "manifest_sha256", "reference_sha256",
        )
    } | {"tied_conditions": tied_conditions}


def oracle_benchmark(cells: list[dict], cohort: str) -> list[dict]:
    """Select only complete saved scenes, minimizing normalized WER edit counts.

    No transcript is synthesized. All raw WER and CER figures describe the same
    selections made by normalized WER; they are not independently optimized.
    """
    if any(cell.get("status") != "complete" for cell in cells):
        return [{"reference_quality_tier": None, "status": "unavailable",
                 "reason": "The planned matrix contains incomplete cells; oracle universe must not silently narrow"}]
    if len({(cell["sample_id"], cell["condition"]) for cell in cells}) != len(cells):
        raise ValueError("Oracle cannot count duplicate sample/condition cells")
    expected_conditions = {cell["condition"] for cell in cells}
    rows = _cohort_cells(cells, cohort)
    for row in rows:
        row["reference_sha256"] = row["cohorts"][cohort]["reference_sha256"]
    tiers = sorted({row["reference_quality_tier"] for row in rows})
    outputs = []
    for tier in tiers:
        tier_rows = [row for row in rows if row["reference_quality_tier"] == tier]
        by_scene = {}
        for row in tier_rows:
            by_scene.setdefault(row["sample_id"], []).append(row)
        all_conditions = expected_conditions
        if any({row["condition"] for row in scene} != all_conditions for scene in by_scene.values()):
            outputs.append({
                "reference_quality_tier": tier, "status": "unavailable",
                "reason": "Conditions do not cover an identical scene cohort",
            })
            continue
        if any(row["metrics"]["wer"]["normalized"]["reference_units"] == 0 for row in tier_rows):
            outputs.append({
                "reference_quality_tier": tier, "status": "unavailable",
                "reason": "An empty normalized reference cannot define a WER oracle",
            })
            continue
        for scene in by_scene.values():
            identities = {(row["reference_sha256"], row["metrics"]["wer"]["normalized"]["reference_units"]) for row in scene}
            if len(identities) != 1:
                raise ValueError("Scene oracle candidates must share the exact reference and denominator")
        fixed = min(
            all_conditions,
            key=lambda condition: (
                sum(_errors(row["metrics"]) for row in tier_rows if row["condition"] == condition),
                _condition_order(condition),
            ),
        )
        fixed_errors = sum(_errors(row["metrics"]) for row in tier_rows if row["condition"] == fixed)
        fixed_ties = sorted(
            [condition for condition in all_conditions if sum(_errors(row["metrics"]) for row in tier_rows if row["condition"] == condition) == fixed_errors],
            key=_condition_order,
        )
        fixed_rows = sorted(
            [row for row in tier_rows if row["condition"] == fixed], key=lambda row: row["sample_id"]
        )
        scene_rows = [
            min(by_scene[sample], key=lambda row: (_errors(row["metrics"]), _condition_order(row["condition"])))
            for sample in sorted(by_scene)
        ]
        fixed_metrics, scene_metrics = _oracle_aggregate(fixed_rows), _oracle_aggregate(scene_rows)
        improvements = {}
        for metric in ("wer", "cer"):
            improvements[metric] = {}
            for variant in ("raw", "normalized"):
                before, after = fixed_metrics[metric][variant], scene_metrics[metric][variant]
                absolute = before["rate"] - after["rate"] if before["rate"] is not None and after["rate"] is not None else None
                improvements[metric][variant] = {
                    "absolute_rate_reduction": absolute,
                    "percentage_point_reduction": absolute * 100 if absolute is not None else None,
                    "relative_rate_reduction": absolute / before["rate"] if absolute is not None and before["rate"] else None,
                    "relative_rate_reduction_reason": "Zero or unavailable fixed baseline rate" if not before["rate"] else None,
                    "remaining_errors": after["errors"],
                    "errors_removed": before["errors"] - after["errors"],
                }
        outputs.append({
            "reference_quality_tier": tier, "status": "complete", "sample_ids": sorted(by_scene),
            "retrospective_reference_dependent": True,
            "optimization": "Minimum sum of normalized WER S+D+I; fixed stable condition order breaks ties",
            "level_1_best_globally_fixed_condition": {
                "label": "Best fixed model and configuration within this exact quality tier and scene cohort",
                "condition": fixed, "tied_conditions": fixed_ties, "metrics": fixed_metrics,
                "choices": [_choice(row, tied_conditions=fixed_ties) for row in fixed_rows],
            },
            "level_2_best_existing_candidate_per_scene": {
                "metrics": scene_metrics,
                "choices": [
                    _choice(row, tied_conditions=sorted(
                        [alternative["condition"] for alternative in by_scene[row["sample_id"]] if _errors(alternative["metrics"]) == _errors(row["metrics"])],
                        key=_condition_order,
                    )) for row in scene_rows
                ],
            },
            "level_2_improvement_over_level_1": improvements,
            "level_3_aligned_span_oracle": {
                "status": "not_implemented",
                "reason": "Pairwise ambiguous regions are not a validated nonoverlapping transitive span partition; splicing risks duplicate coverage and fabricated correspondences",
            },
            "selection_output": "Candidate identities only; no new words, text rewriting, overlap splicing or generated transcript",
        })
    return outputs


def _selection_rows(selection: dict, plan: dict, plan_identity: dict) -> dict:
    if selection.get("kind") != "asr_selection":
        raise ValueError("Reviewed evaluation requires an asr_selection")
    linked_plan = selection.get("inference_plan") or {}
    if any(linked_plan.get(name) != value for name, value in {**plan_identity, "plan_id": plan["plan_id"]}.items()):
        raise ValueError("Reviewed selection does not identify the unchanged inference plan")
    rows = [row for row in selection["samples"] if row.get("split") == "development"]
    indexed = {row["sample_id"]: row for row in rows}
    if len(indexed) != len(rows) or set(indexed) != {job["sample_id"] for job in plan["jobs"]}:
        raise ValueError("Reviewed selection must contain exactly the unique development sample IDs")
    return indexed


def _reviewed_binding(row: dict, job: dict, original: dict) -> tuple[Path, dict]:
    if row.get("reservation_only") or row.get("title") != job["title"]:
        raise ValueError("Reviewed selection title or development reservation differs")
    if row.get("audio_sha256") != job["inference"]["audio_sha256"]:
        raise ValueError("Reviewed selection audio identity differs")
    media = row.get("media_identity") or {}
    for key, value in job["inference"]["media_identity"].items():
        observed = row.get("audio_stream") if key == "selected_stream_index" else media.get(key)
        if observed != value:
            raise ValueError("Reviewed selection media identity differs")
    if "source_offset_seconds" in job["inference"] and row.get("start_seconds") != job["inference"]["source_offset_seconds"]:
        raise ValueError("Reviewed selection audio offset differs")
    for name in ("sample_manifest_path", "sample_manifest_sha256"):
        row_name = "sample_manifest" if name == "sample_manifest_path" else name
        if original.get(name) and row.get(row_name) != original[name]:
            raise ValueError("Reviewed selection sample manifest identity differs")
    path = Path(row["reference_path"]).expanduser().resolve(strict=True)
    if sha256_file(path) != row["reference_sha256"]:
        raise ValueError("Reviewed reference SHA256 differs from selection")
    reference = read_json(path)
    quality = reference_quality(reference)
    if quality["tier"] != row["reference_quality_tier"]:
        raise ValueError("Reviewed reference quality tier differs from selection")
    parent_sha = row.get("original_reference_sha256", row["reference_sha256"])
    if parent_sha != original["reference_sha256"]:
        raise ValueError("Reviewed reference parent is not the original frozen revision")
    if row["reference_sha256"] != parent_sha and reference.get("parent_reference_sha256") != parent_sha:
        raise ValueError("Derived reference does not identify its exact parent")
    identity = reference.get("input_identity") or {}
    if not identity or identity.get("audio_sha256") != job["inference"]["audio_sha256"]:
        raise ValueError("Reviewed reference must identify the exact original audio")
    return path, reference


def _rate(value: float | None) -> str:
    return "unavailable" if value is None else f"{value * 100:.4f}%"


def render_report(report: dict) -> str:
    lines = [
        "# Reviewed-reference ASR evaluation", "",
        f"{report['summary']['complete']} of {report['summary']['expected_jobs']} saved candidates evaluated on CPU. No inference or reconstruction was repeated.", "",
        "Historical original and dialogue-normalized scores remain immutable, separately identified cohorts. Human-reviewed subtitles remain approximate unless explicitly declared verified verbatim.", "",
        "## Per-scene comparison", "",
        "| Sample | Condition | Original WER | Embedded dialogue WER | Reviewed WER | Reviewed raw WER | Reviewed CER | Reviewed raw CER | Reviewed S/D/I | Tier |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for cell in report["cells"]:
        if cell["status"] != "complete":
            lines.append(f"| {cell['sample_id']} | {cell['condition']} | {cell['status']} | | | | | | | |")
            continue
        cohorts = cell["cohorts"]
        metrics = cohorts[COHORTS[2]]["metrics"]
        edits = metrics["wer"]["normalized"]
        lines.append(
            f"| {cell['sample_id']} | {cell['condition']} | {_rate(cohorts[COHORTS[0]]['metrics']['wer']['normalized']['rate'])} | "
            f"{_rate(cohorts[COHORTS[1]]['metrics']['wer']['normalized']['rate'])} | {_rate(edits['rate'])} | "
            f"{_rate(metrics['wer']['raw']['rate'])} | {_rate(metrics['cer']['normalized']['rate'])} | {_rate(metrics['cer']['raw']['rate'])} | "
            f"{edits['substitutions']}/{edits['deletions']}/{edits['insertions']} | {cell['reference_quality_tier']} |"
        )
    lines += ["", "## Weighted corpus scores", "", "| Reference cohort | Condition | Tier | Scenes | Normalized WER | Raw WER | Normalized CER | Raw CER |", "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for cohort, groups in report["corpus"].items():
        for group in groups:
            metrics = group["metrics"]
            lines.append(f"| {cohort} | {group['condition']} | {group['reference_quality_tier']} | {group['sample_count']} | {_rate(metrics['wer']['normalized']['rate'])} | {_rate(metrics['wer']['raw']['rate'])} | {_rate(metrics['cer']['normalized']['rate'])} | {_rate(metrics['cer']['raw']['rate'])} |")
    lines += ["", "## Singing sensitivity and retrospective oracles", "", "Groundhog Day 01/03 exclusions are diagnostic scene exclusions only. No candidate words or intervals are silently removed. All raw and normalized edit counts, tier partitions, complete oracle choices and provenance are in `report.json`.", "", "| Diagnostic cohort | Reference cohort | Tier | Fixed condition | Fixed WER | Scene oracle WER | Absolute reduction pp | Relative reduction | Remaining edits |", "| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for view in report["sensitivity"]:
        for cohort, groups in view["oracle"].items():
            for group in groups:
                if group["status"] != "complete":
                    continue
                fixed = group["level_1_best_globally_fixed_condition"]
                scene = group["level_2_best_existing_candidate_per_scene"]
                improvement = group["level_2_improvement_over_level_1"]["wer"]["normalized"]
                pp = improvement["percentage_point_reduction"]
                lines.append(f"| {view['cohort']} | {cohort} | {group['reference_quality_tier']} | {fixed['condition']} | {_rate(fixed['metrics']['wer']['normalized']['rate'])} | {_rate(scene['metrics']['wer']['normalized']['rate'])} | {pp:.4f} | {_rate(improvement['relative_rate_reduction'])} | {improvement['remaining_errors']} |")
    lines += ["", "## Limitations", ""] + [f"- {item}" for item in report["limitations"]]
    return "\n".join(lines) + "\n"


def evaluate_reviewed(
    plan_path: Path, state_path: Path, selection_path: Path, embedded_report_path: Path,
    methodology_report_path: Path, output_root: Path,
) -> Path:
    """Create a new evaluation binding without changing or executing an inference plan."""
    paths = [path.expanduser().resolve(strict=True) for path in (
        plan_path, state_path, selection_path, embedded_report_path, methodology_report_path,
    )]
    plan_path, state_path, selection_path, embedded_report_path, methodology_report_path = paths
    inputs = [_identity(path) for path in paths]
    plan, state, selection, embedded, methodology = [read_json(path) for path in paths]
    validate_plan(plan_path)
    if state.get("kind") != "asr_batch_state" or state.get("plan_id") != plan["plan_id"] or state.get("plan_sha256") != inputs[0]["sha256"]:
        raise ValueError("Batch state does not bind the exact unchanged inference plan")
    jobs = plan["jobs"]
    if not jobs or len({job["job_id"] for job in jobs}) != len(jobs) or len({(job["sample_id"], job["condition"]) for job in jobs}) != len(jobs):
        raise ValueError("Frozen jobs must have unique IDs and sample/condition cells")
    if any(_is_holdout(job) for job in jobs):
        raise ValueError("Holdout jobs cannot enter reviewed development evaluation")
    rows = _selection_rows(selection, plan, inputs[0])
    old_cells = _legacy_cells(embedded, plan, inputs[0]["sha256"], inputs[1]["sha256"])
    expected_ids = {job["job_id"] for job in jobs}
    if set(old_cells) != expected_ids:
        raise ValueError("Original report does not cover the exact frozen job IDs")
    if methodology.get("kind") != "asr_methodology_report" or methodology.get("plan_id") != plan["plan_id"]:
        raise ValueError("Expected historical methodology report for this plan")
    for name, identity in (("plan", inputs[0]), ("state", inputs[1]), ("legacy_report", inputs[3])):
        if methodology.get(name) != identity:
            raise ValueError("Historical methodology report input identity differs")
    method_cells = _indexed_cells(methodology, expected_ids)
    output_root = output_root.expanduser().resolve()
    protected = paths[3:] + [Path(row["reference_path"]).expanduser().resolve() for row in rows.values()]
    protected += [Path(binding["run_dir"]).expanduser().resolve() / "manifest.json" for binding in state["jobs"].values() if binding.get("run_dir")]
    protected += [Path(item["reference_path"]).expanduser().resolve() for item in plan["evaluation"]["samples"].values()]
    if any(output_root.is_relative_to(path.parent) for path in protected):
        raise ValueError("Reviewed output must be outside historical reference, report and run directories")
    destination = output_root / "reports" / (datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12])
    destination.mkdir(parents=True, exist_ok=False)
    code_paths = [Path(__file__).parent / name for name in (
        "reviewed_evaluation.py", "reference_evaluation.py", "evaluation.py", "phase1_evaluation.py",
        "asr_batch.py", "asr_batch_reports.py", "methodology_reports.py", "artifacts.py", "screening.py",
    )]
    code_identity = {path.name: sha256_file(path) for path in code_paths}
    cells, reference_bindings, run_bindings = [], {}, {}
    for job in jobs:
        cell = {key: job[key] for key in ("job_id", "sample_id", "title", "split", "condition")}
        cell.update(status="pending", issues=[], cohorts={})
        cells.append(cell)
        envelope = {"schema_version": 1, "kind": "reviewed_asr_evaluation", "created_at": utc_now(), "job": job}
        try:
            binding = state["jobs"][job["job_id"]]
            if binding.get("status") != "complete":
                raise ValueError("Reviewed evaluation requires an already completed inference binding")
            manifest = validate_binding(job, binding)
            run_dir = Path(binding["run_dir"]).expanduser().resolve(strict=True)
            candidate_path = artifact_path(run_dir, manifest["artifacts"]["transcript"])
            original_path, original_reference, original = _reference_binding(plan, job)
            reference_path, reference = _reviewed_binding(rows[job["sample_id"]], job, original)
            scores, historical = _historical_scores(job, binding, original, old_cells[job["job_id"]], method_cells[job["job_id"]], embedded_report_path, methodology_report_path)
            evaluated = evaluate_candidate(candidate_path, reference_path, "asr-only", run_dir=run_dir, methodology="legacy-v1")
            if evaluated["issues"] or evaluated["metrics"] is None:
                raise ValueError("Reviewed evaluation failed: " + "; ".join(evaluated["issues"]))
            scores[COHORTS[2]] = evaluated
            ref_binding = {
                "sample_id": job["sample_id"], "original": {**original, "input_identity": original_reference["input_identity"]},
                "reviewed": {
                    **_identity(reference_path), "quality_tier": evaluated["reference_quality"]["tier"],
                    "revision": rows[job["sample_id"]].get("reference_revision"), "input_identity": reference["input_identity"],
                    "parent_reference_sha256": reference.get("parent_reference_sha256"),
                },
            }
            reference_bindings[job["sample_id"]] = ref_binding
            run_bindings[job["job_id"]] = deepcopy(binding)
            cell.update(
                status="complete", cohorts=scores, metrics=evaluated["metrics"],
                candidate_sha256=binding["transcript_sha256"], run_id=binding["run_id"], manifest_sha256=binding["manifest_sha256"],
                reference_sha256=evaluated["reference_sha256"], reference_quality_tier=evaluated["reference_quality"]["tier"],
                reference_revision=rows[job["sample_id"]].get("reference_revision"), references=ref_binding,
                inference_measurements=deepcopy(old_cells[job["job_id"]].get("inference_measurements")),
                native_timing=deepcopy(old_cells[job["job_id"]].get("native_timing")),
                chunk_boundary=deepcopy(old_cells[job["job_id"]].get("chunk_boundary")),
            )
            envelope.update(
                binding=deepcopy(binding), candidate=_identity(candidate_path), references=ref_binding,
                model_identity=manifest.get("models") or {}, effective_configuration=manifest.get("configuration") or {},
                historical=historical, cohorts=scores,
            )
            for path, expected in (
                (candidate_path, binding["transcript_sha256"]), (run_dir / "manifest.json", binding["manifest_sha256"]),
                (original_path, original["reference_sha256"]), (reference_path, rows[job["sample_id"]]["reference_sha256"]),
            ):
                if sha256_file(path) != expected:
                    raise ValueError("Evaluation input changed while scoring")
        except (OSError, ValueError, TypeError, KeyError) as exc:
            cell.update(status="evaluation_failed", issues=[str(exc)])
        envelope.update(status=cell["status"], issues=cell["issues"])
        evaluation_path = destination / "evaluations" / f"{job['job_id']}.json"
        if evaluation_path.parent != destination / "evaluations":
            raise ValueError("Job ID cannot contain path components")
        write_json(evaluation_path, envelope)
        cell.update(evaluation_artifact=str(evaluation_path.relative_to(destination)), evaluation_sha256=sha256_file(evaluation_path))
    if any(sha256_file(path) != identity["sha256"] for path, identity in zip(paths, inputs, strict=True)):
        raise ValueError("Evaluation selection, plan, state or historical report changed")
    if any(sha256_file(path) != code_identity[path.name] for path in code_paths):
        raise ValueError("Evaluation code changed while scoring")
    write_json(destination / "evaluation-binding.json", {
        "schema_version": 1, "kind": "reviewed_asr_evaluation_binding", "created_at": utc_now(),
        "inference_plan": {**inputs[0], "plan_id": plan["plan_id"]}, "state": inputs[1], "selection": inputs[2],
        "original_report": inputs[3], "methodology_report": inputs[4],
        "references": reference_bindings, "run_bindings": run_bindings,
        "inference_execution": "Never invoked; completed original run bindings reused exactly",
    })
    counts = Counter(cell["status"] for cell in cells)
    sensitivity = []
    for name, excluded in SENSITIVITIES:
        subset = [cell for cell in cells if cell["sample_id"] not in excluded]
        sensitivity.append({
            "cohort": name, "diagnostic_only": True, "excluded_sample_ids": list(excluded),
            "candidate_interval_exclusions": [], "corpus": corpus(subset),
            "oracle": {cohort: oracle_benchmark(subset, cohort) for cohort in COHORTS},
        })
    report = {
        "schema_version": 1, "kind": "reviewed_asr_report", "created_at": utc_now(), "plan_id": plan["plan_id"],
        "plan": inputs[0], "state": inputs[1], "selection": inputs[2], "original_report": inputs[3], "methodology_report": inputs[4],
        "evaluation_binding": _identity(destination / "evaluation-binding.json"), "evaluator_adapter_sha256": code_identity,
        "summary": {"expected_jobs": len(jobs), "complete": counts["complete"], "statuses": dict(counts),
                    "historical_original_scores_preserved": counts["complete"], "historical_dialogue_scores_preserved": counts["complete"]},
        "cells": cells, "cohorts": list(COHORTS), "corpus": corpus(cells), "sensitivity": sensitivity,
        "oracle": sensitivity[0]["oracle"], "limitations": LIMITATIONS,
    }
    write_json(destination / "report.json", report)
    write_text(destination / "report.md", render_report(report))
    write_json(destination / "manifest.json", {
        "schema_version": 1, "kind": "reviewed_asr_report_manifest", "created_at": utc_now(),
        "status": "complete" if counts["complete"] == len(jobs) else "incomplete",
        "report": _identity(destination / "report.json"), "markdown": _identity(destination / "report.md"),
        "binding": _identity(destination / "evaluation-binding.json"), "evaluator_adapter_sha256": code_identity,
    })
    return destination
