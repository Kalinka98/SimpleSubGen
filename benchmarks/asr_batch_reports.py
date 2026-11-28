"""Reference-backed reports for explicitly bound development ASR batches.

This is an evaluator, not an inference entry point. References are opened only
here, after the batch executor has finalized a generated candidate. Every export
gets a new directory; no historical inference or reference file is overwritten.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

from .artifacts import artifact_path, read_json, sha256_file, utc_now, write_json, write_text
from .reference_evaluation import evaluate_candidate, reference_quality

OPTIMIZATION_REQUIRED = (
    "Before full-length inference, optimize reconciliation._conflicts(): its current "
    "all-preceding-record comparison is quadratic. Restrict comparisons to overlapping "
    "chunks and relevant temporal intervals. This report does not redesign reconciliation."
)


def _validate_binding(job: dict, binding: dict) -> dict:
    from .asr_batch import validate_binding

    return validate_binding(job, binding)


def _timing_availability(candidate: dict, configuration: dict) -> dict:
    native = candidate.get("native_evidence") or {}
    words = native.get("word_timestamps")
    if isinstance(words, list):
        return {
            "word_timestamps": True,
            "segment_timestamps": bool(candidate.get("segments")),
            "classification": "native_word_timestamps",
            "reason": None,
            "word_record_count": len(words),
        }
    segments = candidate.get("segments") or []
    whisper = configuration.get("backend") == "whisper"
    return {
        "word_timestamps": False,
        "segment_timestamps": bool(segments),
        "classification": "v1_reading_duration_adjusted_segments"
        if whisper and segments
        else "segment_timestamps"
        if segments
        else "untimed_text",
        "reason": "V1 preserves reading-duration adjustments; these are not native word times"
        if whisper and segments
        else "Adapter provides no native word timing",
        "word_record_count": None,
    }


def _boundary_diagnostics(candidate: dict) -> dict:
    """Expose seam evidence without mapping whole subtitle cues onto timed words."""
    chunks = (candidate.get("raw") or {}).get("chunks") or []
    windows = [
        {
            "chunk_index": chunk.get("index"),
            "offset_seconds": chunk.get("offset_seconds"),
            "duration_seconds": chunk.get("duration_seconds"),
            "sha256": chunk.get("sha256"),
        }
        for chunk in chunks
    ]
    evidence = (candidate.get("native_evidence") or {}).get("overlap_reconciliation") or {}
    intervals = evidence.get("ownership_intervals") or []
    seams = [interval["end_seconds"] for interval in intervals[:-1]]
    if not seams:
        seams = [
            (earlier["offset_seconds"] + earlier["duration_seconds"] + later["offset_seconds"]) / 2
            for earlier, later in pairwise(windows)
            if all(
                isinstance(value, (float, int))
                for value in (
                    earlier["offset_seconds"],
                    earlier["duration_seconds"],
                    later["offset_seconds"],
                )
            )
        ]
    return {
        "chunk_windows": windows,
        "seam_seconds": seams,
        "strategy": evidence.get("strategy"),
        "rejected_native_records": evidence.get("rejected_record_count"),
        "temporal_conflict_count": len(evidence.get("disagreements") or []),
        "duplicate_diagnostics_count": len(evidence.get("duplicates") or []),
        "error_metrics": None,
        "error_metrics_unavailable_reason": (
            "No independently verified word-to-audio alignment is declared. Subtitle cue "
            "overlap and native ASR times cannot establish seam-specific word errors. "
            "Use the recorded windows and rejected alternatives for listening review."
        ),
        "note": "Temporal conflicts and rejected alternatives are diagnostics, not counted ASR errors.",
    }


def _inference_measurements(manifest: dict) -> dict:
    historical = manifest.get("historical_inference")
    source = historical if isinstance(historical, dict) else manifest
    return {
        "measurement_source": "historical_inference" if historical else "candidate_inference",
        "inference_run_id": source.get("source_run_id") if historical else manifest.get("run_id"),
        "timings_seconds": source.get("timings_seconds") or {},
        "resources": source.get("resources") or {},
        "runtime": source.get("runtime") or {},
        "execution": source.get("execution") or {},
        "replay": {
            "timings_seconds": manifest.get("timings_seconds") or {},
            "resources": manifest.get("resources") or {},
        }
        if historical
        else None,
        "note": "Historical inference measurements are separate from CPU replay/evaluation runtime.",
    }


def _reference_binding(plan: dict, job: dict) -> tuple[Path, dict, dict]:
    binding = (plan.get("evaluation") or {}).get("samples", {}).get(job["sample_id"])
    if not isinstance(binding, dict):
        raise TypeError("No explicit reference binding for this sample")
    reference_path = Path(binding["reference_path"]).expanduser().resolve(strict=True)
    if sha256_file(reference_path) != binding["reference_sha256"]:
        raise ValueError("Frozen reference SHA256 changed; create a new plan for a new revision")
    reference = read_json(reference_path)
    quality = reference_quality(reference)
    if quality["tier"] != binding["reference_quality_tier"]:
        raise ValueError("Declared reference quality tier does not match the frozen reference")
    if binding.get("sample_manifest_path"):
        sample_manifest = Path(binding["sample_manifest_path"]).expanduser().resolve(strict=True)
        if sha256_file(sample_manifest) != binding.get("sample_manifest_sha256"):
            raise ValueError("Frozen sample manifest SHA256 changed")
    identity = reference.get("input_identity") or {}
    if not identity:
        raise ValueError("Batch reference must declare input identity, not just text")
    expected_audio = job["inference"]["audio_sha256"]
    if identity.get("audio_sha256") and identity["audio_sha256"] != expected_audio:
        raise ValueError("Reference audio identity differs from the planned sample")
    return reference_path, reference, binding


def _quality_label(tier: str) -> str:
    return "verified verbatim" if tier == "verified_verbatim" else f"approximate ({tier})"


def aggregate_cells(cells: list[dict]) -> list[dict]:
    """Sum edit counts and denominators within each condition and reference tier."""
    grouped = {}
    for cell in cells:
        if cell.get("status") != "complete":
            continue
        key = (cell["condition"], cell["reference_quality_tier"])
        group = grouped.setdefault(
            key,
            {
                "condition": key[0],
                "reference_quality_tier": key[1],
                "score_interpretation": _quality_label(key[1]),
                "sample_ids": [],
                "metrics": {},
            },
        )
        group["sample_ids"].append(cell["sample_id"])
        for metric in ("wer", "cer"):
            for variant in ("raw", "normalized"):
                measured = cell["metrics"][metric][variant]
                total = (
                    group["metrics"]
                    .setdefault(metric, {})
                    .setdefault(
                        variant,
                        dict.fromkeys(
                            (
                                "reference_units",
                                "hypothesis_units",
                                "substitutions",
                                "deletions",
                                "insertions",
                            ),
                            0,
                        ),
                    )
                )
                for name in tuple(total):
                    total[name] += measured[name]
    for group in grouped.values():
        group["sample_ids"].sort()
        group["sample_count"] = len(group["sample_ids"])
        for variants in group["metrics"].values():
            for metric in variants.values():
                errors = sum(metric[name] for name in ("substitutions", "deletions", "insertions"))
                metric["errors"] = errors
                metric["rate"] = (
                    errors / metric["reference_units"] if metric["reference_units"] else None
                )
                metric["reason"] = None if metric["reference_units"] else "No reference units"
    return [grouped[key] for key in sorted(grouped)]


def _control_regressions(cells: list[dict]) -> None:
    controls = {
        (cell["sample_id"], cell["reference_sha256"], cell["reference_quality_tier"]): cell
        for cell in cells
        if cell.get("status") == "complete" and cell["condition"] == "parakeet-control"
    }
    for cell in cells:
        if cell.get("status") != "complete":
            continue
        control = controls.get(
            (cell["sample_id"], cell["reference_sha256"], cell["reference_quality_tier"])
        )
        difference = None
        if control:
            difference = {}
            for metric in ("wer", "cer"):
                difference[metric] = {}
                for variant in ("raw", "normalized"):
                    current = cell["metrics"][metric][variant]["rate"]
                    baseline = control["metrics"][metric][variant]["rate"]
                    difference[metric][variant] = (
                        current - baseline if current is not None and baseline is not None else None
                    )
        cell["versus_parakeet_control"] = {
            "control_job_id": control["job_id"] if control else None,
            "rate_delta": difference,
            "reason": None
            if control
            else "Matching sample, reference revision and tier control is incomplete",
            "note": "Positive delta is a regression against this frozen reference; approximate scores stay approximate.",
        }


def _rate(value: float | None) -> str:
    return "unavailable" if value is None else f"{value * 100:.4f}%"


def _measurement_summary(envelope: dict) -> dict:
    inference = envelope["inference"]
    timing, resources = inference["timings_seconds"], inference["resources"]
    return {
        "measurement_source": inference["measurement_source"],
        "inference_run_id": inference["inference_run_id"],
        "wall_seconds": timing.get("wall_total"),
        "model_load_seconds": timing.get("model_load"),
        "transcription_seconds": timing.get("transcription"),
        "peak_process_gpu_memory_mib": resources.get("peak_process_gpu_memory_mib"),
        "peak_process_tree_rss_bytes": resources.get("peak_process_tree_rss_bytes"),
        "replay_wall_seconds": (inference.get("replay") or {})
        .get("timings_seconds", {})
        .get("wall_total"),
        "note": "Null values were not measured; complete source telemetry and explanations are in the per-cell export.",
    }


def _number_text(value) -> str:
    return "unavailable" if value is None else f"{value:.3f}"


def render_report(report: dict) -> str:
    lines = [
        "# Development ASR batch evaluation",
        "",
        (
            f"Plan `{report['plan_id']}`. {report['summary']['complete']} scored cells of "
            f"{report['summary']['expected_jobs']} planned cells. No GPU inference was launched by this evaluator."
        ),
        "",
        (
            "Verified verbatim and approximate subtitle distances are reported separately. "
            "Model comparison requires the same completed sample cohort; unfinished cells remain visible."
        ),
        "",
        "## Weighted corpus scores by reference quality",
        "",
        "Rates are total edits divided by total reference units, not means of scene percentages.",
        "",
        "| Condition | Reference tier | Samples | Normalized WER | Raw WER | Normalized CER | Raw CER |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for group in report["corpus"]:
        metrics = group["metrics"]
        lines.append(
            f"| {group['condition']} | {group['score_interpretation']} | {group['sample_count']} | "
            f"{_rate(metrics['wer']['normalized']['rate'])} | {_rate(metrics['wer']['raw']['rate'])} | "
            f"{_rate(metrics['cer']['normalized']['rate'])} | {_rate(metrics['cer']['raw']['rate'])} |"
        )
    lines += [
        "",
        "## Every planned cell",
        "",
        "| Sample | Condition | Status / tier | Normalized WER | Raw WER | Normalized CER | Raw CER | Normalized WER S/D/I | Delta vs Parakeet |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | --- | ---: |",
    ]
    for cell in report["cells"]:
        if cell["status"] != "complete":
            lines.append(
                f"| {cell['sample_id']} | {cell['condition']} | {cell['status']} | — | — | — | — | — | — |"
            )
            continue
        metrics = cell["metrics"]
        normalized = metrics["wer"]["normalized"]
        delta = cell["versus_parakeet_control"]["rate_delta"]
        delta = _rate(delta["wer"]["normalized"]) if delta else "unavailable"
        lines.append(
            f"| {cell['sample_id']} | {cell['condition']} | {_quality_label(cell['reference_quality_tier'])} | "
            f"{_rate(normalized['rate'])} | {_rate(metrics['wer']['raw']['rate'])} | "
            f"{_rate(metrics['cer']['normalized']['rate'])} | {_rate(metrics['cer']['raw']['rate'])} | "
            f"{normalized['substitutions']}/{normalized['deletions']}/{normalized['insertions']} | {delta} |"
        )
    lines += [
        "",
        "## Inference resources and native evidence",
        "",
        (
            "Original inference measurements are shown even when the candidate was reconstructed by CPU replay. "
            "Replay runtime remains separate in each export. GPU figures here measure the process; whole-device "
            "utilization and all reserve/guard telemetry remain in the original resource object."
        ),
        "",
        "| Sample / condition | Inference wall s | Model load s | Transcription s | Process GPU MiB | Process tree RSS MiB | Timing | Rejected / conflicts |",
        "| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for cell in report["cells"]:
        if cell["status"] != "complete":
            continue
        measurement, boundary = cell["inference_measurements"], cell["chunk_boundary"]
        rss = measurement["peak_process_tree_rss_bytes"]
        lines.append(
            f"| {cell['sample_id']} / {cell['condition']} | {_number_text(measurement['wall_seconds'])} | "
            f"{_number_text(measurement['model_load_seconds'])} | {_number_text(measurement['transcription_seconds'])} | "
            f"{_number_text(measurement['peak_process_gpu_memory_mib'])} | "
            f"{_number_text(rss / 1024**2 if rss is not None else None)} | "
            f"{cell['native_timing']['classification']} | "
            f"{boundary['rejected_native_records']} / {boundary['temporal_conflict_count']} |"
        )
    lines += ["", "## Evidence and limitations", "", OPTIMIZATION_REQUIRED, ""]
    for cell in report["cells"]:
        if cell.get("evaluation_artifact"):
            lines.append(
                f"- `{cell['job_id']}`: [{cell['sample_id']} / {cell['condition']}]"
                f"({cell['evaluation_artifact']}); exact reference `{cell['reference_sha256']}`."
            )
        elif cell.get("issues"):
            lines.append(f"- `{cell['job_id']}`: {'; '.join(cell['issues'])}")
    lines += [
        "",
        (
            "Per-cell JSON preserves all raw/normalized edit counts, model identity, configuration, "
            "reference revision, inference loading/runtime/RAM/GPU telemetry, timing availability and "
            "chunk/seam diagnostics. Replay resources and historical inference measurements stay separate."
        ),
        "",
        (
            "Seam error scores remain unavailable without independently verified word timing. "
            "Rejected alternatives and temporal conflicts do not themselves count as ASR errors. "
            "Holdout titles are never evaluated by this development workflow."
        ),
        "",
    ]
    return "\n".join(lines)


def evaluate_batch(plan_path: Path, state_path: Path, output_root: Path) -> Path:
    """Score completed explicitly bound jobs; preserve failures and pending cells."""
    from .asr_batch import validate_plan

    plan_path, state_path = plan_path.resolve(strict=True), state_path.resolve(strict=True)
    plan, state = validate_plan(plan_path), read_json(state_path)
    plan_sha, state_sha = sha256_file(plan_path), sha256_file(state_path)
    if plan.get("kind") != "asr_batch_plan" or state.get("kind") != "asr_batch_state":
        raise ValueError("Expected an ASR batch plan and state")
    if state.get("plan_id") != plan.get("plan_id") or state.get("plan_sha256") != plan_sha:
        raise ValueError("Batch state does not bind this exact frozen plan")
    jobs = plan.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Batch plan needs explicitly enumerated jobs")
    if len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("Duplicate planned job ID")
    if len({(job["sample_id"], job["condition"]) for job in jobs}) != len(jobs):
        raise ValueError("Duplicate sample/condition cells would double-count corpus scores")
    output_root = output_root.expanduser().resolve()
    inputs = []
    for item in (plan.get("evaluation") or {}).get("samples", {}).values():
        inputs.extend(
            Path(item[name]).expanduser().resolve()
            for name in ("reference_path", "sample_manifest_path")
            if item.get(name)
        )
    inputs.extend(
        Path(binding["run_dir"]).expanduser().resolve() / "manifest.json"
        for binding in (state.get("jobs") or {}).values()
        if binding.get("run_dir")
    )
    if any(output_root.is_relative_to(path.parent) for path in inputs):
        raise ValueError(
            "Evaluation output must be outside original input/reference/run directories"
        )
    identifier = datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    destination = output_root / "reports" / identifier
    destination.mkdir(parents=True, exist_ok=False)
    adapter_files = (
        "asr_batch_reports.py",
        "asr_batch.py",
        "reference_evaluation.py",
        "evaluation.py",
        "phase1_evaluation.py",
        "screening.py",
        "artifacts.py",
    )
    evaluator_identity = {name: sha256_file(Path(__file__).parent / name) for name in adapter_files}
    cells = []
    for job in jobs:
        cell = {key: job[key] for key in ("job_id", "sample_id", "title", "split", "condition")}
        cell.update(status="pending", issues=[])
        cells.append(cell)
        # Reject a mislabeled holdout before even opening its reference.
        title = "".join(character for character in job["title"].casefold() if character.isalnum())
        if job["split"] != "development" or "blackmirror" in title or "rickandmorty" in title:
            cell.update(
                status="excluded_holdout",
                issues=["Holdout is reserved and cannot enter development evaluation"],
            )
            continue
        binding = (state.get("jobs") or {}).get(job["job_id"])
        if not binding or binding.get("status") != "complete":
            cell["status"] = binding.get("status", "pending") if binding else "pending"
            cell["issues"] = [str(binding["error"])] if binding and binding.get("error") else []
            continue
        try:
            manifest = _validate_binding(job, binding)
            run_dir = Path(binding["run_dir"]).expanduser().resolve(strict=True)
            candidate_path = artifact_path(run_dir, manifest["artifacts"]["transcript"])
            candidate = read_json(candidate_path)
            candidate_sha = sha256_file(candidate_path)
            if candidate_sha != binding["transcript_sha256"]:
                raise ValueError("Candidate transcript no longer matches the frozen state binding")
            reference_path, reference, reference_binding = _reference_binding(plan, job)
            evaluated = evaluate_candidate(
                candidate_path, reference_path, "asr-only", run_dir=run_dir
            )
            if evaluated["issues"] or evaluated["metrics"] is None:
                raise ValueError("; ".join(evaluated["issues"]) or "No evaluation metrics")
            # Refuse scores if either finalized artifact changed during evaluation.
            if (
                sha256_file(candidate_path) != candidate_sha
                or sha256_file(reference_path) != reference_binding["reference_sha256"]
                or sha256_file(run_dir / "manifest.json") != binding["manifest_sha256"]
            ):
                raise ValueError("Frozen evaluation inputs changed while scoring")
            envelope = {
                "schema_version": 1,
                "kind": "asr_batch_evaluation",
                "created_at": utc_now(),
                "plan_id": plan["plan_id"],
                "plan_sha256": plan_sha,
                "job": {
                    key: job[key]
                    for key in (
                        "job_id",
                        "sample_id",
                        "title",
                        "split",
                        "condition",
                        "configuration",
                        "model",
                    )
                },
                "binding": binding,
                "candidate": {"path": str(candidate_path), "sha256": candidate_sha},
                "reference": reference_binding,
                "evaluation": evaluated,
                "model_identity": manifest.get("models") or {},
                "effective_configuration": manifest.get("configuration") or {},
                "evaluator_adapter_sha256": evaluator_identity,
                "native_timing": _timing_availability(candidate, job["configuration"]),
                "chunk_boundary": _boundary_diagnostics(candidate),
                "inference": _inference_measurements(manifest),
                "reference_sample_identity": reference.get("input_identity"),
            }
            evaluation_path = destination / "evaluations" / f"{job['job_id']}.json"
            if evaluation_path.parent != destination / "evaluations":
                raise ValueError("Job ID cannot contain path components")
            write_json(evaluation_path, envelope)
            cell.update(
                status="complete",
                metrics=evaluated["metrics"],
                reference_quality_tier=evaluated["reference_quality"]["tier"],
                reference_sha256=reference_binding["reference_sha256"],
                reference_revision=reference_binding.get("reference_revision"),
                candidate_sha256=candidate_sha,
                evaluation_artifact=str(evaluation_path.relative_to(destination)),
                evaluation_sha256=sha256_file(evaluation_path),
                inference_measurements=_measurement_summary(envelope),
                native_timing=envelope["native_timing"],
                chunk_boundary=envelope["chunk_boundary"],
            )
        except (OSError, ValueError, TypeError, KeyError) as exc:
            cell.update(status="evaluation_failed", issues=[str(exc)])
    _control_regressions(cells)
    if sha256_file(plan_path) != plan_sha or sha256_file(state_path) != state_sha:
        raise ValueError("Plan or state changed while evaluating; export is not finalized")
    counts = Counter(cell["status"] for cell in cells)
    report = {
        "schema_version": 1,
        "kind": "asr_batch_report",
        "created_at": utc_now(),
        "plan_id": plan["plan_id"],
        "plan": {"path": str(plan_path), "sha256": plan_sha},
        "state": {"path": str(state_path), "sha256": state_sha},
        "evaluator_adapter_sha256": evaluator_identity,
        "summary": {
            "expected_jobs": len(cells),
            "complete": counts["complete"],
            "statuses": dict(counts),
        },
        "cells": cells,
        "corpus": aggregate_cells(cells),
        "required_optimization": OPTIMIZATION_REQUIRED,
        "limitations": [
            "Compare model corpus scores only when sample cohorts and reference revisions match.",
            "Verified and approximate scores are never pooled across quality tiers.",
            "No inference is launched by evaluation; holdout samples are excluded.",
            "Chunk-boundary diagnostics do not establish acoustic errors without independent word timing.",
        ],
    }
    write_json(destination / "report.json", report)
    write_text(destination / "report.md", render_report(report))
    write_json(
        destination / "manifest.json",
        {
            "schema_version": 1,
            "kind": "asr_batch_report_manifest",
            "status": "complete",
            "plan_id": plan["plan_id"],
            "plan_sha256": plan_sha,
            "state_sha256": state_sha,
            "report_sha256": sha256_file(destination / "report.json"),
            "created_at": utc_now(),
        },
    )
    return destination
