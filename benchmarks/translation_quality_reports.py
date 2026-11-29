"""Reference-independent review reports over explicit saved translation bindings."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text
from .prepared_translation_evaluation import bind_prepared_translation
from .translation_execution import _identity_matches, _plan, _prepared_job, _validate_saved_binding
from .translation_quality import screen_translation


def quality_report(plan_path: Path, state_path: Path, output_root: Path) -> Path:
    """Read existing English/candidate files only; never launch or repair outputs."""
    plan_path, state_path = plan_path.resolve(strict=True), state_path.resolve(strict=True)
    plan, identity = _plan(plan_path)
    state = read_json(state_path)
    if state.get("kind") != "translation_execution_state" or not _identity_matches(state.get("plan", {}), plan_path):
        raise ValueError("Quality review needs the exact plan/state identity")
    if set(state["jobs"]) != {job["job_id"] for job in plan["jobs"]}:
        raise ValueError("Quality review state job IDs differ from the preparation")
    output_root = output_root.resolve()
    if output_root.is_relative_to(plan_path.parent) or output_root.is_relative_to(state_path.parent):
        raise ValueError("Use separate report storage outside immutable inputs and execution state")
    rows, signals = [], Counter()
    for job in plan["jobs"]:
        entry = state["jobs"][job["job_id"]]
        if entry["status"] != "complete":
            continue
        _validate_saved_binding(entry["binding"], job)
        _, units = _prepared_job(plan, job)
        bound = bind_prepared_translation(plan_path, job["job_id"], Path(entry["binding"]["run_path"]))
        document = read_json(bound["candidate"]["path"])
        result = screen_translation(document, units)
        for unit in result["units"]:
            signals.update(signal["code"] for signal in unit["signals"])
        rows.append({"job_id": job["job_id"], "sample_id": job["sample_id"],
                     "condition": job["condition"], "run_id": bound["run_id"],
                     "candidate": bound["candidate"], "transcript": bound["transcript"],
                     "frozen_units": bound["frozen_units"], "configuration": bound["configuration"],
                     "model": bound["model"], "review": result})
    if not rows:
        raise ValueError("No completed bound outputs to screen")
    output = output_root / ("translation-quality-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12])
    output.mkdir(parents=True, exist_ok=False)
    report = {"schema_version": 1, "kind": "translation_quality_review", "status": "complete",
              "created_at": utc_now(), "plan": identity, "state": file_identity(state_path),
              "jobs": rows, "job_count": len(rows),
              "owned_output_count": sum(len(row["review"]["units"]) for row in rows),
              "unit_signal_counts": dict(sorted(signals.items())),
              "inference_performed": False, "bulgarian_references_accessed": False,
              "text_modified": False,
              "limitations": ["Flags are fallible review evidence, not correctness judgments, repairs or automatic rejection.",
                              "EOS and complete ownership do not establish meaning preservation.",
                              "Terminology recurrence and neighboring-output similarity do not identify a correct translation."],
              "implementation": {name: sha256_file(Path(__file__).with_name(name))
                                 for name in ("translation_quality.py", "translation_quality_reports.py")}}
    write_json(output / "report.json", report)
    lines = ["# Translation output review signals", "",
             f"{len(rows)} saved jobs, {report['owned_output_count']} owned outputs. English source lineage checked; no inference, Bulgarian reference access or text modifications.", "",
             "| Condition | Sample | Units | Units with review signals |", "| --- | --- | ---: | ---: |"]
    for row in rows:
        units = row["review"]["units"]
        lines.append(f"| {row['condition']} | {row['sample_id']} | {len(units)} | {sum(bool(u['signals']) for u in units)} |")
    lines += ["", "Signal counts are evidence, not an error-rate estimate or model ranking.", ""]
    lines += [f"- {key}: {value}" for key, value in sorted(signals.items())]
    write_text(output / "report.md", "\n".join(lines) + "\n")
    write_json(output / "manifest.json", {"schema_version": 1, "kind": "translation_quality_manifest",
               "files": {name: sha256_file(output / name) for name in ("report.json", "report.md")},
               "inputs": {"plan": identity, "state": report["state"]}})
    return output
