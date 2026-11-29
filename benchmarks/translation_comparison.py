"""Compare immutable completed translation matrices without running inference.

Corpus BLEU/chrF++ are copied from the paired evaluator's native corpus scores.
They are never arithmetic means of scene scores and never semantic judgments.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text
from .prepared_translation_evaluation import bind_prepared_translation
from .translation_execution import _plan, _prepared_job, _validate_receipt, _validate_saved_binding, bind_run
from .translation_quality import SCREENING_VERSION, screen_translation

VERSION = "paired-translation-matrix-comparison-v1"
COHORTS = {"original_embedded", "ai_assisted_text_review"}


def _same(left: dict, right: dict) -> bool:
    return (
        bool(left.get("path") and right.get("path") and left.get("sha256"))
        and Path(left["path"]).resolve() == Path(right["path"]).resolve()
        and left["sha256"] == right.get("sha256")
    )


def _verified(identity: dict, label: str) -> Path:
    path = Path(identity["path"]).resolve(strict=True)
    if sha256_file(path) != identity["sha256"]:
        raise ValueError(f"{label} bytes differ from the immutable identity")
    return path


def _report(path: Path) -> tuple[dict, dict, dict]:
    report = read_json(path)
    manifest = read_json(path.parent / "manifest.json")
    if (
        report.get("kind") != "translation_cohort_evaluation"
        or report.get("status") != "complete"
        or manifest.get("kind") != "translation_cohort_evaluation_manifest"
        or manifest.get("files", {}).get(path.name) != sha256_file(path)
    ):
        raise ValueError("Expected a completed immutable paired evaluation report")
    for name, digest in manifest["files"].items():
        artifact = (path.parent / name).resolve(strict=True)
        if not artifact.is_relative_to(path.parent) or sha256_file(artifact) != digest:
            raise ValueError("Paired evaluation manifest artifact changed")
    plan_path = _verified(report["plan"], "Prepared plan")
    plan, _ = _plan(plan_path)
    state_path = _verified(report["execution_state"], "Execution state")
    state = read_json(state_path)
    _verified(report["reference_cohort"], "Reference cohort")
    if state.get("kind") != "translation_execution_state" or not _same(state["plan"], report["plan"]):
        raise ValueError("Execution state does not bind the exact prepared plan")
    if set(state["jobs"]) != {job["job_id"] for job in plan["jobs"]}:
        raise ValueError("Execution state job set differs from the prepared plan")
    jobs = {job["job_id"]: job for job in plan["jobs"]}
    rows = report.get("candidates", [])
    if (
        len(rows) != len(jobs)
        or {row["job_id"] for row in rows} != set(jobs)
        or report.get("evaluated_candidate_count") != len(rows)
        or report.get("evaluated_reference_pairs") != 2 * len(rows)
        or report.get("unexecuted_job_count") != 0
        or any(entry.get("status") != "complete" for entry in state["jobs"].values())
    ):
        raise ValueError("Both paired matrices must include every completed prepared job exactly once")
    scenes = {scene["sample_id"]: scene for scene in plan["scenes"]}
    if len(scenes) != len(plan["scenes"]) or any(scene.get("split") != "development" for scene in scenes.values()):
        raise ValueError("Comparison requires unique development scenes only")
    by_condition = defaultdict(list)
    for row in rows:
        by_condition[row["condition"]].append(row["sample_id"])
    if any(len(samples) != len(scenes) or set(samples) != set(scenes) for samples in by_condition.values()):
        raise ValueError("Every condition must cover the identical complete scene set")
    return report, plan, state


def _number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and value >= 0


def _timings(timings: dict | None, source_chars: int, unit_count: int) -> dict:
    timings = timings or {}
    translation, wall = timings.get("translation_bg"), timings.get("wall_total")
    translation = translation if _number(translation) else None
    wall = wall if _number(wall) else None
    return {
        "translation_seconds": translation,
        "translation_seconds_unavailable_reason": None if translation is not None else "Native translation_bg timing was not recorded",
        "wall_seconds": wall,
        "wall_seconds_unavailable_reason": None if wall is not None else "Native wall_total timing was not recorded; no sum of partial timings substituted",
        "recorded_timings_seconds": timings,
        "translation_timing_scope": "translation_bg stage elapsed time including generation/decoding/screening; fingerprinting/loading/unloading excluded; not CUDA kernel time",
        "wall_timing_scope": "Recorded benchmark-run wall_total; excludes unrecorded Docker startup and scheduler gaps",
        "source_characters_per_translation_second": source_chars / translation if translation else None,
        "owned_units_per_translation_second": unit_count / translation if translation else None,
        "throughput_unavailable_reason": None if translation else "Positive native translation_bg timing is required",
    }


def _native_tokens(units: list[dict]) -> dict:
    rows = []
    for unit in units:
        native = unit.get("generation") or {}
        rows.append({"unit_id": unit["unit_id"], "source_characters": len(unit["source_text"]),
                     "generation": native, "output_nonempty": bool(unit["text"].strip()),
                     "raw_output_preserved": unit.get("raw_output") == unit["text"]})
    sums = {}
    for name in ("input_tokens", "output_tokens"):
        values = [row["generation"].get(name) for row in rows]
        available = all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in values)
        sums[name] = sum(values) if available else None
        sums[name + "_unavailable_reason"] = None if available else "At least one owned unit lacks native token telemetry; partial sums are not substituted"
    return {"units": rows, **sums,
            "eos_observed_units": sum(row["generation"].get("ended_with_eos") is True for row in rows),
            "eos_unknown_or_absent_units": sum(row["generation"].get("ended_with_eos") is not True for row in rows),
            "generation_cap_flagged_units": sum(bool(row["generation"].get("output_token_limit_reached") or row["generation"].get("sequence_limit_reached")) for row in rows),
            "interpretation": "Native token counts depend on tokenizer and include runtime-documented special tokens; EOS/caps do not establish semantic correctness"}


def _container_evidence(entry: dict, plan: dict, job: dict, prepared: dict) -> dict:
    """Use an exact matching successful attempt, never directory recency."""
    matched = []
    for value in entry.get("attempts", []):
        path = Path(value).resolve(strict=True)
        attempt = read_json(path)
        if (attempt.get("status") == "complete" and attempt.get("run_id") == prepared["run_id"]
                and attempt.get("job_id") == job["job_id"]):
            matched.append((path, attempt))
    if len(matched) > 1:
        raise ValueError("Completed candidate has ambiguous matching execution attempts")
    if matched:
        path, attempt = matched[0]
        command, _ = _prepared_job(plan, job)
        if attempt.get("command_argv") != command or not _same(attempt.get("plan", {}), prepared["plan"]):
            raise ValueError("Container attempt differs from the exact prepared command/plan")
        identity = attempt.get("container_receipt")
        if identity is None:
            return {"actual_image_id": None, "unavailable_reason": "Matching historical attempt contains no daemon container receipt", "attempt": file_identity(path)}
        receipt_path = _verified(identity, "Container receipt")
        receipt = read_json(receipt_path)
        _validate_receipt(receipt, command, plan["models"][job["backend"]]["image_id"])
        return {"actual_image_id": receipt["image_id"], "unavailable_reason": None,
                "attempt": file_identity(path), "receipt": identity,
                "observed_host_config": receipt.get("host_config"), "observed_mounts": receipt.get("mounts")}
    binding = entry["binding"]
    evidence = binding.get("execution_evidence", {})
    unavailable = evidence.get("unavailable_container_receipt")
    if unavailable is not None:
        receipt = read_json(_verified(unavailable, "Unavailable container receipt"))
        if receipt.get("status") != "unavailable":
            raise ValueError("Adopted candidate unavailable receipt has conflicting observations")
    return {"actual_image_id": None,
            "unavailable_reason": binding.get("runtime_observation_limitation") or "No matching recorded daemon container receipt; image identity remains planned-command evidence",
            "receipt": unavailable}


def _candidate(row: dict, report: dict, plan: dict, state: dict) -> tuple[dict, dict]:
    job = next(job for job in plan["jobs"] if job["job_id"] == row["job_id"])
    binding = state["jobs"][row["job_id"]]["binding"]
    _validate_saved_binding(binding, job)
    prepared = bind_prepared_translation(Path(report["plan"]["path"]), job["job_id"], Path(binding["run_path"]))
    for key in ("job_id", "sample_id", "condition", "run_id", "unit_count", "configuration", "model"):
        if row.get(key) != prepared.get(key):
            raise ValueError(f"Paired candidate {key} differs from the actual completed run")
    for key in ("candidate", "transcript", "frozen_units"):
        if not _same(row[key], prepared[key]):
            raise ValueError(f"Paired candidate {key} identity mismatch")
        _verified(row[key], key)
    if not _same(row["prepared_plan"], report["plan"]):
        raise ValueError("Paired candidate belongs to a different preparation")
    frozen = read_json(prepared["frozen_units"]["path"])
    native = bind_run(plan, job, Path(binding["run_path"]), frozen["units"])
    translated = read_json(prepared["candidate"]["path"])
    pairs, seen = [], set()
    for pair in row["paired_evaluations"]:
        name = pair["cohort"]
        if name in seen or name not in COHORTS:
            raise ValueError("Candidate requires the two distinct original and AI-assisted reference cohorts")
        seen.add(name)
        _verified(pair["reference"], "Bulgarian reference")
        evaluation = pair["evaluation"]
        if (evaluation.get("issues") or evaluation.get("candidate_sha256") != prepared["candidate"]["sha256"]
                or evaluation.get("reference_sha256") != pair["reference"]["sha256"]
                or evaluation.get("source_sha256") != prepared["transcript"]["sha256"]):
            raise ValueError("Paired lexical score does not bind the exact source/candidate/reference")
        pairs.append({"cohort": name, "reference": pair["reference"], "metrics": evaluation["metrics"],
                      "reference_quality": evaluation["reference_quality"],
                      "score_label": evaluation.get("score_label")})
    if seen != COHORTS:
        raise ValueError("Candidate is missing a paired reference cohort")
    source_chars = sum(len(unit["text"]) for unit in frozen["units"])
    expanded = screen_translation(translated, frozen)
    result = {
        "job_id": row["job_id"], "sample_id": row["sample_id"], "condition": row["condition"],
        "matrix": "refinement" if plan.get("parent_preparation") else "original",
        "backend": job["backend"], "strategy": job["strategy"], "run_id": row["run_id"],
        "run_path": binding["run_path"], "prepared_plan": report["plan"],
        "candidate": prepared["candidate"], "transcript": prepared["transcript"],
        "frozen_units": prepared["frozen_units"], "english_lineage": prepared["english_lineage"],
        "source_characters": source_chars, "unit_count": len(frozen["units"]),
        "target_characters": sum(len(unit["text"]) for unit in translated["units"]),
        "model": prepared["model"], "configuration": prepared["configuration"],
        "actual_precision": native["assessment"]["actual_precision"],
        "resources": native["resources"], "execution": native["execution"],
        "runtime": native["runtime"], "execution_evidence": binding.get("execution_evidence", {}),
        "container_runtime": _container_evidence(state["jobs"][row["job_id"]], plan, job, prepared),
        "execution_identity_limitation": binding.get("runtime_observation_limitation"),
        "timing": _timings(native["timings_seconds"], source_chars, len(frozen["units"])),
        "native_tokens_and_termination": _native_tokens(translated["units"]),
        "output_completeness": {key: native["assessment"][key] for key in (
            "execution_successful", "owned_unit_count", "one_nonempty_output_per_owned_unit", "raw_outputs_preserved", "structurally_valid")},
        "legacy_screening": {"origin": "Persisted screening from the original inference artifacts; not overwritten",
                             "units": [{"unit_id": unit["unit_id"], "screening": unit.get("screening")} for unit in translated["units"]]},
        "expanded_screening": expanded,
        "paired_lexical_evaluations": pairs,
    }
    return result, prepared["english_lineage"]


def _sum_complete(rows: list[dict], key: str, *, group: str) -> tuple[float | None, str | None]:
    values = [row[group].get(key) for row in rows]
    if all(_number(value) for value in values):
        return sum(values), None
    return None, f"At least one scene lacks {group}.{key}; incomplete totals are not substituted"


def _conditions(rows: list[dict], reports: list[dict]) -> list[dict]:
    corpus = {}
    for report in reports:
        for entry in report["corpus_metrics"]:
            key = entry["condition"], entry["cohort"]
            if key in corpus:
                raise ValueError("Duplicate saved native corpus metric identity")
            corpus[key] = entry
    groups = defaultdict(list)
    for row in rows:
        groups[row["condition"]].append(row)
    result = []
    for condition, values in sorted(groups.items()):
        paired = []
        for cohort in sorted(COHORTS):
            entry = corpus.pop((condition, cohort), None)
            if entry is None or entry["metrics"].get("scene_count") != len(values):
                raise ValueError("Native corpus metric must cover every identical scene; sentence BLEU is never averaged")
            for row in values:
                pair = next(pair for pair in row["paired_lexical_evaluations"] if pair["cohort"] == cohort)
                if pair["reference_quality"]["tier"] != entry["reference_quality_tier"]:
                    raise ValueError("Corpus reference quality tier differs from its paired scene scores")
            paired.append(entry)
        translation, translation_reason = _sum_complete(values, "translation_seconds", group="timing")
        wall, wall_reason = _sum_complete(values, "wall_seconds", group="timing")
        resource_max = {}
        for key in ("peak_process_tree_rss_bytes", "peak_process_gpu_memory_mib", "peak_device_used_memory_mib", "peak_scratch_bytes", "peak_run_storage_bytes"):
            observations = [row["resources"].get(key) for row in values]
            resource_max[key] = max(observations) if all(_number(value) for value in observations) else None
            resource_max[key + "_unavailable_reason"] = None if resource_max[key] is not None else "At least one scene lacks this measured resource peak"
        signals = Counter()
        legacy_signals, current_baseline_signals = Counter(), Counter()
        for row in values:
            signals.update(row["expanded_screening"]["summary"]["signal_counts"])
            for unit in row["legacy_screening"]["units"]:
                legacy_signals.update(signal["code"] for signal in (unit["screening"] or {}).get("signals", []))
            for unit in row["expanded_screening"]["units"]:
                current_baseline_signals.update(signal["code"] for signal in unit["baseline_screening"]["signals"])
        tokens = {}
        for key in ("input_tokens", "output_tokens"):
            total, reason = _sum_complete(values, key, group="native_tokens_and_termination")
            tokens[key], tokens[key + "_unavailable_reason"] = total, reason
        characters, units = sum(row["source_characters"] for row in values), sum(row["unit_count"] for row in values)
        detailed_timing = {}
        timing_keys = sorted({key for row in values for key in row["timing"]["recorded_timings_seconds"]})
        for key in timing_keys:
            observations = [row["timing"]["recorded_timings_seconds"].get(key) for row in values]
            available = all(_number(value) for value in observations)
            detailed_timing[key] = sum(observations) if available else None
            detailed_timing[key + "_unavailable_reason"] = None if available else "At least one scene lacks this native timing"
        result.append({"condition": condition, "backend": values[0]["backend"], "strategy": values[0]["strategy"],
                       "matrix": values[0]["matrix"], "scene_ids": sorted(row["sample_id"] for row in values),
                       "scene_count": len(values), "source_characters": characters, "owned_unit_count": units,
                       "target_characters": sum(row["target_characters"] for row in values),
                       "paired_corpus_metrics": paired,
                       "translation_seconds": translation, "translation_seconds_unavailable_reason": translation_reason,
                       "recorded_wall_seconds_sum": wall, "recorded_wall_seconds_unavailable_reason": wall_reason,
                       "recorded_timings_seconds_sum": detailed_timing,
                       "source_characters_per_translation_second": characters / translation if translation else None,
                       "owned_units_per_translation_second": units / translation if translation else None,
                       "native_tokens": tokens, "resource_maxima": resource_max,
                       "actual_precision_by_run": [{"run_id": row["run_id"], "precision": row["actual_precision"]} for row in values],
                       "eos_observed_units": sum(row["native_tokens_and_termination"]["eos_observed_units"] for row in values),
                       "generation_cap_flagged_units": sum(row["native_tokens_and_termination"]["generation_cap_flagged_units"] for row in values),
                       "legacy_screening_signal_counts": dict(sorted(legacy_signals.items())),
                       "current_baseline_screening_signal_counts": dict(sorted(current_baseline_signals.items())),
                       "expanded_screening_signal_counts": dict(sorted(signals.items())),
                       "expanded_screening_units_requiring_review": sum(row["expanded_screening"]["summary"]["units_requiring_review"] for row in values)})
    if corpus:
        raise ValueError("Saved corpus metrics include unrelated or duplicate conditions")
    return result


def compare_translation_matrices(parent_report_path: Path, child_report_path: Path, output_root: Path) -> Path:
    """Bind all fifty existing jobs and their saved paired scores; CPU-only."""
    parent_report_path, child_report_path = (path.resolve(strict=True) for path in (parent_report_path, child_report_path))
    parent, parent_plan, parent_state = _report(parent_report_path)
    child, child_plan, child_state = _report(child_report_path)
    if not _same(child_plan.get("parent_preparation", {}), parent["plan"]):
        raise ValueError("Refinement does not bind the exact original parent preparation")
    if not _same(parent["reference_cohort"], child["reference_cohort"]):
        raise ValueError("Both matrices must use the identical original reference cohort")
    child_binding = child.get("child_reference_binding") or {}
    if (child_binding.get("status") != "complete"
            or not _same(child_binding.get("parent_preparation", {}), parent["plan"])
            or not _same(child_binding.get("child_preparation", {}), child["plan"])
            or not _same(child_binding.get("reference_cohort", {}), parent["reference_cohort"])
            or child_binding.get("references_copied") is not False):
        raise ValueError("Child evaluation requires explicit verified parent/reference compatibility")
    parent_scenes = {scene["sample_id"]: scene for scene in parent_plan["scenes"]}
    child_scenes = {scene["sample_id"]: scene for scene in child_plan["scenes"]}
    if set(parent_scenes) != set(child_scenes) or len(parent_scenes) != 5:
        raise ValueError("The two matrices must share exactly the same five development scenes")
    if len(parent["candidates"]) != 30 or len(child["candidates"]) != 20:
        raise ValueError("Expected the complete thirty-job original and twenty-job refinement matrices")
    if ({row["condition"] for row in parent["candidates"]} & {row["condition"] for row in child["candidates"]}):
        raise ValueError("Original and refinement conditions require distinct explicit identities")
    protected = [parent_report_path.parent, child_report_path.parent,
                 Path(parent["plan"]["path"]).parent, Path(child["plan"]["path"]).parent,
                 Path(parent["reference_cohort"]["path"]).parent]
    cohort = read_json(parent["reference_cohort"]["path"])
    reference_rows = {reference["sample_id"]: reference for reference in cohort.get("references", [])}
    if len(reference_rows) != len(cohort.get("references", [])) or set(reference_rows) != set(parent_scenes):
        raise ValueError("Original reference cohort must identify the same complete five-scene set")
    for reference in cohort.get("references", []):
        protected.extend(Path(reference[key]["path"]).parent for key in ("reference", "original_reference", "english_source"))
    output_root = output_root.resolve()
    if any(output_root.is_relative_to(path.resolve()) for path in protected):
        raise ValueError("Comparison output must stay outside immutable input and reference directories")
    for sample, original in parent_scenes.items():
        refined = child_scenes[sample]
        if (original["transcript"]["sha256"] != refined["transcript"]["sha256"]
                or not _same(original["english_source"], refined["english_source"])
                or original["audio_sha256"] != refined["audio_sha256"]):
            raise ValueError("Refinement changed frozen English bytes, reviewed source identity or audio lineage")
    rows, lineage, refs = [], {}, {}
    for report, plan, state in ((parent, parent_plan, parent_state), (child, child_plan, child_state)):
        for row in report["candidates"]:
            result, evidence = _candidate(row, report, plan, state)
            sample = row["sample_id"]
            if sample in lineage and lineage[sample] != evidence:
                raise ValueError("Candidates disagree on original English/audio/media lineage")
            lineage[sample] = evidence
            for pair in result["paired_lexical_evaluations"]:
                key = sample, pair["cohort"]
                expected_reference = reference_rows[sample]["original_reference" if pair["cohort"] == "original_embedded" else "reference"]
                if not _same(expected_reference, pair["reference"]):
                    raise ValueError("Candidate score reference differs from the original registered cohort")
                if key in refs and not _same(refs[key], pair["reference"]):
                    raise ValueError("Conditions use different Bulgarian reference identities")
                refs[key] = pair["reference"]
            rows.append(result)
    rows.sort(key=lambda row: (row["sample_id"], row["condition"]))
    conditions = _conditions(rows, [parent, child])
    report = {
        "schema_version": 1, "kind": "translation_matrix_comparison", "version": VERSION,
        "status": "complete", "created_at": utc_now(),
        "parent_evaluation": file_identity(parent_report_path), "child_evaluation": file_identity(child_report_path),
        "parent_preparation": parent["plan"], "child_preparation": child["plan"],
        "parent_execution_state": parent["execution_state"], "child_execution_state": child["execution_state"],
        "reference_cohort": parent["reference_cohort"], "candidate_count": len(rows),
        "paired_evaluation_count": 2 * len(rows), "condition_count": len(conditions), "scene_count": len(lineage),
        "candidates": rows, "conditions": conditions,
        "screening_version": SCREENING_VERSION, "inference_performed": False,
        "semantic_assessment": None,
        "limitations": [
            "chrF++ and BLEU measure lexical similarity, not semantic fidelity; faithful alternatives can score lower. No model ranking or semantic verdict is inferred.",
            "Corpus metrics are the saved native corpus scores over complete scenes, never arithmetic means of sentence or scene BLEU.",
            "All Bulgarian reference cohorts remain unverified. AI-assisted text review neither verifies audio nor defines the only acceptable translation.",
            "Translation throughput counts assigned/owned source characters, excludes loading and fingerprinting, and does not measure faithfully translated content: omissions can make a condition appear faster. Recorded wall time includes recorded loading/fingerprinting; unit throughput depends on grouping.",
            "Native tokenizer counts and special-token conventions differ across models; counts are preserved per unit rather than treated as common linguistic units.",
            "RSS sums can count shared pages repeatedly. Process GPU memory is separate from whole-device memory, which includes other applications; peaks are sampled.",
            "Successful execution, complete ownership, EOS and no generation cap do not establish semantic correctness. Screening detections are review evidence only.",
            "Worker hashes describe loaded benchmark code. Actual Docker identity evidence is separately pinned when available; the adopted historical NLLB run has an unavailable daemon receipt.",
            "Owned translation-group timing envelopes are not target subtitle cues. Synchronization/readability cannot be inferred from group envelopes.",
        ],
        "implementation_sha256": sha256_file(Path(__file__)),
    }
    destination = output_root / ("translation-comparison-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12])
    destination.mkdir(parents=True, exist_ok=False)
    write_json(destination / "report.json", report)
    write_text(destination / "report.md", render_translation_comparison(report))
    write_json(destination / "manifest.json", {
        "schema_version": 1, "kind": "translation_matrix_comparison_manifest",
        "files": {name: sha256_file(destination / name) for name in ("report.json", "report.md")},
        "inputs": {"parent_evaluation": report["parent_evaluation"], "child_evaluation": report["child_evaluation"]},
    })
    return destination


def render_translation_comparison(report: dict) -> str:
    def number(value: float | None) -> str:
        return "unavailable" if value is None else f"{value:.3f}"

    lines = ["# Fifty-job translation comparison", "",
             f"{report['candidate_count']} existing jobs; {report['paired_evaluation_count']} paired scores; no inference performed.", "",
             "Lexical overlap is separate from semantic quality. Corpus BLEU is scored over complete scenes, never averaged.", "",
             "| Condition | Cohort | Corpus chrF++ | Corpus BLEU | Translation s | Recorded wall s | Source chars/s | Units |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for condition in report["conditions"]:
        for pair in condition["paired_corpus_metrics"]:
            lines.append(f"| {condition['condition']} | {pair['cohort']} | {number(pair['metrics'].get('chrf_plus_plus'))} | {number(pair['metrics'].get('bleu'))} | {number(condition['translation_seconds'])} | {number(condition['recorded_wall_seconds_sum'])} | {number(condition['source_characters_per_translation_second'])} | {condition['owned_unit_count']} |")
    lines += ["", "## Per-scene lexical scores", "",
              "| Scene | Condition | Cohort | chrF++ | BLEU | Translation s | Wall s |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for row in report["candidates"]:
        for pair in row["paired_lexical_evaluations"]:
            lines.append(f"| {row['sample_id']} | {row['condition']} | {pair['cohort']} | {number(pair['metrics'].get('chrf_plus_plus'))} | {number(pair['metrics'].get('bleu'))} | {number(row['timing']['translation_seconds'])} | {number(row['timing']['wall_seconds'])} |")
    lines += ["", "Exact candidate/source/unit/model identities, full native per-unit token/termination telemetry, precision, measured resources, and both screening versions are in `report.json`.", "", "## Limitations", ""]
    lines.extend("- " + limitation for limitation in report["limitations"])
    return "\n".join(lines) + "\n"
