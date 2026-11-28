"""Read-only qualitative comparisons for isolated experiments and V1 artifacts.

Translation blocks retain source spans for review. They do not provide translated
word alignment, subtitle timings or independent evidence of translation accuracy.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any

from .artifacts import artifact_path, read_json, sha256_file, validate_segments


def _task(manifest: dict) -> str | None:
    experiment = manifest.get("experiment") or {}
    task = experiment.get("task") if isinstance(experiment, dict) else None
    if task in {"translate", "asr", "av"}:
        return task
    return {
        "experiment-translate": "translate",
        "experiment-asr": "asr",
        "experiment-av": "av",
    }.get(manifest.get("mode"))


def _document(run_dir: Path, relative: str, kind: str | None = None) -> tuple[dict, str]:
    path = artifact_path(run_dir, relative)
    document = read_json(path)
    if kind and document.get("kind") != kind:
        raise ValueError(f"Expected {kind} artifact: {relative}")
    return document, sha256_file(path)


def _source(run_dir: Path, manifest: dict) -> tuple[dict | None, str | None]:
    artifacts = manifest.get("artifacts") or {}
    relative = artifacts.get("translation_input") or artifacts.get("transcript")
    if not relative:
        return None, None
    return _document(run_dir, relative, "transcript")


def _summary(run_dir: Path, manifest: dict) -> dict:
    from .output_quality import assess_run

    experiment = manifest.get("experiment") or {}
    return {
        "run_directory": str(run_dir),
        "run_id": manifest.get("run_id", run_dir.name),
        "mode": manifest.get("mode"),
        "status": manifest.get("status"),
        "error": manifest.get("error"),
        "backend": experiment.get("backend") if isinstance(experiment, dict) else None,
        "configuration": manifest.get("configuration") or {},
        "models": manifest.get("models") or {},
        "timings_seconds": manifest.get("timings_seconds") or {},
        "resources": manifest.get("resources") or {},
        "output_assessment": assess_run(run_dir, manifest),
        "outputs": {},
        "issues": [],
    }


def _flag_counts(units: list[dict]) -> dict:
    counts: Counter[str] = Counter()
    for unit in units:
        screening = unit.get("screening") or {}
        flags = (
            screening.get("signals", screening.get("flags", []))
            if isinstance(screening, dict)
            else screening
        )
        if isinstance(flags, dict):
            names = [name for name, flagged in flags.items() if flagged]
        elif isinstance(flags, list):
            names = [
                item if isinstance(item, str) else item.get("code", item.get("kind"))
                for item in flags
                if isinstance(item, (str, dict))
            ]
        else:
            names = []
        counts.update({name for name in names if isinstance(name, str)})
    return dict(sorted(counts.items()))


def _baseline_units(document: dict, source: dict | None) -> list[dict]:
    # V1 uses one translation per source segment. Do not infer source mappings if
    # an artifact has a different segment count.
    segments = validate_segments(document.get("segments"))
    source_segments = validate_segments(source.get("segments")) if source else []
    mapped = len(segments) == len(source_segments)
    units = []
    for index, segment in enumerate(segments):
        source_segment = source_segments[index] if mapped else None
        source_text = source_segment["text"] if source_segment else None
        units.append(
            {
                "unit_id": f"v1-{index + 1:06d}",
                "source_ids": [f"s{index + 1:06d}"] if mapped else [],
                "source_text": source_text,
                "text": segment["text"],
                "start": source_segment["start"] if source_segment else None,
                "end": source_segment["end"] if source_segment else None,
                "span_semantics": "source segment span; not translated alignment",
                "generation": None,
                "screening": _screen_baseline(
                    source_text,
                    segment["text"],
                    document.get("language"),
                    source.get("language") if source else None,
                ),
                "status": "complete",
                "error": None,
            }
        )
    return units


def _screen_baseline(
    source: str | None, text: str, language: str | None, source_language: str | None
) -> dict:
    from .screening import screen_output

    return screen_output(
        source or "", text, source_language=source_language, target_language=language
    )


def _translation_view(run_dir: Path, manifest: dict) -> tuple[dict, dict]:
    view = _summary(run_dir, manifest)
    source, source_hash = _source(run_dir, manifest)
    hashes = set()
    artifacts = manifest.get("artifacts") or {}
    for language, relative in (artifacts.get("translations") or {}).items():
        try:
            document, artifact_hash = _document(run_dir, relative, "translation")
            declared = document.get("source_transcript_sha256")
            if declared:
                hashes.add(declared)
            if source_hash and declared and source_hash != declared:
                raise ValueError("Translation source hash differs from the saved frozen transcript")
            units = document.get("units")
            if units is None:
                units = _baseline_units(document, source)
            if not isinstance(units, list) or any(not isinstance(unit, dict) for unit in units):
                raise ValueError("Translation units must be a list of objects")
            view["outputs"][language] = {
                "language": document.get("language", language),
                "artifact_sha256": artifact_hash,
                "source_transcript_sha256": declared or source_hash,
                "input_provenance": document.get("input_provenance"),
                "method": document.get("method"),
                "unit_count": len(units),
                "failed_unit_count": sum(
                    bool(unit.get("error")) or unit.get("status") == "failed" for unit in units
                ),
                "screening_counts": _flag_counts(units),
                "units": units,
            }
        except (OSError, ValueError, TypeError, KeyError) as exc:
            view["issues"].append(f"translation:{language}: {exc}")
    if source_hash:
        hashes.add(source_hash)
    if not hashes and _task(manifest) == "translate":
        # A failed model load may have produced no output, but its frozen input
        # identity still makes the failed attempt relevant to this comparison.
        candidate = (manifest.get("input") or {}).get("sha256")
        if candidate:
            hashes.add(candidate)
    if len(hashes) != 1:
        raise ValueError("Missing or ambiguous frozen transcript identity")
    identity = {"task": "translate", "source_transcript_sha256": next(iter(hashes))}
    return identity, view


def _asr_view(run_dir: Path, manifest: dict) -> tuple[dict, dict]:
    view = _summary(run_dir, manifest)
    identity = {
        "task": "asr",
        "audio_sha256": (manifest.get("audio") or {}).get("sha256")
        or (manifest.get("input") or {}).get("sha256"),
    }
    if not identity["audio_sha256"]:
        raise ValueError("Missing audio fingerprint")
    relative = (manifest.get("artifacts") or {}).get("transcript")
    if relative:
        try:
            document, artifact_hash = _document(run_dir, relative, "transcript")
            segments = validate_segments(document.get("segments", []))
            view["outputs"]["transcript"] = {
                "language": document.get("language"),
                "artifact_sha256": artifact_hash,
                "input_provenance": document.get("input_provenance"),
                "text": document.get("text", " ".join(s["text"] for s in segments)),
                "segments": segments,
                "native_evidence": document.get("native_evidence"),
                "unavailable_native_evidence": document.get("unavailable_native_evidence"),
            }
        except (OSError, ValueError, TypeError, KeyError) as exc:
            view["issues"].append(f"transcript: {exc}")
    return identity, view


def _av_view(run_dir: Path, manifest: dict) -> tuple[dict, dict]:
    view = _summary(run_dir, manifest)
    configuration = manifest.get("configuration") or {}
    source = manifest.get("input") or {}
    mode = configuration.get("av_mode") or configuration.get("task") or configuration.get("mode")
    if mode not in {"recognize-audio", "recognize-av", "verify-av"}:
        raise ValueError("Missing audiovisual experiment mode")
    identity = {
        "task": "av-verification" if mode == "verify-av" else "av-recognition",
        "media_sha256": source.get("sha256"),
        "selected_stream_index": source.get(
            "selected_stream_index", configuration.get("stream_index")
        ),
        "clip_start_seconds": source.get("clip_start_seconds", configuration.get("start", 0.0)),
        "clip_duration_seconds": source.get("clip_duration_seconds", configuration.get("duration")),
    }
    if not identity["media_sha256"]:
        raise ValueError("Missing audiovisual media fingerprint")
    if mode == "verify-av":
        identity["candidate_sha256"] = (manifest.get("candidate") or {}).get("sha256") or (
            configuration.get("candidate_sha256")
        )
        if not identity["candidate_sha256"]:
            raise ValueError("Missing verification candidate fingerprint")
    view["av_mode"] = mode
    for name, relative in (manifest.get("artifacts") or {}).items():
        if name in {
            "verification",
            "recognition",
            "transcript",
            "av_output",
            "audiovisual",
        } and isinstance(relative, str):
            try:
                document, artifact_hash = _document(run_dir, relative)
                view["outputs"][name] = {"artifact_sha256": artifact_hash, "document": document}
            except (OSError, ValueError, TypeError, KeyError) as exc:
                view["issues"].append(f"{name}: {exc}")
    return identity, view


def compare_experiments(run_dirs: list[Path]) -> dict[str, Any]:
    """Read artifacts only; never re-evaluate references or rewrite saved baselines."""
    manifests, rejected = [], []
    for supplied in run_dirs:
        run_dir = Path(supplied).resolve()
        try:
            manifest = read_json(run_dir / "manifest.json")
            if manifest.get("kind") != "run":
                raise ValueError("Expected a benchmark run manifest")
            manifests.append((run_dir, manifest))
        except (OSError, ValueError, TypeError) as exc:
            rejected.append({"run_directory": str(run_dir), "reason": str(exc)})
    requested = {_task(manifest) for _, manifest in manifests} - {None}
    if not requested:
        requested = {"translate", "asr"}
    groups = {}
    for run_dir, manifest in manifests:
        task = _task(manifest)
        tasks = [task] if task else [item for item in ("translate", "asr") if item in requested]
        if not tasks:
            rejected.append({"run_directory": str(run_dir), "reason": "Run has no requested task"})
        for selected in tasks:
            try:
                identity, view = {"translate": _translation_view, "asr": _asr_view, "av": _av_view}[
                    selected
                ](run_dir, manifest)
                key = json.dumps(identity, sort_keys=True)
                group = groups.setdefault(key, {"identity": identity, "runs": []})
                group["runs"].append(view)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                rejected.append(
                    {"run_directory": str(run_dir), "task": selected, "reason": str(exc)}
                )
    task_counts = Counter(group["identity"]["task"] for group in groups.values())
    for group in groups.values():
        languages = [set(run["outputs"]) for run in group["runs"]]
        group["common_outputs"] = sorted(set.intersection(*languages)) if languages else []
        group["quality_comparable"] = False
        group["quality_comparison_reason"] = (
            "Qualitative comparison only; no references were accessed"
        )
    return {
        "schema_version": 1,
        "kind": "phase1_comparison",
        "compatible": bool(groups)
        and not rejected
        and all(count == 1 for count in task_counts.values()),
        "groups": list(groups.values()),
        "incompatible_runs": rejected,
        "limitations": [
            "Matching immutable inputs permit side-by-side review, not a claim of improved accuracy.",
            "No evaluation reference was accessed; WER, CER and semantic accuracy are unavailable.",
            "Translation screening flags require human review; they are not semantic accuracy scores.",
            "Block spans refer to source speech and do not establish translated subtitle alignment.",
            "Audio-only, audiovisual recognition and verification retain their distinct task identities.",
            "Resource measurements are sampled; missing measurements remain unavailable.",
        ],
    }


def render_experiment_report(report: dict) -> str:
    """Compact Markdown; complete source/output units remain in the JSON report."""

    def cell(value: Any, maximum: int | None = None) -> str:
        if value is None:
            return "unavailable"
        rendered = str(value).replace("|", r"\|").replace("\r", " ").replace("\n", " ")
        return rendered if maximum is None or len(rendered) <= maximum else rendered[:maximum] + "…"

    lines = [
        "# Phase 1 qualitative comparison",
        "",
        f"Compatible immutable inputs: {report.get('compatible', False)}",
        "",
        "No accuracy scores: references were not accessed. Full source/output rows are in JSON.",
        "",
    ]
    for index, group in enumerate(report.get("groups", []), 1):
        identity = group["identity"]
        lines += [
            f"## Group {index}: {cell(identity['task'])}",
            "",
            f"Input identity: `{cell(json.dumps(identity, sort_keys=True))}`",
            "",
            "| Run | Backend / strategy / route | Status | Wall seconds | Process GPU MiB | Process RSS bytes |",
            "| --- | --- | --- | ---: | ---: | ---: |",
        ]
        for run in group["runs"]:
            configuration = run.get("configuration") or {}
            resources = run.get("resources") or {}
            label = " / ".join(
                str(value)
                for value in (
                    run.get("backend") or "V1",
                    configuration.get("strategy", "isolated"),
                    configuration.get("route", "direct"),
                    run.get("av_mode"),
                )
                if value is not None
            )
            lines.append(
                "| "
                + " | ".join(
                    cell(value)
                    for value in (
                        run["run_id"],
                        label,
                        run["status"],
                        run["timings_seconds"].get("wall_total"),
                        resources.get("peak_process_gpu_memory_mib"),
                        resources.get("peak_process_tree_rss_bytes"),
                    )
                )
                + " |"
            )
        lines += [
            "",
            "| Run / language | Units | Failed units | Screening flags |",
            "| --- | ---: | ---: | --- |",
        ]
        for run in group["runs"]:
            for language, output in run["outputs"].items():
                if "units" not in output:
                    continue
                counts = output.get("screening_counts") or {}
                flags = ", ".join(f"{key}: {value}" for key, value in counts.items()) or "none"
                lines.append(
                    "| "
                    + " | ".join(
                        cell(value)
                        for value in (
                            f"{run['run_id']} / {language}",
                            output["unit_count"],
                            output["failed_unit_count"],
                            flags,
                        )
                    )
                    + " |"
                )
        lines.append("")
        for run in group["runs"]:
            if run.get("error"):
                lines += [f"{cell(run['run_id'])}: {cell(run['error'])}", ""]
            for issue in run.get("issues", []):
                lines += [f"{cell(run['run_id'])}: {cell(issue)}", ""]
            for language, output in run["outputs"].items():
                units = output.get("units")
                if units:
                    # Prefer a flagged example without implying it is a confirmed error.
                    examples = [unit for unit in units if _flag_counts([unit]) or unit.get("error")]
                    examples = (examples or units)[:2]
                    lines += [
                        f"### {cell(run['run_id'])} / {cell(language)} review samples",
                        "",
                        "| Source IDs | Source text | Output |",
                        "| --- | --- | --- |",
                    ]
                    for unit in examples:
                        lines.append(
                            "| "
                            + " | ".join(
                                cell(value, 180)
                                for value in (
                                    ", ".join(unit.get("source_ids", [])),
                                    unit.get("source_text"),
                                    unit.get("text"),
                                )
                            )
                            + " |"
                        )
                    lines += [
                        "",
                        "Display excerpts only; complete defective outputs are preserved in JSON.",
                        "",
                    ]
    if report.get("incompatible_runs"):
        lines += ["## Incompatible or unreadable runs", ""]
        for run in report["incompatible_runs"]:
            lines.append(f"- {cell(run.get('run_directory'))}: {cell(run.get('reason'))}")
        lines.append("")
    lines += ["## Limits", ""]
    lines.extend(f"- {cell(note)}" for note in report.get("limitations", []))
    return "\n".join(lines) + "\n"
