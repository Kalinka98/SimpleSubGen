"""Reconstruct one saved ASR hypothesis without media, models or references."""

from __future__ import annotations

import copy
import hashlib
import platform
import time
from pathlib import Path

from .artifacts import (
    artifact_path,
    create_run,
    read_json,
    sha256_file,
    utc_now,
    write_json,
    write_text,
)

STRATEGIES = ("timestamp-iou", "midpoint-ownership")
DEFAULT_OUTPUT_ROOT = Path("data/benchmarks/phase1/reconciliation")


def add_commands(commands) -> None:
    command = commands.add_parser(
        "experiment-reconcile", help="Replay saved ASR words without models or reference access"
    )
    command.add_argument("--run", required=True, type=Path)
    command.add_argument("--strategy", required=True, choices=STRATEGIES)
    command.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)


def dispatch(args) -> int:
    directory = replay_reconciliation(
        args.run, strategy=args.strategy, output_root=args.output_root
    )
    manifest = read_json(directory / "manifest.json")
    print(f"Run: {directory}")
    if manifest["error"]:
        print(f"Replay failed: {manifest['error']['message']}")
    return int(manifest["status"] != "complete")


def _snapshot(path: Path) -> tuple[dict, str, str]:
    """Read exactly one allowed JSON artifact and retain its original serialization."""
    before = sha256_file(path)
    document = read_json(path)
    payload = path.read_bytes().decode("utf-8")
    if hashlib.sha256(payload.encode("utf-8")).hexdigest() != before:
        raise ValueError("Source artifact changed while preparing replay")
    return document, payload, before


def _resources() -> dict:
    reason = "Offline replay does not sample RAM, GPU or storage telemetry"
    return {
        "peak_process_tree_rss_bytes": None,
        "peak_process_gpu_memory_mib": None,
        "minimum_host_available_ram_bytes": None,
        "peak_device_used_memory_mib": None,
        "minimum_device_free_memory_mib": None,
        "peak_scratch_bytes": None,
        "peak_run_storage_bytes": None,
        "unavailable_reason": reason,
        "process_gpu_memory_error": reason,
        "guard_error": None,
    }


def replay_reconciliation(run_dir: Path, *, strategy: str, output_root: Path | None = None) -> Path:
    """Save a new candidate; source runs and their unrelated artifacts are never written.

    Only the source manifest and its declared generated transcript are opened.
    Native timing failures after creation leave a failed run with both snapshots.
    Historical inference measurements are provenance, never replay measurements.
    """
    started = time.perf_counter()
    if strategy not in STRATEGIES:
        raise ValueError(f"Unsupported reconciliation strategy: {strategy}")
    run_dir = Path(run_dir).resolve(strict=True)
    if not run_dir.is_dir():
        raise ValueError("--run must name an existing ASR run directory")
    manifest_path = artifact_path(run_dir, "manifest.json")
    source, manifest_payload, manifest_hash = _snapshot(manifest_path)
    experiment = source.get("experiment") or {}
    if (
        source.get("kind") != "run"
        or source.get("mode") != "experiment-asr"
        or not isinstance(experiment, dict)
        or experiment.get("task") != "asr"
    ):
        raise ValueError("Replay requires an experimental ASR run, never an evaluation reference")
    if source.get("status") != "complete":
        raise ValueError("Replay requires a complete source ASR run")
    relative = (source.get("artifacts") or {}).get("transcript")
    if not isinstance(relative, str) or not relative:
        raise ValueError("Source ASR run has no saved transcript")
    transcript_path = artifact_path(run_dir, relative)
    transcript, transcript_payload, transcript_hash = _snapshot(transcript_path)
    if transcript.get("kind") != "transcript" or transcript.get("input_provenance") not in {
        "asr_v1",
        "asr_experimental",
    }:
        raise ValueError(
            "Replay accepts generated ASR transcripts, never corrected text or references"
        )
    if not isinstance(source.get("input"), dict) or not source["input"].get("sha256"):
        raise ValueError("Source ASR run needs its original input fingerprint")
    declared = transcript.get("input_identity") or {}
    if declared.get("sha256") and declared["sha256"] != source["input"]["sha256"]:
        raise ValueError("Source transcript and run input fingerprints disagree")

    directory, manifest = create_run(
        Path(output_root) if output_root is not None else DEFAULT_OUTPUT_ROOT,
        manifest_path,
        "experiment-asr",
    )
    lineage = {
        "source_run_id": source.get("run_id", run_dir.name),
        "source_run_directory": str(run_dir),
        "source_manifest_sha256": manifest_hash,
        "source_transcript_sha256": transcript_hash,
        "source_transcript_artifact": relative,
        "source_manifest_snapshot": "source-manifest.json",
        "source_transcript_snapshot": "source-transcript.json",
    }
    manifest.update(
        status="running",
        started_at=utc_now(),
        input=copy.deepcopy(source["input"]),
        configuration={
            **copy.deepcopy(source.get("configuration") or {}),
            "operation": "offline_reconciliation_replay",
            "reconciliation_strategy": strategy,
        },
        experiment={**copy.deepcopy(experiment), "operation": "offline_reconciliation_replay"},
        models=copy.deepcopy(source.get("models") or {}),
        resources=_resources(),
        replay={
            **lineage,
            "strategy": strategy,
            "reference_access": False,
            "models_loaded": False,
            "media_access": False,
        },
        historical_inference={
            "source_run_id": lineage["source_run_id"],
            "timings_seconds": copy.deepcopy(source.get("timings_seconds") or {}),
            "resources": copy.deepcopy(source.get("resources") or {}),
            "runtime": copy.deepcopy(source.get("runtime") or {}),
            "execution": copy.deepcopy(source.get("execution") or {}),
            "note": "Measurements from the original inference run; not measured by replay",
        },
        runtime={
            "python": platform.python_version(),
            "operation": "stdlib_only_offline_reconciliation",
            "adapter_sha256": {"replay.py": sha256_file(Path(__file__))},
        },
        execution={
            "operation": "offline_reconciliation_replay",
            "models_loaded": False,
            "media_access": False,
            "reference_access": False,
            "network_access": False,
            "note": "Reads only the selected run manifest and its generated ASR transcript",
        },
    )
    for key in ("audio", "origin", "processed_media_seconds", "sample_id"):
        if key in source:
            manifest[key] = copy.deepcopy(source[key])
    try:
        write_text(directory / "source-manifest.json", manifest_payload)
        write_text(directory / "source-transcript.json", transcript_payload)
        manifest["artifacts"].update(
            replay_source_manifest="source-manifest.json",
            replay_source_transcript="source-transcript.json",
        )
        write_json(directory / "manifest.json", manifest)
        from .reconciliation import reconstruct_transcript

        manifest["runtime"]["adapter_sha256"]["reconciliation.py"] = sha256_file(
            Path(__file__).with_name("reconciliation.py")
        )
        manifest["runtime"]["adapter_sha256"]["audio.py"] = sha256_file(
            Path(__file__).with_name("audio.py")
        )
        reconciliation_started = time.perf_counter()
        try:
            candidate = reconstruct_transcript(transcript, strategy)
        finally:
            manifest["timings_seconds"]["reconciliation"] = (
                time.perf_counter() - reconciliation_started
            )
        candidate["replay"] = {**lineage, "strategy": strategy}
        write_json(directory / "transcript.json", candidate)
        manifest["artifacts"]["transcript"] = "transcript.json"
        manifest["replay"]["candidate_transcript_sha256"] = sha256_file(
            directory / "transcript.json"
        )
        native = candidate.get("native_evidence") or {}
        diagnostics = native.get("overlap_reconciliation") or {}
        manifest["replay"]["parameters"] = {
            "strategy": strategy,
            "method": diagnostics.get("method"),
            "parameters": copy.deepcopy(diagnostics.get("parameters")),
            "ownership_intervals": diagnostics.get("ownership_intervals"),
            "output_representation": diagnostics.get("output_representation"),
            "native_timing": "Native timestamps with original chunk offsets; no reference input",
        }
        if (
            sha256_file(manifest_path) != manifest_hash
            or sha256_file(transcript_path) != transcript_hash
        ):
            raise ValueError("Source artifacts changed during replay")
        manifest["replay"]["source_artifacts_unchanged"] = True
        manifest["status"] = "complete"
    except Exception as exc:  # noqa: BLE001 - Retain failed replay artifacts for diagnosis.
        manifest["status"] = "failed"
        manifest["error"] = {"type": type(exc).__name__, "message": str(exc)}
    finally:
        manifest["finished_at"] = utc_now()
        manifest["timings_seconds"]["wall_total"] = time.perf_counter() - started
        from .output_quality import assess_run

        manifest["output_assessment"] = assess_run(directory, manifest)
        write_json(directory / "manifest.json", manifest)
    return directory
