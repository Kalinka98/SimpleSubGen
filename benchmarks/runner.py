"""Create isolated, explicit single-input benchmark runs."""

from __future__ import annotations

import math
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

from .artifacts import create_run, read_json, utc_now, write_json
from .telemetry import available_ram_bytes, stop_process, supervise


def container_limits() -> dict:
    """Record observable cgroup v2 ceilings separately from application measurements."""
    result = {}
    for name in ("memory.max", "memory.swap.max", "cpu.max"):
        try:
            value = (Path("/sys/fs/cgroup") / name).read_text().strip()
            result[name] = {"value": value, "reason": None}
        except OSError as exc:
            result[name] = {"value": None, "reason": str(exc)}
    return result


def validate_bounds(start: float, duration: float | None) -> None:
    if isinstance(start, bool) or not isinstance(start, (int, float)):
        raise ValueError("Clip start must be numeric")
    if not math.isfinite(start) or start < 0:
        raise ValueError("Clip start must be finite and nonnegative")
    if duration is not None and (
        isinstance(duration, bool) or not isinstance(duration, (int, float))
        or not math.isfinite(duration) or duration <= 0
    ):
        raise ValueError("Clip duration must be finite and positive")


def run_experiment(
    source: Path,
    mode: str,
    output_root: Path,
    *,
    start: float = 0.0,
    duration: float | None = None,
    language: str | None = None,
    targets: str | None = None,
    sample_id: str | None = None,
    allow_download: bool = False,
    min_available_ram_mib: int = 2048,
    min_free_disk_gib: float = 2.0,
    experiment: dict | None = None,
) -> Path:
    validate_bounds(start, duration)
    if mode not in {"run", "transcribe", "translate", "experiment-translate",
                    "experiment-asr", "experiment-av"}:
        raise ValueError("Unknown experiment mode")
    if mode.startswith("experiment-") != (experiment is not None):
        raise ValueError("Experimental modes require an explicit experimental request")
    if min_available_ram_mib < 0 or not math.isfinite(min_free_disk_gib) or min_free_disk_gib < 0:
        raise ValueError("Resource reserves must be finite and nonnegative")
    run_dir, manifest = create_run(output_root, source, mode)
    request = {
        "schema_version": 1, "mode": mode, "source": str(source.resolve()),
        "start": start, "duration": duration, "language": language, "targets": targets,
        "allow_download": allow_download,
    }
    if experiment is not None:
        if allow_download:
            raise ValueError("Experimental inference is offline; prepare assets separately")
        request["experiment"] = experiment
        manifest["experiment"] = {"task": experiment["task"], "backend": experiment["backend"]}
    manifest.update(sample_id=sample_id, execution={
        "offline_requested": not allow_download,
        "network_sandbox": False,
        "min_available_ram_mib": min_available_ram_mib,
        "min_free_disk_gib": min_free_disk_gib,
    })
    write_json(run_dir / "request.json", request)
    write_json(run_dir / "manifest.json", manifest)
    started = time.perf_counter()
    process = None
    try:
        if experiment is not None:
            # HF offline flags do not cover Torch Hub or every auxiliary library.
            # Require a loopback-only namespace rather than trusting library settings.
            interfaces = [name for _, name in socket.if_nameindex()]
            manifest["execution"]["container_limits"] = container_limits()
            manifest["execution"]["network_interfaces"] = interfaces
            manifest["execution"]["network_sandbox"] = bool(interfaces) and set(interfaces) <= {"lo"}
            write_json(run_dir / "manifest.json", manifest)
            if not manifest["execution"]["network_sandbox"]:
                raise RuntimeError("Experimental inference requires a loopback-only network namespace; use Docker --network none")
        available = available_ram_bytes()
        if available is not None and available < min_available_ram_mib * 1024**2:
            raise RuntimeError("Insufficient available host RAM for the configured reserve")
        if shutil.disk_usage(run_dir).free < min_free_disk_gib * 1024**3:
            raise RuntimeError("Insufficient free disk space for the configured reserve")
        environment = os.environ.copy()
        environment["HF_HUB_DISABLE_TELEMETRY"] = "1"
        environment["DO_NOT_TRACK"] = "1"
        environment["HF_HUB_OFFLINE"] = "0" if allow_download else "1"
        environment["TRANSFORMERS_OFFLINE"] = "0" if allow_download else "1"
        with (run_dir / "worker.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-u", "-m", "benchmarks._worker", str(run_dir)],
                stdout=log, stderr=subprocess.STDOUT, env=environment,
                start_new_session=True,
            )
            if experiment is None:
                resources = supervise(process, run_dir, min_available_ram_mib, min_free_disk_gib)
            else:
                resources = supervise(process, run_dir, min_available_ram_mib, min_free_disk_gib,
                                      experiment.get("min_free_vram_mib", 0))
        manifest = read_json(run_dir / "manifest.json")
        manifest["resources"] = resources
        manifest["worker_exit_code"] = process.wait()
        if resources["guard_error"] or process.returncode != 0 or manifest["status"] != "complete":
            manifest["status"] = "failed"
            manifest["error"] = resources["guard_error"] or manifest["error"] or (
                f"Worker exited with status {process.returncode}; inspect worker.log"
            )
    except (Exception, KeyboardInterrupt) as exc:
        if process is not None:
            stop_process(process)
        manifest = read_json(run_dir / "manifest.json")
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    finally:
        # The supervisor owns all subprocesses; this directory was created for this run only.
        shutil.rmtree(run_dir / "scratch", ignore_errors=True)
        manifest["timings_seconds"]["wall_total"] = time.perf_counter() - started
        if process is not None:
            manifest["worker_exit_code"] = process.returncode
        if experiment is not None:
            from .output_quality import assess_run

            manifest["output_assessment"] = assess_run(run_dir, manifest)
        manifest["finished_at"] = utc_now()
        write_json(run_dir / "manifest.json", manifest)
    return run_dir
