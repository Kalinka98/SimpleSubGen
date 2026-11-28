"""Best-effort Linux process-tree telemetry, without importing ML frameworks."""

from __future__ import annotations

import csv
import io
import os
import shutil
import signal
import subprocess
import time
from pathlib import Path

from .inspection import command, number

PRIVATE_PID_ENV = "SIMPLESUBGEN_BENCHMARK_PRIVATE_PID"


def process_tree(pid: int) -> set[int]:
    found, pending = set(), [pid]
    while pending:
        current = pending.pop()
        if current in found:
            continue
        found.add(current)
        try:
            children = Path(f"/proc/{current}/task/{current}/children").read_text()
            pending.extend(int(child) for child in children.split())
        except (OSError, ValueError):
            pass
    return found


def tree_rss_bytes(pids: set[int]) -> int | None:
    total, measured = 0, False
    for pid in pids:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    total += int(line.split()[1]) * 1024
                    measured = True
        except (OSError, ValueError):
            pass
    return total if measured else None


def available_ram_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def directory_bytes(directory: Path) -> int:
    total = 0
    for current, dirs, files in os.walk(directory, followlinks=False):
        dirs[:] = [d for d in dirs if not (Path(current) / d).is_symlink()]
        for name in files:
            path = Path(current) / name
            try:
                if not path.is_symlink():
                    total += path.stat().st_size
            except OSError:
                pass
    return total


def stop_process(process: subprocess.Popen) -> None:
    """Stop only the benchmark's separately created process group."""
    if process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    except ProcessLookupError:
        pass


def supervise(
    process: subprocess.Popen,
    run_dir: Path,
    min_available_ram_mib: int = 2048,
    min_free_disk_gib: float = 2.0,
    min_free_vram_mib: int = 0,
) -> dict:
    private_pid = os.environ.get(PRIVATE_PID_ENV) == "1"
    private_pid_reason = (
        "Private PID namespace prevents reliable mapping of NVIDIA host process IDs "
        "to the application process tree; process GPU memory is unavailable"
    )
    result = {
        "peak_process_tree_rss_bytes": None,
        "process_tree_rss_note": "Sampled sum of RSS; shared pages can be counted more than once",
        "minimum_host_available_ram_bytes": None,
        "peak_process_gpu_memory_mib": None,
        "process_gpu_memory_error": private_pid_reason if private_pid else None,
        "peak_device_used_memory_mib": None,
        "device_memory_note": "Whole-device usage includes other applications; sum across GPUs",
        "minimum_device_free_memory_mib": None,
        "peak_scratch_bytes": 0,
        "peak_run_storage_bytes": 0,
        "guard_error": None,
        "sample_interval_seconds": 0.25,
    }
    gpu_enabled = True
    next_slow_sample = 0.0
    try:
        while process.poll() is None:
            pids = process_tree(process.pid)
            rss = tree_rss_bytes(pids)
            if rss is not None:
                result["peak_process_tree_rss_bytes"] = max(
                    result["peak_process_tree_rss_bytes"] or 0, rss
                )
            available = available_ram_bytes()
            if available is not None:
                result["minimum_host_available_ram_bytes"] = min(
                    result["minimum_host_available_ram_bytes"] or available, available
                )
                if available < min_available_ram_mib * 1024**2:
                    result["guard_error"] = "Host available RAM crossed the configured reserve"
                    stop_process(process)
                    break
            now = time.monotonic()
            if now >= next_slow_sample:
                next_slow_sample = now + 1
                result["peak_scratch_bytes"] = max(
                    result["peak_scratch_bytes"], directory_bytes(run_dir / "scratch")
                )
                result["peak_run_storage_bytes"] = max(
                    result["peak_run_storage_bytes"], directory_bytes(run_dir)
                )
                if shutil.disk_usage(run_dir).free < min_free_disk_gib * 1024**3:
                    result["guard_error"] = "Filesystem free space crossed the configured reserve"
                    stop_process(process)
                    break
                if gpu_enabled:
                    device = command(
                        [
                            "nvidia-smi",
                            "--query-gpu=memory.used,memory.free",
                            "--format=csv,noheader,nounits",
                        ],
                        timeout=2,
                    )
                    apps = (
                        {"error": None, "stdout": ""}
                        if private_pid
                        else (
                            command(
                                [
                                    "nvidia-smi",
                                    "--query-compute-apps=pid,used_gpu_memory",
                                    "--format=csv,noheader,nounits",
                                ],
                                timeout=2,
                            )
                            if device["error"] is None
                            else device
                        )
                    )
                    if device["error"] or apps["error"]:
                        if private_pid:
                            result["device_memory_error"] = device["error"]
                        else:
                            result["process_gpu_memory_error"] = device["error"] or apps["error"]
                        gpu_enabled = False
                        if min_free_vram_mib:
                            result["guard_error"] = (
                                "GPU reserve cannot be verified: telemetry unavailable"
                            )
                            stop_process(process)
                            break
                    else:
                        devices = list(csv.reader(io.StringIO(device["stdout"])))
                        valid = [
                            row
                            for row in devices
                            if len(row) == 2
                            and all(number(cell.strip()) is not None for cell in row)
                        ]
                        if valid:
                            used = sum(float(row[0]) for row in valid)
                            free = sum(float(row[1]) for row in valid)
                            result["peak_device_used_memory_mib"] = max(
                                result["peak_device_used_memory_mib"] or 0, used
                            )
                            result["minimum_device_free_memory_mib"] = min(
                                result["minimum_device_free_memory_mib"]
                                if result["minimum_device_free_memory_mib"] is not None
                                else free,
                                free,
                            )
                            if (
                                min_free_vram_mib
                                and min(float(row[1]) for row in valid) < min_free_vram_mib
                            ):
                                result["guard_error"] = (
                                    "GPU free memory crossed the configured reserve"
                                )
                                stop_process(process)
                                break
                        elif min_free_vram_mib:
                            result["guard_error"] = (
                                "GPU reserve cannot be verified: no valid devices"
                            )
                            stop_process(process)
                            break
                        if not private_pid:
                            allocated, valid_apps = 0.0, True
                            for row in csv.reader(io.StringIO(apps["stdout"])):
                                if len(row) != 2 or not row[0].strip().isdigit():
                                    valid_apps = False
                                    continue
                                if int(row[0]) in pids:
                                    value = number(row[1].strip())
                                    if value is None:
                                        valid_apps = False
                                    else:
                                        allocated += value
                            if valid_apps:
                                result["peak_process_gpu_memory_mib"] = max(
                                    result["peak_process_gpu_memory_mib"] or 0, allocated
                                )
                            else:
                                result["process_gpu_memory_error"] = (
                                    "Unsupported GPU process telemetry"
                                )
            time.sleep(0.25)
    except BaseException:
        stop_process(process)
        raise
    result["peak_run_storage_bytes"] = max(
        result["peak_run_storage_bytes"], directory_bytes(run_dir)
    )
    if result["peak_process_tree_rss_bytes"] is None:
        result["process_tree_rss_error"] = "Process exited before sampling or /proc unavailable"
    if result["minimum_host_available_ram_bytes"] is None:
        result["host_available_ram_error"] = (
            "Host available RAM could not be read from /proc/meminfo"
        )
    if result["peak_process_gpu_memory_mib"] is None:
        result["process_gpu_memory_error"] = result["process_gpu_memory_error"] or (
            "Process exited before GPU sampling"
        )
    return result
