"""Small sequential launcher for the immutable Phase 3 translation preparation.

Only prepared English inputs are inspected. Evaluation references, inventories and
operator review files are never opened or passed to an inference process.
"""

from __future__ import annotations

import copy
import fcntl
import json
import os
import re
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

from .artifacts import file_identity, read_json, sha256_file, utc_now, write_json, write_text
from .frozen_translation import read_frozen_units
from .translation_preparation import PARAMETERS, _command


def _directory(root: Path, prefix: str) -> Path:
    result = root.resolve() / (
        prefix + datetime.now(UTC).strftime("%Y%m%dT%H%M%S") + "-" + uuid4().hex[:12]
    )
    result.mkdir(parents=True, exist_ok=False)
    return result


def _identity_matches(identity: dict, path: Path) -> bool:
    return (
        Path(identity.get("path", "")).resolve() == path.resolve()
        and identity.get("sha256") == sha256_file(path)
        and identity.get("size_bytes", path.stat().st_size) == path.stat().st_size
    )


def _plan(path: Path) -> tuple[dict, dict]:
    path = path.resolve(strict=True)
    plan = read_json(path)
    manifest = read_json(path.parent / "manifest.json")
    if (
        plan.get("kind") != "translation_benchmark_preparation"
        or plan.get("status") != "prepared_no_inference"
        or manifest.get("kind") != "translation_preparation_manifest"
        or manifest.get("files", {}).get(path.name) != sha256_file(path)
    ):
        raise ValueError("Expected the immutable completed translation preparation")
    jobs = plan.get("jobs", [])
    identifiers = [job.get("job_id") for job in jobs]
    if not jobs or len(identifiers) != len(set(identifiers)):
        raise ValueError("Prepared job identities must be unique")
    return plan, file_identity(path)


def _prepared_job(plan: dict, job: dict) -> tuple[list[str], list[dict]]:
    """Verify the precise command and source contract without opening references."""
    transcript = Path(job["transcript"]["path"]).resolve(strict=True)
    frozen = Path(job["frozen_units"]["path"]).resolve(strict=True)
    for path, identity in ((transcript, job["transcript"]), (frozen, job["frozen_units"])):
        if not _identity_matches(identity, path):
            raise ValueError(f"Prepared English inference input changed: {path}")
    model = plan["models"][job["backend"]]
    command = job["future_command_argv"]
    if command != _command(job, model, Path(job["output_root"])):
        raise ValueError("Prepared command differs from its source-only offline recipe")
    parameters = job.get("parameters", PARAMETERS)
    spec = {
        "strategy": job["strategy"],
        "route": job["route"],
        "frozen_units_sha256": job["frozen_units"]["sha256"],
        "max_chars": parameters["max_chars"],
        "block_seconds": parameters["max_seconds"],
        "gap_seconds": parameters["gap_seconds"],
        "context_units": parameters["context_units"],
    }
    if job["strategy"] == "bounded":
        spec.update(min_chars=parameters["min_chars"], target_chars=parameters["target_chars"])
    units = read_frozen_units(frozen, transcript, spec)
    source = read_json(transcript)
    scenes = [scene for scene in plan["scenes"] if scene.get("sample_id") == job["sample_id"]]
    if len(scenes) != 1 or scenes[0].get("split") != "development":
        raise ValueError("Only explicitly prepared development scenes are executable")
    scene = scenes[0]
    if (
        scene["transcript"] != job["transcript"]
        or scene["frozen_units"][job["strategy"]] != job["frozen_units"]
        or source.get("sample_id") != job["sample_id"]
        or source.get("source_identity", {}).get("sha256") != scene["english_source"]["sha256"]
        or job.get("target_language") != "bg"
        or job.get("route") != "direct"
    ):
        raise ValueError("Prepared job, scene and original English identities disagree")
    return [
        f"{os.getuid()}:{os.getgid()}" if s == "__CURRENT_UID_GID__" else s for s in command
    ], units


def initialize_execution(plan_path: Path, output_root: Path) -> Path:
    """Create one new state file, never rewrite the immutable preparation."""
    plan, identity = _plan(plan_path)
    for job in plan["jobs"]:
        _prepared_job(plan, job)
    destination = _directory(output_root, "translation-execution-")
    state = {
        "schema_version": 1,
        "kind": "translation_execution_state",
        "created_at": utc_now(),
        "plan": identity,
        "jobs": {
            job["job_id"]: {"status": "pending", "attempts": [], "binding": None}
            for job in plan["jobs"]
        },
        "policy": "Sequential prepared commands only; explicit successful run identities and SHA256 bindings; no semantic evaluation",
    }
    write_json(destination / "state.json", state)
    return destination / "state.json"


def _run_directory(stdout: str, job: dict) -> Path:
    matches = re.findall(r"^Run: (/output/runs/[A-Za-z0-9_-]+)\s*$", stdout, re.MULTILINE)
    if len(matches) != 1:
        raise ValueError("Expected exactly one explicit /output/runs/<run-id> in CLI output")
    relative = Path(matches[0]).relative_to("/output")
    root = Path(job["output_root"]).resolve(strict=True)
    run = (root / relative).resolve(strict=True)
    if not run.is_relative_to(root) or run.parent != root / "runs":
        raise ValueError("Reported run escapes its explicitly prepared output root")
    return run


def _observed_precision(backend: str, model: dict) -> dict:
    observed = model.get("observed_settings") or {}
    dtype = observed.get("model_dtype")
    quantization = observed.get("quantization") or {}
    if backend == "eurollm":
        valid = (
            quantization.get("load_in_4bit") is True
            and quantization.get("bnb_4bit_quant_type") == "nf4"
            and quantization.get("bnb_4bit_use_double_quant") is True
            and quantization.get("bnb_4bit_compute_dtype") == "float16"
        )
    else:
        expected = "bfloat16" if backend == "translategemma" else "float16"
        valid = dtype == expected and not quantization.get("load_in_4bit", False)
    return {"matches_prepared_precision": valid, "observed": observed}


def bind_run(plan: dict, job: dict, run: Path, units: list[dict]) -> dict:
    """Validate one exact completed run; inspect model outputs, never references."""
    run = run.resolve(strict=True)
    manifest = read_json(run / "manifest.json")
    request = read_json(run / "request.json")
    translated = read_json(run / "translation.bg.json")
    spec = request.get("experiment", {})
    parameters = job.get("parameters", PARAMETERS)
    expected = {
        "backend": job["backend"],
        "strategy": job["strategy"],
        "route": "direct",
        "targets": ["bg"],
        "frozen_units_sha256": job["frozen_units"]["sha256"],
        "model_path": "/model",
        "frozen_units": "/input/units.json",
        "max_chars": parameters["max_chars"],
        "block_seconds": parameters["max_seconds"],
        "gap_seconds": parameters["gap_seconds"],
        "context_units": parameters["context_units"],
        "max_new_tokens": 512,
        "nllb_max_length": 512,
        "repetition_penalty": 1.0,
        "min_free_vram_mib": 2048,
    }
    if job["strategy"] == "bounded":
        expected.update(min_chars=parameters["min_chars"], target_chars=parameters["target_chars"])
    if (
        manifest.get("status") != "complete"
        or manifest.get("run_id") != run.name
        or manifest.get("mode") != "experiment-translate"
        or request.get("mode") != "experiment-translate"
        or request.get("allow_download") is not False
        or request.get("source") != "/input/transcript.json"
        or any(spec.get(key) != value for key, value in expected.items())
    ):
        raise ValueError("Completed run differs from the prepared experiment request")
    if job["strategy"] == "context" and spec.get("context_output") != "plain":
        raise ValueError("Context output differs from the prepared plain-output experiment")
    if manifest.get("input", {}).get("sha256") != job["transcript"]["sha256"]:
        raise ValueError("Run input SHA256 differs from the frozen English transcript")
    for name, expected_hash in (
        ("source-transcript.json", job["transcript"]["sha256"]),
        ("units.json", job["frozen_units"]["sha256"]),
    ):
        if sha256_file(run / name) != expected_hash:
            raise ValueError(f"Copied inference input changed: {name}")
    if (
        translated.get("kind") != "translation"
        or translated.get("language") != "bg"
        or translated.get("source_language") != "en"
        or translated.get("source_transcript_sha256") != job["transcript"]["sha256"]
        or translated.get("method") != job["backend"]
        or translated.get("strategy") != job["strategy"]
        or translated.get("route") != "direct"
    ):
        raise ValueError("Translation output identity does not match the prepared job")
    rows = translated.get("units", [])
    if [row.get("unit_id") for row in rows] != [unit["unit_id"] for unit in units]:
        raise ValueError("Translation must account for every owned unit exactly once and in order")
    issues, telemetry = [], []
    for row, unit in zip(rows, units, strict=True):
        if (
            any(row.get(key) != unit[key] for key in ("source_ids", "start", "end"))
            or row.get("source_text") != unit["text"]
        ):
            raise ValueError("Translation unit changed source text, ownership or timing")
        ownership = row.get("source_ownership", {})
        if ownership.get("owned_char_span") != unit["owned_char_span"]:
            raise ValueError("Translation unit changed its owned character span")
        if row.get("error") or not isinstance(row.get("text"), str) or not row["text"].strip():
            raise ValueError("Translation has a failed, missing or empty output")
        raw = row.get("raw_output")
        if not isinstance(raw, str) or raw != row["text"]:
            raise ValueError("Raw plain output was not preserved unchanged")
        if raw.lstrip().startswith(("{", "[", "```")):
            issues.append({"unit_id": unit["unit_id"], "code": "unexpected_structured_output"})
        if re.search(
            r"(?im)^\s*(?:here(?:'s| is)|translation\s*:|the translation\s|explanation\s*:)", raw
        ):
            issues.append({"unit_id": unit["unit_id"], "code": "possible_surrounding_commentary"})
        generation = row.get("generation") or {}
        telemetry.append(
            {
                "unit_id": unit["unit_id"],
                "generation": generation,
                "screening": row.get("screening"),
            }
        )
        if not isinstance(generation.get("input_tokens"), int) or not isinstance(
            generation.get("output_tokens"), int
        ):
            issues.append(
                {"unit_id": unit["unit_id"], "code": "native_token_telemetry_unavailable"}
            )
        token_count, token_limit = (
            generation.get("input_tokens"),
            generation.get("input_token_limit"),
        )
        if (
            not isinstance(token_count, int)
            or not isinstance(token_limit, int)
            or token_count < 0
            or token_count > token_limit
            or generation.get("input_truncation_requested") is not False
        ):
            issues.append({"unit_id": unit["unit_id"], "code": "native_input_limit_not_confirmed"})
        if generation.get("ended_with_eos") is not True:
            issues.append({"unit_id": unit["unit_id"], "code": "final_eos_not_observed"})
        if generation.get("output_token_limit_reached") or generation.get("sequence_limit_reached"):
            issues.append({"unit_id": unit["unit_id"], "code": "generation_cap_reached"})
        issues.extend(
            {"unit_id": unit["unit_id"], **signal}
            for signal in (row.get("screening") or {}).get("signals", [])
        )
    model = manifest.get("models", {}).get(job["backend"], {})
    prepared_model = plan["models"][job["backend"]]
    if model.get("files") != prepared_model["historical_model_identity"]["files"]:
        raise ValueError("Actual loaded model file identities differ from the immutable model pin")
    precision = _observed_precision(job["backend"], model)
    if not precision["matches_prepared_precision"]:
        raise ValueError("Actual loaded dtype/quantization does not match the prepared condition")
    execution = manifest.get("execution", {})
    resources = manifest.get("resources", {})
    if (
        execution.get("network_sandbox") is not True
        or execution.get("offline_requested") is not True
        or execution.get("min_available_ram_mib") != 8192
        or execution.get("min_free_disk_gib") != 10
        or resources.get("guard_error") is not None
    ):
        raise ValueError(
            "Run did not preserve offline operation and the configured resource guards"
        )
    return {
        "job_id": job["job_id"],
        "run_id": manifest["run_id"],
        "run_path": str(run),
        "sample_id": job["sample_id"],
        "condition": job["condition"],
        "backend": job["backend"],
        "strategy": job["strategy"],
        "transcript": job["transcript"],
        "frozen_units": job["frozen_units"],
        "image_id": prepared_model["image_id"],
        "image_identity_note": "Exact SHA256 image in validated launch command; daemon availability/configuration checked separately",
        "artifacts": {
            name: file_identity(run / name)
            for name in (
                "manifest.json",
                "request.json",
                "translation.bg.json",
                "units.json",
                "source-transcript.json",
                "worker.log",
            )
        },
        "assessment": {
            "execution_successful": True,
            "owned_unit_count": len(units),
            "one_nonempty_output_per_owned_unit": True,
            "raw_outputs_preserved": True,
            "structurally_valid": not any(
                i["code"] in {"unexpected_structured_output", "possible_surrounding_commentary"}
                for i in issues
            ),
            "semantic_quality": "not_evaluated",
            "review_signals": issues,
            "unit_telemetry": telemetry,
            "actual_precision": precision,
        },
        "timings_seconds": manifest.get("timings_seconds"),
        "resources": resources,
        "runtime": manifest.get("runtime"),
        "execution": execution,
    }


def _validate_saved_binding(binding: dict, job: dict) -> None:
    required_artifacts = {
        "manifest.json",
        "request.json",
        "translation.bg.json",
        "units.json",
        "source-transcript.json",
        "worker.log",
    }
    run = Path(binding.get("run_path", "")).resolve(strict=True)
    if (
        binding.get("job_id") != job["job_id"]
        or binding.get("sample_id") != job["sample_id"]
        or binding.get("condition") != job["condition"]
        or binding.get("backend") != job["backend"]
        or binding.get("strategy") != job["strategy"]
        or binding.get("transcript") != job["transcript"]
        or binding.get("frozen_units") != job["frozen_units"]
        or binding.get("run_id") != run.name
        or run.parent != Path(job["output_root"]).resolve() / "runs"
        or set(binding.get("artifacts", {})) != required_artifacts
    ):
        raise ValueError("Completed run binding differs from the exact prepared job")
    for identity in binding["artifacts"].values():
        if not _identity_matches(identity, Path(identity["path"])):
            raise ValueError("A previously completed bound run artifact changed")
    for identity in binding.get("execution_evidence", {}).values():
        if not _identity_matches(identity, Path(identity["path"])):
            raise ValueError("Previously recorded execution evidence changed")


def _execute(command: list[str], directory: Path) -> tuple[subprocess.CompletedProcess, dict]:
    """Capture actual daemon configuration while the prepared container is alive."""
    cidfile = directory / "container.cid"
    actual_command = command[:2] + ["--cidfile", str(cidfile)] + command[2:]
    receipt = {
        "schema_version": 1,
        "kind": "translation_container_receipt",
        "actual_command_argv": actual_command,
        "status": "unavailable",
        "error": None,
    }
    process = subprocess.Popen(
        actual_command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
    )
    try:
        deadline = time.monotonic() + 10
        # Docker can create its CID file before inspect can resolve the object.
        # Retry observation within one bounded window, rather than treating the
        # first "no such object" response as the runtime configuration.
        while time.monotonic() < deadline and process.poll() is None:
            try:
                cid = cidfile.read_text(encoding="utf-8").strip()
                inspected = subprocess.run(
                    ["docker", "inspect", cid],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=2,
                )
                if inspected.returncode != 0:
                    raise ValueError(
                        "Docker inspect did not return the running container configuration"
                    )
                item = json.loads(inspected.stdout)[0]
                host = item["HostConfig"]
                receipt.update(
                    status="observed",
                    error=None,
                    container_id=item["Id"],
                    image_id=item["Image"],
                    host_config={
                        key: host.get(key)
                        for key in (
                            "Memory",
                            "MemorySwap",
                            "NanoCpus",
                            "NetworkMode",
                            "ReadonlyRootfs",
                            "DeviceRequests",
                        )
                    },
                    mounts=[
                        {key: mount.get(key) for key in ("Type", "Source", "Destination", "RW")}
                        for mount in item["Mounts"]
                        if mount.get("Type") == "bind"
                    ],
                )
                break
            except (OSError, ValueError, KeyError, IndexError, subprocess.TimeoutExpired) as error:
                receipt["error"] = f"{type(error).__name__}: {error}"
                time.sleep(0.1)
        write_json(directory / "container-receipt.json", receipt)
        stdout, stderr = process.communicate()
    except (Exception, KeyboardInterrupt):
        # The cidfile is unique to this attempt. Never stop any other container.
        try:
            cid = cidfile.read_text(encoding="utf-8").strip()
            if re.fullmatch(r"[a-f0-9]{64}", cid):
                subprocess.run(
                    ["docker", "stop", "--time", "10", cid],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=20,
                )
        except (OSError, subprocess.TimeoutExpired):
            pass
        if process.poll() is None:
            process.terminate()
        try:
            stdout, stderr = process.communicate(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            stdout, stderr = process.communicate()
        write_text(directory / "stdout.txt", stdout or "")
        write_text(directory / "stderr.txt", stderr or "")
        raise
    return subprocess.CompletedProcess(actual_command, process.returncode, stdout, stderr), receipt


def _validate_receipt(receipt: dict, command: list[str], image_id: str) -> None:
    host = receipt.get("host_config", {})
    expected_mounts = []
    for index, part in enumerate(command):
        if part != "--mount":
            continue
        values = dict(
            (value.split("=", 1) + [True])[:2] if "=" in value else (value, True)
            for value in command[index + 1].split(",")
        )
        expected_mounts.append(
            {
                "Type": "bind",
                "Source": values["src"],
                "Destination": values["dst"],
                "RW": not values.get("readonly", False),
            }
        )
    if (
        receipt.get("status") != "observed"
        or receipt.get("image_id") != image_id
        or host.get("Memory") != 16 * 1024**3
        or host.get("MemorySwap") != 16 * 1024**3
        or host.get("NanoCpus") != 4 * 10**9
        or host.get("NetworkMode") != "none"
        or host.get("ReadonlyRootfs") is not True
        or not any(
            "gpu" in group
            for device in host.get("DeviceRequests") or []
            for group in device.get("Capabilities") or []
        )
        or sorted(receipt.get("mounts", []), key=lambda mount: mount["Destination"])
        != sorted(expected_mounts, key=lambda mount: mount["Destination"])
    ):
        raise ValueError(
            "Actual Docker image, resource limits, GPU access or mounts differ from the prepared recipe"
        )


def adopt_completed_run(
    plan_path: Path,
    state_path: Path,
    job_id: str,
    attempt_path: Path,
    run_path: Path,
) -> Path:
    """Explicitly bind a completed run after an unavailable optional Docker receipt.

    This recovery does not execute inference or alter the failed attempt/run. It
    requires the successful CLI result, exact recorded run and all normal input,
    model, output and guard identities, plus actual worker cgroup observations.
    """
    state_path = state_path.resolve(strict=True)
    attempt_path = attempt_path.resolve(strict=True)
    run_path = run_path.resolve(strict=True)
    with state_path.with_suffix(".lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another launcher holds this execution state") from error
        plan, identity = _plan(plan_path)
        state = read_json(state_path)
        if state.get("kind") != "translation_execution_state" or not _identity_matches(
            state.get("plan", {}), plan_path
        ):
            raise ValueError("Execution state belongs to a different immutable preparation")
        jobs = [job for job in plan["jobs"] if job["job_id"] == job_id]
        if len(jobs) != 1 or set(state.get("jobs", {})) != {job["job_id"] for job in plan["jobs"]}:
            raise ValueError("Explicit adoption job must match the original plan and state")
        job = jobs[0]
        command, units = _prepared_job(plan, job)
        entry = state["jobs"][job_id]
        attempt = read_json(attempt_path)
        if (
            entry.get("status") != "failed"
            or str(attempt_path) not in entry.get("attempts", [])
            or attempt.get("kind") != "translation_execution_attempt"
            or attempt.get("job_id") != job_id
            or attempt.get("status") != "failed"
            or attempt.get("exit_code") != 0
            or attempt.get("command_argv") != command
            or not _identity_matches(attempt.get("plan", {}), plan_path)
            or Path(attempt.get("run_path", "")).resolve() != run_path
            or attempt.get("run_id") != run_path.name
            or "Actual Docker image, resource limits, GPU access or mounts differ"
            not in attempt.get("error", "")
        ):
            raise ValueError(
                "Adoption requires the exact recorded successful inference and receipt-only failure"
            )
        stdout_path, stderr_path = (
            attempt_path.parent / "stdout.txt",
            attempt_path.parent / "stderr.txt",
        )
        if _run_directory(stdout_path.read_text(encoding="utf-8"), job) != run_path:
            raise ValueError("CLI output identifies a different completed inference run")
        receipt_identity = attempt.get("container_receipt", {})
        receipt_path = attempt_path.parent / "container-receipt.json"
        if not _identity_matches(receipt_identity, receipt_path):
            raise ValueError("Original unavailable receipt changed")
        receipt = read_json(receipt_path)
        actual_command = (
            command[:2] + ["--cidfile", str(attempt_path.parent / "container.cid")] + command[2:]
        )
        if (
            receipt.get("status") != "unavailable"
            or receipt.get("actual_command_argv") != actual_command
        ):
            raise ValueError("Adoption cannot bypass a conflicting observed Docker configuration")
        binding = bind_run(plan, job, run_path, units)
        execution = binding["execution"]
        limits = execution.get("container_limits", {})
        cpu = str(limits.get("cpu.max", {}).get("value", "")).split()
        if (
            limits.get("memory.max", {}).get("value") != str(16 * 1024**3)
            or limits.get("memory.swap.max", {}).get("value") != "0"
            or len(cpu) != 2
            or not all(part.isdigit() for part in cpu)
            or int(cpu[1]) <= 0
            or int(cpu[0]) != 4 * int(cpu[1])
            or execution.get("network_interfaces") != ["lo"]
        ):
            raise ValueError(
                "Receipt recovery requires observed worker memory/swap/CPU limits and loopback-only networking"
            )
        evidence = {
            "failed_attempt": file_identity(attempt_path),
            "stdout": file_identity(stdout_path),
            "stderr": file_identity(stderr_path),
            "unavailable_container_receipt": receipt_identity,
        }
        limitation = (
            "Docker inspect was unavailable during the original launch; daemon image/mount/rootfs observations are unavailable. "
            "The exact SHA256 image and source-only mounts are evidenced by the recorded successful offline Docker command. "
            "Worker observations confirm memory/swap/CPU limits, loopback-only networking, model files, loaded precision and exact input bytes."
        )
        binding.update(
            execution_evidence=evidence,
            runtime_observation_limitation=limitation,
            image_identity_note="Pinned SHA256 in successful recorded launch command; no daemon image observation for this run",
        )
        destination = _directory(state_path.parent / "adoptions", "")
        record = {
            "schema_version": 1,
            "kind": "translation_execution_adoption",
            "status": "complete",
            "created_at": utc_now(),
            "job_id": job_id,
            "plan": identity,
            "state_path": str(state_path),
            "binding": binding,
            "runtime_observation_limitation": limitation,
            "implementation_sha256": sha256_file(Path(__file__)),
            "inference_executed": False,
        }
        write_json(destination / "report.json", record)
        entry.update(
            status="complete", binding=binding, adoption=file_identity(destination / "report.json")
        )
        write_json(state_path, state)
        return destination


def run_execution(
    plan_path: Path,
    state_path: Path,
    *,
    job_ids: list[str] | tuple[str, ...] | None = None,
    max_new_jobs: int | None = None,
    execute: bool = False,
    retry_failed: bool = False,
    executor=None,
) -> Path:
    """Preview by default; execute sequentially with completed jobs free of the limit."""
    if max_new_jobs is not None and (
        isinstance(max_new_jobs, bool) or not isinstance(max_new_jobs, int) or max_new_jobs < 0
    ):
        raise ValueError("max_new_jobs must be a nonnegative integer or null")
    state_path = state_path.resolve(strict=True)
    with state_path.with_suffix(".lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError("Another launcher holds this execution state") from error
        plan, identity = _plan(plan_path)
        state = read_json(state_path)
        if state.get("kind") != "translation_execution_state" or not _identity_matches(
            state.get("plan", {}), plan_path
        ):
            raise ValueError("Execution state belongs to a different immutable preparation")
        by_id = {job["job_id"]: job for job in plan["jobs"]}
        if set(state.get("jobs", {})) != set(by_id):
            raise ValueError("Execution state job identities differ from the immutable plan")
        selected = list(by_id) if job_ids is None else list(job_ids)
        if len(set(selected)) != len(selected) or set(selected) - set(by_id):
            raise ValueError("Selected job IDs must be unique exact identities from the plan")
        commands = {key: _prepared_job(plan, by_id[key]) for key in selected}
        destination = _directory(state_path.parent / "invocations", "")
        report = {
            "schema_version": 1,
            "kind": "translation_execution_invocation",
            "created_at": utc_now(),
            "plan": identity,
            "state_path": str(state_path),
            "execute": execute,
            "max_new_jobs": max_new_jobs,
            "selected_job_ids": selected,
            "jobs": [],
            "implementation_sha256": sha256_file(Path(__file__)),
            "status": "complete",
        }
        new_jobs = 0
        for key in selected:
            entry = state["jobs"][key]
            command, units = commands[key]
            job_result = {"job_id": key, "prepared_command_argv": command}
            if entry["status"] == "complete":
                binding = entry.get("binding") or {}
                if binding.get("job_id") != key:
                    raise ValueError("Completed binding does not identify its state job")
                _validate_saved_binding(binding, by_id[key])
                job_result.update(status="reused", binding=copy.deepcopy(binding))
            elif entry["status"] != "pending" and not retry_failed:
                job_result.update(status="retry_required", previous_status=entry["status"])
            elif max_new_jobs is not None and new_jobs >= max_new_jobs:
                job_result.update(status="bounded_not_started")
            elif not execute:
                job_result.update(status="preview")
                new_jobs += 1
            else:
                new_jobs += 1
                attempt_dir = _directory(state_path.parent / "attempts" / key, "")
                attempt = {
                    "schema_version": 1,
                    "kind": "translation_execution_attempt",
                    "job_id": key,
                    "created_at": utc_now(),
                    "status": "running",
                    "command_argv": command,
                    "plan": identity,
                    "implementation_sha256": report["implementation_sha256"],
                }
                write_json(attempt_dir / "attempt.json", attempt)
                entry["attempts"].append(str(attempt_dir / "attempt.json"))
                entry["status"] = "running"
                write_json(state_path, state)
                try:
                    receipt = None
                    if executor is None:
                        result, receipt = _execute(command, attempt_dir)
                        attempt["container_receipt"] = file_identity(
                            attempt_dir / "container-receipt.json"
                        )
                    else:
                        result = executor(command)
                    write_text(attempt_dir / "stdout.txt", result.stdout or "")
                    write_text(attempt_dir / "stderr.txt", result.stderr or "")
                    attempt["exit_code"] = result.returncode
                    run = _run_directory(result.stdout or "", by_id[key])
                    attempt["run_path"] = str(run)
                    attempt["run_id"] = run.name
                    if result.returncode != 0:
                        raise ValueError(
                            f"Prepared inference command exited with status {result.returncode}"
                        )
                    if receipt is not None:
                        _validate_receipt(
                            receipt, command, plan["models"][by_id[key]["backend"]]["image_id"]
                        )
                    binding = bind_run(plan, by_id[key], run, units)
                    attempt.update(status="complete", binding=binding)
                    entry.update(status="complete", binding=binding)
                    job_result.update(status="complete", binding=binding)
                except (Exception, KeyboardInterrupt) as error:  # noqa: BLE001 - Preserve failed attempts and allow explicit retry.
                    attempt.update(status="failed", error=f"{type(error).__name__}: {error}")
                    entry.update(status="failed", binding=None)
                    job_result.update(status="failed", error=attempt["error"])
                    report["status"] = "failed"
                finally:
                    attempt["finished_at"] = utc_now()
                    write_json(attempt_dir / "attempt.json", attempt)
                    write_json(state_path, state)
                job_result["attempt"] = file_identity(attempt_dir / "attempt.json")
            report["jobs"].append(job_result)
            write_json(destination / "report.json", report)
            if job_result["status"] in {"failed", "retry_required"}:
                # A bounded smoke test must be inspected before proceeding after a failure.
                report["status"] = "failed"
                break
        report["new_job_count"] = new_jobs
        report["reused_job_count"] = sum(row["status"] == "reused" for row in report["jobs"])
        report["remaining_job_count"] = sum(
            entry["status"] != "complete" for entry in state["jobs"].values()
        )
        report["finished_at"] = utc_now()
        write_json(destination / "report.json", report)
        return destination
